from __future__ import annotations

import asyncio
import base64
import hashlib
import math
import os
import struct
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable

import httpx
import litellm

from shared.config import EmbeddingConfig
from shared.embedding_replay import EmbeddingCassette


class BaseEmbedder(ABC):
    def __init__(self, model_name: str, dimensions: int) -> None:
        self.model_name = model_name
        self.dimensions = dimensions

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError


class LocalFastEmbedder(BaseEmbedder):
    def __init__(self, model_name: str, dimensions: int, cache_dir: str, batch_size: int = 64) -> None:
        super().__init__(model_name, dimensions)
        self.cache_dir = cache_dir
        self.batch_size = batch_size
        self._model = None
        self._lock = asyncio.Lock()

    async def _ensure_model(self):
        if self._model is not None:
            return self._model
        async with self._lock:
            if self._model is None:
                from fastembed import TextEmbedding

                Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
                self._model = await asyncio.to_thread(
                    TextEmbedding,
                    model_name=self.model_name,
                    cache_dir=self.cache_dir,
                )
        return self._model

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = await self._ensure_model()
        async with self._lock:

            def _run() -> list[list[float]]:
                return [vec.tolist() for vec in model.embed(texts, batch_size=self.batch_size)]

            return await asyncio.to_thread(_run)


class OllamaEmbedder(BaseEmbedder):
    def __init__(self, model_name: str, dimensions: int, api_base: str | None) -> None:
        super().__init__(model_name, dimensions)
        self.api_base = (api_base or "http://host.docker.internal:11434").rstrip("/")

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{self.api_base}/api/embed",
                json={"model": self.model_name, "input": texts},
            )
            resp.raise_for_status()
            data = resp.json()
            return [list(map(float, v)) for v in data["embeddings"]]


def _resolve_azure_embeddings_url(api_base: str | None) -> str:
    base = (api_base or os.getenv("AZURE_AI_ENDPOINT") or "https://api.openai.com/v1").strip().rstrip("/")
    if base.endswith("/embeddings"):
        return base
    if "services.ai.azure.com" in base and "/models" not in base:
        return f"{base}/models/embeddings"
    return f"{base}/embeddings"


def _sanitize_embed_texts(texts: list[str]) -> list[str]:
    out = []
    for t in texts:
        s = (t or "").strip()
        out.append(s[:1500] if s else " ")
    return out


def _decode_embeddings(items: list[dict], count: int, dimensions: int) -> list[list[float]]:
    ordered = sorted(items, key=lambda item: item.get("index", 0))
    indices = [item.get("index") for item in ordered]
    if len(ordered) != count or (any(i is not None for i in indices) and indices != list(range(count))):
        raise ValueError("Invalid embedding response indices or count")
    vectors = []
    for item in ordered:
        value = item["embedding"]
        if isinstance(value, str):
            raw = base64.b64decode(value, validate=True)
            if len(raw) % 4:
                raise ValueError("Invalid base64 embedding byte length")
            vector = list(struct.unpack(f"<{len(raw) // 4}f", raw))
        else:
            vector = [float(v) for v in value]
        if not vector or (dimensions and len(vector) != dimensions) or not all(map(math.isfinite, vector)):
            raise ValueError("Invalid embedding dimensions or components")
        vectors.append(vector)
    return vectors


class OpenAICompatibleEmbedder(BaseEmbedder):
    def __init__(
        self,
        model_name: str,
        dimensions: int,
        api_base: str | None,
        api_key_env: str | None,
        batch_size: int = 128,
        concurrency: int = 8,
        azure_mode: bool = False,
    ) -> None:
        super().__init__(model_name, dimensions)
        self.azure_mode = azure_mode or bool(api_base and "azure.com" in api_base)
        self.endpoint_url = _openai_endpoint(api_base, self.azure_mode)
        self.api_key = (
            (os.getenv(api_key_env) if api_key_env else None)
            or os.getenv("AZURE_AI_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or ""
        )
        self.batch_size = max(1, batch_size)
        self.concurrency = max(1, concurrency)
        self._base64 = os.getenv("EMBEDDING_ENCODING", "").lower() == "base64"
        self._client = httpx.AsyncClient(
            timeout=90.0, http2=os.getenv("EMBEDDING_HTTP2", "").lower() in ("1", "true", "yes"),
        )

    async def _embed_chunk(
        self,
        sem: asyncio.Semaphore,
        idx: int,
        chunk: list[str],
    ) -> tuple[int, list[list[float]]]:
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
            if self.azure_mode:
                headers["api-key"] = self.api_key
        payload: dict = {
            "model": self.model_name,
            "input": _sanitize_embed_texts(chunk),
        }
        if self.dimensions:
            payload["dimensions"] = self.dimensions

        backoffs = [0.25, 1.0, 2.5, 6.0]
        async with sem:
            for attempt in range(4):
                try:
                    if self._base64:
                        payload["encoding_format"] = "base64"
                    else:
                        payload.pop("encoding_format", None)
                    resp = await self._client.post(
                        self.endpoint_url,
                        json=payload,
                        headers=headers,
                    )
                    if "encoding_format" in payload and resp.status_code in (400, 415, 422) and (
                        "encoding_format" in resp.text.lower() or "base64" in resp.text.lower()
                    ):
                        self._base64 = False
                        del payload["encoding_format"]
                        resp = await self._client.post(self.endpoint_url, json=payload, headers=headers)
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                        await asyncio.sleep(backoffs[attempt])
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    return idx, _decode_embeddings(data["data"], len(chunk), self.dimensions)
                except httpx.HTTPError:
                    if attempt == 3:
                        raise
                    await asyncio.sleep(backoffs[attempt])
        raise RuntimeError("Embedding chunk failed")

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        chunks = [texts[i : i + self.batch_size] for i in range(0, len(texts), self.batch_size)]
        sem = asyncio.Semaphore(self.concurrency)
        results = await asyncio.gather(
            *[self._embed_chunk(sem, idx, ch) for idx, ch in enumerate(chunks)]
        )
        results.sort(key=lambda pair: pair[0])
        out: list[list[float]] = []
        for _, vecs in results:
            out.extend(vecs)
        return out


class AzureFoundryEmbedder(OpenAICompatibleEmbedder):
    def __init__(
        self,
        model_name: str,
        dimensions: int,
        api_base: str | None,
        api_key_env: str | None,
        batch_size: int = 128,
        concurrency: int = 8,
    ) -> None:
        super().__init__(
            model_name=model_name,
            dimensions=dimensions,
            api_base=api_base,
            api_key_env=api_key_env or "AZURE_AI_API_KEY",
            batch_size=batch_size,
            concurrency=concurrency,
            azure_mode=True,
        )


class LiteLLMEmbedder(BaseEmbedder):
    def __init__(self, model_name: str, dimensions: int, api_base: str | None) -> None:
        super().__init__(model_name, dimensions)
        self.api_base = api_base

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        kwargs: dict = {"model": self.model_name, "input": texts}
        if self.api_base:
            kwargs["api_base"] = self.api_base
        if self.dimensions:
            kwargs["dimensions"] = self.dimensions
        resp = await litellm.aembedding(**kwargs)
        return [list(map(float, item["embedding"])) for item in resp.data]


class DeterministicMockEmbedder(BaseEmbedder):
    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._hash_embed(t) for t in texts]

    def _hash_embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "little") % self.dimensions
            sign = 1.0 if digest[2] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        elif self.dimensions > 0:
            vec[0] = 1.0
        return vec


def _openai_endpoint(api_base: str | None, azure_mode: bool) -> str:
    if azure_mode or (api_base and "azure.com" in api_base):
        return _resolve_azure_embeddings_url(api_base)
    return f"{(api_base or 'https://api.openai.com/v1').rstrip('/')}/embeddings"


class CassetteEmbedder(BaseEmbedder):
    def __init__(self, cfg: EmbeddingConfig, provider: str, mode: str, root: Path) -> None:
        super().__init__(cfg.model, cfg.dimensions)
        endpoint = cfg.api_base or ""
        if provider in ("azure_foundry", "openai_compatible"):
            endpoint = _openai_endpoint(cfg.api_base, provider == "azure_foundry")
        elif provider == "ollama":
            endpoint = f"{(cfg.api_base or 'http://host.docker.internal:11434').rstrip('/')}/api/embed"
        self._cassette = EmbeddingCassette(mode, root, provider, endpoint, cfg.model, cfg.dimensions)
        self._live = _create_live_embedder(cfg, provider) if mode == "record" else None

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await self._cassette.embed(texts, self._live.embed if self._live else None)


def create_embedder(cfg: EmbeddingConfig) -> BaseEmbedder:
    llm_mode = (os.getenv("LLM_REPLAY_MODE") or "off").strip().lower()
    mode = (os.getenv("EMBEDDING_REPLAY_MODE") or llm_mode).strip().lower()
    if mode not in ("off", "record", "replay"):
        raise ValueError(f"Unsupported embedding replay mode: {mode}")
    if llm_mode == "replay" and mode != "replay":
        raise ValueError("LLM replay requires embedding replay")
    provider = cfg.provider.strip().lower()
    if mode != "off":
        root = Path(os.getenv("EMBEDDING_REPLAY_DIR") or os.getenv("LLM_REPLAY_DIR") or "/cassettes")
        return CassetteEmbedder(cfg, provider, mode, root)
    return _create_live_embedder(cfg, provider)


def _create_live_embedder(cfg: EmbeddingConfig, provider: str) -> BaseEmbedder:
    if provider == "local_fastembed":
        return LocalFastEmbedder(cfg.model, cfg.dimensions, cfg.cache_dir, cfg.batch_size)
    if provider == "azure_foundry":
        return AzureFoundryEmbedder(
            cfg.model,
            cfg.dimensions,
            cfg.api_base,
            cfg.api_key_env,
            batch_size=cfg.batch_size,
            concurrency=cfg.concurrency,
        )
    if provider == "ollama":
        return OllamaEmbedder(cfg.model, cfg.dimensions, cfg.api_base)
    if provider == "openai_compatible":
        return OpenAICompatibleEmbedder(
            cfg.model,
            cfg.dimensions,
            cfg.api_base,
            cfg.api_key_env,
            batch_size=cfg.batch_size,
            concurrency=cfg.concurrency,
        )
    if provider == "litellm":
        return LiteLLMEmbedder(cfg.model, cfg.dimensions, cfg.api_base)
    if provider == "mock":
        return DeterministicMockEmbedder(cfg.model, cfg.dimensions)
    raise ValueError(f"Unsupported embedding provider: {cfg.provider}")


def cosine_similarity(a: Iterable[float], b: Iterable[float]) -> float:
    va = list(a)
    vb = list(b)
    if not va or len(va) != len(vb):
        return 0.0
    dot = sum(x * y for x, y in zip(va, vb))
    na = math.sqrt(sum(x * x for x in va))
    nb = math.sqrt(sum(y * y for y in vb))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


async def check_embedding_model_compatibility(conn, table: str, configured_model: str) -> list[str]:
    rows = await conn.fetch(
        f"SELECT DISTINCT embedding_model FROM {table} WHERE embedding IS NOT NULL"
    )
    mismatches = [r["embedding_model"] for r in rows if r["embedding_model"] != configured_model]
    return mismatches
