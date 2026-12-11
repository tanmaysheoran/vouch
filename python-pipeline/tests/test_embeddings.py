from __future__ import annotations

import asyncio
import base64
import json
import struct
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from shared.config import EmbeddingConfig
from shared.embeddings import (
    AzureFoundryEmbedder,
    DeterministicMockEmbedder,
    LiteLLMEmbedder,
    LocalFastEmbedder,
    OllamaEmbedder,
    OpenAICompatibleEmbedder,
    cosine_similarity,
    create_embedder,
)


def test_create_embedder_factory_routing() -> None:
    assert isinstance(
        create_embedder(EmbeddingConfig(provider="local_fastembed")),
        LocalFastEmbedder,
    )
    assert isinstance(
        create_embedder(EmbeddingConfig(provider="ollama")),
        OllamaEmbedder,
    )
    assert isinstance(
        create_embedder(EmbeddingConfig(provider="openai_compatible")),
        OpenAICompatibleEmbedder,
    )
    assert isinstance(
        create_embedder(EmbeddingConfig(provider="litellm")),
        LiteLLMEmbedder,
    )
    assert isinstance(
        create_embedder(EmbeddingConfig(provider="mock")),
        DeterministicMockEmbedder,
    )
    assert isinstance(
        create_embedder(EmbeddingConfig(provider="azure_foundry")),
        AzureFoundryEmbedder,
    )


async def test_mock_embedder_matches_rust_mock_vector_at_1536_dims() -> None:
    # Same golden vector as rust-ingestor/src/embeddings.rs
    emb = DeterministicMockEmbedder("mock", 1536)
    (vec,) = await emb.embed(["Revenue Gross Profit NET income"])
    assert len(vec) == 1536
    w = 1 / 5**0.5
    expected = {311: w, 617: w, 1490: w, 160: -w, 768: w}
    for idx, val in expected.items():
        assert abs(vec[idx] - val) < 1e-9
    assert sum(1 for v in vec if v != 0.0) == len(expected)


async def test_local_fastembed_real_384_embeddings() -> None:
    cfg = EmbeddingConfig(
        provider="local_fastembed",
        model="BAAI/bge-small-en-v1.5",
        dimensions=384,
        cache_dir="/models/fastembed",
    )
    embedder = create_embedder(cfg)
    vecs = await embedder.embed([
        "consolidated revenue and gross profit margin",
        "quarterly total sales and gross margin",
        "gardening supplies and lawn mower blades",
    ])
    assert len(vecs) == 3
    assert len(vecs[0]) == 384
    sim_fin = cosine_similarity(vecs[0], vecs[1])
    sim_unrelated = cosine_similarity(vecs[0], vecs[2])
    assert sim_fin > sim_unrelated


async def test_ollama_and_litellm_provider_routing() -> None:
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {"embeddings": [[0.1] * 384]}

    with patch("httpx.AsyncClient.post", new=AsyncMock(return_value=mock_resp)) as post_mock:
        emb = OllamaEmbedder("nomic-embed-text", 384, "http://host.docker.internal:11434")
        vecs = await emb.embed(["revenue"])
        assert len(vecs) == 1 and len(vecs[0]) == 384
        assert post_mock.await_args.args[0].endswith("/api/embed")

    litellm_resp = MagicMock()
    litellm_resp.data = [{"embedding": [0.2] * 384}]
    with patch("litellm.aembedding", new=AsyncMock(return_value=litellm_resp)) as lt_mock:
        emb2 = LiteLLMEmbedder("text-embedding-3-small", 384, None)
        vecs2 = await emb2.embed(["ebitda"])
        assert len(vecs2) == 1 and len(vecs2[0]) == 384
        lt_mock.assert_awaited_once()


async def test_azure_foundry_embedder_batching_and_headers(monkeypatch) -> None:
    monkeypatch.setenv("AZURE_AI_API_KEY", "test-azure-secret")
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {
        "data": [
            {"index": 1, "embedding": [0.2] * 1536},
            {"index": 0, "embedding": [0.1] * 1536},
        ]
    }
    emb = AzureFoundryEmbedder(
        model_name="text-embedding-3-large",
        dimensions=1536,
        api_base="https://example.openai.azure.com/openai/v1",
        api_key_env="AZURE_AI_API_KEY",
        batch_size=2,
        concurrency=2,
    )
    with patch.object(emb._client, "post", new=AsyncMock(return_value=mock_resp)) as post_mock:
        vecs = await emb.embed(["revenue", "ebitda"])
        assert len(vecs) == 2
        assert len(vecs[0]) == 1536
        assert vecs[0][0] == 0.1
        assert vecs[1][0] == 0.2
        call_kwargs = post_mock.await_args.kwargs
        assert call_kwargs["headers"]["api-key"] == "test-azure-secret"
        assert call_kwargs["headers"]["Authorization"] == "Bearer test-azure-secret"
        assert post_mock.await_args.args[0] == "https://example.openai.azure.com/openai/v1/embeddings"


async def test_cassettes_are_per_text_strict_and_safe_under_concurrent_writes(monkeypatch, tmp_path):
    cfg = EmbeddingConfig(provider="azure_foundry", dimensions=2, api_base="https://example.invalid/v1")
    monkeypatch.setenv("EMBEDDING_REPLAY_DIR", str(tmp_path))
    monkeypatch.setenv("EMBEDDING_REPLAY_MODE", "record")
    barrier = asyncio.Event()
    calls = []

    async def live(texts):
        calls.append(texts)
        call = len(calls)
        if call == 2:
            barrier.set()
        await barrier.wait()
        return [[float(call), float(len(text))] for text in texts]

    with patch.object(AzureFoundryEmbedder, "embed", new=AsyncMock(side_effect=live)):
        first, second = await asyncio.gather(
            create_embedder(cfg).embed(["a", "bbb", "a"]),
            create_embedder(cfg).embed(["bbb", "a"]),
        )
    assert first == [second[1], second[0], second[1]]
    assert len(list(tmp_path.rglob("*.json"))) == 2

    monkeypatch.setenv("EMBEDDING_REPLAY_MODE", "replay")
    with patch("shared.embeddings._create_live_embedder", side_effect=AssertionError("constructed a live backend")):
        assert await create_embedder(cfg).embed(["bbb", "a"]) == second
        with pytest.raises(RuntimeError, match="Embedding replay miss"):
            await create_embedder(cfg).embed(["new text"])
        for other in (replace(cfg, api_base="https://other.invalid"),
                      replace(cfg, model="new"), replace(cfg, dimensions=3)):
            with pytest.raises(RuntimeError, match="Embedding replay miss"):
                await create_embedder(other).embed(["a"])

    monkeypatch.setenv("LLM_REPLAY_MODE", "replay")
    monkeypatch.delenv("EMBEDDING_REPLAY_MODE")
    assert await create_embedder(cfg).embed(["bbb", "a"]) == second
    monkeypatch.setenv("EMBEDDING_REPLAY_MODE", "off")
    with pytest.raises(ValueError, match="LLM replay requires embedding replay"):
        create_embedder(cfg)


async def test_opt_in_transport_preserves_pg_vectors_and_ranking(monkeypatch):
    # Pin to exact f32s, as returned by both OpenAI embedding encodings.
    from shared.db import vector_to_pg_literal

    monkeypatch.setenv("EMBEDDING_ENCODING", "base64")
    monkeypatch.setenv("EMBEDDING_HTTP2", "true")
    cfg = EmbeddingConfig(provider="azure_foundry", dimensions=3, api_base="https://example.invalid/v1")
    vectors = [[0.125, -0.375, 0.75], [0.75, 0.25, 0.125], [-0.125, 0.5, 0.25]]
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        data = []
        for i, vector in reversed(list(enumerate(vectors))):
            wire = base64.b64encode(struct.pack("<3f", *vector)).decode()
            data.append({"index": i, "embedding": wire if payload.get("encoding_format") else vector})
        return httpx.Response(200, json={"data": data})

    async def invoke():
        embedder = create_embedder(cfg)
        await embedder._client.aclose()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            embedder._client = client
            return await embedder.embed(["query", "match", "distractor"])

    base64_vecs = await invoke()
    monkeypatch.delenv("EMBEDDING_ENCODING")
    float_vecs = await invoke()
    assert requests[0]["encoding_format"] == "base64"
    assert "encoding_format" not in requests[1]
    assert [vector_to_pg_literal(v) for v in base64_vecs] == [vector_to_pg_literal(v) for v in float_vecs]
    def rank(vecs):
        return sorted((1, 2), key=lambda i: -cosine_similarity(vecs[0], vecs[i]))
    assert rank(base64_vecs) == rank(float_vecs)


async def test_provider_can_reject_base64_and_fall_back_to_float(monkeypatch):
    monkeypatch.setenv("EMBEDDING_ENCODING", "base64")
    emb = OpenAICompatibleEmbedder("model", 2, "https://example.invalid", None)
    attempts = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        attempts.append(payload.get("encoding_format"))
        if "encoding_format" in payload:
            return httpx.Response(400, json={"error": "unknown parameter: encoding_format"})
        return httpx.Response(200, json={"data": [{"embedding": [0.5, -0.125], "index": 0}]})

    await emb._client.aclose()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        emb._client = client
        assert await emb.embed(["first"]) == [[0.5, -0.125]]
        assert await emb.embed(["second"]) == [[0.5, -0.125]]
    assert attempts == ["base64", None, None]
