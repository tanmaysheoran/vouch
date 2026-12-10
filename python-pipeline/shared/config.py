from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class LLMConfig:
    triage_model: str = "openai/gpt-6-luna"
    primary_model: str = "openai/gpt-6-luna"
    fallback_reasoning_model: str = "openai/gpt-6-luna"
    vision_model: str = "openai/gpt-6-luna"
    formula_inference_model: str = "openai/gpt-6-luna"
    api_base: str | None = None
    api_key_env: str | None = "AZURE_AI_API_KEY"
    timeout_seconds: int = 180
    max_retries: int = 2
    max_concurrent_calls: int = 16
    max_concurrent_docs: int = 8
    max_tokens: int = 16384
    replay_mode: str = "off"
    replay_dir: str = "/cassettes"


@dataclass
class EmbeddingConfig:
    provider: str = "azure_foundry"
    model: str = "text-embedding-3-large"
    dimensions: int = 1536
    batch_size: int = 128
    concurrency: int = 8
    cache_dir: str = "/models/fastembed"
    api_base: str | None = None
    api_key_env: str | None = "AZURE_AI_API_KEY"
    internal_embed_url: str = "http://api:8000/internal/embed"


@dataclass
class ValidationConfig:
    math_tolerance_rel: float = 0.005
    math_tolerance_abs: float = 1.0
    formula_min_samples: int = 3
    formula_min_pass_rate: float = 0.95
    auto_discover_on_new_metrics: bool = True


@dataclass
class RetrievalConfig:
    top_k_nodes_per_probe: int = 10
    min_similarity: float = 0.30
    max_bundles_per_doc: int = 12
    max_pages_per_bundle: int = 2
    max_chars_per_bundle: int = 24000
    small_doc_page_threshold: int = 25
    probe_queries: list[str] = field(default_factory=list)


@dataclass
class VisionConfig:
    attach_page_images: str = "smart"
    max_images_per_bundle: int = 2
    render_dpi: int = 130


@dataclass
class AppConfig:
    database_url: str
    data_dir: str
    mock_llm_mode: bool
    llm: LLMConfig
    embeddings: EmbeddingConfig
    validation: ValidationConfig
    retrieval: RetrievalConfig
    vision: VisionConfig


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_config() -> AppConfig:
    config_path = Path(os.getenv("VOUCH_CONFIG_PATH", "/app/config/models.yaml"))
    raw = _load_yaml(config_path)

    llm_raw = raw.get("llm", {})
    max_conc = int(
        os.getenv("MAX_CONCURRENT_LLM_CALLS")
        or llm_raw.get("max_concurrent_calls", 16)
    )
    max_docs = int(
        os.getenv("MAX_CONCURRENT_DOCS")
        or llm_raw.get("max_concurrent_docs", 8)
    )
    llm = LLMConfig(
        triage_model=llm_raw.get("triage_model", "openai/gpt-6-luna"),
        primary_model=llm_raw.get("primary_model", "openai/gpt-6-luna"),
        fallback_reasoning_model=llm_raw.get(
            "fallback_reasoning_model", "openai/gpt-6-luna"
        ),
        vision_model=llm_raw.get("vision_model", "openai/gpt-6-luna"),
        formula_inference_model=llm_raw.get(
            "formula_inference_model", "openai/gpt-6-luna"
        ),
        api_base=llm_raw.get("api_base") or os.getenv("AZURE_AI_ENDPOINT") or None,
        api_key_env=llm_raw.get("api_key_env"),
        timeout_seconds=int(llm_raw.get("timeout_seconds", 180)),
        max_retries=int(llm_raw.get("max_retries", 2)),
        max_concurrent_calls=max(1, max_conc),
        max_concurrent_docs=max(1, max_docs),
        max_tokens=int(llm_raw.get("max_tokens", 16384)),
        replay_mode=(os.getenv("LLM_REPLAY_MODE") or "off").strip().lower(),
        replay_dir=os.getenv("LLM_REPLAY_DIR") or "/cassettes",
    )

    emb_raw = raw.get("embeddings", {})
    emb_provider = os.getenv("EMBEDDING_PROVIDER") or emb_raw.get("provider", "azure_foundry")
    emb_api_base = os.getenv("EMBEDDING_API_BASE") or emb_raw.get("api_base")
    if not emb_api_base and emb_provider == "azure_foundry":
        emb_api_base = os.getenv("AZURE_AI_ENDPOINT") or None
    emb_api_key_env = os.getenv("EMBEDDING_API_KEY_ENV") or emb_raw.get("api_key_env")
    embeddings = EmbeddingConfig(
        provider=emb_provider,
        model=os.getenv("EMBEDDING_MODEL") or emb_raw.get("model", "text-embedding-3-large"),
        dimensions=int(os.getenv("EMBEDDING_DIMENSIONS") or emb_raw.get("dimensions", 1536)),
        batch_size=int(emb_raw.get("batch_size", 128)),
        concurrency=max(1, int(emb_raw.get("concurrency", 8))),
        cache_dir=os.getenv("EMBEDDING_CACHE_DIR") or emb_raw.get("cache_dir", "/models/fastembed"),
        api_base=emb_api_base,
        api_key_env=emb_api_key_env,
        internal_embed_url=emb_raw.get(
            "internal_embed_url", "http://api:8000/internal/embed"
        ),
    )

    val_raw = raw.get("validation", {})
    promo_raw = val_raw.get("formula_auto_promote", {})
    validation = ValidationConfig(
        math_tolerance_rel=float(val_raw.get("math_tolerance_rel", 0.005)),
        math_tolerance_abs=float(val_raw.get("math_tolerance_abs", 1.0)),
        formula_min_samples=int(promo_raw.get("min_samples", 3)),
        formula_min_pass_rate=float(promo_raw.get("min_pass_rate", 0.95)),
        auto_discover_on_new_metrics=bool(
            promo_raw.get("auto_discover_on_new_metrics", True)
        ),
    )

    ret_raw = raw.get("retrieval", {})
    retrieval = RetrievalConfig(
        top_k_nodes_per_probe=int(ret_raw.get("top_k_nodes_per_probe", 10)),
        min_similarity=float(ret_raw.get("min_similarity", 0.30)),
        max_bundles_per_doc=int(ret_raw.get("max_bundles_per_doc", 12)),
        max_pages_per_bundle=max(1, int(ret_raw.get("max_pages_per_bundle", 2))),
        max_chars_per_bundle=int(ret_raw.get("max_chars_per_bundle", 24000)),
        small_doc_page_threshold=int(ret_raw.get("small_doc_page_threshold", 25)),
        probe_queries=list(
            ret_raw.get(
                "probe_queries",
                [
                    "consolidated statements of operations revenue gross profit operating income EBITDA net income",
                    "schedule of disbursements drawdowns fund commitments tranches recipients distributions NAV",
                ],
            )
        ),
    )

    vis_raw = raw.get("vision", {})
    vision = VisionConfig(
        attach_page_images=str(vis_raw.get("attach_page_images", "smart")).lower(),
        max_images_per_bundle=max(1, int(vis_raw.get("max_images_per_bundle", 2))),
        render_dpi=int(vis_raw.get("render_dpi", 130)),
    )

    db_url = os.getenv(
        "DATABASE_URL",
        "postgresql://vouch:vouch_dev_password@localhost:5435/vouch",
    )
    data_dir = os.getenv("VOUCH_DATA_DIR", "/data")
    mock_llm_mode = os.getenv("MOCK_LLM_MODE", "false").strip().lower() in {
        "1",
        "true",
        "yes",
    }

    return AppConfig(
        database_url=db_url,
        data_dir=data_dir,
        mock_llm_mode=mock_llm_mode,
        llm=llm,
        embeddings=embeddings,
        validation=validation,
        retrieval=retrieval,
        vision=vision,
    )
