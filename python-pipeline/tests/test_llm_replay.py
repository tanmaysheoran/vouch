from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import litellm
import pytest

from extractor.llm_client import ModelAgnosticLLMClient, _extract_usage
from extractor.llm_replay import LLMReplayedError, LLMReplayMissError, normalize_prompt_context
from extractor.retrieval import ContextNode, ExtractionBundle
from shared.config import LLMConfig, load_config

TABLE_MD = """| Metric | Q1 2025 | Q2 2025 |
| --- | --- | --- |
| Revenue | 100.0 | 120.0 |
| Cost of Revenue | 40.0 | 48.0 |
| Gross Profit | 60.0 | 72.0 |"""


def _bundle(revenue_q2: str = "120.0") -> ExtractionBundle:
    doc_id = uuid.uuid4()
    nodes = [
        ContextNode(uuid.uuid4(), 1, "section", None, "Consolidated Financial Summary (in $ millions)", "", None),
        ContextNode(
            uuid.uuid4(),
            1,
            "table",
            "Consolidated Financial Summary (in $ millions)",
            TABLE_MD.replace("120.0", revenue_q2),
            "Table",
            None,
            reading_order=1,
        ),
    ]
    return ExtractionBundle(
        doc_id=doc_id,
        filename="replay_test.pdf",
        bundle_index=0,
        page_nums=[1],
        primary_node_ids=[nodes[1].node_id],
        nodes=nodes,
        has_table=True,
    )


def _client(mode: str, directory) -> ModelAgnosticLLMClient:
    return ModelAgnosticLLMClient(
        LLMConfig(replay_mode=mode, replay_dir=str(directory)), mock_mode=True
    )


@pytest.mark.parametrize("config_source", ["yaml", "missing", "override"])
async def test_live_request_models(monkeypatch, tmp_path, config_source) -> None:
    sol = "openai/gpt-6.2-sol"
    roles = {
        "primary": "primary_model",
        "triage": "triage_model",
        "fallback": "fallback_reasoning_model",
        "vision": "vision_model",
        "formula": "formula_inference_model",
    }
    azure_endpoint = "https://example.openai.azure.com/openai/v1"
    monkeypatch.setenv("AZURE_AI_ENDPOINT", azure_endpoint)
    monkeypatch.setenv("AZURE_AI_API_KEY", "test-credential")
    monkeypatch.setenv("LLM_REPLAY_MODE", "off")
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    config = tmp_path / "models.yaml"
    if config_source == "yaml":
        config = Path(__file__).resolve().parents[1] / "config/models.yaml"
        if not config.is_file():
            config = Path(__file__).resolve().parents[2] / "config/models.yaml"
    elif config_source == "override":
        config.write_text("llm:\n" + "".join(f"  {key}: openai/test-{role}\n" for role, key in roles.items()))
    monkeypatch.setenv("VOUCH_CONFIG_PATH", str(config))
    cfg = load_config()
    monkeypatch.setattr(litellm, "model_cost", {})
    calls = []

    async def completion(**kwargs):
        calls.append(kwargs)
        return kwargs["response_model"](), SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50)
        )

    client = ModelAgnosticLLMClient(cfg.llm, vision_cfg=cfg.vision)
    monkeypatch.setattr(client._client.chat.completions, "create_with_completion", completion)
    for role in roles:
        if role == "formula":
            _, usage = await client.infer_formulas({})
        else:
            bundle = _bundle()
            if role == "vision":
                image = tmp_path / "page.png"
                image.write_bytes(b"test image content")
                bundle.image_paths = [str(image)]
            _, usage = await client.extract_bundle(bundle, model_tier=role)
        expected = f"openai/test-{role}" if config_source == "override" else sol
        assert calls[-1]["model"] == usage["model_used"] == expected
        assert calls[-1]["api_key"] == "test-credential"
        assert calls[-1]["api_base"] == cfg.llm.api_base
        assert usage["cost_usd"] is None
        if role == "vision":
            assert calls[-1]["messages"][-1]["content"][1]["type"] == "image_url"
        if role in ("formula", "fallback"):
            assert calls[-1]["reasoning_effort"] == "medium"
    assert cfg.embeddings.model == "text-embedding-3-large"


def test_usage_pricing_uses_exact_requested_deployment(monkeypatch) -> None:
    lunas_rates = {"input_cost_per_token": 0.10e-6, "output_cost_per_token": 0.50e-6}
    sols_rates = {"input_cost_per_token": 2e-6, "output_cost_per_token": 10e-6}
    monkeypatch.setattr(litellm, "model_cost", {
        "azure/gpt-6-luna": lunas_rates,
        "azure/gpt-6.2-sol": sols_rates,
    })
    response = SimpleNamespace(
        model="gpt-6-luna", usage=SimpleNamespace(prompt_tokens=1_000, completion_tokens=500)
    )
    endpoint = "https://example.openai.azure.com/openai/v1"
    assert _extract_usage(response, "openai/gpt-6.2-sol", endpoint)["cost_usd"] == pytest.approx(0.007)
    assert _extract_usage(response, "openai/gpt-6-luna", endpoint)["cost_usd"] == pytest.approx(0.00035)
    assert _extract_usage(response, "openai/sol-6-2", endpoint)["cost_usd"] is None


async def test_replay_serves_recorded_extraction_across_runs_and_fails_loudly_on_miss(tmp_path) -> None:
    recorded, rec_usage = await _client("record", tmp_path).extract_bundle(_bundle())
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1
    assert "| Revenue | 100.0 | 120.0 |" in files[0].read_text()

    # A fresh ingest gets new node ids, but keeps reading order and the same key.
    replayer = _client("replay", tmp_path)
    replayed, usage = await replayer.extract_bundle(_bundle())
    assert replayed == recorded
    assert usage["model_used"] == f"replay/{rec_usage['model_used']}"
    assert usage["prompt_tokens"] == rec_usage["prompt_tokens"]

    with pytest.raises(LLMReplayMissError, match="replay miss"):
        await replayer.extract_bundle(_bundle(revenue_q2="121.0"))
    with pytest.raises(LLMReplayMissError):
        await replayer.extract_bundle(_bundle(), model_tier="fallback")


async def test_replay_maps_formula_ids_to_the_replaying_run(tmp_path) -> None:
    def context(formula_id: str) -> dict:
        return {
            "metrics": [
                {"canonical_code": c, "display_name": c, "category": "income_statement", "value_type": "currency"}
                for c in ("interest_expense", "net_income", "operating_income", "tax_expense")
            ],
            "existing_formulas": [
                {
                    "formula_id": formula_id,
                    "name": "Old Net Income",
                    "target_metric_code": "net_income",
                    "expression": "operating_income - tax_expense",
                    "status": "active",
                    "version": 1,
                }
            ],
            "sample_observations": [],
        }

    run1_id, run2_id = str(uuid.uuid4()), str(uuid.uuid4())
    recorded, _ = await _client("record", tmp_path).infer_formulas(context(run1_id))
    assert recorded.formulas[0].refines_formula_id == run1_id
    assert run1_id not in next(tmp_path.glob("*.json")).read_text().split('"response"')[1]

    replayed, _ = await _client("replay", tmp_path).infer_formulas(context(run2_id))
    assert replayed.formulas[0].refines_formula_id == run2_id


async def test_replay_reraises_recorded_failures_with_the_same_message(tmp_path) -> None:
    from extractor.llm_replay import LLMReplayStore
    from extractor.schemas import ExtractionBundleResult

    async def failing_call():
        raise RuntimeError("[<class 'decimal.ConversionSyntax'>]")

    key = {"kind": "extract", "model": "m", "tier": "primary", "prompt_context": "p"}
    with pytest.raises(RuntimeError) as recorded_exc:
        await LLMReplayStore("record", str(tmp_path)).call(key, ExtractionBundleResult, failing_call, {})
    with pytest.raises(LLMReplayedError) as replayed_exc:
        await LLMReplayStore("replay", str(tmp_path)).call(key, ExtractionBundleResult, failing_call, {})
    assert str(replayed_exc.value) == str(recorded_exc.value)


async def test_real_model_recording_replays_in_mock_mode_without_calling_a_model(tmp_path) -> None:
    from extractor.schemas import ExtractedEntity, ExtractionBundleResult

    canned = ExtractionBundleResult(entities=[ExtractedEntity(name="Recorded Corp", entity_type="company")])
    calls: list[str] = []

    async def fake_create_with_completion(**kwargs):
        calls.append(kwargs["model"])
        usage = SimpleNamespace(prompt_tokens=1234, completion_tokens=56)
        return canned, SimpleNamespace(usage=usage)

    recorder = ModelAgnosticLLMClient(
        LLMConfig(replay_mode="record", replay_dir=str(tmp_path), api_key_env=None), mock_mode=False
    )
    recorder._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create_with_completion=fake_create_with_completion))
    )
    await recorder.extract_bundle(_bundle())
    assert calls == [LLMConfig().primary_model]

    replayed, usage = await _client("replay", tmp_path).extract_bundle(_bundle())
    assert replayed == canned
    assert usage["prompt_tokens"] == 1234
    assert calls == [LLMConfig().primary_model]


async def test_formula_key_matches_live_prompt_and_remaps_refinement(tmp_path) -> None:
    import json

    from extractor.formula_engine.discovery import FormulaDiscoveryResponse, ProposedFormula

    def context(formula_id: str) -> dict:
        return {
            "existing_formulas": [{"formula_id": formula_id, "name": "old", "expression": "revenue"}],
            "sample_observations": [],
        }

    async def fake_create_with_completion(**kwargs):
        prompt = kwargs["messages"][1]["content"]
        reference = json.loads(prompt)["existing_formulas"][0]["formula_id"]
        assert reference == "<id0>"
        response = FormulaDiscoveryResponse(formulas=[ProposedFormula(
            name="refined", target_metric_code="total_revenue", expression="revenue",
            refines_formula_id=reference,
        )])
        return response, SimpleNamespace(usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))

    cfg = LLMConfig(replay_mode="record", replay_dir=str(tmp_path))
    recorder = ModelAgnosticLLMClient(cfg)
    recorder._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create_with_completion=fake_create_with_completion))
    )
    first, second = str(uuid.uuid4()), str(uuid.uuid4())
    recorded, _ = await recorder.infer_formulas(context(first))
    assert recorded.formulas[0].refines_formula_id == first
    entry = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert json.loads(entry["prompt"])["existing_formulas"][0]["formula_id"] == "<id0>"

    cfg.replay_mode = "replay"
    replayed, usage = await ModelAgnosticLLMClient(cfg).infer_formulas(context(second))
    assert replayed.formulas[0].refines_formula_id == second
    assert usage["prompt_tokens"] == 10


def test_replay_is_off_by_default() -> None:
    assert ModelAgnosticLLMClient(LLMConfig(), mock_mode=True)._replay is None


def test_prompt_follows_reading_order_and_retries_key_on_the_first_answer() -> None:
    import uuid as _uuid

    from extractor.llm_client import _retry_key
    from extractor.retrieval import ContextNode, ExtractionBundle

    def bundle(ids):
        nodes = [ContextNode(i, 3, "prose_snippet", None, text, "", None, reading_order=order)
                 for i, (order, text) in zip(ids, [(0, "Heading"), (1, "First paragraph"), (2, "Second paragraph")])]
        return ExtractionBundle(doc_id=_uuid.uuid4(), filename="d.pdf", bundle_index=0, nodes=list(reversed(nodes)))

    a = bundle([_uuid.uuid4() for _ in range(3)]).render_prompt_context()
    b = bundle([_uuid.uuid4() for _ in range(3)]).render_prompt_context()
    assert a.index("Heading") < a.index("First paragraph") < a.index("Second paragraph")
    assert normalize_prompt_context(a) == normalize_prompt_context(b)
    # a retry is keyed on the answer it follows, not on the wording of the check messages
    assert _retry_key(["value 12 does not appear"], "abc") == _retry_key(["other wording"], "abc") == {"retry_of": "abc"}


def test_concurrent_page_render_hides_partial_jpeg(monkeypatch, tmp_path):
    from extractor.llm_client import _render_pdf_page_sync

    started = Event()
    release = Event()
    monkeypatch.setenv("VOUCH_DATA_DIR", str(tmp_path))

    def fake_render(args, **kwargs):
        path = Path(args[-1]).with_suffix(".jpg")
        path.write_bytes(b"partial")
        started.set()
        if not release.wait(5):
            raise TimeoutError("renderer test did not continue")
        path.write_bytes(b"complete")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("extractor.llm_client.subprocess.run", fake_render)
    with ThreadPoolExecutor() as executor:
        first = executor.submit(_render_pdf_page_sync, "doc", "sample.pdf", 1, 130)
        try:
            assert started.wait(5)
            assert not (tmp_path / "rendered_pages/doc/page_1.jpg").exists()
        finally:
            release.set()
        assert first.result().read_bytes() == b"complete"
        assert _render_pdf_page_sync("doc", "sample.pdf", 1, 130).read_bytes() == b"complete"
