"""Record/replay store for LLM calls (off by default).

LLM_REPLAY_MODE=record stores every response under LLM_REPLAY_DIR, keyed by a hash of
everything that determines it; LLM_REPLAY_MODE=replay serves responses from the store
and raises LLMReplayMissError when a request was never recorded.

Two run-specific details are normalized out of the key, otherwise nothing recorded on
one database could ever be replayed on another:
- UUIDs (node ids in extraction prompts, formula ids in discovery context) differ per run.
- Nodes on the same page are rendered in str(node_id) order, which is random per ingest,
  so node blocks are hashed as a sorted list. A truncated bundle whose cut point depends
  on that order will therefore miss rather than replay a response for different content.
Formula ids inside a recorded response are mapped back to the ids of the replaying run.
Failed calls are recorded too and re-raised with the same message on replay.

Replay only hits when the replaying run builds the same prompts. Nodes now carry the reading order the
parser emitted them in, bundles and prompts follow it, and a retry is keyed on a hash of the answer it
follows (retry_of) rather than on the wording of its feedback. Earlier, two things in the
pipeline can make that fail on an unchanged codebase, and show up as replay misses:
- small-document bundling in retrieval.py iterates sets of node UUIDs, so which prose and
  continuation nodes join which table bundle can differ between ingests;
- formula discovery runs after each document, so its context depends on completion order.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

from pydantic import BaseModel

UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
NODE_BLOCK_SEP = "\n\n--- [Node "
REPLAY_MODES = ("off", "record", "replay")


class LLMReplayMissError(RuntimeError):
    pass


class LLMReplayedError(RuntimeError):
    """Re-raises a recorded failure with the original message, so retry feedback matches."""


def normalize_prompt_context(text: str) -> str:
    replaced = UUID_RE.sub("<id>", text)
    head, *blocks = replaced.split(NODE_BLOCK_SEP)
    return NODE_BLOCK_SEP.join([head, *sorted(blocks)])


def normalize_formula_context(context: dict[str, Any]) -> tuple[str, dict[str, str]]:
    """Returns the canonical context text and a map of run UUID -> positional placeholder."""
    ctx = dict(context)
    ctx["existing_formulas"] = sorted(
        context.get("existing_formulas", []),
        key=lambda f: (
            str(f.get("target_metric_code")),
            str(f.get("expression")),
            str(f.get("status")),
            str(f.get("version")),
            str(f.get("name")),
        ),
    )
    text = json.dumps(ctx, sort_keys=True, default=str)
    mapping: dict[str, str] = {}
    for m in UUID_RE.finditer(text):
        mapping.setdefault(m.group(0).lower(), f"<id{len(mapping)}>")
    return UUID_RE.sub(lambda m: mapping[m.group(0).lower()], text), mapping


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class LLMReplayStore:
    def __init__(self, mode: str, directory: str) -> None:
        if mode not in REPLAY_MODES:
            raise ValueError(f"LLM_REPLAY_MODE must be one of {REPLAY_MODES}, got {mode!r}")
        self.mode = mode
        self.directory = Path(directory)
        if mode == "record":
            self.directory.mkdir(parents=True, exist_ok=True)
        elif mode == "replay" and not self.directory.is_dir():
            raise LLMReplayMissError(f"LLM replay directory {self.directory} does not exist")

    @staticmethod
    def request_key(key_parts: dict[str, Any]) -> str:
        return _sha256(json.dumps(key_parts, sort_keys=True, default=str))

    async def call(
        self,
        key_parts: dict[str, Any],
        response_model: type[BaseModel],
        do_call: Callable[[], Awaitable[tuple[BaseModel, dict[str, Any]]]],
        record_extra: dict[str, Any],
        id_mapping: dict[str, str] | None = None,
        alternatives: list[dict[str, Any]] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        key = self.request_key(key_parts)
        path = self.directory / f"{key}.json"
        mapping = id_mapping or {}

        if self.mode == "replay":
            for alt in alternatives or []:
                if path.exists():
                    break
                path = self.directory / f"{self.request_key(alt)}.json"
            if not path.exists():
                raise LLMReplayMissError(
                    f"LLM replay miss: no recorded response for {key_parts.get('kind')} "
                    f"tier={key_parts.get('tier')} key={key[:16]} "
                    f"({record_extra.get('filename', '')} bundle {record_extra.get('bundle_index', '-')})"
                )
            data = json.loads(path.read_text(encoding="utf-8"))
            if "error" in data:
                raise LLMReplayedError(data["error"]["message"])
            response_json = json.dumps(data["response"])
            if mapping:
                reverse = {placeholder: run_id for run_id, placeholder in mapping.items()}
                response_json = re.sub(
                    r"<id\d+>", lambda m: reverse.get(m.group(0), m.group(0)), response_json
                )
            result = response_model.model_validate_json(response_json)
            usage = dict(data.get("usage", {}))
            usage["model_used"] = f"replay/{usage.get('model_used', key_parts.get('model'))}"
            usage["cost_usd"] = 0.0
            return result, usage

        entry: dict[str, Any] = {
            "key": key,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "kind": key_parts.get("kind"),
            "model": key_parts.get("model"),
            "tier": key_parts.get("tier"),
            **record_extra,
        }
        try:
            result, usage = await do_call()
        except Exception as exc:
            # failures are part of what happened: the worker retries with str(exc) as feedback
            entry["error"] = {"type": type(exc).__name__, "message": str(exc)}
            self._write(path, entry)
            raise
        response_json = result.model_dump_json()
        if mapping:
            response_json = UUID_RE.sub(
                lambda m: mapping.get(m.group(0).lower(), m.group(0)), response_json
            )
        entry["response"] = json.loads(response_json)
        entry["usage"] = usage
        self._write(path, entry)
        return result, usage

    def _write(self, path: Path, entry: dict[str, Any]) -> None:
        fd, tmp = tempfile.mkstemp(dir=self.directory, prefix=".tmp-", suffix=".json")
        os.chmod(tmp, 0o644)  # mkstemp creates 0600; readers of the store run as another user
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(entry, fh, ensure_ascii=False, indent=1, default=str)
        os.replace(tmp, path)


def create_replay_store(mode: str | None, directory: str | None) -> LLMReplayStore | None:
    mode = (mode or "off").strip().lower()
    if mode == "off":
        return None
    return LLMReplayStore(mode, directory or "/cassettes")
