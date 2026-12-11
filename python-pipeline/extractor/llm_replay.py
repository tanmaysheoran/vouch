"""Key LLM responses by their request, with stable references for transient IDs."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable
from weakref import WeakValueDictionary

from pydantic import BaseModel

UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
NODE_HEADER_ID = re.compile(rf"(?m)(^--- \[Node ){UUID_RE.pattern}(?= \| Page )")
REPLAY_MODES = ("off", "record", "replay")


class LLMReplayMissError(RuntimeError):
    pass


class LLMReplayedError(RuntimeError):
    """Re-raises a recorded failure with the original message, so retry feedback matches."""


def normalize_prompt_context(text: str) -> str:
    return NODE_HEADER_ID.sub(r"\1<id>", text)


def normalize_formula_context(context: dict[str, Any]) -> tuple[str, dict[str, str]]:
    """Returns the canonical context text and a map of run UUID -> positional placeholder."""
    ctx = dict(context)
    mapping: dict[str, str] = {}
    formulas = []
    for formula in sorted(
        context.get("existing_formulas", []),
        key=lambda f: json.dumps({k: v for k, v in f.items() if k != "formula_id"}, sort_keys=True),
    ):
        row = dict(formula)
        if "formula_id" in row:
            ref = f"<id{len(mapping)}>"
            mapping[row["formula_id"].lower()] = ref
            row["formula_id"] = ref
        formulas.append(row)
    ctx["existing_formulas"] = formulas
    return json.dumps(ctx, sort_keys=True, default=str, ensure_ascii=False), mapping


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class LLMReplayStore:
    def __init__(self, mode: str, directory: str) -> None:
        if mode not in REPLAY_MODES:
            raise ValueError(f"LLM_REPLAY_MODE must be one of {REPLAY_MODES}, got {mode!r}")
        self.mode = mode
        self.directory = Path(directory)
        self._recording: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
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
            return self._read(path, response_model, mapping, key_parts.get("model"))

        lock = self._recording.setdefault(key, asyncio.Lock())
        async with lock:
            if path.exists():
                return self._read(path, response_model, mapping, key_parts.get("model"))
            return await self._record(path, key, key_parts, response_model, do_call,
                                      record_extra, mapping)

    async def _record(self, path, key, key_parts, response_model, do_call, record_extra, mapping):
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
            if not self._write(path, entry):
                return self._read(path, response_model, mapping, key_parts.get("model"))
            raise
        response_json = result.model_dump_json()
        if mapping:
            response_json = UUID_RE.sub(
                lambda m: mapping.get(m.group(0).lower(), m.group(0)), response_json
            )
        entry["response"] = json.loads(response_json)
        entry["usage"] = usage
        if not self._write(path, entry):
            return self._read(path, response_model, mapping, key_parts.get("model"))
        return result, usage

    def _read(self, path: Path, response_model: type[BaseModel], mapping: dict[str, str],
              model: str | None) -> tuple[Any, dict[str, Any]]:
        data = json.loads(path.read_text(encoding="utf-8"))
        if "error" in data:
            raise LLMReplayedError(data["error"]["message"])
        response_json = json.dumps(data["response"])
        if mapping:
            reverse = {placeholder: run_id for run_id, placeholder in mapping.items()}
            response_json = re.sub(r"<id\d+>", lambda m: reverse.get(m.group(0), m.group(0)), response_json)
        usage = dict(data.get("usage", {}))
        usage["cost_usd"] = 0.0
        if self.mode == "replay":
            usage["model_used"] = f"replay/{usage.get('model_used', model)}"
        return response_model.model_validate_json(response_json), usage

    def _write(self, path: Path, entry: dict[str, Any]) -> bool:
        with tempfile.NamedTemporaryFile(dir=self.directory, prefix=".tmp-", mode="w", encoding="utf-8") as fh:
            json.dump(entry, fh, ensure_ascii=False, indent=1, default=str)
            fh.flush()
            os.chmod(fh.name, 0o644)
            try:
                os.link(fh.name, path)
            except FileExistsError:
                return False
        return True


def create_replay_store(mode: str | None, directory: str | None) -> LLMReplayStore | None:
    mode = (mode or "off").strip().lower()
    if mode == "off":
        return None
    return LLMReplayStore(mode, directory or "/cassettes")
