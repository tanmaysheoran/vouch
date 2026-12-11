"""Per-text embedding cassettes. A replay never constructs a live backend."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Awaitable, Callable


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EmbeddingCassette:
    def __init__(self, mode: str, root: Path, provider: str, endpoint: str,
                 model: str, dimensions: int) -> None:
        self.replay = mode == "replay"
        namespace = digest(json.dumps([provider, endpoint, model, dimensions]))
        # Rust records f32s; Python retains the precision it received from the backend.
        self.directory = root / "embeddings-v1" / "python" / namespace
        self.dimensions = dimensions

    def _read(self, path: Path) -> list[float] | None:
        try:
            vector = json.loads(path.read_bytes())
        except FileNotFoundError:
            if self.replay:
                raise RuntimeError(f"Embedding replay miss: {path.relative_to(self.directory.parent.parent)}") from None
            return None
        if not isinstance(vector, list) or not self._valid(vector):
            raise ValueError(f"Invalid embedding cassette vector: {path.name}")
        return vector

    def _valid(self, vector: list[float]) -> bool:
        return (bool(vector) and (not self.dimensions or len(vector) == self.dimensions)
                and all(type(value) in (int, float) and math.isfinite(value) for value in vector))

    def _lookup(self, paths: dict[Path, str]) -> dict[Path, list[float] | None]:
        return {path: self._read(path) for path in paths}

    def _publish(self, missing: list[Path], vectors: list[list[float]]) -> list[list[float]]:
        if len(vectors) != len(missing) or not all(self._valid(vec) for vec in vectors):
            raise ValueError("Embedding backend returned invalid vectors; no cassette entries written")
        self.directory.mkdir(parents=True, exist_ok=True)
        published = []
        for path, vector in zip(missing, vectors):
            with tempfile.NamedTemporaryFile(dir=self.directory) as tmp:
                tmp.write(json.dumps(vector, allow_nan=False, separators=(",", ":")).encode())
                tmp.flush()
                os.chmod(tmp.name, 0o644)
                try:
                    os.link(tmp.name, path)
                except FileExistsError:
                    vector = self._read(path)
            published.append(vector)
        return published

    async def embed(
        self, texts: list[str], live: Callable[[list[str]], Awaitable[list[list[float]]]] | None
    ) -> list[list[float]]:
        if not texts:
            return []
        keys = [self.directory / f"{digest(text)}.json" for text in texts]
        unique = dict(zip(keys, texts))
        vectors = await asyncio.to_thread(self._lookup, unique)
        missing = [path for path, vector in vectors.items() if vector is None]
        if missing:
            assert live is not None and not self.replay
            fetched = await live([unique[path] for path in missing])
            published = await asyncio.to_thread(self._publish, missing, fetched)
            vectors.update(zip(missing, published))
        return [vectors[key] for key in keys]
