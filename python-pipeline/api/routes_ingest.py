from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request

router = APIRouter(prefix="/api/v1", tags=["ingest"])


SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".webp"}


def _collect_supported_files(dir_path: Path) -> list[Path]:
    return sorted(
        p
        for p in dir_path.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@router.post("/ingest")
async def ingest_documents(request: Request) -> dict[str, Any]:
    """Accepts multipart PDF uploads OR JSON {"directory_path": "..."} and enqueues jobs."""
    cfg = request.app.state.cfg
    pool = request.app.state.pool
    uploads_dir = Path(cfg.data_dir) / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    content_type = request.headers.get("content-type", "").lower()
    files_to_enqueue: list[tuple[str, bytes, str]] = []  # (filename, bytes, existing_path_or_empty)
    source_type = "upload"
    source_ref: str | None = None

    if "application/json" in content_type:
        body = await request.json()
        dir_path_str = body.get("directory_path")
        if not dir_path_str:
            raise HTTPException(status_code=400, detail="Missing 'directory_path' in JSON body")
        dir_path = Path(dir_path_str)
        if not dir_path.exists() or not dir_path.is_dir():
            raise HTTPException(status_code=404, detail=f"Directory not found: {dir_path_str}")
        source_type = "directory"
        source_ref = str(dir_path)
        for fpath in _collect_supported_files(dir_path):
            files_to_enqueue.append((fpath.name, fpath.read_bytes(), str(fpath)))
    elif "multipart/form-data" in content_type:
        form = await request.form(max_part_size=100 * 1024 * 1024)
        uploaded = form.getlist("files")
        if not uploaded:
            single = form.get("file")
            if single is not None:
                uploaded = [single]
        dir_path_str = form.get("directory_path")
        if uploaded:
            for item in uploaded:
                if hasattr(item, "read"):
                    data = await item.read()
                    fname = getattr(item, "filename", None) or "document.pdf"
                    files_to_enqueue.append((fname, data, ""))
        elif isinstance(dir_path_str, str) and dir_path_str:
            dir_path = Path(dir_path_str)
            if not dir_path.exists() or not dir_path.is_dir():
                raise HTTPException(status_code=404, detail=f"Directory not found: {dir_path_str}")
            source_type = "directory"
            source_ref = str(dir_path)
            for fpath in _collect_supported_files(dir_path):
                files_to_enqueue.append((fpath.name, fpath.read_bytes(), str(fpath)))
    else:
        raise HTTPException(
            status_code=415,
            detail="Send multipart/form-data with 'files' or JSON {'directory_path': '...'}",
        )

    if not files_to_enqueue:
        raise HTTPException(status_code=400, detail="No PDF or image files provided to ingest")

    async with pool.acquire() as conn:
        batch_id: UUID = await conn.fetchval(
            """
            INSERT INTO staging.batches (source_type, source_ref, total_files)
            VALUES ($1, $2, $3)
            RETURNING batch_id
            """,
            source_type,
            source_ref,
            len(files_to_enqueue),
        )

        enqueued_ids: list[str] = []
        skipped_hashes: list[str] = []

        for fname, raw_bytes, existing_path in files_to_enqueue:
            fhash = _sha256_bytes(raw_bytes)
            existing = await conn.fetchrow(
                "SELECT doc_id, status FROM staging.documents WHERE file_hash = $1",
                fhash,
            )
            if existing:
                skipped_hashes.append(fhash)
                continue

            if existing_path:
                target_path = existing_path
            else:
                safe_name = Path(fname).name
                dest = uploads_dir / f"{fhash[:16]}_{safe_name}"
                dest.write_bytes(raw_bytes)
                target_path = str(dest)

            doc_id: UUID = await conn.fetchval(
                """
                INSERT INTO staging.documents (batch_id, file_hash, filename, file_path, status)
                VALUES ($1, $2, $3, $4, 'pending')
                RETURNING doc_id
                """,
                batch_id,
                fhash,
                Path(fname).name,
                target_path,
            )
            enqueued_ids.append(str(doc_id))

    return {
        "batch_id": str(batch_id),
        "total_submitted": len(files_to_enqueue),
        "enqueued_count": len(enqueued_ids),
        "skipped_count": len(skipped_hashes),
        "doc_ids": enqueued_ids,
    }


@router.get("/batches/{batch_id}")
async def get_batch_status(request: Request, batch_id: UUID) -> dict[str, Any]:
    pool = request.app.state.pool
    async with pool.acquire() as conn:
        batch = await conn.fetchrow(
            "SELECT * FROM staging.batches WHERE batch_id = $1",
            batch_id,
        )
        if not batch:
            raise HTTPException(status_code=404, detail="Batch not found")
        docs = await conn.fetch(
            """
            SELECT doc_id::text, filename, file_hash, page_count, status, error_log, updated_at
            FROM staging.documents
            WHERE batch_id = $1
            ORDER BY created_at ASC
            """,
            batch_id,
        )

    counts: dict[str, int] = {}
    doc_list = []
    for d in docs:
        counts[d["status"]] = counts.get(d["status"], 0) + 1
        item = dict(d)
        item["updated_at"] = item["updated_at"].isoformat()
        doc_list.append(item)

    return {
        "batch_id": str(batch_id),
        "source_type": batch["source_type"],
        "total_files": batch["total_files"],
        "status_counts": counts,
        "documents": doc_list,
    }


@router.get("/jobs/{doc_id}")
async def get_job_status(request: Request, doc_id: UUID) -> dict[str, Any]:
    pool = request.app.state.pool
    async with pool.acquire() as conn:
        doc = await conn.fetchrow(
            "SELECT * FROM staging.documents WHERE doc_id = $1",
            doc_id,
        )
        if not doc:
            raise HTTPException(status_code=404, detail="Document job not found")

        node_counts = await conn.fetch(
            "SELECT node_type, COUNT(*) AS cnt FROM staging.nodes WHERE doc_id = $1 GROUP BY node_type",
            doc_id,
        )
        extractions = await conn.fetch(
            """
            SELECT extraction_id::text, model_used, fallback_used, math_verified,
                   formula_verified, needs_human_review, validation_errors, created_at
            FROM staging.raw_extractions
            WHERE doc_id = $1
            ORDER BY created_at ASC
            """,
            doc_id,
        )

    return {
        "doc_id": str(doc_id),
        "filename": doc["filename"],
        "file_hash": doc["file_hash"],
        "page_count": doc["page_count"],
        "status": doc["status"],
        "attempt_count": doc["attempt_count"],
        "error_log": doc["error_log"],
        "node_counts": {r["node_type"]: r["cnt"] for r in node_counts},
        "extractions": [
            {**dict(e), "created_at": e["created_at"].isoformat()} for e in extractions
        ],
    }
