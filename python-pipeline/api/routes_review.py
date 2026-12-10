from __future__ import annotations

import json
from typing import Any
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from pydantic import ValidationError

from extractor.facts import build_facts
from extractor.promoter import promote_bundle_to_core
from extractor.schemas import ExtractionBundleResult

router = APIRouter(prefix="/api/v1/review", tags=["review"])


class ApproveReviewRequest(BaseModel):
    reviewer: str = "human_reviewer"


@router.get("")
async def list_pending_reviews(request: Request) -> dict[str, Any]:
    pool = request.app.state.pool
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT rx.extraction_id::text, rx.doc_id::text, d.filename, rx.model_used,
                   rx.fallback_used, rx.math_verified, rx.formula_verified,
                   rx.validation_errors, rx.created_at
            FROM staging.raw_extractions rx
            JOIN staging.documents d ON d.doc_id = rx.doc_id
            WHERE rx.needs_human_review = TRUE AND rx.reviewed_at IS NULL
            ORDER BY rx.created_at DESC
            """
        )
    return {
        "items": [{**dict(r), "created_at": r["created_at"].isoformat()} for r in rows]
    }


@router.post("/{extraction_id}/approve")
async def approve_extraction(
    request: Request, extraction_id: UUID, body: ApproveReviewRequest
) -> dict[str, Any]:
    pool = request.app.state.pool
    embedder = request.app.state.embedder
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT * FROM staging.raw_extractions WHERE extraction_id = $1",
            extraction_id,
        )
        if not row:
            raise HTTPException(status_code=404, detail="Extraction not found")

        raw_data = row["raw_json"]
        if isinstance(raw_data, str):
            raw_data = json.loads(raw_data)
        try:
            bundle_result = ExtractionBundleResult.model_validate(raw_data)
        except ValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Extraction was recorded with an older response schema and cannot be promoted: {exc.error_count()} errors",
            ) from exc

        # A human approval is the check: every fact in the extraction is stored as reviewer-approved
        facts, _issues = build_facts(bundle_result)
        for f in facts:
            f.checks["reviewer"] = "passed"
        promo = await promote_bundle_to_core(
            conn=conn,
            embedder=embedder,
            doc_id=row["doc_id"],
            facts=[(f, extraction_id) for f in facts],
            tables=[(t, extraction_id, bool(row["math_verified"])) for t in bundle_result.tables],
            entities=bundle_result.entities,
        )
        await conn.execute(
            """
            UPDATE staging.raw_extractions
            SET needs_human_review = FALSE, reviewed_by = $2, reviewed_at = now()
            WHERE extraction_id = $1
            """,
            extraction_id,
            body.reviewer,
        )
    return {"extraction_id": str(extraction_id), "approved_by": body.reviewer, **promo}
