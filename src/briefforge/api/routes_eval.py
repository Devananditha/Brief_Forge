"""FastAPI routes for evaluation receipts and summary metrics."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request

from briefforge.storage.brief_db import BriefDatabase

router = APIRouter()


@router.get("/api/v1/eval/runs")
async def list_eval_runs(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
) -> list[dict[str, Any]]:
    """Return persisted evaluation run receipts ordered newest-first."""
    db: BriefDatabase = request.app.state.db
    return db.list_eval_runs(limit=limit)


@router.get("/api/v1/eval/summary")
async def get_eval_summary(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    """Return recent evaluation runs and the latest receipt summary."""
    db: BriefDatabase = request.app.state.db
    runs = db.list_eval_runs(limit=limit)
    return {"total_runs": len(runs), "latest": runs[0] if runs else None, "runs": runs}
