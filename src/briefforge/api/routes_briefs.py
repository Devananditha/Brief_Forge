"""FastAPI REST and SSE routes for BriefForge account brief generation."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from briefforge.agent.orchestrator import OrchestrationResult
from briefforge.agent.workspace import VirtualWorkspace
from briefforge.api.schemas import (
    BriefCreateResponse,
    BriefDetailResponse,
    BriefListItem,
    BriefRequest,
    ExecutiveBrief,
    RunStatus,
)
from briefforge.storage.brief_db import BriefDatabase
from briefforge.tools.web_search import SourceRegistry
from briefforge.verifier.exporter import render_html, render_markdown
from configs.settings import Settings

logger = logging.getLogger(__name__)

router = APIRouter()


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "account"


def _get_client_ip(request: Request) -> str:
    """Resolve client IP from X-Forwarded-For (first hop) or request.client.host."""
    xff = request.headers.get("X-Forwarded-For", "").strip()
    if xff:
        first_hop = xff.split(",", 1)[0].strip()
        if first_hop:
            return first_hop
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _get_pruned_ip_usage(app_state: Any, client_ip: str) -> list[float]:
    """Return rolling 24-hour request timestamps for `client_ip`, pruning stale entries."""
    cutoff = time.time() - 86_400.0
    ip_usage: dict[str, list[float]] | None = getattr(app_state, "ip_usage", None)
    if ip_usage is None:
        ip_usage = {}
        app_state.ip_usage = ip_usage
    recent = [ts for ts in ip_usage.get(client_ip, []) if ts > cutoff]
    ip_usage[client_ip] = recent
    return recent


def _sanitize_error_detail(detail: str, secrets: list[str]) -> str:
    sanitized = detail
    for secret in secrets:
        if secret:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    return sanitized


def _unpack_orchestration_result(
    result: OrchestrationResult | tuple[Any, ...],
) -> tuple[
    ExecutiveBrief,
    list[dict[str, Any]],
    VirtualWorkspace,
    SourceRegistry,
    list[str],
    dict[str, float | int],
    RunStatus,
]:
    if isinstance(result, OrchestrationResult):
        return (
            result.brief,
            result.todos,
            result.workspace,
            result.registry,
            result.warnings,
            result.metrics,
            result.status,
        )
    if len(result) == 7:
        brief, todos, workspace, registry, warnings, metrics, status = result
        return brief, todos, workspace, registry, warnings, metrics, status
    if len(result) == 6:
        brief, todos, workspace, registry, warnings, metrics = result
        inferred_partial = any(
            "No verifiable public findings retrieved" in content
            for content in workspace.get_files_dict().values()
        )
        status: RunStatus = "PARTIAL_COMPLETED" if inferred_partial else "COMPLETED"
        return brief, todos, workspace, registry, warnings, metrics, status
    raise TypeError(f"Unexpected orchestrator return shape of length {len(result)}.")


async def _execute_brief_run(
    brief_id: str,
    req: BriefRequest,
    app_state: Any,
    queue: asyncio.Queue[tuple[str, dict[str, Any]] | None],
    tavily_api_key_override: str | None = None,
    llm_api_key_overrides: dict[str, str] | None = None,
) -> None:
    settings: Settings = app_state.settings
    db: BriefDatabase = app_state.db
    orchestrator = app_state.orchestrator
    completed_payload: dict[str, Any] | None = None
    secrets = [
        tavily_api_key_override or "",
        *(llm_api_key_overrides.values() if llm_api_key_overrides else ()),
    ]

    async def on_event(event_type: str, payload: dict[str, Any]) -> None:
        nonlocal completed_payload
        enriched = {**payload, "brief_id": brief_id}
        if event_type == "plan_created":
            db.update_status(brief_id, "RESEARCHING")
        elif event_type == "synthesis_started":
            db.update_status(brief_id, "SYNTHESIZING")
        elif event_type == "completed":
            # Buffer terminal event until DB persistence completes so GET /briefs/{id} sees final state.
            completed_payload = enriched
            return
        await queue.put((event_type, enriched))

    try:
        if tavily_api_key_override is not None or llm_api_key_overrides is not None:
            raw_result = await orchestrator.generate_brief(
                req,
                on_event=on_event,
                tavily_api_key_override=tavily_api_key_override,
                llm_api_key_overrides=llm_api_key_overrides,
            )
        else:
            raw_result = await orchestrator.generate_brief(req, on_event=on_event)
        brief, todos, workspace, registry, warnings, metrics, final_status = (
            _unpack_orchestration_result(raw_result)
        )
        db.save_completed(
            brief_id=brief_id,
            req=req,
            brief=brief,
            todos=todos,
            workspace=workspace,
            registry=registry,
            warnings=warnings,
            metrics=metrics,
            planner_model=settings.planner_model,
            worker_model=settings.worker_model,
            status=final_status,
        )
        terminal = (
            completed_payload
            if completed_payload is not None
            else {"brief_id": brief_id, "status": final_status, "metrics": metrics}
        )
        await queue.put(("completed", terminal))
    except Exception as exc:
        logger.exception("Brief run %s failed", brief_id)
        detail = _sanitize_error_detail(f"{type(exc).__name__}: {exc}", secrets)
        try:
            db.mark_failed(brief_id, detail)
        except Exception:
            logger.exception("Failed to mark brief %s as FAILED in DB", brief_id)
        await queue.put(("error", {"brief_id": brief_id, "detail": detail}))
    finally:
        await queue.put(None)
        app_state.event_queues.pop(brief_id, None)


def _format_sse(event_type: str, payload: dict[str, Any]) -> str:
    return f"event: {event_type}\ndata: {json.dumps(payload)}\n\n"


@router.get("/health")
async def health_check(request: Request) -> Response:
    """Return service health, DB connectivity, and boolean provider config flags."""
    settings: Settings = request.app.state.settings
    db: BriefDatabase = request.app.state.db

    db_ok = False
    try:
        db_ok = db.ping()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Health check DB ping failed: %s", exc)

    llm_configured = bool(
        settings.gemini_api_key or settings.groq_api_key or settings.openai_api_key
    )
    payload = {
        "status": "ok" if db_ok else "degraded",
        "db_ok": db_ok,
        "llm_configured": llm_configured,
        "tavily_configured": bool(settings.tavily_api_key),
        "planner_model": settings.planner_model,
        "worker_model": settings.worker_model,
    }
    status_code = 200 if db_ok else 503
    return JSONResponse(status_code=status_code, content=payload)


@router.get("/api/v1/quota")
async def get_demo_quota(request: Request) -> dict[str, int]:
    """Return rolling 24-hour free demo quota usage for the caller's IP."""
    settings: Settings = request.app.state.settings
    limit = settings.demo_max_briefs_per_ip_per_day
    client_ip = _get_client_ip(request)
    recent = _get_pruned_ip_usage(request.app.state, client_ip)
    used = len(recent)
    return {"limit": limit, "used": used, "remaining": max(0, limit - used)}


@router.post("/api/v1/briefs", status_code=202, response_model=BriefCreateResponse)
async def create_brief(
    req: BriefRequest,
    request: Request,
    response: Response,
) -> BriefCreateResponse:
    """Validate BriefRequest, check BYOK headers or demo IP quota, and dispatch run."""
    settings: Settings = request.app.state.settings
    db: BriefDatabase = request.app.state.db

    tavily_key = request.headers.get("X-Tavily-Key", "").strip()
    gemini_key = request.headers.get("X-Gemini-Key", "").strip()
    groq_key = request.headers.get("X-Groq-Key", "").strip()

    llm_overrides: dict[str, str] = {}
    if gemini_key:
        llm_overrides["gemini"] = gemini_key
    if groq_key:
        llm_overrides["groq"] = groq_key

    has_tavily = bool(tavily_key)
    has_any_llm = bool(llm_overrides)
    if has_tavily != has_any_llm:
        raise HTTPException(
            status_code=400,
            detail=(
                "Partial BYOK headers are invalid: BYOK requires both X-Tavily-Key "
                "and at least one LLM key (X-Gemini-Key or X-Groq-Key)."
            ),
        )

    is_byok = has_tavily and has_any_llm
    if is_byok:
        response.headers["X-Demo-Remaining"] = "unlimited"
    else:
        limit = settings.demo_max_briefs_per_ip_per_day
        client_ip = _get_client_ip(request)
        recent = _get_pruned_ip_usage(request.app.state, client_ip)
        if len(recent) >= limit:
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Free demo quota reached ({limit}/day). Enter your own Tavily + "
                    "Gemini or Groq API keys in the BYOK drawer to run unlimited briefs."
                ),
            )
        recent.append(time.time())
        remaining = max(0, limit - len(recent))
        response.headers["X-Demo-Remaining"] = str(remaining)

    brief_id = str(uuid.uuid4())
    db.create_run(
        brief_id=brief_id,
        req=req,
        planner_model=settings.planner_model,
        worker_model=settings.worker_model,
    )

    queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
    request.app.state.event_queues[brief_id] = queue

    task = asyncio.create_task(
        _execute_brief_run(
            brief_id=brief_id,
            req=req,
            app_state=request.app.state,
            queue=queue,
            tavily_api_key_override=tavily_key if is_byok else None,
            llm_api_key_overrides=llm_overrides if is_byok else None,
        )
    )
    request.app.state.background_tasks.add(task)
    task.add_done_callback(request.app.state.background_tasks.discard)

    return BriefCreateResponse(
        brief_id=brief_id,
        status="PLANNING",
        stream_url=f"/api/v1/briefs/{brief_id}/stream",
    )


@router.get("/api/v1/briefs/{brief_id}/stream")
async def stream_brief(brief_id: str, request: Request) -> StreamingResponse:
    """Stream live SSE progress events for a running or recently completed brief."""
    db: BriefDatabase = request.app.state.db
    queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] | None = (
        request.app.state.event_queues.get(brief_id)
    )

    if queue is not None:

        async def live_stream() -> AsyncIterator[str]:
            while True:
                item = await queue.get()
                if item is None:
                    break
                event_type, payload = item
                yield _format_sse(event_type, payload)

        return StreamingResponse(
            live_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    detail = db.get_brief_detail(brief_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Brief stream not found.")

    if detail.status in ("COMPLETED", "PARTIAL_COMPLETED"):

        async def completed_replay() -> AsyncIterator[str]:
            yield _format_sse(
                "completed",
                {"brief_id": brief_id, "status": detail.status, "metrics": detail.metrics},
            )

        return StreamingResponse(
            completed_replay(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )

    if detail.status == "FAILED":
        err_msg = detail.audit_warnings[0] if detail.audit_warnings else "Brief run failed."

        async def failed_replay() -> AsyncIterator[str]:
            yield _format_sse("error", {"brief_id": brief_id, "detail": err_msg})

        return StreamingResponse(
            failed_replay(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )

    raise HTTPException(status_code=404, detail="Brief stream is no longer active.")


@router.get("/api/v1/briefs", response_model=list[BriefListItem])
async def list_briefs(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
) -> list[BriefListItem]:
    """Return persisted brief runs ordered newest-first."""
    db: BriefDatabase = request.app.state.db
    return db.list_briefs(limit=limit)


@router.get("/api/v1/briefs/{brief_id}", response_model=BriefDetailResponse)
async def get_brief_detail(brief_id: str, request: Request) -> BriefDetailResponse:
    """Return full detail for a persisted brief run."""
    db: BriefDatabase = request.app.state.db
    detail = db.get_brief_detail(brief_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Brief not found.")
    return detail


@router.get("/api/v1/briefs/{brief_id}/export")
async def export_brief(
    brief_id: str,
    request: Request,
    format: str = Query(default="md"),
) -> Response:
    """Export a completed brief as downloadable Markdown or printable 1-page HTML."""
    fmt = format.strip().lower()
    if fmt not in ("md", "html"):
        raise HTTPException(
            status_code=400,
            detail="Unsupported export format. Expected 'md' or 'html'.",
        )

    db: BriefDatabase = request.app.state.db
    detail = db.get_brief_detail(brief_id)
    if detail is None or detail.brief is None:
        raise HTTPException(status_code=404, detail="Completed brief not found.")

    slug = _slugify(detail.company_name)
    if fmt == "md":
        content = render_markdown(detail.brief, user_context=detail.user_context)
        return Response(
            content=content,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{slug}_brief.md"'},
        )

    html_body = render_html(detail.brief, user_context=detail.user_context)
    return Response(content=html_body, media_type="text/html; charset=utf-8")
