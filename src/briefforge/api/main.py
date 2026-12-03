"""FastAPI application factory and UI entry point for BriefForge."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from briefforge.agent.orchestrator import BriefForgeOrchestrator
from briefforge.api.routes_briefs import router as briefs_router
from briefforge.api.routes_eval import router as eval_router
from briefforge.storage.brief_db import BriefDatabase
from configs.settings import Settings, get_settings


def _resolve_ui_file(filename: str) -> Path:
    """Resolve UI HTML file from cwd or package-relative path for container safety."""
    candidates = [
        Path.cwd() / "ui" / filename,
        Path(__file__).resolve().parents[3] / "ui" / filename,
        Path(__file__).resolve().parent.parent / "ui" / filename,
    ]
    for path in candidates:
        if path.is_file():
            return path
    return candidates[1]


def _parse_allowed_origins(raw: str) -> list[str]:
    cleaned = (raw or "").strip()
    if not cleaned or cleaned == "*":
        return ["*"]
    origins = [item.strip() for item in cleaned.split(",") if item.strip()]
    return origins or ["*"]


def create_app(
    settings: Settings | None = None,
    db: BriefDatabase | None = None,
    orchestrator: Any | None = None,
) -> FastAPI:
    """Construct the FastAPI app with injectable settings, DB, and orchestrator."""
    active_settings = settings if settings is not None else get_settings()
    active_db = db if db is not None else BriefDatabase(active_settings.db_path)
    active_orchestrator = (
        orchestrator
        if orchestrator is not None
        else BriefForgeOrchestrator(settings=active_settings)
    )

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        active_db.init_schema()
        fastapi_app.state.event_queues = {}
        fastapi_app.state.background_tasks = set()
        fastapi_app.state.ip_usage = {}
        yield
        pending = list(fastapi_app.state.background_tasks)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    fastapi_app = FastAPI(
        title="BriefForge API",
        version="0.1.0",
        description="Goal-Conditioned Account Intelligence & Pitch Brief Generator",
        lifespan=lifespan,
    )
    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=_parse_allowed_origins(active_settings.allowed_origins),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["X-Tavily-Key", "X-Gemini-Key", "X-Groq-Key", "Content-Type"],
        expose_headers=["X-Demo-Remaining"],
    )
    fastapi_app.state.settings = active_settings
    fastapi_app.state.db = active_db
    fastapi_app.state.orchestrator = active_orchestrator
    fastapi_app.state.event_queues = {}
    fastapi_app.state.background_tasks = set()
    fastapi_app.state.ip_usage = {}

    @fastapi_app.get("/", include_in_schema=False)
    async def serve_landing() -> FileResponse:
        landing_path = _resolve_ui_file("landing.html")
        target = landing_path if landing_path.is_file() else _resolve_ui_file("index.html")
        return FileResponse(target, media_type="text/html; charset=utf-8")

    @fastapi_app.get("/app", include_in_schema=False)
    async def serve_ui() -> FileResponse:
        return FileResponse(_resolve_ui_file("index.html"), media_type="text/html; charset=utf-8")

    fastapi_app.include_router(briefs_router)
    fastapi_app.include_router(eval_router)
    return fastapi_app


app = create_app()
