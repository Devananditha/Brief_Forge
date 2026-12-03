"""Phase 4 offline tests for SQLite WAL persistence layer."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from briefforge.agent.workspace import VirtualWorkspace
from briefforge.api.schemas import ActionAngle, BriefRequest, CitedPoint, ExecutiveBrief, SourceItem
from briefforge.storage.brief_db import BriefDatabase
from briefforge.tools.web_search import SourceRegistry


def _make_sample_artifacts() -> tuple[
    BriefRequest,
    ExecutiveBrief,
    list[dict],
    VirtualWorkspace,
    SourceRegistry,
    dict[str, float | int],
]:
    req = BriefRequest(
        company_name="Acme Robotics",
        company_domain="acmerobotics.io",
        goal_mode="SALES_PITCH",
        user_context="Selling fleet telemetry software.",
    )
    registry = SourceRegistry()
    s1 = registry.register(
        url="https://acmerobotics.io/news",
        title="Acme Series B",
        snippet="Raised $30M.",
        query_used="Acme news",
    )
    registry.register(
        url="https://acmerobotics.io/uncited",
        title="Uncited Page",
        snippet="Not referenced in final brief.",
        query_used="Acme blog",
    )
    registry.calls_made = 2

    brief = ExecutiveBrief(
        company_name="Acme Robotics",
        goal_mode="SALES_PITCH",
        executive_snapshot="Acme builds warehouse robotics.",
        recent_signals=[CitedPoint(claim="Acme raised $30M.", source_ids=["SRC-01"])],
        product_and_tech_footprint=[],
        operational_pain_points=[],
        tailored_action_angles=[
            ActionAngle(
                headline="Fleet Visibility",
                rationale="Monitor multi-site rollouts.",
                supporting_source_ids=["SRC-01"],
            ),
            ActionAngle(
                headline="Incident Triage",
                rationale="Cut robot MTTR.",
                supporting_source_ids=[],
            ),
        ],
        high_leverage_questions=["Q1?", "Q2?", "Q3?"],
        evidence_gaps=["Limited tech stack disclosures."],
        verified_sources=[
            SourceItem(
                source_id=s1.source_id,
                title=s1.title,
                url=s1.canonical_url,
                snippet=s1.snippet,
            )
        ],
    )
    todos = [
        {
            "todo_id": "t-1",
            "step_order": 1,
            "worker_track": "news_financials",
            "task_description": "Check funding news.",
            "status": "COMPLETED",
            "updated_at_utc": "2026-12-03T12:00:00+00:00",
        },
        {
            "todo_id": "t-2",
            "step_order": 2,
            "worker_track": "product_stack",
            "task_description": "Check tech stack.",
            "status": "COMPLETED",
            "updated_at_utc": "2026-12-03T12:00:01+00:00",
        },
    ]
    ws = VirtualWorkspace()
    ws.write_file("/workspace/news_signals.md", "- Raised $30M [SRC-01]", author="news_financials")
    metrics: dict[str, float | int] = {
        "total_latency_ms": 1234.5,
        "search_calls_used": 2,
        "unique_sources_indexed": 2,
        "verified_citations_in_brief": 1,
        "total_prompt_tokens": 500,
        "total_comp_tokens": 200,
        "estimated_cost_usd": 0.0015,
    }
    return req, brief, todos, ws, registry, metrics


def test_init_schema_enables_wal_foreign_keys_and_creates_all_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "test_briefforge.db"
    db = BriefDatabase(db_path)
    db.init_schema()

    with sqlite3.connect(str(db_path)) as conn:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        conn.execute("PRAGMA foreign_keys = ON;")
        fk_enabled = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

    assert str(journal_mode).lower() == "wal"
    assert fk_enabled == 1
    assert {
        "brief_runs",
        "brief_todos",
        "workspace_files",
        "source_citations",
        "eval_runs",
    }.issubset(tables)


def test_round_trip_save_completed_and_referenced_in_final(tmp_path: Path) -> None:
    db_path = tmp_path / "test_roundtrip.db"
    db = BriefDatabase(db_path)
    db.init_schema()

    req, brief, todos, ws, registry, metrics = _make_sample_artifacts()
    db.create_run("brief-001", req, planner_model="gemini/test", worker_model="groq/test")
    db.save_completed(
        brief_id="brief-001",
        req=req,
        brief=brief,
        todos=todos,
        workspace=ws,
        registry=registry,
        warnings=["Removed unverified citation reference 'SRC-99'."],
        metrics=metrics,
        planner_model="gemini/test",
        worker_model="groq/test",
    )

    detail = db.get_brief_detail("brief-001")
    assert detail is not None
    assert detail.status == "COMPLETED"
    assert detail.company_name == "Acme Robotics"
    assert detail.brief is not None
    assert detail.brief.executive_snapshot == brief.executive_snapshot
    assert len(detail.todos) == 2
    assert detail.workspace_files["/workspace/news_signals.md"] == "- Raised $30M [SRC-01]"
    assert detail.audit_warnings == ["Removed unverified citation reference 'SRC-99'."]
    assert detail.metrics["verified_citations_in_brief"] == 1
    assert detail.metrics["unique_sources_indexed"] == 2
    assert detail.metrics["total_latency_ms"] == 1234.5

    with sqlite3.connect(str(db_path)) as conn:
        rows = conn.execute(
            "SELECT source_id, referenced_in_final FROM source_citations "
            "WHERE brief_id = ? ORDER BY source_id ASC",
            ("brief-001",),
        ).fetchall()
    assert rows == [("SRC-01", 1), ("SRC-02", 0)]
    assert db.get_brief_detail("missing-id") is None


def test_list_briefs_descending_and_mark_failed(tmp_path: Path) -> None:
    db_path = tmp_path / "test_list.db"
    db = BriefDatabase(db_path)
    db.init_schema()

    req, brief, todos, ws, registry, metrics = _make_sample_artifacts()

    db.create_run("brief-first", req, planner_model="p", worker_model="w")
    db.save_completed(
        brief_id="brief-first",
        req=req,
        brief=brief,
        todos=todos,
        workspace=ws,
        registry=registry,
        warnings=[],
        metrics=metrics,
        planner_model="p",
        worker_model="w",
    )

    db.create_run("brief-second", req, planner_model="p", worker_model="w")
    db.mark_failed("brief-second", "Upstream rate limit exhausted")

    listed = db.list_briefs(limit=10)
    assert [item.brief_id for item in listed] == ["brief-second", "brief-first"]
    assert listed[0].status == "FAILED"
    assert listed[1].status == "COMPLETED"
    assert listed[1].verified_citations == 1

    failed_detail = db.get_brief_detail("brief-second")
    assert failed_detail is not None
    assert failed_detail.status == "FAILED"
    assert failed_detail.audit_warnings == ["Upstream rate limit exhausted"]
