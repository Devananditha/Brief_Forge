"""SQLite WAL persistence layer for BriefForge runs, todos, workspace files, and citations."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from briefforge.agent.workspace import VirtualWorkspace
from briefforge.api.schemas import (
    BriefDetailResponse,
    BriefListItem,
    BriefRequest,
    ExecutiveBrief,
    RunStatus,
)
from briefforge.tools.web_search import SourceRegistry

SCHEMA_DDL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS brief_runs (
    brief_id            TEXT PRIMARY KEY,
    created_at_utc      TEXT NOT NULL,
    completed_at_utc    TEXT,
    company_name        TEXT NOT NULL,
    company_domain      TEXT,
    goal_mode           TEXT NOT NULL CHECK (
        goal_mode IN ('SALES_PITCH', 'CONSULTING_PROPOSAL', 'INTERVIEW_PREP')
    ),
    user_context        TEXT NOT NULL,
    status              TEXT NOT NULL CHECK (
        status IN ('PLANNING', 'RESEARCHING', 'SYNTHESIZING', 'COMPLETED', 'PARTIAL_COMPLETED', 'FAILED')
    ),
    planner_model       TEXT NOT NULL,
    worker_model        TEXT NOT NULL,
    final_brief_json    TEXT,
    audit_warnings_json TEXT NOT NULL DEFAULT '[]',
    total_latency_ms    REAL DEFAULT 0.0,
    search_calls_used   INTEGER DEFAULT 0,
    total_prompt_tokens INTEGER DEFAULT 0,
    total_comp_tokens   INTEGER DEFAULT 0,
    estimated_cost_usd  REAL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS brief_todos (
    todo_id             TEXT PRIMARY KEY,
    brief_id            TEXT NOT NULL REFERENCES brief_runs(brief_id) ON DELETE CASCADE,
    step_order          INTEGER NOT NULL,
    worker_track        TEXT NOT NULL,
    task_description    TEXT NOT NULL,
    status              TEXT NOT NULL CHECK (
        status IN ('PENDING', 'IN_PROGRESS', 'COMPLETED', 'SKIPPED')
    ),
    updated_at_utc      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS workspace_files (
    file_id             INTEGER PRIMARY KEY AUTOINCREMENT,
    brief_id            TEXT NOT NULL REFERENCES brief_runs(brief_id) ON DELETE CASCADE,
    file_path           TEXT NOT NULL,
    author_worker       TEXT NOT NULL,
    content_md          TEXT NOT NULL,
    token_estimate      INTEGER NOT NULL,
    created_at_utc      TEXT NOT NULL,
    UNIQUE (brief_id, file_path)
);

CREATE TABLE IF NOT EXISTS source_citations (
    brief_id            TEXT NOT NULL REFERENCES brief_runs(brief_id) ON DELETE CASCADE,
    source_id           TEXT NOT NULL,
    canonical_url       TEXT NOT NULL,
    title               TEXT NOT NULL,
    snippet             TEXT NOT NULL,
    query_used          TEXT NOT NULL,
    referenced_in_final INTEGER NOT NULL DEFAULT 0 CHECK (referenced_in_final IN (0, 1)),
    PRIMARY KEY (brief_id, source_id)
);

CREATE TABLE IF NOT EXISTS eval_runs (
    eval_run_id         TEXT PRIMARY KEY,
    executed_at_utc     TEXT NOT NULL,
    system_variant      TEXT NOT NULL,
    total_cases         INTEGER NOT NULL,
    mean_correctness    REAL NOT NULL,
    mean_groundedness   REAL NOT NULL,
    mean_goal_relevance REAL NOT NULL,
    mean_retrieval_rel  REAL NOT NULL,
    schema_compliance   REAL NOT NULL,
    p95_latency_ms      REAL NOT NULL,
    promotion_status    TEXT NOT NULL CHECK (
        promotion_status IN ('BASELINE', 'PROMOTED', 'NOT_PROMOTED')
    )
);

CREATE INDEX IF NOT EXISTS idx_brief_runs_created ON brief_runs(created_at_utc DESC);
CREATE INDEX IF NOT EXISTS idx_brief_todos_run ON brief_todos(brief_id, step_order);
"""


class BriefDatabase:
    """Parameterized SQLite WAL persistence manager for BriefForge."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        if self.db_path.parent and str(self.db_path.parent) != ".":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def init_schema(self) -> None:
        """Initialize all tables and indexes in WAL mode with foreign keys enabled."""
        with self._connect() as conn:
            conn.executescript(SCHEMA_DDL)

    def ping(self) -> bool:
        """Verify SQLite database connectivity."""
        with self._connect() as conn:
            conn.execute("SELECT 1;").fetchone()
        return True

    def create_run(
        self,
        brief_id: str,
        req: BriefRequest,
        planner_model: str,
        worker_model: str,
    ) -> None:
        """Insert a new brief run row in PLANNING status."""
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO brief_runs (
                    brief_id, created_at_utc, company_name, company_domain,
                    goal_mode, user_context, status, planner_model, worker_model
                ) VALUES (?, ?, ?, ?, ?, ?, 'PLANNING', ?, ?)
                """,
                (
                    brief_id,
                    now,
                    req.company_name,
                    req.company_domain,
                    req.goal_mode,
                    req.user_context,
                    planner_model,
                    worker_model,
                ),
            )

    def update_status(self, brief_id: str, status: RunStatus) -> None:
        """Update the execution status of an existing brief run."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE brief_runs SET status = ? WHERE brief_id = ?",
                (status, brief_id),
            )

    def save_completed(
        self,
        brief_id: str,
        req: BriefRequest,
        brief: ExecutiveBrief,
        todos: list[dict[str, Any]],
        workspace: VirtualWorkspace,
        registry: SourceRegistry,
        warnings: list[str],
        metrics: dict[str, float | int],
        planner_model: str,
        worker_model: str,
        status: RunStatus = "COMPLETED",
    ) -> None:
        """Persist completed brief JSON, todos, workspace notes, citations, and telemetry."""
        now = datetime.now(UTC).isoformat()
        cited_ids = {src.source_id for src in brief.verified_sources}

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO brief_runs (
                    brief_id, created_at_utc, completed_at_utc, company_name, company_domain,
                    goal_mode, user_context, status, planner_model, worker_model,
                    final_brief_json, audit_warnings_json, total_latency_ms,
                    search_calls_used, total_prompt_tokens, total_comp_tokens,
                    estimated_cost_usd
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(brief_id) DO UPDATE SET
                    completed_at_utc = excluded.completed_at_utc,
                    status = excluded.status,
                    final_brief_json = excluded.final_brief_json,
                    audit_warnings_json = excluded.audit_warnings_json,
                    total_latency_ms = excluded.total_latency_ms,
                    search_calls_used = excluded.search_calls_used,
                    total_prompt_tokens = excluded.total_prompt_tokens,
                    total_comp_tokens = excluded.total_comp_tokens,
                    estimated_cost_usd = excluded.estimated_cost_usd
                """,
                (
                    brief_id,
                    now,
                    now,
                    req.company_name,
                    req.company_domain,
                    req.goal_mode,
                    req.user_context,
                    status,
                    planner_model,
                    worker_model,
                    brief.model_dump_json(),
                    json.dumps(warnings),
                    float(metrics.get("total_latency_ms", 0.0)),
                    int(metrics.get("search_calls_used", registry.calls_made)),
                    int(metrics.get("total_prompt_tokens", 0)),
                    int(metrics.get("total_comp_tokens", 0)),
                    float(metrics.get("estimated_cost_usd", 0.0)),
                ),
            )

            conn.execute("DELETE FROM brief_todos WHERE brief_id = ?", (brief_id,))
            conn.executemany(
                """
                INSERT INTO brief_todos (
                    todo_id, brief_id, step_order, worker_track,
                    task_description, status, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        str(todo["todo_id"]),
                        brief_id,
                        int(todo["step_order"]),
                        str(todo["worker_track"]),
                        str(todo["task_description"]),
                        str(todo["status"]),
                        str(todo.get("updated_at_utc", now)),
                    )
                    for todo in todos
                ],
            )

            conn.execute("DELETE FROM workspace_files WHERE brief_id = ?", (brief_id,))
            conn.executemany(
                """
                INSERT INTO workspace_files (
                    brief_id, file_path, author_worker, content_md,
                    token_estimate, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        brief_id,
                        wf.path,
                        wf.author,
                        wf.content,
                        wf.token_estimate,
                        now,
                    )
                    for wf in workspace.list_records()
                ],
            )

            conn.execute("DELETE FROM source_citations WHERE brief_id = ?", (brief_id,))
            conn.executemany(
                """
                INSERT INTO source_citations (
                    brief_id, source_id, canonical_url, title,
                    snippet, query_used, referenced_in_final
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        brief_id,
                        src.source_id,
                        src.canonical_url,
                        src.title,
                        src.snippet,
                        src.query_used,
                        1 if src.source_id in cited_ids else 0,
                    )
                    for src in registry.all_sources()
                ],
            )

    def mark_failed(self, brief_id: str, error_detail: str) -> None:
        """Mark a brief run as FAILED and record the error detail."""
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE brief_runs
                SET status = 'FAILED',
                    completed_at_utc = ?,
                    audit_warnings_json = ?
                WHERE brief_id = ?
                """,
                (now, json.dumps([error_detail]), brief_id),
            )

    def get_brief_detail(self, brief_id: str) -> BriefDetailResponse | None:
        """Load full persisted detail for a single brief run, or None if missing."""
        with self._connect() as conn:
            run_row = conn.execute(
                "SELECT * FROM brief_runs WHERE brief_id = ?",
                (brief_id,),
            ).fetchone()
            if run_row is None:
                return None

            todo_rows = conn.execute(
                """
                SELECT todo_id, step_order, worker_track, task_description, status, updated_at_utc
                FROM brief_todos
                WHERE brief_id = ?
                ORDER BY step_order ASC
                """,
                (brief_id,),
            ).fetchall()

            file_rows = conn.execute(
                """
                SELECT file_path, content_md
                FROM workspace_files
                WHERE brief_id = ?
                ORDER BY file_path ASC
                """,
                (brief_id,),
            ).fetchall()

            cite_counts = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_sources,
                    COALESCE(SUM(referenced_in_final), 0) AS cited_sources
                FROM source_citations
                WHERE brief_id = ?
                """,
                (brief_id,),
            ).fetchone()

        parsed_brief: ExecutiveBrief | None = None
        if run_row["final_brief_json"]:
            parsed_brief = ExecutiveBrief.model_validate_json(run_row["final_brief_json"])

        audit_warnings: list[str] = json.loads(run_row["audit_warnings_json"] or "[]")
        metrics: dict[str, float | int] = {
            "total_latency_ms": float(run_row["total_latency_ms"] or 0.0),
            "search_calls_used": int(run_row["search_calls_used"] or 0),
            "unique_sources_indexed": int(cite_counts["total_sources"] or 0),
            "verified_citations_in_brief": int(cite_counts["cited_sources"] or 0),
            "total_prompt_tokens": int(run_row["total_prompt_tokens"] or 0),
            "total_comp_tokens": int(run_row["total_comp_tokens"] or 0),
            "estimated_cost_usd": float(run_row["estimated_cost_usd"] or 0.0),
        }

        return BriefDetailResponse(
            brief_id=run_row["brief_id"],
            status=run_row["status"],
            company_name=run_row["company_name"],
            goal_mode=run_row["goal_mode"],
            user_context=run_row["user_context"],
            todos=[dict(row) for row in todo_rows],
            workspace_files={row["file_path"]: row["content_md"] for row in file_rows},
            brief=parsed_brief,
            audit_warnings=audit_warnings,
            metrics=metrics,
        )

    def list_briefs(self, limit: int = 20) -> list[BriefListItem]:
        """Return persisted brief runs ordered newest-first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    r.brief_id,
                    r.created_at_utc,
                    r.company_name,
                    r.goal_mode,
                    r.status,
                    COALESCE(r.total_latency_ms, 0.0) AS total_latency_ms,
                    COALESCE(
                        (
                            SELECT SUM(c.referenced_in_final)
                            FROM source_citations c
                            WHERE c.brief_id = r.brief_id
                        ),
                        0
                    ) AS verified_citations
                FROM brief_runs r
                ORDER BY r.created_at_utc DESC, r.rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [
            BriefListItem(
                brief_id=row["brief_id"],
                created_at_utc=row["created_at_utc"],
                company_name=row["company_name"],
                goal_mode=row["goal_mode"],
                status=row["status"],
                total_latency_ms=float(row["total_latency_ms"]),
                verified_citations=int(row["verified_citations"]),
            )
            for row in rows
        ]

    def save_eval_run(
        self,
        eval_run_id: str,
        system_variant: str,
        total_cases: int,
        mean_correctness: float,
        mean_groundedness: float,
        mean_goal_relevance: float,
        mean_retrieval_rel: float,
        schema_compliance: float,
        p95_latency_ms: float,
        promotion_status: str,
        executed_at_utc: str | None = None,
    ) -> None:
        """Persist an evaluation summary receipt into eval_runs."""
        timestamp = executed_at_utc or datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO eval_runs (
                    eval_run_id, executed_at_utc, system_variant, total_cases,
                    mean_correctness, mean_groundedness, mean_goal_relevance,
                    mean_retrieval_rel, schema_compliance, p95_latency_ms,
                    promotion_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eval_run_id,
                    timestamp,
                    system_variant,
                    total_cases,
                    mean_correctness,
                    mean_groundedness,
                    mean_goal_relevance,
                    mean_retrieval_rel,
                    schema_compliance,
                    p95_latency_ms,
                    promotion_status,
                ),
            )

    def list_eval_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return persisted evaluation receipts ordered newest-first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    eval_run_id,
                    executed_at_utc,
                    system_variant,
                    total_cases,
                    mean_correctness,
                    mean_groundedness,
                    mean_goal_relevance,
                    mean_retrieval_rel,
                    schema_compliance,
                    p95_latency_ms,
                    promotion_status
                FROM eval_runs
                ORDER BY executed_at_utc DESC, rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]
