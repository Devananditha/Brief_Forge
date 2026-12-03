# 02 — Database Schema, Pydantic v2 Contracts & API Endpoints

> **AI IDE DIRECTIVE:** Copy these DDL definitions, Pydantic v2 field names, character limits, status enums, and HTTP routes verbatim. Do not rename fields, relax `extra="forbid"`, or drop SQLite constraints.

---

## 1. SQLite Persistence DDL (`briefforge.db`)

Implement this exact schema in `src/briefforge/storage/brief_db.py`:

~~~sql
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
~~~

---

## 2. Pydantic v2 Contracts (`src/briefforge/api/schemas.py`)

~~~python
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

GoalMode = Literal["SALES_PITCH", "CONSULTING_PROPOSAL", "INTERVIEW_PREP"]
RunStatus = Literal[
    "PLANNING",
    "RESEARCHING",
    "SYNTHESIZING",
    "COMPLETED",
    "PARTIAL_COMPLETED",
    "FAILED",
]


class BriefRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    company_name: str = Field(..., min_length=2, max_length=120)
    company_domain: str | None = Field(default=None, max_length=120)
    goal_mode: GoalMode = Field(default="SALES_PITCH")
    user_context: str = Field(
        ...,
        min_length=5,
        max_length=500,
        description="Your offering, consulting scope, or target interview role.",
    )


class CitedPoint(BaseModel):
    claim: str = Field(..., min_length=10, max_length=320)
    source_ids: list[str] = Field(
        ...,
        min_length=1,
        description="Must contain one or more valid SRC-XX IDs from SourceRegistry.",
    )


class ActionAngle(BaseModel):
    headline: str = Field(..., max_length=120)
    rationale: str = Field(..., max_length=360)
    supporting_source_ids: list[str] = Field(default_factory=list)


class SourceItem(BaseModel):
    source_id: str
    title: str
    url: str
    snippet: str


class ExecutiveBrief(BaseModel):
    company_name: str
    goal_mode: GoalMode
    executive_snapshot: str = Field(..., max_length=550)
    recent_signals: list[CitedPoint] = Field(..., min_length=0, max_length=5)
    product_and_tech_footprint: list[CitedPoint] = Field(..., min_length=0, max_length=5)
    operational_pain_points: list[CitedPoint] = Field(..., min_length=0, max_length=4)
    tailored_action_angles: list[ActionAngle] = Field(..., min_length=2, max_length=4)
    high_leverage_questions: list[str] = Field(..., min_length=3, max_length=5)
    evidence_gaps: list[str] = Field(default_factory=list)
    verified_sources: list[SourceItem] = Field(default_factory=list)


class BriefCreateResponse(BaseModel):
    brief_id: str
    status: RunStatus
    stream_url: str


class BriefListItem(BaseModel):
    brief_id: str
    created_at_utc: str
    company_name: str
    goal_mode: GoalMode
    status: RunStatus
    total_latency_ms: float
    verified_citations: int


class BriefDetailResponse(BaseModel):
    brief_id: str
    status: RunStatus
    company_name: str
    goal_mode: GoalMode
    user_context: str
    todos: list[dict]
    workspace_files: dict[str, str]
    brief: ExecutiveBrief | None = None
    audit_warnings: list[str] = Field(default_factory=list)
    metrics: dict[str, float | int]
~~~

*(Note: Allowing `min_length=0` on audited `CitedPoint` lists ensures `CitationProvenanceAuditor` can safely prune all unsupported claims in a section on sparse private companies without crashing Pydantic re-validation, while synthesis prompts still request 2–4 grounded bullets per section.)*

---

## 3. REST & SSE Endpoint Contract Matrix

| Method | Path | Request / Query Params | Success Response | Error Codes |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/` | None | `200 OK` HTML (`ui/index.html`) | — |
| `GET` | `/health` | None | `200 OK` `{status, db_ok, llm_configured, tavily_configured, planner_model, worker_model}` | `503` if DB unreachable |
| `POST` | `/api/v1/briefs` | JSON `BriefRequest` | `202 Accepted` `BriefCreateResponse` | `422` (validation / extra field) |
| `GET` | `/api/v1/briefs/{brief_id}/stream` | Path `brief_id` | `200 OK` `text/event-stream` SSE events | `404` if stream unknown/expired |
| `GET` | `/api/v1/briefs/{brief_id}` | Path `brief_id` | `200 OK` `BriefDetailResponse` | `404` if `brief_id` not in DB |
| `GET` | `/api/v1/briefs/{brief_id}/export` | Query `format=md\|html` | `200 OK` (`text/markdown` or `text/html`) | `400` bad format, `404` missing brief |
| `GET` | `/api/v1/briefs` | Query `limit=20` (`1..100`) | `200 OK` `list[BriefListItem]` | `422` invalid limit |
| `GET` | `/api/v1/eval/summary` | None | `200 OK` recent `eval_runs` metrics | — |

---

## 4. Environment Configuration (`configs/settings.py`)

~~~python
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "BriefForge"
    db_path: Path = Path("briefforge.db")

    # LiteLLM model identifiers
    planner_model: str = "gemini/gemini-2.5-flash"
    worker_model: str = "groq/llama-3.3-70b-versatile"
    fallback_model: str = "gemini/gemini-2.5-flash-lite"

    # API Keys (loaded from env)
    tavily_api_key: str = ""
    gemini_api_key: str = ""
    groq_api_key: str = ""
    openai_api_key: str = ""

    # Execution bounds (Invariant I-3)
    max_search_calls_per_run: int = 9
    max_worker_turns: int = 3
    worker_summarize_token_threshold: int = 6000
    tool_timeout_sec: float = 12.0
    run_timeout_sec: float = 60.0
~~~