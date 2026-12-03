"""Phase 5 offline FastAPI contract and SSE streaming tests."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from briefforge.agent.orchestrator import EventCallback, OrchestrationResult
from briefforge.agent.workspace import VirtualWorkspace
from briefforge.api.main import create_app
from briefforge.api.schemas import ActionAngle, BriefRequest, CitedPoint, ExecutiveBrief, SourceItem
from briefforge.storage.brief_db import BriefDatabase
from briefforge.tools.web_search import SourceRegistry
from configs.settings import Settings


class FakeOrchestrator:
    """Deterministic offline mock orchestrator for API contract tests."""

    def __init__(self, should_fail: bool = False) -> None:
        self.should_fail = should_fail
        self.recorded_calls: list[dict[str, Any]] = []

    async def generate_brief(
        self,
        req: BriefRequest,
        on_event: EventCallback | None = None,
        *,
        tavily_api_key_override: str | None = None,
        llm_api_key_overrides: dict[str, str] | None = None,
    ) -> OrchestrationResult:
        self.recorded_calls.append(
            {
                "company_name": req.company_name,
                "tavily_api_key_override": tavily_api_key_override,
                "llm_api_key_overrides": llm_api_key_overrides,
            }
        )
        await asyncio.sleep(0.05)
        if self.should_fail:
            raise RuntimeError("Simulated upstream orchestrator failure")

        todos = [
            {
                "todo_id": "todo-1",
                "step_order": 1,
                "worker_track": "news_financials",
                "task_description": "Check recent funding news.",
                "status": "IN_PROGRESS",
                "updated_at_utc": "2026-12-03T12:00:00+00:00",
            },
            {
                "todo_id": "todo-2",
                "step_order": 2,
                "worker_track": "product_stack",
                "task_description": "Check product stack.",
                "status": "IN_PROGRESS",
                "updated_at_utc": "2026-12-03T12:00:00+00:00",
            },
            {
                "todo_id": "todo-3",
                "step_order": 3,
                "worker_track": "pain_points",
                "task_description": "Check operational bottlenecks.",
                "status": "IN_PROGRESS",
                "updated_at_utc": "2026-12-03T12:00:00+00:00",
            },
        ]

        async def emit(event_type: str, payload: dict[str, Any]) -> None:
            if on_event is not None:
                res = on_event(event_type, payload)
                if res is not None:
                    await res

        await emit("plan_created", {"todos": todos})
        await emit("worker_started", {"worker_track": "news_financials", "target_path": "/workspace/news_signals.md"})
        await emit("file_written", {"path": "/workspace/news_signals.md", "author": "news_financials"})

        completed_todos = [{**t, "status": "COMPLETED"} for t in todos]
        await emit("plan_updated", {"todos": completed_todos})
        await emit("synthesis_started", {"workspace_files": ["/workspace/news_signals.md"]})

        registry = SourceRegistry(max_calls=9)
        s1 = registry.register(
            url="https://acme.io/series-b?utm_source=x",
            title="Acme Raises $40M Series B",
            snippet="Acme raised $40M led by Horizon.",
            query_used="Acme funding",
        )
        registry.calls_made = 1

        ws = VirtualWorkspace()
        ws.write_file("/workspace/news_signals.md", "- Raised $40M Series B [SRC-01]", author="news_financials")
        ws.write_file("/workspace/product_stack.md", "- Kubernetes fleet engine [SRC-01]", author="product_stack")
        ws.write_file("/workspace/pain_points.md", "- Multi-region latency challenges [SRC-01]", author="pain_points")

        brief = ExecutiveBrief(
            company_name=req.company_name,
            goal_mode=req.goal_mode,
            executive_snapshot=f"{req.company_name} is scaling enterprise automation.",
            recent_signals=[CitedPoint(claim="Raised $40M Series B.", source_ids=["SRC-01"])],
            product_and_tech_footprint=[],
            operational_pain_points=[],
            tailored_action_angles=[
                ActionAngle(
                    headline="Fleet Telemetry Optimization",
                    rationale="Reduces cluster latency post-Series B.",
                    supporting_source_ids=["SRC-01"],
                ),
                ActionAngle(
                    headline="Deployment Governance",
                    rationale="Standardizes rollout reliability.",
                    supporting_source_ids=[],
                ),
            ],
            high_leverage_questions=[
                "How do you track regional telemetry?",
                "What is your target SLA?",
                "Where are current rollout bottlenecks?",
            ],
            evidence_gaps=[],
            verified_sources=[
                SourceItem(
                    source_id=s1.source_id,
                    title=s1.title,
                    url=s1.canonical_url,
                    snippet=s1.snippet,
                )
            ],
        )
        metrics: dict[str, float | int] = {
            "total_latency_ms": 142.0,
            "search_calls_used": 1,
            "unique_sources_indexed": 1,
            "verified_citations_in_brief": 1,
            "total_prompt_tokens": 400,
            "total_comp_tokens": 180,
            "estimated_cost_usd": 0.0012,
        }
        await emit("completed", {"status": "COMPLETED", "metrics": metrics})
        return OrchestrationResult(
            brief=brief,
            todos=completed_todos,
            workspace=ws,
            registry=registry,
            warnings=[],
            metrics=metrics,
            status="COMPLETED",
        )


def _build_test_client(tmp_path: Path, should_fail: bool = False) -> TestClient:
    settings = Settings(
        db_path=tmp_path / "api_test.db",
        tavily_api_key="super-secret-tavily-key",
        gemini_api_key="super-secret-gemini-key",
    )
    db = BriefDatabase(settings.db_path)
    app = create_app(settings=settings, db=db, orchestrator=FakeOrchestrator(should_fail=should_fail))
    return TestClient(app)


def test_health_and_ui_serving(tmp_path: Path) -> None:
    with _build_test_client(tmp_path) as client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["db_ok"] is True
        assert body["llm_configured"] is True
        assert body["tavily_configured"] is True
        assert "planner_model" in body
        assert "worker_model" in body
        assert "super-secret-tavily-key" not in health.text
        assert "super-secret-gemini-key" not in health.text

        landing_res = client.get("/")
        assert landing_res.status_code == 200
        assert "text/html" in landing_res.headers["content-type"]
        assert "THE BRIEFFORGE DISPATCH" in landing_res.text
        assert "Executive briefings you can <em>actually</em> verify." in landing_res.text
        assert "/app?preset=sales" in landing_res.text
        assert "/app" in landing_res.text

        ui_res = client.get("/app")
        assert ui_res.status_code == 200
        assert "text/html" in ui_res.headers["content-type"]
        assert "BRIEFFORGE // ACCOUNT-INTEL" in ui_res.text
        assert "01B // API KEYS (OPTIONAL BYOK)" in ui_res.text
        assert "/api/v1/quota" in ui_res.text


def test_create_brief_rejects_extra_fields_with_422(tmp_path: Path) -> None:
    with _build_test_client(tmp_path) as client:
        res = client.post(
            "/api/v1/briefs",
            json={
                "company_name": "Acme Robotics",
                "goal_mode": "SALES_PITCH",
                "user_context": "Selling cloud telemetry.",
                "unexpected_param": "bad",
            },
        )
        assert res.status_code == 422


def test_full_brief_lifecycle_sse_detail_list_and_export(tmp_path: Path) -> None:
    with _build_test_client(tmp_path) as client:
        create_res = client.post(
            "/api/v1/briefs",
            json={
                "company_name": "Acme Robotics",
                "company_domain": "acmerobotics.io",
                "goal_mode": "SALES_PITCH",
                "user_context": "Selling fleet observability software.",
            },
        )
        assert create_res.status_code == 202
        created = create_res.json()
        brief_id = created["brief_id"]
        assert created["status"] == "PLANNING"
        assert created["stream_url"] == f"/api/v1/briefs/{brief_id}/stream"

        with client.stream("GET", created["stream_url"]) as sse_res:
            assert sse_res.status_code == 200
            assert "text/event-stream" in sse_res.headers["content-type"]
            raw_sse = "".join(sse_res.iter_text())

        assert "event: plan_created" in raw_sse
        assert "event: synthesis_started" in raw_sse
        assert "event: completed" in raw_sse

        # Late SSE subscriber after completion receives terminal completed replay
        with client.stream("GET", created["stream_url"]) as replay_res:
            assert replay_res.status_code == 200
            replay_sse = "".join(replay_res.iter_text())
        assert "event: completed" in replay_sse

        detail_res = client.get(f"/api/v1/briefs/{brief_id}")
        assert detail_res.status_code == 200
        detail = detail_res.json()
        assert detail["status"] == "COMPLETED"
        assert detail["brief"]["company_name"] == "Acme Robotics"
        assert len(detail["todos"]) == 3
        assert "/workspace/news_signals.md" in detail["workspace_files"]
        assert detail["metrics"]["verified_citations_in_brief"] == 1

        list_res = client.get("/api/v1/briefs")
        assert list_res.status_code == 200
        listed = list_res.json()
        assert len(listed) == 1
        assert listed[0]["brief_id"] == brief_id

        md_res = client.get(f"/api/v1/briefs/{brief_id}/export?format=md")
        assert md_res.status_code == 200
        assert "text/markdown" in md_res.headers["content-type"]
        assert "Acme Robotics" in md_res.text

        html_res = client.get(f"/api/v1/briefs/{brief_id}/export?format=html")
        assert html_res.status_code == 200
        assert "text/html" in html_res.headers["content-type"]
        assert "BRIEFFORGE // Acme Robotics" in html_res.text

        bad_fmt = client.get(f"/api/v1/briefs/{brief_id}/export?format=pdf")
        assert bad_fmt.status_code == 400

        missing = client.get("/api/v1/briefs/nonexistent-id")
        assert missing.status_code == 404
        missing_export = client.get("/api/v1/briefs/nonexistent-id/export?format=md")
        assert missing_export.status_code == 404
        missing_stream = client.get("/api/v1/briefs/nonexistent-id/stream")
        assert missing_stream.status_code == 404


def test_failed_orchestrator_emits_error_sse_and_marks_db_failed(tmp_path: Path) -> None:
    with _build_test_client(tmp_path, should_fail=True) as client:
        create_res = client.post(
            "/api/v1/briefs",
            json={
                "company_name": "Broken Co",
                "goal_mode": "CONSULTING_PROPOSAL",
                "user_context": "Architecture assessment.",
            },
        )
        assert create_res.status_code == 202
        brief_id = create_res.json()["brief_id"]

        with client.stream("GET", f"/api/v1/briefs/{brief_id}/stream") as sse_res:
            assert sse_res.status_code == 200
            raw_sse = "".join(sse_res.iter_text())
        assert "event: error" in raw_sse

        detail = client.get(f"/api/v1/briefs/{brief_id}").json()
        assert detail["status"] == "FAILED"
        assert any("Simulated upstream orchestrator failure" in w for w in detail["audit_warnings"])


def test_demo_quota_429_partial_byok_400_and_full_byok_bypass(tmp_path: Path) -> None:
    db_path = tmp_path / "quota_byok.db"
    settings = Settings(
        _env_file=None,
        db_path=db_path,
        demo_max_briefs_per_ip_per_day=2,
    )
    db = BriefDatabase(db_path)
    fake_orch = FakeOrchestrator()
    app = create_app(settings=settings, db=db, orchestrator=fake_orch)

    payload = {
        "company_name": "Acme Robotics",
        "goal_mode": "SALES_PITCH",
        "user_context": "Selling fleet observability software.",
    }

    with TestClient(app) as client:
        # Initial quota check
        q0 = client.get("/api/v1/quota", headers={"X-Forwarded-For": "203.0.113.10"})
        assert q0.status_code == 200
        assert q0.json() == {"limit": 2, "used": 0, "remaining": 2}

        # Run 1 and 2 succeed under free demo quota
        r1 = client.post("/api/v1/briefs", json=payload, headers={"X-Forwarded-For": "203.0.113.10"})
        assert r1.status_code == 202
        assert r1.headers["x-demo-remaining"] == "1"

        r2 = client.post("/api/v1/briefs", json=payload, headers={"X-Forwarded-For": "203.0.113.10"})
        assert r2.status_code == 202
        assert r2.headers["x-demo-remaining"] == "0"

        q2 = client.get("/api/v1/quota", headers={"X-Forwarded-For": "203.0.113.10"})
        assert q2.json() == {"limit": 2, "used": 2, "remaining": 0}

        # Run 3 from same IP hits 429
        r3 = client.post("/api/v1/briefs", json=payload, headers={"X-Forwarded-For": "203.0.113.10"})
        assert r3.status_code == 429
        assert "Free demo quota reached" in r3.json()["detail"]

        # Partial BYOK headers return 400 without consuming quota
        p1 = client.post(
            "/api/v1/briefs",
            json=payload,
            headers={"X-Forwarded-For": "203.0.113.10", "X-Tavily-Key": "tvly-only"},
        )
        assert p1.status_code == 400
        p2 = client.post(
            "/api/v1/briefs",
            json=payload,
            headers={"X-Forwarded-For": "203.0.113.10", "X-Gemini-Key": "gemini-only"},
        )
        assert p2.status_code == 400

        # Full BYOK headers bypass 429 cap and forward overrides
        byok_tavily = "tvly-user-secret-987654"
        byok_gemini = "AIza-user-secret-123456"
        r_byok = client.post(
            "/api/v1/briefs",
            json=payload,
            headers={
                "X-Forwarded-For": "203.0.113.10",
                "X-Tavily-Key": byok_tavily,
                "X-Gemini-Key": byok_gemini,
            },
        )
        assert r_byok.status_code == 202
        assert r_byok.headers["x-demo-remaining"] == "unlimited"
        byok_brief_id = r_byok.json()["brief_id"]

        # Drain background SSE so SQLite persistence finishes before inspecting DB
        with client.stream("GET", f"/api/v1/briefs/{byok_brief_id}/stream") as sse_res:
            _ = "".join(sse_res.iter_text())

    # Verify overrides reached orchestrator cleanly
    assert fake_orch.recorded_calls[-1]["tavily_api_key_override"] == byok_tavily
    assert fake_orch.recorded_calls[-1]["llm_api_key_overrides"] == {"gemini": byok_gemini}
    # Demo runs passed None overrides
    assert fake_orch.recorded_calls[0]["tavily_api_key_override"] is None
    assert fake_orch.recorded_calls[0]["llm_api_key_overrides"] is None

    # Confirm zero BYOK key substrings appear anywhere in SQLite
    with sqlite3.connect(str(db_path)) as conn:
        for table in ("brief_runs", "brief_todos", "workspace_files", "source_citations"):
            rows = conn.execute(f"SELECT * FROM {table}").fetchall()
            dump = repr(rows)
            assert byok_tavily not in dump
            assert byok_gemini not in dump
