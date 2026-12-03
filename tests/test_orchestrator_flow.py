"""Phase 3 offline tests for LangGraph orchestrator flow, worker isolation, and bounds."""

from __future__ import annotations

from typing import Any

import pytest

from briefforge.agent.orchestrator import run_brief_orchestration
from briefforge.api.schemas import ActionAngle, BriefRequest, CitedPoint, ExecutiveBrief
from briefforge.llm.gateway import PlannedTask, RunTokenTracker, TodoPlan, WorkerStepOutput
from briefforge.tools.web_search import SourceRegistry, TrackedSearchTool
from briefforge.verifier.citation_auditor import CitationProvenanceAuditor
from configs.settings import Settings


class FakeTavilyClient:
    """Offline mock Tavily client."""

    def __init__(self, empty: bool = False) -> None:
        self.empty = empty
        self.calls: list[str] = []

    async def search(self, query: str, max_results: int = 5) -> dict[str, Any]:
        self.calls.append(query)
        if self.empty:
            return {"results": []}
        idx = len(self.calls)
        return {
            "results": [
                {
                    "url": f"https://example.com/news-{idx}?utm_source=test",
                    "title": f"Result {idx} for {query}",
                    "content": f"Verified snippet {idx} about Acme Robotics.",
                }
            ]
        }


class FakeGateway:
    """Offline mock TieredLLMGateway recording worker isolation and turn counts."""

    def __init__(self, always_search: bool = False) -> None:
        self.tracker = RunTokenTracker(prompt_tokens=300, completion_tokens=150, estimated_cost_usd=0.002)
        self.always_search = always_search
        self.worker_call_histories: list[list[dict[str, str]]] = []
        self.worker_turns_by_track: dict[str, int] = {}

    async def generate_plan(self, messages: list[dict[str, str]]) -> TodoPlan:
        return TodoPlan(
            tasks=[
                PlannedTask(
                    worker_track="news_financials",
                    task_description="Research recent funding and leadership news.",
                ),
                PlannedTask(
                    worker_track="product_stack",
                    task_description="Research product offerings and engineering stack.",
                ),
                PlannedTask(
                    worker_track="pain_points",
                    task_description="Research scaling bottlenecks and operational pain points.",
                ),
            ]
        )

    async def complete_worker_step(self, messages: list[dict[str, str]]) -> WorkerStepOutput:
        self.worker_call_histories.append(list(messages))
        system_text = messages[0]["content"]
        track = "unknown"
        for candidate in ("news_financials", "product_stack", "pain_points"):
            if f"Track: {candidate}" in system_text:
                track = candidate
                break

        self.worker_turns_by_track[track] = self.worker_turns_by_track.get(track, 0) + 1
        turn = self.worker_turns_by_track[track]

        if self.always_search:
            return WorkerStepOutput(search_queries=[f"Acme {track} query turn {turn}"])

        if turn == 1:
            return WorkerStepOutput(search_queries=[f"Acme {track} 2026"])

        return WorkerStepOutput(
            search_queries=[],
            distilled_markdown=f"- {track} verified finding [SRC-01]",
        )

    async def generate_structured_brief(self, messages: list[dict[str, str]]) -> ExecutiveBrief:
        return ExecutiveBrief(
            company_name="Acme Robotics",
            goal_mode="SALES_PITCH",
            executive_snapshot="Acme Robotics is expanding warehouse automation.",
            recent_signals=[
                CitedPoint(claim="Acme Robotics announced new funding.", source_ids=["SRC-01"])
            ],
            product_and_tech_footprint=[
                CitedPoint(claim="Acme runs a cloud fleet platform.", source_ids=["SRC-02"])
            ],
            operational_pain_points=[
                CitedPoint(claim="Scaling telemetry across sites.", source_ids=["SRC-03"])
            ],
            tailored_action_angles=[
                ActionAngle(
                    headline="Cut Fleet Telemetry Latency",
                    rationale="Addresses multi-site scaling bottlenecks.",
                    supporting_source_ids=["SRC-03"],
                ),
                ActionAngle(
                    headline="Accelerate Rollout Visibility",
                    rationale="Supports post-funding expansion.",
                    supporting_source_ids=["SRC-01"],
                ),
            ],
            high_leverage_questions=[
                "How are you monitoring fleet health across new sites?",
                "What is your target MTTR for robot incidents?",
                "Where does telemetry ingestion bottleneck today?",
            ],
            evidence_gaps=[],
        )


@pytest.mark.asyncio
async def test_orchestrator_end_to_end_flow_and_isolation() -> None:
    settings = Settings(max_search_calls_per_run=9, max_worker_turns=3, run_timeout_sec=15.0)
    req = BriefRequest(
        company_name="Acme Robotics",
        company_domain="acmerobotics.io",
        goal_mode="SALES_PITCH",
        user_context="Selling fleet observability software.",
    )
    registry = SourceRegistry(max_calls=settings.max_search_calls_per_run)
    fake_tavily = FakeTavilyClient(empty=False)
    search_tool = TrackedSearchTool(registry=registry, client=fake_tavily)
    gateway = FakeGateway(always_search=False)

    events: list[tuple[str, dict[str, Any]]] = []

    def on_event(event_type: str, payload: dict[str, Any]) -> None:
        events.append((event_type, payload))

    brief, todos, workspace, out_registry, warnings, metrics = await run_brief_orchestration(
        req=req,
        settings=settings,
        gateway=gateway,
        search_tool=search_tool,
        registry=registry,
        on_event=on_event,
    )

    event_types = [e[0] for e in events]
    assert event_types[0] == "plan_created"
    assert event_types.count("worker_started") == 3
    assert event_types.count("file_written") == 3
    assert "plan_updated" in event_types
    assert "synthesis_started" in event_types
    assert event_types[-1] == "completed"
    assert event_types.index("plan_updated") < event_types.index("synthesis_started")

    assert workspace.list_files() == [
        "/workspace/news_signals.md",
        "/workspace/pain_points.md",
        "/workspace/product_stack.md",
    ]
    assert len(todos) == 3
    assert all(t["status"] == "COMPLETED" for t in todos)
    assert brief.company_name == "Acme Robotics"
    assert out_registry.calls_made == 3
    assert warnings == []
    assert metrics["search_calls_used"] == 3
    assert metrics["total_prompt_tokens"] == 300


@pytest.mark.asyncio
async def test_orchestrator_respects_turn_and_budget_bounds_with_sparse_results() -> None:
    settings = Settings(max_search_calls_per_run=9, max_worker_turns=3, run_timeout_sec=15.0)
    req = BriefRequest(
        company_name="Stealth Startup",
        goal_mode="INTERVIEW_PREP",
        user_context="Staff Backend Engineer interview.",
    )
    registry = SourceRegistry(max_calls=settings.max_search_calls_per_run)
    fake_tavily = FakeTavilyClient(empty=True)
    search_tool = TrackedSearchTool(registry=registry, client=fake_tavily)
    gateway = FakeGateway(always_search=True)

    events: list[tuple[str, dict[str, Any]]] = []

    brief, _todos, workspace, out_registry, _warnings, _metrics = await run_brief_orchestration(
        req=req,
        settings=settings,
        gateway=gateway,
        search_tool=search_tool,
        registry=registry,
        on_event=lambda et, p: events.append((et, p)),
    )

    # Each of the 3 workers ran at most max_worker_turns=3
    assert all(turns == 3 for turns in gateway.worker_turns_by_track.values())
    # Total search calls never exceeded max_calls=9
    assert out_registry.calls_made <= 9
    # Fallback notes written to all 3 workspace files
    for path in workspace.list_files():
        assert "No verifiable public findings retrieved" in workspace.read_file(path)
    assert events[-1][0] == "completed"
    assert events[-1][1]["status"] == "PARTIAL_COMPLETED"
    assert brief is not None


@pytest.mark.asyncio
async def test_orchestrator_with_real_auditor_strips_hallucinated_citations() -> None:
    class HallucinatingGateway(FakeGateway):
        async def generate_structured_brief(
            self, messages: list[dict[str, str]]
        ) -> ExecutiveBrief:
            return ExecutiveBrief(
                company_name="Acme Robotics",
                goal_mode="SALES_PITCH",
                executive_snapshot="Acme Robotics builds warehouse robots.",
                recent_signals=[
                    CitedPoint(
                        claim="Acme raised Series B funding.",
                        source_ids=["SRC-01", "SRC-99"],
                    ),
                    CitedPoint(
                        claim="Hallucinated claim with only bad ID.",
                        source_ids=["SRC-99"],
                    ),
                ],
                product_and_tech_footprint=[],
                operational_pain_points=[],
                tailored_action_angles=[
                    ActionAngle(
                        headline="Pitch Angle 1",
                        rationale="Based on verified growth.",
                        supporting_source_ids=["SRC-01", "SRC-99"],
                    ),
                    ActionAngle(
                        headline="Pitch Angle 2",
                        rationale="General outreach hook.",
                        supporting_source_ids=[],
                    ),
                ],
                high_leverage_questions=["Q1?", "Q2?", "Q3?"],
                evidence_gaps=[],
            )

    settings = Settings(max_search_calls_per_run=9, max_worker_turns=3, run_timeout_sec=15.0)
    req = BriefRequest(
        company_name="Acme Robotics",
        goal_mode="SALES_PITCH",
        user_context="Selling fleet telemetry software.",
    )
    registry = SourceRegistry(max_calls=settings.max_search_calls_per_run)
    search_tool = TrackedSearchTool(registry=registry, client=FakeTavilyClient(empty=False))
    auditor = CitationProvenanceAuditor()

    brief, _todos, _ws, _reg, warnings, metrics = await run_brief_orchestration(
        req=req,
        settings=settings,
        gateway=HallucinatingGateway(),
        search_tool=search_tool,
        registry=registry,
        auditor=auditor.audit,
    )

    assert len(brief.recent_signals) == 1
    assert brief.recent_signals[0].source_ids == ["SRC-01"]
    assert [s.source_id for s in brief.verified_sources] == ["SRC-01"]
    assert any("SRC-99" in w for w in warnings)
    assert any("Hallucinated claim with only bad ID." in g for g in brief.evidence_gaps)
    assert metrics["verified_citations_in_brief"] == 1
