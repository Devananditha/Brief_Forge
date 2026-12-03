"""LangGraph Plan-and-Delegate deep-agent orchestrator (Invariants I-2, I-3, I-4, I-5)."""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from briefforge.agent.workspace import VirtualWorkspace, compact_worker_messages
from briefforge.api.schemas import BriefRequest, ExecutiveBrief, RunStatus
from briefforge.llm.gateway import (
    RunTokenTracker,
    TieredLLMGateway,
    TodoPlan,
    WorkerStepOutput,
    WorkerTrack,
)
from briefforge.llm.prompts import (
    build_planner_prompt,
    build_synthesis_prompt,
    build_worker_prompt,
)
from briefforge.tools.web_search import SourceRegistry, TrackedSearchTool
from briefforge.verifier.citation_auditor import CitationProvenanceAuditor
from configs.settings import Settings

logger = logging.getLogger(__name__)

TRACK_TO_FILE: dict[WorkerTrack, str] = {
    "news_financials": "/workspace/news_signals.md",
    "product_stack": "/workspace/product_stack.md",
    "pain_points": "/workspace/pain_points.md",
}

EventCallback = Callable[[str, dict[str, Any]], Awaitable[None] | None]
AuditorFn = Callable[
    [ExecutiveBrief, SourceRegistry],
    tuple[ExecutiveBrief, list[str]] | Awaitable[tuple[ExecutiveBrief, list[str]]],
]


class LLMGatewayProtocol(Protocol):
    """Structural interface satisfied by TieredLLMGateway and offline test doubles."""

    tracker: RunTokenTracker

    async def generate_plan(self, messages: list[dict[str, str]]) -> TodoPlan: ...

    async def complete_worker_step(
        self, messages: list[dict[str, str]]
    ) -> WorkerStepOutput: ...

    async def generate_structured_brief(
        self, messages: list[dict[str, str]]
    ) -> ExecutiveBrief: ...


class BriefState(BaseModel):
    """Typed LangGraph state for a single account intelligence brief run."""

    request: BriefRequest
    todos: list[dict[str, Any]] = Field(default_factory=list)
    workspace_paths: list[str] = Field(default_factory=list)
    partial_tracks: list[str] = Field(default_factory=list)
    brief: ExecutiveBrief | None = None
    warnings: list[str] = Field(default_factory=list)
    status: RunStatus = "PLANNING"


async def _emit_event(
    on_event: EventCallback | None,
    event_type: str,
    payload: dict[str, Any],
) -> None:
    if on_event is None:
        return
    result = on_event(event_type, payload)
    if inspect.isawaitable(result):
        await result


def _count_brief_citations(brief: ExecutiveBrief) -> int:
    if brief.verified_sources:
        return len(brief.verified_sources)
    cited: set[str] = set()
    for point in (
        *brief.recent_signals,
        *brief.product_and_tech_footprint,
        *brief.operational_pain_points,
    ):
        cited.update(point.source_ids)
    for angle in brief.tailored_action_angles:
        cited.update(angle.supporting_source_ids)
    return len(cited)


async def _run_isolated_worker(
    req: BriefRequest,
    track: WorkerTrack,
    task_description: str,
    settings: Settings,
    gateway: LLMGatewayProtocol,
    search_tool: TrackedSearchTool,
    workspace: VirtualWorkspace,
    on_event: EventCallback | None,
) -> bool:
    """Execute a single isolated worker loop up to `max_worker_turns`.

    Returns True if the worker produced distilled findings, False if it fell back
    to a transparent sparse-data notice.
    """
    target_path = TRACK_TO_FILE[track]
    await _emit_event(
        on_event,
        "worker_started",
        {"worker_track": track, "target_path": target_path},
    )

    messages = build_worker_prompt(
        req=req,
        track=track,
        task_description=task_description,
        target_path=target_path,
        max_turns=settings.max_worker_turns,
    )

    wrote_distilled = False
    for turn in range(1, settings.max_worker_turns + 1):
        messages = compact_worker_messages(
            messages,
            max_tokens=settings.worker_summarize_token_threshold,
        )
        step = await gateway.complete_worker_step(messages)

        if step.distilled_markdown and step.distilled_markdown.strip():
            workspace.write_file(target_path, step.distilled_markdown.strip(), author=track)
            await _emit_event(
                on_event,
                "file_written",
                {"path": target_path, "author": track, "turn": turn},
            )
            wrote_distilled = True
            break

        queries = [q.strip() for q in step.search_queries if q.strip()][:2]
        if not queries:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "You did not provide search_queries or distilled_markdown. "
                        "Either run 1-2 targeted search_queries or write distilled_markdown now."
                    ),
                }
            )
            continue

        observations: list[str] = []
        for query in queries:
            obs = await search_tool.search(query)
            observations.append(f"Query: {query}\n{obs}")

        messages.append({"role": "assistant", "content": step.model_dump_json()})
        turn_hint = (
            "This is your final turn: populate `distilled_markdown` now using ONLY [SRC-XX] IDs."
            if turn >= settings.max_worker_turns - 1
            else "Review OBSERVATIONS. Run more searches if needed, or populate `distilled_markdown`."
        )
        messages.append(
            {
                "role": "user",
                "content": "OBSERVATIONS:\n" + "\n\n---\n\n".join(observations) + f"\n\n{turn_hint}",
            }
        )

    if not wrote_distilled:
        fallback_note = f"No verifiable public findings retrieved for {track}."
        workspace.write_file(target_path, fallback_note, author=track)
        await _emit_event(
            on_event,
            "file_written",
            {"path": target_path, "author": track, "fallback": True},
        )

    return wrote_distilled


def build_orchestrator_graph(
    settings: Settings,
    gateway: LLMGatewayProtocol,
    search_tool: TrackedSearchTool,
    registry: SourceRegistry,
    workspace: VirtualWorkspace,
    auditor: AuditorFn | None = None,
    on_event: EventCallback | None = None,
) -> Any:
    """Build and compile the 3-node LangGraph StateGraph (plan -> research -> synthesize)."""

    async def plan_node(state: BriefState) -> dict[str, Any]:
        req = state.request
        plan = await gateway.generate_plan(build_planner_prompt(req))
        now = datetime.now(UTC).isoformat()
        todos = [
            {
                "todo_id": str(uuid.uuid4()),
                "step_order": idx,
                "worker_track": task.worker_track,
                "task_description": task.task_description,
                "status": "IN_PROGRESS",
                "updated_at_utc": now,
            }
            for idx, task in enumerate(plan.tasks, start=1)
        ]
        await _emit_event(on_event, "plan_created", {"todos": todos})
        return {"todos": todos, "status": "RESEARCHING"}

    async def research_node(state: BriefState) -> dict[str, Any]:
        req = state.request
        todos = state.todos

        worker_coros = [
            _run_isolated_worker(
                req=req,
                track=todo["worker_track"],
                task_description=todo["task_description"],
                settings=settings,
                gateway=gateway,
                search_tool=search_tool,
                workspace=workspace,
                on_event=on_event,
            )
            for todo in todos
        ]
        worker_timeout = min(45.0, settings.run_timeout_sec)
        results = await asyncio.wait_for(asyncio.gather(*worker_coros), timeout=worker_timeout)

        now = datetime.now(UTC).isoformat()
        updated_todos: list[dict[str, Any]] = []
        partial_tracks: list[str] = []
        for todo, ok in zip(todos, results, strict=True):
            updated = dict(todo)
            updated["status"] = "COMPLETED"
            updated["updated_at_utc"] = now
            updated_todos.append(updated)
            if not ok:
                partial_tracks.append(str(todo["worker_track"]))

        await _emit_event(on_event, "plan_updated", {"todos": updated_todos})
        return {
            "todos": updated_todos,
            "workspace_paths": workspace.list_files(),
            "partial_tracks": partial_tracks,
            "status": "SYNTHESIZING",
        }

    async def synthesize_node(state: BriefState) -> dict[str, Any]:
        req = state.request
        await _emit_event(
            on_event,
            "synthesis_started",
            {"workspace_files": workspace.list_files()},
        )
        bundle = workspace.bundle_for_synthesis()
        raw_brief = await gateway.generate_structured_brief(build_synthesis_prompt(req, bundle))

        warnings: list[str] = []
        audited_brief = raw_brief
        if auditor is not None:
            audit_result = auditor(raw_brief, registry)
            if inspect.isawaitable(audit_result):
                audited_brief, warnings = await audit_result
            else:
                audited_brief, warnings = audit_result

        partial_tracks = state.partial_tracks
        section_wiped = any(
            bool(before) and not after
            for before, after in (
                (raw_brief.recent_signals, audited_brief.recent_signals),
                (raw_brief.product_and_tech_footprint, audited_brief.product_and_tech_footprint),
                (raw_brief.operational_pain_points, audited_brief.operational_pain_points),
            )
        )
        final_status: RunStatus = (
            "PARTIAL_COMPLETED" if (partial_tracks or section_wiped) else "COMPLETED"
        )
        return {
            "brief": audited_brief,
            "warnings": warnings,
            "status": final_status,
        }

    graph = StateGraph(BriefState)
    graph.add_node("plan_node", plan_node)
    graph.add_node("research_node", research_node)
    graph.add_node("synthesize_node", synthesize_node)

    graph.add_edge(START, "plan_node")
    graph.add_edge("plan_node", "research_node")
    graph.add_edge("research_node", "synthesize_node")
    graph.add_edge("synthesize_node", END)

    return graph.compile()


@dataclass(slots=True)
class OrchestrationResult:
    """Structured result returned by BriefForgeOrchestrator.generate_brief."""

    brief: ExecutiveBrief
    todos: list[dict[str, Any]]
    workspace: VirtualWorkspace
    registry: SourceRegistry
    warnings: list[str]
    metrics: dict[str, float | int]
    status: RunStatus


class BriefForgeOrchestrator:
    """High-level coordinator wiring LangGraph orchestration and deterministic citation auditing."""

    def __init__(
        self,
        settings: Settings,
        gateway: LLMGatewayProtocol | None = None,
        search_tool: TrackedSearchTool | None = None,
        auditor: AuditorFn | None = None,
    ) -> None:
        self.settings = settings
        self.gateway = gateway
        self.search_tool = search_tool
        self.auditor: AuditorFn = (
            auditor if auditor is not None else CitationProvenanceAuditor().audit
        )

    async def generate_brief(
        self,
        req: BriefRequest,
        on_event: EventCallback | None = None,
        *,
        tavily_api_key_override: str | None = None,
        llm_api_key_overrides: dict[str, str] | None = None,
    ) -> OrchestrationResult:
        """Execute a full account brief run and return audited results + status."""
        captured_status: RunStatus = "COMPLETED"

        async def _relay_event(event_type: str, payload: dict[str, Any]) -> None:
            nonlocal captured_status
            if event_type == "completed" and "status" in payload:
                captured_status = payload["status"]
            await _emit_event(on_event, event_type, payload)

        active_gateway: LLMGatewayProtocol | None = self.gateway
        if llm_api_key_overrides:
            base_gw = (
                self.gateway
                if isinstance(self.gateway, TieredLLMGateway)
                else TieredLLMGateway(settings=self.settings)
            )
            active_gateway = base_gw.with_overrides(llm_api_key_overrides)

        active_search = self.search_tool
        if tavily_api_key_override:
            scoped_registry = SourceRegistry(max_calls=self.settings.max_search_calls_per_run)
            active_search = TrackedSearchTool(
                registry=scoped_registry,
                api_key=tavily_api_key_override,
                timeout_sec=self.settings.tool_timeout_sec,
            )

        active_reg = active_search.registry if active_search is not None else None
        brief, todos, workspace, registry, warnings, metrics = await run_brief_orchestration(
            req=req,
            settings=self.settings,
            gateway=active_gateway,
            search_tool=active_search,
            registry=active_reg,
            auditor=self.auditor,
            on_event=_relay_event,
        )
        return OrchestrationResult(
            brief=brief,
            todos=todos,
            workspace=workspace,
            registry=registry,
            warnings=warnings,
            metrics=metrics,
            status=captured_status,
        )


async def run_brief_orchestration(
    req: BriefRequest,
    settings: Settings,
    gateway: LLMGatewayProtocol | None = None,
    search_tool: TrackedSearchTool | None = None,
    registry: SourceRegistry | None = None,
    workspace: VirtualWorkspace | None = None,
    auditor: AuditorFn | None = None,
    on_event: EventCallback | None = None,
) -> tuple[
    ExecutiveBrief,
    list[dict[str, Any]],
    VirtualWorkspace,
    SourceRegistry,
    list[str],
    dict[str, float | int],
]:
    """Run the full plan -> parallel research -> synthesis pipeline under a hard timeout."""
    start_time = time.perf_counter()

    if registry is not None:
        active_registry = registry
    elif search_tool is not None:
        active_registry = search_tool.registry
    else:
        active_registry = SourceRegistry(max_calls=settings.max_search_calls_per_run)
    active_workspace = workspace if workspace is not None else VirtualWorkspace()
    active_tracker = gateway.tracker if gateway is not None else RunTokenTracker()
    active_gateway = (
        gateway
        if gateway is not None
        else TieredLLMGateway(settings=settings, tracker=active_tracker)
    )
    active_search = (
        search_tool
        if search_tool is not None
        else TrackedSearchTool(
            registry=active_registry,
            api_key=settings.tavily_api_key,
            timeout_sec=settings.tool_timeout_sec,
        )
    )

    compiled = build_orchestrator_graph(
        settings=settings,
        gateway=active_gateway,
        search_tool=active_search,
        registry=active_registry,
        workspace=active_workspace,
        auditor=auditor,
        on_event=on_event,
    )

    initial_state = BriefState(request=req)

    final_state = await asyncio.wait_for(
        compiled.ainvoke(initial_state),
        timeout=settings.run_timeout_sec,
    )

    brief = final_state["brief"]
    if brief is None:
        raise RuntimeError("Orchestrator completed without producing an ExecutiveBrief.")

    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
    metrics: dict[str, float | int] = {
        "total_latency_ms": elapsed_ms,
        "search_calls_used": active_registry.calls_made,
        "unique_sources_indexed": len(active_registry.sources_by_id),
        "verified_citations_in_brief": _count_brief_citations(brief),
        "total_prompt_tokens": active_tracker.prompt_tokens,
        "total_comp_tokens": active_tracker.completion_tokens,
        "estimated_cost_usd": round(active_tracker.estimated_cost_usd, 6),
    }

    await _emit_event(
        on_event,
        "completed",
        {"status": final_state["status"], "metrics": metrics},
    )

    return (
        brief,
        final_state["todos"],
        active_workspace,
        active_registry,
        final_state["warnings"],
        metrics,
    )
