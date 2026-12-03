"""4-metric automated evaluation harness and single-shot baseline runner."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import logging
import math
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from briefforge.agent.orchestrator import BriefForgeOrchestrator, LLMGatewayProtocol
from briefforge.agent.workspace import VirtualWorkspace
from briefforge.api.schemas import (
    ActionAngle,
    BriefRequest,
    CitedPoint,
    ExecutiveBrief,
    GoalMode,
)
from briefforge.eval.stats_gates import (
    composite_quality,
    evaluate_promotion_gates,
    load_eval_gates,
    paired_bootstrap_ci,
    wilson_ci,
)
from briefforge.llm.gateway import (
    PlannedTask,
    RunTokenTracker,
    TieredLLMGateway,
    TodoPlan,
    WorkerStepOutput,
    parse_structured_output,
)
from briefforge.llm.prompts import build_synthesis_prompt
from briefforge.storage.brief_db import BriefDatabase
from briefforge.tools.web_search import SourceRegistry, TrackedSearchTool
from briefforge.verifier.citation_auditor import CitationProvenanceAuditor
from configs.settings import Settings, get_settings

logger = logging.getLogger(__name__)


class RubricScore(BaseModel):
    """4-metric rubric evaluation output for a generated brief."""

    groundedness: float = Field(..., ge=0.0, le=1.0)
    goal_alignment: float = Field(..., ge=0.0, le=1.0)
    factual_completeness: float = Field(..., ge=0.0, le=1.0)
    retrieval_relevance: float = Field(..., ge=0.0, le=1.0)
    rationale: str = Field(default="", max_length=2000)


class BenchmarkCase(BaseModel):
    """Single stratified benchmark test case."""

    case_id: str
    split: Literal["sales_10", "consult_10", "interview_10"]
    company_name: str
    company_domain: str | None = None
    goal_mode: GoalMode
    user_context: str
    expected_focus_areas: list[str] = Field(..., min_length=3, max_length=4)

    def to_request(self) -> BriefRequest:
        return BriefRequest(
            company_name=self.company_name,
            company_domain=self.company_domain,
            goal_mode=self.goal_mode,
            user_context=self.user_context,
        )


JudgeFn = Callable[
    [BenchmarkCase, ExecutiveBrief, SourceRegistry],
    RubricScore | Awaitable[RubricScore],
]


class SingleShotBaselineRunner:
    """Single-search + single-LLM-call baseline without workspace isolation or planning."""

    def __init__(
        self,
        settings: Settings,
        gateway: LLMGatewayProtocol | None = None,
        search_client: Any | None = None,
    ) -> None:
        self.settings = settings
        self.gateway = gateway
        self.search_client = search_client

    async def generate_brief(
        self,
        req: BriefRequest,
    ) -> tuple[ExecutiveBrief, SourceRegistry, dict[str, float | int]]:
        """Execute a single search + single synthesis call for baseline comparison."""
        start_time = time.perf_counter()
        registry = SourceRegistry(max_calls=1)
        tracker = self.gateway.tracker if self.gateway is not None else RunTokenTracker()
        active_gateway = (
            self.gateway
            if self.gateway is not None
            else TieredLLMGateway(settings=self.settings, tracker=tracker)
        )
        search_tool = TrackedSearchTool(
            registry=registry,
            api_key=self.settings.tavily_api_key,
            timeout_sec=self.settings.tool_timeout_sec,
            client=self.search_client,
        )

        domain_hint = req.company_domain or ""
        query = f"{req.company_name} {domain_hint} {req.user_context[:60]}".strip()
        raw_obs = await search_tool.search(query)

        ws = VirtualWorkspace()
        ws.write_file("/workspace/single_shot.md", raw_obs, author="baseline")
        prompt_msgs = build_synthesis_prompt(req, ws.bundle_for_synthesis())
        raw_brief = await active_gateway.generate_structured_brief(prompt_msgs)

        audited, _ = CitationProvenanceAuditor().audit(raw_brief, registry)
        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        metrics: dict[str, float | int] = {
            "total_latency_ms": elapsed_ms,
            "search_calls_used": registry.calls_made,
            "unique_sources_indexed": len(registry.sources_by_id),
            "verified_citations_in_brief": len(audited.verified_sources),
            "total_prompt_tokens": tracker.prompt_tokens,
            "total_comp_tokens": tracker.completion_tokens,
            "estimated_cost_usd": round(tracker.estimated_cost_usd, 6),
        }
        return audited, registry, metrics


def _percentile_95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
    return float(ordered[idx])


def _citation_integrity_pass(brief: ExecutiveBrief, registry: SourceRegistry) -> bool:
    for item in brief.verified_sources:
        reg = registry.sources_by_id.get(item.source_id)
        if reg is None or reg.canonical_url != item.url:
            return False
    return True


def _content_tokens(text: str) -> set[str]:
    return {
        tok.strip(".,:;!?()[]{}\"'`").lower()
        for tok in text.split()
        if len(tok.strip(".,:;!?()[]{}\"'`")) > 3
    }


def _heuristic_rubric(
    case: BenchmarkCase,
    brief: ExecutiveBrief,
    registry: SourceRegistry,
) -> RubricScore:
    """Variant-blind deterministic rubric scorer used for offline dry-run evaluation."""
    all_claims = [
        *brief.recent_signals,
        *brief.product_and_tech_footprint,
        *brief.operational_pain_points,
    ]
    entailed_claims = 0
    distinct_cited_ids: set[str] = set()
    for pt in all_claims:
        valid_ids = [sid for sid in pt.source_ids if sid in registry.sources_by_id]
        if not valid_ids:
            continue
        distinct_cited_ids.update(valid_ids)
        claim_toks = _content_tokens(pt.claim)
        src_toks: set[str] = set()
        for sid in valid_ids:
            src = registry.sources_by_id[sid]
            src_toks.update(_content_tokens(f"{src.title} {src.snippet}"))
        if claim_toks & src_toks:
            entailed_claims += 1

    entailment_ratio = entailed_claims / len(all_claims) if all_claims else 0.0
    breadth_factor = min(1.0, len(distinct_cited_ids) / 2.0)
    groundedness = (0.85 * entailment_ratio + 0.15 * breadth_factor) if all_claims else 0.0

    angles_and_qs = " ".join(
        [
            *(f"{a.headline} {a.rationale}" for a in brief.tailored_action_angles),
            *brief.high_leverage_questions,
        ]
    ).lower()
    context_tokens = list(_content_tokens(case.user_context))[:6]
    ctx_overlap = (
        sum(1 for tok in context_tokens if tok in angles_and_qs) / max(1, len(context_tokens))
    )
    all_source_tokens: set[str] = set()
    for src in registry.all_sources():
        all_source_tokens.update(_content_tokens(f"{src.title} {src.snippet}"))

    linked_angles = sum(
        1
        for angle in brief.tailored_action_angles
        if any(sid in registry.sources_by_id for sid in angle.supporting_source_ids)
        and bool(_content_tokens(f"{angle.headline} {angle.rationale}") & all_source_tokens)
    )
    angle_linkage = linked_angles / max(1, len(brief.tailored_action_angles))
    goal_hit = 1.0 if brief.goal_mode == case.goal_mode else 0.0
    goal_alignment = min(1.0, 0.25 * goal_hit + 0.40 * ctx_overlap + 0.35 * angle_linkage)

    corpus = f"{brief.executive_snapshot} " + " ".join(pt.claim for pt in all_claims) + f" {angles_and_qs}"
    corpus_lower = corpus.lower()
    focus_hits = sum(
        1
        for topic in case.expected_focus_areas
        if any(tok in corpus_lower for tok in _content_tokens(topic))
    )
    focus_ratio = focus_hits / max(1, len(case.expected_focus_areas))
    populated_sections = sum(
        1
        for sec in (
            brief.recent_signals,
            brief.product_and_tech_footprint,
            brief.operational_pain_points,
        )
        if len(sec) > 0
    )
    factual_completeness = 0.60 * focus_ratio + 0.40 * (populated_sections / 3.0)

    sources = registry.all_sources()
    rel_hits = sum(
        1
        for src in sources
        if case.company_name.lower() in (src.title + " " + src.snippet).lower()
        or (case.company_domain and case.company_domain.lower() in src.canonical_url.lower())
    )
    precision = rel_hits / max(1, len(sources))
    source_breadth = min(1.0, rel_hits / 4.0)
    retrieval_relevance = 0.70 * precision + 0.30 * source_breadth

    return RubricScore(
        groundedness=round(groundedness, 4),
        goal_alignment=round(goal_alignment, 4),
        factual_completeness=round(factual_completeness, 4),
        retrieval_relevance=round(retrieval_relevance, 4),
        rationale="Variant-blind deterministic heuristic rubric score.",
    )


class _DryRunTavilyClient:
    """Offline mock Tavily client for `--dry-run-mock` benchmark evaluation."""

    def __init__(self, cases_by_name: dict[str, BenchmarkCase]) -> None:
        self.cases_by_name = cases_by_name

    async def search(self, query: str, max_results: int = 5) -> dict[str, Any]:
        matched: BenchmarkCase | None = None
        q_lower = query.lower()
        for name, case in self.cases_by_name.items():
            if name.lower() in q_lower:
                matched = case
                break

        if matched is None:
            return {"results": []}

        domain = matched.company_domain or "example.com"
        focus = matched.expected_focus_areas
        return {
            "results": [
                {
                    "url": f"https://{domain}/news?utm_source=eval",
                    "title": f"{matched.company_name} expands {focus[0]}",
                    "content": (
                        f"{matched.company_name} announced strategic progress in {focus[0]} "
                        f"and {focus[1]}."
                    ),
                },
                {
                    "url": f"https://{domain}/engineering",
                    "title": f"{matched.company_name} architecture and {focus[2]}",
                    "content": (
                        f"Engineering update detailing {focus[2]} and "
                        f"{focus[-1]} for {matched.company_name}."
                    ),
                },
            ]
        }


class _DryRunGateway:
    """Offline mock LLM gateway for `--dry-run-mock` benchmark evaluation."""

    def __init__(self, cases_by_name: dict[str, BenchmarkCase], baseline: bool = False) -> None:
        self.cases_by_name = cases_by_name
        self.baseline = baseline
        self.tracker = RunTokenTracker(
            prompt_tokens=600 if not baseline else 300,
            completion_tokens=250 if not baseline else 120,
            estimated_cost_usd=0.004 if not baseline else 0.002,
        )

    def _find_case(self, text: str) -> BenchmarkCase:
        lower = text.lower()
        for name, case in self.cases_by_name.items():
            if name.lower() in lower:
                return case
        return next(iter(self.cases_by_name.values()))

    async def generate_plan(self, messages: list[dict[str, str]]) -> TodoPlan:
        return TodoPlan(
            tasks=[
                PlannedTask(
                    worker_track="news_financials",
                    task_description="Research recent funding, leadership, and market news.",
                ),
                PlannedTask(
                    worker_track="product_stack",
                    task_description="Research core products and architecture footprint.",
                ),
                PlannedTask(
                    worker_track="pain_points",
                    task_description="Research operational bottlenecks and scaling pain points.",
                ),
            ]
        )

    async def complete_worker_step(self, messages: list[dict[str, str]]) -> WorkerStepOutput:
        case = self._find_case(messages[0]["content"] + " " + messages[1]["content"])
        if len(messages) <= 2:
            return WorkerStepOutput(search_queries=[f"{case.company_name} {case.expected_focus_areas[0]}"])
        return WorkerStepOutput(
            search_queries=[],
            distilled_markdown=(
                f"- {case.company_name} updates on {case.expected_focus_areas[0]} [SRC-01]\n"
                f"- Architecture notes covering {case.expected_focus_areas[2]} [SRC-02]"
            ),
        )

    async def generate_structured_brief(self, messages: list[dict[str, str]]) -> ExecutiveBrief:
        case = self._find_case(messages[-1]["content"])
        focus = case.expected_focus_areas
        context_tokens = " ".join(case.user_context.split()[:5])

        if self.baseline:
            return ExecutiveBrief(
                company_name=case.company_name,
                goal_mode=case.goal_mode,
                executive_snapshot=f"General overview of {case.company_name}.",
                recent_signals=[
                    CitedPoint(
                        claim=f"{case.company_name} operates in {focus[0]}.",
                        source_ids=["SRC-01"],
                    )
                ],
                product_and_tech_footprint=[],
                operational_pain_points=[],
                tailored_action_angles=[
                    ActionAngle(
                        headline="Standard Overview",
                        rationale="Generic account outreach summary.",
                        supporting_source_ids=["SRC-01"],
                    ),
                    ActionAngle(
                        headline="Follow-up Note",
                        rationale="Request an introductory meeting.",
                        supporting_source_ids=[],
                    ),
                ],
                high_leverage_questions=["What are your priorities?", "Who owns this?", "Timeline?"],
                evidence_gaps=[],
            )

        return ExecutiveBrief(
            company_name=case.company_name,
            goal_mode=case.goal_mode,
            executive_snapshot=(
                f"{case.company_name} is prioritizing {focus[0]} and {focus[1]}; "
                f"aligned with {context_tokens}."
            ),
            recent_signals=[
                CitedPoint(
                    claim=f"{case.company_name} expanded {focus[0]} and {focus[1]}.",
                    source_ids=["SRC-01"],
                )
            ],
            product_and_tech_footprint=[
                CitedPoint(
                    claim=f"Platform investments focus on {focus[2]}.",
                    source_ids=["SRC-02"],
                )
            ],
            operational_pain_points=[
                CitedPoint(
                    claim=f"Scaling demands center on {focus[-1]}.",
                    source_ids=["SRC-02"],
                )
            ],
            tailored_action_angles=[
                ActionAngle(
                    headline=f"Address {focus[0]}",
                    rationale=f"Tie {context_tokens} directly to {focus[1]}.",
                    supporting_source_ids=["SRC-01"],
                ),
                ActionAngle(
                    headline=f"Optimize {focus[2]}",
                    rationale=f"Mitigate {focus[-1]} with verified telemetry.",
                    supporting_source_ids=["SRC-02"],
                ),
            ],
            high_leverage_questions=[
                f"How are you measuring {focus[0]} outcomes?",
                f"What bottlenecks exist around {focus[2]}?",
                f"How does {context_tokens} map to your {focus[-1]} roadmap?",
            ],
            evidence_gaps=[],
        )


class BriefEvaluator:
    """Runs 4-metric evaluations on golden_companies.json and persists eval_runs."""

    def __init__(
        self,
        settings: Settings | None = None,
        db: BriefDatabase | None = None,
        orchestrator: Any | None = None,
        baseline_runner: SingleShotBaselineRunner | None = None,
        judge_fn: JudgeFn | None = None,
        gates_path: Path | str = Path("configs/eval_gates.yaml"),
        benchmark_path: Path | str = Path("benchmarks/golden_companies.json"),
    ) -> None:
        self.settings = settings if settings is not None else get_settings()
        self.db = db
        self.orchestrator = orchestrator
        self.baseline_runner = baseline_runner
        self.judge_fn = judge_fn
        self.gates_path = Path(gates_path)
        self.benchmark_path = Path(benchmark_path)

    def load_cases(
        self,
        split: str = "all",
        limit: int | None = None,
    ) -> list[BenchmarkCase]:
        """Load and validate stratified benchmark cases from JSON."""
        raw = json.loads(self.benchmark_path.read_text(encoding="utf-8"))
        cases = [BenchmarkCase.model_validate(item) for item in raw]
        if split != "all":
            cases = [c for c in cases if c.split == split]
        if limit is not None:
            cases = cases[:limit]
        return cases

    async def _llm_judge(
        self,
        case: BenchmarkCase,
        brief: ExecutiveBrief,
        registry: SourceRegistry,
    ) -> RubricScore:
        sources_summary = "\n".join(
            f"[{s.source_id}] ({s.canonical_url}) {s.title}: {s.snippet}"
            for s in registry.all_sources()
        )
        populated_sections = sum(
            1
            for sec in (
                brief.recent_signals,
                brief.product_and_tech_footprint,
                brief.operational_pain_points,
            )
            if len(sec) > 0
        )
        distinct_verified = len(brief.verified_sources)
        prompt = [
            {
                "role": "system",
                "content": (
                    "You are a strict, impartial account-intelligence evaluator. "
                    "Score strictly using these calibrated [0.0, 1.0] rubrics—reserve 0.90+ "
                    "only for genuinely comprehensive, multi-source, goal-tailored briefs:\n"
                    "1. groundedness: Claim-to-snippet entailment. Deduct if claims extrapolate "
                    "beyond cited snippets or rely on fewer than 3 distinct verified sources "
                    "(<=2 distinct sources should generally score <=0.80).\n"
                    "2. goal_alignment: Concrete linkage between specific retrieved company "
                    "signals and the user's `user_context` offering/role in "
                    "`tailored_action_angles` and `high_leverage_questions`. Generic pitch/role "
                    "boilerplate that ignores company specifics must score <=0.65.\n"
                    "3. factual_completeness: Coverage of `expected_focus_areas` across ALL 3 "
                    "factual sections (`recent_signals`, `product_and_tech_footprint`, "
                    "`operational_pain_points`) backed by multiple distinct sources. Missing "
                    "sections or shallow single-query snippets must score <=0.70.\n"
                    "4. retrieval_relevance: Precision AND breadth of `Sources` for the target "
                    "company across news, product/tech, and pain points (<=3 sources from a "
                    "single angle caps score <=0.75).\n\n"
                    "Return ONLY valid JSON (keep `rationale` concise, under 80 words) matching "
                    '{"groundedness": 0.0, "goal_alignment": 0.0, '
                    '"factual_completeness": 0.0, "retrieval_relevance": 0.0, "rationale": "..."}.'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Case: {case.model_dump_json()}\n\n"
                    f"Objective Evidence Stats: distinct_verified_sources={distinct_verified}, "
                    f"total_indexed_sources={len(registry.sources_by_id)}, "
                    f"populated_factual_sections={populated_sections}/3\n\n"
                    f"Sources:\n{sources_summary}\n\n"
                    f"Brief:\n{brief.model_dump_json()}"
                ),
            },
        ]
        gateway = TieredLLMGateway(settings=self.settings)
        raw, _ = await gateway.call_role("planner", prompt, response_format={"type": "json_object"})
        try:
            return parse_structured_output(raw, RubricScore)
        except (ValidationError, ValueError) as err:
            repair_prompt = [
                *prompt,
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": (
                        f"Previous JSON failed validation ({err}). "
                        "Return ONLY valid JSON with all 4 float scores in [0.0, 1.0] "
                        "and a concise string `rationale`."
                    ),
                },
            ]
            repaired, _ = await gateway.call_role(
                "planner", repair_prompt, response_format={"type": "json_object"}
            )
            return parse_structured_output(repaired, RubricScore)

    async def _score_case(
        self,
        case: BenchmarkCase,
        brief: ExecutiveBrief,
        registry: SourceRegistry,
        dry_run_mock: bool,
    ) -> RubricScore:
        if self.judge_fn is not None:
            res = self.judge_fn(case, brief, registry)
            return await res if inspect.isawaitable(res) else res
        if dry_run_mock:
            return _heuristic_rubric(case, brief, registry)
        return await self._llm_judge(case, brief, registry)

    async def _evaluate_variant(
        self,
        cases: list[BenchmarkCase],
        variant: Literal["briefforge", "baseline"],
        dry_run_mock: bool,
        delay_sec: float = 0.0,
    ) -> dict[str, Any]:
        cases_by_name = {c.company_name: c for c in cases}
        latencies: list[float] = []
        costs: list[float] = []
        g_scores: list[float] = []
        a_scores: list[float] = []
        c_scores: list[float] = []
        r_scores: list[float] = []
        q_scores: list[float] = []
        errors: list[dict[str, str]] = []
        schema_passes = 0
        citation_passes = 0

        for idx, case in enumerate(cases):
            req = case.to_request()
            try:
                if variant == "baseline":
                    if self.baseline_runner is not None:
                        brief, registry, metrics = await self.baseline_runner.generate_brief(req)
                    else:
                        runner = SingleShotBaselineRunner(
                            settings=self.settings,
                            gateway=_DryRunGateway(cases_by_name, baseline=True)
                            if dry_run_mock
                            else None,
                            search_client=_DryRunTavilyClient(cases_by_name)
                            if dry_run_mock
                            else None,
                        )
                        brief, registry, metrics = await runner.generate_brief(req)
                else:
                    if self.orchestrator is not None:
                        res = await self.orchestrator.generate_brief(req)
                        brief, registry, metrics = res.brief, res.registry, res.metrics
                    else:
                        orch = BriefForgeOrchestrator(
                            settings=self.settings,
                            gateway=_DryRunGateway(cases_by_name, baseline=False)
                            if dry_run_mock
                            else None,
                            search_tool=(
                                TrackedSearchTool(
                                    registry=SourceRegistry(
                                        max_calls=self.settings.max_search_calls_per_run
                                    ),
                                    client=_DryRunTavilyClient(cases_by_name),
                                )
                                if dry_run_mock
                                else None
                            ),
                        )
                        res = await orch.generate_brief(req)
                        brief, registry, metrics = res.brief, res.registry, res.metrics

                ExecutiveBrief.model_validate(brief.model_dump())
                schema_passes += 1
                if _citation_integrity_pass(brief, registry):
                    citation_passes += 1

                score = await self._score_case(case, brief, registry, dry_run_mock=dry_run_mock)
                g_scores.append(score.groundedness)
                a_scores.append(score.goal_alignment)
                c_scores.append(score.factual_completeness)
                r_scores.append(score.retrieval_relevance)
                q_scores.append(
                    composite_quality(
                        score.groundedness,
                        score.goal_alignment,
                        score.factual_completeness,
                        score.retrieval_relevance,
                    )
                )
                latencies.append(float(metrics.get("total_latency_ms", 0.0)))
                costs.append(float(metrics.get("estimated_cost_usd", 0.0)))
            except Exception as exc:
                logger.exception(
                    "Evaluation case %s failed (%s)",
                    case.case_id,
                    variant,
                )
                errors.append(
                    {
                        "case_id": case.case_id,
                        "variant": variant,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                g_scores.append(0.0)
                a_scores.append(0.0)
                c_scores.append(0.0)
                r_scores.append(0.0)
                q_scores.append(0.0)
                latencies.append(float(self.settings.run_timeout_sec * 1000.0))
                costs.append(0.0)

            if delay_sec > 0.0 and idx < len(cases) - 1:
                await asyncio.sleep(delay_sec)

        total = len(cases)
        return {
            "system_variant": variant,
            "is_baseline": variant == "baseline",
            "total_cases": total,
            "mean_correctness": round(sum(c_scores) / max(1, total), 4),
            "mean_groundedness": round(sum(g_scores) / max(1, total), 4),
            "mean_goal_relevance": round(sum(a_scores) / max(1, total), 4),
            "mean_goal_alignment": round(sum(a_scores) / max(1, total), 4),
            "mean_retrieval_rel": round(sum(r_scores) / max(1, total), 4),
            "mean_composite_q": round(sum(q_scores) / max(1, total), 4),
            "schema_compliance": round(schema_passes / max(1, total), 4),
            "citation_integrity": round(citation_passes / max(1, total), 4),
            "wilson_ci_schema": wilson_ci(schema_passes, total),
            "wilson_ci_citation": wilson_ci(citation_passes, total),
            "p95_latency_ms": round(_percentile_95(latencies), 2),
            "mean_cost_usd": round(sum(costs) / max(1, total), 6),
            "composite_scores": q_scores,
            "errors": errors,
        }

    async def run_evaluation(
        self,
        split: str = "all",
        limit: int | None = None,
        mode: Literal["baseline", "briefforge", "compare"] = "briefforge",
        dry_run_mock: bool = False,
        delay_sec: float = 0.0,
    ) -> dict[str, Any]:
        """Execute evaluation for the requested split/mode, check gates, and save to DB."""
        cases = self.load_cases(split=split, limit=limit)
        if not cases:
            raise ValueError(f"No benchmark cases found for split={split!r}.")

        gates = load_eval_gates(self.gates_path) if self.gates_path.exists() else {}

        baseline_summary: dict[str, Any] | None = None
        if mode in ("baseline", "compare"):
            baseline_summary = await self._evaluate_variant(
                cases,
                variant="baseline",
                dry_run_mock=dry_run_mock,
                delay_sec=delay_sec,
            )
            if self.db is not None and mode == "baseline":
                eval_id = str(uuid.uuid4())
                self.db.save_eval_run(
                    eval_run_id=eval_id,
                    system_variant="baseline",
                    total_cases=baseline_summary["total_cases"],
                    mean_correctness=baseline_summary["mean_correctness"],
                    mean_groundedness=baseline_summary["mean_groundedness"],
                    mean_goal_relevance=baseline_summary["mean_goal_relevance"],
                    mean_retrieval_rel=baseline_summary["mean_retrieval_rel"],
                    schema_compliance=baseline_summary["schema_compliance"],
                    p95_latency_ms=baseline_summary["p95_latency_ms"],
                    promotion_status="BASELINE",
                )
                baseline_summary["eval_run_id"] = eval_id
                baseline_summary["promotion_status"] = "BASELINE"
                baseline_summary["gate_results"] = []
                return baseline_summary

        cand_summary = await self._evaluate_variant(
            cases,
            variant="briefforge",
            dry_run_mock=dry_run_mock,
            delay_sec=delay_sec,
        )

        if baseline_summary is not None:
            cand_summary["bootstrap_delta_ci"] = paired_bootstrap_ci(
                baseline_summary["composite_scores"],
                cand_summary["composite_scores"],
            )
            cand_summary["goal_alignment_lift"] = round(
                cand_summary["mean_goal_alignment"] - baseline_summary["mean_goal_alignment"],
                4,
            )
        else:
            cand_summary["bootstrap_delta_ci"] = None
            cand_summary["goal_alignment_lift"] = cand_summary["mean_goal_alignment"]

        promo_status, gate_results = evaluate_promotion_gates(
            cand_summary,
            baseline_summary=baseline_summary,
            gates=gates,
        )
        eval_id = str(uuid.uuid4())
        cand_summary["eval_run_id"] = eval_id
        cand_summary["promotion_status"] = promo_status
        cand_summary["gate_results"] = gate_results
        if baseline_summary is not None:
            cand_summary["baseline_summary"] = {
                k: v for k, v in baseline_summary.items() if k != "composite_scores"
            }

        if self.db is not None:
            if baseline_summary is not None:
                self.db.save_eval_run(
                    eval_run_id=str(uuid.uuid4()),
                    system_variant="baseline",
                    total_cases=baseline_summary["total_cases"],
                    mean_correctness=baseline_summary["mean_correctness"],
                    mean_groundedness=baseline_summary["mean_groundedness"],
                    mean_goal_relevance=baseline_summary["mean_goal_relevance"],
                    mean_retrieval_rel=baseline_summary["mean_retrieval_rel"],
                    schema_compliance=baseline_summary["schema_compliance"],
                    p95_latency_ms=baseline_summary["p95_latency_ms"],
                    promotion_status="BASELINE",
                )
            self.db.save_eval_run(
                eval_run_id=eval_id,
                system_variant="briefforge",
                total_cases=cand_summary["total_cases"],
                mean_correctness=cand_summary["mean_correctness"],
                mean_groundedness=cand_summary["mean_groundedness"],
                mean_goal_relevance=cand_summary["mean_goal_relevance"],
                mean_retrieval_rel=cand_summary["mean_retrieval_rel"],
                schema_compliance=cand_summary["schema_compliance"],
                p95_latency_ms=cand_summary["p95_latency_ms"],
                promotion_status=promo_status,
            )

        return cand_summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run BriefForge 4-metric evaluation harness.")
    parser.add_argument(
        "--split",
        default="all",
        choices=("all", "sales_10", "consult_10", "interview_10"),
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--mode",
        default="compare",
        choices=("baseline", "briefforge", "compare"),
    )
    parser.add_argument("--dry-run-mock", action="store_true")
    parser.add_argument("--delay-sec", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    settings = get_settings()
    db = BriefDatabase(settings.db_path)
    db.init_schema()
    evaluator = BriefEvaluator(settings=settings, db=db)
    summary = asyncio.run(
        evaluator.run_evaluation(
            split=args.split,
            limit=args.limit,
            mode=args.mode,
            dry_run_mock=args.dry_run_mock,
            delay_sec=args.delay_sec,
        )
    )
    printable = {k: v for k, v in summary.items() if k != "composite_scores"}
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
