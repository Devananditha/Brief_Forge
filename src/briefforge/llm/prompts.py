"""Versioned prompt builders for BriefForge planner, workers, and synthesizer."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from briefforge.api.schemas import BriefRequest, ExecutiveBrief, GoalMode
from briefforge.llm.gateway import WorkerTrack

PROMPT_VERSION = "v1.0"

TRACK_DESCRIPTIONS: dict[WorkerTrack, str] = {
    "news_financials": (
        "Recent news, funding rounds, revenue/headcount signals, leadership changes, "
        "partnerships, and strategic announcements."
    ),
    "product_stack": (
        "Core products, pricing/packaging, target customers, engineering blog, "
        "cloud/data/AI technology stack, and recent product launches."
    ),
    "pain_points": (
        "Operational bottlenecks, scaling challenges, customer/employee reviews, "
        "competitive pressures, and hiring/capability gaps."
    ),
}

GOAL_MODE_INSTRUCTIONS: dict[GoalMode, str] = {
    "SALES_PITCH": (
        "GOAL MODE = SALES_PITCH: Frame insights for an outbound B2B sales pitch. "
        "Emphasize buyer urgency, measurable ROI, and commercial triggers. "
        "Craft `tailored_action_angles` as concrete pitch hooks tying the user's offering "
        "directly to observed company signals, and `high_leverage_questions` as sharp "
        "discovery questions for an executive or champion call."
    ),
    "CONSULTING_PROPOSAL": (
        "GOAL MODE = CONSULTING_PROPOSAL: Frame insights for a strategic/technical "
        "consulting engagement proposal. Emphasize diagnostic hypotheses, execution risks, "
        "and architecture/process gaps. Craft `tailored_action_angles` as scoped engagement "
        "workstreams or quick-win deliverables, and `high_leverage_questions` as executive "
        "scoping & alignment questions."
    ),
    "INTERVIEW_PREP": (
        "GOAL MODE = INTERVIEW_PREP: Frame insights for a candidate preparing for an "
        "interview at the target company. Emphasize product strategy, technical/operational "
        "challenges, and where the candidate's background creates immediate leverage. "
        "Craft `tailored_action_angles` as high-impact talking points or 30-60-90 day ideas, "
        "and `high_leverage_questions` as thoughtful questions to ask the interviewers."
    ),
}


def _current_year() -> int:
    return datetime.now(UTC).year


def _company_header(req: BriefRequest) -> str:
    domain_part = f" (domain: {req.company_domain})" if req.company_domain else ""
    return f"{req.company_name}{domain_part}"


def build_planner_prompt(req: BriefRequest) -> list[dict[str, str]]:
    """Build the Lead Planner prompt to produce a 3-track `TodoPlan` (`write_todos`)."""
    year = _current_year()
    company_label = _company_header(req)
    system = (
        f"[BriefForge Planner {PROMPT_VERSION}] You are the Lead Research Planner. "
        f"Current calendar year: {year}.\n"
        "Decompose account intelligence into EXACTLY 3 disjoint research tasks for:\n"
        "1. `news_financials`\n"
        "2. `product_stack`\n"
        "3. `pain_points`\n\n"
        "Return ONLY valid JSON matching:\n"
        '{"tasks": [{"worker_track": "news_financials", "task_description": "..."}, '
        '{"worker_track": "product_stack", "task_description": "..."}, '
        '{"worker_track": "pain_points", "task_description": "..."}]}'
    )
    user = (
        f"Target Company: {company_label}\n"
        f"Goal Mode: {req.goal_mode}\n"
        f"User Context: {req.user_context}\n\n"
        "Write concise, specific task descriptions for each of the 3 tracks."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_worker_prompt(
    req: BriefRequest,
    track: WorkerTrack,
    task_description: str,
    target_path: str,
    max_turns: int = 3,
) -> list[dict[str, str]]:
    """Build an isolated worker prompt anchored to current year and strict SRC-XX rules."""
    year = _current_year()
    company_label = _company_header(req)
    track_focus = TRACK_DESCRIPTIONS[track]

    system = (
        f"[BriefForge Worker {PROMPT_VERSION} | Track: {track}] "
        f"Current calendar year: {year}.\n"
        f"Your mission: {track_focus}\n"
        f"You have at most {max_turns} turns to search and distill findings for `{target_path}`.\n\n"
        "STRICT RULES:\n"
        "1. Cite ONLY `[SRC-XX]` IDs returned by the search tool (e.g., `[SRC-01]`). "
        "NEVER invent or output raw URLs.\n"
        "2. Anchor queries with the company name"
        + (f" or domain `{req.company_domain}`" if req.company_domain else "")
        + f" and year `{year}` when researching recent events.\n"
        "3. When you have enough evidence (or if search returns sparse/no results), "
        "populate `distilled_markdown` with concise Markdown bullets (target <= 1,200 tokens), "
        "every factual bullet ending with `[SRC-XX]`.\n"
        "4. If no verifiable public evidence is found, state that transparently in "
        "`distilled_markdown` instead of guessing.\n\n"
        "Return ONLY a single valid JSON object (do NOT emit tool/function calls) matching:\n"
        '{"search_queries": ["query 1", "query 2"], "distilled_markdown": null}'
    )
    user = (
        f"Target Company: {company_label}\n"
        f"Goal Mode: {req.goal_mode}\n"
        f"User Context: {req.user_context}\n"
        f"Assigned Task: {task_description}\n"
        f"Target Workspace File: {target_path}\n\n"
        "Generate 1-2 targeted search queries to start."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_synthesis_prompt(req: BriefRequest, workspace_bundle: str) -> list[dict[str, str]]:
    """Build the goal-conditioned synthesis prompt from distilled workspace files."""
    year = _current_year()
    company_label = _company_header(req)
    mode_guidance = GOAL_MODE_INSTRUCTIONS[req.goal_mode]
    schema_json = json.dumps(ExecutiveBrief.model_json_schema())

    system = (
        f"[BriefForge Synthesizer {PROMPT_VERSION}] "
        f"Current calendar year: {year}.\n"
        f"{mode_guidance}\n\n"
        "STRICT PROVENANCE RULES:\n"
        "1. NEVER invent raw URLs or fabricate facts. Cite ONLY `SRC-XX` IDs that appear "
        "in the provided workspace notes.\n"
        "2. Every `CitedPoint` in `recent_signals`, `product_and_tech_footprint`, and "
        "`operational_pain_points` MUST include at least one valid `SRC-XX` in `source_ids`.\n"
        "3. If public evidence for a section is sparse or missing, leave that list shorter "
        "(or empty) and record a transparent explanation in `evidence_gaps`.\n"
        "4. Leave `verified_sources` as `[]` (deterministic Python verification populates it).\n"
        "5. Return ONLY valid JSON matching this schema:\n"
        f"{schema_json}"
    )
    user = (
        f"Target Company: {company_label}\n"
        f"Goal Mode: {req.goal_mode}\n"
        f"User Context: {req.user_context}\n\n"
        "=== DISTILLED WORKSPACE NOTES ===\n"
        f"{workspace_bundle}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
