"""Phase 1 & 2 offline tests for Pydantic v2 contracts and goal-conditioned prompt builders."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from briefforge.api.schemas import ActionAngle, BriefRequest, CitedPoint, ExecutiveBrief
from briefforge.llm.prompts import (
    build_planner_prompt,
    build_synthesis_prompt,
    build_worker_prompt,
)


def test_brief_request_forbids_extra_fields() -> None:
    req = BriefRequest(
        company_name="Acme Robotics",
        company_domain="acmerobotics.io",
        goal_mode="SALES_PITCH",
        user_context="Selling cloud observability for robotics fleets.",
    )
    assert req.goal_mode == "SALES_PITCH"

    with pytest.raises(ValidationError):
        BriefRequest(
            company_name="Acme Robotics",
            goal_mode="SALES_PITCH",
            user_context="Selling cloud observability.",
            unexpected_field="nope",
        )


def test_prompt_builders_inject_current_year_and_goal_mode() -> None:
    current_year = str(datetime.now(UTC).year)
    bundle = "=== FILE: /workspace/news_signals.md (author: news_financials) ===\nRaised Series B [SRC-01]"

    synth_texts: dict[str, str] = {}
    for mode in ("SALES_PITCH", "CONSULTING_PROPOSAL", "INTERVIEW_PREP"):
        req = BriefRequest(
            company_name="Acme Robotics",
            company_domain="acmerobotics.io",
            goal_mode=mode,
            user_context="Cloud telemetry and ML infra.",
        )
        planner_msgs = build_planner_prompt(req)
        worker_msgs = build_worker_prompt(
            req=req,
            track="news_financials",
            task_description="Research recent funding.",
            target_path="/workspace/news_signals.md",
        )
        synth_msgs = build_synthesis_prompt(req, bundle)

        assert current_year in planner_msgs[0]["content"]
        assert current_year in worker_msgs[0]["content"]
        assert "acmerobotics.io" in worker_msgs[0]["content"]
        assert "[SRC-XX]" in worker_msgs[0]["content"]
        assert current_year in synth_msgs[0]["content"]
        assert mode in synth_msgs[0]["content"]
        synth_texts[mode] = synth_msgs[0]["content"]

    assert len(set(synth_texts.values())) == 3


def test_executive_brief_cardinality_and_citation_constraints() -> None:
    brief = ExecutiveBrief(
        company_name="Acme Robotics",
        goal_mode="CONSULTING_PROPOSAL",
        executive_snapshot="Acme Robotics is scaling autonomous warehouse fleets.",
        recent_signals=[CitedPoint(claim="Acme raised $40M Series B.", source_ids=["SRC-01"])],
        product_and_tech_footprint=[],
        operational_pain_points=[],
        tailored_action_angles=[
            ActionAngle(headline="Fleet Telemetry Audit", rationale="Reduce downtime."),
            ActionAngle(headline="CI/CD Pipeline Review", rationale="Speed up releases."),
        ],
        high_leverage_questions=[
            "What is your current telemetry ingestion latency?",
            "How are OTA firmware rollbacks handled?",
            "Which warehouse sites have the highest incident rate?",
        ],
        evidence_gaps=["No public tech stack details found."],
    )
    assert len(brief.tailored_action_angles) == 2

    with pytest.raises(ValidationError):
        CitedPoint(claim="Unsupported claim without source IDs.", source_ids=[])

    with pytest.raises(ValidationError):
        ExecutiveBrief(
            company_name="Acme Robotics",
            goal_mode="SALES_PITCH",
            executive_snapshot="Snapshot",
            recent_signals=[],
            product_and_tech_footprint=[],
            operational_pain_points=[],
            tailored_action_angles=[
                ActionAngle(headline="Only One Angle", rationale="Too few angles."),
            ],
            high_leverage_questions=["Q1?", "Q2?", "Q3?"],
        )
