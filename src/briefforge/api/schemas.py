"""Pydantic v2 data contracts for BriefForge API and synthesis outputs."""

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
