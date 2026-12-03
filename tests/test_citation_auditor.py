"""Phase 4 offline tests for CitationProvenanceAuditor and 1-page brief exporters."""

from __future__ import annotations

from briefforge.api.schemas import ActionAngle, CitedPoint, ExecutiveBrief
from briefforge.tools.web_search import SourceRegistry
from briefforge.verifier.citation_auditor import CitationProvenanceAuditor
from briefforge.verifier.exporter import render_html, render_markdown


def _sample_registry() -> SourceRegistry:
    registry = SourceRegistry()
    registry.register(
        url="https://acme.io/series-b?utm_source=x",
        title="Acme Raises $40M Series B",
        snippet="Acme announced $40M Series B led by Horizon.",
        query_used="Acme Series B",
    )
    registry.register(
        url="https://acme.io/platform",
        title="Acme Cloud Platform",
        snippet="Kubernetes-native telemetry engine.",
        query_used="Acme platform",
    )
    registry.register(
        url="https://acme.io/unused-blog",
        title="Uncited Company Picnic Post",
        snippet="Annual picnic recap.",
        query_used="Acme news",
    )
    return registry


def test_auditor_strips_fabricated_ids_and_normalizes_valid_ids() -> None:
    registry = _sample_registry()
    auditor = CitationProvenanceAuditor()

    raw_brief = ExecutiveBrief(
        company_name="Acme <script>alert(1)</script> Corp",
        goal_mode="SALES_PITCH",
        executive_snapshot="Acme is expanding enterprise telemetry.",
        recent_signals=[
            CitedPoint(
                claim="Acme raised $40M Series B funding.",
                source_ids=["[src-01]", "SRC-01", "SRC-99"],
            ),
            CitedPoint(
                claim="Acme secretly acquired BetaCorp for $500M.",
                source_ids=["SRC-99"],
            ),
        ],
        product_and_tech_footprint=[
            CitedPoint(
                claim="Acme runs on a Kubernetes-native engine.",
                source_ids=["[SRC-88]"],
            )
        ],
        operational_pain_points=[],
        tailored_action_angles=[
            ActionAngle(
                headline="Target post-Series B rollout",
                rationale="Scale visibility across new clusters.",
                supporting_source_ids=["src-01", "SRC-404"],
            ),
            ActionAngle(
                headline="Kubernetes cost optimization",
                rationale="Reduce cluster overhead.",
                supporting_source_ids=["SRC-02"],
            ),
        ],
        high_leverage_questions=["Q1?", "Q2?", "Q3?"],
        evidence_gaps=[],
    )

    audited, warnings = auditor.audit(raw_brief, registry)

    # SRC-99, SRC-88, SRC-404 warned and stripped
    assert any("SRC-99" in w for w in warnings)
    assert any("SRC-88" in w for w in warnings)
    assert any("SRC-404" in w for w in warnings)

    # Lowercase/bracketed [src-01] normalized & deduplicated
    assert len(audited.recent_signals) == 1
    assert audited.recent_signals[0].source_ids == ["SRC-01"]

    # Entire section emptied without crashing Pydantic validation
    assert audited.product_and_tech_footprint == []

    # Dropped claims recorded in evidence_gaps
    assert any("Acme secretly acquired BetaCorp" in g for g in audited.evidence_gaps)
    assert any("Kubernetes-native engine" in g for g in audited.evidence_gaps)

    # ActionAngle supporting_source_ids filtered cleanly
    assert audited.tailored_action_angles[0].supporting_source_ids == ["SRC-01"]
    assert audited.tailored_action_angles[1].supporting_source_ids == ["SRC-02"]

    # verified_sources contains ONLY SRC-01 and SRC-02 (never uncited SRC-03)
    assert [s.source_id for s in audited.verified_sources] == ["SRC-01", "SRC-02"]
    assert audited.verified_sources[0].url == "https://acme.io/series-b"


def test_exporters_render_all_sections_and_escape_html() -> None:
    registry = _sample_registry()
    auditor = CitationProvenanceAuditor()
    raw_brief = ExecutiveBrief(
        company_name="Acme <script>alert('xss')</script>",
        goal_mode="CONSULTING_PROPOSAL",
        executive_snapshot="Snapshot with <b>bold</b> text.",
        recent_signals=[
            CitedPoint(claim="Acme raised $40M Series B.", source_ids=["SRC-01"]),
        ],
        product_and_tech_footprint=[
            CitedPoint(claim="Kubernetes telemetry engine.", source_ids=["SRC-02"]),
        ],
        operational_pain_points=[],
        tailored_action_angles=[
            ActionAngle(
                headline="Telemetry Audit",
                rationale="Benchmark ingestion pipeline.",
                supporting_source_ids=["SRC-02"],
            ),
            ActionAngle(
                headline="Post-Funding Roadmap",
                rationale="Align architecture with growth.",
                supporting_source_ids=["SRC-01"],
            ),
        ],
        high_leverage_questions=[
            "How do you handle spikes?",
            "What is your p99 ingestion latency?",
            "Where are the team bottlenecks?",
        ],
        evidence_gaps=["No public pain point disclosures found."],
    )
    audited, _ = auditor.audit(raw_brief, registry)

    md = render_markdown(audited, user_context="Cloud architecture advisory")
    assert "## Executive Snapshot" in md
    assert "## Recent Signals" in md
    assert "## Evidence Gaps" in md
    assert "## Verified Sources" in md
    assert "https://acme.io/series-b" in md
    assert "[[SRC-01]](https://acme.io/series-b)" in md
    assert "Cloud architecture advisory" in md

    html_doc = render_html(audited, user_context="<img src=x onerror=alert(1)>")
    assert "<script>alert" not in html_doc
    assert "&lt;script&gt;alert" in html_doc
    assert "&lt;img src=x onerror=alert(1)&gt;" in html_doc
    assert "https://acme.io/series-b" in html_doc
    assert "Evidence Gaps" in html_doc
    assert "@media print" in html_doc
