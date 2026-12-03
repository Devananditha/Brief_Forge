"""Phase 6 offline tests for stratified benchmark, statistical gates, and eval harness."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from briefforge.api.main import create_app
from briefforge.eval.brief_evaluator import BenchmarkCase, BriefEvaluator
from briefforge.eval.stats_gates import (
    composite_quality,
    evaluate_promotion_gates,
    load_eval_gates,
    paired_bootstrap_ci,
    wilson_ci,
)
from briefforge.storage.brief_db import BriefDatabase
from configs.settings import Settings


def test_golden_benchmark_has_30_stratified_cases_validating_brief_request() -> None:
    raw = json.loads(Path("benchmarks/golden_companies.json").read_text(encoding="utf-8"))
    assert len(raw) == 30

    split_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    for item in raw:
        case = BenchmarkCase.model_validate(item)
        req = case.to_request()
        assert req.company_name == case.company_name
        split_counts[case.split] += 1
        mode_counts[case.goal_mode] += 1

    assert split_counts == {"sales_10": 10, "consult_10": 10, "interview_10": 10}
    assert mode_counts == {"SALES_PITCH": 10, "CONSULTING_PROPOSAL": 10, "INTERVIEW_PREP": 10}


def test_statistical_helpers_wilson_bootstrap_and_composite() -> None:
    q = composite_quality(g=0.95, a=0.90, c=0.80, r=0.85)
    expected_q = 0.35 * 0.95 + 0.30 * 0.90 + 0.20 * 0.80 + 0.15 * 0.85
    assert q == pytest.approx(expected_q)

    low, high = wilson_ci(successes=29, total=30)
    assert 0.0 <= low < (29 / 30) < high <= 1.0

    low_zero, high_zero = wilson_ci(successes=0, total=0)
    assert (low_zero, high_zero) == (0.0, 0.0)

    baseline = [0.60, 0.62, 0.58, 0.65, 0.61]
    candidate = [0.85, 0.88, 0.84, 0.90, 0.87]
    delta_1, lo_1, hi_1 = paired_bootstrap_ci(baseline, candidate, n_resamples=2000, seed=42)
    delta_2, lo_2, hi_2 = paired_bootstrap_ci(baseline, candidate, n_resamples=2000, seed=42)

    assert (delta_1, lo_1, hi_1) == (delta_2, lo_2, hi_2)
    assert delta_1 > 0.20
    assert lo_1 <= delta_1 <= hi_1


def test_evaluate_promotion_gates_promoted_and_not_promoted() -> None:
    gates = load_eval_gates("configs/eval_gates.yaml")
    baseline_summary = {"mean_goal_alignment": 0.65}

    passing_summary = {
        "citation_integrity": 1.0,
        "schema_compliance": 1.0,
        "mean_groundedness": 0.94,
        "mean_goal_alignment": 0.88,
        "p95_latency_ms": 12000.0,
        "mean_cost_usd": 0.015,
    }
    status, results = evaluate_promotion_gates(passing_summary, baseline_summary, gates)
    assert status == "PROMOTED"
    assert len(results) == 6
    assert all(r["passed"] for r in results)

    low_grounded = {**passing_summary, "mean_groundedness": 0.85}
    status_g, results_g = evaluate_promotion_gates(low_grounded, baseline_summary, gates)
    assert status_g == "NOT_PROMOTED"
    assert any(r["gate"] == "min_groundedness" and not r["passed"] for r in results_g)

    high_latency = {**passing_summary, "p95_latency_ms": 40000.0}
    status_l, results_l = evaluate_promotion_gates(high_latency, baseline_summary, gates)
    assert status_l == "NOT_PROMOTED"
    assert any(r["gate"] == "max_p95_latency_ms" and not r["passed"] for r in results_l)


@pytest.mark.asyncio
async def test_brief_evaluator_end_to_end_persists_and_serves_eval_runs(tmp_path: Path) -> None:
    settings = Settings(db_path=tmp_path / "eval_test.db")
    db = BriefDatabase(settings.db_path)
    db.init_schema()

    evaluator = BriefEvaluator(settings=settings, db=db)
    summary = await evaluator.run_evaluation(
        split="sales_10",
        limit=3,
        mode="compare",
        dry_run_mock=True,
    )

    assert summary["total_cases"] == 3
    assert summary["schema_compliance"] == 1.0
    assert summary["citation_integrity"] == 1.0
    assert summary["bootstrap_delta_ci"] is not None
    assert summary["bootstrap_delta_ci"][0] > 0.0
    assert summary["promotion_status"] in ("PROMOTED", "NOT_PROMOTED")

    app = create_app(settings=settings, db=db)
    with TestClient(app) as client:
        runs_res = client.get("/api/v1/eval/runs")
        assert runs_res.status_code == 200
        runs = runs_res.json()
        assert len(runs) == 2
        assert {r["system_variant"] for r in runs} == {"baseline", "briefforge"}
        assert runs[0]["total_cases"] == 3

        summary_res = client.get("/api/v1/eval/summary")
        assert summary_res.status_code == 200
        assert summary_res.json()["total_runs"] == 2
