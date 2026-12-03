"""Statistical tests and pre-registered promotion gate evaluator for BriefForge."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

import yaml


def composite_quality(g: float, a: float, c: float, r: float) -> float:
    """Compute weighted composite quality Q = 0.35*G + 0.30*A + 0.20*C + 0.15*R."""
    return 0.35 * g + 0.30 * a + 0.20 * c + 0.15 * r


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Compute the Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    if successes < 0 or successes > total:
        raise ValueError(f"Invalid successes={successes} for total={total}.")

    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def paired_bootstrap_ci(
    baseline_scores: list[float],
    candidate_scores: list[float],
    n_resamples: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute paired bootstrap mean delta (candidate - baseline) and 95% CI."""
    if not baseline_scores or len(baseline_scores) != len(candidate_scores):
        raise ValueError("baseline_scores and candidate_scores must be non-empty and equal length.")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive.")

    n = len(baseline_scores)
    deltas = [c - b for b, c in zip(baseline_scores, candidate_scores, strict=True)]
    mean_delta = sum(deltas) / n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        sample_sum = sum(deltas[rng.randrange(n)] for _ in range(n))
        boot_means.append(sample_sum / n)
    boot_means.sort()

    low_idx = max(0, int(0.025 * (n_resamples - 1)))
    high_idx = min(n_resamples - 1, int(0.975 * (n_resamples - 1)))
    return (mean_delta, boot_means[low_idx], boot_means[high_idx])


def load_eval_gates(path: Path | str) -> dict[str, Any]:
    """Load pre-registered promotion gate thresholds from YAML."""
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def evaluate_promotion_gates(
    summary: dict[str, Any],
    baseline_summary: dict[str, Any] | None,
    gates: dict[str, Any],
) -> tuple[str, list[dict[str, Any]]]:
    """Evaluate candidate summary metrics against pre-registered promotion gates."""
    if summary.get("is_baseline"):
        return ("BASELINE", [])

    cfg = gates.get("gates", gates)

    min_citation = float(
        cfg.get("min_citation_integrity", cfg.get("min_deterministic_url_integrity", 1.0))
    )
    min_schema = float(cfg.get("min_schema_compliance", 0.99))
    min_grounded = float(
        cfg.get("min_groundedness", cfg.get("min_mean_groundedness", 0.90))
    )
    min_lift = float(
        cfg.get("min_goal_alignment_lift", cfg.get("min_goal_alignment_lift_vs_baseline", 0.15))
    )
    max_p95 = float(cfg.get("max_p95_latency_ms", 35000.0))
    max_cost = float(cfg.get("max_mean_cost_usd", 0.04))

    actual_citation = float(summary.get("citation_integrity", 0.0))
    actual_schema = float(summary.get("schema_compliance", 0.0))
    actual_grounded = float(summary.get("mean_groundedness", 0.0))
    actual_p95 = float(summary.get("p95_latency_ms", float("inf")))
    actual_cost = float(summary.get("mean_cost_usd", 0.0))

    if baseline_summary is not None:
        cand_align = float(
            summary.get("mean_goal_alignment", summary.get("mean_goal_relevance", 0.0))
        )
        base_align = float(
            baseline_summary.get(
                "mean_goal_alignment", baseline_summary.get("mean_goal_relevance", 0.0)
            )
        )
        actual_lift = cand_align - base_align
    else:
        actual_lift = float(summary.get("goal_alignment_lift", 0.0))

    gate_results: list[dict[str, Any]] = [
        {
            "gate": "min_citation_integrity",
            "threshold": min_citation,
            "actual": round(actual_citation, 4),
            "passed": actual_citation >= min_citation,
        },
        {
            "gate": "min_schema_compliance",
            "threshold": min_schema,
            "actual": round(actual_schema, 4),
            "passed": actual_schema >= min_schema,
        },
        {
            "gate": "min_groundedness",
            "threshold": min_grounded,
            "actual": round(actual_grounded, 4),
            "passed": actual_grounded >= min_grounded,
        },
        {
            "gate": "min_goal_alignment_lift",
            "threshold": min_lift,
            "actual": round(actual_lift, 4),
            "passed": actual_lift >= min_lift,
        },
        {
            "gate": "max_p95_latency_ms",
            "threshold": max_p95,
            "actual": round(actual_p95, 2),
            "passed": actual_p95 <= max_p95,
        },
        {
            "gate": "max_mean_cost_usd",
            "threshold": max_cost,
            "actual": round(actual_cost, 6),
            "passed": actual_cost <= max_cost,
        },
    ]

    status = "PROMOTED" if all(item["passed"] for item in gate_results) else "NOT_PROMOTED"
    return (status, gate_results)
