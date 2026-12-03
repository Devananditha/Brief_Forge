"""Evaluation harness package for BriefForge."""

from briefforge.eval.brief_evaluator import (
    BenchmarkCase,
    BriefEvaluator,
    RubricScore,
    SingleShotBaselineRunner,
)
from briefforge.eval.stats_gates import (
    composite_quality,
    evaluate_promotion_gates,
    load_eval_gates,
    paired_bootstrap_ci,
    wilson_ci,
)

__all__ = [
    "BenchmarkCase",
    "BriefEvaluator",
    "RubricScore",
    "SingleShotBaselineRunner",
    "composite_quality",
    "evaluate_promotion_gates",
    "load_eval_gates",
    "paired_bootstrap_ci",
    "wilson_ci",
]
