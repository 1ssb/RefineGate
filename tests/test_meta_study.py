from __future__ import annotations

from refinegate.meta_study import (
    TaskStrategyResult,
    _aggregate_strategy,
    paired_task_comparison,
)


def result(
    task_id: str,
    strategy: str,
    recall: float,
    regret: float,
) -> TaskStrategyResult:
    return TaskStrategyResult(
        task_id=task_id,
        family="family",
        strategy=strategy,
        mean_top_k_recall=recall,
        exact_decision_rate=recall,
        mean_log_selection_regret=regret,
        unique_refinement_count=2,
        charged_refinement_seconds=0.1,
        refined_membership_count=8,
    )


def test_aggregate_reports_unique_budget_and_evidence_reuse() -> None:
    report = _aggregate_strategy(
        [result("a", "meta", 0.5, 0.2), result("b", "meta", 0.7, 0.1)],
        population_size=10,
        tournament_count=4,
    )

    assert report.mean_top_k_recall == 0.6
    assert report.unique_refinement_count == 4
    assert report.refinement_fraction == 0.2
    assert report.evidence_reuse_ratio == 4.0


def test_task_clustered_bootstrap_preserves_paired_direction() -> None:
    treatment = [result("a", "meta", 0.8, 0.1), result("b", "meta", 0.7, 0.2)]
    baseline = [result("a", "base", 0.4, 0.5), result("b", "base", 0.5, 0.4)]

    comparison = paired_task_comparison(
        treatment,
        baseline,
        resamples=1000,
        seed=7,
    )

    assert comparison["recall_difference"] > 0.0
    assert comparison["recall_difference_95_ci"][0] > 0.0
    assert comparison["log_regret_reduction"] > 0.0