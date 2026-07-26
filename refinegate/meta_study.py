"""Confirmatory equal-budget study for learned post-refinement selection."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass

import numpy as np

from refinegate.decision_study import TaskEvidence, make_repeated_tournaments
from refinegate.surrogate import (
    PostRefinementSurrogate,
    SurrogateExample,
    examples_from_tasks,
    fit_post_refinement_surrogate,
    leave_task_out_residual_scales,
    structural_abstention_uses_proxy,
)


@dataclass(frozen=True, slots=True)
class TaskStrategyResult:
    task_id: str
    family: str
    strategy: str
    mean_top_k_recall: float
    exact_decision_rate: float
    mean_log_selection_regret: float
    unique_refinement_count: int
    charged_refinement_seconds: float
    refined_membership_count: int


@dataclass(frozen=True, slots=True)
class MetaStrategyReport:
    strategy: str
    task_count: int
    event_count: int
    mean_top_k_recall: float
    exact_decision_rate: float
    mean_log_selection_regret: float
    unique_refinement_count: int
    refinement_fraction: float
    charged_refinement_seconds: float
    refined_membership_count: int
    evidence_reuse_ratio: float


@dataclass(frozen=True, slots=True)
class MetaStudyReport:
    schema_version: int
    study_id: str
    training_task_count: int
    calibration_task_count: int
    test_task_count: int
    test_candidate_count: int
    tournament_count_per_task: int
    tournament_size: int
    keep_count: int
    budget_fraction: float
    budget_count_per_task: int
    ridge: float
    surrogate_target_mode: str
    uncertainty_quantile: float
    optimism_beta: float
    conformal_alpha: float
    normalized_conformal_radius: float
    test_population_coverage: float
    strategy_reports: tuple[MetaStrategyReport, ...]
    paired_comparisons: tuple[dict[str, object], ...]
    family_reports: tuple[dict[str, object], ...]
    task_results: tuple[TaskStrategyResult, ...]

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["strategy_reports"] = [
            asdict(report) for report in self.strategy_reports
        ]
        payload["paired_comparisons"] = list(self.paired_comparisons)
        payload["family_reports"] = list(self.family_reports)
        payload["task_results"] = [asdict(result) for result in self.task_results]
        return payload


def _rank(keys: tuple[str, ...], scores: dict[str, float], count: int) -> list[str]:
    return sorted(keys, key=lambda key: (scores[key], key))[:count]


def _task_examples(
    task: TaskEvidence,
) -> dict[str, SurrogateExample]:
    examples = examples_from_tasks([task])
    return {example.candidate_key: example for example in examples}


def _evaluate_task_strategy(
    task: TaskEvidence,
    *,
    strategy: str,
    scores: dict[str, float],
    refined_keys: set[str],
    tournament_count: int,
    tournament_size: int,
    keep_count: int,
    seed: int,
) -> TaskStrategyResult:
    by_key = task.by_key
    oracle = {
        key: math.log(evidence.refined.score + 1e-12)
        for key, evidence in by_key.items()
    }
    events = make_repeated_tournaments(
        tuple(by_key),
        tournament_count=tournament_count,
        tournament_size=tournament_size,
        keep_count=keep_count,
        seed=seed,
    )
    recalls: list[float] = []
    exact: list[float] = []
    regrets: list[float] = []
    refined_memberships = 0
    for event in events:
        oracle_top = _rank(event.candidate_keys, oracle, keep_count)
        selected = _rank(event.candidate_keys, scores, keep_count)
        recalls.append(len(set(selected) & set(oracle_top)) / keep_count)
        exact.append(float(set(selected) == set(oracle_top)))
        regrets.append(
            max(
                0.0,
                float(np.mean([oracle[key] for key in selected]))
                - float(np.mean([oracle[key] for key in oracle_top])),
            )
        )
        refined_memberships += len(refined_keys & set(event.candidate_keys))
    return TaskStrategyResult(
        task_id=task.task.task_id,
        family=task.task.family,
        strategy=strategy,
        mean_top_k_recall=float(np.mean(recalls)),
        exact_decision_rate=float(np.mean(exact)),
        mean_log_selection_regret=float(np.mean(regrets)),
        unique_refinement_count=len(refined_keys),
        charged_refinement_seconds=sum(
            by_key[key].refined.cost_seconds for key in refined_keys
        ),
        refined_membership_count=refined_memberships,
    )


def _aggregate_strategy(
    results: list[TaskStrategyResult],
    *,
    population_size: int,
    tournament_count: int,
) -> MetaStrategyReport:
    if not results:
        raise ValueError("cannot aggregate an empty strategy")
    unique_refinements = sum(result.unique_refinement_count for result in results)
    memberships = sum(result.refined_membership_count for result in results)
    return MetaStrategyReport(
        strategy=results[0].strategy,
        task_count=len(results),
        event_count=len(results) * tournament_count,
        mean_top_k_recall=float(
            np.mean([result.mean_top_k_recall for result in results])
        ),
        exact_decision_rate=float(
            np.mean([result.exact_decision_rate for result in results])
        ),
        mean_log_selection_regret=float(
            np.mean([result.mean_log_selection_regret for result in results])
        ),
        unique_refinement_count=unique_refinements,
        refinement_fraction=unique_refinements / (len(results) * population_size),
        charged_refinement_seconds=sum(
            result.charged_refinement_seconds for result in results
        ),
        refined_membership_count=memberships,
        evidence_reuse_ratio=(
            0.0 if unique_refinements == 0 else memberships / unique_refinements
        ),
    )


def _finite_conformal_radius(
    calibration_tasks: tuple[TaskEvidence, ...] | list[TaskEvidence],
    surrogate: PostRefinementSurrogate,
    scales: dict[str, float],
    *,
    alpha: float,
) -> float:
    if not 0.0 < alpha < 1.0:
        raise ValueError("conformal alpha must be in (0, 1)")
    maxima = []
    for task in calibration_tasks:
        examples = _task_examples(task)
        maxima.append(
            max(
                abs(
                    math.log(example.refined_score + surrogate.epsilon)
                    - surrogate.predict_log(example)
                )
                / scales[example.model_name]
                for example in examples.values()
            )
        )
    ordered = sorted(maxima)
    rank = math.ceil((len(ordered) + 1) * (1.0 - alpha))
    if rank > len(ordered):
        raise ValueError("insufficient calibration tasks for conformal alpha")
    return ordered[rank - 1]


def _population_coverage(
    test_tasks: tuple[TaskEvidence, ...] | list[TaskEvidence],
    surrogate: PostRefinementSurrogate,
    scales: dict[str, float],
    radius: float,
) -> float:
    covered = 0
    for task in test_tasks:
        examples = _task_examples(task)
        task_covered = all(
            abs(
                math.log(example.refined_score + surrogate.epsilon)
                - surrogate.predict_log(example)
            )
            <= radius * scales[example.model_name]
            for example in examples.values()
        )
        covered += int(task_covered)
    return covered / len(test_tasks)


def paired_task_comparison(
    treatment: list[TaskStrategyResult],
    baseline: list[TaskStrategyResult],
    *,
    resamples: int,
    seed: int,
) -> dict[str, object]:
    if len(treatment) != len(baseline):
        raise ValueError("paired strategies must contain the same tasks")
    baseline_by_task = {result.task_id: result for result in baseline}
    ordered = sorted(treatment, key=lambda result: result.task_id)
    recall_difference = np.asarray(
        [
            result.mean_top_k_recall
            - baseline_by_task[result.task_id].mean_top_k_recall
            for result in ordered
        ]
    )
    regret_reduction = np.asarray(
        [
            baseline_by_task[result.task_id].mean_log_selection_regret
            - result.mean_log_selection_regret
            for result in ordered
        ]
    )
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(ordered), size=(resamples, len(ordered)))
    recall_samples = recall_difference[indices].mean(axis=1)
    regret_samples = regret_reduction[indices].mean(axis=1)
    return {
        "baseline": baseline[0].strategy,
        "treatment": treatment[0].strategy,
        "task_count": len(ordered),
        "recall_difference": float(recall_difference.mean()),
        "recall_difference_95_ci": [
            float(np.quantile(recall_samples, 0.025)),
            float(np.quantile(recall_samples, 0.975)),
        ],
        "log_regret_reduction": float(regret_reduction.mean()),
        "log_regret_reduction_95_ci": [
            float(np.quantile(regret_samples, 0.025)),
            float(np.quantile(regret_samples, 0.975)),
        ],
    }


def run_meta_study(
    training_tasks: tuple[TaskEvidence, ...] | list[TaskEvidence],
    calibration_tasks: tuple[TaskEvidence, ...] | list[TaskEvidence],
    test_tasks: tuple[TaskEvidence, ...] | list[TaskEvidence],
    *,
    budget_fraction: float,
    tournament_count: int,
    tournament_size: int,
    keep_count: int,
    ridge: float,
    surrogate_target_mode: str,
    uncertainty_quantile: float,
    optimism_beta: float,
    conformal_alpha: float,
    bootstrap_resamples: int,
    seed: int,
) -> MetaStudyReport:
    if not training_tasks or not calibration_tasks or not test_tasks:
        raise ValueError("meta study requires training, calibration, and test tasks")
    if not 0.0 < budget_fraction < 1.0:
        raise ValueError("budget_fraction must be in (0, 1)")
    population_sizes = {len(task.candidates) for task in test_tasks}
    if len(population_sizes) != 1:
        raise ValueError("all test populations must have the same size")
    population_size = population_sizes.pop()
    budget_count = math.floor(population_size * budget_fraction)
    if budget_count < 1:
        raise ValueError("budget fraction produces zero refinements")

    training_examples = examples_from_tasks(training_tasks)
    surrogate = fit_post_refinement_surrogate(
        training_examples,
        ridge=ridge,
        target_mode=surrogate_target_mode,
    )
    scales = leave_task_out_residual_scales(
        training_examples,
        ridge=ridge,
        quantile=uncertainty_quantile,
        target_mode=surrogate_target_mode,
    )
    conformal_radius = _finite_conformal_radius(
        calibration_tasks,
        surrogate,
        scales,
        alpha=conformal_alpha,
    )
    coverage = _population_coverage(
        test_tasks,
        surrogate,
        scales,
        conformal_radius,
    )

    strategy_names = (
        "raw",
        "proxy",
        "surrogate",
        "structural_abstention",
        "proxy_random_refinement",
        "surrogate_random_refinement",
        "surrogate_best_refinement",
        "meta_refine",
        "full_refinement",
    )
    results_by_strategy: dict[str, list[TaskStrategyResult]] = {
        name: [] for name in strategy_names
    }
    for task_index, task in enumerate(test_tasks):
        by_key = task.by_key
        examples = _task_examples(task)
        keys = tuple(by_key)
        raw_scores = {
            key: math.log(by_key[key].proxy.raw_score + surrogate.epsilon)
            for key in keys
        }
        proxy_scores = {
            key: math.log(by_key[key].proxy.proxy_score + surrogate.epsilon)
            for key in keys
        }
        predicted_scores = {
            key: surrogate.predict_log(examples[key]) for key in keys
        }
        abstention_scores = (
            proxy_scores
            if structural_abstention_uses_proxy(examples)
            else predicted_scores
        )
        oracle_scores = {
            key: math.log(by_key[key].refined.score + surrogate.epsilon)
            for key in keys
        }
        rng = random.Random(seed + task_index)
        random_keys = set(rng.sample(list(keys), budget_count))
        best_proxy_keys = set(_rank(keys, proxy_scores, budget_count))
        best_surrogate_keys = set(_rank(keys, predicted_scores, budget_count))
        optimistic_scores = {
            key: predicted_scores[key]
            - optimism_beta * scales[examples[key].model_name]
            for key in keys
        }
        meta_keys = set(_rank(keys, optimistic_scores, budget_count))
        all_keys = set(keys)

        score_and_refinement = {
            "raw": (raw_scores, set()),
            "proxy": (proxy_scores, set()),
            "surrogate": (predicted_scores, set()),
            "structural_abstention": (abstention_scores, set()),
            "proxy_random_refinement": (
                {
                    key: oracle_scores[key] if key in random_keys else proxy_scores[key]
                    for key in keys
                },
                random_keys,
            ),
            "surrogate_random_refinement": (
                {
                    key: (
                        oracle_scores[key]
                        if key in random_keys
                        else predicted_scores[key]
                    )
                    for key in keys
                },
                random_keys,
            ),
            "surrogate_best_refinement": (
                {
                    key: (
                        oracle_scores[key]
                        if key in best_surrogate_keys
                        else predicted_scores[key]
                    )
                    for key in keys
                },
                best_surrogate_keys,
            ),
            "meta_refine": (
                {
                    key: (
                        oracle_scores[key]
                        if key in meta_keys
                        else predicted_scores[key]
                    )
                    for key in keys
                },
                meta_keys,
            ),
            "full_refinement": (oracle_scores, all_keys),
        }
        del best_proxy_keys
        for strategy, (scores, refined_keys) in score_and_refinement.items():
            results_by_strategy[strategy].append(
                _evaluate_task_strategy(
                    task,
                    strategy=strategy,
                    scores=scores,
                    refined_keys=refined_keys,
                    tournament_count=tournament_count,
                    tournament_size=tournament_size,
                    keep_count=keep_count,
                    seed=seed + task_index,
                )
            )

    reports = tuple(
        _aggregate_strategy(
            results_by_strategy[name],
            population_size=population_size,
            tournament_count=tournament_count,
        )
        for name in strategy_names
    )
    comparisons = tuple(
        paired_task_comparison(
            results_by_strategy["meta_refine"],
            results_by_strategy[baseline],
            resamples=bootstrap_resamples,
            seed=seed + index,
        )
        for index, baseline in enumerate(
            (
                "proxy",
                "surrogate",
                "proxy_random_refinement",
                "surrogate_random_refinement",
                "surrogate_best_refinement",
            )
        )
    )
    family_reports = []
    for family in sorted({task.task.family for task in test_tasks}):
        family_meta = [
            result
            for result in results_by_strategy["meta_refine"]
            if result.family == family
        ]
        family_random = [
            result
            for result in results_by_strategy["surrogate_random_refinement"]
            if result.family == family
        ]
        family_reports.append(
            {
                "family": family,
                "task_count": len(family_meta),
                "meta_refine_top_k_recall": float(
                    np.mean([result.mean_top_k_recall for result in family_meta])
                ),
                "surrogate_random_top_k_recall": float(
                    np.mean([result.mean_top_k_recall for result in family_random])
                ),
                "paired_recall_difference": float(
                    np.mean(
                        [
                            meta.mean_top_k_recall - random_result.mean_top_k_recall
                            for meta, random_result in zip(
                                sorted(family_meta, key=lambda result: result.task_id),
                                sorted(
                                    family_random,
                                    key=lambda result: result.task_id,
                                ),
                                strict=True,
                            )
                        ]
                    )
                ),
            }
        )
    task_results = tuple(
        result
        for strategy in strategy_names
        for result in results_by_strategy[strategy]
    )
    return MetaStudyReport(
        schema_version=1,
        study_id="refinegate_meta_refine_cpu_v2",
        training_task_count=len(training_tasks),
        calibration_task_count=len(calibration_tasks),
        test_task_count=len(test_tasks),
        test_candidate_count=len(test_tasks) * population_size,
        tournament_count_per_task=tournament_count,
        tournament_size=tournament_size,
        keep_count=keep_count,
        budget_fraction=budget_fraction,
        budget_count_per_task=budget_count,
        ridge=ridge,
        surrogate_target_mode=surrogate_target_mode,
        uncertainty_quantile=uncertainty_quantile,
        optimism_beta=optimism_beta,
        conformal_alpha=conformal_alpha,
        normalized_conformal_radius=conformal_radius,
        test_population_coverage=coverage,
        strategy_reports=reports,
        paired_comparisons=comparisons,
        family_reports=tuple(family_reports),
        task_results=task_results,
    )