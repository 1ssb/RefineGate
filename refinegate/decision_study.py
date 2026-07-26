"""End-to-end CPU study for decision-aware high-fidelity evaluation."""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from refinegate.conformal import (
    CalibrationPair,
    EventwiseLogCalibrator,
    fit_eventwise_log_calibrator,
)
from refinegate.decision_aware import (
    DecisionAwareSelector,
    RefinedScore,
    SelectionEvent,
)
from refinegate.reference_fitting import (
    HighFidelityScore,
    ProxyScore,
    ReferenceCandidate,
    ReferenceTask,
    make_candidate_population,
    make_reference_task,
    multistart_refine,
    one_step_proxy,
)


@dataclass(frozen=True, slots=True)
class CandidateEvidence:
    candidate: ReferenceCandidate
    proxy: ProxyScore
    refined: HighFidelityScore


@dataclass(frozen=True, slots=True)
class TaskEvidence:
    task: ReferenceTask
    candidates: tuple[CandidateEvidence, ...]

    @property
    def by_key(self) -> dict[str, CandidateEvidence]:
        return {
            evidence.candidate.candidate_key: evidence
            for evidence in self.candidates
        }


@dataclass(frozen=True, slots=True)
class StrategyReport:
    strategy: str
    event_count: int
    mean_top_k_recall: float
    exact_decision_rate: float
    mean_selection_regret: float
    unique_refinement_count: int
    encountered_candidate_count: int
    refinement_fraction: float
    cache_hit_count: int
    charged_refinement_seconds: float
    certified_event_count: int
    certified_event_rate: float
    certification_error_count: int
    certification_error_rate: float | None


@dataclass(frozen=True, slots=True)
class StudyReport:
    schema_version: int
    study_id: str
    alpha: float
    conformal_log_radius: float
    calibration_task_count: int
    test_task_count: int
    simultaneous_population_coverage: float
    total_test_candidates: int
    tournament_size: int
    keep_count: int
    tournament_count_per_task: int
    max_new_refinements_per_event: int
    strategy_reports: tuple[StrategyReport, ...]
    family_reports: tuple[dict[str, object], ...]

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["strategy_reports"] = [
            asdict(report) for report in self.strategy_reports
        ]
        payload["family_reports"] = list(self.family_reports)
        return payload


def build_task_evidence(
    family: str,
    *,
    task_seed: int,
    population_seed: int,
    population_size: int,
    noise_fraction: float,
    restarts: int,
    max_nfev: int,
) -> TaskEvidence:
    task = make_reference_task(
        family,
        seed=task_seed,
        noise_fraction=noise_fraction,
    )
    population = make_candidate_population(
        task,
        population_size=population_size,
        seed=population_seed,
    )
    candidates: list[CandidateEvidence] = []
    for candidate in population:
        candidates.append(
            CandidateEvidence(
                candidate=candidate,
                proxy=one_step_proxy(task, candidate),
                refined=multistart_refine(
                    task,
                    candidate,
                    restarts=restarts,
                    max_nfev=max_nfev,
                ),
            )
        )
    return TaskEvidence(task=task, candidates=tuple(candidates))


def fit_task_calibrator(
    calibration_tasks: Sequence[TaskEvidence],
    *,
    alpha: float,
) -> EventwiseLogCalibrator:
    events = []
    for task in calibration_tasks:
        events.append(
            tuple(
                CalibrationPair(
                    candidate_key=evidence.candidate.candidate_key,
                    proxy_score=evidence.proxy.proxy_score,
                    refined_score=evidence.refined.score,
                )
                for evidence in task.candidates
            )
        )
    return fit_eventwise_log_calibrator(events, alpha=alpha)


def make_repeated_tournaments(
    candidate_keys: Sequence[str],
    *,
    tournament_count: int,
    tournament_size: int,
    keep_count: int,
    seed: int,
) -> tuple[SelectionEvent, ...]:
    if tournament_count < 1:
        raise ValueError("tournament_count must be positive")
    if tournament_size > len(candidate_keys):
        raise ValueError("tournament_size exceeds the population")
    rng = random.Random(seed)
    ordered = sorted(candidate_keys)
    return tuple(
        SelectionEvent(
            event_id=f"tournament-{index:04d}",
            candidate_keys=tuple(rng.sample(ordered, tournament_size)),
            keep_count=keep_count,
        )
        for index in range(tournament_count)
    )


def _rank(
    event: SelectionEvent,
    scores: Mapping[str, float],
) -> tuple[str, ...]:
    return tuple(
        sorted(event.candidate_keys, key=lambda key: (scores[key], key))[
            : event.keep_count
        ]
    )


@dataclass(slots=True)
class _Accumulator:
    recalls: list[float]
    exact: list[float]
    regrets: list[float]
    refined: set[str]
    encountered: set[str]
    cache_hits: int = 0
    charged_seconds: float = 0.0
    certified: int = 0
    certification_errors: int = 0

    @classmethod
    def empty(cls) -> _Accumulator:
        return cls([], [], [], set(), set())

    def observe(
        self,
        event: SelectionEvent,
        selected: Sequence[str],
        oracle_scores: Mapping[str, float],
        *,
        newly_refined: Sequence[str] = (),
        cache_hits: Sequence[str] = (),
        charged_seconds: float = 0.0,
        certified: bool = False,
    ) -> None:
        oracle_top = _rank(event, oracle_scores)
        selected_set = set(selected)
        oracle_set = set(oracle_top)
        self.recalls.append(len(selected_set & oracle_set) / event.keep_count)
        is_exact = selected_set == oracle_set
        self.exact.append(float(is_exact))
        oracle_mean = sum(oracle_scores[key] for key in oracle_top) / event.keep_count
        selected_mean = (
            sum(oracle_scores[key] for key in selected) / event.keep_count
        )
        self.regrets.append(max(0.0, selected_mean - oracle_mean))
        self.refined.update(newly_refined)
        self.encountered.update(event.candidate_keys)
        self.cache_hits += len(cache_hits)
        self.charged_seconds += charged_seconds
        if certified:
            self.certified += 1
            self.certification_errors += int(not is_exact)

    def report(self, strategy: str) -> StrategyReport:
        event_count = len(self.recalls)
        certification_error_rate = (
            None
            if self.certified == 0
            else self.certification_errors / self.certified
        )
        return StrategyReport(
            strategy=strategy,
            event_count=event_count,
            mean_top_k_recall=sum(self.recalls) / event_count,
            exact_decision_rate=sum(self.exact) / event_count,
            mean_selection_regret=sum(self.regrets) / event_count,
            unique_refinement_count=len(self.refined),
            encountered_candidate_count=len(self.encountered),
            refinement_fraction=(
                0.0
                if not self.encountered
                else len(self.refined) / len(self.encountered)
            ),
            cache_hit_count=self.cache_hits,
            charged_refinement_seconds=self.charged_seconds,
            certified_event_count=self.certified,
            certified_event_rate=self.certified / event_count,
            certification_error_count=self.certification_errors,
            certification_error_rate=certification_error_rate,
        )


def _evaluate_static(
    tasks: Sequence[TaskEvidence],
    tournaments: Mapping[str, Sequence[SelectionEvent]],
    *,
    score_kind: str,
) -> StrategyReport:
    accumulator = _Accumulator.empty()
    for task in tasks:
        by_key = task.by_key
        oracle = {key: value.refined.score for key, value in by_key.items()}
        if score_kind == "raw":
            scores = {key: value.proxy.raw_score for key, value in by_key.items()}
        elif score_kind == "proxy":
            scores = {key: value.proxy.proxy_score for key, value in by_key.items()}
        else:
            raise ValueError(f"unknown static score: {score_kind}")
        for event in tournaments[task.task.task_id]:
            accumulator.observe(event, _rank(event, scores), oracle)
    return accumulator.report(score_kind)


def _evaluate_fixed_budget(
    tasks: Sequence[TaskEvidence],
    tournaments: Mapping[str, Sequence[SelectionEvent]],
    *,
    max_new_refinements_per_event: int,
    mode: str,
    seed: int,
) -> StrategyReport:
    accumulator = _Accumulator.empty()
    for task_index, task in enumerate(tasks):
        by_key = task.by_key
        oracle = {key: value.refined.score for key, value in by_key.items()}
        proxy = {key: value.proxy.proxy_score for key, value in by_key.items()}
        cache: dict[str, float] = {}
        rng = random.Random(seed + task_index)
        for event in tournaments[task.task.task_id]:
            scores = {key: cache.get(key, proxy[key]) for key in event.candidate_keys}
            unresolved = [key for key in event.candidate_keys if key not in cache]
            if mode == "random":
                rng.shuffle(unresolved)
                chosen = unresolved[:max_new_refinements_per_event]
            elif mode == "boundary":
                ranked = _rank(event, scores)
                cutoff = max(scores[key] for key in ranked)
                chosen = sorted(
                    unresolved,
                    key=lambda key: (abs(scores[key] - cutoff), key),
                )[:max_new_refinements_per_event]
            else:
                raise ValueError(f"unknown fixed-budget mode: {mode}")
            cache_hits = [key for key in event.candidate_keys if key in cache]
            charged = 0.0
            for key in chosen:
                cache[key] = oracle[key]
                charged += by_key[key].refined.cost_seconds
            scores = {key: cache.get(key, proxy[key]) for key in event.candidate_keys}
            accumulator.observe(
                event,
                _rank(event, scores),
                oracle,
                newly_refined=chosen,
                cache_hits=cache_hits,
                charged_seconds=charged,
            )
    return accumulator.report(f"{mode}_refinement")


def _evaluate_decision_aware(
    tasks: Sequence[TaskEvidence],
    tournaments: Mapping[str, Sequence[SelectionEvent]],
    calibrator: EventwiseLogCalibrator,
    *,
    max_new_refinements_per_event: int,
) -> StrategyReport:
    accumulator = _Accumulator.empty()
    for task in tasks:
        by_key = task.by_key
        oracle = {key: value.refined.score for key, value in by_key.items()}
        proxy = {key: value.proxy.proxy_score for key, value in by_key.items()}
        estimates = calibrator.estimates(proxy)
        selector = DecisionAwareSelector()

        def refine(
            key: str,
            evidence_by_key: Mapping[str, CandidateEvidence] = by_key,
        ) -> RefinedScore:
            evidence = evidence_by_key[key].refined
            return RefinedScore(key, evidence.score, evidence.cost_seconds)

        for event in tournaments[task.task.task_id]:
            event_estimates = {key: estimates[key] for key in event.candidate_keys}
            result = selector.select(
                event,
                event_estimates,
                refine,
                max_new_refinements=max_new_refinements_per_event,
            )
            accumulator.observe(
                event,
                result.selected_candidate_keys,
                oracle,
                newly_refined=result.refined_candidate_keys,
                cache_hits=result.cache_hit_candidate_keys,
                charged_seconds=result.new_refinement_cost_seconds,
                certified=result.certified,
            )
    return accumulator.report("decision_aware")


def _population_is_covered(
    task: TaskEvidence,
    calibrator: EventwiseLogCalibrator,
) -> bool:
    return all(
        estimate.lower <= evidence.refined.score <= estimate.upper
        for evidence in task.candidates
        for estimate in (
            calibrator.estimate(
                evidence.candidate.candidate_key,
                evidence.proxy.proxy_score,
            ),
        )
    )


def run_study(
    calibration_tasks: Sequence[TaskEvidence],
    test_tasks: Sequence[TaskEvidence],
    *,
    alpha: float,
    tournament_count: int,
    tournament_size: int,
    keep_count: int,
    max_new_refinements_per_event: int,
    seed: int,
) -> StudyReport:
    if not calibration_tasks or not test_tasks:
        raise ValueError("study requires calibration and test tasks")
    calibrator = fit_task_calibrator(calibration_tasks, alpha=alpha)
    tournaments = {
        task.task.task_id: make_repeated_tournaments(
            tuple(task.by_key),
            tournament_count=tournament_count,
            tournament_size=tournament_size,
            keep_count=keep_count,
            seed=seed + index,
        )
        for index, task in enumerate(test_tasks)
    }
    reports = (
        _evaluate_static(test_tasks, tournaments, score_kind="raw"),
        _evaluate_static(test_tasks, tournaments, score_kind="proxy"),
        _evaluate_fixed_budget(
            test_tasks,
            tournaments,
            max_new_refinements_per_event=max_new_refinements_per_event,
            mode="random",
            seed=seed,
        ),
        _evaluate_fixed_budget(
            test_tasks,
            tournaments,
            max_new_refinements_per_event=max_new_refinements_per_event,
            mode="boundary",
            seed=seed,
        ),
        _evaluate_decision_aware(
            test_tasks,
            tournaments,
            calibrator,
            max_new_refinements_per_event=max_new_refinements_per_event,
        ),
    )
    family_reports = []
    for family in sorted({task.task.family for task in test_tasks}):
        family_tasks = [task for task in test_tasks if task.task.family == family]
        family_tournaments = {
            task.task.task_id: tournaments[task.task.task_id] for task in family_tasks
        }
        proxy_report = _evaluate_static(
            family_tasks, family_tournaments, score_kind="proxy"
        )
        decision_report = _evaluate_decision_aware(
            family_tasks,
            family_tournaments,
            calibrator,
            max_new_refinements_per_event=max_new_refinements_per_event,
        )
        family_reports.append(
            {
                "family": family,
                "task_count": len(family_tasks),
                "proxy_top_k_recall": proxy_report.mean_top_k_recall,
                "decision_aware_top_k_recall": decision_report.mean_top_k_recall,
                "decision_aware_refinement_fraction": (
                    decision_report.refinement_fraction
                ),
                "decision_aware_certification_error_rate": (
                    decision_report.certification_error_rate
                ),
            }
        )
    coverage = sum(
        _population_is_covered(task, calibrator) for task in test_tasks
    ) / len(test_tasks)
    return StudyReport(
        schema_version=1,
        study_id="refinegate_decision_aware_cpu_v2",
        alpha=alpha,
        conformal_log_radius=calibrator.log_radius,
        calibration_task_count=len(calibration_tasks),
        test_task_count=len(test_tasks),
        simultaneous_population_coverage=coverage,
        total_test_candidates=sum(len(task.candidates) for task in test_tasks),
        tournament_size=tournament_size,
        keep_count=keep_count,
        tournament_count_per_task=tournament_count,
        max_new_refinements_per_event=max_new_refinements_per_event,
        strategy_reports=reports,
        family_reports=tuple(family_reports),
    )


def write_study_report(path: str | Path, report: StudyReport) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report.to_dict(), allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )