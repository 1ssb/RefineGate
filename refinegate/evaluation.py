"""Offline replay metrics and the predeclared RefineGate continuation gate."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from refinegate.budget import Budget
from refinegate.features import CandidateFeatures
from refinegate.oracle_fit import OracleFitResult, validate_oracle_coverage
from refinegate.policies import (
    AllocationPolicy,
    deterministic_policy_seed,
    probe_ids_for_policy,
)
from refinegate.trajectory import (
    CandidateRecord,
    PoolKey,
    _atomic_write_text,
    group_by_pool,
)


def _top_count(population_size: int, fraction: float) -> int:
    if not 0.0 < fraction <= 1.0:
        raise ValueError("top_fraction must be in (0, 1]")
    return max(1, math.ceil(population_size * fraction))


def _rank(
    records: Sequence[CandidateRecord], scores: Mapping[str, float]
) -> tuple[str, ...]:
    return tuple(
        record.candidate_id
        for record in sorted(
            records,
            key=lambda record: (
                scores[record.candidate_id],
                record.complexity,
                record.candidate_id,
            ),
        )
    )


def _pareto_frontier(
    ranked_candidate_ids: Sequence[str],
    records: Mapping[str, CandidateRecord],
    oracle_loss: Mapping[str, float],
) -> tuple[str, ...]:
    frontier: list[str] = []
    best_loss = float("inf")
    for candidate_id in sorted(
        ranked_candidate_ids,
        key=lambda identifier: (
            records[identifier].complexity,
            oracle_loss[identifier],
            identifier,
        ),
    ):
        loss = oracle_loss[candidate_id]
        if loss < best_loss:
            frontier.append(candidate_id)
            best_loss = loss
    return tuple(frontier)


@dataclass(frozen=True, slots=True)
class PoolReplay:
    pool_key: PoolKey
    population_size: int
    top_k: int
    refined_candidate_ids: tuple[str, ...]
    probed_candidate_ids: tuple[str, ...]
    oracle_top_candidate_ids: tuple[str, ...]
    replay_top_candidate_ids: tuple[str, ...]
    raw_top_candidate_ids: tuple[str, ...]
    recall_at_k: float
    false_discard_count: int
    raw_false_discard_count: int
    selection_regret: float
    oracle_structure_recall: float
    expensive_fit_seconds: float
    full_refinement_seconds: float
    probe_seconds: float
    frontier_candidate_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "pool_key": {
                "task_id": self.pool_key.task_id,
                "run_id": self.pool_key.run_id,
                "seed": self.pool_key.seed,
                "selection_event_id": self.pool_key.selection_event_id,
            },
            "population_size": self.population_size,
            "top_k": self.top_k,
            "refined_candidate_ids": list(self.refined_candidate_ids),
            "probed_candidate_ids": list(self.probed_candidate_ids),
            "oracle_top_candidate_ids": list(self.oracle_top_candidate_ids),
            "replay_top_candidate_ids": list(self.replay_top_candidate_ids),
            "raw_top_candidate_ids": list(self.raw_top_candidate_ids),
            "recall_at_k": self.recall_at_k,
            "false_discard_count": self.false_discard_count,
            "raw_false_discard_count": self.raw_false_discard_count,
            "selection_regret": self.selection_regret,
            "oracle_structure_recall": self.oracle_structure_recall,
            "expensive_fit_seconds": self.expensive_fit_seconds,
            "full_refinement_seconds": self.full_refinement_seconds,
            "probe_seconds": self.probe_seconds,
            "frontier_candidate_ids": list(self.frontier_candidate_ids),
        }


@dataclass(frozen=True, slots=True)
class ReplayReport:
    policy: str
    budget_fraction: float
    top_fraction: float
    pool_count: int
    candidate_count: int
    expensive_fit_count: int
    probe_count: int
    recall_at_k: float
    false_discard_rate: float
    raw_false_discard_rate: float
    false_discard_reduction: float | None
    full_refinement_work_reduction: float | None
    selection_regret: float
    oracle_structure_recall: float
    expensive_fit_seconds: float
    full_refinement_seconds: float
    probe_seconds: float
    total_selective_evaluation_seconds: float
    pools: tuple[PoolReplay, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "policy": self.policy,
            "budget_fraction": self.budget_fraction,
            "top_fraction": self.top_fraction,
            "pool_count": self.pool_count,
            "candidate_count": self.candidate_count,
            "expensive_fit_count": self.expensive_fit_count,
            "probe_count": self.probe_count,
            "recall_at_k": self.recall_at_k,
            "false_discard_rate": self.false_discard_rate,
            "raw_false_discard_rate": self.raw_false_discard_rate,
            "false_discard_reduction": self.false_discard_reduction,
            "full_refinement_work_reduction": (self.full_refinement_work_reduction),
            "selection_regret": self.selection_regret,
            "oracle_structure_recall": self.oracle_structure_recall,
            "expensive_fit_seconds": self.expensive_fit_seconds,
            "full_refinement_seconds": self.full_refinement_seconds,
            "probe_seconds": self.probe_seconds,
            "total_selective_evaluation_seconds": (
                self.total_selective_evaluation_seconds
            ),
            "pools": [pool.to_dict() for pool in self.pools],
        }


@dataclass(frozen=True, slots=True)
class GateDecision:
    passed: bool
    budget_fraction: float
    recall_criterion_passed: bool
    false_discard_criterion_passed: bool
    work_criterion_passed: bool
    observed_recall_at_k: float
    observed_false_discard_reduction: float | None
    observed_full_refinement_work_reduction: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "decision": "GO_LIVE_INTEGRATION" if self.passed else "STOP_OFFLINE",
            "gate_passed": self.passed,
            "budget_fraction": self.budget_fraction,
            "criteria": {
                "recall_at_10_percent": {
                    "threshold": 0.95,
                    "observed": self.observed_recall_at_k,
                    "passed": self.recall_criterion_passed,
                },
                "false_discard_reduction": {
                    "threshold": 0.50,
                    "observed": self.observed_false_discard_reduction,
                    "passed": self.false_discard_criterion_passed,
                },
                "full_refinement_work_reduction": {
                    "threshold": 3.0,
                    "observed": self.observed_full_refinement_work_reduction,
                    "passed": self.work_criterion_passed,
                },
            },
            "logic": "(recall OR false_discard_reduction) AND work_reduction",
        }


def _successful_oracle(
    records: Sequence[CandidateRecord],
    oracle: Mapping[str, OracleFitResult],
) -> dict[str, OracleFitResult]:
    validate_oracle_coverage(records, list(oracle.values()))
    failures = [
        result.candidate_id
        for result in oracle.values()
        if result.status != "succeeded"
    ]
    if failures:
        raise ValueError(
            "result-bearing replay requires successful oracle coverage for every "
            f"candidate; failures={sorted(failures)}"
        )
    return dict(oracle)


def evaluate_replay(
    records: Sequence[CandidateRecord],
    oracle: Mapping[str, OracleFitResult],
    features: Mapping[str, CandidateFeatures],
    policy: AllocationPolicy,
    budget: Budget,
    *,
    top_fraction: float = 0.10,
    base_seed: int = 20260726,
) -> ReplayReport:
    """Replay selection after replacing only allocated scores with oracle scores."""

    if not records:
        raise ValueError("replay requires at least one candidate")
    successful = _successful_oracle(records, oracle)
    candidate_ids = {record.candidate_id for record in records}
    if set(features) != candidate_ids:
        raise ValueError("feature coverage must exactly match trajectory candidates")
    pools = group_by_pool(records)
    pool_results: list[PoolReplay] = []

    for pool_key, pool in pools.items():
        policy_seed = deterministic_policy_seed(
            base_seed,
            pool_key.as_text(),
            policy.name,
            f"{budget.fraction:.17g}",
        )
        allocation = policy.allocate(
            pool,
            features,
            budget,
            seed=policy_seed,
        )
        refined = set(allocation.selected_candidate_ids)
        probed = tuple(sorted(probe_ids_for_policy(policy, pool, features)))
        oracle_loss = {
            record.candidate_id: float(successful[record.candidate_id].fitted_loss)
            for record in pool
        }
        raw_scores = {
            record.candidate_id: (
                float("inf") if record.raw_loss is None else record.raw_loss
            )
            for record in pool
        }
        replay_scores = {
            candidate_id: (
                oracle_loss[candidate_id]
                if candidate_id in refined
                else raw_scores[candidate_id]
            )
            for candidate_id in raw_scores
        }
        top_k = _top_count(len(pool), top_fraction)
        oracle_top = _rank(pool, oracle_loss)[:top_k]
        raw_top = _rank(pool, raw_scores)[:top_k]
        replay_top = _rank(pool, replay_scores)[:top_k]
        oracle_set = set(oracle_top)
        replay_set = set(replay_top)
        raw_set = set(raw_top)
        false_discards = len(oracle_set - replay_set)
        raw_false_discards = len(oracle_set - raw_set)
        oracle_mean = sum(oracle_loss[item] for item in oracle_top) / top_k
        replay_mean = sum(oracle_loss[item] for item in replay_top) / top_k
        regret = max(0.0, replay_mean - oracle_mean)
        by_id = {record.candidate_id: record for record in pool}
        oracle_structures = {by_id[item].structure_key for item in oracle_top}
        replay_structures = {by_id[item].structure_key for item in replay_top}
        structure_recall = len(oracle_structures & replay_structures) / len(
            oracle_structures
        )
        pool_results.append(
            PoolReplay(
                pool_key=pool_key,
                population_size=len(pool),
                top_k=top_k,
                refined_candidate_ids=tuple(sorted(refined)),
                probed_candidate_ids=probed,
                oracle_top_candidate_ids=oracle_top,
                replay_top_candidate_ids=replay_top,
                raw_top_candidate_ids=raw_top,
                recall_at_k=(top_k - false_discards) / top_k,
                false_discard_count=false_discards,
                raw_false_discard_count=raw_false_discards,
                selection_regret=regret,
                oracle_structure_recall=structure_recall,
                expensive_fit_seconds=sum(
                    successful[item].wall_time_seconds for item in refined
                ),
                full_refinement_seconds=sum(
                    successful[record.candidate_id].wall_time_seconds for record in pool
                ),
                probe_seconds=sum(
                    features[item].probe_wall_time_seconds for item in probed
                ),
                frontier_candidate_ids=_pareto_frontier(
                    replay_top,
                    by_id,
                    oracle_loss,
                ),
            )
        )

    total_top = sum(pool.top_k for pool in pool_results)
    total_misses = sum(pool.false_discard_count for pool in pool_results)
    raw_misses = sum(pool.raw_false_discard_count for pool in pool_results)
    candidate_count = len(records)
    fit_count = sum(len(pool.refined_candidate_ids) for pool in pool_results)
    probe_count = sum(len(pool.probed_candidate_ids) for pool in pool_results)
    false_discard_rate = total_misses / total_top
    raw_false_discard_rate = raw_misses / total_top
    false_discard_reduction = (
        None if raw_misses == 0 else (raw_misses - total_misses) / raw_misses
    )
    work_reduction = None if fit_count == 0 else candidate_count / fit_count
    fit_seconds = sum(pool.expensive_fit_seconds for pool in pool_results)
    probe_seconds = sum(pool.probe_seconds for pool in pool_results)
    return ReplayReport(
        policy=policy.name,
        budget_fraction=budget.fraction,
        top_fraction=top_fraction,
        pool_count=len(pool_results),
        candidate_count=candidate_count,
        expensive_fit_count=fit_count,
        probe_count=probe_count,
        recall_at_k=1.0 - false_discard_rate,
        false_discard_rate=false_discard_rate,
        raw_false_discard_rate=raw_false_discard_rate,
        false_discard_reduction=false_discard_reduction,
        full_refinement_work_reduction=work_reduction,
        selection_regret=sum(
            pool.selection_regret * pool.top_k for pool in pool_results
        )
        / total_top,
        oracle_structure_recall=sum(
            pool.oracle_structure_recall * pool.top_k for pool in pool_results
        )
        / total_top,
        expensive_fit_seconds=fit_seconds,
        full_refinement_seconds=sum(
            pool.full_refinement_seconds for pool in pool_results
        ),
        probe_seconds=probe_seconds,
        total_selective_evaluation_seconds=fit_seconds + probe_seconds,
        pools=tuple(pool_results),
    )


def apply_offline_gate(report: ReplayReport) -> GateDecision:
    if report.policy != "refinegate":
        raise ValueError("the continuation gate applies only to RefineGate")
    if not math.isclose(report.budget_fraction, 0.20, abs_tol=1e-12):
        raise ValueError("the continuation gate is fixed at a 20% budget")
    if not math.isclose(report.top_fraction, 0.10, abs_tol=1e-12):
        raise ValueError("the continuation gate is fixed at Recall@10%")
    recall_passed = report.recall_at_k >= 0.95
    false_discard_passed = (
        report.false_discard_reduction is not None
        and report.false_discard_reduction >= 0.50
    )
    work_passed = report.expensive_fit_count == 0 or (
        report.full_refinement_work_reduction is not None
        and report.full_refinement_work_reduction >= 3.0
    )
    return GateDecision(
        passed=(recall_passed or false_discard_passed) and work_passed,
        budget_fraction=report.budget_fraction,
        recall_criterion_passed=recall_passed,
        false_discard_criterion_passed=false_discard_passed,
        work_criterion_passed=work_passed,
        observed_recall_at_k=report.recall_at_k,
        observed_false_discard_reduction=report.false_discard_reduction,
        observed_full_refinement_work_reduction=(report.full_refinement_work_reduction),
    )


def write_replay_report(path: str | Path, payload: Mapping[str, object]) -> None:
    _atomic_write_text(
        Path(path),
        json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n",
    )
