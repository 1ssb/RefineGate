"""Predeclared policies for allocating expensive candidate refinement."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from refinegate.budget import Budget, BudgetAllocation, checked_allocation
from refinegate.features import CandidateFeatures
from refinegate.trajectory import CandidateRecord


class AllocationPolicy(Protocol):
    name: str

    def allocate(
        self,
        records: Sequence[CandidateRecord],
        features: Mapping[str, CandidateFeatures],
        budget: Budget,
        *,
        seed: int,
    ) -> BudgetAllocation: ...


def deterministic_policy_seed(base_seed: int, *parts: str) -> int:
    material = "\0".join((str(base_seed), *parts)).encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def _allocate_ranked(
    records: Sequence[CandidateRecord],
    budget: Budget,
    ranked_ids: Sequence[str],
) -> BudgetAllocation:
    count = budget.count_for(len(records))
    return checked_allocation(records, budget, ranked_ids[:count])


def _missing_last(value: float | None, *, descending: bool = False) -> float:
    if value is None:
        return float("inf")
    return -value if descending else value


@dataclass(frozen=True, slots=True)
class RandomPolicy:
    name: str = "random"

    def allocate(
        self,
        records: Sequence[CandidateRecord],
        features: Mapping[str, CandidateFeatures],
        budget: Budget,
        *,
        seed: int,
    ) -> BudgetAllocation:
        del features
        candidate_ids = sorted(record.candidate_id for record in records)
        random.Random(seed).shuffle(candidate_ids)
        return _allocate_ranked(records, budget, candidate_ids)


@dataclass(frozen=True, slots=True)
class BestRawLossPolicy:
    name: str = "best_raw_loss"

    def allocate(
        self,
        records: Sequence[CandidateRecord],
        features: Mapping[str, CandidateFeatures],
        budget: Budget,
        *,
        seed: int,
    ) -> BudgetAllocation:
        del features, seed
        ranked = [
            record.candidate_id
            for record in sorted(
                records,
                key=lambda record: (
                    _missing_last(record.raw_loss),
                    record.complexity,
                    record.candidate_id,
                ),
            )
        ]
        return _allocate_ranked(records, budget, ranked)


@dataclass(frozen=True, slots=True)
class NearestCutoffPolicy:
    name: str = "nearest_cutoff"

    def allocate(
        self,
        records: Sequence[CandidateRecord],
        features: Mapping[str, CandidateFeatures],
        budget: Budget,
        *,
        seed: int,
    ) -> BudgetAllocation:
        del seed
        ranked = sorted(
            (record.candidate_id for record in records),
            key=lambda candidate_id: (
                _missing_last(
                    None
                    if features[candidate_id].raw_distance_to_cutoff is None
                    else abs(features[candidate_id].raw_distance_to_cutoff)
                ),
                candidate_id,
            ),
        )
        return _allocate_ranked(records, budget, ranked)


@dataclass(frozen=True, slots=True)
class GradientNormPolicy:
    name: str = "gradient_norm"

    def allocate(
        self,
        records: Sequence[CandidateRecord],
        features: Mapping[str, CandidateFeatures],
        budget: Budget,
        *,
        seed: int,
    ) -> BudgetAllocation:
        del seed
        ranked = sorted(
            (record.candidate_id for record in records),
            key=lambda candidate_id: (
                _missing_last(features[candidate_id].gradient_norm, descending=True),
                candidate_id,
            ),
        )
        return _allocate_ranked(records, budget, ranked)


@dataclass(frozen=True, slots=True)
class CurvSiftLookaheadPolicy:
    name: str = "curvsift_lookahead"

    def allocate(
        self,
        records: Sequence[CandidateRecord],
        features: Mapping[str, CandidateFeatures],
        budget: Budget,
        *,
        seed: int,
    ) -> BudgetAllocation:
        del seed
        ranked = sorted(
            (record.candidate_id for record in records),
            key=lambda candidate_id: (
                _missing_last(features[candidate_id].lookahead_loss),
                candidate_id,
            ),
        )
        return _allocate_ranked(records, budget, ranked)


@dataclass(frozen=True, slots=True)
class CurvatureUncertaintyPolicy:
    name: str = "curvature_uncertainty"

    def allocate(
        self,
        records: Sequence[CandidateRecord],
        features: Mapping[str, CandidateFeatures],
        budget: Budget,
        *,
        seed: int,
    ) -> BudgetAllocation:
        del seed
        ranked = sorted(
            (record.candidate_id for record in records),
            key=lambda candidate_id: (
                -features[candidate_id].numerical_uncertainty,
                _missing_last(
                    features[candidate_id].condition_number,
                    descending=True,
                ),
                candidate_id,
            ),
        )
        return _allocate_ranked(records, budget, ranked)


@dataclass(frozen=True, slots=True)
class RefineGatePolicy:
    """Fixed cascade for the first replay experiment.

    The thresholds are protocol inputs, not fitted on the evaluation
    trajectories. The ranking first identifies candidates for which the cheap
    and probed decision could differ, then prioritizes numerical uncertainty,
    improvement potential, and structural promise.
    """

    raw_boundary_width: float = 0.15
    probe_boundary_width: float = 0.10
    minimum_relative_improvement: float = 0.05
    uncertainty_threshold: float = 0.50
    structural_promise_threshold: float = 0.80
    name: str = "refinegate"

    def probe_candidate_ids(
        self,
        records: Sequence[CandidateRecord],
        features: Mapping[str, CandidateFeatures],
    ) -> tuple[str, ...]:
        """Candidates admitted to the cheap curvature-probe tier.

        In replay all probe values may already be materialized, but this method
        defines which values the policy is allowed to inspect and which probe
        costs it must pay.
        """

        admitted: list[str] = []
        for record in records:
            feature = features[record.candidate_id]
            raw_distance = feature.raw_distance_to_cutoff
            raw_near = (
                raw_distance is not None
                and abs(raw_distance) <= self.raw_boundary_width
            )
            structurally_promising = (
                feature.structural_promise is not None
                and feature.structural_promise >= self.structural_promise_threshold
            )
            if raw_near or structurally_promising or record.raw_loss is None:
                admitted.append(record.candidate_id)
        return tuple(admitted)

    def allocate(
        self,
        records: Sequence[CandidateRecord],
        features: Mapping[str, CandidateFeatures],
        budget: Budget,
        *,
        seed: int,
    ) -> BudgetAllocation:
        del seed

        probe_ids = set(self.probe_candidate_ids(records, features))

        def priority(candidate_id: str) -> tuple[object, ...]:
            feature = features[candidate_id]
            raw_distance = feature.raw_distance_to_cutoff
            was_probed = candidate_id in probe_ids
            lookahead_distance = (
                feature.lookahead_distance_to_cutoff if was_probed else None
            )
            probe_near = (
                lookahead_distance is not None
                and abs(lookahead_distance) <= self.probe_boundary_width
            )
            crosses_boundary = (
                raw_distance is not None
                and lookahead_distance is not None
                and raw_distance * lookahead_distance <= 0
            )
            likely_improves = (
                was_probed
                and feature.relative_lookahead_improvement is not None
                and feature.relative_lookahead_improvement
                >= self.minimum_relative_improvement
            )
            uncertain = was_probed and (
                not feature.domain_valid
                or feature.numerical_uncertainty >= self.uncertainty_threshold
            )
            structurally_promising = (
                feature.structural_promise is not None
                and feature.structural_promise >= self.structural_promise_threshold
            )
            actionable = was_probed and (
                probe_near
                or crosses_boundary
                or likely_improves
                or uncertain
                or structurally_promising
            )
            return (
                -int(actionable),
                -int(crosses_boundary),
                -int(probe_near),
                -int(uncertain),
                -int(likely_improves),
                -int(structurally_promising),
                _missing_last(
                    None if lookahead_distance is None else abs(lookahead_distance)
                ),
                _missing_last(
                    feature.relative_lookahead_improvement,
                    descending=True,
                ),
                -feature.numerical_uncertainty,
                candidate_id,
            )

        ranked = sorted(probe_ids, key=priority)
        ranked = [
            candidate_id for candidate_id in ranked if priority(candidate_id)[0] == -1
        ]
        return _allocate_ranked(records, budget, ranked)


@dataclass(frozen=True, slots=True)
class FullRefinementPolicy:
    """Empirical reference that pays for every high-budget fit."""

    name: str = "full_refinement"

    def allocate(
        self,
        records: Sequence[CandidateRecord],
        features: Mapping[str, CandidateFeatures],
        budget: Budget,
        *,
        seed: int,
    ) -> BudgetAllocation:
        del features, seed
        if budget.fraction != 1.0:
            raise ValueError("full refinement requires a 100% budget")
        return checked_allocation(
            records,
            budget,
            (record.candidate_id for record in records),
        )


def probe_ids_for_policy(
    policy: AllocationPolicy,
    records: Sequence[CandidateRecord],
    features: Mapping[str, CandidateFeatures],
) -> tuple[str, ...]:
    if isinstance(policy, RefineGatePolicy):
        return policy.probe_candidate_ids(records, features)
    if policy.name in {
        "gradient_norm",
        "curvsift_lookahead",
        "curvature_uncertainty",
    }:
        return tuple(record.candidate_id for record in records)
    return ()


def default_policies(
    refinegate: RefineGatePolicy | None = None,
) -> tuple[AllocationPolicy, ...]:
    return (
        RandomPolicy(),
        BestRawLossPolicy(),
        NearestCutoffPolicy(),
        GradientNormPolicy(),
        CurvSiftLookaheadPolicy(),
        CurvatureUncertaintyPolicy(),
        refinegate or RefineGatePolicy(),
    )


def full_refinement_reference() -> FullRefinementPolicy:
    return FullRefinementPolicy()
