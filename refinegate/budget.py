"""Hard refinement-budget accounting."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from refinegate.trajectory import CandidateRecord, PoolKey


def load_frozen_protocol(path: str | Path) -> dict[str, Any]:
    """Load and validate one frozen RefineGate-v1 YAML protocol."""

    with Path(path).open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: protocol must be a YAML mapping")
    if payload.get("schema_version") != 1:
        raise ValueError(f"{path}: unsupported protocol schema")
    if payload.get("study_id") != "refinegate_offline_replay_v1":
        raise ValueError(f"{path}: unexpected study_id")
    if payload.get("frozen") is not True:
        raise ValueError(f"{path}: protocol must be frozen")
    return payload


@dataclass(frozen=True, slots=True)
class Budget:
    """A fractional cap on expensive refinement.

    The floor is intentional: a policy never exceeds its declared fraction.
    Small pools may therefore receive zero expensive fits.
    """

    fraction: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.fraction) or not 0.0 <= self.fraction <= 1.0:
            raise ValueError("budget fraction must be finite and in [0, 1]")

    def count_for(self, population_size: int) -> int:
        if population_size < 0:
            raise ValueError("population_size must be non-negative")
        return math.floor(population_size * self.fraction)


@dataclass(frozen=True, slots=True)
class BudgetAllocation:
    pool_key: PoolKey
    budget: Budget
    population_size: int
    selected_candidate_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.population_size < 0:
            raise ValueError("population_size must be non-negative")
        if len(set(self.selected_candidate_ids)) != len(self.selected_candidate_ids):
            raise ValueError("an allocation cannot refine a candidate twice")
        if len(self.selected_candidate_ids) > self.budget.count_for(
            self.population_size
        ):
            raise ValueError("allocation exceeds the declared refinement budget")

    @property
    def spent(self) -> int:
        return len(self.selected_candidate_ids)

    @property
    def actual_fraction(self) -> float:
        if self.population_size == 0:
            return 0.0
        return self.spent / self.population_size


def checked_allocation(
    records: Sequence[CandidateRecord],
    budget: Budget,
    selected_candidate_ids: Iterable[str],
) -> BudgetAllocation:
    if not records:
        raise ValueError("cannot allocate an empty decision pool")
    pool_key = records[0].pool_key
    if any(record.pool_key != pool_key for record in records):
        raise ValueError("allocation records must belong to one decision pool")
    available = {record.candidate_id for record in records}
    selected = tuple(selected_candidate_ids)
    unknown = set(selected) - available
    if unknown:
        raise ValueError(f"allocation contains unknown candidates: {sorted(unknown)}")
    return BudgetAllocation(
        pool_key=pool_key,
        budget=budget,
        population_size=len(records),
        selected_candidate_ids=selected,
    )
