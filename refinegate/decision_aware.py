"""Decision-aware high-fidelity evaluation with cross-event evidence reuse."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class ProxyEstimate:
    """Cheap estimate and calibrated interval for one candidate's fitted loss."""

    candidate_key: str
    point: float
    lower: float
    upper: float

    def __post_init__(self) -> None:
        if not self.candidate_key.strip():
            raise ValueError("candidate_key must not be empty")
        if not all(
            math.isfinite(value) for value in (self.point, self.lower, self.upper)
        ):
            raise ValueError("proxy estimates must be finite")
        if self.lower > self.point or self.point > self.upper:
            raise ValueError("proxy estimate must satisfy lower <= point <= upper")


@dataclass(frozen=True, slots=True)
class RefinedScore:
    """High-fidelity score for one exact host candidate identity."""

    candidate_key: str
    score: float
    cost_seconds: float = 0.0

    def __post_init__(self) -> None:
        if not self.candidate_key.strip():
            raise ValueError("candidate_key must not be empty")
        if not math.isfinite(self.score):
            raise ValueError("refined score must be finite")
        if not math.isfinite(self.cost_seconds) or self.cost_seconds < 0.0:
            raise ValueError("cost_seconds must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class SelectionEvent:
    """One native host decision over candidate identities."""

    event_id: str
    candidate_keys: tuple[str, ...]
    keep_count: int

    def __post_init__(self) -> None:
        if not self.event_id.strip():
            raise ValueError("event_id must not be empty")
        if not self.candidate_keys:
            raise ValueError("selection event must contain candidates")
        if any(not key.strip() for key in self.candidate_keys):
            raise ValueError("candidate keys must not be empty")
        if len(set(self.candidate_keys)) != len(self.candidate_keys):
            raise ValueError("a native selection event cannot repeat a candidate")
        if not 1 <= self.keep_count <= len(self.candidate_keys):
            raise ValueError("keep_count must be in [1, candidate_count]")


@dataclass(frozen=True, slots=True)
class SelectionResult:
    event_id: str
    selected_candidate_keys: tuple[str, ...]
    refined_candidate_keys: tuple[str, ...]
    cache_hit_candidate_keys: tuple[str, ...]
    certified: bool
    new_refinement_cost_seconds: float


@dataclass(slots=True)
class RefinementCache:
    """Run-scoped cache keyed by exact host candidate identity."""

    _scores: dict[str, RefinedScore] = field(default_factory=dict)

    def get(self, candidate_key: str) -> RefinedScore | None:
        return self._scores.get(candidate_key)

    def put(self, result: RefinedScore) -> None:
        existing = self._scores.get(result.candidate_key)
        if existing is not None and existing != result:
            raise ValueError(
                f"conflicting refined scores for {result.candidate_key}"
            )
        self._scores[result.candidate_key] = result

    def __len__(self) -> int:
        return len(self._scores)


class DecisionAwareSelector:
    """Refine candidates only while uncertainty can change a native decision."""

    def __init__(self, cache: RefinementCache | None = None) -> None:
        self.cache = cache or RefinementCache()

    def select(
        self,
        event: SelectionEvent,
        estimates: Mapping[str, ProxyEstimate],
        refine: Callable[[str], RefinedScore],
        *,
        max_new_refinements: int,
    ) -> SelectionResult:
        if max_new_refinements < 0:
            raise ValueError("max_new_refinements must be non-negative")
        expected = set(event.candidate_keys)
        if set(estimates) != expected:
            raise ValueError("estimate coverage must exactly match event candidates")
        for key, estimate in estimates.items():
            if estimate.candidate_key != key:
                raise ValueError("estimate mapping key does not match candidate_key")

        initial_cache_hits = tuple(
            sorted(
                key
                for key in event.candidate_keys
                if self.cache.get(key) is not None
            )
        )
        newly_refined: list[str] = []
        new_cost = 0.0

        while len(newly_refined) < max_new_refinements:
            selected = self._rank(event, estimates)
            if self._is_certified(event, estimates, selected):
                break
            candidate_key = self._next_refinement(event, estimates, selected)
            if candidate_key is None:
                break
            result = refine(candidate_key)
            if result.candidate_key != candidate_key:
                raise ValueError("refiner returned a different candidate identity")
            self.cache.put(result)
            newly_refined.append(candidate_key)
            new_cost += result.cost_seconds

        selected = self._rank(event, estimates)
        return SelectionResult(
            event_id=event.event_id,
            selected_candidate_keys=selected,
            refined_candidate_keys=tuple(newly_refined),
            cache_hit_candidate_keys=initial_cache_hits,
            certified=self._is_certified(event, estimates, selected),
            new_refinement_cost_seconds=new_cost,
        )

    def _bounds(
        self,
        candidate_key: str,
        estimates: Mapping[str, ProxyEstimate],
    ) -> tuple[float, float, float]:
        cached = self.cache.get(candidate_key)
        if cached is not None:
            return cached.score, cached.score, cached.score
        estimate = estimates[candidate_key]
        return estimate.point, estimate.lower, estimate.upper

    def _rank(
        self,
        event: SelectionEvent,
        estimates: Mapping[str, ProxyEstimate],
    ) -> tuple[str, ...]:
        return tuple(
            sorted(
                event.candidate_keys,
                key=lambda key: (self._bounds(key, estimates)[0], key),
            )[: event.keep_count]
        )

    def _is_certified(
        self,
        event: SelectionEvent,
        estimates: Mapping[str, ProxyEstimate],
        selected: Sequence[str],
    ) -> bool:
        selected_set = set(selected)
        if len(selected_set) == len(event.candidate_keys):
            return True
        worst_selected_upper = max(
            self._bounds(key, estimates)[2] for key in selected_set
        )
        best_outside_lower = min(
            self._bounds(key, estimates)[1]
            for key in event.candidate_keys
            if key not in selected_set
        )
        return worst_selected_upper <= best_outside_lower

    def _next_refinement(
        self,
        event: SelectionEvent,
        estimates: Mapping[str, ProxyEstimate],
        selected: Sequence[str],
    ) -> str | None:
        selected_set = set(selected)
        outside = [key for key in event.candidate_keys if key not in selected_set]
        if not outside:
            return None
        worst_selected_upper = max(
            self._bounds(key, estimates)[2] for key in selected_set
        )
        best_outside_lower = min(self._bounds(key, estimates)[1] for key in outside)

        ambiguous: list[tuple[float, float, float, str]] = []
        for key in event.candidate_keys:
            if self.cache.get(key) is not None:
                continue
            point, lower, upper = self._bounds(key, estimates)
            if key in selected_set:
                overlap = upper - best_outside_lower
            else:
                overlap = worst_selected_upper - lower
            if overlap < 0.0:
                continue
            width = upper - lower
            boundary_distance = abs(
                point - (best_outside_lower + worst_selected_upper) / 2
            )
            ambiguous.append((-overlap, -width, boundary_distance, key))
        if not ambiguous:
            return None
        return min(ambiguous)[-1]