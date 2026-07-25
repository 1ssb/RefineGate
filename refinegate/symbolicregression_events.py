"""Qualification logic for SymbolicRegression native selection events.

This module intentionally contains no event sink.  Protocol v1 requires a
host-semantics audit before instrumentation, and that audit found an
irreconcilable identity/coverage mismatch in the native tournament primitive.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil
from typing import Any

STOP_PROTOCOL_HOST_MISMATCH = "STOP_PROTOCOL_HOST_MISMATCH"


@dataclass(frozen=True)
class TournamentProtocolAudit:
    """Deterministic implications of the frozen PySR search configuration."""

    population_size: int
    tournament_size: int
    cycles_per_iteration: int
    iterations: int
    minimum_tournaments_per_cycle: int
    minimum_tournaments_per_iteration: int
    minimum_total_tournaments: int
    memberships_per_iteration: int
    total_membership_observations: int
    maximum_distinct_host_candidates_per_iteration: int
    repeated_host_candidate_identity_is_guaranteed: bool
    generated_candidate_exact_once_assignment_available: bool
    native_pool_size_is_budget_eligible: bool
    qualification_passed: bool
    failure_code: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_tournament_protocol(
    *,
    population_size: int,
    tournament_size: int,
    cycles_per_iteration: int,
    iterations: int,
) -> TournamentProtocolAudit:
    """Audit native tournaments against RefineGate's one-pool-per-candidate rule.

    SymbolicRegression samples each parent tournament independently without
    replacement *within* that tournament. Across tournaments, the same
    population member remains eligible. Each evolution step creates at most
    two children, so a pigeonhole argument bounds the distinct host identities
    that could appear during one host iteration.
    """

    if min(population_size, tournament_size, cycles_per_iteration, iterations) <= 0:
        raise ValueError("all audit dimensions must be positive")
    if tournament_size >= population_size:
        raise ValueError("tournament_size must be smaller than population_size")

    tournaments_per_cycle = ceil(population_size / tournament_size)
    tournaments_per_iteration = tournaments_per_cycle * cycles_per_iteration
    memberships_per_iteration = tournaments_per_iteration * tournament_size

    # Crossover is the identity-maximizing branch and makes at most two new
    # children per evolution step. Mutation makes only one.
    max_distinct = population_size + (2 * tournaments_per_iteration)
    repeated_identity = memberships_per_iteration > max_distinct

    # Children replace the oldest member directly. They are not assigned to a
    # unique subsequent tournament: later independent samples may contain them
    # zero, one, or multiple times.
    exact_once_assignment = False
    pool_size_eligible = tournament_size >= 10
    passed = pool_size_eligible and not repeated_identity and exact_once_assignment

    return TournamentProtocolAudit(
        population_size=population_size,
        tournament_size=tournament_size,
        cycles_per_iteration=cycles_per_iteration,
        iterations=iterations,
        minimum_tournaments_per_cycle=tournaments_per_cycle,
        minimum_tournaments_per_iteration=tournaments_per_iteration,
        minimum_total_tournaments=tournaments_per_iteration * iterations,
        memberships_per_iteration=memberships_per_iteration,
        total_membership_observations=memberships_per_iteration * iterations,
        maximum_distinct_host_candidates_per_iteration=max_distinct,
        repeated_host_candidate_identity_is_guaranteed=repeated_identity,
        generated_candidate_exact_once_assignment_available=exact_once_assignment,
        native_pool_size_is_budget_eligible=pool_size_eligible,
        qualification_passed=passed,
        failure_code="" if passed else STOP_PROTOCOL_HOST_MISMATCH,
    )
