from __future__ import annotations

import pytest

from refinegate.symbolicregression_events import (
    STOP_PROTOCOL_HOST_MISMATCH,
    audit_tournament_protocol,
)


def test_frozen_host_tournaments_fail_unique_assignment_protocol() -> None:
    audit = audit_tournament_protocol(
        population_size=32,
        tournament_size=15,
        cycles_per_iteration=2,
        iterations=3,
    )

    assert audit.native_pool_size_is_budget_eligible
    assert audit.minimum_tournaments_per_cycle == 3
    assert audit.minimum_tournaments_per_iteration == 6
    assert audit.minimum_total_tournaments == 18
    assert audit.memberships_per_iteration == 90
    assert audit.total_membership_observations == 270
    assert audit.maximum_distinct_host_candidates_per_iteration == 44
    assert audit.repeated_host_candidate_identity_is_guaranteed
    assert not audit.generated_candidate_exact_once_assignment_available
    assert not audit.qualification_passed
    assert audit.failure_code == STOP_PROTOCOL_HOST_MISMATCH


@pytest.mark.parametrize(
    "field,value",
    [
        ("population_size", 0),
        ("tournament_size", 0),
        ("cycles_per_iteration", 0),
        ("iterations", 0),
    ],
)
def test_audit_rejects_non_positive_dimensions(field: str, value: int) -> None:
    dimensions = {
        "population_size": 32,
        "tournament_size": 15,
        "cycles_per_iteration": 2,
        "iterations": 3,
    }
    dimensions[field] = value

    with pytest.raises(ValueError, match="positive"):
        audit_tournament_protocol(**dimensions)


def test_audit_rejects_tournament_not_smaller_than_population() -> None:
    with pytest.raises(ValueError, match="smaller"):
        audit_tournament_protocol(
            population_size=15,
            tournament_size=15,
            cycles_per_iteration=2,
            iterations=3,
        )
