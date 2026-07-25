from __future__ import annotations

from refinegate.budget import Budget
from refinegate.policies import (
    BestRawLossPolicy,
    FullRefinementPolicy,
    RandomPolicy,
    RefineGatePolicy,
)


def test_budget_never_exceeds_fraction():
    assert Budget(0.20).count_for(19) == 3
    assert Budget(0.20).count_for(20) == 4
    assert Budget(0.05).count_for(10) == 0


def test_random_policy_is_deterministic(replay_fixture):
    records, _, features, _ = replay_fixture
    policy = RandomPolicy()
    first = policy.allocate(records, features, Budget(0.20), seed=99)
    second = policy.allocate(records, features, Budget(0.20), seed=99)
    assert first == second
    assert first.spent == 4


def test_best_raw_policy_uses_only_raw_scores(replay_fixture):
    records, _, features, _ = replay_fixture
    allocation = BestRawLossPolicy().allocate(records, features, Budget(0.10), seed=1)
    assert allocation.selected_candidate_ids == ("c00", "c01")


def test_refinegate_probes_boundary_and_refines_decision_changers(replay_fixture):
    records, _, features, _ = replay_fixture
    policy = RefineGatePolicy()
    assert policy.probe_candidate_ids(records, features) == ("c01", "c02", "c03")

    allocation = policy.allocate(records, features, Budget(0.20), seed=1)

    assert set(allocation.selected_candidate_ids) == {"c01", "c02", "c03"}
    assert allocation.spent < Budget(0.20).count_for(len(records)) + 1


def test_full_refinement_reference_requires_full_budget(replay_fixture):
    records, _, features, _ = replay_fixture
    allocation = FullRefinementPolicy().allocate(records, features, Budget(1.0), seed=1)
    assert allocation.spent == len(records)
