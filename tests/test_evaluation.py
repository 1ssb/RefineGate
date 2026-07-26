from __future__ import annotations

from dataclasses import replace

import pytest

from refinegate.budget import Budget
from refinegate.evaluation import apply_offline_gate, evaluate_replay
from refinegate.policies import RefineGatePolicy


def test_refinegate_replay_recovers_oracle_top_candidates(replay_fixture):
    records, _, features, oracle = replay_fixture
    report = evaluate_replay(
        records,
        oracle,
        features,
        RefineGatePolicy(),
        Budget(0.20),
        top_fraction=0.10,
    )

    assert report.recall_at_k == 1.0
    assert report.false_discard_reduction == 1.0
    assert report.expensive_fit_count == 3
    assert report.full_refinement_work_reduction == pytest.approx(20 / 3)
    assert report.probe_count == 3
    assert apply_offline_gate(report).passed


def test_gate_requires_quality_and_work(replay_fixture):
    records, _, features, oracle = replay_fixture
    passing = evaluate_replay(
        records,
        oracle,
        features,
        RefineGatePolicy(),
        Budget(0.20),
        top_fraction=0.10,
    )
    failing = replace(
        passing,
        recall_at_k=0.90,
        false_discard_reduction=0.40,
        full_refinement_work_reduction=5.0,
    )
    assert not apply_offline_gate(failing).passed


def test_replay_rejects_failed_oracle_candidate(replay_fixture):
    records, _, features, oracle = replay_fixture
    oracle["c02"] = replace(
        oracle["c02"],
        status="failed",
        fitted_loss=None,
        fitted_constants=(),
        failure_reason="did not converge",
    )
    with pytest.raises(ValueError, match="successful oracle coverage"):
        evaluate_replay(
            records,
            oracle,
            features,
            RefineGatePolicy(),
            Budget(0.20),
        )
