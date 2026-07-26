from __future__ import annotations

from refinegate.decision_study import (
    _Accumulator,
    make_repeated_tournaments,
)


def test_repeated_tournaments_reuse_host_candidate_identities() -> None:
    events = make_repeated_tournaments(
        tuple(f"candidate-{index}" for index in range(8)),
        tournament_count=12,
        tournament_size=5,
        keep_count=2,
        seed=7,
    )

    memberships = [key for event in events for key in event.candidate_keys]

    assert len(events) == 12
    assert len(memberships) == 60
    assert len(set(memberships)) == 8


def test_accumulator_computes_oracle_recall_regret_and_certification() -> None:
    event = make_repeated_tournaments(
        ("a", "b", "c"),
        tournament_count=1,
        tournament_size=3,
        keep_count=1,
        seed=1,
    )[0]
    oracle = {"a": 0.1, "b": 0.2, "c": 0.3}
    accumulator = _Accumulator.empty()

    accumulator.observe(
        event,
        ("b",),
        oracle,
        newly_refined=("b",),
        charged_seconds=0.5,
        certified=True,
    )
    report = accumulator.report("test")

    assert report.mean_top_k_recall == 0.0
    assert report.mean_selection_regret == 0.1
    assert report.unique_refinement_count == 1
    assert report.certification_error_rate == 1.0