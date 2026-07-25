from __future__ import annotations

import numpy as np
import pytest

from gpu.benchmarks.numerical_containment import (
    ContainmentGate,
    TimingProtocol,
    deterministic_call_order,
    evaluate_gate,
    statistics_agreement_mask,
    summarize_containment_masks,
)


TOLERANCES = {
    "loss_atol": 1.0e-5,
    "loss_rtol": 2.0e-4,
    "gradient_atol": 2.0e-5,
    "gradient_rtol": 5.0e-4,
    "normal_atol": 5.0e-5,
    "normal_rtol": 1.0e-3,
}


def test_randomized_schedule_is_replayable_and_exactly_counted() -> None:
    counts = {"baseline_fp32": 11, "contained": 3}
    first = deterministic_call_order(counts, seed=441)
    replay = deterministic_call_order(counts, seed=441)

    assert first == replay
    assert len(first) == 14
    assert first.count("baseline_fp32") == 11
    assert first.count("contained") == 3
    assert first != deterministic_call_order(counts, seed=442)
    assert TimingProtocol().result_bearing
    assert not TimingProtocol(
        warmups_per_arm=0,
        baseline_repeats=1,
        contained_repeats=1,
    ).result_bearing


def test_statistics_agreement_is_per_candidate_and_nonfinite_aware() -> None:
    reference = (
        np.array([1.0, 2.0, np.inf]),
        np.array([[1.0], [2.0], [0.0]]),
        np.array([[[1.0]], [[2.0]], [[0.0]]]),
    )
    observed = (
        np.array([1.0 + 1.0e-6, 2.0, np.inf]),
        np.array([[1.0], [8.0], [0.0]]),
        np.array([[[1.0]], [[2.0]], [[0.0]]]),
    )
    agreement = statistics_agreement_mask(
        observed,
        reference,
        np.array([False, False, True]),
        np.array([False, False, True]),
        TOLERANCES,
    )

    assert agreement.tolist() == [True, False, True]


def test_mask_summary_penalizes_false_acceptance_and_initial_precision_miss() -> None:
    summary = summarize_containment_masks(
        reference_valid=np.array([True, True, True, False]),
        fp32_reference_agreement=np.array([True, False, False, True]),
        contained_reference_agreement=np.array([True, True, False, True]),
        accepted=np.array([True, True, True, True]),
        rejected=np.array([False, False, False, False]),
        initial_fp64_attempted=np.array([False, True, False, False]),
        any_fp64_attempted=np.array([False, True, True, False]),
    )

    assert summary["reference_stable_fp32_candidates"] == 1
    assert summary["reference_unstable_fp32_candidates"] == 2
    assert summary["retained_unstable_cases"] == 2
    assert summary["retained_unstable_misses"] == 1
    assert summary["false_reference_invalid_acceptances"] == 1
    assert summary["accepted_plus_fallback_agreement"] == pytest.approx(0.5)
    assert summary["fp64_fallback_fraction"] == pytest.approx(0.5)


def test_every_central_bank_must_clear_each_gate() -> None:
    passing = {
        "retained_unstable_misses": 0,
        "stable_rejection_fraction": 0.01,
        "accepted_plus_fallback_agreement": 1.0,
        "top_decile_overlap": 1.0,
        "kendall_tau": 0.995,
        "fp64_fallback_fraction": 0.08,
        "scorer_overhead_fraction": 0.15,
    }
    failing = {**passing, "kendall_tau": 0.989}
    result = evaluate_gate(
        [passing, failing],
        gate=ContainmentGate(),
        result_bearing_protocol=True,
    )

    assert not result["scientific_gate_passed"]
    assert not result["gate_passed"]
    assert not result["checks"]["kendall_tau"]["passed"]
