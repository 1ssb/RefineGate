from __future__ import annotations

from typing import Any

import pytest

from gpu.benchmarks.live_search_analysis import analyze


ARMS = (
    "raw_loss",
    "one_adam",
    "xla_gn",
    "arraypull_cold",
    "arraypull_cached",
    "hybrid_arraypull_xla",
)
ANALYSIS = {
    "seed": 20260730,
    "bootstrap_resamples": 200,
}
GATE = {
    "exact_recovery_gain": 0.10,
    "full_refinement_reduction": 0.30,
    "candidate_reduction": 0.20,
    "directional_ci_lower_bound": 0.0,
}


def _budget_summary(*, recovered: bool) -> dict[str, Any]:
    return {
        "recovered": recovered,
        "full_refinements": 20,
        "candidates_to_first_recovery": 40 if recovered else None,
        "best_heldout_relative_rmse": 0.1,
        "best_extrapolation_relative_rmse": 0.2,
        "best_complexity": 7,
    }


def _record(
    arm: str,
    *,
    problem_seed: int,
    recovered: bool = False,
) -> dict[str, Any]:
    return {
        "equation": "affine",
        "problem_seed": problem_seed,
        "noise": 0.0,
        "arm": arm,
        "candidate_budget_summary": _budget_summary(recovered=recovered),
        "wall_budget_summary": _budget_summary(recovered=recovered),
        "total_accounted_seconds": 1.0 + 0.01 * problem_seed,
    }


def _raw_records(
    *,
    positive_arm: str | None = None,
    seeds: int = 10,
    quick: bool = False,
) -> dict[str, Any]:
    return {
        "run_id": "synthetic-live-search",
        "search": {
            "arms": list(ARMS),
            "quick": quick,
            "hybrid_elite_size": 48,
            "scorer_timing_repeats": 3,
        },
        "compile": {
            "arraypull_population_seconds": 4.5,
            "xla_hybrid_elite_one_step_seconds_excluded": 1.25,
            "xla_hybrid_elite_full_seconds_excluded": 2.5,
            "elite_fitter_cache_contract": (
                "exact elite shapes precompiled as shared host infrastructure"
            ),
        },
        "records": [
            _record(
                arm,
                problem_seed=problem_seed,
                recovered=arm == positive_arm,
            )
            for problem_seed in range(seeds)
            for arm in ARMS
        ],
    }


def test_analyze_accepts_complete_six_arm_pairing() -> None:
    result, decision = analyze(
        _raw_records(),
        analysis=ANALYSIS,
        gate=GATE,
    )

    assert result["paired_runs"] == 10
    assert result["minimum_seeds_per_family"] == 10
    assert set(result["families"]["affine"]) == set(ARMS)
    assert all(result["timing"][arm]["count"] == 10 for arm in ARMS)
    assert decision["controlled_live_search_protocol_complete"] is True
    assert (
        decision["decision_path_accounted_time_to_equation_measured"]
        is True
    )
    assert decision["controlled_host_time_to_equation_measured"] is False
    assert (
        decision["literal_end_to_end_wall_time_to_equation_measured"]
        is False
    )
    cold_scope = decision["timing_evidence_scope"]["arraypull_cold"]
    assert cold_scope["compile_measurement_sample_count"] == 1
    assert cold_scope["compile_charge_seconds"] == pytest.approx(4.5)
    assert cold_scope["repeated_cold_trajectory_runs_observed"] is False
    assert cold_scope["trajectory_runtime_state"] == "warm_compiled_runtime"
    hybrid_scope = decision["timing_evidence_scope"][
        "hybrid_arraypull_xla"
    ]
    assert hybrid_scope["elite_size"] == 48
    assert hybrid_scope["cache_contract_scope"] == (
        "hybrid_specific_exact_48_elite_shape"
    )
    assert hybrid_scope["xla_elite_compile_shared_by_all_arms"] is False
    assert hybrid_scope[
        "xla_elite_compile_included_in_accounted_clock"
    ] is False
    assert hybrid_scope[
        "xla_elite_one_step_compile_seconds_excluded"
    ] == pytest.approx(1.25)
    timing_scope = decision["timing_evidence_scope"]
    assert timing_scope["scorer_timing"] == {
        "physical_invocations_per_generation": 3,
        "accounted_invocations_per_generation": 1,
        "accounted_statistic": (
            "median synchronized wall invocation plus staging"
        ),
    }
    assert "lineage_audit" in timing_scope["excluded_from_accounted_clock"]
    assert (
        timing_scope["legacy_wall_budget_summary"]["is_literal_wall_time"]
        is False
    )
    assert "48-elite XLA fitter compilation" in decision["attribution"]
    assert "hybrid-specific cached-infrastructure" in decision["attribution"]
    assert any(
        "counterfactually charged to warm trajectories" in failure
        for failure in decision["blocking_failures"]
    )
    assert decision["application_gate_passed"] is False
    assert not any(
        "quick or has fewer than ten" in failure
        for failure in decision["blocking_failures"]
    )


def test_analyze_passes_application_gate_for_positive_cold_arm() -> None:
    result, decision = analyze(
        _raw_records(positive_arm="arraypull_cold"),
        analysis=ANALYSIS,
        gate=GATE,
    )

    cold = result["comparisons_against_raw"]["arraypull_cold"]
    assert cold["paired_runs"] == 10
    assert cold["wall_budget_recovery_rate"] == pytest.approx(1.0)
    assert cold["baseline_wall_budget_recovery_rate"] == pytest.approx(0.0)
    assert cold["paired_intervals"]["wall_budget_recovery_rate_gain"][
        "low"
    ] == pytest.approx(1.0)
    assert cold["application_gate_checks"]["wall_recovery_gain"] is True
    assert cold["passes_application_gate"] is True
    assert decision["passing_arms"] == ["arraypull_cold"]
    assert decision["application_gate_passed"] is True
    assert decision["algorithmic_lookahead_application_gate_passed"] is True
    assert decision["arraypull_cold_application_gate_passed"] is True
    assert decision["arraypull_equal_time_systems_claim_authorized"] is False


def test_zero_recovery_cannot_vacuously_pass_refinement_gate() -> None:
    raw = _raw_records()
    for row in raw["records"]:
        if row["arm"] == "arraypull_cold":
            row["wall_budget_summary"]["full_refinements"] = 0

    result, decision = analyze(
        raw,
        analysis=ANALYSIS,
        gate=GATE,
    )

    cold = result["comparisons_against_raw"]["arraypull_cold"]
    assert cold["paired_intervals"]["full_refinement_relative_reduction"][
        "mean"
    ] == pytest.approx(1.0)
    assert (
        cold["application_gate_checks"]["same_recovery_fewer_refinements"]
        is False
    )
    assert cold["passes_application_gate"] is False
    assert decision["arraypull_cold_application_gate_passed"] is False
    assert decision["arraypull_equal_time_systems_claim_authorized"] is False


def test_analyze_rejects_incomplete_paired_arms() -> None:
    raw = _raw_records(seeds=1, quick=True)
    raw["records"] = [
        row
        for row in raw["records"]
        if row["arm"] != "hybrid_arraypull_xla"
    ]

    with pytest.raises(ValueError, match="incomplete paired arms") as exc_info:
        analyze(raw, analysis=ANALYSIS, gate=GATE)

    assert "hybrid_arraypull_xla" in str(exc_info.value)
