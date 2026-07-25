from __future__ import annotations

import dataclasses
import hashlib
import json

import pytest
from gpu.benchmarks.equal_work_live_search import (
    CompletionStatus,
    EqualWorkArm,
    EqualWorkContract,
    ArmObservation,
    arm_order_counts,
    build_equal_work_plan,
    legacy_live_search_overrides,
    paired_recovery_difference,
    summarize_equal_work,
    validate_equal_work_observations,
)
from gpu.benchmarks.literal_time_to_equation import DeploymentMode


def _write_json_artifact(path, payload) -> dict[str, object]:
    encoded = (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(encoded)
    return {
        "path": str(path),
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "size_bytes": len(encoded),
    }


def _verified_result_artifact(tmp_path):
    candidate_id = "candidate-verified"
    lineage = _write_json_artifact(
        tmp_path / "lineage.json",
        {
            "candidate_id": candidate_id,
            "lineage": {"tokens": ["x0"]},
        },
    )
    recovery_audit = _write_json_artifact(
        tmp_path / "recovery_audit.json",
        {
            "candidate_id": candidate_id,
            "audit": {"exact_recovery": True},
        },
    )
    recovery_binding = _write_json_artifact(
        tmp_path / "recovery_binding.json",
        {
            "candidate_id": candidate_id,
            "derived_expression": "x0",
        },
    )
    result = tmp_path / "recovered_equation.json"
    result.write_text(
        json.dumps(
            {
                "candidate_id": candidate_id,
                "expression": "x0",
                "parameters": [],
                "lineage_artifact": lineage,
                "recovery_audit_artifact": recovery_audit,
                "recovery_binding_artifact": recovery_binding,
                "verified": True,
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return result


@pytest.fixture
def contract() -> EqualWorkContract:
    return EqualWorkContract(
        generations=3,
        candidates_per_generation=20,
        selected_elites_per_generation=8,
        full_refinements_per_generation=4,
        optimizer_steps_per_refinement=12,
        convergence_criteria_id="relative-step-v1",
        operator_grammar_id="frozen-grammar-v1",
        initialization_id="paired-birth-stream-v1",
        data_splits_id="frozen-splits-v1",
        literal_wall_time_limit_seconds=30.0,
    )


def test_plan_is_four_arm_paired_replayable_and_equal_work(
    contract: EqualWorkContract,
) -> None:
    kwargs = {
        "problems": ["affine", "quadratic"],
        "seeds": list(range(10)),
        "contract": contract,
        "deployment_mode": DeploymentMode.COLD_FRESH_PROCESS,
        "randomization_seed": 714,
    }
    plan = build_equal_work_plan(**kwargs)
    replay = build_equal_work_plan(**kwargs)

    assert plan == replay
    assert len(plan.pair_ids) == 20
    assert len(plan.runs) == 80
    assert all(
        {run.arm for run in plan.runs if run.pair_id == pair_id} == set(EqualWorkArm)
        for pair_id in plan.pair_ids
    )
    assert len({run.arm_order for run in plan.runs}) > 1
    position_counts = arm_order_counts(plan)
    assert all(sum(counts.values()) == 20 for counts in position_counts.values())

    overrides = legacy_live_search_overrides(contract)
    assert overrides["search"]["arms"] == [
        "raw_loss",
        "xla_gn",
        "arraypull_cached",
        "hybrid_arraypull_xla",
    ]
    assert overrides["search"]["audit_elite_size"] == 4
    assert overrides["search"]["hybrid_elite_size"] == 4
    assert overrides["search"]["parent_pool_size"] == 8
    assert overrides["search"]["population"] == 20
    assert overrides["search"]["maximum_generations"] == 3
    assert overrides["refinement"]["full_steps"] == 12


def _observation(
    pair_id: str,
    arm: EqualWorkArm,
    contract: EqualWorkContract,
    *,
    recovered: bool,
    result_artifact: str | None = None,
    recovery_time: float = 8.0,
) -> ArmObservation:
    return ArmObservation(
        pair_id=pair_id,
        arm=arm,
        deployment_mode=DeploymentMode.COLD_FRESH_PROCESS,
        completion_status=CompletionStatus.WORK_COMPLETE,
        literal_wall_seconds=20.0,
        recovered=recovered,
        time_to_candidate=5.0 if recovered else None,
        time_to_verified_equation=recovery_time if recovered else None,
        candidates_generated=contract.generated_candidates,
        selected_elites=contract.selected_elites,
        full_refinements=contract.full_refinements,
        optimizer_steps=contract.maximum_optimizer_steps,
        candidates_before_recovery=30 if recovered else None,
        full_refinements_before_recovery=6 if recovered else None,
        heldout_error=1.0e-10 if recovered else 0.2,
        extrapolation_error=2.0e-10 if recovered else 0.4,
        expression_complexity=5.0 if recovered else 8.0,
        invalid_candidates=2,
        fp64_fallback_candidates=1,
        result_artifact=result_artifact if recovered else None,
    )


def test_validation_metrics_and_paired_recovery_interval(
    contract: EqualWorkContract,
    tmp_path,
) -> None:
    result_artifact = _verified_result_artifact(tmp_path)
    plan = build_equal_work_plan(
        ["affine"],
        list(range(10)),
        contract,
        deployment_mode=DeploymentMode.COLD_FRESH_PROCESS,
        randomization_seed=991,
    )
    observations = []
    for index, pair_id in enumerate(plan.pair_ids):
        for arm in EqualWorkArm:
            recovered = (arm == EqualWorkArm.RAW_BASELINE and index < 3) or (
                arm != EqualWorkArm.RAW_BASELINE and index < 7
            )
            observations.append(
                _observation(
                    pair_id,
                    arm,
                    contract,
                    recovered=recovered,
                    result_artifact=str(result_artifact),
                    recovery_time=8.0 + index / 10.0,
                )
            )

    validate_equal_work_observations(plan, observations)
    metrics = summarize_equal_work(observations, fixed_times=[5.0, 10.0])

    assert metrics[EqualWorkArm.RAW_BASELINE].verified_recoveries == 3
    assert metrics[EqualWorkArm.ARRAYPULL_CURVSIFT].exact_recovery_at_fixed_time[
        10.0
    ] == pytest.approx(0.7)
    assert (
        metrics[EqualWorkArm.RAW_BASELINE].median_literal_time_to_verified_equation
        is None
    )
    assert metrics[
        EqualWorkArm.ARRAYPULL_CURVSIFT
    ].median_literal_time_to_verified_equation == pytest.approx(8.4)
    assert metrics[EqualWorkArm.HYBRID].invalid_candidate_rate == pytest.approx(
        2 / contract.generated_candidates
    )

    paired = paired_recovery_difference(
        observations,
        treatment=EqualWorkArm.ARRAYPULL_CURVSIFT,
        fixed_time=10.0,
        bootstrap_resamples=500,
        bootstrap_seed=4,
    )
    assert paired.pairs == 10
    assert paired.estimate == pytest.approx(0.4)
    assert paired.confidence_interval[0] <= paired.estimate
    assert paired.confidence_interval[1] >= paired.estimate


def test_hybrid_refinement_imbalance_is_rejected(
    contract: EqualWorkContract,
) -> None:
    plan = build_equal_work_plan(
        ["affine"],
        list(range(10)),
        contract,
        deployment_mode=DeploymentMode.WARM_LONG_LIVED_SERVICE,
        randomization_seed=2,
    )
    observations = [
        dataclasses.replace(
            _observation(
                run.pair_id,
                run.arm,
                contract,
                recovered=False,
            ),
            deployment_mode=DeploymentMode.WARM_LONG_LIVED_SERVICE,
            full_refinements=(
                contract.full_refinements * 6
                if run.arm == EqualWorkArm.HYBRID
                else contract.full_refinements
            ),
        )
        for run in plan.runs
    ]

    with pytest.raises(ValueError, match="full_refinements"):
        validate_equal_work_observations(plan, observations)


def test_result_bearing_observation_requires_equal_work_and_real_artifact(
    contract: EqualWorkContract,
    tmp_path,
) -> None:
    plan = build_equal_work_plan(
        ["affine"],
        list(range(10)),
        contract,
        deployment_mode=DeploymentMode.COLD_FRESH_PROCESS,
        randomization_seed=31,
    )
    first = plan.runs[0]
    missing = _observation(
        first.pair_id,
        first.arm,
        contract,
        recovered=True,
        result_artifact=str(tmp_path / "missing.json"),
    )
    with pytest.raises(ValueError, match="artifact does not exist"):
        validate_equal_work_observations(
            plan,
            [missing],
            require_all_runs=False,
        )

    unbound = tmp_path / "unbound.json"
    unbound.write_text('{"verified": true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="lacks candidate ID"):
        validate_equal_work_observations(
            plan,
            [dataclasses.replace(missing, result_artifact=str(unbound))],
            require_all_runs=False,
        )

    artifact = _verified_result_artifact(tmp_path)
    over_budget = dataclasses.replace(
        missing,
        result_artifact=str(artifact),
        literal_wall_seconds=contract.literal_wall_time_limit_seconds + 1.0,
    )
    with pytest.raises(ValueError, match="wall time exceeds"):
        validate_equal_work_observations(
            plan,
            [over_budget],
            require_all_runs=False,
        )

    incomplete_optimizer = dataclasses.replace(
        missing,
        result_artifact=str(artifact),
        optimizer_steps=contract.maximum_optimizer_steps - 1,
    )
    with pytest.raises(ValueError, match="optimizer steps differ"):
        validate_equal_work_observations(
            plan,
            [incomplete_optimizer],
            require_all_runs=False,
        )
