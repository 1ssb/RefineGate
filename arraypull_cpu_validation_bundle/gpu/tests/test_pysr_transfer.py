from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

from arraypull.numerics.safety_policy import SafetyPolicy
from gpu.benchmarks.pysr_transfer import (
    EXPECTED_ARMS,
    EXPECTED_STRATA,
    audit_equations,
    build_dataset,
    build_run_plan,
    estimator_arguments,
    load_study,
    main,
    randomized_arm_order,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs" / "transfer_v1"


def test_transfer_v1_freezes_required_tasks_strata_seeds_and_arms() -> None:
    study = load_study(CONFIG_DIR)
    strata = Counter(str(task["stratum"]) for task in study.tasks)

    assert len(study.tasks) == 32
    assert set(strata) == EXPECTED_STRATA
    assert all(count == 8 for count in strata.values())
    assert len(study.seeds) == 10
    assert len(set(study.seeds)) == 10
    assert (
        tuple(arm["id"] for arm in study.documents["budgets.yaml"]["arms"])
        == EXPECTED_ARMS
    )
    assert (
        study.documents["budgets.yaml"]["software"]["pysr_python_version"] == "1.5.10"
    )
    assert len(study.configuration_sha256) == 64


def test_transfer_precision_detector_exactly_matches_safety_policy() -> None:
    study = load_study(CONFIG_DIR)
    configured = study.documents["precision.yaml"]["detector"]

    assert configured == {
        field: getattr(SafetyPolicy(), field)
        for field in SafetyPolicy.__dataclass_fields__
    }


def test_plan_is_paired_randomized_and_contains_no_result_claims() -> None:
    study = load_study(CONFIG_DIR)
    plan = build_run_plan(study)

    assert plan["job_count"] == 32 * 10 * 3
    assert plan["result_bearing"] is False
    orders = {
        tuple(randomized_arm_order(study, str(task["id"]), study.seeds[0]))
        for task in study.tasks
    }
    assert len(orders) > 1
    for task in study.tasks:
        for seed in study.seeds:
            order = randomized_arm_order(study, str(task["id"]), seed)
            assert sorted(order) == sorted(EXPECTED_ARMS)
            assert order == randomized_arm_order(study, str(task["id"]), seed)


def test_all_frozen_tasks_generate_deterministic_finite_splits() -> None:
    study = load_study(CONFIG_DIR)
    for task in study.tasks:
        first = build_dataset(study, task, study.seeds[0])
        second = build_dataset(study, task, study.seeds[0])
        assert first.X_train.shape == (
            study.documents["budgets.yaml"]["data"]["train_samples"],
            len(task["variables"]),
        )
        assert np.array_equal(first.X_train, second.X_train)
        assert np.array_equal(first.y_train, second.y_train)
        assert np.all(np.isfinite(first.y_train))
        assert np.all(np.isfinite(first.y_validation))
        assert np.all(np.isfinite(first.y_extrapolation))


def test_shared_estimator_arguments_are_arm_independent() -> None:
    study = load_study(CONFIG_DIR)
    first = estimator_arguments(
        study,
        seed=study.seeds[0],
        output_directory=Path("/tmp/curvsift-pysr-test"),
        run_id="test-run",
    )
    second = estimator_arguments(
        study,
        seed=study.seeds[0],
        output_directory=Path("/tmp/curvsift-pysr-test"),
        run_id="test-run",
    )

    assert first == second
    assert first["timeout_in_seconds"] == 300
    assert first["random_state"] == study.seeds[0]
    assert first["deterministic"] is True
    assert first["parallelism"] == "serial"
    assert "loss_function" not in first
    assert "loss_function_expression" not in first


def test_recovery_auditor_canonicalizes_configured_decimal_constants() -> None:
    class FakeEquations:
        rows = [{"complexity": 5, "loss": 0.0}]

        def __len__(self):
            return len(self.rows)

        @property
        def iloc(self):
            return self

        def __getitem__(self, index):
            return self.rows[index]

    class FakeEstimator:
        equations_ = FakeEquations()

        @staticmethod
        def sympy(*, index):
            assert index == 0
            return "1.7*x0 - 0.4"

    study = load_study(CONFIG_DIR)
    task = study.task("polynomial_affine_1d")
    splits = build_dataset(study, task, study.seeds[0])
    records = audit_equations(
        FakeEstimator(),
        task=task,
        splits=splits,
        recovery=study.documents["recovery.yaml"],
    )

    assert records[0]["symbolic_exact"] is True
    assert records[0]["verified_exact_recovery"] is True


def test_recovery_auditor_does_not_erase_fitted_coefficient_error() -> None:
    class FakeEquations:
        rows = [{"complexity": 7, "loss": 0.0}]

        def __len__(self):
            return len(self.rows)

        @property
        def iloc(self):
            return self

        def __getitem__(self, index):
            return self.rows[index]

    class FakeEstimator:
        equations_ = FakeEquations()

        @staticmethod
        def sympy(*, index):
            assert index == 0
            return "0.5000001*x0**2 - 1.2*x0 + 0.7"

    study = load_study(CONFIG_DIR)
    task = study.task("polynomial_quadratic_1d")
    splits = build_dataset(study, task, study.seeds[0])
    records = audit_equations(
        FakeEstimator(),
        task=task,
        splits=splits,
        recovery=study.documents["recovery.yaml"],
    )

    record = records[0]
    assert record["canonical_expression"] == "x0**2/2 - 6*x0/5 + 7/10"
    assert record["symbolic_exact"] is True
    assert record["validation_relative_rmse"] > 1.0e-8
    assert record["high_precision_maximum_error"] > 1.0e-12
    assert record["verified_exact_recovery"] is False


def test_dry_run_does_not_import_pysr_or_emit_claims(
    capsys,
    monkeypatch,
) -> None:
    monkeypatch.delitem(sys.modules, "pysr", raising=False)
    return_code = main(
        [
            "--config-dir",
            str(CONFIG_DIR),
            "dry-run",
            "--task",
            "rational_reciprocal_shift",
            "--seed",
            "1729",
            "--arm",
            "pysr_arraypull_curvsift",
        ]
    )
    output = capsys.readouterr().out

    assert return_code == 0
    assert '"result_bearing": false' in output
    assert '"claims": []' in output
    assert '"pysr_imported": false' in output
