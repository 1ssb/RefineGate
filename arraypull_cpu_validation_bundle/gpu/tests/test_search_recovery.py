from __future__ import annotations

import pytest
import torch

import arraypull as ap
from arraypull.search import (
    RecoveryEvaluationError,
    parameterized_symbolic_equivalence,
    verify_exact_recovery,
)


def _ir(
    tokens: list[str | float],
    *,
    parameters: tuple[str, ...] = ("p0", "p1", "p2"),
) -> ap.NativeExpressionIR:
    return ap.NativeExpressionIR.from_postfix(
        tokens,
        variables=("x",),
        parameters=parameters,
    )


def test_symbolic_equivalence_allows_active_parameter_permutation() -> None:
    target = _ir(
        ["a", "x", "mul", "b", "add"],
        parameters=("a", "b", "target_unused"),
    )
    candidate = _ir(
        ["x", "slope", "mul", "bias", "add", 0.0, "add"],
        parameters=("candidate_unused", "slope", "bias"),
    )

    result = parameterized_symbolic_equivalence(candidate, target)

    assert result.equivalent
    assert result.parameter_mapping == {1: 0, 2: 1}
    assert result.parameter_name_mapping == {"slope": "a", "bias": "b"}
    assert result.active_candidate_parameters == (1, 2)
    assert result.active_target_parameters == (0, 1)
    assert result.simplified_difference == "0"
    assert result.permutations_tested >= 1


def test_symbolic_equivalence_rejects_non_bijective_active_slots() -> None:
    target = _ir(["p0", "x", "mul", "p1", "add"])
    candidate = _ir(["p0", "x", "mul", "p0", "add"])

    result = parameterized_symbolic_equivalence(candidate, target)

    assert not result.equivalent
    assert result.parameter_mapping == {}
    assert result.reason == "active_parameter_count_mismatch"
    assert result.permutations_tested == 0


def test_exact_recovery_reports_symbolic_and_high_precision_evidence() -> None:
    target = _ir(
        ["a", "x", "mul", "b", "add"],
        parameters=("a", "b", "target_unused"),
    )
    candidate = _ir(
        ["bias", "slope", "x", "mul", "add"],
        parameters=("candidate_unused", "slope", "bias"),
    )
    heldout = torch.tensor(
        [[-0.75], [-0.125], [0.0], [0.625]],
        dtype=torch.float64,
    )
    extrapolation = torch.tensor(
        [[-12.0], [8.5], [25.0]],
        dtype=torch.float64,
    )

    result = verify_exact_recovery(
        candidate,
        target,
        candidate_parameters=[123.0, 2.0, 0.5],
        target_parameters=[2.0, 0.5, -456.0],
        heldout_inputs=heldout,
        extrapolation_inputs=extrapolation,
        absolute_tolerance=1e-30,
        relative_tolerance=1e-30,
        precision_digits=80,
    )

    assert result.exact_recovery
    assert result.symbolic_evidence.equivalent
    assert result.parameter_mapping == {1: 0, 2: 1}
    assert result.heldout_samples == 4
    assert result.extrapolation_samples == 3
    assert result.heldout_max_absolute_error == 0.0
    assert result.heldout_max_relative_error == 0.0
    assert result.extrapolation_max_absolute_error == 0.0
    assert result.extrapolation_max_relative_error == 0.0
    assert result.heldout_within_tolerance
    assert result.extrapolation_within_tolerance


def test_extrapolation_failure_blocks_exact_recovery() -> None:
    target = _ir(["p0", "x", "mul", "p1", "add"])
    candidate = _ir(["p0", "x", "mul", "p1", "add"])

    result = verify_exact_recovery(
        candidate,
        target,
        candidate_parameters=[2.001, 0.5, 0.0],
        target_parameters=[2.0, 0.5, 0.0],
        heldout_inputs=[[0.0]],
        extrapolation_inputs=[[10.0], [20.0]],
        absolute_tolerance=1e-6,
        relative_tolerance=1e-6,
        precision_digits=70,
    )

    assert result.symbolic_evidence.equivalent
    assert result.heldout_within_tolerance
    assert not result.extrapolation_within_tolerance
    assert result.extrapolation_max_absolute_error == pytest.approx(0.02)
    assert not result.exact_recovery


def test_strict_domain_violation_raises_visible_recovery_error() -> None:
    expression = _ir(["x", "log"])

    with pytest.raises(
        RecoveryEvaluationError,
        match=r"heldout candidate row 0.*strict log domain violation",
    ):
        verify_exact_recovery(
            expression,
            expression,
            candidate_parameters=[0.0, 0.0, 0.0],
            target_parameters=[0.0, 0.0, 0.0],
            heldout_inputs=[[-1.0]],
            extrapolation_inputs=[[2.0]],
            absolute_tolerance=1e-12,
            relative_tolerance=1e-12,
        )


def test_nonfinite_input_raises_visible_recovery_error() -> None:
    expression = _ir(["x"])

    with pytest.raises(
        RecoveryEvaluationError,
        match=r"heldout_inputs\[0, 0\] is nonfinite",
    ):
        verify_exact_recovery(
            expression,
            expression,
            candidate_parameters=[0.0, 0.0, 0.0],
            target_parameters=[0.0, 0.0, 0.0],
            heldout_inputs=[[float("nan")]],
            extrapolation_inputs=[[2.0]],
            absolute_tolerance=1e-12,
            relative_tolerance=1e-12,
        )
