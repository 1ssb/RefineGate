from __future__ import annotations

import json

import pytest
import torch

from arraypull.expression.mixed_ir import ProgramBatch
from arraypull.expression.native_ir import NativeExpressionIR, NativeNode, Opcode
from arraypull.kernels.heterogeneous_stats import (
    heterogeneous_normal_equations_reference,
)
from arraypull.numerics import (
    InstabilityDetector,
    SafetyDecision,
    SafetyPolicy,
    SafetyReason,
)
from arraypull.runtime.diagnostics import ScoreDiagnostics


def _ir(tokens: list[str | float]) -> NativeExpressionIR:
    return NativeExpressionIR.from_postfix(
        tokens,
        variables=("x",),
        parameters=("p0", "p1"),
    )


def _detect(
    irs: list[NativeExpressionIR],
    parameters: torch.Tensor,
    X: torch.Tensor,
    *,
    policy: SafetyPolicy | None = None,
):
    batch = ProgramBatch.from_irs(irs, parameters, parameter_slots=2)
    target = torch.zeros(int(X.shape[0]), dtype=torch.float32)
    statistics = heterogeneous_normal_equations_reference(batch, X, target, parameters)
    return InstabilityDetector(policy).detect(
        batch,
        X,
        target,
        parameters,
        *statistics[:3],
        statistics[3],
    )


def test_safety_decisions_are_exact_auditable_values() -> None:
    assert [decision.value for decision in SafetyDecision] == [
        "SAFE_FP32",
        "PROMOTE_TO_FP64",
        "REJECT_WITH_REASON",
    ]
    with pytest.raises(ValueError, match="dynamic_range_limit"):
        SafetyPolicy(dynamic_range_limit=0)


def test_well_scaled_full_rank_affine_candidate_is_safe_fp32() -> None:
    X = torch.linspace(-1.0, 1.0, 33, dtype=torch.float32).reshape(-1, 1)
    result = _detect(
        [_ir(["p0", "x", "mul", "p1", "add"])],
        torch.tensor([[1.2, -0.3]], dtype=torch.float32),
        X,
    )

    assessment = result.assessments[0]
    assert assessment.decision is SafetyDecision.SAFE_FP32
    assert assessment.reasons == ()
    assert assessment.metrics.effective_rank == 2
    assert assessment.metrics.active_parameters == 2


def test_assessment_metadata_uses_null_for_absent_nonfinite_metrics() -> None:
    X = torch.linspace(-1.0, 1.0, 9, dtype=torch.float32).reshape(-1, 1)
    result = _detect(
        [_ir(["p0", "x", "mul", "p1", "add"])],
        torch.tensor([[1.2, -0.3]], dtype=torch.float32),
        X,
    )

    metadata = result.assessments[0].to_metadata()

    json.dumps(metadata, allow_nan=False)
    metrics = metadata["metrics"]
    assert isinstance(metrics, dict)
    assert metrics["minimum_absolute_divisor"] is None
    assert metrics["minimum_log_argument"] is None
    assert metrics["maximum_exp_argument"] is None


def test_all_zero_intermediates_have_unit_dynamic_range() -> None:
    result = _detect(
        [_ir(["p0", "x", "mul"])],
        torch.tensor([[0.0, 0.0]], dtype=torch.float32),
        torch.zeros((3, 1), dtype=torch.float32),
    )

    assessment = result.assessments[0]
    assert assessment.metrics.dynamic_range == 1.0
    assert SafetyReason.EXTREME_DYNAMIC_RANGE not in assessment.reasons


@pytest.mark.parametrize(
    ("tokens", "parameters", "X", "reason"),
    [
        (
            ["p0", "x", "div"],
            [1.0, 0.0],
            [1.0e-8, 0.5, 1.0],
            SafetyReason.SMALL_DIVISOR,
        ),
        (
            ["x", "log", "p0", "mul"],
            [1.0, 0.0],
            [1.0e-8, 0.5, 1.0],
            SafetyReason.DANGEROUS_LOG_ARGUMENT,
        ),
        (
            ["x", "exp", "p0", "mul"],
            [1.0e-20, 0.0],
            [41.0, 41.5, 42.0],
            SafetyReason.EXPONENTIAL_OVERFLOW_RISK,
        ),
        (
            ["p0", "x", "mul", "p1", "x", "mul", "add"],
            [1.0, -1.0],
            [0.25, 0.5, 1.0],
            SafetyReason.RANK_DEFICIENT_NORMAL_MATRIX,
        ),
        (
            ["p0", "x", "div", "p0", "x", "mul", "div"],
            [1.0, 0.0],
            [0.25, 0.5, 1.0],
            SafetyReason.LARGE_DERIVATIVE_CANCELLATION,
        ),
    ],
)
def test_each_finite_instability_routes_to_fp64(
    tokens: list[str | float],
    parameters: list[float],
    X: list[float],
    reason: SafetyReason,
) -> None:
    inputs = torch.tensor(X, dtype=torch.float32).reshape(-1, 1)
    result = _detect(
        [_ir(tokens)],
        torch.tensor([parameters], dtype=torch.float32),
        inputs,
    )

    assessment = result.assessments[0]
    assert assessment.decision is SafetyDecision.PROMOTE_TO_FP64
    assert reason in assessment.reasons
    assert reason.value in (assessment.reason or "")


def test_extreme_intermediate_dynamic_range_is_detected() -> None:
    policy = SafetyPolicy(
        dynamic_range_limit=1.0e8,
        minimum_absolute_divisor=1.0e-30,
        minimum_relative_divisor=1.0e-30,
    )
    result = _detect(
        [_ir(["x", 1.0e-10, "add", "p0", "mul"])],
        torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        torch.tensor([[1.0]], dtype=torch.float32),
        policy=policy,
    )

    assessment = result.assessments[0]
    assert assessment.decision is SafetyDecision.PROMOTE_TO_FP64
    assert SafetyReason.EXTREME_DYNAMIC_RANGE in assessment.reasons
    assert assessment.metrics.dynamic_range > policy.dynamic_range_limit


def test_rounded_away_low_order_term_routes_to_fp64() -> None:
    result = _detect(
        [_ir(["p0", 1.0e8, "add", 1.0e8, "sub"])],
        torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        torch.zeros((3, 1), dtype=torch.float32),
    )

    assessment = result.assessments[0]
    assert assessment.decision is SafetyDecision.PROMOTE_TO_FP64
    assert SafetyReason.LARGE_VALUE_CANCELLATION in assessment.reasons
    assert (
        assessment.metrics.value_cancellation_ratio
        > SafetyPolicy().value_cancellation_limit
    )


def test_shared_dag_parameter_paths_enable_derivative_cancellation_trace() -> None:
    nodes = (
        NativeNode(Opcode.PARAMETER, index=0),
        NativeNode(Opcode.VARIABLE, index=0),
        NativeNode(Opcode.MUL, lhs=0, rhs=1),
        NativeNode(Opcode.CONSTANT, value=1.000001),
        NativeNode(Opcode.MUL, lhs=2, rhs=3),
        NativeNode(Opcode.SUB, lhs=2, rhs=4),
    )
    ir = NativeExpressionIR(
        nodes=nodes,
        root=5,
        variable_names=("x",),
        parameter_names=("p0", "p1"),
    )
    result = _detect(
        [ir],
        torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        torch.tensor([[1.0e8], [9.0e7]], dtype=torch.float32),
    )

    assessment = result.assessments[0]
    assert assessment.decision is SafetyDecision.PROMOTE_TO_FP64
    assert SafetyReason.LARGE_DERIVATIVE_CANCELLATION in assessment.reasons
    assert (
        assessment.metrics.derivative_cancellation_ratio
        > SafetyPolicy().derivative_cancellation_limit
    )


def test_non_psd_normal_matrix_routes_to_fp64_with_explicit_evidence() -> None:
    ir = _ir(["p0", "x", "mul", "p1", "add"])
    parameters = torch.tensor([[1.2, -0.3]], dtype=torch.float32)
    X = torch.linspace(-1.0, 1.0, 9, dtype=torch.float32).reshape(-1, 1)
    target = torch.zeros(9, dtype=torch.float32)
    batch = ProgramBatch.from_irs([ir], parameters, parameter_slots=2)
    losses, gradient, _normal, diagnostics = heterogeneous_normal_equations_reference(
        batch,
        X,
        target,
        parameters,
    )
    indefinite_normal = -torch.eye(2, dtype=torch.float32).reshape(1, 2, 2)

    result = InstabilityDetector().detect(
        batch,
        X,
        target,
        parameters,
        losses,
        gradient,
        indefinite_normal,
        diagnostics,
    )

    assessment = result.assessments[0]
    assert assessment.decision is SafetyDecision.PROMOTE_TO_FP64
    assert SafetyReason.NON_PSD_NORMAL_MATRIX in assessment.reasons
    assert assessment.metrics.minimum_normal_eigenvalue == -1.0
    assert assessment.metrics.normal_spectral_radius == 1.0


def test_parameter_perturbation_sensitivity_is_independently_configurable() -> None:
    policy = SafetyPolicy(
        dynamic_range_limit=1.0e30,
        maximum_fp32_exp_argument=80.0,
        normal_condition_limit=1.0e30,
        derivative_cancellation_limit=1.0e30,
        perturbation_sensitivity_limit=10.0,
    )
    result = _detect(
        [_ir(["p0", "x", "mul", "exp"])],
        torch.tensor([[12.0, 0.0]], dtype=torch.float32),
        torch.tensor([[1.0], [1.1]], dtype=torch.float32),
        policy=policy,
    )

    assessment = result.assessments[0]
    assert assessment.decision is SafetyDecision.PROMOTE_TO_FP64
    assert SafetyReason.PARAMETER_PERTURBATION_SENSITIVITY in assessment.reasons
    assert (
        assessment.metrics.perturbation_sensitivity
        > policy.perturbation_sensitivity_limit
    )


def test_actual_domain_failure_is_rejected_instead_of_promoted() -> None:
    result = _detect(
        [_ir(["x", "log", "p0", "mul"])],
        torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        torch.tensor([[-0.1], [0.5]], dtype=torch.float32),
    )

    assessment = result.assessments[0]
    assert assessment.decision is SafetyDecision.REJECT_WITH_REASON
    assert SafetyReason.DOMAIN_VIOLATION in assessment.reasons
    assert assessment.metrics.trace_domain_valid is False


def test_nonfinite_diagnostic_fraction_fails_closed() -> None:
    ir = _ir(["p0", "x", "mul", "p1", "add"])
    parameters = torch.tensor([[1.2, -0.3]], dtype=torch.float32)
    X = torch.linspace(-1.0, 1.0, 9, dtype=torch.float32).reshape(-1, 1)
    target = torch.zeros(9, dtype=torch.float32)
    batch = ProgramBatch.from_irs([ir], parameters, parameter_slots=2)
    losses, gradient, normal, diagnostics = heterogeneous_normal_equations_reference(
        batch,
        X,
        target,
        parameters,
    )
    diagnostics = ScoreDiagnostics(
        torch.full_like(diagnostics.invalid_fraction, float("nan")),
        diagnostics.domain_violation_fraction,
        diagnostics.overflow_fraction,
    )

    result = InstabilityDetector().detect(
        batch,
        X,
        target,
        parameters,
        losses,
        gradient,
        normal,
        diagnostics,
    )

    assessment = result.assessments[0]
    assert assessment.decision is SafetyDecision.REJECT_WITH_REASON
    assert SafetyReason.NONFINITE_STATISTICS in assessment.reasons


def test_zero_variable_program_is_supported() -> None:
    ir = NativeExpressionIR.from_postfix(
        ["p0"],
        variables=(),
        parameters=("p0", "p1"),
    )
    parameters = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    X = torch.empty((5, 0), dtype=torch.float32)

    result = _detect([ir], parameters, X)

    assessment = result.assessments[0]
    assert assessment.decision is SafetyDecision.SAFE_FP32
    assert assessment.metrics.trace_finite is True
