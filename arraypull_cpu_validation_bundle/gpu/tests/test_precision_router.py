from __future__ import annotations

import dataclasses

import pytest
import torch

from arraypull.expression.mixed_ir import ProgramBatch
from arraypull.expression.native_ir import NativeExpressionIR
from arraypull.kernels.heterogeneous_stats import (
    heterogeneous_normal_equations_reference,
)
from arraypull.numerics import SafetyDecision, SafetyReason
from arraypull.runtime.diagnostics import ScoreDiagnostics
from arraypull.runtime.precision_router import (
    PrecisionRouter,
    contained_gauss_newton_lookahead,
    route_normal_equations,
)


def _ir(tokens: list[str | float]) -> NativeExpressionIR:
    return NativeExpressionIR.from_postfix(
        tokens,
        variables=("x",),
        parameters=("p0", "p1"),
    )


def test_router_recomputes_only_promoted_rows_and_preserves_fp64() -> None:
    irs = [
        _ir(["p0", "x", "mul", "p1", "add"]),
        _ir(["p0", "x", "div", "p0", "x", "mul", "div"]),
    ]
    parameters = torch.tensor(
        [[1.2, -0.3], [1.0, 0.0]],
        dtype=torch.float32,
    )
    batch = ProgramBatch.from_irs(irs, parameters, parameter_slots=2)
    X = torch.linspace(0.25, 1.0, 17, dtype=torch.float32).reshape(-1, 1)
    target = torch.zeros(17, dtype=torch.float32)
    fp32_statistics = heterogeneous_normal_equations_reference(
        batch, X, target, parameters
    )
    calls: list[tuple[int, torch.dtype]] = []

    def recording_fp64_provider(
        subset: ProgramBatch,
        subset_X: torch.Tensor,
        subset_target: torch.Tensor,
        subset_parameters: torch.Tensor,
    ):
        calls.append((subset.programs, subset_X.dtype))
        return heterogeneous_normal_equations_reference(
            subset,
            subset_X,
            subset_target,
            subset_parameters,
        )

    routed = PrecisionRouter(fp64_provider=recording_fp64_provider).route(
        batch,
        X,
        target,
        parameters,
        fp32_statistics=fp32_statistics,
    )

    assert routed.decisions == (
        SafetyDecision.SAFE_FP32,
        SafetyDecision.PROMOTE_TO_FP64,
    )
    assert calls == [(1, torch.float64)]
    assert routed.losses.dtype == torch.float64
    assert routed.gradient.dtype == torch.float64
    assert routed.normal_matrix.dtype == torch.float64
    assert routed.safe_fp32_mask.tolist() == [True, False]
    assert routed.fp64_fallback_mask.tolist() == [False, True]
    assert routed.rejected_mask.tolist() == [False, False]
    assert routed.fallback_fraction == 0.5
    assert torch.all(torch.isfinite(routed.losses))


@pytest.mark.parametrize("mismatched_component", ["loss", "diagnostic"])
def test_router_rejects_non_fp32_supplied_statistics(
    mismatched_component: str,
) -> None:
    ir = _ir(["p0", "x", "mul", "p1", "add"])
    parameters = torch.tensor([[1.2, -0.3]], dtype=torch.float32)
    batch = ProgramBatch.from_irs([ir], parameters, parameter_slots=2)
    X = torch.linspace(-1.0, 1.0, 9, dtype=torch.float32).reshape(-1, 1)
    target = torch.zeros(9, dtype=torch.float32)
    losses, gradient, normal, diagnostics = heterogeneous_normal_equations_reference(
        batch,
        X,
        target,
        parameters,
    )
    if mismatched_component == "loss":
        losses = losses.to(torch.float64)
    else:
        diagnostics = dataclasses.replace(
            diagnostics,
            invalid_fraction=diagnostics.invalid_fraction.to(torch.float64),
        )

    with pytest.raises(TypeError, match="must use torch.float32"):
        PrecisionRouter().route(
            batch,
            X,
            target,
            parameters,
            fp32_statistics=(losses, gradient, normal, diagnostics),
        )


@pytest.mark.parametrize("mismatched_component", ["loss", "diagnostic"])
def test_router_rejects_misshaped_supplied_statistics(
    mismatched_component: str,
) -> None:
    ir = _ir(["p0", "x", "mul", "p1", "add"])
    parameters = torch.tensor([[1.2, -0.3]], dtype=torch.float32)
    batch = ProgramBatch.from_irs([ir], parameters, parameter_slots=2)
    X = torch.linspace(-1.0, 1.0, 9, dtype=torch.float32).reshape(-1, 1)
    target = torch.zeros(9, dtype=torch.float32)
    losses, gradient, normal, diagnostics = heterogeneous_normal_equations_reference(
        batch,
        X,
        target,
        parameters,
    )
    if mismatched_component == "loss":
        losses = losses.repeat(2)
        message = "losses must be"
    else:
        diagnostics = dataclasses.replace(
            diagnostics,
            invalid_fraction=diagnostics.invalid_fraction.repeat(2),
        )
        message = "diagnostic fractions must be"

    with pytest.raises(ValueError, match=message):
        PrecisionRouter().route(
            batch,
            X,
            target,
            parameters,
            fp32_statistics=(losses, gradient, normal, diagnostics),
        )


def test_router_rejects_cross_device_supplied_statistics() -> None:
    ir = _ir(["p0", "x", "mul", "p1", "add"])
    parameters = torch.tensor([[1.2, -0.3]], dtype=torch.float32)
    batch = ProgramBatch.from_irs([ir], parameters, parameter_slots=2)
    X = torch.linspace(-1.0, 1.0, 9, dtype=torch.float32).reshape(-1, 1)
    target = torch.zeros(9, dtype=torch.float32)
    losses, gradient, normal, diagnostics = heterogeneous_normal_equations_reference(
        batch,
        X,
        target,
        parameters,
    )
    losses = losses.to(device="meta")

    with pytest.raises(ValueError, match="must share a device"):
        PrecisionRouter().route(
            batch,
            X,
            target,
            parameters,
            fp32_statistics=(losses, gradient, normal, diagnostics),
        )


def test_router_never_sends_an_invalid_fp32_candidate_to_fallback() -> None:
    irs = [
        _ir(["x", "log", "p0", "mul"]),
        _ir(["p0", "x", "mul"]),
    ]
    parameters = torch.tensor([[1.0, 0.0], [2.0, 0.0]], dtype=torch.float32)
    batch = ProgramBatch.from_irs(irs, parameters, parameter_slots=2)
    X = torch.tensor([[-0.25], [0.5], [1.0]], dtype=torch.float32)
    target = torch.zeros(3, dtype=torch.float32)
    calls: list[int] = []

    def forbidden_fallback(
        subset: ProgramBatch,
        subset_X: torch.Tensor,
        subset_target: torch.Tensor,
        subset_parameters: torch.Tensor,
    ):
        calls.append(subset.programs)
        return heterogeneous_normal_equations_reference(
            subset,
            subset_X,
            subset_target,
            subset_parameters,
        )

    routed = route_normal_equations(
        batch,
        X,
        target,
        parameters,
        fp64_provider=forbidden_fallback,
    )

    assert routed.decisions == (
        SafetyDecision.REJECT_WITH_REASON,
        SafetyDecision.SAFE_FP32,
    )
    assert calls == []
    assert torch.isinf(routed.losses[0])
    assert torch.all(routed.gradient[0] == 0)
    assert torch.all(routed.normal_matrix[0] == 0)
    assert routed.diagnostics.invalid_fraction[0] == 1
    assert routed.rejected_mask.tolist() == [True, False]


def test_failed_fp64_fallback_is_rejected_with_an_explicit_reason() -> None:
    ir = _ir(["p0", "x", "div", "p0", "x", "mul", "div"])
    parameters = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    batch = ProgramBatch.from_irs([ir], parameters, parameter_slots=2)
    X = torch.tensor([[0.25], [0.5], [1.0]], dtype=torch.float32)
    target = torch.zeros(3, dtype=torch.float32)

    def failed_fp64_provider(
        subset: ProgramBatch,
        subset_X: torch.Tensor,
        subset_target: torch.Tensor,
        subset_parameters: torch.Tensor,
    ):
        losses = torch.full((1,), float("inf"), dtype=torch.float64)
        gradient = torch.zeros((1, 2), dtype=torch.float64)
        normal = torch.zeros((1, 2, 2), dtype=torch.float64)
        diagnostics = ScoreDiagnostics(
            torch.ones(1, dtype=torch.float64),
            torch.zeros(1, dtype=torch.float64),
            torch.ones(1, dtype=torch.float64),
        )
        return losses, gradient, normal, diagnostics

    routed = PrecisionRouter(fp64_provider=failed_fp64_provider).route(
        batch,
        X,
        target,
        parameters,
    )

    assert routed.decisions == (SafetyDecision.REJECT_WITH_REASON,)
    assert routed.fp64_fallback_mask.tolist() == [False]
    assert routed.rejected_mask.tolist() == [True]
    assert SafetyReason.FP64_FALLBACK_FAILED in routed.assessments[0].reasons
    assert routed.fp64_attempted_mask.tolist() == [True]
    assert routed.fallback_fraction == 1.0
    assert routed.successful_fallback_fraction == 0.0


def test_float32_fallback_output_fails_closed_instead_of_being_relabelled() -> None:
    ir = _ir(["p0", "x", "div", "p0", "x", "mul", "div"])
    parameters = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    batch = ProgramBatch.from_irs([ir], parameters, parameter_slots=2)
    X = torch.tensor([[0.25], [0.5], [1.0]], dtype=torch.float32)
    target = torch.zeros(3, dtype=torch.float32)

    def mislabeled_fp32_provider(
        subset: ProgramBatch,
        subset_X: torch.Tensor,
        subset_target: torch.Tensor,
        subset_parameters: torch.Tensor,
    ):
        programs = subset.programs
        slots = subset.parameter_slots
        return (
            torch.ones(programs, dtype=torch.float32),
            torch.ones((programs, slots), dtype=torch.float32),
            torch.eye(slots, dtype=torch.float32).repeat(programs, 1, 1),
            ScoreDiagnostics(
                torch.zeros(programs, dtype=torch.float32),
                torch.zeros(programs, dtype=torch.float32),
                torch.zeros(programs, dtype=torch.float32),
            ),
        )

    routed = PrecisionRouter(fp64_provider=mislabeled_fp32_provider).route(
        batch,
        X,
        target,
        parameters,
    )

    assert routed.decisions == (SafetyDecision.REJECT_WITH_REASON,)
    assert routed.fp64_attempted_mask.tolist() == [True]
    assert routed.fp64_fallback_mask.tolist() == [False]
    assert routed.fallback_fraction == 1.0
    assert routed.successful_fallback_fraction == 0.0
    assert SafetyReason.FP64_FALLBACK_FAILED in routed.assessments[0].reasons
    assert torch.isinf(routed.losses[0])


def test_non_psd_fp64_fallback_fails_closed() -> None:
    ir = _ir(["p0", "x", "div", "p0", "x", "mul", "div"])
    parameters = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    batch = ProgramBatch.from_irs([ir], parameters, parameter_slots=2)
    X = torch.tensor([[0.25], [0.5], [1.0]], dtype=torch.float32)
    target = torch.zeros(3, dtype=torch.float32)

    def non_psd_fp64_provider(
        subset: ProgramBatch,
        subset_X: torch.Tensor,
        subset_target: torch.Tensor,
        subset_parameters: torch.Tensor,
    ):
        programs = subset.programs
        slots = subset.parameter_slots
        return (
            torch.ones(programs, dtype=torch.float64),
            torch.ones((programs, slots), dtype=torch.float64),
            -torch.eye(slots, dtype=torch.float64).repeat(programs, 1, 1),
            ScoreDiagnostics(
                torch.zeros(programs, dtype=torch.float64),
                torch.zeros(programs, dtype=torch.float64),
                torch.zeros(programs, dtype=torch.float64),
            ),
        )

    routed = PrecisionRouter(fp64_provider=non_psd_fp64_provider).route(
        batch,
        X,
        target,
        parameters,
    )

    assert routed.decisions == (SafetyDecision.REJECT_WITH_REASON,)
    assert routed.fp64_attempted_mask.tolist() == [True]
    assert routed.fp64_fallback_mask.tolist() == [False]
    assert routed.rejected_mask.tolist() == [True]
    assert SafetyReason.FP64_FALLBACK_FAILED in routed.assessments[0].reasons


def test_fp64_provider_exception_fails_closed() -> None:
    ir = _ir(["p0", "x", "div", "p0", "x", "mul", "div"])
    parameters = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    batch = ProgramBatch.from_irs([ir], parameters, parameter_slots=2)
    X = torch.tensor([[0.25], [0.5], [1.0]], dtype=torch.float32)
    target = torch.zeros(3, dtype=torch.float32)

    def raising_provider(
        subset: ProgramBatch,
        subset_X: torch.Tensor,
        subset_target: torch.Tensor,
        subset_parameters: torch.Tensor,
    ):
        raise RuntimeError("simulated FP64 service failure")

    routed = PrecisionRouter(fp64_provider=raising_provider).route(
        batch,
        X,
        target,
        parameters,
    )

    assert routed.decisions == (SafetyDecision.REJECT_WITH_REASON,)
    assert routed.rejected_mask.tolist() == [True]
    assert SafetyReason.FP64_FALLBACK_FAILED in routed.assessments[0].reasons


def test_contained_lookahead_keeps_promoted_solve_and_trial_in_fp64() -> None:
    irs = [
        _ir(["p0", "x", "div"]),
        _ir(["p0", "x", "mul", "p1", "add"]),
    ]
    parameters = torch.tensor(
        [[1.0, 0.0], [1.2, -0.3]],
        dtype=torch.float32,
    )
    batch = ProgramBatch.from_irs(irs, parameters, parameter_slots=2)
    X = torch.tensor([[5.0e-8], [0.5], [1.0]], dtype=torch.float32)
    target = torch.zeros(3, dtype=torch.float32)
    fp64_parameters_seen: list[torch.Tensor] = []

    def recording_fp64_provider(
        subset: ProgramBatch,
        subset_X: torch.Tensor,
        subset_target: torch.Tensor,
        subset_parameters: torch.Tensor,
    ):
        fp64_parameters_seen.append(subset_parameters.detach().clone())
        return heterogeneous_normal_equations_reference(
            subset,
            subset_X,
            subset_target,
            subset_parameters,
        )

    result = contained_gauss_newton_lookahead(
        batch,
        X,
        target,
        fp64_provider=recording_fp64_provider,
    )

    assert result.decisions == (
        SafetyDecision.PROMOTE_TO_FP64,
        SafetyDecision.SAFE_FP32,
    )
    assert result.initial_fp64_fallback_mask.tolist() == [True, False]
    assert result.trial_fp64_fallback_mask.tolist() == [True, False]
    assert result.rejected_mask.tolist() == [False, False]
    assert result.trial_parameters.dtype == torch.float64
    assert result.scores.dtype == torch.float64
    assert len(fp64_parameters_seen) == 2
    assert all(values.dtype == torch.float64 for values in fp64_parameters_seen)
    assert torch.equal(fp64_parameters_seen[1], result.trial_parameters[:1])
    assert not torch.equal(
        fp64_parameters_seen[1],
        fp64_parameters_seen[1].to(torch.float32).to(torch.float64),
    )


def test_contained_lookahead_assigns_infinite_score_to_rejections() -> None:
    irs = [
        _ir(["x", "log", "p0", "mul"]),
        _ir(["p0", "x", "mul"]),
    ]
    parameters = torch.tensor([[1.0, 0.0], [2.0, 0.0]], dtype=torch.float32)
    batch = ProgramBatch.from_irs(irs, parameters, parameter_slots=2)
    X = torch.tensor([[-0.25], [0.5], [1.0]], dtype=torch.float32)
    target = torch.zeros(3, dtype=torch.float32)

    result = contained_gauss_newton_lookahead(batch, X, target)

    assert result.decisions == (
        SafetyDecision.REJECT_WITH_REASON,
        SafetyDecision.SAFE_FP32,
    )
    assert result.rejected_mask.tolist() == [True, False]
    assert result.solve_ok.tolist() == [False, True]
    assert torch.isinf(result.scores[0])
    assert torch.isfinite(result.scores[1])
