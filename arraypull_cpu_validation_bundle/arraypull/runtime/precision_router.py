"""Route scientific sufficient statistics between FP32, FP64, and rejection."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import torch

from arraypull.expression.mixed_ir import ProgramBatch
from arraypull.kernels.heterogeneous_stats import (
    heterogeneous_normal_equations,
    heterogeneous_normal_equations_reference,
)
from arraypull.numerics.instability_detector import (
    CandidateAssessment,
    InstabilityDetector,
)
from arraypull.numerics.safety_policy import SafetyDecision, SafetyPolicy, SafetyReason
from arraypull.runtime.diagnostics import ScoreDiagnostics


Statistics = tuple[torch.Tensor, torch.Tensor, torch.Tensor, ScoreDiagnostics]
StatisticsProvider = Callable[
    [ProgramBatch, torch.Tensor, torch.Tensor, torch.Tensor],
    Statistics,
]


@dataclasses.dataclass(frozen=True)
class RoutedStatistics:
    """Contained sufficient statistics and their auditable routing decisions."""

    losses: torch.Tensor
    gradient: torch.Tensor
    normal_matrix: torch.Tensor
    diagnostics: ScoreDiagnostics
    assessments: tuple[CandidateAssessment, ...]
    safe_fp32_mask: torch.Tensor
    fp64_attempted_mask: torch.Tensor
    fp64_fallback_mask: torch.Tensor
    rejected_mask: torch.Tensor

    @property
    def decisions(self) -> tuple[SafetyDecision, ...]:
        return tuple(item.decision for item in self.assessments)

    @property
    def fallback_fraction(self) -> float:
        """Return the fraction routed to FP64, whether fallback succeeded or not."""

        return float(torch.mean(self.fp64_attempted_mask.to(torch.float64)))

    @property
    def successful_fallback_fraction(self) -> float:
        return float(torch.mean(self.fp64_fallback_mask.to(torch.float64)))

    @property
    def rejection_fraction(self) -> float:
        return float(torch.mean(self.rejected_mask.to(torch.float64)))

    def to_metadata(self) -> dict[str, object]:
        return {
            "decisions": [decision.value for decision in self.decisions],
            "assessments": [item.to_metadata() for item in self.assessments],
            "safe_fp32": int(torch.sum(self.safe_fp32_mask)),
            "fp64_fallback": int(torch.sum(self.fp64_attempted_mask)),
            "successful_fp64_fallback": int(torch.sum(self.fp64_fallback_mask)),
            "rejected": int(torch.sum(self.rejected_mask)),
            "fallback_fraction": self.fallback_fraction,
            "successful_fallback_fraction": self.successful_fallback_fraction,
            "rejection_fraction": self.rejection_fraction,
        }


@dataclasses.dataclass(frozen=True)
class ContainedLookaheadResult:
    """One GN trial whose initial and trial statistics are precision-contained."""

    scores: torch.Tensor
    initial_loss: torch.Tensor
    trial_loss: torch.Tensor
    initial_parameters: torch.Tensor
    trial_parameters: torch.Tensor
    gradient: torch.Tensor
    normal_matrix: torch.Tensor
    step: torch.Tensor
    predicted_reduction: torch.Tensor
    actual_reduction: torch.Tensor
    gain_ratio: torch.Tensor
    solve_ok: torch.Tensor
    diagnostics: ScoreDiagnostics
    trial_diagnostics: ScoreDiagnostics
    initial_routing: RoutedStatistics
    assessments: tuple[CandidateAssessment, ...]
    initial_fp64_attempted_mask: torch.Tensor
    trial_fp64_attempted_mask: torch.Tensor
    initial_fp64_fallback_mask: torch.Tensor
    trial_fp64_fallback_mask: torch.Tensor
    rejected_mask: torch.Tensor
    engine: str = "precision_contained"

    @property
    def decisions(self) -> tuple[SafetyDecision, ...]:
        return tuple(item.decision for item in self.assessments)

    @property
    def fp64_mask(self) -> torch.Tensor:
        """Successful FP64 fallbacks at either containment point."""

        return self.initial_fp64_fallback_mask | self.trial_fp64_fallback_mask

    @property
    def fp64_attempted_mask(self) -> torch.Tensor:
        """FP64 attempts at either containment point, including failures."""

        return self.initial_fp64_attempted_mask | self.trial_fp64_attempted_mask

    def to_metadata(self) -> dict[str, object]:
        return {
            "engine": self.engine,
            "decisions": [decision.value for decision in self.decisions],
            "assessments": [item.to_metadata() for item in self.assessments],
            "initial_fp64_attempted": int(torch.sum(self.initial_fp64_attempted_mask)),
            "trial_fp64_attempted": int(torch.sum(self.trial_fp64_attempted_mask)),
            "initial_fp64_fallback": int(torch.sum(self.initial_fp64_fallback_mask)),
            "trial_fp64_fallback": int(torch.sum(self.trial_fp64_fallback_mask)),
            "rejected": int(torch.sum(self.rejected_mask)),
        }


def _subset_batch(
    batch: ProgramBatch,
    indices: torch.Tensor,
    parameters: torch.Tensor,
    *,
    dtype: torch.dtype,
) -> ProgramBatch:
    rows = [int(value) for value in indices.detach().cpu().tolist()]
    return dataclasses.replace(
        batch,
        opcodes=batch.opcodes.index_select(0, indices),
        operands=batch.operands.index_select(0, indices),
        constants=batch.constants.index_select(0, indices).to(dtype=dtype),
        lengths=batch.lengths.index_select(0, indices),
        parameters=parameters.index_select(0, indices).to(dtype=dtype),
        active_parameter_mask=batch.active_parameter_mask.index_select(0, indices),
        complexities=batch.complexities.index_select(0, indices).to(dtype=dtype),
        signatures=tuple(batch.signatures[index] for index in rows),
        irs=tuple(batch.irs[index] for index in rows),
    )


def _default_fp32_provider(
    batch: ProgramBatch,
    X: torch.Tensor,
    target: torch.Tensor,
    parameters: torch.Tensor,
) -> Statistics:
    if X.is_cuda:
        return heterogeneous_normal_equations(batch, X, target, parameters)
    return heterogeneous_normal_equations_reference(batch, X, target, parameters)


def _failed_fallback_assessment(
    assessment: CandidateAssessment,
) -> CandidateAssessment:
    reasons = tuple(
        dict.fromkeys((*assessment.reasons, SafetyReason.FP64_FALLBACK_FAILED))
    )
    return dataclasses.replace(
        assessment,
        decision=SafetyDecision.REJECT_WITH_REASON,
        reasons=reasons,
    )


def _rejected_assessment(
    assessment: CandidateAssessment,
    reason: SafetyReason,
) -> CandidateAssessment:
    reasons = tuple(dict.fromkeys((*assessment.reasons, reason)))
    return dataclasses.replace(
        assessment,
        decision=SafetyDecision.REJECT_WITH_REASON,
        reasons=reasons,
    )


def _validate_fallback(
    fallback: Statistics,
    *,
    programs: int,
    parameter_slots: int,
    device: torch.device,
) -> Statistics:
    losses, gradient, normal, diagnostics = fallback
    if tuple(losses.shape) != (programs,):
        raise ValueError("FP64 fallback losses must be [programs]")
    if tuple(gradient.shape) != (programs, parameter_slots):
        raise ValueError("FP64 fallback gradient must be [programs, slots]")
    if tuple(normal.shape) != (programs, parameter_slots, parameter_slots):
        raise ValueError("FP64 fallback normal matrix must be [programs, slots, slots]")
    diagnostic_tensors = (
        diagnostics.invalid_fraction,
        diagnostics.domain_violation_fraction,
        diagnostics.overflow_fraction,
    )
    if any(tuple(tensor.shape) != (programs,) for tensor in diagnostic_tensors):
        raise ValueError("FP64 fallback diagnostics must be [programs]")
    fallback_tensors = (losses, gradient, normal, *diagnostic_tensors)
    if any(tensor.dtype != torch.float64 for tensor in fallback_tensors):
        raise TypeError("FP64 fallback tensors must use torch.float64")
    return (
        losses.to(device=device),
        gradient.to(device=device),
        normal.to(device=device),
        ScoreDiagnostics(
            diagnostics.invalid_fraction.to(device=device),
            diagnostics.domain_violation_fraction.to(device=device),
            diagnostics.overflow_fraction.to(device=device),
        ),
    )


def _normal_psd_mask(
    normal: torch.Tensor,
    *,
    relative_tolerance: float,
) -> torch.Tensor:
    """Return rows whose symmetrized normal matrix is PSD within tolerance."""

    symmetric = 0.5 * (normal + normal.transpose(-1, -2))
    try:
        eigenvalues = torch.linalg.eigvalsh(symmetric)
    except RuntimeError:
        return torch.zeros(
            int(normal.shape[0]),
            device=normal.device,
            dtype=torch.bool,
        )
    spectral_radius = torch.max(torch.abs(eigenvalues), dim=1).values
    minimum = torch.min(eigenvalues, dim=1).values
    return torch.all(torch.isfinite(eigenvalues), dim=1) & minimum.ge(
        -float(relative_tolerance) * spectral_radius
    )


class PrecisionRouter:
    """Apply deterministic detection and selective FP64 reference fallback."""

    def __init__(
        self,
        policy: SafetyPolicy | None = None,
        *,
        fp64_provider: StatisticsProvider = heterogeneous_normal_equations_reference,
    ) -> None:
        self.policy = SafetyPolicy() if policy is None else policy
        self.detector = InstabilityDetector(self.policy)
        self.fp64_provider = fp64_provider

    def route(
        self,
        batch: ProgramBatch,
        X: torch.Tensor,
        target: torch.Tensor,
        parameters: torch.Tensor | None = None,
        *,
        fp32_statistics: Statistics | None = None,
        fp32_provider: StatisticsProvider | None = None,
    ) -> RoutedStatistics:
        """Return only accepted FP32 rows, successful FP64 rows, or rejections.

        The returned floating tensors use FP64 so promoted rows are never
        silently narrowed when merged with accepted FP32 rows.  Accepted FP32
        values are merely represented in FP64; they are not recomputed.
        Rejected candidates receive infinite loss and zero derivatives.
        """

        params = batch.parameters if parameters is None else parameters
        if X.dtype != torch.float32 or target.dtype != torch.float32:
            raise TypeError("PrecisionRouter expects FP32 X and target")
        if params.dtype != torch.float32:
            raise TypeError("PrecisionRouter expects FP32 parameters")
        if fp32_statistics is None:
            provider = (
                _default_fp32_provider if fp32_provider is None else fp32_provider
            )
            fp32_statistics = provider(batch, X, target, params)
        elif fp32_provider is not None:
            raise ValueError("pass either fp32_statistics or fp32_provider, not both")

        losses32, gradient32, normal32, diagnostics32 = fp32_statistics
        detection = self.detector.detect(
            batch,
            X,
            target,
            params,
            losses32,
            gradient32,
            normal32,
            diagnostics32,
        )
        device = losses32.device
        safe_mask = detection.safe_fp32_mask.to(device)
        promote_mask = detection.promote_to_fp64_mask.to(device)
        rejected_mask = detection.rejected_mask.to(device)

        losses = losses32.to(torch.float64)
        gradient = gradient32.to(torch.float64)
        normal = normal32.to(torch.float64)
        invalid = diagnostics32.invalid_fraction.to(torch.float64)
        domain = diagnostics32.domain_violation_fraction.to(torch.float64)
        overflow = diagnostics32.overflow_fraction.to(torch.float64)
        assessments = list(detection.assessments)

        promoted_indices = torch.nonzero(promote_mask, as_tuple=False).reshape(-1)
        successful_fallback = torch.zeros_like(promote_mask)
        if promoted_indices.numel():
            subset = _subset_batch(
                batch,
                promoted_indices,
                params,
                dtype=torch.float64,
            )
            try:
                raw_fallback = self.fp64_provider(
                    subset,
                    X.to(torch.float64),
                    target.to(torch.float64),
                    subset.parameters,
                )
                fallback = _validate_fallback(
                    raw_fallback,
                    programs=subset.programs,
                    parameter_slots=subset.parameter_slots,
                    device=device,
                )
            except Exception:
                fallback = (
                    torch.full(
                        (subset.programs,),
                        float("inf"),
                        device=device,
                        dtype=torch.float64,
                    ),
                    torch.zeros(
                        (subset.programs, subset.parameter_slots),
                        device=device,
                        dtype=torch.float64,
                    ),
                    torch.zeros(
                        (
                            subset.programs,
                            subset.parameter_slots,
                            subset.parameter_slots,
                        ),
                        device=device,
                        dtype=torch.float64,
                    ),
                    ScoreDiagnostics(
                        torch.ones(
                            subset.programs,
                            device=device,
                            dtype=torch.float64,
                        ),
                        torch.zeros(
                            subset.programs,
                            device=device,
                            dtype=torch.float64,
                        ),
                        torch.ones(
                            subset.programs,
                            device=device,
                            dtype=torch.float64,
                        ),
                    ),
                )
            (
                fallback_loss,
                fallback_gradient,
                fallback_normal,
                fallback_diagnostics,
            ) = fallback
            fallback_valid = (
                torch.isfinite(fallback_loss)
                & torch.all(torch.isfinite(fallback_gradient), dim=1)
                & torch.all(torch.isfinite(fallback_normal), dim=(1, 2))
                & fallback_diagnostics.invalid_fraction.eq(0)
                & fallback_diagnostics.domain_violation_fraction.eq(0)
                & fallback_diagnostics.overflow_fraction.eq(0)
                & _normal_psd_mask(
                    fallback_normal,
                    relative_tolerance=self.policy.normal_psd_relative_tolerance,
                )
            )

            valid_indices = promoted_indices[fallback_valid]
            if valid_indices.numel():
                valid_local = torch.nonzero(fallback_valid, as_tuple=False).reshape(-1)
                losses[valid_indices] = fallback_loss.index_select(0, valid_local)
                gradient[valid_indices] = fallback_gradient.index_select(0, valid_local)
                normal[valid_indices] = fallback_normal.index_select(0, valid_local)
                invalid[valid_indices] = (
                    fallback_diagnostics.invalid_fraction.index_select(0, valid_local)
                )
                domain[valid_indices] = (
                    fallback_diagnostics.domain_violation_fraction.index_select(
                        0, valid_local
                    )
                )
                overflow[valid_indices] = (
                    fallback_diagnostics.overflow_fraction.index_select(0, valid_local)
                )
                successful_fallback[valid_indices] = True

            failed_local = torch.nonzero(~fallback_valid, as_tuple=False).reshape(-1)
            for local_index in failed_local.detach().cpu().tolist():
                global_index = int(promoted_indices[local_index].detach().cpu())
                assessments[global_index] = _failed_fallback_assessment(
                    assessments[global_index]
                )
                rejected_mask[global_index] = True

        rejected_mask = rejected_mask | (promote_mask & ~successful_fallback)
        losses = torch.where(
            rejected_mask,
            torch.full_like(losses, float("inf")),
            losses,
        )
        gradient = torch.where(
            rejected_mask[:, None],
            torch.zeros_like(gradient),
            gradient,
        )
        normal = torch.where(
            rejected_mask[:, None, None],
            torch.zeros_like(normal),
            normal,
        )
        invalid = torch.where(
            rejected_mask,
            torch.ones_like(invalid),
            invalid,
        )
        return RoutedStatistics(
            losses=losses,
            gradient=gradient,
            normal_matrix=normal,
            diagnostics=ScoreDiagnostics(invalid, domain, overflow),
            assessments=tuple(assessments),
            safe_fp32_mask=safe_mask,
            fp64_attempted_mask=promote_mask,
            fp64_fallback_mask=successful_fallback,
            rejected_mask=rejected_mask,
        )

    def gauss_newton_lookahead(
        self,
        batch: ProgramBatch,
        X: torch.Tensor,
        target: torch.Tensor,
        parameters: torch.Tensor | None = None,
        *,
        fp32_provider: StatisticsProvider | None = None,
        damping: float = 1.0e-3,
        diagonal_scaling: bool = True,
        scale_floor: float = 1.0e-8,
        max_step_norm: float = 10.0,
        max_abs_parameter: float = 1.0e4,
        complexity_weight: float = 0.0,
    ) -> ContainedLookaheadResult:
        """Run the public contained-lookahead implementation with this policy."""

        return _contained_gauss_newton_lookahead(
            self,
            batch,
            X,
            target,
            parameters,
            fp32_provider=fp32_provider,
            damping=damping,
            diagonal_scaling=diagonal_scaling,
            scale_floor=scale_floor,
            max_step_norm=max_step_norm,
            max_abs_parameter=max_abs_parameter,
            complexity_weight=complexity_weight,
        )


def _solve_lane(
    normal: torch.Tensor,
    gradient: torch.Tensor,
    *,
    damping: float,
    diagonal_scaling: bool,
    scale_floor: float,
    max_step_norm: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    symmetric = 0.5 * (normal + normal.transpose(-1, -2))
    if diagonal_scaling:
        diagonal = torch.clamp(
            torch.abs(torch.diagonal(symmetric, dim1=-2, dim2=-1)),
            min=float(scale_floor),
        )
    else:
        diagonal = torch.ones_like(gradient)
    system = symmetric + float(damping) * torch.diag_embed(diagonal)
    try:
        solution, info = torch.linalg.solve_ex(system, -gradient.unsqueeze(-1))
        step = solution.squeeze(-1)
        solve_ok = info.eq(0) & torch.all(torch.isfinite(step), dim=1)
    except RuntimeError:
        step = torch.zeros_like(gradient)
        solve_ok = torch.zeros(
            int(gradient.shape[0]),
            device=gradient.device,
            dtype=torch.bool,
        )
    step = torch.where(solve_ok[:, None], step, torch.zeros_like(step))
    if max_step_norm > 0:
        norm = torch.linalg.vector_norm(step, dim=1)
        multiplier = torch.clamp(
            float(max_step_norm) / (norm + torch.finfo(step.dtype).eps),
            max=1.0,
        )
        step = step * multiplier[:, None]
    return step, solve_ok


def _contained_gauss_newton_lookahead(
    router: PrecisionRouter,
    batch: ProgramBatch,
    X: torch.Tensor,
    target: torch.Tensor,
    parameters: torch.Tensor | None,
    *,
    fp32_provider: StatisticsProvider | None,
    damping: float,
    diagonal_scaling: bool,
    scale_floor: float,
    max_step_norm: float,
    max_abs_parameter: float,
    complexity_weight: float,
) -> ContainedLookaheadResult:
    if damping <= 0:
        raise ValueError("damping must be positive")
    if scale_floor <= 0:
        raise ValueError("scale_floor must be positive")
    if max_abs_parameter <= 0:
        raise ValueError("max_abs_parameter must be positive")
    params32 = batch.parameters if parameters is None else parameters
    initial = router.route(
        batch,
        X,
        target,
        params32,
        fp32_provider=fp32_provider,
    )
    device = params32.device
    safe_indices = torch.nonzero(
        initial.safe_fp32_mask & ~initial.rejected_mask,
        as_tuple=False,
    ).reshape(-1)
    fp64_indices = torch.nonzero(
        initial.fp64_fallback_mask & ~initial.rejected_mask,
        as_tuple=False,
    ).reshape(-1)

    step = torch.zeros_like(params32, dtype=torch.float64)
    solve_ok = torch.zeros(batch.programs, device=device, dtype=torch.bool)
    trial_parameters = params32.to(torch.float64)
    if safe_indices.numel():
        safe_step, safe_ok = _solve_lane(
            initial.normal_matrix.index_select(0, safe_indices).to(torch.float32),
            initial.gradient.index_select(0, safe_indices).to(torch.float32),
            damping=damping,
            diagonal_scaling=diagonal_scaling,
            scale_floor=scale_floor,
            max_step_norm=max_step_norm,
        )
        safe_trial32 = torch.clamp(
            params32.index_select(0, safe_indices) + safe_step,
            -float(max_abs_parameter),
            float(max_abs_parameter),
        )
        step[safe_indices] = safe_step.to(torch.float64)
        trial_parameters[safe_indices] = safe_trial32.to(torch.float64)
        solve_ok[safe_indices] = safe_ok
    if fp64_indices.numel():
        fp64_step, fp64_ok = _solve_lane(
            initial.normal_matrix.index_select(0, fp64_indices),
            initial.gradient.index_select(0, fp64_indices),
            damping=damping,
            diagonal_scaling=diagonal_scaling,
            scale_floor=scale_floor,
            max_step_norm=max_step_norm,
        )
        fp64_trial = torch.clamp(
            params32.index_select(0, fp64_indices).to(torch.float64) + fp64_step,
            -float(max_abs_parameter),
            float(max_abs_parameter),
        )
        step[fp64_indices] = fp64_step
        trial_parameters[fp64_indices] = fp64_trial
        solve_ok[fp64_indices] = fp64_ok

    trial_loss = torch.full(
        (batch.programs,), float("inf"), device=device, dtype=torch.float64
    )
    trial_invalid = torch.ones_like(trial_loss)
    trial_domain = torch.zeros_like(trial_loss)
    trial_overflow = torch.zeros_like(trial_loss)
    assessments = list(initial.assessments)
    trial_fp64_attempted_mask = torch.zeros(
        batch.programs,
        device=device,
        dtype=torch.bool,
    )
    trial_fp64_mask = torch.zeros(batch.programs, device=device, dtype=torch.bool)
    rejected_mask = initial.rejected_mask.clone()

    safe_trial_indices = safe_indices[solve_ok.index_select(0, safe_indices)]
    if safe_trial_indices.numel():
        safe_subset = _subset_batch(
            batch,
            safe_trial_indices,
            trial_parameters.to(torch.float32),
            dtype=torch.float32,
        )
        safe_trial_routing = router.route(
            safe_subset,
            X,
            target,
            safe_subset.parameters,
            fp32_provider=fp32_provider,
        )
        trial_loss[safe_trial_indices] = safe_trial_routing.losses
        trial_invalid[safe_trial_indices] = (
            safe_trial_routing.diagnostics.invalid_fraction
        )
        trial_domain[safe_trial_indices] = (
            safe_trial_routing.diagnostics.domain_violation_fraction
        )
        trial_overflow[safe_trial_indices] = (
            safe_trial_routing.diagnostics.overflow_fraction
        )
        trial_fp64_attempted_mask[safe_trial_indices] = (
            safe_trial_routing.fp64_attempted_mask
        )
        trial_fp64_mask[safe_trial_indices] = safe_trial_routing.fp64_fallback_mask
        rejected_mask[safe_trial_indices] = safe_trial_routing.rejected_mask
        for local_index, global_index in enumerate(
            safe_trial_indices.detach().cpu().tolist()
        ):
            assessments[global_index] = safe_trial_routing.assessments[local_index]

    fp64_trial_indices = fp64_indices[solve_ok.index_select(0, fp64_indices)]
    if fp64_trial_indices.numel():
        trial_fp64_attempted_mask[fp64_trial_indices] = True
        fp64_subset = _subset_batch(
            batch,
            fp64_trial_indices,
            trial_parameters,
            dtype=torch.float64,
        )
        try:
            fp64_trial = _validate_fallback(
                router.fp64_provider(
                    fp64_subset,
                    X.to(torch.float64),
                    target.to(torch.float64),
                    fp64_subset.parameters,
                ),
                programs=fp64_subset.programs,
                parameter_slots=fp64_subset.parameter_slots,
                device=device,
            )
        except Exception:
            fp64_trial = (
                torch.full(
                    (fp64_subset.programs,),
                    float("inf"),
                    device=device,
                    dtype=torch.float64,
                ),
                torch.zeros_like(fp64_subset.parameters),
                torch.zeros(
                    (
                        fp64_subset.programs,
                        fp64_subset.parameter_slots,
                        fp64_subset.parameter_slots,
                    ),
                    device=device,
                    dtype=torch.float64,
                ),
                ScoreDiagnostics(
                    torch.ones(
                        fp64_subset.programs,
                        device=device,
                        dtype=torch.float64,
                    ),
                    torch.zeros(
                        fp64_subset.programs,
                        device=device,
                        dtype=torch.float64,
                    ),
                    torch.ones(
                        fp64_subset.programs,
                        device=device,
                        dtype=torch.float64,
                    ),
                ),
            )
        fp64_loss, fp64_gradient, fp64_normal, fp64_diagnostics = fp64_trial
        fp64_valid = (
            torch.isfinite(fp64_loss)
            & torch.all(torch.isfinite(fp64_gradient), dim=1)
            & torch.all(torch.isfinite(fp64_normal), dim=(1, 2))
            & fp64_diagnostics.invalid_fraction.eq(0)
            & fp64_diagnostics.domain_violation_fraction.eq(0)
            & fp64_diagnostics.overflow_fraction.eq(0)
            & _normal_psd_mask(
                fp64_normal,
                relative_tolerance=router.policy.normal_psd_relative_tolerance,
            )
        )
        trial_loss[fp64_trial_indices] = fp64_loss
        trial_invalid[fp64_trial_indices] = fp64_diagnostics.invalid_fraction
        trial_domain[fp64_trial_indices] = fp64_diagnostics.domain_violation_fraction
        trial_overflow[fp64_trial_indices] = fp64_diagnostics.overflow_fraction
        trial_fp64_mask[fp64_trial_indices] = fp64_valid
        failed_global = fp64_trial_indices[~fp64_valid]
        rejected_mask[failed_global] = True
        for global_index in failed_global.detach().cpu().tolist():
            assessments[global_index] = _failed_fallback_assessment(
                assessments[global_index]
            )

    solve_failed = (
        (initial.safe_fp32_mask | initial.fp64_fallback_mask)
        & ~initial.rejected_mask
        & ~solve_ok
    )
    rejected_mask |= solve_failed
    for global_index in (
        torch.nonzero(solve_failed, as_tuple=False).reshape(-1).detach().cpu().tolist()
    ):
        assessments[global_index] = _rejected_assessment(
            assessments[global_index],
            SafetyReason.LINEAR_SOLVE_FAILED,
        )

    trial_loss = torch.where(
        rejected_mask,
        torch.full_like(trial_loss, float("inf")),
        trial_loss,
    )
    trial_invalid = torch.where(
        rejected_mask,
        torch.ones_like(trial_invalid),
        trial_invalid,
    )
    symmetric = 0.5 * (initial.normal_matrix + initial.normal_matrix.transpose(-1, -2))
    predicted_reduction = -(
        torch.sum(initial.gradient * step, dim=1)
        + 0.5 * torch.einsum("pi,pij,pj->p", step, symmetric, step)
    )
    finite_reduction = torch.isfinite(initial.losses) & torch.isfinite(trial_loss)
    actual_reduction = torch.where(
        finite_reduction,
        initial.losses - trial_loss,
        torch.full_like(trial_loss, float("-inf")),
    )
    gain_ratio = torch.where(
        (predicted_reduction > 0) & torch.isfinite(actual_reduction),
        actual_reduction / predicted_reduction,
        torch.full_like(predicted_reduction, float("-inf")),
    )
    scores = trial_loss + float(complexity_weight) * batch.complexities.to(
        device=device,
        dtype=torch.float64,
    )
    return ContainedLookaheadResult(
        scores=scores,
        initial_loss=initial.losses,
        trial_loss=trial_loss,
        initial_parameters=params32.to(torch.float64),
        trial_parameters=trial_parameters,
        gradient=initial.gradient,
        normal_matrix=initial.normal_matrix,
        step=step,
        predicted_reduction=predicted_reduction,
        actual_reduction=actual_reduction,
        gain_ratio=gain_ratio,
        solve_ok=solve_ok,
        diagnostics=initial.diagnostics,
        trial_diagnostics=ScoreDiagnostics(
            trial_invalid,
            trial_domain,
            trial_overflow,
        ),
        initial_routing=initial,
        assessments=tuple(assessments),
        initial_fp64_attempted_mask=initial.fp64_attempted_mask,
        trial_fp64_attempted_mask=trial_fp64_attempted_mask,
        initial_fp64_fallback_mask=initial.fp64_fallback_mask,
        trial_fp64_fallback_mask=trial_fp64_mask,
        rejected_mask=rejected_mask,
    )


def route_normal_equations(
    batch: ProgramBatch,
    X: torch.Tensor,
    target: torch.Tensor,
    parameters: torch.Tensor | None = None,
    *,
    policy: SafetyPolicy | None = None,
    fp32_statistics: Statistics | None = None,
    fp32_provider: StatisticsProvider | None = None,
    fp64_provider: StatisticsProvider = heterogeneous_normal_equations_reference,
) -> RoutedStatistics:
    """Functional precision-routing entry point for existing scorer APIs."""

    return PrecisionRouter(policy, fp64_provider=fp64_provider).route(
        batch,
        X,
        target,
        parameters,
        fp32_statistics=fp32_statistics,
        fp32_provider=fp32_provider,
    )


def contained_gauss_newton_lookahead(
    batch: ProgramBatch,
    X: torch.Tensor,
    target: torch.Tensor,
    parameters: torch.Tensor | None = None,
    *,
    policy: SafetyPolicy | None = None,
    fp32_provider: StatisticsProvider | None = None,
    fp64_provider: StatisticsProvider = heterogeneous_normal_equations_reference,
    damping: float = 1.0e-3,
    diagonal_scaling: bool = True,
    scale_floor: float = 1.0e-8,
    max_step_norm: float = 10.0,
    max_abs_parameter: float = 1.0e4,
    complexity_weight: float = 0.0,
) -> ContainedLookaheadResult:
    """Run a GN ranking trial with containment at both evaluation points."""

    return PrecisionRouter(
        policy,
        fp64_provider=fp64_provider,
    ).gauss_newton_lookahead(
        batch,
        X,
        target,
        parameters,
        fp32_provider=fp32_provider,
        damping=damping,
        diagonal_scaling=diagonal_scaling,
        scale_floor=scale_floor,
        max_step_norm=max_step_norm,
        max_abs_parameter=max_abs_parameter,
        complexity_weight=complexity_weight,
    )
