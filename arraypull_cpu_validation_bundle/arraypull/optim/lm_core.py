"""Algorithm-controlled batched Levenberg-Marquardt solver.

The normal-equation producer is injected so fused, materialized, and framework
AD paths use exactly the same acceptance, damping, and stopping rules.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import torch

from arraypull.runtime.diagnostics import ScoreDiagnostics


NormalEquationFunction = Callable[
    [torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, ScoreDiagnostics],
]


@dataclasses.dataclass(frozen=True)
class LMCoreResult:
    losses: torch.Tensor
    parameters: torch.Tensor
    converged: torch.Tensor
    invalid: torch.Tensor
    damping: torch.Tensor
    accepted_steps: torch.Tensor
    rejected_steps: torch.Tensor
    gradient_norm: torch.Tensor
    step_norm: torch.Tensor
    condition_number: torch.Tensor
    effective_rank: torch.Tensor
    gain_ratio: torch.Tensor
    solve_failures: torch.Tensor
    diagnostics: ScoreDiagnostics
    history: list[dict[str, float]]


def _select_diagnostics(
    choose_trial: torch.Tensor,
    current: ScoreDiagnostics,
    trial: ScoreDiagnostics,
) -> ScoreDiagnostics:
    return ScoreDiagnostics(
        invalid_fraction=torch.where(choose_trial, trial.invalid_fraction, current.invalid_fraction),
        domain_violation_fraction=torch.where(
            choose_trial,
            trial.domain_violation_fraction,
            current.domain_violation_fraction,
        ),
        overflow_fraction=torch.where(choose_trial, trial.overflow_fraction, current.overflow_fraction),
    )


def _matrix_diagnostics(matrix: torch.Tensor, rank_tolerance: float) -> tuple[torch.Tensor, torch.Tensor]:
    symmetric = 0.5 * (matrix + matrix.transpose(-1, -2))
    try:
        eigenvalues = torch.linalg.eigvalsh(symmetric)
        magnitude = torch.amax(torch.abs(eigenvalues), dim=1)
        threshold = torch.maximum(
            magnitude * float(rank_tolerance),
            torch.full_like(magnitude, torch.finfo(matrix.dtype).eps),
        )
        effective_rank = torch.sum(eigenvalues > threshold.unsqueeze(1), dim=1).to(torch.int64)
    except RuntimeError:
        effective_rank = torch.full(
            (int(matrix.shape[0]),),
            -1,
            device=matrix.device,
            dtype=torch.int64,
        )
    try:
        condition = torch.linalg.cond(symmetric)
    except RuntimeError:
        condition = torch.full(
            (int(matrix.shape[0]),),
            float("nan"),
            device=matrix.device,
            dtype=matrix.dtype,
        )
    return condition, effective_rank


def _solve_damped(
    normal_matrix: torch.Tensor,
    gradient: torch.Tensor,
    damping: torch.Tensor,
    *,
    diagonal_scaling: bool,
    scale_floor: float,
    jitter_attempts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    programs, parameter_slots = map(int, gradient.shape)
    eye = torch.eye(parameter_slots, device=gradient.device, dtype=gradient.dtype).expand(programs, -1, -1)
    if diagonal_scaling:
        scale = torch.clamp(torch.abs(torch.diagonal(normal_matrix, dim1=-2, dim2=-1)), min=float(scale_floor))
        damping_matrix = torch.diag_embed(scale)
    else:
        damping_matrix = eye
    base_system = 0.5 * (normal_matrix + normal_matrix.transpose(-1, -2))
    base_system = base_system + damping.reshape(programs, 1, 1) * damping_matrix
    rhs = -gradient.unsqueeze(-1)
    solution = torch.zeros_like(rhs)
    solved = torch.zeros((programs,), device=gradient.device, dtype=torch.bool)
    eps = torch.finfo(gradient.dtype).eps
    diagonal_magnitude = torch.amax(torch.abs(torch.diagonal(base_system, dim1=-2, dim2=-1)), dim=1)
    jitter_base = torch.clamp(diagonal_magnitude, min=1.0) * eps

    for attempt in range(max(1, int(jitter_attempts))):
        jitter = (10.0**attempt) * jitter_base
        system = base_system + torch.where(solved, torch.zeros_like(jitter), jitter).reshape(programs, 1, 1) * eye
        try:
            candidate, info = torch.linalg.solve_ex(system, rhs)
            candidate_ok = info.eq(0) & torch.all(torch.isfinite(candidate.squeeze(-1)), dim=1)
        except RuntimeError:
            candidate = torch.zeros_like(rhs)
            candidate_ok = torch.zeros_like(solved)
        newly_solved = (~solved) & candidate_ok
        solution = torch.where(newly_solved[:, None, None], candidate, solution)
        solved = solved | candidate_ok

    return solution.squeeze(-1), solved, base_system


def fit_batched_lm(
    initial_parameters: torch.Tensor,
    normal_equations: NormalEquationFunction,
    *,
    steps: int,
    initial_damping: float = 1e-3,
    acceptance_threshold: float = 1e-4,
    damping_increase_limit: float = 1e12,
    damping_decrease_floor: float = 1.0 / 3.0,
    max_step_norm: float = 10.0,
    gradient_tol: float = 1e-7,
    step_tol: float = 1e-7,
    cost_tol: float = 1e-10,
    max_abs_parameter: float = 1e4,
    diagonal_scaling: bool = True,
    scale_floor: float = 1e-8,
    rank_tolerance: float = 1e-6,
    jitter_attempts: int = 3,
    record_history: bool = True,
    compute_matrix_diagnostics: bool = True,
) -> LMCoreResult:
    """Run one LM algorithm over a batch of independent fitting problems."""
    if initial_parameters.ndim != 2:
        raise ValueError("initial_parameters must be [problems, parameter_slots]")
    if int(initial_parameters.shape[1]) == 0:
        raise ValueError("fit_batched_lm requires at least one parameter")
    params = initial_parameters.clone()
    programs = int(params.shape[0])
    losses, gradient, normal_matrix, diagnostics = normal_equations(params)

    damping = torch.full((programs,), float(initial_damping), device=params.device, dtype=params.dtype)
    damping_multiplier = torch.full((programs,), 2.0, device=params.device, dtype=params.dtype)
    accepted_steps = torch.zeros((programs,), device=params.device, dtype=torch.int64)
    rejected_steps = torch.zeros((programs,), device=params.device, dtype=torch.int64)
    solve_failures = torch.zeros((programs,), device=params.device, dtype=torch.int64)
    converged = torch.zeros((programs,), device=params.device, dtype=torch.bool)
    step_norm = torch.full((programs,), float("inf"), device=params.device, dtype=params.dtype)
    gain_ratio = torch.full((programs,), float("nan"), device=params.device, dtype=params.dtype)
    history: list[dict[str, float]] = []

    for step_index in range(1, int(steps) + 1):
        safe_gradient = torch.where(torch.isfinite(gradient), gradient, torch.zeros_like(gradient))
        gradient_norm = torch.linalg.vector_norm(safe_gradient, dim=1)
        converged = converged | (torch.isfinite(losses) & (gradient_norm <= float(gradient_tol)))
        active = (~converged) & torch.isfinite(losses)

        step_delta, solve_ok, _system = _solve_damped(
            normal_matrix,
            safe_gradient,
            damping,
            diagonal_scaling=bool(diagonal_scaling),
            scale_floor=float(scale_floor),
            jitter_attempts=int(jitter_attempts),
        )
        solve_failures = solve_failures + (active & (~solve_ok)).to(torch.int64)
        step_norm = torch.linalg.vector_norm(step_delta, dim=1)
        if max_step_norm > 0:
            scale = torch.clamp(float(max_step_norm) / (step_norm + torch.finfo(params.dtype).eps), max=1.0)
            step_delta = step_delta * scale.unsqueeze(1)
            step_norm = torch.linalg.vector_norm(step_delta, dim=1)

        trial_params = torch.clamp(params + step_delta, -float(max_abs_parameter), float(max_abs_parameter))
        trial_loss, trial_gradient, trial_normal, trial_diagnostics = normal_equations(trial_params)

        linear_term = torch.sum(safe_gradient * step_delta, dim=1)
        quadratic_term = 0.5 * torch.einsum("pi,pij,pj->p", step_delta, normal_matrix, step_delta)
        predicted_reduction = -(linear_term + quadratic_term)
        actual_reduction = losses - trial_loss
        gain_ratio = torch.where(
            predicted_reduction > 0,
            actual_reduction / predicted_reduction,
            torch.full_like(predicted_reduction, float("-inf")),
        )
        accepted = (
            active
            & solve_ok
            & torch.isfinite(trial_loss)
            & torch.isfinite(gain_ratio)
            & (actual_reduction > 0)
            & (gain_ratio > float(acceptance_threshold))
        )
        rejected = active & (~accepted)

        params = torch.where(accepted.unsqueeze(1), trial_params, params)
        losses = torch.where(accepted, trial_loss, losses)
        gradient = torch.where(accepted.unsqueeze(1), trial_gradient, gradient)
        normal_matrix = torch.where(accepted[:, None, None], trial_normal, normal_matrix)
        diagnostics = _select_diagnostics(accepted, diagnostics, trial_diagnostics)

        nielsen_factor = torch.clamp(
            1.0 - (2.0 * gain_ratio - 1.0) ** 3,
            min=float(damping_decrease_floor),
            max=0.95,
        )
        accepted_damping = torch.clamp(damping * nielsen_factor, min=1e-12)
        rejected_damping = torch.clamp(
            damping * damping_multiplier,
            max=float(damping_increase_limit),
        )
        damping = torch.where(accepted, accepted_damping, torch.where(rejected, rejected_damping, damping))
        damping_multiplier = torch.where(
            accepted,
            torch.full_like(damping_multiplier, 2.0),
            torch.where(rejected, torch.clamp(damping_multiplier * 2.0, max=1e6), damping_multiplier),
        )
        accepted_steps = accepted_steps + accepted.to(torch.int64)
        rejected_steps = rejected_steps + rejected.to(torch.int64)

        safe_gradient = torch.where(torch.isfinite(gradient), gradient, torch.zeros_like(gradient))
        gradient_norm = torch.linalg.vector_norm(safe_gradient, dim=1)
        parameter_norm = torch.linalg.vector_norm(params, dim=1)
        small_step = accepted & (step_norm <= float(step_tol) * (float(step_tol) + parameter_norm))
        small_cost_change = accepted & (
            torch.abs(actual_reduction) <= float(cost_tol) * torch.clamp(torch.abs(losses), min=1.0)
        )
        converged = converged | (
            torch.isfinite(losses)
            & ((gradient_norm <= float(gradient_tol)) | small_step | small_cost_change)
        )

        if record_history and (
            step_index == 1
            or step_index == int(steps)
            or step_index % max(1, int(steps) // 8) == 0
        ):
            finite_losses = torch.where(
                torch.isfinite(losses),
                losses,
                torch.full_like(losses, float("inf")),
            )
            finite_gain = gain_ratio[torch.isfinite(gain_ratio)]
            history.append(
                {
                    "step": float(step_index),
                    "accepted": float(torch.sum(accepted).detach().cpu()),
                    "rejected": float(torch.sum(rejected).detach().cpu()),
                    "finite_programs": float(torch.sum(torch.isfinite(losses)).detach().cpu()),
                    "converged_programs": float(torch.sum(converged).detach().cpu()),
                    "best_loss": float(torch.min(finite_losses).detach().cpu()),
                    "median_gradient_norm": float(torch.median(gradient_norm.detach()).cpu()),
                    "median_step_norm": float(torch.median(step_norm.detach()).cpu()),
                    "median_gain_ratio": (
                        float(torch.median(finite_gain).detach().cpu())
                        if int(finite_gain.numel())
                        else float("nan")
                    ),
                }
            )

    final_gradient = torch.where(torch.isfinite(gradient), gradient, torch.zeros_like(gradient))
    gradient_norm = torch.linalg.vector_norm(final_gradient, dim=1)
    if compute_matrix_diagnostics:
        condition, effective_rank = _matrix_diagnostics(normal_matrix, float(rank_tolerance))
    else:
        condition = torch.full(
            (programs,),
            float("nan"),
            device=params.device,
            dtype=params.dtype,
        )
        effective_rank = torch.full(
            (programs,),
            -1,
            device=params.device,
            dtype=torch.int64,
        )
    invalid = (~torch.isfinite(losses)) | (diagnostics.invalid_fraction > 0)
    return LMCoreResult(
        losses=losses.detach(),
        parameters=params.detach(),
        converged=converged.detach(),
        invalid=invalid.detach(),
        damping=damping.detach(),
        accepted_steps=accepted_steps.detach(),
        rejected_steps=rejected_steps.detach(),
        gradient_norm=gradient_norm.detach(),
        step_norm=step_norm.detach(),
        condition_number=condition.detach(),
        effective_rank=effective_rank.detach(),
        gain_ratio=gain_ratio.detach(),
        solve_failures=solve_failures.detach(),
        diagnostics=diagnostics,
        history=history,
    )
