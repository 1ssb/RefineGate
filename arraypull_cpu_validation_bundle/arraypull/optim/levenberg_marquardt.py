"""Batched Levenberg-Marquardt refinement for compact expression forests."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import torch

from arraypull.optim.lm_core import fit_batched_lm
from arraypull.runtime.diagnostics import RefinementResult

if TYPE_CHECKING:  # pragma: no cover
    from arraypull.expression.forest import ExpressionForest


def _finite_min_index(values: torch.Tensor) -> int:
    if torch.any(torch.isfinite(values)):
        filled = torch.where(torch.isfinite(values), values, torch.full_like(values, float("inf")))
        return int(torch.argmin(filled).detach().cpu())
    return 0


def _empty_result(
    forest: "ExpressionForest",
    losses: torch.Tensor,
    parameters: torch.Tensor,
    *,
    method: str,
    history: list[dict[str, float]],
) -> RefinementResult:
    invalid = ~torch.isfinite(losses)
    converged = torch.isfinite(losses)
    programs, parameter_slots = map(int, parameters.shape)
    best_index = _finite_min_index(losses)
    zeros_p = torch.zeros((programs,), device=parameters.device, dtype=torch.int64)
    zeros = torch.zeros((programs,), device=parameters.device, dtype=parameters.dtype)
    return RefinementResult(
        losses=losses.detach(),
        parameters=parameters.detach(),
        converged=converged.detach(),
        invalid=invalid.detach(),
        damping=torch.zeros((programs,), device=parameters.device, dtype=parameters.dtype),
        accepted_steps=zeros_p,
        rejected_steps=zeros_p,
        gradient_norm=zeros,
        step_norm=zeros,
        condition_number=None,
        method=method,
        history=history,
        diagnostics=forest.last_diagnostics,
        effective_rank=torch.zeros((programs,), device=parameters.device, dtype=torch.int64),
        gain_ratio=torch.full((programs,), float("nan"), device=parameters.device, dtype=parameters.dtype),
        solve_failures=zeros_p,
        normal_equation_implementation="none",
        best_index=best_index,
        best_loss=float(losses[best_index].detach().cpu()),
        best_parameters=parameters[best_index].detach() if parameter_slots else torch.empty((0,), device=parameters.device, dtype=parameters.dtype),
        best_expression=forest.render(best_index, parameters=parameters) if forest.compact else None,
    )


def fit_levenberg_marquardt(
    forest: "ExpressionForest",
    X: torch.Tensor,
    y: torch.Tensor,
    *,
    steps: int,
    parameters: torch.Tensor | None = None,
    initial_damping: float = 1e-3,
    acceptance_threshold: float = 1e-4,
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
    normal_equation_implementation: str = "auto",
    complexity_penalty: float = 0.0,
) -> RefinementResult:
    """Fit compact EML constants with algorithm-controlled batched LM.

    The loss convention is ``0.5 * mean(residual**2)``.  This differs by a
    factor of two from :meth:`ExpressionForest.mse_and_grad`, matching the
    Gauss-Newton normal-equation notation. ``normal_equation_implementation``
    selects only how ``loss``, ``J^T r``, and ``J^T J`` are produced; all
    implementations share this solver's acceptance and stopping rules.
    """
    if not forest.compact:
        raise NotImplementedError("Levenberg-Marquardt is implemented for compact EML forests")
    parameter_slots = int(forest.parameter_slots)
    if parameter_slots > 8:
        raise ValueError("Levenberg-Marquardt currently supports at most 8 parameter slots")
    params = forest._parameters(parameters).to(device=X.device, dtype=X.dtype).clone()  # noqa: SLF001 - package internal.
    y = y.to(device=X.device, dtype=X.dtype)
    history: list[dict[str, float]] = []
    if parameter_slots == 0:
        losses, _gradient, _normal_matrix, diagnostics = forest.normal_equations(
            X,
            y,
            params,
            implementation=normal_equation_implementation,
        )
        forest.last_diagnostics = diagnostics
        return _empty_result(forest, losses, params, method="levenberg_marquardt", history=history)

    core = fit_batched_lm(
        params,
        lambda candidate: forest.normal_equations(
            X,
            y,
            candidate,
            implementation=normal_equation_implementation,
        ),
        steps=int(steps),
        initial_damping=float(initial_damping),
        acceptance_threshold=float(acceptance_threshold),
        max_step_norm=float(max_step_norm),
        gradient_tol=float(gradient_tol),
        step_tol=float(step_tol),
        cost_tol=float(cost_tol),
        max_abs_parameter=float(max_abs_parameter),
        diagonal_scaling=bool(diagonal_scaling),
        scale_floor=float(scale_floor),
        rank_tolerance=float(rank_tolerance),
        jitter_attempts=int(jitter_attempts),
        record_history=bool(record_history),
        compute_matrix_diagnostics=bool(compute_matrix_diagnostics),
    )
    losses = core.losses
    params = core.parameters
    forest.parameters = params
    forest.last_losses = losses
    forest.last_diagnostics = core.diagnostics
    penalized = losses + float(complexity_penalty) * forest.complexity().to(losses.device, losses.dtype)
    best_index = _finite_min_index(penalized)
    return RefinementResult(
        losses=core.losses,
        parameters=core.parameters,
        converged=core.converged,
        invalid=core.invalid,
        damping=core.damping,
        accepted_steps=core.accepted_steps,
        rejected_steps=core.rejected_steps,
        gradient_norm=core.gradient_norm,
        step_norm=core.step_norm,
        condition_number=core.condition_number,
        effective_rank=core.effective_rank,
        gain_ratio=core.gain_ratio,
        solve_failures=core.solve_failures,
        normal_equation_implementation=str(normal_equation_implementation),
        method="levenberg_marquardt",
        history=core.history,
        diagnostics=core.diagnostics,
        best_index=best_index,
        best_loss=float(losses[best_index].detach().cpu()),
        best_parameters=params[best_index].detach(),
        best_expression=forest.render(best_index, parameters=params),
    )


def replace_refinement_fields(result: RefinementResult, **changes) -> RefinementResult:
    """Small typed wrapper for composing auto-optimizer outcomes."""
    return dataclasses.replace(result, **changes)
