"""Budgeted search scores built from population-level sufficient statistics."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Literal

import torch

from arraypull.expression.mixed_ir import ProgramBatch
from arraypull.kernels.heterogeneous_stats import (
    heterogeneous_normal_equations,
    heterogeneous_normal_equations_reference,
)
from arraypull.runtime.diagnostics import ScoreDiagnostics


StatisticsProvider = Callable[
    [torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, ScoreDiagnostics],
]
Engine = Literal["triton", "reference"]


@dataclasses.dataclass(frozen=True)
class LookaheadResult:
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
    engine: str


def _provider(
    batch: ProgramBatch,
    X: torch.Tensor,
    target: torch.Tensor,
    engine: Engine,
) -> StatisticsProvider:
    if engine == "triton":
        return lambda parameters: heterogeneous_normal_equations(
            batch, X, target, parameters
        )
    if engine == "reference":
        return lambda parameters: heterogeneous_normal_equations_reference(
            batch, X, target, parameters
        )
    raise ValueError("engine must be 'triton' or 'reference'")


def _score(
    losses: torch.Tensor,
    complexities: torch.Tensor,
    *,
    complexity_weight: float,
) -> torch.Tensor:
    return losses + float(complexity_weight) * complexities.to(losses)


def raw_scores(
    batch: ProgramBatch,
    X: torch.Tensor,
    target: torch.Tensor,
    parameters: torch.Tensor | None = None,
    *,
    engine: Engine = "triton",
    complexity_weight: float = 0.0,
) -> tuple[torch.Tensor, ScoreDiagnostics]:
    params = batch.parameters if parameters is None else parameters
    losses, _gradient, _normal, diagnostics = _provider(
        batch, X, target, engine
    )(params)
    return _score(
        losses, batch.complexities, complexity_weight=complexity_weight
    ), diagnostics


def gauss_newton_lookahead(
    batch: ProgramBatch,
    X: torch.Tensor,
    target: torch.Tensor,
    parameters: torch.Tensor | None = None,
    *,
    engine: Engine = "triton",
    damping: float = 1e-3,
    diagonal_scaling: bool = True,
    scale_floor: float = 1e-8,
    max_step_norm: float = 10.0,
    max_abs_parameter: float = 1e4,
    complexity_weight: float = 0.0,
) -> LookaheadResult:
    """Score each program after one actual damped Gauss–Newton trial."""

    params = batch.parameters if parameters is None else parameters
    if tuple(params.shape) != tuple(batch.parameters.shape):
        raise ValueError("parameters must match the ProgramBatch parameter shape")
    if damping <= 0:
        raise ValueError("damping must be positive")
    provider = _provider(batch, X, target, engine)
    losses, gradient, normal, diagnostics = provider(params)
    symmetric = 0.5 * (normal + normal.transpose(-1, -2))
    programs, parameter_slots = map(int, gradient.shape)
    if diagonal_scaling:
        diagonal = torch.clamp(
            torch.abs(torch.diagonal(symmetric, dim1=-2, dim2=-1)),
            min=float(scale_floor),
        )
    else:
        diagonal = torch.ones_like(gradient)
    system = symmetric + float(damping) * torch.diag_embed(diagonal)
    solution, info = torch.linalg.solve_ex(system, -gradient.unsqueeze(-1))
    step = solution.squeeze(-1)
    solve_ok = info.eq(0) & torch.all(torch.isfinite(step), dim=1)
    step = torch.where(solve_ok[:, None], step, torch.zeros_like(step))
    step_norm = torch.linalg.vector_norm(step, dim=1)
    if max_step_norm > 0:
        multiplier = torch.clamp(
            float(max_step_norm)
            / (step_norm + torch.finfo(params.dtype).eps),
            max=1.0,
        )
        step = step * multiplier[:, None]
    trial_parameters = torch.clamp(
        params + step,
        -float(max_abs_parameter),
        float(max_abs_parameter),
    )
    trial_loss, _trial_gradient, _trial_normal, trial_diagnostics = provider(
        trial_parameters
    )
    predicted_reduction = -(
        torch.sum(gradient * step, dim=1)
        + 0.5 * torch.einsum("pi,pij,pj->p", step, symmetric, step)
    )
    actual_reduction = losses - trial_loss
    gain_ratio = torch.where(
        predicted_reduction > 0,
        actual_reduction / predicted_reduction,
        torch.full_like(predicted_reduction, float("-inf")),
    )
    trial_loss = torch.where(
        solve_ok,
        trial_loss,
        torch.full_like(trial_loss, float("inf")),
    )
    return LookaheadResult(
        scores=_score(
            trial_loss,
            batch.complexities,
            complexity_weight=complexity_weight,
        ),
        initial_loss=losses,
        trial_loss=trial_loss,
        initial_parameters=params,
        trial_parameters=trial_parameters,
        gradient=gradient,
        normal_matrix=normal,
        step=step,
        predicted_reduction=predicted_reduction,
        actual_reduction=actual_reduction,
        gain_ratio=gain_ratio,
        solve_ok=solve_ok,
        diagnostics=diagnostics,
        trial_diagnostics=trial_diagnostics,
        engine=engine,
    )


def adam_lookahead(
    batch: ProgramBatch,
    X: torch.Tensor,
    target: torch.Tensor,
    parameters: torch.Tensor | None = None,
    *,
    engine: Engine = "triton",
    learning_rate: float = 0.05,
    epsilon: float = 1e-8,
    max_abs_parameter: float = 1e4,
    complexity_weight: float = 0.0,
) -> LookaheadResult:
    """One zero-moment Adam trial, used as a ranking-control scorer."""

    params = batch.parameters if parameters is None else parameters
    provider = _provider(batch, X, target, engine)
    losses, gradient, normal, diagnostics = provider(params)
    step = -float(learning_rate) * gradient / (
        torch.sqrt(gradient * gradient) + float(epsilon)
    )
    step = torch.where(
        batch.active_parameter_mask.to(step.device),
        step,
        torch.zeros_like(step),
    )
    trial_parameters = torch.clamp(
        params + step,
        -float(max_abs_parameter),
        float(max_abs_parameter),
    )
    trial_loss, _trial_gradient, _trial_normal, trial_diagnostics = provider(
        trial_parameters
    )
    actual_reduction = losses - trial_loss
    predicted_reduction = -torch.sum(gradient * step, dim=1)
    gain_ratio = torch.where(
        predicted_reduction > 0,
        actual_reduction / predicted_reduction,
        torch.full_like(predicted_reduction, float("-inf")),
    )
    solve_ok = torch.all(torch.isfinite(step), dim=1)
    return LookaheadResult(
        scores=_score(
            trial_loss,
            batch.complexities,
            complexity_weight=complexity_weight,
        ),
        initial_loss=losses,
        trial_loss=trial_loss,
        initial_parameters=params,
        trial_parameters=trial_parameters,
        gradient=gradient,
        normal_matrix=normal,
        step=step,
        predicted_reduction=predicted_reduction,
        actual_reduction=actual_reduction,
        gain_ratio=gain_ratio,
        solve_ok=solve_ok,
        diagnostics=diagnostics,
        trial_diagnostics=trial_diagnostics,
        engine=f"{engine}_adam",
    )
