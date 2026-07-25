"""Automatic constant-refinement policy."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from arraypull.optim.levenberg_marquardt import fit_levenberg_marquardt, replace_refinement_fields
from arraypull.runtime.diagnostics import FitResult, RefinementResult

if TYPE_CHECKING:  # pragma: no cover
    from arraypull.expression.forest import ExpressionForest


def fit_result_to_refinement(result: FitResult, *, method: str) -> RefinementResult:
    losses = result.losses.detach()
    parameters = result.parameters.detach()
    programs = int(parameters.shape[0])
    invalid = (~torch.isfinite(losses)).detach()
    converged = torch.isfinite(losses).detach()
    zeros_i = torch.zeros((programs,), device=parameters.device, dtype=torch.int64)
    zeros = torch.zeros((programs,), device=parameters.device, dtype=parameters.dtype)
    return RefinementResult(
        losses=losses,
        parameters=parameters,
        converged=converged,
        invalid=invalid,
        damping=zeros,
        accepted_steps=zeros_i,
        rejected_steps=zeros_i,
        gradient_norm=zeros,
        step_norm=zeros,
        method=method,
        history=result.history,
        diagnostics=result.diagnostics,
        best_index=result.best_index,
        best_loss=result.best_loss,
        best_parameters=result.best_parameters,
        best_expression=result.best_expression,
    )


def _adam_refinement(
    forest: "ExpressionForest",
    X: torch.Tensor,
    y: torch.Tensor,
    *,
    steps: int,
    parameters: torch.Tensor | None,
    lr: float,
    complexity_penalty: float,
) -> RefinementResult:
    result = forest.fit(
        X,
        y,
        steps=int(steps),
        optimizer="adam",
        lr=float(lr),
        complexity_penalty=float(complexity_penalty),
        parameters=parameters,
    )
    if isinstance(result, RefinementResult):
        return result
    return fit_result_to_refinement(result, method="adam")


def fit_auto(
    forest: "ExpressionForest",
    X: torch.Tensor,
    y: torch.Tensor,
    *,
    steps: int,
    parameters: torch.Tensor | None = None,
    lr: float = 0.05,
    complexity_penalty: float = 0.0,
    adam_fallback_steps: int | None = None,
    **lm_kwargs,
) -> RefinementResult:
    """Select LM for small differentiable parameter sets, otherwise Adam.

    When LM is applicable, a short Adam fallback is evaluated and merged only
    for expressions whose final Adam loss is lower than the LM result or whose
    LM result remained invalid.
    """
    initial_parameters = forest._parameters(parameters).to(device=X.device, dtype=X.dtype).clone()  # noqa: SLF001 - package internal.
    if int(forest.parameter_slots) > 8:
        return _adam_refinement(
            forest,
            X,
            y,
            steps=int(steps),
            parameters=initial_parameters,
            lr=float(lr),
            complexity_penalty=float(complexity_penalty),
        )
    lm_result = fit_levenberg_marquardt(
        forest,
        X,
        y,
        steps=int(steps),
        parameters=initial_parameters,
        complexity_penalty=float(complexity_penalty),
        **lm_kwargs,
    )
    fallback_steps = int(adam_fallback_steps if adam_fallback_steps is not None else max(4, min(int(steps), 12)))
    adam_result = _adam_refinement(
        forest,
        X,
        y,
        steps=fallback_steps,
        parameters=initial_parameters,
        lr=float(lr),
        complexity_penalty=float(complexity_penalty),
    )
    choose_adam = (
        (torch.isfinite(adam_result.losses) & (~torch.isfinite(lm_result.losses)))
        | (torch.isfinite(adam_result.losses) & (adam_result.losses < lm_result.losses))
    )
    if not bool(torch.any(choose_adam).detach().cpu()):
        forest.parameters = lm_result.parameters.detach()
        return replace_refinement_fields(lm_result, method="auto(lm)")

    merged_losses = torch.where(choose_adam, adam_result.losses, lm_result.losses)
    merged_parameters = torch.where(choose_adam.unsqueeze(1), adam_result.parameters, lm_result.parameters)
    forest.parameters = merged_parameters.detach()
    penalized = merged_losses + float(complexity_penalty) * forest.complexity().to(merged_losses.device, merged_losses.dtype)
    best_index = int(torch.argmin(torch.where(torch.isfinite(penalized), penalized, torch.full_like(penalized, float("inf")))).detach().cpu())
    return replace_refinement_fields(
        lm_result,
        losses=merged_losses.detach(),
        parameters=merged_parameters.detach(),
        converged=torch.where(choose_adam, adam_result.converged, lm_result.converged).detach(),
        invalid=torch.where(choose_adam, adam_result.invalid, lm_result.invalid).detach(),
        method="auto(lm+adam)",
        history=lm_result.history + [{"step": float(steps), "adam_fallback_selected": float(torch.sum(choose_adam).detach().cpu())}],
        best_index=best_index,
        best_loss=float(merged_losses[best_index].detach().cpu()),
        best_parameters=merged_parameters[best_index].detach(),
        best_expression=forest.render(best_index, parameters=merged_parameters),
    )
