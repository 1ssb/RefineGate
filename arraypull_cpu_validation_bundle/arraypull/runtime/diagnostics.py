"""Runtime result containers for expression-forest scoring."""

from __future__ import annotations

import dataclasses
from typing import Any

import torch


@dataclasses.dataclass(frozen=True)
class ScoreDiagnostics:
    """Per-expression validity diagnostics from direct forest scoring."""

    invalid_fraction: torch.Tensor
    domain_violation_fraction: torch.Tensor
    overflow_fraction: torch.Tensor

    @property
    def valid_fraction(self) -> torch.Tensor:
        return 1.0 - self.invalid_fraction

    def to_metadata(self) -> dict[str, Any]:
        def _tolist(tensor: torch.Tensor) -> list[float]:
            return [float(value) for value in tensor.detach().cpu().reshape(-1)]

        return {
            "invalid_fraction": _tolist(self.invalid_fraction),
            "domain_violation_fraction": _tolist(self.domain_violation_fraction),
            "overflow_fraction": _tolist(self.overflow_fraction),
        }


@dataclasses.dataclass(frozen=True)
class FitResult:
    """Result from batched constant fitting."""

    losses: torch.Tensor
    parameters: torch.Tensor
    best_index: int
    best_loss: float
    best_parameters: torch.Tensor
    best_expression: str
    history: list[dict[str, float]]
    diagnostics: ScoreDiagnostics | None = None


@dataclasses.dataclass(frozen=True)
class RefinementResult:
    """Result from population-wide constant refinement."""

    losses: torch.Tensor
    parameters: torch.Tensor
    converged: torch.Tensor
    invalid: torch.Tensor
    damping: torch.Tensor
    accepted_steps: torch.Tensor
    rejected_steps: torch.Tensor
    gradient_norm: torch.Tensor
    step_norm: torch.Tensor
    method: str
    history: list[dict[str, float]]
    diagnostics: ScoreDiagnostics | None = None
    condition_number: torch.Tensor | None = None
    effective_rank: torch.Tensor | None = None
    gain_ratio: torch.Tensor | None = None
    solve_failures: torch.Tensor | None = None
    normal_equation_implementation: str | None = None
    best_index: int | None = None
    best_loss: float | None = None
    best_parameters: torch.Tensor | None = None
    best_expression: str | None = None


@dataclasses.dataclass(frozen=True)
class TopKResult:
    """Top-k expression selection result."""

    indices: torch.Tensor
    losses: torch.Tensor
    expressions: list[str]
