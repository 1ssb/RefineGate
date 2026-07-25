"""Public constant-refinement API."""

from __future__ import annotations

import dataclasses
from typing import Any

import torch

from arraypull.runtime.diagnostics import RefinementResult


@dataclasses.dataclass
class ConstantRefiner:
    """Batched optimizer for constants in an ``ExpressionForest``."""

    method: str = "auto"
    max_steps: int = 32
    lr: float = 0.05
    complexity_penalty: float = 0.0
    optimizer_options: dict[str, Any] = dataclasses.field(default_factory=dict)

    def fit(
        self,
        *,
        expressions,
        X: torch.Tensor,
        y: torch.Tensor,
        parameters: torch.Tensor | None = None,
    ) -> RefinementResult:
        result = expressions.fit(
            X,
            y,
            steps=int(self.max_steps),
            optimizer=self.method,
            lr=float(self.lr),
            complexity_penalty=float(self.complexity_penalty),
            parameters=parameters,
            **self.optimizer_options,
        )
        if isinstance(result, RefinementResult):
            return result
        from arraypull.optim.auto import fit_result_to_refinement

        return fit_result_to_refinement(result, method=self.method)


def refine_constants(
    expressions,
    X: torch.Tensor,
    y: torch.Tensor,
    *,
    method: str = "auto",
    max_steps: int = 32,
    parameters: torch.Tensor | None = None,
    **kwargs: Any,
) -> RefinementResult:
    """Refine expression constants with the public direct runtime."""
    refiner = ConstantRefiner(method=method, max_steps=int(max_steps), optimizer_options=kwargs)
    return refiner.fit(expressions=expressions, X=X, y=y, parameters=parameters)
