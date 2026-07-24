"""Expression-forest MVP runtime."""

from __future__ import annotations

import dataclasses
from typing import Any

import torch

from arraypull.expression.ir import ExpressionIR
from arraypull.runtime.program import ExpressionProgram


@dataclasses.dataclass
class ExpressionForest:
    """Batch of same-signature expression programs.

    The executable subset is a forest of balanced EML trees with the same
    topology.  Inputs are laid out as ``[programs, leaves, samples]``.
    """

    ir: ExpressionIR
    programs: int
    program: ExpressionProgram

    @classmethod
    def balanced_eml(
        cls,
        *,
        programs: int,
        depth: int,
        alpha: float = 0.01,
        device: str | torch.device | None = None,
        levels_per_kernel: int | None = None,
        memory_policy: str = "save_all",
    ) -> "ExpressionForest":
        ir = ExpressionIR.balanced_eml(depth, alpha=alpha)
        program = ExpressionProgram(
            ir,
            device=device,
            levels_per_kernel=levels_per_kernel,
            memory_policy=memory_policy,  # type: ignore[arg-type]
        )
        return cls(ir=ir, programs=int(programs), program=program)

    def _flatten(self, leaves: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        if leaves.ndim != 3:
            raise ValueError(f"expected [programs, leaves, samples], got {tuple(leaves.shape)}")
        programs, leaf_count, samples = map(int, leaves.shape)
        if programs != self.programs:
            raise ValueError(f"expected {self.programs} programs, got {programs}")
        if leaf_count != self.ir.leaf_count:
            raise ValueError(f"expected {self.ir.leaf_count} leaves, got {leaf_count}")
        flattened = leaves.permute(1, 0, 2).contiguous().reshape(leaf_count, programs * samples)
        return flattened, (programs, samples)

    def _unflatten_grad(self, grad: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
        programs, samples = shape
        return grad.reshape(self.ir.leaf_count, programs, samples).permute(1, 0, 2).contiguous()

    def evaluate(self, leaves: torch.Tensor) -> torch.Tensor:
        flattened, shape = self._flatten(leaves)
        values = self.program.evaluate(flattened)
        return values.reshape(shape)

    def mse_and_grad(self, leaves: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flattened, shape = self._flatten(leaves)
        programs, samples = shape
        values, pullback = self.program.linearize(flattened)
        predictions = values.reshape(programs, samples)
        if target.ndim == 1:
            target = target.unsqueeze(0)
        residual = predictions - target
        losses = (residual * residual).mean(dim=1)
        cotangent = (2.0 / float(samples)) * residual.reshape(-1)
        grad_flat, _ = pullback(cotangent)
        return losses, self._unflatten_grad(grad_flat, shape)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "programs": self.programs,
            "signature": self.ir.to_metadata(),
            "input_layout": "[programs, leaves, samples]",
            "compiled_kernel_grouping": "same topology_hash/operator_family/depth/dtype/device",
            "implemented_loss": "mse_and_grad over predictions",
        }
