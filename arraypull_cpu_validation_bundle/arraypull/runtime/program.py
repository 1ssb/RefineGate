"""Direct runtime for compiled expression programs."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any, Literal

import torch

from arraypull.expression.ir import ExpressionIR

MemoryPolicy = Literal["save_all", "recompute_all", "checkpointed"]


def _torch_eml_evaluate(leaves: torch.Tensor, depth: int, alpha: float) -> torch.Tensor:
    values = leaves
    for _ in range(int(depth)):
        values = torch.exp(float(alpha) * values[0::2]) - torch.log(values[1::2])
    return values[0]


def _torch_eml_pullback(leaves: torch.Tensor, cotangent: torch.Tensor, depth: int, alpha: float) -> torch.Tensor:
    x = leaves.detach().clone().requires_grad_(True)
    y = _torch_eml_evaluate(x, depth, alpha)
    (grad,) = torch.autograd.grad(y, x, grad_outputs=cotangent, create_graph=False)
    return grad


def _require_eml(ir: ExpressionIR) -> tuple[int, float]:
    if ir.operator_family != "eml" or ir.depth is None:
        raise NotImplementedError("the direct MVP runtime currently supports only balanced EML ExpressionIR")
    return int(ir.depth), float(ir.alpha)


def _cuda_forward(
    leaves: torch.Tensor,
    *,
    depth: int,
    levels_per_kernel: int,
    alpha: float,
    memory_policy: MemoryPolicy,
    checkpoint_interval: int,
    domain: str,
) -> tuple[torch.Tensor, list[torch.Tensor], list[int]]:
    from gpu.kernels.eml_chunked import eml_tree_forward_chunked

    save_boundaries = memory_policy in {"save_all", "checkpointed"}
    output, boundaries, plan = eml_tree_forward_chunked(
        leaves,
        depth,
        levels_per_kernel=levels_per_kernel,
        alpha=alpha,
        domain=domain,  # type: ignore[arg-type]
        save_boundaries=save_boundaries,
    )
    if memory_policy == "recompute_all":
        boundaries = [leaves]
    elif memory_policy == "checkpointed":
        selected = [leaves]
        interval = max(1, int(checkpoint_interval))
        for index, boundary in enumerate(boundaries):
            if index > 0 and index % interval == 0:
                selected.append(boundary)
        boundaries = selected
    return output, boundaries, plan


def _cuda_pullback(
    leaves: torch.Tensor,
    cotangent: torch.Tensor,
    *,
    depth: int,
    levels_per_kernel: int,
    alpha: float,
    memory_policy: MemoryPolicy,
    checkpoint_interval: int,
    domain: str,
    saved_boundaries: list[torch.Tensor] | None,
    plan: list[int] | None,
) -> torch.Tensor:
    from gpu.kernels.eml_chunked import _recompute_boundaries, eml_chunk_backward

    if plan is None:
        remaining = int(depth)
        plan = []
        while remaining:
            take = min(int(levels_per_kernel), remaining)
            plan.append(take)
            remaining -= take
    if saved_boundaries and memory_policy == "save_all":
        boundaries = saved_boundaries
    else:
        saved = {0: leaves}
        boundaries = _recompute_boundaries(leaves, plan, alpha=alpha, domain=domain, saved=saved)
    grad = cotangent.reshape(1, -1).contiguous()
    for boundary, levels in zip(reversed(boundaries), reversed(plan)):
        grad = eml_chunk_backward(boundary, grad, int(levels), alpha=alpha)
    return grad


@dataclasses.dataclass
class ExpressionProgram:
    """Compiled static expression with direct derivative entrypoints."""

    ir: ExpressionIR
    device: str | torch.device | None = None
    levels_per_kernel: int | None = None
    memory_policy: MemoryPolicy = "save_all"
    checkpoint_interval: int = 2
    domain: str = "propagate"

    @classmethod
    def balanced_eml(
        cls,
        depth: int,
        *,
        alpha: float = 0.01,
        device: str | torch.device | None = None,
        levels_per_kernel: int | None = None,
        memory_policy: MemoryPolicy = "save_all",
    ) -> "ExpressionProgram":
        return cls(
            ExpressionIR.balanced_eml(depth, alpha=alpha),
            device=device,
            levels_per_kernel=levels_per_kernel,
            memory_policy=memory_policy,
        )

    def _depth_alpha_lpk(self) -> tuple[int, float, int]:
        depth, alpha = _require_eml(self.ir)
        levels = int(self.levels_per_kernel or min(depth, 5))
        if levels < 1 or levels > 5:
            raise ValueError("levels_per_kernel must be in [1, 5] for the Triton MVP")
        return depth, alpha, levels

    def evaluate(self, leaves: torch.Tensor, *parameters: torch.Tensor) -> torch.Tensor:
        if parameters:
            raise NotImplementedError("parameter slots are not implemented in the balanced-EML MVP")
        depth, alpha, levels = self._depth_alpha_lpk()
        if leaves.ndim != 2 or int(leaves.shape[0]) != (1 << depth):
            raise ValueError(f"expected leaves shaped [{1 << depth}, batch], got {tuple(leaves.shape)}")
        if leaves.is_cuda:
            output, _, _ = _cuda_forward(
                leaves,
                depth=depth,
                levels_per_kernel=levels,
                alpha=alpha,
                memory_policy="recompute_all",
                checkpoint_interval=self.checkpoint_interval,
                domain=self.domain,
            )
            return output
        return _torch_eml_evaluate(leaves, depth, alpha)

    def linearize(
        self,
        leaves: torch.Tensor,
        *parameters: torch.Tensor,
    ) -> tuple[torch.Tensor, Callable[[torch.Tensor], tuple[torch.Tensor, tuple[torch.Tensor, ...]]]]:
        if parameters:
            raise NotImplementedError("parameter slots are not implemented in the balanced-EML MVP")
        depth, alpha, levels = self._depth_alpha_lpk()
        if leaves.is_cuda:
            value, saved_boundaries, plan = _cuda_forward(
                leaves,
                depth=depth,
                levels_per_kernel=levels,
                alpha=alpha,
                memory_policy=self.memory_policy,
                checkpoint_interval=self.checkpoint_interval,
                domain=self.domain,
            )

            def pullback(cotangent: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
                grad = _cuda_pullback(
                    leaves,
                    cotangent,
                    depth=depth,
                    levels_per_kernel=levels,
                    alpha=alpha,
                    memory_policy=self.memory_policy,
                    checkpoint_interval=self.checkpoint_interval,
                    domain=self.domain,
                    saved_boundaries=saved_boundaries,
                    plan=plan,
                )
                return grad, ()

            return value, pullback

        value = _torch_eml_evaluate(leaves, depth, alpha)

        def pullback(cotangent: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
            return _torch_eml_pullback(leaves, cotangent, depth, alpha), ()

        return value, pullback

    def vjp(self, leaves: torch.Tensor, *parameters: torch.Tensor):
        return self.linearize(leaves, *parameters)

    def value_and_grad(
        self,
        leaves: torch.Tensor,
        *parameters: torch.Tensor,
        cotangent: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        value, pullback = self.linearize(leaves, *parameters)
        if cotangent is None:
            cotangent = torch.ones_like(value)
        grad, _ = pullback(cotangent)
        return value, grad

    def jvp(
        self,
        primals: tuple[torch.Tensor, ...],
        tangents: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        leaves = primals[0]
        tangent = tangents[0]
        depth, alpha, _ = self._depth_alpha_lpk()
        if len(primals) != 1 or len(tangents) != 1:
            raise NotImplementedError("parameter JVPs are not implemented in the balanced-EML MVP")
        if leaves.is_cuda:
            # The MVP exposes a direct VJP path; JVP currently uses PyTorch's
            # reference transform to preserve correctness while IR-level JVP
            # codegen is implemented.
            return torch.func.jvp(lambda z: _torch_eml_evaluate(z, depth, alpha), (leaves,), (tangent,))[1]
        return torch.func.jvp(lambda z: _torch_eml_evaluate(z, depth, alpha), (leaves,), (tangent,))[1]

    def to_metadata(self) -> dict[str, Any]:
        return {
            "ir": self.ir.to_metadata(),
            "device": None if self.device is None else str(self.device),
            "levels_per_kernel": self.levels_per_kernel,
            "memory_policy": self.memory_policy,
            "checkpoint_interval": self.checkpoint_interval,
            "domain": self.domain,
            "hot_path": "direct whole-tree/chunked Triton kernels for CUDA balanced EML",
        }


def compile_expression(
    expression: ExpressionIR | str,
    *,
    inputs: tuple[str, ...] = ("x",),
    parameters: tuple[str, ...] = (),
    device: str | torch.device | None = None,
    **kwargs: Any,
) -> ExpressionProgram:
    """Compile an explicit expression description.

    The MVP accepts ``ExpressionIR`` or ``"balanced_eml:<depth>"``.  The
    function reserves the user-facing API shape needed by the expression
    compiler while keeping unsupported formulas explicit.
    """
    if inputs != ("x",):
        raise NotImplementedError("the MVP supports one input leaf tensor named 'x'")
    if parameters:
        raise NotImplementedError("parameter slots are part of the forest roadmap, not this balanced-EML MVP")
    if isinstance(expression, ExpressionIR):
        return ExpressionProgram(expression, device=device, **kwargs)
    if isinstance(expression, str) and expression.startswith("balanced_eml:"):
        depth = int(expression.split(":", 1)[1])
        return ExpressionProgram.balanced_eml(depth, device=device, **kwargs)
    raise NotImplementedError("compile_expression currently accepts ExpressionIR or 'balanced_eml:<depth>'")
