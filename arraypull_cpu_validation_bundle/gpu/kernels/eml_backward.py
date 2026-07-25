"""Specialized Triton backward kernels for balanced EML trees."""

from __future__ import annotations

from typing import Literal

import torch
import triton
import triton.language as tl

from .eml_forward import (
    DEFAULT_ALPHA,
    DEFAULT_BLOCK_SIZE,
    DomainMode,
    eml_tree_forward_levels,
    infer_depth,
)

SaveMode = Literal["recompute", "saved"]


@triton.jit
def _eml_level_backward_kernel(
    values,
    cotangent,
    grad_values,
    batch: tl.constexpr,
    values_stride0: tl.constexpr,
    values_stride1: tl.constexpr,
    cot_stride0: tl.constexpr,
    cot_stride1: tl.constexpr,
    grad_stride0: tl.constexpr,
    grad_stride1: tl.constexpr,
    alpha: tl.constexpr,
    block_size: tl.constexpr,
):
    node = tl.program_id(0)
    batch_block = tl.program_id(1)
    offsets = batch_block * block_size + tl.arange(0, block_size)
    mask = offsets < batch

    left = tl.load(values + (2 * node) * values_stride0 + offsets * values_stride1, mask=mask)
    right = tl.load(values + (2 * node + 1) * values_stride0 + offsets * values_stride1, mask=mask)
    cot = tl.load(cotangent + node * cot_stride0 + offsets * cot_stride1, mask=mask)

    grad_left = cot * alpha * tl.exp(alpha * left)
    grad_right = -cot / right
    tl.store(grad_values + (2 * node) * grad_stride0 + offsets * grad_stride1, grad_left, mask=mask)
    tl.store(grad_values + (2 * node + 1) * grad_stride0 + offsets * grad_stride1, grad_right, mask=mask)


def eml_level_backward(
    values: torch.Tensor,
    cotangent: torch.Tensor,
    *,
    alpha: float = DEFAULT_ALPHA,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> torch.Tensor:
    """Propagate one EML cotangent level with one Triton kernel launch."""
    if not values.is_cuda or not cotangent.is_cuda:
        raise ValueError("Triton EML backward requires CUDA tensors")
    if values.dtype != cotangent.dtype:
        raise TypeError("values and cotangent must have the same dtype")
    if values.ndim != 2 or cotangent.ndim != 2:
        raise ValueError("values and cotangent must be 2D tensors")
    n_nodes = int(values.shape[0] // 2)
    batch = int(values.shape[1])
    if values.shape[0] != 2 * n_nodes or cotangent.shape != (n_nodes, batch):
        raise ValueError(
            f"expected values [2*n,batch] and cotangent [n,batch], got {tuple(values.shape)} and {tuple(cotangent.shape)}"
        )
    grad_values = torch.empty_strided(
        values.shape,
        values.stride(),
        device=values.device,
        dtype=values.dtype,
    )
    grid = (n_nodes, triton.cdiv(batch, int(block_size)))
    _eml_level_backward_kernel[grid](
        values,
        cotangent,
        grad_values,
        batch,
        values.stride(0),
        values.stride(1),
        cotangent.stride(0),
        cotangent.stride(1),
        grad_values.stride(0),
        grad_values.stride(1),
        float(alpha),
        block_size=int(block_size),
    )
    return grad_values


def eml_tree_backward_from_levels(
    levels: list[torch.Tensor],
    grad_output: torch.Tensor,
    *,
    alpha: float = DEFAULT_ALPHA,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> torch.Tensor:
    cotangent = grad_output.reshape(1, -1).contiguous()
    for values in reversed(levels):
        cotangent = eml_level_backward(
            values,
            cotangent,
            alpha=alpha,
            block_size=block_size,
        )
    return cotangent


def _torch_differentiable_pullback(
    leaves: torch.Tensor,
    grad_output: torch.Tensor,
    *,
    depth: int,
    alpha: float,
) -> torch.Tensor:
    values = leaves
    levels: list[torch.Tensor] = []
    for _ in range(depth):
        levels.append(values)
        values = torch.exp(alpha * values[0::2]) - torch.log(values[1::2])
    cotangent = grad_output.reshape(1, -1)
    for values in reversed(levels):
        left = values[0::2]
        right = values[1::2]
        grad_left = cotangent * alpha * torch.exp(alpha * left)
        grad_right = -cotangent / right
        cotangent = torch.stack((grad_left, grad_right), dim=1).reshape_as(values)
    return cotangent


class TritonEMLTree(torch.autograd.Function):
    """Autograd wrapper for the per-level fused EML Triton kernels.

    Ordinary first-order backward uses Triton kernels.  If PyTorch asks for a
    higher-order derivative, backward switches to a differentiable PyTorch
    recomputation path so double backward is defined.  That fallback is recorded
    as a limitation in the GPU gate decision until a fused higher-order path is
    implemented.
    """

    @staticmethod
    def forward(
        ctx,
        leaves: torch.Tensor,
        depth: int,
        alpha: float,
        save_mode: str,
        domain: str,
    ) -> torch.Tensor:
        if save_mode not in {"recompute", "saved"}:
            raise ValueError(f"unknown save mode {save_mode!r}")
        output, levels = eml_tree_forward_levels(
            leaves,
            int(depth),
            alpha=float(alpha),
            domain=domain,  # type: ignore[arg-type]
            save_intermediates=save_mode == "saved",
        )
        if save_mode == "saved":
            ctx.save_for_backward(*levels)
        else:
            ctx.save_for_backward(leaves)
        ctx.depth = int(depth)
        ctx.alpha = float(alpha)
        ctx.save_mode = save_mode
        ctx.domain = domain
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        saved = list(ctx.saved_tensors)
        leaves = saved[0]
        if torch.is_grad_enabled():
            return (
                _torch_differentiable_pullback(
                    leaves,
                    grad_output,
                    depth=ctx.depth,
                    alpha=ctx.alpha,
                ),
                None,
                None,
                None,
                None,
            )

        if ctx.save_mode == "saved":
            levels = saved
        else:
            _, levels = eml_tree_forward_levels(
                leaves,
                ctx.depth,
                alpha=ctx.alpha,
                domain=ctx.domain,  # type: ignore[arg-type]
                save_intermediates=True,
            )
        return (
            eml_tree_backward_from_levels(levels, grad_output, alpha=ctx.alpha),
            None,
            None,
            None,
            None,
        )


def triton_eml_tree(
    leaves: torch.Tensor,
    depth: int | None = None,
    alpha: float = DEFAULT_ALPHA,
    save_mode: SaveMode = "recompute",
    domain: DomainMode = "propagate",
) -> torch.Tensor:
    """Evaluate a balanced EML tree with fused per-level Triton kernels."""
    depth = infer_depth(leaves) if depth is None else int(depth)
    return TritonEMLTree.apply(leaves, depth, float(alpha), save_mode, domain)
