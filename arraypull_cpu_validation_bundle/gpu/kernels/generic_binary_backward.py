"""Generic per-level Triton backward kernels for operator ablations."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .generic_binary_forward import DEFAULT_BLOCK_SIZE, OperatorName, OP_IDS, generic_tree_forward_levels


@triton.jit
def _generic_level_backward_kernel(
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
    op_id: tl.constexpr,
    alpha: tl.constexpr,
    beta: tl.constexpr,
    block_size: tl.constexpr,
):
    node = tl.program_id(0)
    batch_block = tl.program_id(1)
    offsets = batch_block * block_size + tl.arange(0, block_size)
    mask = offsets < batch
    left = tl.load(values + (2 * node) * values_stride0 + offsets * values_stride1, mask=mask)
    right = tl.load(values + (2 * node + 1) * values_stride0 + offsets * values_stride1, mask=mask)
    cot = tl.load(cotangent + node * cot_stride0 + offsets * cot_stride1, mask=mask)

    if op_id == 1:
        grad_left = cot * alpha * tl.exp(alpha * left)
        grad_right = -cot / right
    elif op_id == 2:
        grad_left = cot
        grad_right = cot
    elif op_id == 3:
        grad_left = cot * right
        grad_right = cot * left
    elif op_id == 4:
        sx = 1.0 / (1.0 + tl.exp(right - left))
        grad_left = cot * sx
        grad_right = cot * (1.0 - sx)
    else:
        sigmoid = 1.0 / (1.0 + tl.exp(-left))
        grad_left = cot * (alpha + sigmoid * (1.0 - sigmoid))
        grad_right = cot * beta

    tl.store(grad_values + (2 * node) * grad_stride0 + offsets * grad_stride1, grad_left, mask=mask)
    tl.store(grad_values + (2 * node + 1) * grad_stride0 + offsets * grad_stride1, grad_right, mask=mask)


def generic_level_backward(
    values: torch.Tensor,
    cotangent: torch.Tensor,
    *,
    operator_name: OperatorName,
    alpha: float = 0.01,
    beta: float = 1.0,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> torch.Tensor:
    if operator_name not in OP_IDS:
        raise ValueError(f"unsupported operator {operator_name!r}")
    if not values.is_cuda or not cotangent.is_cuda:
        raise ValueError("generic Triton backward requires CUDA tensors")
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
    grad_values = torch.empty_strided(values.shape, values.stride(), device=values.device, dtype=values.dtype)
    grid = (n_nodes, triton.cdiv(batch, int(block_size)))
    _generic_level_backward_kernel[grid](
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
        OP_IDS[operator_name],
        float(alpha),
        float(beta),
        block_size=int(block_size),
    )
    return grad_values


def generic_tree_backward_from_levels(
    levels: list[torch.Tensor],
    grad_output: torch.Tensor,
    *,
    operator_name: OperatorName,
    alpha: float = 0.01,
    beta: float = 1.0,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> torch.Tensor:
    cotangent = grad_output.reshape(1, -1).contiguous()
    for values in reversed(levels):
        cotangent = generic_level_backward(
            values,
            cotangent,
            operator_name=operator_name,
            alpha=alpha,
            beta=beta,
            block_size=block_size,
        )
    return cotangent


class TritonGenericTree(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        leaves: torch.Tensor,
        depth: int,
        operator_name: str,
        alpha: float,
        beta: float,
        save_mode: str,
    ) -> torch.Tensor:
        output, levels = generic_tree_forward_levels(
            leaves,
            int(depth),
            operator_name=operator_name,  # type: ignore[arg-type]
            alpha=float(alpha),
            beta=float(beta),
            save_intermediates=save_mode == "saved",
        )
        if save_mode == "saved":
            ctx.save_for_backward(*levels)
        else:
            ctx.save_for_backward(leaves)
        ctx.depth = int(depth)
        ctx.operator_name = operator_name
        ctx.alpha = float(alpha)
        ctx.beta = float(beta)
        ctx.save_mode = save_mode
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        saved = list(ctx.saved_tensors)
        if ctx.save_mode == "saved":
            levels = saved
        else:
            _, levels = generic_tree_forward_levels(
                saved[0],
                ctx.depth,
                operator_name=ctx.operator_name,
                alpha=ctx.alpha,
                beta=ctx.beta,
                save_intermediates=True,
            )
        return (
            generic_tree_backward_from_levels(
                levels,
                grad_output,
                operator_name=ctx.operator_name,
                alpha=ctx.alpha,
                beta=ctx.beta,
            ),
            None,
            None,
            None,
            None,
            None,
        )


def triton_generic_tree(
    leaves: torch.Tensor,
    depth: int,
    *,
    operator_name: OperatorName,
    alpha: float = 0.01,
    beta: float = 1.0,
    save_mode: str = "recompute",
) -> torch.Tensor:
    return TritonGenericTree.apply(leaves, int(depth), operator_name, float(alpha), float(beta), save_mode)
