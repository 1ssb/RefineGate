"""Generic per-level Triton kernels for binary tree ablations."""

from __future__ import annotations

from typing import Literal

import torch
import triton
import triton.language as tl

DEFAULT_BLOCK_SIZE = 128

OperatorName = Literal["eml", "add", "mul", "logaddexp", "affine_sigmoid"]
OP_IDS = {
    "eml": 1,
    "add": 2,
    "mul": 3,
    "logaddexp": 4,
    "affine_sigmoid": 5,
}


@triton.jit
def _generic_level_forward_kernel(
    values,
    out,
    batch: tl.constexpr,
    in_stride0: tl.constexpr,
    in_stride1: tl.constexpr,
    out_stride0: tl.constexpr,
    out_stride1: tl.constexpr,
    op_id: tl.constexpr,
    alpha: tl.constexpr,
    beta: tl.constexpr,
    block_size: tl.constexpr,
):
    node = tl.program_id(0)
    batch_block = tl.program_id(1)
    offsets = batch_block * block_size + tl.arange(0, block_size)
    mask = offsets < batch
    left = tl.load(values + (2 * node) * in_stride0 + offsets * in_stride1, mask=mask)
    right = tl.load(values + (2 * node + 1) * in_stride0 + offsets * in_stride1, mask=mask)

    if op_id == 1:
        result = tl.exp(alpha * left) - tl.log(right)
    elif op_id == 2:
        result = left + right
    elif op_id == 3:
        result = left * right
    elif op_id == 4:
        maximum = tl.maximum(left, right)
        result = maximum + tl.log(tl.exp(left - maximum) + tl.exp(right - maximum))
    else:
        sigmoid = 1.0 / (1.0 + tl.exp(-left))
        result = alpha * left + beta * right + sigmoid

    tl.store(out + node * out_stride0 + offsets * out_stride1, result, mask=mask)


def generic_level_forward(
    values: torch.Tensor,
    *,
    operator_name: OperatorName,
    alpha: float = 0.01,
    beta: float = 1.0,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> torch.Tensor:
    if operator_name not in OP_IDS:
        raise ValueError(f"unsupported operator {operator_name!r}")
    if not values.is_cuda:
        raise ValueError("generic Triton kernels require CUDA tensors")
    if values.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"expected float32 or float64, got {values.dtype}")
    if values.ndim != 2 or values.shape[0] % 2 != 0:
        raise ValueError(f"expected [2*n,batch], got {tuple(values.shape)}")
    n_nodes = int(values.shape[0] // 2)
    batch = int(values.shape[1])
    out = torch.empty((n_nodes, batch), device=values.device, dtype=values.dtype)
    grid = (n_nodes, triton.cdiv(batch, int(block_size)))
    _generic_level_forward_kernel[grid](
        values,
        out,
        batch,
        values.stride(0),
        values.stride(1),
        out.stride(0),
        out.stride(1),
        OP_IDS[operator_name],
        float(alpha),
        float(beta),
        block_size=int(block_size),
    )
    return out


def generic_tree_forward_levels(
    leaves: torch.Tensor,
    depth: int,
    *,
    operator_name: OperatorName,
    alpha: float = 0.01,
    beta: float = 1.0,
    save_intermediates: bool = True,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    expected = 1 << int(depth)
    if leaves.ndim != 2 or int(leaves.shape[0]) != expected:
        raise ValueError(f"expected leaves shaped [{expected}, batch], got {tuple(leaves.shape)}")
    values = leaves
    levels: list[torch.Tensor] = []
    for _ in range(int(depth)):
        if save_intermediates:
            levels.append(values)
        values = generic_level_forward(
            values,
            operator_name=operator_name,
            alpha=alpha,
            beta=beta,
            block_size=block_size,
        )
    return values[0], levels
