"""Whole-tree and chunked multi-level Triton EML kernels."""

from __future__ import annotations

import math
from typing import Literal

import torch
import triton
import triton.language as tl

from .eml_forward import DEFAULT_ALPHA, DEFAULT_BLOCK_SIZE, DomainMode, infer_depth

MemoryPolicy = Literal["save_all", "recompute_all", "checkpointed"]
MAX_CHUNK_LEVELS = 5


@triton.jit
def _eml(left, right, alpha: tl.constexpr):
    return tl.exp(alpha * left) - tl.log(right)


@triton.jit
def _eml_left_grad(cotangent, left, alpha: tl.constexpr):
    return cotangent * alpha * tl.exp(alpha * left)


@triton.jit
def _eml_right_grad(cotangent, right):
    return -cotangent / right


@triton.jit
def _eml_chunk_forward_kernel(
    values,
    out,
    batch: tl.constexpr,
    in_stride0: tl.constexpr,
    in_stride1: tl.constexpr,
    out_stride0: tl.constexpr,
    out_stride1: tl.constexpr,
    levels: tl.constexpr,
    alpha: tl.constexpr,
    block_size: tl.constexpr,
):
    out_node = tl.program_id(0)
    batch_block = tl.program_id(1)
    offsets = batch_block * block_size + tl.arange(0, block_size)
    mask = offsets < batch
    base = out_node * (1 << levels)

    level0 = (
        tl.load(values + (base + 0) * in_stride0 + offsets * in_stride1, mask=mask & (0 < (1 << levels)), other=1.0),
        tl.load(values + (base + 1) * in_stride0 + offsets * in_stride1, mask=mask & (1 < (1 << levels)), other=1.0),
        tl.load(values + (base + 2) * in_stride0 + offsets * in_stride1, mask=mask & (2 < (1 << levels)), other=1.0),
        tl.load(values + (base + 3) * in_stride0 + offsets * in_stride1, mask=mask & (3 < (1 << levels)), other=1.0),
        tl.load(values + (base + 4) * in_stride0 + offsets * in_stride1, mask=mask & (4 < (1 << levels)), other=1.0),
        tl.load(values + (base + 5) * in_stride0 + offsets * in_stride1, mask=mask & (5 < (1 << levels)), other=1.0),
        tl.load(values + (base + 6) * in_stride0 + offsets * in_stride1, mask=mask & (6 < (1 << levels)), other=1.0),
        tl.load(values + (base + 7) * in_stride0 + offsets * in_stride1, mask=mask & (7 < (1 << levels)), other=1.0),
        tl.load(values + (base + 8) * in_stride0 + offsets * in_stride1, mask=mask & (8 < (1 << levels)), other=1.0),
        tl.load(values + (base + 9) * in_stride0 + offsets * in_stride1, mask=mask & (9 < (1 << levels)), other=1.0),
        tl.load(values + (base + 10) * in_stride0 + offsets * in_stride1, mask=mask & (10 < (1 << levels)), other=1.0),
        tl.load(values + (base + 11) * in_stride0 + offsets * in_stride1, mask=mask & (11 < (1 << levels)), other=1.0),
        tl.load(values + (base + 12) * in_stride0 + offsets * in_stride1, mask=mask & (12 < (1 << levels)), other=1.0),
        tl.load(values + (base + 13) * in_stride0 + offsets * in_stride1, mask=mask & (13 < (1 << levels)), other=1.0),
        tl.load(values + (base + 14) * in_stride0 + offsets * in_stride1, mask=mask & (14 < (1 << levels)), other=1.0),
        tl.load(values + (base + 15) * in_stride0 + offsets * in_stride1, mask=mask & (15 < (1 << levels)), other=1.0),
        tl.load(values + (base + 16) * in_stride0 + offsets * in_stride1, mask=mask & (16 < (1 << levels)), other=1.0),
        tl.load(values + (base + 17) * in_stride0 + offsets * in_stride1, mask=mask & (17 < (1 << levels)), other=1.0),
        tl.load(values + (base + 18) * in_stride0 + offsets * in_stride1, mask=mask & (18 < (1 << levels)), other=1.0),
        tl.load(values + (base + 19) * in_stride0 + offsets * in_stride1, mask=mask & (19 < (1 << levels)), other=1.0),
        tl.load(values + (base + 20) * in_stride0 + offsets * in_stride1, mask=mask & (20 < (1 << levels)), other=1.0),
        tl.load(values + (base + 21) * in_stride0 + offsets * in_stride1, mask=mask & (21 < (1 << levels)), other=1.0),
        tl.load(values + (base + 22) * in_stride0 + offsets * in_stride1, mask=mask & (22 < (1 << levels)), other=1.0),
        tl.load(values + (base + 23) * in_stride0 + offsets * in_stride1, mask=mask & (23 < (1 << levels)), other=1.0),
        tl.load(values + (base + 24) * in_stride0 + offsets * in_stride1, mask=mask & (24 < (1 << levels)), other=1.0),
        tl.load(values + (base + 25) * in_stride0 + offsets * in_stride1, mask=mask & (25 < (1 << levels)), other=1.0),
        tl.load(values + (base + 26) * in_stride0 + offsets * in_stride1, mask=mask & (26 < (1 << levels)), other=1.0),
        tl.load(values + (base + 27) * in_stride0 + offsets * in_stride1, mask=mask & (27 < (1 << levels)), other=1.0),
        tl.load(values + (base + 28) * in_stride0 + offsets * in_stride1, mask=mask & (28 < (1 << levels)), other=1.0),
        tl.load(values + (base + 29) * in_stride0 + offsets * in_stride1, mask=mask & (29 < (1 << levels)), other=1.0),
        tl.load(values + (base + 30) * in_stride0 + offsets * in_stride1, mask=mask & (30 < (1 << levels)), other=1.0),
        tl.load(values + (base + 31) * in_stride0 + offsets * in_stride1, mask=mask & (31 < (1 << levels)), other=1.0),
    )
    level1 = (
        _eml(level0[0], level0[1], alpha),
        _eml(level0[2], level0[3], alpha),
        _eml(level0[4], level0[5], alpha),
        _eml(level0[6], level0[7], alpha),
        _eml(level0[8], level0[9], alpha),
        _eml(level0[10], level0[11], alpha),
        _eml(level0[12], level0[13], alpha),
        _eml(level0[14], level0[15], alpha),
        _eml(level0[16], level0[17], alpha),
        _eml(level0[18], level0[19], alpha),
        _eml(level0[20], level0[21], alpha),
        _eml(level0[22], level0[23], alpha),
        _eml(level0[24], level0[25], alpha),
        _eml(level0[26], level0[27], alpha),
        _eml(level0[28], level0[29], alpha),
        _eml(level0[30], level0[31], alpha),
    )
    level2 = (
        _eml(level1[0], level1[1], alpha),
        _eml(level1[2], level1[3], alpha),
        _eml(level1[4], level1[5], alpha),
        _eml(level1[6], level1[7], alpha),
        _eml(level1[8], level1[9], alpha),
        _eml(level1[10], level1[11], alpha),
        _eml(level1[12], level1[13], alpha),
        _eml(level1[14], level1[15], alpha),
    )
    level3 = (
        _eml(level2[0], level2[1], alpha),
        _eml(level2[2], level2[3], alpha),
        _eml(level2[4], level2[5], alpha),
        _eml(level2[6], level2[7], alpha),
    )
    level4 = (_eml(level3[0], level3[1], alpha), _eml(level3[2], level3[3], alpha))
    level5 = _eml(level4[0], level4[1], alpha)

    if levels == 1:
        result = level1[0]
    elif levels == 2:
        result = level2[0]
    elif levels == 3:
        result = level3[0]
    elif levels == 4:
        result = level4[0]
    else:
        result = level5
    tl.store(out + out_node * out_stride0 + offsets * out_stride1, result, mask=mask)


@triton.jit
def _eml_chunk_backward_kernel(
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
    levels: tl.constexpr,
    alpha: tl.constexpr,
    block_size: tl.constexpr,
):
    out_node = tl.program_id(0)
    batch_block = tl.program_id(1)
    offsets = batch_block * block_size + tl.arange(0, block_size)
    mask = offsets < batch
    base = out_node * (1 << levels)

    cot = tl.load(cotangent + out_node * cot_stride0 + offsets * cot_stride1, mask=mask, other=0.0)
    zero = cot * 0.0

    level0 = (
        tl.load(values + (base + 0) * values_stride0 + offsets * values_stride1, mask=mask & (0 < (1 << levels)), other=1.0),
        tl.load(values + (base + 1) * values_stride0 + offsets * values_stride1, mask=mask & (1 < (1 << levels)), other=1.0),
        tl.load(values + (base + 2) * values_stride0 + offsets * values_stride1, mask=mask & (2 < (1 << levels)), other=1.0),
        tl.load(values + (base + 3) * values_stride0 + offsets * values_stride1, mask=mask & (3 < (1 << levels)), other=1.0),
        tl.load(values + (base + 4) * values_stride0 + offsets * values_stride1, mask=mask & (4 < (1 << levels)), other=1.0),
        tl.load(values + (base + 5) * values_stride0 + offsets * values_stride1, mask=mask & (5 < (1 << levels)), other=1.0),
        tl.load(values + (base + 6) * values_stride0 + offsets * values_stride1, mask=mask & (6 < (1 << levels)), other=1.0),
        tl.load(values + (base + 7) * values_stride0 + offsets * values_stride1, mask=mask & (7 < (1 << levels)), other=1.0),
        tl.load(values + (base + 8) * values_stride0 + offsets * values_stride1, mask=mask & (8 < (1 << levels)), other=1.0),
        tl.load(values + (base + 9) * values_stride0 + offsets * values_stride1, mask=mask & (9 < (1 << levels)), other=1.0),
        tl.load(values + (base + 10) * values_stride0 + offsets * values_stride1, mask=mask & (10 < (1 << levels)), other=1.0),
        tl.load(values + (base + 11) * values_stride0 + offsets * values_stride1, mask=mask & (11 < (1 << levels)), other=1.0),
        tl.load(values + (base + 12) * values_stride0 + offsets * values_stride1, mask=mask & (12 < (1 << levels)), other=1.0),
        tl.load(values + (base + 13) * values_stride0 + offsets * values_stride1, mask=mask & (13 < (1 << levels)), other=1.0),
        tl.load(values + (base + 14) * values_stride0 + offsets * values_stride1, mask=mask & (14 < (1 << levels)), other=1.0),
        tl.load(values + (base + 15) * values_stride0 + offsets * values_stride1, mask=mask & (15 < (1 << levels)), other=1.0),
        tl.load(values + (base + 16) * values_stride0 + offsets * values_stride1, mask=mask & (16 < (1 << levels)), other=1.0),
        tl.load(values + (base + 17) * values_stride0 + offsets * values_stride1, mask=mask & (17 < (1 << levels)), other=1.0),
        tl.load(values + (base + 18) * values_stride0 + offsets * values_stride1, mask=mask & (18 < (1 << levels)), other=1.0),
        tl.load(values + (base + 19) * values_stride0 + offsets * values_stride1, mask=mask & (19 < (1 << levels)), other=1.0),
        tl.load(values + (base + 20) * values_stride0 + offsets * values_stride1, mask=mask & (20 < (1 << levels)), other=1.0),
        tl.load(values + (base + 21) * values_stride0 + offsets * values_stride1, mask=mask & (21 < (1 << levels)), other=1.0),
        tl.load(values + (base + 22) * values_stride0 + offsets * values_stride1, mask=mask & (22 < (1 << levels)), other=1.0),
        tl.load(values + (base + 23) * values_stride0 + offsets * values_stride1, mask=mask & (23 < (1 << levels)), other=1.0),
        tl.load(values + (base + 24) * values_stride0 + offsets * values_stride1, mask=mask & (24 < (1 << levels)), other=1.0),
        tl.load(values + (base + 25) * values_stride0 + offsets * values_stride1, mask=mask & (25 < (1 << levels)), other=1.0),
        tl.load(values + (base + 26) * values_stride0 + offsets * values_stride1, mask=mask & (26 < (1 << levels)), other=1.0),
        tl.load(values + (base + 27) * values_stride0 + offsets * values_stride1, mask=mask & (27 < (1 << levels)), other=1.0),
        tl.load(values + (base + 28) * values_stride0 + offsets * values_stride1, mask=mask & (28 < (1 << levels)), other=1.0),
        tl.load(values + (base + 29) * values_stride0 + offsets * values_stride1, mask=mask & (29 < (1 << levels)), other=1.0),
        tl.load(values + (base + 30) * values_stride0 + offsets * values_stride1, mask=mask & (30 < (1 << levels)), other=1.0),
        tl.load(values + (base + 31) * values_stride0 + offsets * values_stride1, mask=mask & (31 < (1 << levels)), other=1.0),
    )
    level1 = (
        _eml(level0[0], level0[1], alpha),
        _eml(level0[2], level0[3], alpha),
        _eml(level0[4], level0[5], alpha),
        _eml(level0[6], level0[7], alpha),
        _eml(level0[8], level0[9], alpha),
        _eml(level0[10], level0[11], alpha),
        _eml(level0[12], level0[13], alpha),
        _eml(level0[14], level0[15], alpha),
        _eml(level0[16], level0[17], alpha),
        _eml(level0[18], level0[19], alpha),
        _eml(level0[20], level0[21], alpha),
        _eml(level0[22], level0[23], alpha),
        _eml(level0[24], level0[25], alpha),
        _eml(level0[26], level0[27], alpha),
        _eml(level0[28], level0[29], alpha),
        _eml(level0[30], level0[31], alpha),
    )
    level2 = (
        _eml(level1[0], level1[1], alpha),
        _eml(level1[2], level1[3], alpha),
        _eml(level1[4], level1[5], alpha),
        _eml(level1[6], level1[7], alpha),
        _eml(level1[8], level1[9], alpha),
        _eml(level1[10], level1[11], alpha),
        _eml(level1[12], level1[13], alpha),
        _eml(level1[14], level1[15], alpha),
    )
    level3 = (
        _eml(level2[0], level2[1], alpha),
        _eml(level2[2], level2[3], alpha),
        _eml(level2[4], level2[5], alpha),
        _eml(level2[6], level2[7], alpha),
    )
    level4 = (_eml(level3[0], level3[1], alpha), _eml(level3[2], level3[3], alpha))

    if levels == 5:
        grad4 = (_eml_left_grad(cot, level4[0], alpha), _eml_right_grad(cot, level4[1]))
    elif levels == 4:
        grad4 = (cot, zero)
    else:
        grad4 = (zero, zero)

    if levels >= 4:
        grad3 = (
            _eml_left_grad(grad4[0], level3[0], alpha),
            _eml_right_grad(grad4[0], level3[1]),
            _eml_left_grad(grad4[1], level3[2], alpha),
            _eml_right_grad(grad4[1], level3[3]),
        )
    elif levels == 3:
        grad3 = (cot, zero, zero, zero)
    else:
        grad3 = (zero, zero, zero, zero)

    if levels >= 3:
        grad2 = (
            _eml_left_grad(grad3[0], level2[0], alpha),
            _eml_right_grad(grad3[0], level2[1]),
            _eml_left_grad(grad3[1], level2[2], alpha),
            _eml_right_grad(grad3[1], level2[3]),
            _eml_left_grad(grad3[2], level2[4], alpha),
            _eml_right_grad(grad3[2], level2[5]),
            _eml_left_grad(grad3[3], level2[6], alpha),
            _eml_right_grad(grad3[3], level2[7]),
        )
    elif levels == 2:
        grad2 = (cot, zero, zero, zero, zero, zero, zero, zero)
    else:
        grad2 = (zero, zero, zero, zero, zero, zero, zero, zero)

    if levels >= 2:
        grad1 = (
            _eml_left_grad(grad2[0], level1[0], alpha),
            _eml_right_grad(grad2[0], level1[1]),
            _eml_left_grad(grad2[1], level1[2], alpha),
            _eml_right_grad(grad2[1], level1[3]),
            _eml_left_grad(grad2[2], level1[4], alpha),
            _eml_right_grad(grad2[2], level1[5]),
            _eml_left_grad(grad2[3], level1[6], alpha),
            _eml_right_grad(grad2[3], level1[7]),
            _eml_left_grad(grad2[4], level1[8], alpha),
            _eml_right_grad(grad2[4], level1[9]),
            _eml_left_grad(grad2[5], level1[10], alpha),
            _eml_right_grad(grad2[5], level1[11]),
            _eml_left_grad(grad2[6], level1[12], alpha),
            _eml_right_grad(grad2[6], level1[13]),
            _eml_left_grad(grad2[7], level1[14], alpha),
            _eml_right_grad(grad2[7], level1[15]),
        )
    elif levels == 1:
        grad1 = (
            cot,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
        )
    else:
        grad1 = (
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
        )

    grad0 = (
        _eml_left_grad(grad1[0], level0[0], alpha),
        _eml_right_grad(grad1[0], level0[1]),
        _eml_left_grad(grad1[1], level0[2], alpha),
        _eml_right_grad(grad1[1], level0[3]),
        _eml_left_grad(grad1[2], level0[4], alpha),
        _eml_right_grad(grad1[2], level0[5]),
        _eml_left_grad(grad1[3], level0[6], alpha),
        _eml_right_grad(grad1[3], level0[7]),
        _eml_left_grad(grad1[4], level0[8], alpha),
        _eml_right_grad(grad1[4], level0[9]),
        _eml_left_grad(grad1[5], level0[10], alpha),
        _eml_right_grad(grad1[5], level0[11]),
        _eml_left_grad(grad1[6], level0[12], alpha),
        _eml_right_grad(grad1[6], level0[13]),
        _eml_left_grad(grad1[7], level0[14], alpha),
        _eml_right_grad(grad1[7], level0[15]),
        _eml_left_grad(grad1[8], level0[16], alpha),
        _eml_right_grad(grad1[8], level0[17]),
        _eml_left_grad(grad1[9], level0[18], alpha),
        _eml_right_grad(grad1[9], level0[19]),
        _eml_left_grad(grad1[10], level0[20], alpha),
        _eml_right_grad(grad1[10], level0[21]),
        _eml_left_grad(grad1[11], level0[22], alpha),
        _eml_right_grad(grad1[11], level0[23]),
        _eml_left_grad(grad1[12], level0[24], alpha),
        _eml_right_grad(grad1[12], level0[25]),
        _eml_left_grad(grad1[13], level0[26], alpha),
        _eml_right_grad(grad1[13], level0[27]),
        _eml_left_grad(grad1[14], level0[28], alpha),
        _eml_right_grad(grad1[14], level0[29]),
        _eml_left_grad(grad1[15], level0[30], alpha),
        _eml_right_grad(grad1[15], level0[31]),
    )

    for index in tl.static_range(0, 32):
        if index < (1 << levels):
            tl.store(
                grad_values + (base + index) * grad_stride0 + offsets * grad_stride1,
                grad0[index],
                mask=mask,
            )


def _validate_chunk(values: torch.Tensor, levels: int) -> tuple[int, int]:
    if levels < 1 or levels > MAX_CHUNK_LEVELS:
        raise ValueError(f"levels must be in [1, {MAX_CHUNK_LEVELS}], got {levels}")
    if not values.is_cuda:
        raise ValueError("chunked EML kernels require CUDA tensors")
    if values.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"expected float32 or float64, got {values.dtype}")
    if values.ndim != 2:
        raise ValueError(f"expected [nodes,batch], got {tuple(values.shape)}")
    factor = 1 << int(levels)
    if int(values.shape[0]) % factor:
        raise ValueError(f"leading dimension {values.shape[0]} is not divisible by chunk factor {factor}")
    return int(values.shape[0] // factor), int(values.shape[1])


def eml_chunk_forward(
    values: torch.Tensor,
    levels: int,
    *,
    alpha: float = DEFAULT_ALPHA,
    domain: DomainMode = "propagate",
    block_size: int = DEFAULT_BLOCK_SIZE,
    num_warps: int = 4,
    num_stages: int = 3,
) -> torch.Tensor:
    if domain == "raise" and bool(torch.any(values[1::2] <= 0).detach().cpu()):
        raise ValueError("EML log-domain violation: right operands must be positive")
    if domain != "propagate" and domain != "raise":
        raise ValueError(f"unknown domain mode {domain!r}")
    out_nodes, batch = _validate_chunk(values, int(levels))
    out = torch.empty((out_nodes, batch), device=values.device, dtype=values.dtype)
    grid = (out_nodes, triton.cdiv(batch, int(block_size)))
    _eml_chunk_forward_kernel[grid](
        values,
        out,
        batch,
        values.stride(0),
        values.stride(1),
        out.stride(0),
        out.stride(1),
        int(levels),
        float(alpha),
        block_size=int(block_size),
        num_warps=int(num_warps),
        num_stages=int(num_stages),
    )
    return out


def eml_chunk_backward(
    values: torch.Tensor,
    cotangent: torch.Tensor,
    levels: int,
    *,
    alpha: float = DEFAULT_ALPHA,
    block_size: int = DEFAULT_BLOCK_SIZE,
    num_warps: int = 4,
    num_stages: int = 3,
) -> torch.Tensor:
    out_nodes, batch = _validate_chunk(values, int(levels))
    if cotangent.shape != (out_nodes, batch):
        raise ValueError(f"expected cotangent shape {(out_nodes, batch)}, got {tuple(cotangent.shape)}")
    grad = torch.empty_strided(values.shape, values.stride(), device=values.device, dtype=values.dtype)
    grid = (out_nodes, triton.cdiv(batch, int(block_size)))
    _eml_chunk_backward_kernel[grid](
        values,
        cotangent,
        grad,
        batch,
        values.stride(0),
        values.stride(1),
        cotangent.stride(0),
        cotangent.stride(1),
        grad.stride(0),
        grad.stride(1),
        int(levels),
        float(alpha),
        block_size=int(block_size),
        num_warps=int(num_warps),
        num_stages=int(num_stages),
    )
    return grad


def _chunk_plan(depth: int, levels_per_kernel: int) -> list[int]:
    depth = int(depth)
    levels_per_kernel = int(levels_per_kernel)
    if depth < 1:
        raise ValueError("depth must be positive")
    if levels_per_kernel < 1 or levels_per_kernel > MAX_CHUNK_LEVELS:
        raise ValueError(f"levels_per_kernel must be in [1, {MAX_CHUNK_LEVELS}]")
    plan: list[int] = []
    remaining = depth
    while remaining:
        take = min(levels_per_kernel, remaining)
        plan.append(take)
        remaining -= take
    return plan


def eml_tree_forward_chunked(
    leaves: torch.Tensor,
    depth: int | None = None,
    *,
    levels_per_kernel: int = 2,
    alpha: float = DEFAULT_ALPHA,
    domain: DomainMode = "propagate",
    save_boundaries: bool = True,
) -> tuple[torch.Tensor, list[torch.Tensor], list[int]]:
    depth = infer_depth(leaves) if depth is None else int(depth)
    expected = 1 << depth
    if leaves.ndim != 2 or int(leaves.shape[0]) != expected:
        raise ValueError(f"expected leaves shaped [{expected}, batch], got {tuple(leaves.shape)}")
    values = leaves
    boundaries: list[torch.Tensor] = []
    plan = _chunk_plan(depth, levels_per_kernel)
    for levels in plan:
        if save_boundaries:
            boundaries.append(values)
        values = eml_chunk_forward(values, levels, alpha=alpha, domain=domain)
    return values[0], boundaries, plan


def _torch_differentiable_pullback(leaves: torch.Tensor, grad_output: torch.Tensor, *, depth: int, alpha: float) -> torch.Tensor:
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


def _recompute_boundaries(
    leaves: torch.Tensor,
    plan: list[int],
    *,
    alpha: float,
    domain: str,
    saved: dict[int, torch.Tensor] | None = None,
) -> list[torch.Tensor]:
    saved = saved or {}
    values = leaves
    boundaries: list[torch.Tensor] = []
    for index, levels in enumerate(plan):
        if index in saved:
            values = saved[index]
        boundaries.append(values)
        values = eml_chunk_forward(values, levels, alpha=alpha, domain=domain)  # type: ignore[arg-type]
    return boundaries


class TritonChunkedEMLTree(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        leaves: torch.Tensor,
        depth: int,
        levels_per_kernel: int,
        alpha: float,
        memory_policy: str,
        checkpoint_interval: int,
        domain: str,
    ) -> torch.Tensor:
        if memory_policy not in {"save_all", "recompute_all", "checkpointed"}:
            raise ValueError(f"unknown memory policy {memory_policy!r}")
        save_boundaries = memory_policy in {"save_all", "checkpointed"}
        output, boundaries, plan = eml_tree_forward_chunked(
            leaves,
            int(depth),
            levels_per_kernel=int(levels_per_kernel),
            alpha=float(alpha),
            domain=domain,  # type: ignore[arg-type]
            save_boundaries=save_boundaries,
        )
        tensors: list[torch.Tensor] = []
        saved_indices: list[int] = []
        if memory_policy == "save_all":
            tensors = boundaries
            saved_indices = list(range(len(boundaries)))
        elif memory_policy == "checkpointed":
            tensors.append(leaves)
            saved_indices.append(0)
            interval = max(1, int(checkpoint_interval))
            for index, boundary in enumerate(boundaries):
                if index > 0 and index % interval == 0:
                    tensors.append(boundary)
                    saved_indices.append(index)
        else:
            tensors = [leaves]
            saved_indices = [0]
        ctx.save_for_backward(*tensors)
        ctx.depth = int(depth)
        ctx.levels_per_kernel = int(levels_per_kernel)
        ctx.alpha = float(alpha)
        ctx.memory_policy = memory_policy
        ctx.checkpoint_interval = int(checkpoint_interval)
        ctx.domain = domain
        ctx.plan = plan
        ctx.saved_indices = saved_indices
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        saved_tensors = list(ctx.saved_tensors)
        leaves = saved_tensors[0]
        if torch.is_grad_enabled():
            return (
                _torch_differentiable_pullback(leaves, grad_output, depth=ctx.depth, alpha=ctx.alpha),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        if ctx.memory_policy == "save_all":
            boundaries = saved_tensors
        else:
            saved = {index: tensor for index, tensor in zip(ctx.saved_indices, saved_tensors)}
            boundaries = _recompute_boundaries(
                leaves,
                ctx.plan,
                alpha=ctx.alpha,
                domain=ctx.domain,
                saved=saved,
            )
        cotangent = grad_output.reshape(1, -1).contiguous()
        for boundary, levels in zip(reversed(boundaries), reversed(ctx.plan)):
            cotangent = eml_chunk_backward(boundary, cotangent, int(levels), alpha=ctx.alpha)
        return cotangent, None, None, None, None, None, None, None


def triton_eml_tree_chunked(
    leaves: torch.Tensor,
    depth: int | None = None,
    *,
    levels_per_kernel: int = 2,
    alpha: float = DEFAULT_ALPHA,
    memory_policy: MemoryPolicy = "recompute_all",
    checkpoint_interval: int = 2,
    domain: DomainMode = "propagate",
) -> torch.Tensor:
    depth = infer_depth(leaves) if depth is None else int(depth)
    return TritonChunkedEMLTree.apply(
        leaves,
        int(depth),
        int(levels_per_kernel),
        float(alpha),
        memory_policy,
        int(checkpoint_interval),
        domain,
    )


def triton_eml_tree_whole(
    leaves: torch.Tensor,
    depth: int | None = None,
    *,
    alpha: float = DEFAULT_ALPHA,
    memory_policy: MemoryPolicy = "recompute_all",
    domain: DomainMode = "propagate",
) -> torch.Tensor:
    depth = infer_depth(leaves) if depth is None else int(depth)
    if depth > MAX_CHUNK_LEVELS:
        raise ValueError(f"whole-tree Triton path supports depth <= {MAX_CHUNK_LEVELS}, got {depth}")
    return triton_eml_tree_chunked(
        leaves,
        depth,
        levels_per_kernel=depth,
        alpha=alpha,
        memory_policy=memory_policy,
        domain=domain,
    )


def expected_chunk_kernel_launches(depth: int, levels_per_kernel: int, memory_policy: str) -> dict[str, int]:
    chunks = len(_chunk_plan(depth, levels_per_kernel))
    forward = chunks
    backward = chunks
    recompute_forward = 0 if memory_policy == "save_all" else chunks
    return {
        "forward": forward,
        "backward": backward,
        "recompute_forward_in_backward": recompute_forward,
        "total_first_order_forward_plus_backward": forward + backward + recompute_forward,
    }
