"""Specialized Triton forward kernels for balanced EML trees."""

from __future__ import annotations

import math
from typing import Literal

import torch
import triton
import triton.language as tl

DEFAULT_ALPHA = 0.01
DEFAULT_BLOCK_SIZE = 128
DomainMode = Literal["propagate", "raise"]


@triton.jit
def _eml_level_forward_kernel(
    values,
    out,
    batch: tl.constexpr,
    in_stride0: tl.constexpr,
    in_stride1: tl.constexpr,
    out_stride0: tl.constexpr,
    out_stride1: tl.constexpr,
    alpha: tl.constexpr,
    block_size: tl.constexpr,
):
    node = tl.program_id(0)
    batch_block = tl.program_id(1)
    offsets = batch_block * block_size + tl.arange(0, block_size)
    mask = offsets < batch

    left = tl.load(values + (2 * node) * in_stride0 + offsets * in_stride1, mask=mask)
    right = tl.load(values + (2 * node + 1) * in_stride0 + offsets * in_stride1, mask=mask)
    result = tl.exp(alpha * left) - tl.log(right)
    tl.store(out + node * out_stride0 + offsets * out_stride1, result, mask=mask)


def _validate_level_input(values: torch.Tensor) -> tuple[int, int]:
    if not values.is_cuda:
        raise ValueError("Triton EML kernels require CUDA tensors")
    if values.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"expected float32 or float64, got {values.dtype}")
    if values.ndim != 2:
        raise ValueError(f"expected a 2D tensor shaped [nodes, batch], got {tuple(values.shape)}")
    if values.shape[0] % 2 != 0:
        raise ValueError("each EML level needs an even number of inputs")
    return int(values.shape[0] // 2), int(values.shape[1])


def _check_log_domain(values: torch.Tensor, mode: DomainMode) -> None:
    if mode == "propagate":
        return
    if mode != "raise":
        raise ValueError(f"unknown domain mode {mode!r}")
    if bool(torch.any(values[1::2] <= 0).detach().cpu()):
        raise ValueError("EML log-domain violation: right operands must be positive")


def eml_level_forward(
    values: torch.Tensor,
    *,
    alpha: float = DEFAULT_ALPHA,
    domain: DomainMode = "propagate",
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> torch.Tensor:
    """Compute one EML tree level with one Triton kernel launch.

    The kernel fuses multiplication, exponential, logarithm, and subtraction
    for every node at the level.  Input may be noncontiguous as long as it is a
    2D CUDA tensor.
    """
    n_nodes, batch = _validate_level_input(values)
    _check_log_domain(values, domain)
    out = torch.empty((n_nodes, batch), device=values.device, dtype=values.dtype)
    grid = (n_nodes, triton.cdiv(batch, int(block_size)))
    _eml_level_forward_kernel[grid](
        values,
        out,
        batch,
        values.stride(0),
        values.stride(1),
        out.stride(0),
        out.stride(1),
        float(alpha),
        block_size=int(block_size),
    )
    return out


def infer_depth(leaves: torch.Tensor) -> int:
    if leaves.ndim != 2:
        raise ValueError("expected leaves shaped [2**depth, batch]")
    count = int(leaves.shape[0])
    if count < 2 or count & (count - 1):
        raise ValueError(f"leading dimension must be a power of two >= 2, got {count}")
    return int(math.log2(count))


def eml_tree_forward_levels(
    leaves: torch.Tensor,
    depth: int | None = None,
    *,
    alpha: float = DEFAULT_ALPHA,
    domain: DomainMode = "propagate",
    save_intermediates: bool = True,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Evaluate a full balanced EML tree and optionally retain level inputs."""
    depth = infer_depth(leaves) if depth is None else int(depth)
    expected = 1 << depth
    if leaves.ndim != 2 or int(leaves.shape[0]) != expected:
        raise ValueError(f"expected leaves shaped [{expected}, batch], got {tuple(leaves.shape)}")
    values = leaves
    levels: list[torch.Tensor] = []
    for _ in range(depth):
        if save_intermediates:
            levels.append(values)
        values = eml_level_forward(
            values,
            alpha=alpha,
            domain=domain,
            block_size=block_size,
        )
    return values[0], levels
