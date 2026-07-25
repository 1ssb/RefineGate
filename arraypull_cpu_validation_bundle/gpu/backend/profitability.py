"""Conservative strategy selection for GPU ArrayPull rewrites."""

from __future__ import annotations

import dataclasses
import os
from typing import Any, Literal

import torch

from ..kernels.eml_chunked import MAX_CHUNK_LEVELS, expected_chunk_kernel_launches

RewriteStrategy = Literal["none", "per_level", "whole_tree", "chunked"]
MemoryPolicy = Literal["save_all", "recompute_all", "checkpointed"]


@dataclasses.dataclass(frozen=True)
class ProfitabilityDecision:
    rewrite: bool
    strategy: RewriteStrategy
    reason: str
    levels_per_kernel: int | None = None
    memory_policy: MemoryPolicy = "recompute_all"
    checkpoint_interval: int = 2
    save_mode: str = "recompute"
    expected_launches: dict[str, int] = dataclasses.field(default_factory=dict)
    estimated_saved_tensor_bytes: int | None = None
    features: dict[str, Any] = dataclasses.field(default_factory=dict)

    def asdict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _element_size(dtype: torch.dtype) -> int:
    if dtype in (torch.float16, torch.bfloat16):
        return 2
    if dtype == torch.float64:
        return 8
    return 4


def _per_level_launches(depth: int, save_mode: str) -> dict[str, int]:
    recompute = int(depth) if save_mode == "recompute" else 0
    return {
        "forward": int(depth),
        "backward": int(depth),
        "recompute_forward_in_backward": recompute,
        "total_first_order_forward_plus_backward": int(depth) * 2 + recompute,
    }


def _estimate_per_level_saved_bytes(depth: int, batch: int, dtype: torch.dtype, save_mode: str) -> int:
    item = _element_size(dtype)
    if save_mode == "recompute":
        return (1 << int(depth)) * int(batch) * item
    return sum((1 << level) * int(batch) * item for level in range(1, int(depth) + 1))


def _chunk_plan(depth: int, levels_per_kernel: int) -> list[int]:
    plan = []
    remaining = int(depth)
    while remaining:
        take = min(int(levels_per_kernel), remaining)
        plan.append(take)
        remaining -= take
    return plan


def _estimate_chunk_saved_bytes(
    depth: int,
    batch: int,
    dtype: torch.dtype,
    levels_per_kernel: int,
    memory_policy: str,
    checkpoint_interval: int,
) -> int:
    item = _element_size(dtype)
    plan = _chunk_plan(depth, levels_per_kernel)
    sizes = []
    nodes = 1 << int(depth)
    for index, levels in enumerate(plan):
        if memory_policy == "save_all":
            sizes.append(nodes)
        elif memory_policy == "checkpointed" and (index == 0 or index % max(1, int(checkpoint_interval)) == 0):
            sizes.append(nodes)
        elif memory_policy == "recompute_all" and index == 0:
            sizes.append(nodes)
        nodes >>= int(levels)
    return int(sum(sizes) * int(batch) * item)


def decide_region(
    region: Any,
    sample: torch.Tensor,
    *,
    strategy: str = "auto",
    save_mode: str = "recompute",
    levels_per_kernel: int | None = None,
    memory_policy: str = "recompute_all",
    checkpoint_interval: int = 2,
) -> ProfitabilityDecision:
    """Choose a GPU rewrite strategy for one matched EML tree region.

    The default policy is deliberately conservative.  Benchmarks may force a
    strategy to evaluate a hypothesis, but production-style backend use should
    leave uncertain regions to standard PyTorch/Inductor.
    """
    depth = int(region.depth)
    batch = int(sample.shape[1]) if sample.ndim == 2 else 0
    dtype = sample.dtype
    contiguous = bool(sample.is_contiguous())
    total_leaf_values = int((1 << depth) * max(batch, 0))
    features = {
        "depth": depth,
        "batch": batch,
        "dtype": str(dtype),
        "contiguous": contiguous,
        "total_leaf_values": total_leaf_values,
        "requires_grad": bool(sample.requires_grad),
        "device": str(sample.device),
    }

    if strategy == "none":
        return ProfitabilityDecision(False, "none", "forced no rewrite", features=features)
    if not sample.is_cuda:
        return ProfitabilityDecision(False, "none", "input is not CUDA", features=features)
    if dtype not in (torch.float32, torch.float64):
        return ProfitabilityDecision(False, "none", f"dtype {dtype} is unsupported", features=features)
    if sample.ndim != 2:
        return ProfitabilityDecision(False, "none", f"expected rank-2 [leaves,batch], got {tuple(sample.shape)}", features=features)
    if not contiguous and strategy == "auto":
        return ProfitabilityDecision(False, "none", "noncontiguous layout left to Inductor in auto mode", features=features)

    if strategy == "per_level":
        launches = _per_level_launches(depth, save_mode)
        return ProfitabilityDecision(
            True,
            "per_level",
            "forced per-level Triton rewrite",
            save_mode=save_mode,
            expected_launches=launches,
            estimated_saved_tensor_bytes=_estimate_per_level_saved_bytes(depth, batch, dtype, save_mode),
            features=features,
        )

    if strategy == "whole_tree":
        if depth > MAX_CHUNK_LEVELS:
            return ProfitabilityDecision(False, "none", f"whole-tree supports depth <= {MAX_CHUNK_LEVELS}", features=features)
        policy = _coerce_memory_policy(memory_policy)
        launches = expected_chunk_kernel_launches(depth, depth, policy)
        return ProfitabilityDecision(
            True,
            "whole_tree",
            "forced whole-tree Triton rewrite",
            levels_per_kernel=depth,
            memory_policy=policy,
            checkpoint_interval=max(1, int(checkpoint_interval)),
            expected_launches=launches,
            estimated_saved_tensor_bytes=_estimate_chunk_saved_bytes(
                depth, batch, dtype, depth, policy, checkpoint_interval
            ),
            features=features,
        )

    if strategy == "chunked":
        lpk = int(levels_per_kernel or min(MAX_CHUNK_LEVELS, max(1, depth)))
        if lpk < 1 or lpk > MAX_CHUNK_LEVELS:
            return ProfitabilityDecision(False, "none", f"levels_per_kernel {lpk} is unsupported", features=features)
        policy = _coerce_memory_policy(memory_policy)
        launches = expected_chunk_kernel_launches(depth, lpk, policy)
        return ProfitabilityDecision(
            True,
            "chunked",
            "forced chunked Triton rewrite",
            levels_per_kernel=lpk,
            memory_policy=policy,
            checkpoint_interval=max(1, int(checkpoint_interval)),
            expected_launches=launches,
            estimated_saved_tensor_bytes=_estimate_chunk_saved_bytes(
                depth, batch, dtype, lpk, policy, checkpoint_interval
            ),
            features=features,
        )

    if strategy != "auto":
        return ProfitabilityDecision(False, "none", f"unknown strategy {strategy!r}", features=features)

    if os.environ.get("ARRAYPULL_ENABLE_EXPERIMENTAL_AUTO_REWRITE", "").lower() not in {"1", "true", "yes"}:
        return ProfitabilityDecision(
            False,
            "none",
            (
                "auto rewrite disabled by local calibration: registered backend integration erased "
                "the direct whole-tree kernel speedup on the measured RTX 4090 rows"
            ),
            features=features,
        )

    if depth < 3:
        return ProfitabilityDecision(False, "none", "shallow tree: compile and custom-op costs dominate", features=features)
    if batch < 128:
        return ProfitabilityDecision(False, "none", "small batch: insufficient work per launch", features=features)
    if dtype == torch.float64 and batch < 256:
        return ProfitabilityDecision(False, "none", "FP64 small-batch path left to Inductor", features=features)

    if depth <= MAX_CHUNK_LEVELS:
        policy = "save_all"
        launches = expected_chunk_kernel_launches(depth, depth, policy)
        return ProfitabilityDecision(
            True,
            "whole_tree",
            "auto selected whole-tree fusion for moderate depth and batch",
            levels_per_kernel=depth,
            memory_policy=policy,
            checkpoint_interval=1,
            expected_launches=launches,
            estimated_saved_tensor_bytes=_estimate_chunk_saved_bytes(depth, batch, dtype, depth, policy, 1),
            features=features,
        )

    if depth <= 10 and batch >= 256:
        lpk = int(levels_per_kernel or 4)
        policy = "checkpointed"
        launches = expected_chunk_kernel_launches(depth, lpk, policy)
        return ProfitabilityDecision(
            True,
            "chunked",
            "auto selected chunked fusion for deeper repeated tree",
            levels_per_kernel=lpk,
            memory_policy=policy,
            checkpoint_interval=max(1, int(checkpoint_interval)),
            expected_launches=launches,
            estimated_saved_tensor_bytes=_estimate_chunk_saved_bytes(
                depth, batch, dtype, lpk, policy, checkpoint_interval
            ),
            features=features,
        )

    return ProfitabilityDecision(
        False,
        "none",
        "outside current profitable/implemented depth-batch envelope",
        features=features,
    )


def _coerce_memory_policy(value: str) -> MemoryPolicy:
    if value in {"save_all", "recompute_all", "checkpointed"}:
        return value  # type: ignore[return-value]
    if value == "saved":
        return "save_all"
    if value == "recompute":
        return "recompute_all"
    raise ValueError(f"unknown memory policy {value!r}")


__all__ = ["ProfitabilityDecision", "decide_region"]
