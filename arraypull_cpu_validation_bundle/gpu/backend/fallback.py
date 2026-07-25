"""Fallback helpers for GPU ArrayPull."""

from __future__ import annotations

from typing import Any, Callable

import torch


def should_use_triton(leaves: torch.Tensor) -> tuple[bool, str]:
    if not isinstance(leaves, torch.Tensor):
        return False, "input is not a tensor"
    if not leaves.is_cuda:
        return False, "input is not CUDA"
    if leaves.dtype not in (torch.float32, torch.float64):
        return False, f"dtype {leaves.dtype} is not supported by Triton EML path"
    if leaves.ndim != 2:
        return False, f"expected [leaves,batch], got {tuple(leaves.shape)}"
    return True, "Triton path supported"


def eager_fallback(graph_module: Any) -> Callable:
    return graph_module.forward


def inductor_or_eager_fallback(graph_module: Any, example_inputs: list[Any]) -> tuple[Callable, dict[str, Any]]:
    try:
        from torch._inductor.compile_fx import compile_fx

        return compile_fx(graph_module, example_inputs), {"compiled_with_inductor": True}
    except Exception as exc:
        return graph_module.forward, {"compiled_with_inductor": False, "fallback_error": repr(exc)}
