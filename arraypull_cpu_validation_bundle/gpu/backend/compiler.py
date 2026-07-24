"""Named PyTorch compiler backend for the experimental GPU ArrayPull path."""

from __future__ import annotations

from typing import Any, Callable

import torch

from .fallback import inductor_or_eager_fallback, should_use_triton
from .rewrite import rewrite_eml_regions


class ArrayPullGPUBackend:
    """Callable backend for ``torch.compile(..., backend="arraypull")``.

    The backend rewrites eligible EML tree regions to the Triton implementation
    and leaves unsupported graphs as ordinary FX execution.  It records every
    compile call so benchmark scripts can report matched-region coverage.
    """

    def __init__(
        self,
        *,
        save_mode: str = "recompute",
        domain: str = "propagate",
        strategy: str = "auto",
        levels_per_kernel: int | None = None,
        memory_policy: str = "recompute_all",
        checkpoint_interval: int = 2,
    ) -> None:
        self.save_mode = save_mode
        self.domain = domain
        self.strategy = strategy
        self.levels_per_kernel = levels_per_kernel
        self.memory_policy = memory_policy
        self.checkpoint_interval = int(checkpoint_interval)
        self.records: list[dict[str, Any]] = []

    def __call__(self, graph_module: Any, example_inputs: list[Any]) -> Callable:
        input_ok = True
        input_reason = "no tensor input observed"
        tensor_inputs = [value for value in example_inputs if isinstance(value, torch.Tensor)]
        if tensor_inputs:
            input_ok, input_reason = should_use_triton(tensor_inputs[0])
        if not input_ok:
            nodes = list(graph_module.graph.nodes)
            calls = [node for node in nodes if node.op in {"call_function", "call_method", "call_module"}]
            compiled, fallback_record = inductor_or_eager_fallback(graph_module, example_inputs)
            self.records.append(
                {
                    "rewritten_regions": 0,
                    "matched_regions": 0,
                    "input_supported": False,
                    "input_reason": input_reason,
                    "graph_nodes_before": len(nodes),
                    "graph_nodes_after": len(nodes),
                    "call_nodes_before": len(calls),
                    "call_nodes_after": len(calls),
                    "regions": [],
                    "lowering": fallback_record,
                }
            )
            return compiled

        summary = rewrite_eml_regions(
            graph_module,
            example_tensor=tensor_inputs[0] if tensor_inputs else None,
            strategy=self.strategy,
            save_mode=self.save_mode,
            levels_per_kernel=self.levels_per_kernel,
            memory_policy=self.memory_policy,
            checkpoint_interval=self.checkpoint_interval,
            domain=self.domain,
        )
        record = {
            "strategy": self.strategy,
            "levels_per_kernel": self.levels_per_kernel,
            "memory_policy": self.memory_policy,
            "checkpoint_interval": self.checkpoint_interval,
            "rewritten_regions": summary.rewritten_regions,
            "matched_regions": summary.matched_regions,
            "input_supported": input_ok,
            "input_reason": input_reason,
            "graph_nodes_before": summary.graph_nodes_before,
            "graph_nodes_after": summary.graph_nodes_after,
            "call_nodes_before": summary.call_nodes_before,
            "call_nodes_after": summary.call_nodes_after,
            "regions": summary.regions,
        }
        compiled, lowering = inductor_or_eager_fallback(graph_module, example_inputs)
        record["lowering"] = lowering
        self.records.append(record)
        return compiled


_REGISTERED = False


def _arraypull_backend(graph_module: Any, example_inputs: list[Any]) -> Callable:
    backend = ArrayPullGPUBackend()
    return backend(graph_module, example_inputs)


def register_arraypull_backend() -> bool:
    """Register ``backend="arraypull"`` with TorchDynamo when available."""
    global _REGISTERED
    if _REGISTERED:
        return True
    if not hasattr(torch, "_dynamo") or not hasattr(torch._dynamo, "register_backend"):
        return False
    try:
        torch._dynamo.register_backend(_arraypull_backend, name="arraypull")
    except Exception as exc:
        # Re-registering a name raises on some PyTorch releases.  Treat that as
        # usable if the backend can still be selected by name.
        if "already" not in repr(exc).lower():
            raise
    _REGISTERED = True
    return True


__all__ = ["ArrayPullGPUBackend", "register_arraypull_backend"]
