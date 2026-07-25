"""PyTorch custom-operator capability detection for ArrayPull GPU ops.

This module intentionally keeps the active backend on the tested autograd
wrapper.  It records whether the installed PyTorch build exposes the supported
``torch.library`` APIs needed for a traceable Triton custom op and gives future
work a single guarded place to switch the backend once opcheck/autograd/vmap
coverage is complete.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from ..kernels.eml_chunked import (
    _chunk_plan,
    _recompute_boundaries,
    _torch_differentiable_pullback,
    eml_chunk_backward,
    eml_tree_forward_chunked,
)


REQUIRED_TORCH_LIBRARY_APIS = (
    "triton_op",
    "wrap_triton",
    "register_autograd",
    "register_fake",
    "register_vmap",
    "opcheck",
)


def torch_library_capabilities() -> dict[str, Any]:
    available = {name: bool(hasattr(torch.library, name)) for name in REQUIRED_TORCH_LIBRARY_APIS}
    return {
        "torch_version": torch.__version__,
        "available": available,
        "all_required_available": all(available.values()),
    }


_CHUNKED_OP: Any | None = None
_CHUNKED_BACKWARD_OP: Any | None = None
_REGISTRATION_ERROR: str | None = None


def _decode_memory_policy(value: int) -> str:
    return ("recompute_all", "save_all", "checkpointed")[int(value)]


def _decode_domain(value: int) -> str:
    return "raise" if int(value) else "propagate"


def memory_policy_code(value: str) -> int:
    if value in {"recompute", "recompute_all"}:
        return 0
    if value in {"saved", "save_all"}:
        return 1
    if value == "checkpointed":
        return 2
    raise ValueError(f"unknown memory policy {value!r}")


def domain_code(value: str) -> int:
    if value == "propagate":
        return 0
    if value == "raise":
        return 1
    raise ValueError(f"unknown domain mode {value!r}")


def ensure_registered_ops() -> Any | None:
    """Register and return the experimental traceable chunked EML op if possible."""
    global _CHUNKED_OP, _CHUNKED_BACKWARD_OP, _REGISTRATION_ERROR
    if _CHUNKED_OP is not None:
        return _CHUNKED_OP
    if _REGISTRATION_ERROR is not None:
        return None
    if not hasattr(torch.library, "custom_op"):
        _REGISTRATION_ERROR = "torch.library.custom_op is unavailable"
        return None

    try:

        @torch.library.custom_op("arraypull::eml_tree_chunked", mutates_args=())
        def eml_tree_chunked_op(
            leaves: Tensor,
            depth: int,
            levels_per_kernel: int,
            alpha: float,
            memory_policy: int,
            checkpoint_interval: int,
            domain: int,
        ) -> Tensor:
            output, _, _ = eml_tree_forward_chunked(
                leaves,
                int(depth),
                levels_per_kernel=int(levels_per_kernel),
                alpha=float(alpha),
                domain=_decode_domain(domain),  # type: ignore[arg-type]
                save_boundaries=False,
            )
            return output

        @torch.library.custom_op("arraypull::eml_tree_chunked_backward", mutates_args=())
        def eml_tree_chunked_backward_op(
            leaves: Tensor,
            grad_output: Tensor,
            depth: int,
            levels_per_kernel: int,
            alpha: float,
            memory_policy: int,
            checkpoint_interval: int,
            domain: int,
        ) -> Tensor:
            del memory_policy, checkpoint_interval
            plan = _chunk_plan(int(depth), int(levels_per_kernel))
            boundaries = _recompute_boundaries(
                leaves,
                plan,
                alpha=float(alpha),
                domain=_decode_domain(domain),
                saved={0: leaves},
            )
            cotangent = grad_output.reshape(1, -1).contiguous()
            for boundary, levels in zip(reversed(boundaries), reversed(plan)):
                cotangent = eml_chunk_backward(boundary, cotangent, int(levels), alpha=float(alpha))
            return cotangent

        @torch.library.register_fake(eml_tree_chunked_op)
        def _fake(
            leaves: Tensor,
            depth: int,
            levels_per_kernel: int,
            alpha: float,
            memory_policy: int,
            checkpoint_interval: int,
            domain: int,
        ) -> Tensor:
            del depth, levels_per_kernel, alpha, memory_policy, checkpoint_interval, domain
            if leaves.ndim != 2:
                raise ValueError("arraypull::eml_tree_chunked expects [leaves,batch]")
            return leaves.new_empty((leaves.shape[1],))

        @torch.library.register_fake(eml_tree_chunked_backward_op)
        def _fake_backward(
            leaves: Tensor,
            grad_output: Tensor,
            depth: int,
            levels_per_kernel: int,
            alpha: float,
            memory_policy: int,
            checkpoint_interval: int,
            domain: int,
        ) -> Tensor:
            del grad_output, depth, levels_per_kernel, alpha, memory_policy, checkpoint_interval, domain
            return torch.empty_strided(tuple(leaves.shape), tuple(leaves.stride()), device=leaves.device, dtype=leaves.dtype)

        def _setup_context(ctx, inputs, output) -> None:
            del output
            leaves, depth, levels_per_kernel, alpha, memory_policy, checkpoint_interval, domain = inputs
            ctx.save_for_backward(leaves)
            ctx.depth = int(depth)
            ctx.levels_per_kernel = int(levels_per_kernel)
            ctx.alpha = float(alpha)
            ctx.memory_policy = int(memory_policy)
            ctx.checkpoint_interval = int(checkpoint_interval)
            ctx.domain = int(domain)

        def _backward(ctx, grad_output: Tensor):
            (leaves,) = ctx.saved_tensors
            depth = int(ctx.depth)
            alpha = float(ctx.alpha)
            is_fake = type(leaves).__name__ == "FakeTensor" or hasattr(leaves, "fake_mode")
            if torch.is_grad_enabled() and not is_fake:
                return (
                    _torch_differentiable_pullback(leaves, grad_output, depth=depth, alpha=alpha),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            grad_leaves = eml_tree_chunked_backward_op(
                leaves,
                grad_output,
                depth,
                int(ctx.levels_per_kernel),
                alpha,
                int(ctx.memory_policy),
                int(ctx.checkpoint_interval),
                int(ctx.domain),
            )
            return grad_leaves, None, None, None, None, None, None

        torch.library.register_autograd(eml_tree_chunked_op, _backward, setup_context=_setup_context)

        @torch.library.register_vmap(eml_tree_chunked_op)
        def _vmap(info, in_dims, leaves, depth, levels_per_kernel, alpha, memory_policy, checkpoint_interval, domain):
            leaf_dim = in_dims[0]
            if leaf_dim is None:
                return eml_tree_chunked_op(
                    leaves, depth, levels_per_kernel, alpha, memory_policy, checkpoint_interval, domain
                ), None
            moved = leaves.movedim(leaf_dim, 0)
            if moved.ndim != 3:
                outputs = [
                    eml_tree_chunked_op(
                        moved[index],
                        depth,
                        levels_per_kernel,
                        alpha,
                        memory_policy,
                        checkpoint_interval,
                        domain,
                    )
                    for index in range(int(info.batch_size))
                ]
                return torch.stack(outputs, dim=0), 0
            folded = moved.permute(1, 0, 2).contiguous().reshape(moved.shape[1], -1)
            out = eml_tree_chunked_op(
                folded,
                depth,
                levels_per_kernel,
                alpha,
                memory_policy,
                checkpoint_interval,
                domain,
            )
            return out.reshape(int(info.batch_size), moved.shape[2]), 0

        @torch.library.register_vmap(eml_tree_chunked_backward_op)
        def _vmap_backward(
            info,
            in_dims,
            leaves,
            grad_output,
            depth,
            levels_per_kernel,
            alpha,
            memory_policy,
            checkpoint_interval,
            domain,
        ):
            leaf_dim, grad_dim = in_dims[:2]
            moved_leaves = leaves.movedim(leaf_dim, 0) if leaf_dim is not None else leaves.unsqueeze(0)
            moved_grad = grad_output.movedim(grad_dim, 0) if grad_dim is not None else grad_output.unsqueeze(0)
            outputs = [
                eml_tree_chunked_backward_op(
                    moved_leaves[index],
                    moved_grad[index],
                    depth,
                    levels_per_kernel,
                    alpha,
                    memory_policy,
                    checkpoint_interval,
                    domain,
                )
                for index in range(int(info.batch_size))
            ]
            return torch.stack(outputs, dim=0), 0

        _CHUNKED_OP = eml_tree_chunked_op
        _CHUNKED_BACKWARD_OP = eml_tree_chunked_backward_op
        return _CHUNKED_OP
    except Exception as exc:  # pragma: no cover - depends on torch.library internals
        _REGISTRATION_ERROR = repr(exc)
        return None


def registration_status() -> dict[str, Any]:
    capabilities = torch_library_capabilities()
    op = ensure_registered_ops() if capabilities["all_required_available"] else None
    return {
        **capabilities,
        "active_traceable_operator": op is not None,
        "registration_error": _REGISTRATION_ERROR,
        "reason": "registered arraypull::eml_tree_chunked custom op"
        if op is not None
        else "installed PyTorch build does not expose every required torch.library hook"
        if not capabilities["all_required_available"]
        else "custom op registration failed",
        "backward_memory_policy": "registered op recomputes chunk boundaries because only the root tensor is returned",
    }


__all__ = [
    "domain_code",
    "ensure_registered_ops",
    "memory_policy_code",
    "registration_status",
    "torch_library_capabilities",
]
