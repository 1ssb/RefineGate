"""Strict CPU prototype of the ArrayPull balanced-tree pull-through rewrite.

The rewrite is deliberately conservative.  It only accepts a complete, balanced
binary tree whose every internal node is exactly

    exp(alpha * left) - log(right)

and whose leaves are consecutive slices of one leading-axis tensor.  Any extra
operation, shared interior node, missing leaf, heterogeneous operator, or
unbalanced topology causes a transparent fallback to the original FX graph.
"""

from __future__ import annotations

import dataclasses
import math
import operator
from typing import Any

try:
    import torch
    from torch import Tensor
except ImportError as exc:  # pragma: no cover
    raise ImportError("The ArrayPull PyTorch prototype requires PyTorch") from exc


DEFAULT_ALPHA = 0.01


def nodewise_eml_tree(leaves: Tensor, depth: int, alpha: float = DEFAULT_ALPHA) -> Tensor:
    """Reference implementation with one Python/PyTorch node per tree node."""
    expected = 1 << int(depth)
    if leaves.ndim < 1 or leaves.shape[0] != expected:
        raise ValueError(f"expected leading dimension {expected}, got {tuple(leaves.shape)}")
    values = [leaves[i] for i in range(expected)]
    for _ in range(depth):
        values = [
            torch.exp(alpha * values[i]) - torch.log(values[i + 1])
            for i in range(0, len(values), 2)
        ]
    return values[0]


def levelwise_eml_tree(leaves: Tensor, depth: int, alpha: float = DEFAULT_ALPHA) -> Tensor:
    """Vectorize all independent nodes at each depth into one tensor program."""
    expected = 1 << int(depth)
    if leaves.ndim < 1 or leaves.shape[0] != expected:
        raise ValueError(f"expected leading dimension {expected}, got {tuple(leaves.shape)}")
    values = leaves
    for _ in range(depth):
        values = torch.exp(alpha * values[0::2]) - torch.log(values[1::2])
    return values[0]


class RecomputeLevelwiseEMLTree(torch.autograd.Function):
    """One reverse node, saving only leaves and recomputing levels in backward.

    Recomputing from the saved input keeps the backward differentiable, so the
    prototype supports second-order derivatives instead of silently truncating
    them.  This is a research implementation, not a device-specific kernel.
    """

    @staticmethod
    def forward(ctx, leaves: Tensor, depth: int, alpha: float) -> Tensor:
        depth = int(depth)
        alpha = float(alpha)
        output = levelwise_eml_tree(leaves, depth, alpha)
        ctx.save_for_backward(leaves)
        ctx.depth = depth
        ctx.alpha = alpha
        return output

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        (leaves,) = ctx.saved_tensors
        alpha = ctx.alpha
        values = leaves
        levels: list[Tensor] = []
        for _ in range(ctx.depth):
            levels.append(values)
            values = torch.exp(alpha * values[0::2]) - torch.log(values[1::2])

        cotangent = grad_output.unsqueeze(0)
        for values in reversed(levels):
            left = values[0::2]
            right = values[1::2]
            grad_left = cotangent * alpha * torch.exp(alpha * left)
            grad_right = -cotangent / right
            cotangent = torch.stack((grad_left, grad_right), dim=1).reshape_as(values)
        return cotangent, None, None


def custom_levelwise_eml_tree(
    leaves: Tensor, depth: int, alpha: float = DEFAULT_ALPHA
) -> Tensor:
    return RecomputeLevelwiseEMLTree.apply(leaves, int(depth), float(alpha))


@dataclasses.dataclass
class _Parsed:
    depth: int
    leaves: list[int]
    alphas: list[float]
    used: set[Any]


@dataclasses.dataclass
class MatchResult:
    matched: bool
    reason: str
    depth: int | None = None
    leaves: int | None = None
    alpha: float | None = None
    placeholder_index: int | None = None
    returns_tuple: bool = True
    call_nodes_before: int = 0
    matched_call_nodes: int = 0
    conceptual_call_nodes_after: int = 1
    graph_nodes_before: int = 0


def _is_scalar(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _unwrap_output(output_node: Any) -> tuple[Any, bool] | tuple[None, bool]:
    if not output_node.args:
        return None, False
    value = output_node.args[0]
    if isinstance(value, (tuple, list)):
        if len(value) != 1:
            return None, True
        return value[0], True
    return value, False


def match_balanced_eml_tree(graph_module: Any) -> MatchResult:
    """Recognize the exact safe subset accepted by the prototype backend."""
    nodes = list(graph_module.graph.nodes)
    call_nodes = [n for n in nodes if n.op in {"call_function", "call_method", "call_module"}]
    base = MatchResult(
        matched=False,
        reason="unclassified",
        call_nodes_before=len(call_nodes),
        graph_nodes_before=len(nodes),
    )
    placeholders = [n for n in nodes if n.op == "placeholder"]
    outputs = [n for n in nodes if n.op == "output"]
    if len(placeholders) != 1:
        base.reason = f"expected one tensor placeholder, found {len(placeholders)}"
        return base
    if len(outputs) != 1:
        base.reason = f"expected one graph output, found {len(outputs)}"
        return base
    placeholder = placeholders[0]
    root, returns_tuple = _unwrap_output(outputs[0])
    base.returns_tuple = returns_tuple
    if root is None:
        base.reason = "output is not a single tensor"
        return base

    def parse(node: Any) -> _Parsed:
        if node.op == "call_function" and node.target is operator.getitem:
            if len(node.args) != 2 or node.args[0] is not placeholder:
                raise ValueError("leaf getitem does not index the sole input")
            index = node.args[1]
            if not isinstance(index, int) or index < 0:
                raise ValueError("leaf index is not a non-negative integer")
            return _Parsed(0, [index], [], {node})

        if not (node.op == "call_function" and node.target is operator.sub):
            raise ValueError("interior node is not subtraction")
        if len(node.args) != 2:
            raise ValueError("subtraction does not have two positional arguments")
        exp_node, log_node = node.args
        if not (getattr(exp_node, "op", None) == "call_function" and exp_node.target is torch.exp):
            raise ValueError("left branch is not torch.exp")
        if not (getattr(log_node, "op", None) == "call_function" and log_node.target is torch.log):
            raise ValueError("right branch is not torch.log")
        if len(exp_node.args) != 1 or len(log_node.args) != 1:
            raise ValueError("exp/log arity mismatch")
        mul_node = exp_node.args[0]
        if not (getattr(mul_node, "op", None) == "call_function" and mul_node.target is operator.mul):
            raise ValueError("exp input is not alpha * left")
        if len(mul_node.args) != 2:
            raise ValueError("multiplication arity mismatch")
        first, second = mul_node.args
        if _is_scalar(first) and not _is_scalar(second):
            alpha, left_node = float(first), second
        elif _is_scalar(second) and not _is_scalar(first):
            alpha, left_node = float(second), first
        else:
            raise ValueError("multiplication must contain one scalar alpha")
        right_node = log_node.args[0]
        left = parse(left_node)
        right = parse(right_node)
        if left.depth != right.depth:
            raise ValueError("tree is not balanced")
        used = left.used | right.used | {node, exp_node, log_node, mul_node}
        if len(used) != len(left.used) + len(right.used) + 4:
            raise ValueError("shared interior nodes or repeated leaves are not accepted")
        return _Parsed(
            depth=left.depth + 1,
            leaves=left.leaves + right.leaves,
            alphas=left.alphas + right.alphas + [alpha],
            used=used,
        )

    try:
        parsed = parse(root)
    except (AttributeError, TypeError, ValueError) as exc:
        base.reason = str(exc)
        return base

    expected_leaves = 1 << parsed.depth
    if len(parsed.leaves) != expected_leaves:
        base.reason = "leaf count is inconsistent with depth"
        return base
    if parsed.leaves != list(range(expected_leaves)):
        base.reason = "leaves are not consecutive and ordered"
        return base
    if not parsed.alphas:
        base.reason = "no EML interior nodes found"
        return base
    alpha = parsed.alphas[0]
    if not all(math.isclose(a, alpha, rel_tol=0.0, abs_tol=0.0) for a in parsed.alphas):
        base.reason = "alpha differs across interior nodes"
        return base
    all_call_nodes = set(call_nodes)
    if parsed.used != all_call_nodes:
        extras = len(all_call_nodes - parsed.used)
        base.reason = f"graph contains {extras} unmatched call node(s)"
        return base
    if any(len(node.users) != 1 for node in parsed.used if node is not root):
        base.reason = "a matched node has multiple users"
        return base

    return MatchResult(
        matched=True,
        reason="exact balanced homogeneous EML tree",
        depth=parsed.depth,
        leaves=expected_leaves,
        alpha=alpha,
        placeholder_index=0,
        returns_tuple=returns_tuple,
        call_nodes_before=len(call_nodes),
        matched_call_nodes=len(parsed.used),
        conceptual_call_nodes_after=1,
        graph_nodes_before=len(nodes),
    )


class ArrayPullBackend:
    """Callable backend for ``torch.compile(..., backend=ArrayPullBackend())``."""

    def __init__(self) -> None:
        self.records: list[MatchResult] = []

    def __call__(self, graph_module: Any, example_inputs: list[Any]):
        match = match_balanced_eml_tree(graph_module)
        self.records.append(match)
        if not match.matched:
            return graph_module.forward

        assert match.depth is not None and match.alpha is not None
        depth = match.depth
        alpha = match.alpha
        returns_tuple = match.returns_tuple

        def compiled(*args):
            leaves = args[0]
            output = custom_levelwise_eml_tree(leaves, depth, alpha)
            return (output,) if returns_tuple else output

        return compiled


__all__ = [
    "DEFAULT_ALPHA",
    "nodewise_eml_tree",
    "levelwise_eml_tree",
    "custom_levelwise_eml_tree",
    "RecomputeLevelwiseEMLTree",
    "MatchResult",
    "match_balanced_eml_tree",
    "ArrayPullBackend",
]
