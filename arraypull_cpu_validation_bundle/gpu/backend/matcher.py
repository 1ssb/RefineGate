"""FX region matcher for GPU ArrayPull.

The CPU validation matcher intentionally accepts only whole functions.  The GPU
phase needs region-level accounting, so this matcher can identify exact EML
subtrees inside a larger FX graph while still rejecting heterogeneous, shared,
or reordered interiors.
"""

from __future__ import annotations

import dataclasses
import math
import operator
from typing import Any

import torch


@dataclasses.dataclass
class ParsedRegion:
    matched: bool
    reason: str
    root: Any | None = None
    placeholder: Any | None = None
    depth: int | None = None
    leaves: list[int] = dataclasses.field(default_factory=list)
    alpha: float | None = None
    used_nodes: set[Any] = dataclasses.field(default_factory=set)
    internal_nodes: set[Any] = dataclasses.field(default_factory=set)

    @property
    def leaf_count(self) -> int:
        return 0 if self.depth is None else 1 << self.depth


@dataclasses.dataclass
class RewriteSummary:
    matched_regions: int
    rewritten_regions: int
    graph_nodes_before: int
    graph_nodes_after: int
    call_nodes_before: int
    call_nodes_after: int
    regions: list[dict[str, Any]]


def _is_scalar(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_getitem(node: Any) -> bool:
    return getattr(node, "op", None) == "call_function" and node.target is operator.getitem


def _is_sub(node: Any) -> bool:
    return getattr(node, "op", None) == "call_function" and node.target is operator.sub


def _is_mul(node: Any) -> bool:
    return getattr(node, "op", None) == "call_function" and node.target is operator.mul


def _has_eml_parent(node: Any) -> bool:
    """Return true when a node is being consumed as part of a larger EML node."""
    for user in getattr(node, "users", {}):
        if getattr(user, "op", None) != "call_function":
            continue
        if user.target is torch.log:
            return True
        if user.target is operator.mul:
            for grand_user in getattr(user, "users", {}):
                if getattr(grand_user, "op", None) == "call_function" and grand_user.target is torch.exp:
                    return True
    return False


def _parse_node(node: Any, placeholder: Any | None = None) -> tuple[int, list[int], list[float], set[Any], set[Any], Any]:
    if _is_getitem(node):
        if len(node.args) != 2:
            raise ValueError("leaf getitem arity mismatch")
        source = node.args[0]
        if placeholder is not None and source is not placeholder:
            raise ValueError("leaf indexes a different placeholder")
        index = node.args[1]
        if not isinstance(index, int) or index < 0:
            raise ValueError("leaf index is not a non-negative integer")
        return 0, [index], [], {node}, set(), source

    if not _is_sub(node):
        raise ValueError("interior node is not subtraction")
    if len(node.args) != 2:
        raise ValueError("subtraction arity mismatch")

    exp_node, log_node = node.args
    if not (getattr(exp_node, "op", None) == "call_function" and exp_node.target is torch.exp):
        raise ValueError("left branch is not torch.exp")
    if not (getattr(log_node, "op", None) == "call_function" and log_node.target is torch.log):
        raise ValueError("right branch is not torch.log")
    if len(exp_node.args) != 1 or len(log_node.args) != 1:
        raise ValueError("exp/log arity mismatch")

    mul_node = exp_node.args[0]
    if not _is_mul(mul_node) or len(mul_node.args) != 2:
        raise ValueError("exp input is not alpha * left")
    first, second = mul_node.args
    if _is_scalar(first) and not _is_scalar(second):
        alpha, left_node = float(first), second
    elif _is_scalar(second) and not _is_scalar(first):
        alpha, left_node = float(second), first
    else:
        raise ValueError("multiplication must contain one scalar alpha")

    left = _parse_node(left_node, placeholder)
    right = _parse_node(log_node.args[0], left[5])
    if left[0] != right[0]:
        raise ValueError("tree is not balanced")
    if right[5] is not left[5]:
        raise ValueError("tree leaves do not share one placeholder")

    used = left[3] | right[3] | {node, exp_node, log_node, mul_node}
    internal = left[4] | right[4] | {node, exp_node, log_node, mul_node}
    if len(used) != len(left[3]) + len(right[3]) + 4:
        raise ValueError("shared interior nodes or repeated leaves are not accepted")
    return (
        left[0] + 1,
        left[1] + right[1],
        left[2] + right[2] + [alpha],
        used,
        internal,
        left[5],
    )


def match_eml_region_at(root: Any) -> ParsedRegion:
    try:
        depth, leaves, alphas, used, internal, placeholder = _parse_node(root)
    except (AttributeError, TypeError, ValueError) as exc:
        return ParsedRegion(False, str(exc), root=root)

    if not alphas:
        return ParsedRegion(False, "no EML interior nodes found", root=root)
    expected = 1 << depth
    if len(leaves) != expected:
        return ParsedRegion(False, "leaf count is inconsistent with depth", root=root)
    if leaves != list(range(expected)):
        return ParsedRegion(False, "leaves are not consecutive from zero and ordered", root=root)
    alpha = alphas[0]
    if not all(math.isclose(value, alpha, rel_tol=0.0, abs_tol=0.0) for value in alphas):
        return ParsedRegion(False, "alpha differs across interior nodes", root=root)

    # Interior nodes below the candidate root must not feed graph regions outside
    # the match.  Leaf getitem nodes may be reused outside the region.
    for node in internal:
        if node is root:
            continue
        if any(user not in used for user in node.users):
            return ParsedRegion(False, "matched interior node has an outside user", root=root)

    return ParsedRegion(
        True,
        "exact balanced homogeneous EML region",
        root=root,
        placeholder=placeholder,
        depth=depth,
        leaves=leaves,
        alpha=alpha,
        used_nodes=used,
        internal_nodes=internal,
    )


def find_eml_regions(graph_module: Any) -> list[ParsedRegion]:
    regions: list[ParsedRegion] = []
    selected_nodes: set[Any] = set()
    for node in reversed(list(graph_module.graph.nodes)):
        if node in selected_nodes:
            continue
        if not _is_sub(node):
            continue
        if _has_eml_parent(node):
            continue
        region = match_eml_region_at(node)
        if not region.matched:
            continue
        if region.used_nodes & selected_nodes:
            continue
        regions.append(region)
        selected_nodes.update(region.used_nodes)
    regions.reverse()
    return regions
