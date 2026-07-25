"""FX graph rewrite for matched EML regions."""

from __future__ import annotations

from typing import Any

from .matcher import RewriteSummary, find_eml_regions
from .profitability import ProfitabilityDecision, decide_region
from .registration import domain_code, ensure_registered_ops, memory_policy_code
from ..kernels.eml_backward import triton_eml_tree
from ..kernels.eml_chunked import triton_eml_tree_chunked, triton_eml_tree_whole


def rewrite_eml_regions(
    graph_module: Any,
    *,
    example_tensor: Any | None = None,
    strategy: str = "auto",
    save_mode: str = "recompute",
    levels_per_kernel: int | None = None,
    memory_policy: str = "recompute_all",
    checkpoint_interval: int = 2,
    domain: str = "propagate",
) -> RewriteSummary:
    graph = graph_module.graph
    nodes_before = list(graph.nodes)
    call_before = [node for node in nodes_before if node.op in {"call_function", "call_method", "call_module"}]
    regions = find_eml_regions(graph_module)
    rewritten = 0
    region_rows: list[dict[str, Any]] = []

    for region in regions:
        if not region.matched or region.root is None or region.placeholder is None:
            continue
        if example_tensor is None:
            decision = ProfitabilityDecision(False, "none", "no tensor example for profitability decision")
        else:
            decision = decide_region(
                region,
                example_tensor,
                strategy=strategy,
                save_mode=save_mode,
                levels_per_kernel=levels_per_kernel,
                memory_policy=memory_policy,
                checkpoint_interval=checkpoint_interval,
            )
        region_row = {
            "depth": int(region.depth),
            "leaves": int(region.leaf_count),
            "alpha": float(region.alpha),
            "reason": region.reason,
            "used_nodes": len(region.used_nodes),
            "decision": decision.asdict(),
        }
        if not decision.rewrite:
            region_rows.append(region_row)
            continue

        registered_op_def = ensure_registered_ops()
        registered_op = getattr(registered_op_def, "_opoverload", registered_op_def)
        if decision.strategy == "whole_tree":
            if registered_op is not None:
                target = registered_op
                args = (
                    region.placeholder,
                    int(region.depth),
                    int(region.depth),
                    float(region.alpha),
                    memory_policy_code(decision.memory_policy),
                    int(decision.checkpoint_interval),
                    domain_code(domain),
                )
                kwargs = {}
                region_row["decision"]["registered_op"] = "arraypull::eml_tree_chunked"
                region_row["decision"]["registered_op_backward_policy"] = "recompute_chunk_boundaries"
            else:
                target = triton_eml_tree_whole
                args = (region.placeholder, int(region.depth))
                kwargs = {
                    "alpha": float(region.alpha),
                    "memory_policy": decision.memory_policy,
                    "domain": domain,
                }
                region_row["decision"]["registered_op"] = None
        elif decision.strategy == "chunked":
            if registered_op is not None:
                target = registered_op
                args = (
                    region.placeholder,
                    int(region.depth),
                    int(decision.levels_per_kernel or 1),
                    float(region.alpha),
                    memory_policy_code(decision.memory_policy),
                    int(decision.checkpoint_interval),
                    domain_code(domain),
                )
                kwargs = {}
                region_row["decision"]["registered_op"] = "arraypull::eml_tree_chunked"
                region_row["decision"]["registered_op_backward_policy"] = "recompute_chunk_boundaries"
            else:
                target = triton_eml_tree_chunked
                args = (region.placeholder, int(region.depth))
                kwargs = {
                    "levels_per_kernel": int(decision.levels_per_kernel or 1),
                    "alpha": float(region.alpha),
                    "memory_policy": decision.memory_policy,
                    "checkpoint_interval": int(decision.checkpoint_interval),
                    "domain": domain,
                }
                region_row["decision"]["registered_op"] = None
        else:
            target = triton_eml_tree
            args = (region.placeholder, int(region.depth))
            kwargs = {
                "alpha": float(region.alpha),
                "save_mode": decision.save_mode,
                "domain": domain,
            }
        with graph.inserting_after(region.root):
            replacement = graph.call_function(
                target,
                args=args,
                kwargs=kwargs,
            )
        region.root.replace_all_uses_with(replacement)
        rewritten += 1
        region_rows.append(region_row)

    if rewritten:
        graph.eliminate_dead_code()
        graph.lint()
        graph_module.recompile()

    nodes_after = list(graph.nodes)
    call_after = [node for node in nodes_after if node.op in {"call_function", "call_method", "call_module"}]
    return RewriteSummary(
        matched_regions=len(regions),
        rewritten_regions=rewritten,
        graph_nodes_before=len(nodes_before),
        graph_nodes_after=len(nodes_after),
        call_nodes_before=len(call_before),
        call_nodes_after=len(call_after),
        regions=region_rows,
    )
