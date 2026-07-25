#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "subject") not in sys.path:
    sys.path.insert(0, str(ROOT / "subject"))

import torch

from gpu.backend.compiler import ArrayPullGPUBackend
from gpu.backend.matcher import find_eml_regions
from validation.arraypull_backend import nodewise_eml_tree

from _benchlib import add_common_args, base_payload, compile_with_timing, make_leaves, require_cuda, write_result


def _fx_counts(fn) -> dict:
    gm = torch.fx.symbolic_trace(fn)
    nodes = list(gm.graph.nodes)
    calls = [node for node in nodes if node.op in {"call_function", "call_method", "call_module"}]
    regions = find_eml_regions(gm)
    return {
        "graph_nodes": len(nodes),
        "call_nodes": len(calls),
        "matched_regions": len(regions),
        "matched_depths": [int(region.depth) for region in regions if region.depth is not None],
    }


def _make_node_fn(depth: int):
    def fn(z):
        values = [z[index] for index in range(1 << depth)]
        for _ in range(depth):
            values = [
                torch.exp(0.01 * values[index]) - torch.log(values[index + 1])
                for index in range(0, len(values), 2)
            ]
        return values[0]

    return fn


def main() -> int:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args()
    require_cuda()
    payload = base_payload("compile_size_analysis", args)
    rows = []
    configs = [(5, 64)] if args.quick else [(5, 64), (5, 256), (8, 256)]

    for depth, batch in configs:
        leaves = make_leaves(depth, batch, torch.float32, seed=args.seed + depth * 31 + batch, operator_name="eml")
        fn = _make_node_fn(depth)
        row = {
            "depth": depth,
            "batch": batch,
            "fx_before": _fx_counts(fn),
            "compiled": {},
            "generated_source_size_bytes": None,
            "cache_artifact_size_bytes": None,
            "compile_peak_cpu_memory_bytes": None,
            "unavailable_reason": "PyTorch 2.9 local APIs did not expose stable generated-source/cache-size accounting here.",
        }
        _, inductor_info = compile_with_timing(fn, backend="inductor", sample=leaves)
        row["compiled"]["inductor"] = inductor_info
        for name, backend in {
            "arraypull_auto": ArrayPullGPUBackend(strategy="auto"),
            "arraypull_per_level": ArrayPullGPUBackend(strategy="per_level"),
            "arraypull_whole_tree": ArrayPullGPUBackend(strategy="whole_tree", memory_policy="save_all"),
            "arraypull_chunk4": ArrayPullGPUBackend(strategy="chunked", levels_per_kernel=4, memory_policy="checkpointed"),
        }.items():
            _, info = compile_with_timing(fn, backend=backend, sample=leaves)
            row["compiled"][name] = info
        rows.append(row)

    payload["rows"] = rows
    path = write_result("compile_size_analysis", payload)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
