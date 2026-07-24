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
from gpu.kernels.eml_backward import triton_eml_tree
from gpu.kernels.eml_chunked import triton_eml_tree_chunked, triton_eml_tree_whole
from validation.arraypull_backend import custom_levelwise_eml_tree, levelwise_eml_tree, nodewise_eml_tree

from _benchlib import add_common_args, base_payload, compile_with_timing, make_leaves, require_cuda, step, write_result


def _peak(fn, leaves):
    torch.cuda.reset_peak_memory_stats()
    step(fn, leaves)
    torch.cuda.synchronize()
    return {
        "allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args()
    require_cuda()
    payload = base_payload("memory_benchmark", args)
    rows = []
    for depth, batch in ([(5, 64)] if args.quick else [(5, 64), (8, 512), (10, 512)]):
        leaves = make_leaves(depth, batch, torch.float32, seed=args.seed + depth + batch, operator_name="eml")
        functions = {
            "nodewise_eager": lambda z, d=depth: nodewise_eml_tree(z, d),
            "levelwise_pytorch": lambda z, d=depth: levelwise_eml_tree(z, d),
            "arraypull_pytorch_cuda": lambda z, d=depth: custom_levelwise_eml_tree(z, d),
            "per_level_triton_recompute": lambda z, d=depth: triton_eml_tree(z, d, save_mode="recompute"),
            "per_level_triton_saved": lambda z, d=depth: triton_eml_tree(z, d, save_mode="saved"),
            "chunk2_save_all": lambda z, d=depth: triton_eml_tree_chunked(
                z, d, levels_per_kernel=2, memory_policy="save_all"
            ),
            "chunk2_recompute_all": lambda z, d=depth: triton_eml_tree_chunked(
                z, d, levels_per_kernel=2, memory_policy="recompute_all"
            ),
            "chunk4_checkpointed": lambda z, d=depth: triton_eml_tree_chunked(
                z, d, levels_per_kernel=4, memory_policy="checkpointed"
            ),
        }
        if depth <= 5:
            functions["whole_tree_save_all"] = lambda z, d=depth: triton_eml_tree_whole(
                z, d, memory_policy="save_all"
            )
            functions["whole_tree_recompute_all"] = lambda z, d=depth: triton_eml_tree_whole(
                z, d, memory_policy="recompute_all"
            )
        inductor, inductor_info = compile_with_timing(functions["nodewise_eager"], backend="inductor", sample=leaves)
        backend = ArrayPullGPUBackend(strategy="auto")
        arraypull_auto, arraypull_info = compile_with_timing(functions["nodewise_eager"], backend=backend, sample=leaves)
        if inductor is not None:
            functions["nodewise_inductor"] = inductor
        if arraypull_auto is not None:
            functions["arraypull_backend_auto"] = arraypull_auto
        peaks = {name: _peak(fn, leaves) for name, fn in functions.items()}
        base = peaks["nodewise_eager"]["allocated_bytes"]
        for value in peaks.values():
            value["allocated_reduction_vs_nodewise"] = 1.0 - value["allocated_bytes"] / max(1, base)
        if "nodewise_inductor" in peaks:
            ind = peaks["nodewise_inductor"]["allocated_bytes"]
            for value in peaks.values():
                value["allocated_reduction_vs_inductor"] = 1.0 - value["allocated_bytes"] / max(1, ind)
        rows.append(
            {
                "depth": depth,
                "batch": batch,
                "dtype": "float32",
                "compiled": {"inductor": inductor_info, "arraypull_backend_auto": arraypull_info},
                "peaks": peaks,
            }
        )
    payload["rows"] = rows
    path = write_result("memory_benchmark", payload)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
