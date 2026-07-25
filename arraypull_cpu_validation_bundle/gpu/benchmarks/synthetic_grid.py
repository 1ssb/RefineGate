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
from gpu.kernels.generic_binary_backward import triton_generic_tree
from validation.arraypull_backend import custom_levelwise_eml_tree

from _benchlib import (
    add_common_args,
    base_payload,
    benchmark_function_set,
    compile_with_timing,
    levelwise_generic_tree,
    make_leaves,
    nodewise_generic_tree,
    require_cuda,
    value_grad,
    write_result,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    parser.add_argument("--operators", nargs="*", default=["eml", "add", "mul", "logaddexp", "affine_sigmoid"])
    args = parser.parse_args()
    require_cuda()

    depths = [2, 5] if args.quick else [2, 4, 6, 8]
    batches = [1, 64] if args.quick else [1, 64, 512]
    dtypes = [torch.float32] if args.quick else [torch.float32, torch.float64]
    layouts = [False] if args.quick else [False, True]
    payload = base_payload("synthetic_grid", args)
    rows = []
    correctness = []
    best_over_inductor = []

    for operator_name in args.operators:
        for depth in depths:
            for batch in batches:
                for dtype in dtypes:
                    for noncontiguous in layouts:
                        leaves = make_leaves(
                            depth,
                            batch,
                            dtype,
                            seed=args.seed + depth * 100 + batch,
                            noncontiguous=noncontiguous,
                            operator_name=operator_name,
                        )
                        node_fn = lambda z, op=operator_name, d=depth: nodewise_generic_tree(z, d, operator_name=op)
                        level_fn = lambda z, op=operator_name, d=depth: levelwise_generic_tree(z, d, operator_name=op)
                        generic_fn = lambda z, op=operator_name, d=depth: triton_generic_tree(z, d, operator_name=op)
                        functions = {
                            "nodewise_eager": node_fn,
                            "levelwise_pytorch": level_fn,
                            "generic_fused_triton": generic_fn,
                        }
                        if operator_name == "eml":
                            functions["arraypull_pytorch_cuda"] = lambda z, d=depth: custom_levelwise_eml_tree(z, d)
                            functions["eml_specialized_triton"] = lambda z, d=depth: triton_eml_tree(z, d)
                            functions["eml_chunk2_save_all"] = lambda z, d=depth: triton_eml_tree_chunked(
                                z, d, levels_per_kernel=2, memory_policy="save_all"
                            )
                            functions["eml_chunk4_checkpointed"] = lambda z, d=depth: triton_eml_tree_chunked(
                                z, d, levels_per_kernel=4, memory_policy="checkpointed"
                            )
                            if depth <= 5:
                                functions["eml_whole_tree_save_all"] = lambda z, d=depth: triton_eml_tree_whole(
                                    z, d, memory_policy="save_all"
                                )

                        compiled_rows = {}
                        if not noncontiguous:
                            node_inductor, node_info = compile_with_timing(node_fn, backend="inductor", sample=leaves)
                            compiled_rows["nodewise_inductor"] = node_info
                            if node_inductor is not None:
                                functions["nodewise_inductor"] = node_inductor
                            level_inductor, level_info = compile_with_timing(level_fn, backend="inductor", sample=leaves)
                            compiled_rows["levelwise_inductor"] = level_info
                            if level_inductor is not None:
                                functions["levelwise_inductor"] = level_inductor
                            if operator_name == "eml":
                                backend = ArrayPullGPUBackend(strategy="auto")
                                arraypull_compiled, arraypull_info = compile_with_timing(node_fn, backend=backend, sample=leaves)
                                compiled_rows["arraypull_backend"] = arraypull_info
                                if arraypull_compiled is not None:
                                    functions["arraypull_backend"] = arraypull_compiled

                        ref_value, ref_grad = value_grad(level_fn, leaves)
                        row_checks = []
                        tol = 2e-5 if dtype == torch.float32 else 2e-9
                        for name, fn in functions.items():
                            if "inductor" in name:
                                continue
                            value, grad = value_grad(fn, leaves)
                            max_error = max(
                                float((value - ref_value).abs().max().detach().cpu()),
                                float((grad - ref_grad).abs().max().detach().cpu()),
                            )
                            passed = max_error <= (20 * tol)
                            row_checks.append({"name": name, "max_error": max_error, "passed": passed})
                            correctness.append(passed)

                        timing = benchmark_function_set(
                            functions,
                            leaves,
                            baseline="nodewise_eager",
                            warmups=args.warmups,
                            repeats=args.repeats,
                            seed=args.seed + depth * 1000 + batch,
                        )
                        if "levelwise_inductor" in timing["timings_ms"]:
                            ind_ms = timing["timings_ms"]["levelwise_inductor"]["median"]
                            for candidate in (
                                "eml_specialized_triton",
                                "eml_chunk2_save_all",
                                "eml_chunk4_checkpointed",
                                "eml_whole_tree_save_all",
                                "generic_fused_triton",
                                "arraypull_backend",
                            ):
                                if candidate in timing["timings_ms"] and timing["timings_ms"][candidate]["median"] > 0:
                                    best_over_inductor.append(
                                        {
                                            "operator": operator_name,
                                            "depth": depth,
                                            "batch": batch,
                                            "dtype": str(dtype),
                                            "layout": "noncontiguous" if noncontiguous else "contiguous",
                                            "candidate": candidate,
                                            "median": ind_ms / timing["timings_ms"][candidate]["median"],
                                        }
                                    )
                        rows.append(
                            {
                                "operator": operator_name,
                                "depth": depth,
                                "batch": batch,
                                "dtype": str(dtype),
                                "layout": "noncontiguous" if noncontiguous else "contiguous",
                                "compiled": compiled_rows,
                                "checks": row_checks,
                                "timing": timing,
                            }
                        )

    payload["rows"] = rows
    payload["best_speedups_over_inductor"] = best_over_inductor
    payload["correctness"] = {
        "passed": int(sum(1 for item in correctness if item)),
        "total": int(len(correctness)),
        "all_passed": bool(correctness and all(correctness)),
    }
    path = write_result("synthetic_grid", payload)
    print(path)
    return 0 if payload["correctness"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
