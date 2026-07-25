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
from gpu.common import bootstrap_median_ci
from gpu.kernels.eml_backward import triton_eml_tree
from gpu.kernels.eml_chunked import triton_eml_tree_chunked, triton_eml_tree_whole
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


def _parse_int_list(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item.strip()]


def _ratio_summary(timing: dict, baseline: str, candidate: str) -> dict | None:
    if baseline not in timing["timings_ms"] or candidate not in timing["timings_ms"]:
        return None
    base = timing["timings_ms"][baseline]["samples"]
    cand = timing["timings_ms"][candidate]["samples"]
    ratios = [b / c for b, c in zip(base, cand) if c > 0]
    if not ratios:
        return None
    return {
        "median": timing["timings_ms"][baseline]["median"] / timing["timings_ms"][candidate]["median"],
        "bootstrap_median_95pct": bootstrap_median_ci(ratios),
        "samples": ratios,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    parser.add_argument("--depths", default=None, help="Comma-separated depths")
    parser.add_argument("--batches", default=None, help="Comma-separated batch sizes")
    parser.add_argument("--include-backend-forced", action="store_true")
    args = parser.parse_args()
    require_cuda()

    depths = _parse_int_list(args.depths) if args.depths else ([2, 5] if args.quick else [2, 3, 4, 5, 6, 8])
    batches = _parse_int_list(args.batches) if args.batches else ([64, 256] if args.quick else [1, 64, 256, 1024])
    payload = base_payload("architecture_comparison", args)
    rows = []
    correctness = []

    for depth in depths:
        for batch in batches:
            leaves = make_leaves(depth, batch, torch.float32, seed=args.seed + depth * 100 + batch, operator_name="eml")
            node_fn = lambda z, d=depth: nodewise_generic_tree(z, d, operator_name="eml")
            level_fn = lambda z, d=depth: levelwise_generic_tree(z, d, operator_name="eml")
            functions = {
                "eager_cuda": node_fn,
                "levelwise_pytorch": level_fn,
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

            compiled_rows = {}
            inductor, inductor_info = compile_with_timing(node_fn, backend="inductor", sample=leaves)
            compiled_rows["inductor"] = inductor_info
            if inductor is not None:
                functions["inductor"] = inductor

            auto_backend = ArrayPullGPUBackend(strategy="auto")
            auto_compiled, auto_info = compile_with_timing(node_fn, backend=auto_backend, sample=leaves)
            compiled_rows["arraypull_backend_auto"] = auto_info
            if auto_compiled is not None:
                functions["arraypull_backend_auto"] = auto_compiled

            if args.include_backend_forced:
                if depth <= 5:
                    whole_backend = ArrayPullGPUBackend(strategy="whole_tree", memory_policy="save_all")
                    whole_compiled, whole_info = compile_with_timing(node_fn, backend=whole_backend, sample=leaves)
                    compiled_rows["arraypull_backend_whole_tree"] = whole_info
                    if whole_compiled is not None:
                        functions["arraypull_backend_whole_tree"] = whole_compiled
                chunk_backend = ArrayPullGPUBackend(
                    strategy="chunked",
                    levels_per_kernel=4,
                    memory_policy="checkpointed",
                )
                chunk_compiled, chunk_info = compile_with_timing(node_fn, backend=chunk_backend, sample=leaves)
                compiled_rows["arraypull_backend_chunk4"] = chunk_info
                if chunk_compiled is not None:
                    functions["arraypull_backend_chunk4"] = chunk_compiled

            ref_value, ref_grad = value_grad(level_fn, leaves)
            row_checks = []
            for name, fn in functions.items():
                value, grad = value_grad(fn, leaves)
                max_error = max(
                    float((value - ref_value).abs().max().detach().cpu()),
                    float((grad - ref_grad).abs().max().detach().cpu()),
                )
                passed = max_error <= 3e-4
                row_checks.append({"name": name, "max_error": max_error, "passed": passed})
                correctness.append(passed)

            timing = benchmark_function_set(
                functions,
                leaves,
                baseline="eager_cuda",
                warmups=args.warmups,
                repeats=args.repeats,
                seed=args.seed + depth * 1000 + batch,
            )
            speedups_over_inductor = {}
            if "inductor" in timing["timings_ms"]:
                for name in functions:
                    if name == "inductor":
                        continue
                    ratio = _ratio_summary(timing, "inductor", name)
                    if ratio is not None:
                        speedups_over_inductor[name] = ratio

            rows.append(
                {
                    "depth": depth,
                    "batch": batch,
                    "dtype": "float32",
                    "compiled": compiled_rows,
                    "checks": row_checks,
                    "timing": timing,
                    "speedups_over_inductor": speedups_over_inductor,
                }
            )

    payload["rows"] = rows
    payload["correctness"] = {
        "passed": int(sum(1 for item in correctness if item)),
        "total": int(len(correctness)),
        "all_passed": bool(correctness and all(correctness)),
    }
    path = write_result("architecture_comparison", payload)
    print(path)
    return 0 if payload["correctness"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
