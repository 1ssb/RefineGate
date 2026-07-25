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

from gpu.common import bootstrap_median_ci
from gpu.kernels.eml_backward import triton_eml_tree
from gpu.kernels.eml_chunked import triton_eml_tree_whole
from gpu.kernels.generic_binary_backward import triton_generic_tree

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


OPERATORS = ("eml", "add", "mul", "logaddexp", "affine_sigmoid")


def _ratio(timing: dict, base: str, candidate: str) -> dict | None:
    if base not in timing["timings_ms"] or candidate not in timing["timings_ms"]:
        return None
    base_samples = timing["timings_ms"][base]["samples"]
    cand_samples = timing["timings_ms"][candidate]["samples"]
    samples = [b / c for b, c in zip(base_samples, cand_samples) if c > 0]
    if not samples:
        return None
    return {
        "median": timing["timings_ms"][base]["median"] / timing["timings_ms"][candidate]["median"],
        "bootstrap_median_95pct": bootstrap_median_ci(samples),
        "samples": samples,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()
    require_cuda()
    payload = base_payload("generic_operator_ablation", args)
    rows = []
    correctness = []

    for operator_name in OPERATORS:
        leaves = make_leaves(
            args.depth,
            args.batch,
            torch.float32,
            seed=args.seed + len(operator_name) * 17,
            operator_name=operator_name,
        )
        node_fn = lambda z, op=operator_name: nodewise_generic_tree(z, args.depth, operator_name=op)
        level_fn = lambda z, op=operator_name: levelwise_generic_tree(z, args.depth, operator_name=op)
        generic_fn = lambda z, op=operator_name: triton_generic_tree(z, args.depth, operator_name=op)
        functions = {
            "nodewise_eager": node_fn,
            "levelwise_pytorch": level_fn,
            "generic_level_triton": generic_fn,
        }
        inductor, inductor_info = compile_with_timing(node_fn, backend="inductor", sample=leaves)
        if inductor is not None:
            functions["nodewise_inductor"] = inductor
        if operator_name == "eml":
            functions["eml_per_level_triton"] = lambda z: triton_eml_tree(z, args.depth)
            if args.depth <= 5:
                functions["eml_whole_tree_triton"] = lambda z: triton_eml_tree_whole(
                    z, args.depth, memory_policy="save_all"
                )

        ref_value, ref_grad = value_grad(level_fn, leaves)
        row_checks = []
        for name, fn in functions.items():
            value, grad = value_grad(fn, leaves)
            max_error = max(
                float((value - ref_value).abs().max().detach().cpu()),
                float((grad - ref_grad).abs().max().detach().cpu()),
            )
            passed = max_error <= 5e-4
            row_checks.append({"name": name, "max_error": max_error, "passed": passed})
            correctness.append(passed)

        timing = benchmark_function_set(
            functions,
            leaves,
            baseline="nodewise_eager",
            warmups=args.warmups,
            repeats=args.repeats,
            seed=args.seed + len(operator_name) * 997,
        )
        ratios = {}
        if "nodewise_inductor" in timing["timings_ms"]:
            for name in functions:
                if name != "nodewise_inductor":
                    row = _ratio(timing, "nodewise_inductor", name)
                    if row is not None:
                        ratios[name] = row

        rows.append(
            {
                "operator": operator_name,
                "depth": args.depth,
                "batch": args.batch,
                "dtype": "float32",
                "inductor_compile": inductor_info,
                "checks": row_checks,
                "timing": timing,
                "speedups_over_inductor": ratios,
            }
        )

    payload["rows"] = rows
    payload["correctness"] = {
        "passed": int(sum(1 for item in correctness if item)),
        "total": int(len(correctness)),
        "all_passed": bool(correctness and all(correctness)),
    }
    path = write_result("generic_operator_ablation", payload)
    print(path)
    return 0 if payload["correctness"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
