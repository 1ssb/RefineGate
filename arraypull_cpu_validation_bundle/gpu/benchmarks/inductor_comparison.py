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

from _benchlib import (
    add_common_args,
    base_payload,
    benchmark_function_set,
    compile_with_timing,
    make_leaves,
    nodewise_generic_tree,
    require_cuda,
    write_result,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args()
    require_cuda()
    payload = base_payload("inductor_comparison", args)
    rows = []
    for depth, batch in ([(5, 64)] if args.quick else [(5, 64), (8, 512), (10, 512)]):
        leaves = make_leaves(depth, batch, torch.float32, seed=args.seed + depth, operator_name="eml")
        node_fn = lambda z, d=depth: nodewise_generic_tree(z, d, operator_name="eml")
        inductor, inductor_info = compile_with_timing(node_fn, backend="inductor", sample=leaves)
        backend = ArrayPullGPUBackend()
        arraypull, arraypull_info = compile_with_timing(node_fn, backend=backend, sample=leaves)
        functions = {"eager_cuda": node_fn}
        if inductor is not None:
            functions["inductor"] = inductor
        if arraypull is not None:
            functions["arraypull_triton_backend"] = arraypull
        timing = benchmark_function_set(
            functions,
            leaves,
            baseline="eager_cuda",
            warmups=args.warmups,
            repeats=args.repeats,
            seed=args.seed + depth * 10,
        )
        ratio = None
        if "inductor" in timing["timings_ms"] and "arraypull_triton_backend" in timing["timings_ms"]:
            ratio = timing["timings_ms"]["inductor"]["median"] / timing["timings_ms"]["arraypull_triton_backend"]["median"]
        rows.append(
            {
                "depth": depth,
                "batch": batch,
                "inductor": inductor_info,
                "arraypull": arraypull_info,
                "arraypull_over_inductor_speedup": ratio,
                "timing": timing,
            }
        )
    payload["rows"] = rows
    path = write_result("inductor_comparison", payload)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
