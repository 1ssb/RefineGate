#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "subject") not in sys.path:
    sys.path.insert(0, str(ROOT / "subject"))

import torch

from gpu.backend.compiler import ArrayPullGPUBackend
from gpu.common import cuda_sync

from _benchlib import add_common_args, base_payload, make_leaves, nodewise_generic_tree, require_cuda, step, write_result


def _run_many(fn, leaves, count: int) -> float:
    cuda_sync()
    started = time.perf_counter()
    for _ in range(count):
        step(fn, leaves)
    cuda_sync()
    return time.perf_counter() - started


def main() -> int:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args()
    require_cuda()
    payload = base_payload("compilation_amortization", args)
    leaves = make_leaves(6, 128, torch.float32, seed=args.seed, operator_name="eml")
    fn = lambda z: nodewise_generic_tree(z, 6, operator_name="eml")

    rows = []
    for backend_name, backend in [("inductor", "inductor"), ("arraypull", ArrayPullGPUBackend())]:
        torch._dynamo.reset()
        started = time.perf_counter()
        compiled = torch.compile(fn, backend=backend, fullgraph=True)
        step(compiled, leaves)
        cuda_sync()
        compile_first = time.perf_counter() - started
        run_times = {str(count): _run_many(compiled, leaves, count) for count in [1, 10, 100, 1000]}
        rows.append({"backend": backend_name, "compile_and_first_run_seconds": compile_first, "run_times_seconds": run_times})
    payload["rows"] = rows
    path = write_result("compilation_amortization", payload)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
