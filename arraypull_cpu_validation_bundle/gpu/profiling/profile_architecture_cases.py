#!/usr/bin/env python
from __future__ import annotations

import sys
import os
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "subject") not in sys.path:
    sys.path.insert(0, str(ROOT / "subject"))

import torch

from gpu.backend.compiler import ArrayPullGPUBackend
from gpu.common import cuda_event_ms, environment_snapshot, utc_stamp, write_json
from gpu.kernels.eml_backward import triton_eml_tree
from gpu.kernels.eml_chunked import triton_eml_tree_chunked, triton_eml_tree_whole
from validation.arraypull_backend import nodewise_eml_tree


def _leaves(depth: int, batch: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(8100 + depth * 13 + batch)
    return (1.7 + 0.008 * torch.randn(1 << depth, batch, generator=gen, dtype=torch.float32)).to("cuda")


def _step(fn: Callable[[torch.Tensor], torch.Tensor], leaves: torch.Tensor) -> None:
    x = leaves.detach().clone().requires_grad_(True)
    y = fn(x)
    y.sum().backward()
    torch.cuda.synchronize()


def _profile_case(name: str, fn: Callable[[torch.Tensor], torch.Tensor], leaves: torch.Tensor) -> dict:
    for _ in range(5):
        _step(fn, leaves)
    elapsed_ms, allocated, reserved = cuda_event_ms(lambda: _step(fn, leaves))
    interesting = {}
    if os.environ.get("ARRAYPULL_SKIP_TORCH_PROFILER", "").lower() not in {"1", "true", "yes"}:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
            _step(fn, leaves)
        for item in prof.key_averages():
            key = item.key
            lowered = key.lower()
            if "_eml_" in key or "arraypull" in lowered or "triton" in lowered or "inductor" in lowered:
                interesting[key] = {
                    "count": int(item.count),
                    "device_time_total_us": float(
                        getattr(item, "cuda_time_total", getattr(item, "device_time_total", 0.0))
                    ),
                    "cpu_time_total_us": float(item.cpu_time_total),
                }
    return {
        "name": name,
        "elapsed_ms_single_event": elapsed_ms,
        "peak_allocated_bytes": allocated,
        "peak_reserved_bytes": reserved,
        "kernel_counts": interesting,
    }


def main() -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")

    cases: list[tuple[str, int, int, Callable[[torch.Tensor], torch.Tensor]]] = []
    cases.append(("current_per_level_depth5_batch64", 5, 64, lambda z: triton_eml_tree(z, 5, save_mode="recompute")))
    cases.append(("direct_whole_depth2_batch64", 2, 64, lambda z: triton_eml_tree_whole(z, 2, memory_policy="save_all")))
    cases.append(("direct_whole_depth5_batch64", 5, 64, lambda z: triton_eml_tree_whole(z, 5, memory_policy="save_all")))
    cases.append(
        (
            "direct_chunk4_depth5_batch64",
            5,
            64,
            lambda z: triton_eml_tree_chunked(z, 5, levels_per_kernel=4, memory_policy="checkpointed"),
        )
    )
    node_fn = lambda z: nodewise_eml_tree(z, 5)
    inductor = torch.compile(node_fn, backend="inductor", fullgraph=True)
    auto_backend = ArrayPullGPUBackend(strategy="auto")
    backend_auto = torch.compile(node_fn, backend=auto_backend, fullgraph=True)
    whole_backend = ArrayPullGPUBackend(strategy="whole_tree", memory_policy="save_all")
    backend_whole = torch.compile(node_fn, backend=whole_backend, fullgraph=True)
    cases.append(("inductor_depth5_batch64", 5, 64, inductor))
    cases.append(("backend_auto_reject_depth5_batch64", 5, 64, backend_auto))
    cases.append(("backend_forced_whole_depth5_batch64", 5, 64, backend_whole))

    rows = []
    for name, depth, batch, fn in cases:
        leaves = _leaves(depth, batch)
        torch.cuda.nvtx.range_push(name)
        rows.append({"depth": depth, "batch": batch, **_profile_case(name, fn, leaves)})
        torch.cuda.nvtx.range_pop()

    payload = {
        "run_id": utc_stamp("profile_redesign_summary"),
        "environment": environment_snapshot(),
        "rows": rows,
        "backend_records": {
            "auto": auto_backend.records[-1] if auto_backend.records else None,
            "forced_whole": whole_backend.records[-1] if whole_backend.records else None,
        },
    }
    out = ROOT / "gpu" / "results" / "tables" / "profile_redesign_summary.json"
    write_json(out, payload)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
