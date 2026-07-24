#!/usr/bin/env python
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "subject") not in sys.path:
    sys.path.insert(0, str(ROOT / "subject"))

import torch

from gpu.backend.compiler import ArrayPullGPUBackend
from gpu.common import bootstrap_median_ci, environment_snapshot, utc_stamp, write_json
from gpu.kernels.eml_backward import triton_eml_tree
from validation.arraypull_backend import nodewise_eml_tree


def _make_leaves(depth: int, batch: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(7300 + depth * 41 + batch)
    return (1.7 + 0.008 * torch.randn(1 << depth, batch, generator=gen, dtype=torch.float32)).to("cuda")


def _value_grad(fn, leaves: torch.Tensor) -> None:
    x = leaves.detach().clone().requires_grad_(True)
    y = fn(x)
    y.sum().backward()
    torch.cuda.synchronize()


def _profile_current(depth: int = 5, batch: int = 64) -> dict[str, Any]:
    leaves = _make_leaves(depth, batch)
    _value_grad(lambda z: triton_eml_tree(z, depth, save_mode="recompute"), leaves)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
        _value_grad(lambda z: triton_eml_tree(z, depth, save_mode="recompute"), leaves)
    counts = {
        item.key: {
            "count": int(item.count),
            "cuda_time_total_us": float(
                getattr(item, "cuda_time_total", getattr(item, "device_time_total", 0.0))
            ),
            "cpu_time_total_us": float(item.cpu_time_total),
        }
        for item in prof.key_averages()
        if "_eml_level" in item.key or "_eml_chunk" in item.key or "triton" in item.key.lower()
    }
    return {"depth": depth, "batch": batch, "profiler_kernel_counts": counts}


def _backend_record(depth: int = 5, batch: int = 64) -> dict[str, Any]:
    leaves = _make_leaves(depth, batch).requires_grad_(True)
    backend = ArrayPullGPUBackend(strategy="per_level")

    def fn(z):
        return nodewise_eml_tree(z, depth)

    compiled = torch.compile(fn, backend=backend, fullgraph=True)
    _value_grad(compiled, leaves)
    return backend.records[-1]


def _extract_reproduction() -> dict[str, Any]:
    raw = ROOT / "gpu" / "results" / "raw"
    candidates = sorted(raw.glob("synthetic_grid_*-synthetic_grid.json"), key=lambda path: path.stat().st_mtime)
    payload = {"synthetic_grid": None, "depth2_batch64": None, "depth5_batch64": None}
    if not candidates:
        return payload
    path = candidates[-1]
    data = json.loads(path.read_text())
    payload["synthetic_grid"] = str(path)
    for row in data.get("rows", []):
        if row.get("operator") != "eml" or row.get("dtype") != "torch.float32" or row.get("layout") != "contiguous":
            continue
        timing = row.get("timing", {})
        if "levelwise_inductor" not in timing.get("timings_ms", {}):
            continue
        ind = timing["timings_ms"]["levelwise_inductor"]["samples"]
        for name in ("eml_specialized_triton", "arraypull_backend"):
            if name not in timing.get("timings_ms", {}):
                continue
            cand = timing["timings_ms"][name]["samples"]
            ratios = [a / b for a, b in zip(ind, cand) if b > 0]
            summary = {
                "candidate": name,
                "median_speedup_over_levelwise_inductor": timing["timings_ms"]["levelwise_inductor"]["median"]
                / timing["timings_ms"][name]["median"],
                "bootstrap_median_95pct": bootstrap_median_ci(ratios),
            }
            key = f"depth{row['depth']}_batch{row['batch']}"
            if key in ("depth2_batch64", "depth5_batch64"):
                payload[key] = summary
    return payload


def main() -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    profile = _profile_current()
    backend = _backend_record()
    reproduction = _extract_reproduction()
    audit = {
        "run_id": utc_stamp("current_architecture_audit"),
        "environment": environment_snapshot(),
        "current_architecture": {
            "description": "per-level Triton EML forward/backward kernels behind an autograd.Function custom call",
            "forward_kernels_per_depth": "depth",
            "backward_kernels_per_depth_save_mode_saved": "depth",
            "backward_kernels_per_depth_save_mode_recompute": "depth backward kernels plus depth forward recomputation kernels",
            "intermediate_global_memory_boundaries": True,
            "inductor_traces_into_custom_operator": False,
            "custom_operator_boundary": "FX region is replaced by one Python callable; Inductor does not fuse through the autograd.Function body.",
            "dominant_limit_assessment": "mixed launch and global-memory-bound behavior, with SFU exp/log cost visible but not the only limit",
            "depth2_vs_depth5_diagnosis": (
                "Depth 2 removes enough tiny ATen launches to show an isolated quick win; by depth 5 the per-level path "
                "still launches many small kernels and writes/reads every level boundary, while Inductor has more fusion latitude."
            ),
        },
        "profile": profile,
        "backend_record": backend,
        "reproduction": reproduction,
    }
    json_path = ROOT / "gpu" / "results" / "tables" / "current_architecture_audit.json"
    write_json(json_path, audit)
    md_path = ROOT / "gpu" / "results" / "tables" / "current_architecture_audit.md"
    depth = profile["depth"]
    counts = profile["profiler_kernel_counts"]
    md_path.write_text(
        "\n".join(
            [
                "# Current Architecture Audit",
                "",
                "Status: preliminary per-level implementation audited.",
                "",
                f"- Forward kernels per depth: `{depth}` for depth {depth}.",
                f"- Backward kernels per depth: `{depth}` backward kernels plus `{depth}` recompute-forward kernels in default recompute mode.",
                "- Intermediates are materialized to global memory after every level.",
                "- Inductor does not trace through the current custom autograd Function body.",
                "- Limitation assessment: mixed launch/global-memory overhead, with exp/log SFU work also present.",
                "- Depth 2 can win by avoiding many tiny ATen launches; depth 5 loses because per-level fusion still leaves many launches and global boundaries.",
                "",
                "## Profile Kernel Counts",
                "",
                "```json",
                json.dumps(counts, indent=2, sort_keys=True),
                "```",
                "",
                "## Reproduction Snapshot",
                "",
                "```json",
                json.dumps(reproduction, indent=2, sort_keys=True),
                "```",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(json_path)
    print(md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
