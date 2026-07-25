#!/usr/bin/env python
"""Parse paired Nsight Systems LM profiles into paper-ready evidence."""

from __future__ import annotations

import argparse
import csv
import io
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gpu.common import write_json


def _kernel_rows(profile: Path) -> list[dict[str, Any]]:
    completed = subprocess.run(
        [
            "nsys",
            "stats",
            "--force-export=true",
            "--report",
            "cuda_gpu_kern_sum",
            "--format",
            "csv",
            str(profile),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    lines = completed.stdout.splitlines()
    header = next(
        index for index, line in enumerate(lines) if line.startswith("Time (%),Total Time (ns),")
    )
    parsed = []
    for row in csv.DictReader(io.StringIO("\n".join(lines[header:]))):
        parsed.append(
            {
                "name": row["Name"],
                "instances": int(row["Instances"]),
                "total_time_ns": int(row["Total Time (ns)"]),
                "average_time_ns": float(row["Avg (ns)"]),
                "median_time_ns": float(row["Med (ns)"]),
                "time_percent": float(row["Time (%)"]),
            }
        )
    return parsed


def _summarize(profile: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "profile": str(profile),
        "kernel_instances": sum(row["instances"] for row in rows),
        "summed_kernel_time_ns": sum(row["total_time_ns"] for row in rows),
        "unique_kernel_names": len(rows),
        "top_kernels_by_device_time": rows[:20],
    }


def _named(rows: list[dict[str, Any]], needle: str) -> dict[str, Any]:
    matches = [row for row in rows if needle in row["name"]]
    return {
        "needle": needle,
        "instances": sum(row["instances"] for row in matches),
        "total_time_ns": sum(row["total_time_ns"] for row in matches),
        "matches": matches,
    }


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    arraypull = payload["arraypull"]
    jax = payload["jax"]
    intended = payload["arraypull_intended_normal_equation_kernels"]
    lines = [
        "# Constant Refinement Profile Summary",
        "",
        "These profiles cover one steady-state measured 12-step LM refinement on",
        "2,048 depth-1 EML programs with 512 samples on the same RTX 4090.",
        "Compilation, setup, and the warmup fit are outside the capture range.",
        "",
        "## Launch Summary",
        "",
        "| Runtime | Kernel instances | Unique names | Summed device time |",
        "| --- | ---: | ---: | ---: |",
        (
            f"| ArrayPull/PyTorch | {arraypull['kernel_instances']:,} | "
            f"{arraypull['unique_kernel_names']:,} | "
            f"{arraypull['summed_kernel_time_ns'] / 1e6:.3f} ms |"
        ),
        (
            f"| JAX/XLA | {jax['kernel_instances']:,} | "
            f"{jax['unique_kernel_names']:,} | "
            f"{jax['summed_kernel_time_ns'] / 1e6:.3f} ms |"
        ),
        "",
        "ArrayPull's intended fused normal-equation work is:",
        "",
        (
            f"- partial kernels: {intended['partials']['instances']} launches, "
            f"{intended['partials']['total_time_ns'] / 1e6:.3f} ms;"
        ),
        (
            f"- reduction kernels: {intended['reductions']['instances']} launches, "
            f"{intended['reductions']['total_time_ns'] / 1e6:.3f} ms."
        ),
        "",
        "There are 13 launches of each because one complete fit performs one initial",
        "normal-equation evaluation plus one trial evaluation for each of 12 LM",
        "iterations.",
        "",
        "## Mechanistic Finding",
        "",
        "The fused primitive is not the dominant source of ArrayPull's end-to-end",
        "latency. PyTorch launches hundreds of selection, masking, norm, and small",
        "batched linear-algebra kernels around it. XLA compiles the complete fixed-step",
        "LM loop and emits a smaller, shorter device program. Therefore the strongest",
        "baseline falsifies the current end-to-end performance claim even though the",
        "normal-equation kernel itself beats PyTorch materialization.",
        "",
        "Nsight Systems reports kernel time, not host compilation time. Nsight Compute",
        "hardware counters remain unavailable because this machine rejects counter",
        "collection with `ERR_NVGPUCTRPERM`.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arraypull", type=Path, required=True)
    parser.add_argument("--jax", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "gpu/results/paper/profiles/constant_refinement_profile_summary.json",
    )
    args = parser.parse_args()

    arraypull_rows = _kernel_rows(args.arraypull)
    jax_rows = _kernel_rows(args.jax)
    payload = {
        "scope": {
            "programs": 2048,
            "samples": 512,
            "steps": 12,
            "profiled_fits_per_runtime": 1,
            "warmup_fits_outside_capture": 1,
            "capture_range": "cudaProfilerApi",
            "arraypull_config": "gpu/benchmarks/config/profile_same_algorithm_arraypull.yaml",
            "jax_config": "gpu/benchmarks/config/profile_same_algorithm_jax.yaml",
            "device": "NVIDIA GeForce RTX 4090",
            "counter_collection": "unavailable: ERR_NVGPUCTRPERM",
        },
        "arraypull": _summarize(args.arraypull, arraypull_rows),
        "jax": _summarize(args.jax, jax_rows),
        "arraypull_intended_normal_equation_kernels": {
            "partials": _named(arraypull_rows, "_depth1_normal_partials_kernel"),
            "reductions": _named(arraypull_rows, "_normal_reduce_kernel"),
        },
        "mechanism": (
            "ArrayPull fuses normal-equation construction, but its Python/PyTorch LM "
            "state machine launches many selection and small batched-solve kernels. "
            "JAX/XLA compiles the complete fixed-step optimizer loop."
        ),
    }
    write_json(args.output, payload)
    markdown = args.output.with_suffix(".md")
    _write_markdown(markdown, payload)
    print(args.output)
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
