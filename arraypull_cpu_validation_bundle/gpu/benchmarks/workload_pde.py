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
from validation.arraypull_backend import nodewise_eml_tree

from _benchlib import add_common_args, base_payload, benchmark_function_set, compile_with_timing, make_leaves, require_cuda, value_grad, write_result


def _peak(func, leaves: torch.Tensor) -> dict[str, int]:
    torch.cuda.reset_peak_memory_stats()
    value_grad(func, leaves)
    torch.cuda.synchronize()
    return {
        "allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }


def pde_residual_proxy(leaves: torch.Tensor, coords: torch.Tensor, depth: int) -> torch.Tensor:
    # Burgers-style residual proxy with an EML tree as one nonlinear residual
    # component.  It is a coverage probe, not a validated physical model.
    tree = nodewise_eml_tree(leaves, depth)
    x = coords[:, 0]
    t = coords[:, 1]
    u = torch.sin(x) * torch.exp(-0.1 * t) + 0.05 * tree
    u_t = -0.1 * torch.sin(x) * torch.exp(-0.1 * t)
    u_x = torch.cos(x) * torch.exp(-0.1 * t)
    u_xx = -torch.sin(x) * torch.exp(-0.1 * t)
    residual = u_t + u * u_x - 0.01 * u_xx
    return (residual * residual).mean()


def main() -> int:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args()
    require_cuda()
    payload = base_payload("workload_pde", args)
    depth, batch = (5, 128) if args.quick else (8, 512)
    leaves = make_leaves(depth, batch, torch.float32, seed=args.seed, operator_name="eml")
    coords = torch.rand(batch, 2, device="cuda", dtype=torch.float32)
    fn = lambda z, c: pde_residual_proxy(z, c, depth)
    eager = lambda z: fn(z, coords)
    inductor, inductor_info = compile_with_timing(eager, backend="inductor", sample=leaves)
    backend = ArrayPullGPUBackend()
    arraypull, arraypull_info = compile_with_timing(eager, backend=backend, sample=leaves)
    functions = {"eager_cuda": eager}
    if inductor is not None:
        functions["inductor"] = inductor
    if arraypull is not None:
        functions["arraypull"] = arraypull
    ref_value, ref_grad = value_grad(eager, leaves)
    checks = []
    for name, func in functions.items():
        value, grad = value_grad(func, leaves)
        checks.append(
            {
                "name": name,
                "max_error": max(float((value - ref_value).abs().max().cpu()), float((grad - ref_grad).abs().max().cpu())),
                "passed": bool(torch.allclose(value, ref_value, atol=1e-4, rtol=1e-4)),
            }
        )
    timing = benchmark_function_set(functions, leaves, baseline="eager_cuda", warmups=args.warmups, repeats=args.repeats, seed=args.seed)
    peaks = {name: _peak(func, leaves) for name, func in functions.items()}
    best_inductor_speedup = None
    if "inductor" in timing["timings_ms"] and "arraypull" in timing["timings_ms"]:
        best_inductor_speedup = timing["timings_ms"]["inductor"]["median"] / timing["timings_ms"]["arraypull"]["median"]
    payload.update(
        {
            "workload_type": "scientific_proxy",
            "workload": "burgers_residual_proxy",
            "depth": depth,
            "batch": batch,
            "compiled": {"inductor": inductor_info, "arraypull": arraypull_info},
            "checks": checks,
            "peak_memory": peaks,
            "best_inductor_speedup": best_inductor_speedup,
            "timing": timing,
            "gate_note": "Proxy workload only; does not count as one of the required real scientific workloads.",
        }
    )
    path = write_result("workload_pde", payload)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
