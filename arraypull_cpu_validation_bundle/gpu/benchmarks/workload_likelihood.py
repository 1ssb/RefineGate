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


def likelihood_proxy(leaves: torch.Tensor, observations: torch.Tensor, centers: torch.Tensor, depth: int) -> torch.Tensor:
    tree = nodewise_eml_tree(leaves, depth)
    diff = observations[:, None] - centers[None, :]
    log_components = -0.5 * diff * diff - 0.5 * torch.log(torch.tensor(6.283185307179586, device=observations.device))
    mixture = torch.logsumexp(log_components, dim=1)
    nonlinear_potential = 0.02 * tree
    return -(mixture + nonlinear_potential).mean()


def main() -> int:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args()
    require_cuda()
    payload = base_payload("workload_likelihood", args)
    depth, batch = (5, 128) if args.quick else (8, 512)
    leaves = make_leaves(depth, batch, torch.float32, seed=args.seed + 1, operator_name="eml")
    observations = torch.randn(batch, device="cuda", dtype=torch.float32)
    centers = torch.linspace(-2.0, 2.0, 8, device="cuda", dtype=torch.float32)
    fn = lambda z: likelihood_proxy(z, observations, centers, depth)
    inductor, inductor_info = compile_with_timing(fn, backend="inductor", sample=leaves)
    backend = ArrayPullGPUBackend()
    arraypull, arraypull_info = compile_with_timing(fn, backend=backend, sample=leaves)
    functions = {"eager_cuda": fn}
    if inductor is not None:
        functions["inductor"] = inductor
    if arraypull is not None:
        functions["arraypull"] = arraypull
    ref_value, ref_grad = value_grad(fn, leaves)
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
    timing = benchmark_function_set(functions, leaves, baseline="eager_cuda", warmups=args.warmups, repeats=args.repeats, seed=args.seed + 1)
    peaks = {name: _peak(func, leaves) for name, func in functions.items()}
    best_inductor_speedup = None
    if "inductor" in timing["timings_ms"] and "arraypull" in timing["timings_ms"]:
        best_inductor_speedup = timing["timings_ms"]["inductor"]["median"] / timing["timings_ms"]["arraypull"]["median"]
    payload.update(
        {
            "workload_type": "scientific_proxy",
            "workload": "mixture_likelihood_proxy",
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
    path = write_result("workload_likelihood", payload)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
