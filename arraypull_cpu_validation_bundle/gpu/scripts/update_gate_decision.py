#!/usr/bin/env python
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gpu.common import RESULTS, read_json, write_json


def _raw_files(kind: str) -> list[Path]:
    return sorted((RESULTS / "raw").glob(f"{kind}_*.json"))


def _latest(kind: str):
    files = _raw_files(kind)
    return read_json(files[-1]) if files else None


def _version_lt(left: str, right: str) -> bool:
    def parts(value: str) -> list[int]:
        head = value.split("+", 1)[0]
        result = []
        for item in head.split(".")[:3]:
            digits = "".join(ch for ch in item if ch.isdigit())
            result.append(int(digits or 0))
        while len(result) < 3:
            result.append(0)
        return result

    return parts(left) < parts(right)


def main() -> int:
    env = read_json(RESULTS / "environment.json") if (RESULTS / "environment.json").exists() else {}
    synthetic = _latest("synthetic_grid")
    pde = _latest("workload_pde")
    likelihood = _latest("workload_likelihood")
    diffopt = _latest("workload_differentiable_optimization")
    profile_files = sorted((RESULTS / "profiles").glob("*"))

    workloads = [row for row in (pde, likelihood, diffopt) if row is not None]
    real_workloads = [row for row in workloads if row.get("workload_type") == "real"]
    real_workloads_with_gain = [
        row for row in real_workloads
        and row.get("best_inductor_speedup", 0.0) >= 1.30
    ]
    architectures = []
    for source in [env] + [row for row in (synthetic, pde, likelihood, diffopt) if row]:
        for device in source.get("cuda_devices", []):
            key = {
                "name": device.get("name"),
                "compute_capability": device.get("compute_capability"),
            }
            if key not in architectures:
                architectures.append(key)

    blockers = []
    if not env.get("torch", {}).get("cuda_available", False):
        blockers.append("CUDA is not available in the captured environment")
    version = str(env.get("torch", {}).get("version", ""))
    if version and _version_lt(version, "2.10"):
        blockers.append(f"canonical environment requires PyTorch >=2.10; captured {version}")
    if len(architectures) < 2:
        blockers.append("cross-architecture replication is incomplete")
    if len(real_workloads_with_gain) < 2:
        blockers.append("fewer than two real workloads beat Inductor by the required threshold")
    blockers.append("higher-order fused Triton backward is not implemented; double backward uses a PyTorch fallback")
    if not profile_files:
        blockers.append("Nsight profiler evidence has not been collected")
    blockers.append("full Nsight Systems and Nsight Compute winning/losing profiler evidence is incomplete")

    best_inductor_speedup = None
    if synthetic:
        values = synthetic.get("best_speedups_over_inductor", [])
        if values:
            best_inductor_speedup = max(row.get("median", 0.0) for row in values)
    decision = {
        "gpu_gate_passed": False,
        "correctness_passed": False,
        "real_workloads_tested": len(real_workloads),
        "gpu_architectures_tested": architectures,
        "best_inductor_speedup": best_inductor_speedup,
        "best_peak_memory_reduction": None,
        "fused_kernel_implemented": True,
        "multi_gpu_claim_tested": False,
        "profiler_traces": [str(path.relative_to(RESULTS)) for path in profile_files],
        "supported_claims": [
            "A first experimental Triton EML tree path is implemented for selected CUDA tensor cases."
        ],
        "unsupported_claims": [
            "GPU establishment gate passed",
            "superiority over PyTorch Inductor",
            "cross-architecture reproducibility",
            "real-workload end-to-end gains",
            "mixed-precision stability",
            "multi-GPU scaling",
        ],
        "blocking_failures": blockers,
    }
    if synthetic and synthetic.get("correctness", {}).get("all_passed"):
        decision["correctness_passed"] = True
    write_json(RESULTS / "gpu_gate_decision.json", decision)
    print(RESULTS / "gpu_gate_decision.json")
    return 1 if decision["gpu_gate_passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
