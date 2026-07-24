#!/usr/bin/env python
from __future__ import annotations

import glob
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gpu.common import environment_snapshot, write_json


def _latest(pattern: str) -> Path | None:
    paths = [Path(path) for path in glob.glob(str(ROOT / pattern))]
    if not paths:
        return None
    return max(paths, key=lambda path: path.stat().st_mtime)


def _read(path: Path | None) -> dict:
    if path is None:
        return {}
    return json.loads(path.read_text())


def _best_architecture(rows: list[dict]) -> tuple[dict | None, dict | None, int, int]:
    best_direct = None
    best_backend = None
    qualifying_direct = 0
    qualifying_backend = 0
    for row in rows:
        depth = int(row.get("depth", 0))
        for name, result in row.get("speedups_over_inductor", {}).items():
            median = float(result.get("median", float("nan")))
            ci_low = float(result.get("bootstrap_median_95pct", {}).get("low", float("nan")))
            item = {
                "depth": row.get("depth"),
                "batch": row.get("batch"),
                "candidate": name,
                "median": median,
                "ci_low": ci_low,
                "ci_high": float(result.get("bootstrap_median_95pct", {}).get("high", float("nan"))),
            }
            if name.startswith("arraypull_backend") and name != "arraypull_backend_auto":
                if best_backend is None or median > best_backend["median"]:
                    best_backend = item
                if depth > 2 and median >= 1.15 and ci_low > 1.05:
                    qualifying_backend += 1
            else:
                if best_direct is None or median > best_direct["median"]:
                    best_direct = item
                if depth > 2 and median >= 1.15 and ci_low > 1.05:
                    qualifying_direct += 1
    return best_direct, best_backend, qualifying_direct, qualifying_backend


def _best_proxy(files: list[Path]) -> float | None:
    values = []
    for path in files:
        data = _read(path)
        value = data.get("best_inductor_speedup")
        if isinstance(value, (int, float)) and math.isfinite(value):
            values.append(float(value))
    return max(values) if values else None


def _best_memory_reduction(memory: dict, *, backend_only: bool) -> float | None:
    best = None
    for row in memory.get("rows", []):
        for name, peak in row.get("peaks", {}).items():
            if backend_only and not name.startswith("arraypull_backend"):
                continue
            if not backend_only and name.startswith("arraypull_backend"):
                continue
            value = peak.get("allocated_reduction_vs_inductor")
            if isinstance(value, (int, float)) and math.isfinite(value):
                best = float(value) if best is None else max(best, float(value))
    return best


def main() -> int:
    arch_path = _latest("gpu/results/raw/architecture_comparison_*-architecture_comparison.json")
    memory_path = _latest("gpu/results/raw/memory_benchmark_*-memory_benchmark.json")
    compile_path = _latest("gpu/results/raw/compile_size_analysis_*-compile_size_analysis.json")
    expression_path = _latest("gpu/results/raw/expression_program_overhead_*-expression_program_overhead.json")
    profile_path = ROOT / "gpu" / "results" / "tables" / "profile_redesign_summary.json"
    correctness_log = _latest("gpu/results/raw/current_cuda_tests_expression_*.log") or _latest(
        "gpu/results/raw/current_cuda_tests_final_*.log"
    )
    cpu_log = _latest("gpu/results/raw/cpu_bundle_verify_*.log")
    proxy_paths = [
        _latest("gpu/results/raw/workload_pde_*-workload_pde.json"),
        _latest("gpu/results/raw/workload_likelihood_*-workload_likelihood.json"),
        _latest("gpu/results/raw/workload_differentiable_optimization_*-workload_differentiable_optimization.json"),
    ]
    proxy_paths = [path for path in proxy_paths if path is not None]

    arch = _read(arch_path)
    memory = _read(memory_path)
    compile_data = _read(compile_path)
    expression_data = _read(expression_path)
    best_direct, best_backend, qualifying_direct, qualifying_backend = _best_architecture(arch.get("rows", []))
    best_proxy = _best_proxy(proxy_paths)
    best_backend_memory = _best_memory_reduction(memory, backend_only=True)
    best_direct_memory = _best_memory_reduction(memory, backend_only=False)
    compile_improvement = None
    if compile_data.get("rows"):
        compiled = compile_data["rows"][0].get("compiled", {})
        ind = compiled.get("inductor", {}).get("compile_and_first_run_seconds")
        whole = compiled.get("arraypull_whole_tree", {}).get("compile_and_first_run_seconds")
        if isinstance(ind, (int, float)) and isinstance(whole, (int, float)) and whole > 0:
            compile_improvement = {
                "inductor_seconds": float(ind),
                "arraypull_whole_tree_seconds": float(whole),
                "speedup": float(ind) / float(whole),
            }
    expression_overhead = None
    if expression_data.get("program"):
        ratio = expression_data["program"].get("expression_program_over_raw_direct", {})
        median_ratio = ratio.get("median")
        if isinstance(median_ratio, (int, float)) and median_ratio > 0:
            expression_overhead = {
                "raw_over_program_median": float(median_ratio),
                "program_over_raw_median": 1.0 / float(median_ratio),
                "bootstrap_median_95pct": ratio.get("bootstrap_median_95pct"),
                "artifact": str(expression_path) if expression_path else None,
            }

    correctness_text = correctness_log.read_text() if correctness_log else ""
    correctness_passed = (
        "56 passed, 1 xfailed" in correctness_text
        or "53 passed, 1 xfailed" in correctness_text
        or "50 passed, 1 xfailed" in correctness_text
    )
    cpu_verified = bool(cpu_log and "bundle manifest verified" in cpu_log.read_text())
    local_passed = bool(
        correctness_passed
        and qualifying_backend >= 3
        and best_proxy is not None
        and best_proxy >= 1.05
    )

    local = {
        "local_gpu_gate_passed": local_passed,
        "correctness_passed": correctness_passed,
        "whole_tree_kernel_implemented": True,
        "chunked_kernel_implemented": True,
        "traceable_operator_integration": True,
        "vmap_status": "registered chunked custom op passes vmap; legacy autograd.Function path remains expected xfail",
        "higher_order_status": "PyTorch differentiable fallback remains; fused higher-order Triton path not implemented",
        "profitability_model_implemented": True,
        "best_inductor_speedup": None if best_backend is None else best_backend["median"],
        "best_inductor_speedup_ci_low": None if best_backend is None else best_backend["ci_low"],
        "best_direct_kernel_inductor_speedup": best_direct,
        "qualifying_synthetic_rows": qualifying_backend,
        "qualifying_direct_kernel_rows": qualifying_direct,
        "best_proxy_speedup": best_proxy,
        "best_peak_memory_reduction": best_backend_memory,
        "best_direct_kernel_peak_memory_reduction": best_direct_memory,
        "compile_time_improvement": compile_improvement,
        "expression_program_direct_api_overhead": expression_overhead,
        "cpu_bundle_verified": cpu_verified,
        "blocking_failures": [
            "forced backend-integrated ArrayPull rewrites were slower than Inductor on the measured rows",
            "registered custom-op integration currently recomputes chunk boundaries in backward",
            "auto profitability therefore falls back to Inductor by default",
            "no workload proxy achieved a meaningful ArrayPull rewrite speedup or memory reduction",
            "Nsight Compute counter collection failed with ERR_NVGPUCTRPERM",
            "only one GPU architecture and non-canonical Python/PyTorch stack were tested",
        ],
        "supported_claims": [
            "direct whole-tree Triton kernels reduce depth-5 fwd+bwd launches to one forward and one backward kernel",
            "direct whole-tree and chunked EML kernels match first-order CUDA correctness tests",
            "explicit ExpressionProgram/ExpressionForest MVP exists for balanced EML trees",
            "measured ExpressionProgram.value_and_grad wrapper overhead is within 10% of raw direct kernels for depth 5 batch 256",
            "registered custom op exposes fake/autograd/vmap hooks and can be lowered by Inductor",
            "default backend auto policy safely falls back to Inductor after local calibration",
            "forced rewrites reduce FX call nodes for matched EML regions",
        ],
        "unsupported_claims": [
            "final GPU establishment",
            "backend-integrated ArrayPull runtime superiority over TorchInductor",
            "real scientific workload gains",
            "cross-architecture reproducibility",
            "Nsight Compute occupancy/register/memory-traffic conclusions",
            "fused higher-order derivative implementation",
            "complete mixed-operator ExpressionIR, trainable-constant forest gradient reductions, SymPy frontend, or SciPy adapter",
        ],
        "artifacts": {
            "architecture_comparison": str(arch_path) if arch_path else None,
            "memory_benchmark": str(memory_path) if memory_path else None,
            "compile_size_analysis": str(compile_path) if compile_path else None,
            "expression_program_overhead": str(expression_path) if expression_path else None,
            "profile_summary": str(profile_path),
            "correctness_log": str(correctness_log) if correctness_log else None,
            "cpu_bundle_verify_log": str(cpu_log) if cpu_log else None,
            "proxy_workloads": [str(path) for path in proxy_paths],
        },
    }

    final = {
        "gpu_gate_passed": False,
        "correctness_passed": correctness_passed,
        "real_workloads_tested": 0,
        "gpu_architectures_tested": ["NVIDIA GeForce RTX 4090 (Ada, compute capability 8.9)"],
        "best_inductor_speedup": None,
        "best_peak_memory_reduction": None,
        "fused_kernel_implemented": True,
        "whole_tree_kernel_implemented": True,
        "chunked_kernel_implemented": True,
        "traceable_operator_integration": True,
        "multi_gpu_claim_tested": False,
        "supported_claims": local["supported_claims"],
        "unsupported_claims": local["unsupported_claims"],
        "blocking_failures": [
            "canonical Python 3.11 / PyTorch >=2.10 CUDA environment has not been run",
            "only one GPU architecture was tested",
            "real validated scientific workloads were not tested",
            "backend-integrated forced rewrites did not beat Inductor",
            "registered custom-op integration does not yet preserve the direct save-all boundary schedule",
            "workload proxies did not show meaningful end-to-end improvement",
            "Nsight Compute counter evidence is unavailable due ERR_NVGPUCTRPERM",
        ],
        "artifacts": local["artifacts"],
        "environment": environment_snapshot(),
    }

    write_json(ROOT / "gpu" / "results" / "local_gpu_gate_decision.json", local)
    write_json(ROOT / "gpu" / "results" / "gpu_gate_decision.json", final)
    print(ROOT / "gpu" / "results" / "local_gpu_gate_decision.json")
    print(ROOT / "gpu" / "results" / "gpu_gate_decision.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
