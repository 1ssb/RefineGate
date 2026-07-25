"""Generate the exact JSON numbers used by the Pullback paper."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time

import numpy as np

from . import fundamental_benchmark as fundamental
from . import optimization_benchmark as optimization
from . import robustness_benchmark as robustness



def _processor_name():
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _summary(values):
    values = [float(v) for v in values]
    return {
        "median": statistics.median(values),
        "minimum": min(values),
        "maximum": max(values),
    }


def run(repeats=7, seed=2026):
    start = time.perf_counter()
    fundamental_runs = [fundamental.run(seed) for _ in range(repeats)]
    optimization_runs = [optimization.run(seed) for _ in range(repeats)]
    robust = robustness.run(seed)

    f0, o0 = fundamental_runs[0], optimization_runs[0]
    result = {
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "processor": _processor_name(),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        },
        "repeats": repeats,
        "correctness": {
            "fundamental": {"passed": f0["passed"], "total": f0["total"]},
            "robustness": {"passed": robust["passed"], "total": robust["total"]},
            "optimization": {"passed": o0["passed"], "total": o0["total"]},
            "combined": {
                "passed": f0["passed"] + robust["passed"] + o0["passed"],
                "total": f0["total"] + robust["total"] + o0["total"],
            },
        },
        "accuracy": {
            "max_reverse_protocol_directional_error": f0["max_errors"]["numpy_protocol"],
            "max_forward_directional_error": o0["max_errors"]["jvp_directional"],
            "max_jvp_vjp_transpose_error": o0["max_errors"]["jvp_vjp_transpose"],
            "max_gauss_newton_product_error": o0["dense_vs_matrix_free"]["max_error"],
            "max_curve_parameter_error": o0["max_curve_parameter_error"],
            "max_curve_fit_cost": o0["max_curve_fit_cost"],
            "median_curve_fit_iterations": o0["median_curve_fit_iterations"],
        },
        "interoperability": {
            "numpy_ufuncs": f0["supported_numpy_ufuncs"],
            "numpy_functions": f0["supported_numpy_functions"],
            "scipy_adapter_passed": o0["categories"].get(
                "scipy_one_line_adapter", {"passed": 0}
            )["passed"],
            "scipy_adapter_total": o0["categories"].get(
                "scipy_one_line_adapter", {"total": 0}
            )["total"],
            "max_scipy_solution_error": o0["max_scipy_solution_error"],
        },
        "fused_eml": {
            "single_nodes_fused": f0["single_eml_fused_nodes"],
            "single_nodes_decomposed": f0["single_eml_decomposed_nodes"],
            "chain_nodes_fused": f0["chain_fused_nodes"],
            "chain_nodes_decomposed": f0["chain_decomposed_nodes"],
            "chain_node_reduction_fraction": f0["chain_node_reduction_fraction"],
            "speedup": _summary([r["fused_speedup"] for r in fundamental_runs]),
        },
        "reusable_pullback": {
            "speedup": _summary(
                [r["pullback_reuse_speedup"] for r in fundamental_runs]
            )
        },
        "matrix_free_gauss_newton": {
            **{
                k: v
                for k, v in o0["dense_vs_matrix_free"].items()
                if k not in {
                    "matrix_free_median_seconds",
                    "dense_median_seconds",
                    "speedup",
                }
            },
            "speedup": _summary(
                [r["dense_vs_matrix_free"]["speedup"] for r in optimization_runs]
            ),
        },
        "checkpointing": {
            **{
                k: v
                for k, v in o0["checkpoint_profile"].items()
                if k not in {
                    "direct_median_seconds",
                    "checkpoint_median_seconds",
                    "time_overhead",
                }
            },
            "relative_time": _summary(
                [r["checkpoint_profile"]["time_overhead"] for r in optimization_runs]
            ),
        },
        "deep_tape": {
            "steps": f0["deep_tape_depth"],
            "active_nodes": f0["deep_tape_graph_nodes"],
            "gradient_error": f0["max_errors"]["deep_tape"],
        },
        "generation_seconds": time.perf_counter() - start,
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output")
    args = parser.parse_args()
    result = run(args.repeats, args.seed)
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
