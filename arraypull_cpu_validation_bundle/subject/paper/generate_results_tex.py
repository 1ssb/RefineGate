"""Generate LaTeX macros from the machine-readable benchmark results."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "results.json"
OUTPUT = ROOT / "results.tex"


def sci(value: float, digits: int = 2) -> str:
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return rf"${mantissa}\times 10^{{{int(exponent)}}}$"


def fixed(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def pct(fraction: float, digits: int = 1) -> str:
    return f"{100.0 * fraction:.{digits}f}\\%"


def command(name: str, value: object) -> str:
    return rf"\newcommand{{\{name}}}{{{value}}}"


def main() -> None:
    data = json.loads(INPUT.read_text(encoding="utf-8"))
    correctness = data["correctness"]
    accuracy = data["accuracy"]
    fused = data["fused_eml"]
    reuse = data["reusable_pullback"]
    gn = data["matrix_free_gauss_newton"]
    checkpoint = data["checkpointing"]
    deep = data["deep_tape"]
    interop = data["interoperability"]
    env = data["environment"]

    macros = [
        "% Generated from paper/results.json. Do not edit by hand.",
        command("BenchRepeats", data["repeats"]),
        command("FundamentalPassed", correctness["fundamental"]["passed"]),
        command("FundamentalTotal", correctness["fundamental"]["total"]),
        command("RobustnessPassed", correctness["robustness"]["passed"]),
        command("RobustnessTotal", correctness["robustness"]["total"]),
        command("OptimizationPassed", correctness["optimization"]["passed"]),
        command("OptimizationTotal", correctness["optimization"]["total"]),
        command("CombinedPassed", correctness["combined"]["passed"]),
        command("CombinedTotal", correctness["combined"]["total"]),
        command("ReverseMaxError", sci(accuracy["max_reverse_protocol_directional_error"])),
        command("ForwardMaxError", sci(accuracy["max_forward_directional_error"])),
        command("TransposeMaxError", sci(accuracy["max_jvp_vjp_transpose_error"])),
        command("GNMaxError", sci(accuracy["max_gauss_newton_product_error"])),
        command("CurveParameterError", sci(accuracy["max_curve_parameter_error"])),
        command("CurveFitCost", sci(accuracy["max_curve_fit_cost"])),
        command("CurveMedianIterations", fixed(accuracy["median_curve_fit_iterations"], 0)),
        command("FusedSingleNodes", fused["single_nodes_fused"]),
        command("DecomposedSingleNodes", fused["single_nodes_decomposed"]),
        command("FusedChainNodes", fused["chain_nodes_fused"]),
        command("DecomposedChainNodes", fused["chain_nodes_decomposed"]),
        command("FusedNodeReduction", pct(fused["chain_node_reduction_fraction"])),
        command("FusedSpeedupMin", fixed(fused["speedup"]["minimum"])),
        command("FusedSpeedupMedian", fixed(fused["speedup"]["median"])),
        command("FusedSpeedupMax", fixed(fused["speedup"]["maximum"])),
        command("PullbackSpeedupMin", fixed(reuse["speedup"]["minimum"])),
        command("PullbackSpeedupMedian", fixed(reuse["speedup"]["median"])),
        command("PullbackSpeedupMax", fixed(reuse["speedup"]["maximum"])),
        command("GNParameters", gn["n_parameters"]),
        command("GNResiduals", gn["n_residuals"]),
        command("GNDenseElements", gn["dense_jacobian_elements"]),
        command("GNVectorElements", gn["matrix_free_largest_vector_elements"]),
        command("GNSpeedupMin", fixed(gn["speedup"]["minimum"])),
        command("GNSpeedupMedian", fixed(gn["speedup"]["median"])),
        command("GNSpeedupMax", fixed(gn["speedup"]["maximum"])),
        command("CheckpointBlocks", checkpoint["blocks"]),
        command("CheckpointStepsPerBlock", checkpoint["steps_per_block"]),
        command("CheckpointDirectNodes", checkpoint["direct_nodes"]),
        command("CheckpointRetainedNodes", checkpoint["checkpoint_nodes"]),
        command("CheckpointNodeReduction", pct(checkpoint["retained_node_reduction_fraction"], 2)),
        command("CheckpointGradientError", sci(checkpoint["gradient_max_error"])),
        command("CheckpointTimeMedian", fixed(checkpoint["relative_time"]["median"])),
        command("DeepTapeSteps", f"{deep['steps']:,}"),
        command("DeepTapeNodes", f"{deep['active_nodes']:,}"),
        command("DeepTapeError", sci(deep["gradient_error"])),
        command("NumPyUfuncs", interop["numpy_ufuncs"]),
        command("NumPyFunctions", interop["numpy_functions"]),
        command("SciPyPassed", interop["scipy_adapter_passed"]),
        command("SciPyTotal", interop["scipy_adapter_total"]),
        command("SciPyMaxError", sci(interop["max_scipy_solution_error"])),
        command("PythonVersion", env["python"]),
        command("NumPyVersion", env["numpy"]),
        command("ProcessorName", env["processor"].replace("_", r"\_")),
        command("OpenBLASThreads", env["openblas_num_threads"]),
        command("OMPThreads", env["omp_num_threads"]),
    ]
    OUTPUT.write_text("\n".join(macros) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
