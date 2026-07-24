"""Render a compact, claim-disciplined Markdown report from validation JSON."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any


def _f(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return str(number)
    if number == 0:
        return "0"
    if abs(number) < 1e-3 or abs(number) >= 1e4:
        return f"{number:.{digits}e}"
    return f"{number:.{digits}f}"


def _speed(row: dict[str, Any], name: str) -> float:
    return float(row["timing"]["speedups"][name]["summary"]["median"])


def render(results: dict[str, Any], path: Path) -> None:
    ledger = results["ledger"]
    verdict = results["verdict"]
    lines: list[str] = []
    lines.append("# ArrayPull / EML Independent CPU Validation Report")
    lines.append("")
    lines.append(f"**Profile:** `{results['config']['name']}`  ")
    lines.append(f"**Generated:** `{results['generated_utc']}`  ")
    lines.append(
        f"**Checks:** **{ledger['passed']}/{ledger['total']} passed**  "
    )
    lines.append(f"**CPU verdict:** **{verdict['cpu_verdict']}**")
    lines.append("")
    lines.append(
        "Reference JSON shipped with the bundle was not used as an acceptance "
        "oracle. Every number below was regenerated in this run."
    )
    lines.append("")

    lines.append("## Decision gates")
    lines.append("")
    lines.append("| Gate | Result | Evidence |")
    lines.append("|---|---:|---|")
    for gate in verdict["gates"]:
        lines.append(
            f"| {gate['name']} | {'PASS' if gate['passed'] else 'FAIL'} | {gate['evidence']} |"
        )
    lines.append("")

    env = results["environment"]
    lines.append("## Environment")
    lines.append("")
    lines.append(f"- CPU: {env['processor']}")
    lines.append(f"- Python: {env['python'].split()[0]}")
    for name, version in env["packages"].items():
        lines.append(f"- {name}: {version or 'not installed'}")
    lines.append(f"- Thread controls: `{env['thread_environment']}`")
    lines.append("")

    numpy_correctness = results.get("numpy_correctness") or {}
    torch_correctness = results.get("torch_correctness") or {}
    lines.append("## Independent correctness")
    lines.append("")
    lines.append("| Quantity | Maximum observed error |")
    lines.append("|---|---:|")
    if numpy_correctness:
        lines.append(
            "| NumPy directional derivatives | "
            f"{_f(numpy_correctness.get('maximum_directional_error'))} |"
        )
        lines.append(
            "| NumPy JVP/VJP adjoint identity | "
            f"{_f(numpy_correctness.get('maximum_jvp_vjp_adjoint_error'))} |"
        )
        lines.append(
            "| NumPy jacrev vs. jacfwd | "
            f"{_f(numpy_correctness.get('maximum_jacrev_jacfwd_error'))} |"
        )
    if torch_correctness:
        lines.append(
            "| ArrayPull value | "
            f"{_f(torch_correctness.get('maximum_value_error'))} |"
        )
        lines.append(
            "| ArrayPull first derivative | "
            f"{_f(torch_correctness.get('maximum_gradient_error'))} |"
        )
        lines.append(
            "| ArrayPull Hessian-vector product | "
            f"{_f(torch_correctness.get('maximum_hvp_error'))} |"
        )
    lines.append("")

    torch_performance = results.get("torch_performance") or {}
    if torch_performance.get("rows"):
        lines.append("## PyTorch CPU pull-through performance")
        lines.append("")
        lines.append(
            "Times include forward, scalar reduction, reverse pass, and gradient "
            "materialization. Speedups use order-randomized paired samples."
        )
        lines.append("")
        lines.append(
            "| Threads | Dtype | Depth | Leaves | Batch | ArrayPull speedup | "
            "Levelwise speedup | Error |"
        )
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
        for row in torch_performance["rows"]:
            error = max(
                float(row.get("max_value_error", 0.0)),
                float(row.get("max_gradient_error", 0.0)),
                float(row.get("maximum_value_or_gradient_error", 0.0)),
            )
            lines.append(
                f"| {row['threads']} | {row['dtype']} | {row['depth']} | "
                f"{row['leaves']} | {row['batch']} | "
                f"{_f(_speed(row, 'arraypull_backend'))}× | "
                f"{_f(_speed(row, 'levelwise'))}× | "
                f"{_f(error)} |"
            )
        lines.append("")
        lines.append(
            f"Geometric-mean ArrayPull speedup over the complete grid: "
            f"**{_f(torch_performance['arraypull_speedup_geometric_mean'])}×**."
        )
        profiles = torch_performance.get("memory_profile", {}).get("profiles", {})
        node_bytes = float(profiles.get("nodewise", {}).get("saved_bytes", 0.0))
        custom_bytes = float(profiles.get("custom_pullback", {}).get("saved_bytes", 0.0))
        if custom_bytes > 0:
            lines.append(
                f"At the memory-profile point, the custom pullback retained "
                f"**{_f(node_bytes/custom_bytes)}× fewer saved-tensor bytes** than nodewise autograd."
            )
        lines.append("")

    numpy_performance = results.get("numpy_performance") or {}
    fusion_rows = numpy_performance.get("fused_eml_grid", [])
    if fusion_rows:
        lines.append("## NumPy AD ablations")
        lines.append("")
        lines.append("### Fused EML versus decomposed tape")
        lines.append("")
        lines.append("| Width | Depth | Speedup | Node reduction |")
        lines.append("|---:|---:|---:|---:|")
        for row in fusion_rows:
            lines.append(
                f"| {row['width']} | {row['depth']} | "
                f"{_f(_speed(row, 'fused'))}× | "
                f"{_f(100*row['node_reduction_fraction'])}% |"
            )
        lines.append("")

        reuse_rows = numpy_performance.get("reusable_vjp_grid", [])
        lines.append("### Reusing one retained pullback")
        lines.append("")
        lines.append("| Width | Cotangents | Speedup over retracing |")
        lines.append("|---:|---:|---:|")
        for row in reuse_rows:
            lines.append(
                f"| {row['width']} | {row['cotangents']} | "
                f"{_f(_speed(row, 'reuse'))}× |"
            )
        lines.append("")

    optimization = results.get("optimization") or {}
    scipy_rows = optimization.get("scipy_lbfgsb", {}).get("rows", [])
    if scipy_rows:
        lines.append("## Numerical optimization consequences")
        lines.append("")
        lines.append(
            "| Dimension | Exact-AD speedup | Function-evaluation reduction | "
            "Objective gap |"
        )
        lines.append("|---:|---:|---:|---:|")
        for row in scipy_rows:
            lines.append(
                f"| {row['dimension']} | {_f(row['median_speedup'])}× | "
                f"{_f(row['function_evaluation_reduction_factor'])}× | "
                f"{_f(row['objective_gap'])} |"
            )
        lines.append("")

    matrix_rows = optimization.get("matrix_free_gauss_newton", {}).get("rows", [])
    if matrix_rows:
        lines.append("### Matrix-free Gauss–Newton products")
        lines.append("")
        lines.append("| Residuals × parameters | Speedup | Max error |")
        lines.append("|---|---:|---:|")
        for row in matrix_rows:
            lines.append(
                f"| {row['n_residuals']} × {row['n_parameters']} | "
                f"{_f(_speed(row, 'matrix_free'))}× | {_f(row['max_error'])} |"
            )
        lines.append("")

    lines.append("## What this CPU campaign establishes")
    lines.append("")
    lines.append(
        "A passing run establishes mathematical correctness for the tested "
        "surface, safe rejection of non-matching graphs, CPU crossover behavior, "
        "graph/saved-tensor reductions, transform compatibility, and concrete "
        "benefits in numerical optimization. It is sufficient evidence for a "
        "CPU/compiler research result and for deciding whether accelerator work is justified."
    )
    lines.append("")
    lines.append("## What it does not establish")
    lines.append("")
    lines.append(
        "This run does not establish CUDA/ROCm throughput, kernel-launch reduction, "
        "accelerator memory bandwidth behavior, mixed-precision stability, distributed "
        "training behavior, or superiority over TorchInductor on production GPU workloads. "
        "Those claims require direct accelerator measurements."
    )
    lines.append("")

    failures = ledger.get("failures", [])
    if failures:
        lines.append("## Failures")
        lines.append("")
        for failure in failures[:100]:
            lines.append(
                f"- `{failure['suite']} / {failure['name']}`: metric="
                f"`{failure['metric']}`, threshold=`{failure['threshold']}`"
            )
        if len(failures) > 100:
            lines.append(f"- …and {len(failures)-100} more; inspect the JSON report.")
        lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
