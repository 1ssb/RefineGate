#!/usr/bin/env python3
"""Run the complete self-contained ArrayPull/EML CPU validation campaign."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

BUNDLE = Path(__file__).resolve().parent
SUBJECT = BUNDLE / "subject"
for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(key, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
if not os.environ.get("TERM"):
    os.environ["TERM"] = "dumb"
sys.path.insert(0, str(BUNDLE))
sys.path.insert(0, str(SUBJECT))

from validation.common import Ledger, environment, write_json  # noqa: E402
from validation import legacy_suite, numpy_suite, optimization_suite, stress_suite, torch_suite  # noqa: E402


def _suite(
    name: str,
    function: Callable[[], Any],
    ledger: Ledger,
    timings: dict[str, float],
) -> Any:
    """Run one suite with visible progress and failure capture.

    Long profiles can run for many minutes. Progress lines make the harness
    auditable in CI and let an external manager distinguish slow work from a
    stalled process without weakening any acceptance gate.
    """
    started = time.perf_counter()
    print(f"[START] {name}", flush=True)
    try:
        result = function()
        return result
    except Exception as exc:
        ledger.add(
            "harness",
            name,
            False,
            metric=repr(exc),
            threshold="no exception",
            traceback=traceback.format_exc(),
        )
        return {"error": repr(exc), "traceback": traceback.format_exc()}
    finally:
        timings[name] = time.perf_counter() - started
        print(f"[DONE]  {name}: {timings[name]:.3f}s", flush=True)


def _speedup_rows(results: dict[str, Any]) -> dict[str, Any]:
    observations: dict[str, Any] = {}

    fused = []
    for row in results.get("numpy", {}).get("performance", {}).get("fused_eml_grid", []):
        speed = row["timing"]["speedups"]["fused"]
        fused.append(
            {
                "width": row["width"],
                "depth": row["depth"],
                "median": speed["summary"]["median"],
                "ci_low": speed["bootstrap_median_95pct"]["low"],
                "ci_high": speed["bootstrap_median_95pct"]["high"],
                "node_reduction_fraction": row["node_reduction_fraction"],
            }
        )
    observations["numpy_fused_eml"] = fused

    reuse = []
    for row in results.get("numpy", {}).get("performance", {}).get("reusable_vjp_grid", []):
        speed = row["timing"]["speedups"]["reuse"]
        reuse.append(
            {
                "width": row["width"],
                "cotangents": row["cotangents"],
                "median": speed["summary"]["median"],
                "ci_low": speed["bootstrap_median_95pct"]["low"],
                "ci_high": speed["bootstrap_median_95pct"]["high"],
            }
        )
    observations["numpy_reusable_vjp"] = reuse

    torch_rows = []
    for row in results.get("torch", {}).get("performance", {}).get("rows", []):
        timing = row["timing"]
        entry = {
            "threads": row["threads"],
            "dtype": row["dtype"],
            "batch": row["batch"],
            "depth": row["depth"],
            "leaves": row["leaves"],
        }
        for candidate in ("levelwise", "custom_pullback", "one_line_backend"):
            if candidate in timing["speedups"]:
                speed = timing["speedups"][candidate]
                entry[candidate] = {
                    "median": speed["summary"]["median"],
                    "ci_low": speed["bootstrap_median_95pct"]["low"],
                    "ci_high": speed["bootstrap_median_95pct"]["high"],
                }
        torch_rows.append(entry)
    observations["torch_tree"] = torch_rows

    inductor = []
    for row in results.get("torch", {}).get("performance", {}).get("inductor_rows", []):
        steady = row.get("steady_state")
        if not steady:
            continue
        times = steady["timings_seconds"]
        if "nodewise_inductor" in times and "levelwise_inductor" in times:
            node = times["nodewise_inductor"]["median"]
            level = times["levelwise_inductor"]["median"]
            inductor.append(
                {
                    "depth": row["depth"],
                    "batch": row["batch"],
                    "nodewise_inductor_seconds": node,
                    "levelwise_inductor_seconds": level,
                    "levelwise_over_nodewise_inductor_speedup": node / level,
                    "backends": row["backends"],
                }
            )
    observations["torch_inductor_crossover"] = inductor

    scipy = []
    for row in (
        results.get("optimization", {})
        .get("scipy_lbfgsb", {})
        .get("rows", [])
    ):
        scipy.append(
            {
                "dimension": row["dimension"],
                "median_speedup": row["median_speedup"],
                "function_evaluation_reduction_factor": row[
                    "function_evaluation_reduction_factor"
                ],
                "objective_gap": row["objective_gap"],
            }
        )
    observations["scipy_optimization"] = scipy
    return observations


def _claim_ledger(
    config: dict[str, Any],
    env: dict[str, Any],
    checks: dict[str, Any],
    observations: dict[str, Any],
) -> dict[str, Any]:
    failures = checks["failures"]
    correctness_failures = [
        row for row in failures
        if row["suite"]
        not in {
            "optimization_scipy",
            "torch_inductor",
        }
    ]
    one_line = [
        row["one_line_backend"]
        for row in observations["torch_tree"]
        if "one_line_backend" in row and row["depth"] >= 5
    ]
    one_line_wins = [row for row in one_line if row["ci_low"] > 1.0]
    fused = observations["numpy_fused_eml"]
    fused_wins = [row for row in fused if row["ci_low"] > 1.0]
    reuse = observations["numpy_reusable_vjp"]
    reuse_wins = [row for row in reuse if row["cotangents"] > 1 and row["ci_low"] > 1.0]
    inductor = observations["torch_inductor_crossover"]
    inductor_wins = [row for row in inductor if row["levelwise_over_nodewise_inductor_speedup"] > 1.05]

    torch_runtime = env.get("packages", {}).get("torch")
    cuda = False
    try:
        import torch

        cuda = bool(torch.cuda.is_available())
    except Exception:
        pass

    claims = {
        "C1_correctness_and_AD_semantics": {
            "status": "ESTABLISHED_CPU" if not correctness_failures else "FAILED",
            "evidence": {
                "checks_passed": checks["passed"],
                "checks_total": checks["total"],
                "correctness_failures": len(correctness_failures),
            },
            "permitted_wording": "The tested CPU implementation preserves values and derivatives across the reported validation matrix."
            if not correctness_failures
            else "No correctness claim is permitted until the listed failures are resolved.",
        },
        "C2_fused_EML_CPU_gain": {
            "status": "ESTABLISHED_ON_TESTED_CPU_GRID" if fused_wins else "NOT_ESTABLISHED",
            "evidence": {
                "winning_rows_95pct_CI_above_1": len(fused_wins),
                "tested_rows": len(fused),
            },
            "permitted_wording": "Fused EML reduces tape structure and is faster on the specified CPU cases whose paired confidence interval excludes 1."
            if fused_wins
            else "The run did not establish a statistically separated fused-EML CPU gain.",
        },
        "C3_reusable_pullback_CPU_gain": {
            "status": "ESTABLISHED_ON_TESTED_CPU_GRID" if reuse_wins else "NOT_ESTABLISHED",
            "evidence": {
                "winning_rows_95pct_CI_above_1": len(reuse_wins),
                "tested_rows": len(reuse),
            },
        },
        "C4_one_line_ArrayPull_backend_CPU_gain": {
            "status": "ESTABLISHED_FOR_MATCHED_BALANCED_TREES" if one_line_wins else "NOT_ESTABLISHED",
            "evidence": {
                "winning_depth_ge_5_rows_95pct_CI_above_1": len(one_line_wins),
                "tested_depth_ge_5_rows": len(one_line),
            },
            "scope": "Exact balanced homogeneous EML trees accepted by the conservative FX matcher; rejected graphs fall back unchanged.",
        },
        "C5_advantage_over_TorchInductor_CPU": {
            "status": "PRELIMINARY" if inductor_wins else "NOT_ESTABLISHED",
            "evidence": {
                "rows_over_1_05x": len(inductor_wins),
                "tested_rows": len(inductor),
            },
            "warning": "Steady-state crossover data do not by themselves establish framework-wide SOTA; compile latency and real workloads must also be considered.",
        },
        "C6_GPU_performance_or_scalability": {
            "status": "NOT_TESTED" if not cuda else "HARDWARE_PRESENT_BUT_SEPARATE_GPU_GATE_REQUIRED",
            "evidence": {"cuda_available": cuda, "torch": torch_runtime},
            "permitted_wording": "No GPU performance, memory, kernel-fusion, or scaling claim is established by this CPU campaign."
            if not cuda
            else "A CUDA runtime is visible, but GPU claims require the dedicated gate in GPU_ESTABLISHMENT_GATE.md.",
        },
        "C7_PyTorch_upstream_readiness": {
            "status": "RESEARCH_PROTOTYPE",
            "requirements_remaining": [
                "real scientific workloads against eager and Inductor",
                "dynamic-shape and aliasing coverage",
                "device-specific kernel or compiler lowering",
                "CUDA evidence for accelerator-facing claims",
                "multi-platform CI and maintainability review",
            ],
        },
    }
    return {
        "profile": config["name"],
        "claims": claims,
        "rule": "Only wording under a claim whose status is ESTABLISHED may be used as an empirical conclusion; PRELIMINARY and NOT_TESTED must remain qualified.",
    }


def _fmt(value: float | int | None, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(float(value)):
        return str(value)
    return f"{float(value):.{digits}g}"


def _report(
    run_id: str,
    config: dict[str, Any],
    env: dict[str, Any],
    timings: dict[str, float],
    checks: dict[str, Any],
    observations: dict[str, Any],
    claims: dict[str, Any],
) -> str:
    lines = [
        "# ArrayPull / EML CPU Experimental Validation Report",
        "",
        f"**Run:** `{run_id}`  ",
        f"**Profile:** `{config['name']}`  ",
        f"**Result:** **{checks['passed']}/{checks['total']} checks passed**  ",
        "",
        "## Environment",
        "",
        f"- Python: `{env.get('python', 'unknown')}`",
        f"- Platform: `{env.get('platform', 'unknown')}`",
        f"- Processor: `{env.get('processor', 'unknown')}`",
        f"- NumPy: `{env.get('packages', {}).get('numpy')}`",
        f"- SciPy: `{env.get('packages', {}).get('scipy')}`",
        f"- PyTorch: `{env.get('packages', {}).get('torch')}`",
        f"- Thread environment: `{env.get('thread_environment')}`",
        "",
        "## Validation totals",
        "",
        "| Suite | Passed | Total |",
        "|---|---:|---:|",
    ]
    for suite, row in sorted(checks["suites"].items()):
        lines.append(f"| `{suite}` | {row['passed']} | {row['total']} |")
    lines.extend(["", "## Key CPU observations", ""])

    fused = observations["numpy_fused_eml"]
    if fused:
        best = max(fused, key=lambda row: row["median"])
        lines.append(
            f"- Fused NumPy EML: best tested paired median **{best['median']:.2f}×** "
            f"(95% bootstrap interval {best['ci_low']:.2f}–{best['ci_high']:.2f}×), "
            f"width {best['width']}, depth {best['depth']}."
        )
    reuse = observations["numpy_reusable_vjp"]
    if reuse:
        best = max(reuse, key=lambda row: row["median"])
        lines.append(
            f"- Reusable VJP: best tested paired median **{best['median']:.2f}×**, "
            f"width {best['width']}, {best['cotangents']} cotangents."
        )
    tree = [row for row in observations["torch_tree"] if "one_line_backend" in row]
    if tree:
        best = max(tree, key=lambda row: row["one_line_backend"]["median"])
        lines.append(
            f"- One-line ArrayPull backend: best tested paired median **{best['one_line_backend']['median']:.2f}×** "
            f"versus eager nodewise execution at depth {best['depth']}, batch {best['batch']}, {best['dtype']}."
        )
    ind = observations["torch_inductor_crossover"]
    if ind:
        best = max(ind, key=lambda row: row["levelwise_over_nodewise_inductor_speedup"])
        lines.append(
            f"- Focused Inductor crossover: best levelwise/nodewise steady-state ratio **{best['levelwise_over_nodewise_inductor_speedup']:.2f}×** "
            f"at depth {best['depth']}, batch {best['batch']}."
        )
    scipy = observations["scipy_optimization"]
    if scipy:
        best = max(scipy, key=lambda row: row["median_speedup"])
        lines.append(
            f"- Exact-AD SciPy bridge: best tested median **{best['median_speedup']:.2f}×** "
            f"with **{best['function_evaluation_reduction_factor']:.1f}×** fewer objective evaluations at dimension {best['dimension']}."
        )

    lines.extend(["", "## Claim ledger", "", "| Claim | Status |", "|---|---|"])
    for name, row in claims["claims"].items():
        lines.append(f"| `{name}` | **{row['status']}** |")

    if checks["failures"]:
        lines.extend(["", "## Failures", ""])
        for failure in checks["failures"][:100]:
            lines.append(
                f"- `{failure['suite']} / {failure['name']}` — metric `{failure.get('metric')}`, threshold `{failure.get('threshold')}`"
            )
        if len(checks["failures"]) > 100:
            lines.append(f"- … {len(checks['failures']) - 100} additional failures are in `results.json`.")
    lines.extend(["", "## Runtime", "", "| Component | Seconds |", "|---|---:|"])
    for name, seconds in timings.items():
        lines.append(f"| `{name}` | {seconds:.3f} |")
    lines.extend(
        [
            "",
            "## GPU conclusion",
            "",
            "This CPU campaign can establish derivative correctness, numerical behavior, structural graph reductions, CPU crossover points, and one-line backend integration. It **cannot** establish CUDA kernel efficiency, accelerator memory behavior, mixed-precision stability, launch reduction, or GPU SOTA. Those claims require the separate GPU gate supplied with the bundle.",
            "",
            "## Reproduction",
            "",
            f"```bash\npython run_validation.py --profile {config['name']}\n```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="smoke", choices=("smoke", "standard", "full", "soak"))
    parser.add_argument(
        "--output", "--output-dir", dest="output", type=Path, default=None,
        help="Result directory. Relative paths are resolved from the bundle root.",
    )
    parser.add_argument("--no-legacy", action="store_true")
    args = parser.parse_args()

    config = json.loads((BUNDLE / "configs" / f"{args.profile}.json").read_text(encoding="utf-8"))
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-{config['name']}"
    if args.output is None:
        output = BUNDLE / "results" / run_id
    elif args.output.is_absolute():
        output = args.output
    else:
        output = BUNDLE / args.output
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    ledger = Ledger()
    timings: dict[str, float] = {}
    env = environment()
    started = time.perf_counter()
    results: dict[str, Any] = {"run_id": run_id, "config": config, "environment": env}

    if not args.no_legacy:
        results["legacy"] = _suite(
            "legacy",
            lambda: legacy_suite.run(SUBJECT, config, ledger),
            ledger,
            timings,
        )
    results["numpy"] = {
        "correctness": _suite(
            "numpy_correctness",
            lambda: numpy_suite.run_correctness(config, ledger),
            ledger,
            timings,
        ),
        "performance": _suite(
            "numpy_performance",
            lambda: numpy_suite.run_performance(config),
            ledger,
            timings,
        ),
    }
    results["optimization"] = _suite(
        "optimization",
        lambda: optimization_suite.run(config, ledger),
        ledger,
        timings,
    )
    results["torch"] = _suite(
        "torch",
        lambda: torch_suite.run(config, ledger),
        ledger,
        timings,
    )
    results["stress"] = _suite(
        "stress",
        lambda: stress_suite.run(config, ledger),
        ledger,
        timings,
    )
    timings["total"] = time.perf_counter() - started

    checks = ledger.summary()
    observations = _speedup_rows(results)
    claims = _claim_ledger(config, env, checks, observations)
    results["checks"] = checks
    results["observations"] = observations
    results["claims"] = claims
    results["timings_seconds"] = timings

    report_text = _report(run_id, config, env, timings, checks, observations, claims)
    write_json(output / "results.json", results)
    write_json(output / "claims.json", claims)
    (output / "report.md").write_text(report_text, encoding="utf-8")

    results_root = (BUNDLE / "results").resolve()
    try:
        latest_value = str(output.relative_to(results_root))
    except ValueError:
        latest_value = str(output)
    (results_root / "LATEST").write_text(latest_value + "\n", encoding="utf-8")
    print(report_text)
    return 0 if checks["passed"] == checks["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
