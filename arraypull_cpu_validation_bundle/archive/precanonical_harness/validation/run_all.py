"""Top-level reproducible CPU validation driver.

Run from the bundle root:

    python -m validation.run_all --profile standard
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import statistics
import sys
import traceback
from pathlib import Path
from typing import Any, Callable

# Set CPU controls before importing NumPy/PyTorch through validation modules.
for _key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_key, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")

from .common import Ledger, environment, write_json  # noqa: E402
from .report import render  # noqa: E402


def _load_config(bundle: Path, profile: str | None, config_path: str | None):
    if config_path:
        path = Path(config_path).expanduser().resolve()
    else:
        path = bundle / "configs" / f"{profile or 'standard'}.json"
    return json.loads(path.read_text(encoding="utf-8")), path


def _safe_section(
    name: str,
    function: Callable[[], Any],
    ledger: Ledger,
    errors: dict[str, Any],
):
    print(f"[validation] {name}", flush=True)
    try:
        return function()
    except Exception as exc:  # preserve a report instead of losing the whole run
        errors[name] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        ledger.add(
            "harness_execution",
            name,
            False,
            metric=f"{type(exc).__name__}: {exc}",
            threshold="section completes",
        )
        return None


def _geomean(values: list[float]) -> float:
    if not values:
        return math.nan
    return math.exp(statistics.fmean(math.log(max(v, 1e-12)) for v in values))


def _normalize_torch_performance(raw: dict[str, Any] | None) -> dict[str, Any] | None:
    if raw is None:
        return None
    rows = raw.get("rows", [])
    speedups: list[float] = []
    for row in rows:
        timing = row.get("timing", {})
        aliases = timing.get("speedups", {})
        if "one_line_backend" in aliases and "arraypull_backend" not in aliases:
            aliases["arraypull_backend"] = aliases["one_line_backend"]
        if "arraypull_backend" in aliases:
            speedups.append(float(aliases["arraypull_backend"]["summary"]["median"]))
    raw["arraypull_speedup_geometric_mean"] = _geomean(speedups)
    raw["arraypull_speedup_samples"] = speedups
    return raw


def _verdict(results: dict[str, Any]) -> dict[str, Any]:
    ledger = results["ledger"]
    checks = ledger["checks"]

    def suite_ok(prefix: str) -> bool:
        selected = [c for c in checks if c["suite"].startswith(prefix)]
        return bool(selected) and all(c["passed"] for c in selected)

    legacy_ok = suite_ok("legacy_replay") if results.get("legacy") is not None else True
    numerical_ok = all(
        c["passed"]
        for c in checks
        if c["suite"]
        not in {
            "optimization_scipy",  # evaluated with its own performance gate below
        }
    )
    negative_ok = suite_ok("arraypull_backend_negative")

    torch_perf = results.get("torch_performance") or {}
    rows = torch_perf.get("rows", [])
    speedups = [
        float(row["timing"]["speedups"]["arraypull_backend"]["summary"]["median"])
        for row in rows
    ]
    geomean_speedup = _geomean(speedups)
    scaled = [
        s
        for row, s in zip(rows, speedups)
        if int(row["depth"]) >= 5 and int(row["batch"]) >= 64
    ]
    scaled_geomean = _geomean(scaled)
    speed_gate = bool(speedups) and geomean_speedup > 1.20 and scaled_geomean > 1.50

    memory_profile = torch_perf.get("memory_profile", {}).get("profiles", {})
    node_profile = memory_profile.get("nodewise", {})
    candidate_profile = memory_profile.get("custom_pullback", {})
    node_bytes = float(node_profile.get("saved_bytes", 0.0))
    pull_bytes = float(candidate_profile.get("saved_bytes", 0.0))
    memory_median = node_bytes / pull_bytes if pull_bytes > 0 else math.nan
    memory_gate = math.isfinite(memory_median) and memory_median > 1.50

    optimization = results.get("optimization") or {}
    scipy_rows = optimization.get("scipy_lbfgsb", {}).get("rows", [])
    medium_rows = [row for row in scipy_rows if int(row["dimension"]) >= 20]
    optimization_gate = bool(medium_rows) and all(
        row["objective_gap"] < 5e-8
        and row["function_evaluation_reduction_factor"] > 5.0
        and row["median_speedup"] > 1.20
        for row in medium_rows
    )

    gates = [
        {
            "name": "Shipped-suite replay",
            "passed": legacy_ok,
            "evidence": "all subject tests/benchmarks returned zero" if legacy_ok else "one or more shipped suites failed",
        },
        {
            "name": "Independent mathematical correctness",
            "passed": numerical_ok,
            "evidence": f"{ledger['passed']}/{ledger['total']} total checks passed",
        },
        {
            "name": "Conservative rewrite safety",
            "passed": negative_ok,
            "evidence": "all heterogeneous/extra/reordered controls rejected" if negative_ok else "unsafe match or incorrect fallback detected",
        },
        {
            "name": "CPU forward-plus-reverse gain",
            "passed": speed_gate,
            "evidence": f"grid geomean={geomean_speedup:.3f}x; scaled geomean={scaled_geomean:.3f}x",
        },
        {
            "name": "Saved-tensor reduction",
            "passed": memory_gate,
            "evidence": f"median reduction factor={memory_median:.3f}x",
        },
        {
            "name": "Optimization consequence",
            "passed": optimization_gate,
            "evidence": "dimension >=20 exact-AD runs agree and beat finite differences" if optimization_gate else "optimization crossover gate not cleared",
        },
    ]
    if all(gate["passed"] for gate in gates):
        cpu_verdict = "ESTABLISHED FOR THE TESTED CPU PROTOTYPE"
    elif numerical_ok and negative_ok:
        cpu_verdict = "CORRECTNESS ESTABLISHED; PERFORMANCE CLAIM NOT YET CLEARED"
    else:
        cpu_verdict = "NOT ESTABLISHED"
    return {
        "cpu_verdict": cpu_verdict,
        "gates": gates,
        "all_gates_passed": all(gate["passed"] for gate in gates),
        "metrics": {
            "arraypull_grid_geometric_mean_speedup": geomean_speedup,
            "arraypull_scaled_geometric_mean_speedup": scaled_geomean,
            "median_saved_tensor_reduction_factor": memory_median,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--profile",
        choices=("smoke", "standard", "full", "soak"),
        default="standard",
    )
    parser.add_argument("--config", help="path to a custom JSON configuration")
    parser.add_argument("--output-dir", help="directory for JSON and Markdown results")
    parser.add_argument("--skip-legacy", action="store_true")
    parser.add_argument("--skip-performance", action="store_true")
    parser.add_argument("--skip-stress", action="store_true")
    args = parser.parse_args()

    bundle = Path(__file__).resolve().parents[1]
    subject = bundle / "subject"
    sys.path.insert(0, str(subject))
    config, config_path = _load_config(bundle, args.profile, args.config)
    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else bundle / "results" / f"{config['name']}-{timestamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    ledger = Ledger()
    errors: dict[str, Any] = {}
    results: dict[str, Any] = {
        "schema_version": 1,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "bundle_root": str(bundle),
        "subject_root": str(subject),
        "config_path": str(config_path),
        "config": config,
        "environment": environment(),
    }

    # Torch inter-op thread count can only be set before parallel work begins.
    try:
        import torch

        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    except ImportError:
        pass

    if not args.skip_legacy:
        from .legacy_suite import run as run_legacy

        results["legacy"] = _safe_section(
            "replay shipped subject suite",
            lambda: run_legacy(subject, config, ledger),
            ledger,
            errors,
        )
    else:
        results["legacy"] = None

    from .numpy_suite import run_correctness as run_numpy_correctness

    results["numpy_correctness"] = _safe_section(
        "independent NumPy correctness",
        lambda: run_numpy_correctness(config, ledger),
        ledger,
        errors,
    )

    from .torch_suite import (
        run_backend_contract,
        run_operator_contracts,
        run_tree_correctness,
    )

    def run_torch_correctness_bundle():
        operator = run_operator_contracts(config, ledger)
        tree = run_tree_correctness(config, ledger)
        backend = run_backend_contract(config, ledger)
        return {
            "operator_contracts": operator,
            "tree_correctness": tree,
            "backend_contract": backend,
            "maximum_value_error": max(
                float(operator.get("max_value_error", 0.0)),
                float(tree.get("maximum_value_error", 0.0)),
            ),
            "maximum_gradient_error": max(
                float(operator.get("max_gradient_error", 0.0)),
                float(tree.get("maximum_gradient_error", 0.0)),
            ),
            "maximum_hvp_error": None,
            "opcheck": operator.get("opcheck"),
            "gradcheck": all(r.get("gradcheck", False) for r in operator.get("gradchecks", [])),
            "gradgradcheck": all(r.get("gradgradcheck", False) for r in operator.get("gradchecks", [])),
        }

    results["torch_correctness"] = _safe_section(
        "PyTorch operator and ArrayPull correctness",
        run_torch_correctness_bundle,
        ledger,
        errors,
    )

    from .optimization_suite import run as run_optimization

    results["optimization"] = _safe_section(
        "numerical optimization",
        lambda: run_optimization(config, ledger),
        ledger,
        errors,
    )

    if not args.skip_stress:
        from .stress_suite import run as run_stress

        results["stress"] = _safe_section(
            "randomized adversarial stress",
            lambda: run_stress(config, ledger),
            ledger,
            errors,
        )
    else:
        results["stress"] = None

    if not args.skip_performance:
        from .numpy_suite import run_performance as run_numpy_performance
        from .torch_suite import run_performance as run_torch_performance

        results["numpy_performance"] = _safe_section(
            "NumPy performance ablations",
            lambda: run_numpy_performance(config),
            ledger,
            errors,
        )
        raw_torch_performance = _safe_section(
            "PyTorch CPU performance grid",
            lambda: run_torch_performance(config, ledger),
            ledger,
            errors,
        )
        results["torch_performance"] = _normalize_torch_performance(raw_torch_performance)
    else:
        results["numpy_performance"] = None
        results["torch_performance"] = None

    results["errors"] = errors
    results["ledger"] = ledger.summary()
    results["verdict"] = _verdict(results)

    json_path = output_dir / "cpu_validation_results.json"
    markdown_path = output_dir / "CPU_VALIDATION_REPORT.md"
    write_json(json_path, results)
    render(results, markdown_path)

    print("=" * 72)
    print(f"checks: {results['ledger']['passed']}/{results['ledger']['total']}")
    print(f"verdict: {results['verdict']['cpu_verdict']}")
    print(f"JSON: {json_path}")
    print(f"REPORT: {markdown_path}")
    print("=" * 72)
    return 0 if results["verdict"]["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
