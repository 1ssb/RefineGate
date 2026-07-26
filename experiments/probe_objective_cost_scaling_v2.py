#!/usr/bin/env python3
"""Decompose in-search objective cost into compilation and per-evaluation terms.

The confirmatory study measured a 1.92x median wall-clock ratio for the
Gauss-Newton objective against native PySR. That ratio mixes a one-time Julia
compilation charge with the recurring per-evaluation scoring cost. Only the
recurring term determines whether an equal-wall-clock comparison can be won by
making candidate scoring cheaper.

This probe runs the same task and seed at several host-evaluation budgets and
fits ``seconds = intercept + slope * evaluations`` per arm by ordinary least
squares. It is a measurement utility, not a result-bearing study.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "experiments" / "run_pysr_objective_pilot_v2.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-config",
        type=Path,
        default=ROOT / "configs" / "refinegate_v2" / "pysr_objective_confirmatory.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task-id", default="quadratic_1d")
    parser.add_argument("--seed", type=int, default=808)
    parser.add_argument(
        "--evaluations",
        type=int,
        nargs="+",
        default=[512, 1024, 2048],
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        default=["raw_noopt", "gn_noopt", "native_default"],
    )
    return parser.parse_args()


def run_single(
    base_config: dict[str, object],
    output: Path,
    *,
    task_id: str,
    seed: int,
    arm: str,
    evaluations: int,
) -> tuple[float, float]:
    """Execute one fresh-process search and return its wall-clock seconds."""

    config = json.loads(json.dumps(base_config))
    pysr = dict(config["pysr"])
    pysr["max_evals"] = int(evaluations)
    config["pysr"] = pysr

    with tempfile.TemporaryDirectory() as scratch:
        config_path = Path(scratch) / "probe_config.json"
        config_path.write_text(
            json.dumps(config, allow_nan=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        result_path = output / f"probe-{task_id}-{seed}-{arm}-{evaluations}.json"
        command = [
            sys.executable,
            str(RUNNER),
            "--config",
            str(config_path),
            "--output",
            str(output),
            "--worker-task",
            task_id,
            "--worker-seed",
            str(seed),
            "--worker-arm",
            arm,
            "--worker-result",
            str(result_path),
        ]
        started = time.perf_counter()
        completed = subprocess.run(command, capture_output=True, text=True)
        total_seconds = time.perf_counter() - started
        if completed.returncode != 0:
            detail = completed.stderr[-2000:]
            raise RuntimeError(
                f"probe failed arm={arm} evals={evaluations}: {detail}"
            )
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        return float(payload["search_seconds"]), total_seconds


def main() -> int:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    base_config = json.loads(args.base_config.read_text(encoding="utf-8"))

    observations: list[dict[str, object]] = []
    for arm in args.arms:
        for evaluations in args.evaluations:
            search_seconds, process_seconds = run_single(
                base_config,
                args.output,
                task_id=args.task_id,
                seed=args.seed,
                arm=arm,
                evaluations=evaluations,
            )
            observations.append(
                {
                    "arm": arm,
                    "evaluations": int(evaluations),
                    "search_seconds": search_seconds,
                    "process_seconds": process_seconds,
                }
            )
            print(
                f"{arm:>16} evals={evaluations:>5} "
                f"search={search_seconds:7.2f}s process={process_seconds:7.2f}s",
                flush=True,
            )

    fits: dict[str, dict[str, float]] = {}
    for arm in args.arms:
        rows = [row for row in observations if row["arm"] == arm]
        evaluations = np.array([row["evaluations"] for row in rows], dtype=float)
        seconds = np.array([row["search_seconds"] for row in rows], dtype=float)
        design = np.column_stack([np.ones_like(evaluations), evaluations])
        coefficients, *_ = np.linalg.lstsq(design, seconds, rcond=None)
        intercept, slope = float(coefficients[0]), float(coefficients[1])
        fits[arm] = {
            "fixed_seconds": intercept,
            "seconds_per_evaluation": slope,
            "milliseconds_per_evaluation": slope * 1000.0,
        }

    baseline = fits.get("raw_noopt", {}).get("seconds_per_evaluation")
    for fit in fits.values():
        if baseline:
            fit["per_evaluation_ratio_vs_raw"] = (
                fit["seconds_per_evaluation"] / baseline
            )

    payload = {
        "schema_version": 1,
        "study_id": "refinegate_objective_cost_scaling_probe_v2",
        "result_bearing": False,
        "task_id": args.task_id,
        "seed": args.seed,
        "observations": observations,
        "cost_model": fits,
    }
    report = args.output / "cost_scaling.json"
    report.write_text(
        json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print("\n=== COST MODEL (seconds = fixed + per_eval * evaluations) ===")
    for arm, fit in fits.items():
        ratio = fit.get("per_evaluation_ratio_vs_raw")
        ratio_text = f"  ratio_vs_raw={ratio:.2f}x" if ratio else ""
        print(
            f"{arm:>16}  fixed={fit['fixed_seconds']:6.2f}s  "
            f"per_eval={fit['milliseconds_per_evaluation']:6.3f}ms{ratio_text}"
        )
    print(f"\nwrote {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
