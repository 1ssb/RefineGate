#!/usr/bin/env python3
"""Budget-scaling study for the in-search Gauss-Newton objective.

The confirmatory study compared arms at one equal host-evaluation budget. Two
threats to that comparison remain:

1. ``native_default`` shows an approximately flat wall-clock cost in the
   evaluation budget, which is consistent with PySR charging the constant
   optimizer's internal evaluations against ``max_evals``. If so, the baseline
   performs less structural search at a nominally equal budget.
2. The Gauss-Newton objective costs about 2.8x more per evaluation, so an equal
   wall-clock budget grants the baselines materially more evaluations.

This study sweeps the evaluation budget for every arm and reports recovery and
solution quality against both evaluations and measured wall-clock time. It is
diagnostic: it is designed to be able to overturn the confirmatory conclusion.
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
    parser.add_argument("--seeds", type=int, nargs="+", default=[808, 919, 1030, 1141])
    parser.add_argument(
        "--treatment-budget",
        type=int,
        default=2048,
        help="evaluation budget held fixed for the gn_noopt arm",
    )
    parser.add_argument(
        "--baseline-budgets",
        type=int,
        nargs="+",
        default=[2048, 8192, 32768],
        help="evaluation budgets swept for the baseline arms",
    )
    return parser.parse_args()


def run_job(
    base_config: dict[str, object],
    output: Path,
    *,
    task_id: str,
    seed: int,
    arm: str,
    budget: int,
) -> dict[str, object]:
    """Run one fresh-process search, reusing a completed artifact when present."""

    result_path = output / f"run-{task_id}-seed-{seed}-{arm}-b{budget}.json"
    if result_path.exists():
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        payload["evaluation_budget"] = int(budget)
        payload["reused"] = True
        return payload

    config = json.loads(json.dumps(base_config))
    pysr = dict(config["pysr"])
    pysr["max_evals"] = int(budget)
    config["pysr"] = pysr

    with tempfile.TemporaryDirectory() as scratch:
        config_path = Path(scratch) / "budget_config.json"
        config_path.write_text(
            json.dumps(config, allow_nan=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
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
        # Host searches occasionally fail transiently under process contention.
        # Retry once, then report the failure instead of losing the whole batch.
        last_error = ""
        for _ in range(2):
            completed = subprocess.run(command, capture_output=True, text=True)
            if completed.returncode == 0 and result_path.exists():
                break
            last_error = completed.stderr[-1500:]
        else:
            return {
                "task_id": task_id,
                "seed": seed,
                "arm": arm,
                "evaluation_budget": int(budget),
                "failed": True,
                "error": last_error,
            }

    payload = json.loads(result_path.read_text(encoding="utf-8"))
    payload["evaluation_budget"] = int(budget)
    payload["reused"] = False
    return payload


def summarize(rows: list[dict[str, object]]) -> dict[str, float]:
    usable = [row for row in rows if not row.get("failed")]
    recovered = [bool(row["recovered"]) for row in usable]
    seconds = [float(row["search_seconds"]) for row in usable]
    quality = [
        float(row["best_oracle_selection_mse"])
        for row in usable
        if row.get("best_oracle_selection_mse") is not None
    ]
    return {
        "run_count": len(usable),
        "failed_count": len(rows) - len(usable),
        "recovery_rate": float(np.mean(recovered)) if recovered else 0.0,
        "median_search_seconds": float(np.median(seconds)) if seconds else 0.0,
        "median_oracle_selection_mse": float(np.median(quality)) if quality else None,
    }


def main() -> int:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    base_config = json.loads(args.base_config.read_text(encoding="utf-8"))
    tasks = [task["id"] for task in base_config["tasks"]]

    plan: list[tuple[str, int]] = [("gn_noopt", args.treatment_budget)]
    for budget in args.baseline_budgets:
        plan.append(("raw_noopt", budget))
        plan.append(("native_default", budget))

    rows: list[dict[str, object]] = []
    started = time.perf_counter()
    total = len(tasks) * len(args.seeds) * len(plan)
    done = 0
    for task_id in tasks:
        for seed in args.seeds:
            for arm, budget in plan:
                payload = run_job(
                    base_config,
                    args.output,
                    task_id=task_id,
                    seed=seed,
                    arm=arm,
                    budget=budget,
                )
                rows.append(payload)
                done += 1
                elapsed = time.perf_counter() - started
                if payload.get("failed"):
                    print(
                        f"[{done:>3}/{total}] {task_id:>26} seed={seed} "
                        f"{arm:>14} b={budget:<6} FAILED ({elapsed / 60:.1f}m)",
                        flush=True,
                    )
                    continue
                print(
                    f"[{done:>3}/{total}] {task_id:>26} seed={seed} "
                    f"{arm:>14} b={budget:<6} "
                    f"rec={int(bool(payload['recovered']))} "
                    f"s={float(payload['search_seconds']):6.1f} "
                    f"({elapsed / 60:.1f}m)",
                    flush=True,
                )

    cells: dict[str, dict[str, object]] = {}
    for arm, budget in plan:
        key = f"{arm}@{budget}"
        subset = [
            row
            for row in rows
            if row["arm"] == arm and int(row["evaluation_budget"]) == budget
        ]
        cells[key] = {"arm": arm, "budget": budget, **summarize(subset)}

    treatment_key = f"gn_noopt@{args.treatment_budget}"
    treatment = cells[treatment_key]
    equal_time: list[dict[str, object]] = []
    for key, cell in cells.items():
        if key == treatment_key:
            continue
        equal_time.append(
            {
                "baseline": key,
                "baseline_recovery": cell["recovery_rate"],
                "treatment_recovery": treatment["recovery_rate"],
                "recovery_gain": treatment["recovery_rate"] - cell["recovery_rate"],
                "baseline_median_seconds": cell["median_search_seconds"],
                "treatment_median_seconds": treatment["median_search_seconds"],
                "time_ratio_treatment_over_baseline": (
                    treatment["median_search_seconds"]
                    / max(cell["median_search_seconds"], 1e-12)
                ),
            }
        )

    payload = {
        "schema_version": 1,
        "study_id": "refinegate_pysr_budget_scaling_v2",
        "result_bearing": True,
        "diagnostic": True,
        "treatment_budget": args.treatment_budget,
        "baseline_budgets": args.baseline_budgets,
        "seeds": args.seeds,
        "tasks": tasks,
        "cells": cells,
        "equal_time_comparisons": equal_time,
        "runs": rows,
    }
    report = args.output / "budget_scaling.json"
    report.write_text(
        json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print("\n=== BUDGET SCALING ===")
    for key, cell in cells.items():
        mse = cell["median_oracle_selection_mse"]
        mse_text = f"{mse:.4g}" if mse is not None else "n/a"
        print(
            f"{key:>26}  recovery={cell['recovery_rate']:.3f}  "
            f"median_mse={mse_text:>10}  median_s={cell['median_search_seconds']:6.1f}"
        )
    print(f"\nwrote {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
