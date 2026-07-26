#!/usr/bin/env python3
"""Run a frozen three-arm PySR in-search Gauss-Newton pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import sympy as sp
from pysr import PySRRegressor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from refinegate.expression_refinement import (  # noqa: E402
    evaluate_parameterized,
    expression_multistart_refine,
    parameterize_expression,
)

OBJECTIVE = ROOT / "refinegate" / "julia" / "gauss_newton_loss.jl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker-task")
    parser.add_argument("--worker-seed", type=int)
    parser.add_argument("--worker-arm")
    parser.add_argument("--worker-result", type=Path)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(path: Path) -> dict[str, object]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != 1 or config.get("frozen") is not True:
        raise ValueError("objective pilot config must be frozen schema v1")
    return config


def task_by_id(config: dict[str, object], task_id: str) -> dict[str, object]:
    for task in config["tasks"]:
        if task["id"] == task_id:
            return dict(task)
    raise KeyError(task_id)


def _target_function(task: dict[str, object]) -> object:
    symbol = sp.Symbol("x0")
    expression = sp.sympify(
        task["target"],
        locals={"x0": symbol, "sin": sp.sin, "exp": sp.exp, "log": sp.log},
    )
    return sp.lambdify((symbol,), expression, "numpy")


def make_splits(
    config: dict[str, object],
    task: dict[str, object],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    function = _target_function(task)
    splits = []
    for offset, range_name, count_name in (
        (0, "fit_range", "fit_samples"),
        (1_000_000, "selection_range", "selection_samples"),
        (2_000_000, "extrapolation_range", "extrapolation_samples"),
    ):
        rng = np.random.default_rng(seed + offset)
        low, high = (float(value) for value in task[range_name])
        x = np.sort(rng.uniform(low, high, int(config[count_name])))
        y = np.reshape(np.asarray(function(x), dtype=np.float64), x.shape)
        splits.extend((x[:, None], y))
    return tuple(splits)


def _mse(prediction: np.ndarray | None, target: np.ndarray) -> float:
    if prediction is None:
        return float("inf")
    return float(np.mean((prediction - target) ** 2))


def audit_hall_of_fame(
    estimator: PySRRegressor,
    config: dict[str, object],
    splits: tuple[np.ndarray, ...],
) -> list[dict[str, object]]:
    X_fit, y_fit, X_select, y_select, X_extra, y_extra = splits
    rows = []
    for index, equation in estimator.equations_.iterrows():
        source = str(equation["equation"])
        try:
            candidate = parameterize_expression(source, variable_names=("x0",))
            refined = expression_multistart_refine(
                candidate,
                X_fit,
                y_fit,
                X_select,
                y_select,
                restarts=int(config["oracle_restarts"]),
                max_nfev=int(config["oracle_max_nfev"]),
                parameter_bound=100.0,
            )
            extra_prediction = evaluate_parameterized(
                candidate,
                X_extra,
                refined.fitted_parameters,
            )
            extra_mse = _mse(extra_prediction, y_extra)
            finite_extra_mse = extra_mse if math.isfinite(extra_mse) else None
            recovered = bool(
                refined.succeeded
                and refined.score <= float(config["recovery_selection_mse"])
                and finite_extra_mse is not None
                and finite_extra_mse
                <= float(config["recovery_extrapolation_mse"])
            )
            rows.append(
                {
                    "index": int(index),
                    "expression": source,
                    "complexity": int(equation["complexity"]),
                    "search_loss": float(equation["loss"]),
                    "oracle_fit_mse": refined.fit_loss,
                    "oracle_selection_mse": refined.score,
                    "oracle_extrapolation_mse": finite_extra_mse,
                    "oracle_parameters": refined.fitted_parameters.tolist(),
                    "verified_numerical_recovery": recovered,
                }
            )
        except (ArithmeticError, KeyError, NotImplementedError, ValueError) as error:
            rows.append(
                {
                    "index": int(index),
                    "expression": source,
                    "complexity": int(equation["complexity"]),
                    "search_loss": float(equation["loss"]),
                    "audit_error": repr(error),
                    "verified_numerical_recovery": False,
                }
            )
    return rows


def run_worker(
    config_path: Path,
    output: Path,
    *,
    task_id: str,
    seed: int,
    arm: str,
    result_path: Path,
) -> None:
    config = load_config(config_path)
    task = task_by_id(config, task_id)
    splits = make_splits(config, task, seed)
    X_fit, y_fit = splits[:2]
    arguments = {
        **dict(config["pysr"]),
        "random_state": seed,
        "deterministic": True,
        "parallelism": "serial",
        "progress": False,
        "verbosity": 0,
        "output_directory": str(output / "pysr"),
        "run_id": f"{task_id}-seed-{seed}-{arm}-{time.time_ns()}",
        "temp_equation_file": False,
        "delete_tempfiles": False,
    }
    if arm == "native_default":
        arguments["should_optimize_constants"] = True
    elif arm == "raw_noopt":
        arguments["should_optimize_constants"] = False
    elif arm == "gn_noopt":
        arguments["should_optimize_constants"] = False
        arguments["autodiff_backend"] = "Zygote"
        arguments["loss_function"] = OBJECTIVE.read_text(encoding="utf-8")
    else:
        raise ValueError(f"unknown arm: {arm}")
    estimator = PySRRegressor(**arguments)
    started = time.perf_counter()
    estimator.fit(X_fit, y_fit, variable_names=["x0"])
    search_seconds = time.perf_counter() - started
    audits = audit_hall_of_fame(estimator, config, splits)
    valid = [row for row in audits if "oracle_selection_mse" in row]
    best = min(valid, key=lambda row: row["oracle_selection_mse"]) if valid else None
    payload = {
        "schema_version": 1,
        "study_id": config["study_id"],
        "task_id": task_id,
        "family": task["family"],
        "seed": seed,
        "arm": arm,
        "search_seconds": search_seconds,
        "hall_of_fame_count": len(audits),
        "audited_count": len(valid),
        "recovered": any(row["verified_numerical_recovery"] for row in audits),
        "best_oracle_selection_mse": (
            best["oracle_selection_mse"] if best is not None else None
        ),
        "best_oracle_extrapolation_mse": (
            best["oracle_extrapolation_mse"] if best is not None else None
        ),
        "best_expression": best["expression"] if best is not None else None,
        "audits": audits,
    }
    result_path.write_text(
        json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def run_fresh_worker(
    config_path: Path,
    output: Path,
    *,
    task_id: str,
    seed: int,
    arm: str,
) -> dict[str, object]:
    result_path = output / f"run-{task_id}-seed-{seed}-{arm}.json"
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))
    command = (
        sys.executable,
        str(Path(__file__).resolve()),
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
    )
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"worker failed for {task_id}/{seed}/{arm}:\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    return json.loads(result_path.read_text(encoding="utf-8"))


def randomized_arm_order(
    study_id: str,
    task_id: str,
    seed: int,
    arms: list[str],
) -> list[str]:
    digest = hashlib.sha256(f"{study_id}:{task_id}:{seed}".encode()).digest()
    order = list(arms)
    random.Random(int.from_bytes(digest[:8], "big")).shuffle(order)
    return order


def aggregate(
    config: dict[str, object],
    runs: list[dict[str, object]],
) -> dict[str, object]:
    by_arm: dict[str, list[dict[str, object]]] = defaultdict(list)
    for run in runs:
        by_arm[str(run["arm"])].append(run)
    summaries = {}
    for arm, arm_runs in sorted(by_arm.items()):
        finite_losses = [
            float(run["best_oracle_selection_mse"])
            for run in arm_runs
            if run["best_oracle_selection_mse"] is not None
        ]
        summaries[arm] = {
            "run_count": len(arm_runs),
            "recovery_rate": float(np.mean([run["recovered"] for run in arm_runs])),
            "median_best_oracle_selection_mse": (
                float(np.median(finite_losses)) if finite_losses else None
            ),
            "median_search_seconds": float(
                np.median([run["search_seconds"] for run in arm_runs])
            ),
        }
    paired = []
    family_results = []
    by_problem = {
        (str(run["task_id"]), int(run["seed"]), str(run["arm"])): run
        for run in runs
    }
    resamples = int(config.get("bootstrap_resamples", 10_000))
    base_seed = int(config.get("study_seed", 20260726))
    for baseline_index, baseline in enumerate(("raw_noopt", "native_default")):
        quality_deltas = []
        recovery_deltas = []
        time_ratios = []
        task_ids = []
        for task in config["tasks"]:
            for seed in config["seeds"]:
                treatment = by_problem[(task["id"], int(seed), "gn_noopt")]
                control = by_problem[(task["id"], int(seed), baseline)]
                recovery_deltas.append(
                    float(treatment["recovered"]) - float(control["recovered"])
                )
                time_ratios.append(
                    float(treatment["search_seconds"])
                    / max(float(control["search_seconds"]), 1e-12)
                )
                task_ids.append(str(task["id"]))
                treatment_loss = treatment["best_oracle_selection_mse"]
                control_loss = control["best_oracle_selection_mse"]
                if treatment_loss is None or control_loss is None:
                    quality_deltas.append(float("nan"))
                    continue
                quality_deltas.append(
                    math.log10(float(control_loss) + 1e-16)
                    - math.log10(float(treatment_loss) + 1e-16)
                )
        recovery_array = np.asarray(recovery_deltas)
        quality_array = np.asarray(quality_deltas)
        finite_quality = np.isfinite(quality_array)
        rng = np.random.default_rng(base_seed + baseline_index)
        indices = rng.integers(
            0,
            len(recovery_array),
            size=(resamples, len(recovery_array)),
        )
        task_recovery = []
        task_quality = []
        for task_id in sorted(set(task_ids)):
            mask = np.asarray([value == task_id for value in task_ids])
            task_recovery.append(float(np.mean(recovery_array[mask])))
            task_quality.append(float(np.nanmean(quality_array[mask])))
        task_recovery_array = np.asarray(task_recovery)
        task_quality_array = np.asarray(task_quality)
        task_indices = rng.integers(
            0,
            len(task_recovery_array),
            size=(resamples, len(task_recovery_array)),
        )
        paired.append(
            {
                "treatment": "gn_noopt",
                "baseline": baseline,
                "paired_count": len(recovery_array),
                "recovery_gain": float(np.mean(recovery_array)),
                "recovery_gain_problem_bootstrap_95_ci": np.quantile(
                    recovery_array[indices].mean(axis=1),
                    (0.025, 0.975),
                ).tolist(),
                "recovery_gain_task_bootstrap_95_ci": np.quantile(
                    task_recovery_array[task_indices].mean(axis=1),
                    (0.025, 0.975),
                ).tolist(),
                "mean_log10_quality_gain": (
                    float(np.mean(quality_array[finite_quality]))
                    if np.any(finite_quality)
                    else None
                ),
                "median_log10_quality_gain": (
                    float(np.median(quality_array[finite_quality]))
                    if np.any(finite_quality)
                    else None
                ),
                "quality_gain_problem_bootstrap_95_ci": (
                    np.quantile(
                        quality_array[indices].mean(axis=1),
                        (0.025, 0.975),
                    ).tolist()
                    if np.all(finite_quality)
                    else None
                ),
                "quality_gain_task_bootstrap_95_ci": np.quantile(
                    task_quality_array[task_indices].mean(axis=1),
                    (0.025, 0.975),
                ).tolist(),
                "quality_win_rate": (
                    float(np.mean(quality_array[finite_quality] > 0))
                    if np.any(finite_quality)
                    else None
                ),
                "median_search_time_ratio": float(np.median(time_ratios)),
            }
        )
    for task in config["tasks"]:
        task_id = str(task["id"])
        task_runs = [run for run in runs if run["task_id"] == task_id]
        by_task_arm: dict[str, list[dict[str, object]]] = defaultdict(list)
        for run in task_runs:
            by_task_arm[str(run["arm"])].append(run)
        family_results.append(
            {
                "task_id": task_id,
                "family": task["family"],
                "arms": {
                    arm: {
                        "recovery_rate": float(
                            np.mean([run["recovered"] for run in arm_runs])
                        ),
                        "median_best_oracle_selection_mse": float(
                            np.median(
                                [
                                    run["best_oracle_selection_mse"]
                                    for run in arm_runs
                                    if run["best_oracle_selection_mse"] is not None
                                ]
                            )
                        ),
                    }
                    for arm, arm_runs in sorted(by_task_arm.items())
                },
            }
        )
    return {
        "arm_summaries": summaries,
        "paired_comparisons": paired,
        "family_results": family_results,
    }


def apply_gate(
    config: dict[str, object],
    aggregation: dict[str, object],
    run_count: int,
) -> dict[str, object]:
    gate = dict(config["gate"])
    expected_runs = len(config["tasks"]) * len(config["seeds"]) * len(config["arms"])
    comparisons = {
        item["baseline"]: item for item in aggregation["paired_comparisons"]
    }
    family_results = aggregation["family_results"]
    checks: dict[str, dict[str, object]] = {
        "completion": {
            "observed": run_count / expected_runs,
            "threshold": gate["minimum_completion_fraction"],
            "passed": run_count / expected_runs
            >= float(gate["minimum_completion_fraction"]),
        }
    }
    for baseline in ("raw_noopt", "native_default"):
        comparison = comparisons[baseline]
        positive_quality_families = sum(
            math.log10(
                float(item["arms"][baseline]["median_best_oracle_selection_mse"])
                + 1e-16
            )
            - math.log10(
                float(item["arms"]["gn_noopt"]["median_best_oracle_selection_mse"])
                + 1e-16
            )
            >= 0.0
            for item in family_results
        )
        checks[f"recovery_gain_vs_{baseline}"] = {
            "observed": comparison["recovery_gain"],
            "threshold": gate["minimum_recovery_gain"],
            "passed": float(comparison["recovery_gain"])
            >= float(gate["minimum_recovery_gain"]),
        }
        checks[f"recovery_ci_vs_{baseline}"] = {
            "observed_lower": comparison[
                "recovery_gain_problem_bootstrap_95_ci"
            ][0],
            "threshold": 0.0,
            "passed": float(
                comparison["recovery_gain_problem_bootstrap_95_ci"][0]
            )
            > 0.0,
        }
        checks[f"quality_ci_vs_{baseline}"] = {
            "observed_lower": comparison[
                "quality_gain_problem_bootstrap_95_ci"
            ][0],
            "threshold": 0.0,
            "passed": float(
                comparison["quality_gain_problem_bootstrap_95_ci"][0]
            )
            > 0.0,
        }
        checks[f"positive_quality_families_vs_{baseline}"] = {
            "observed": positive_quality_families,
            "threshold": gate["minimum_nonnegative_quality_families"],
            "passed": positive_quality_families
            >= int(gate["minimum_nonnegative_quality_families"]),
        }
        checks[f"runtime_ratio_vs_{baseline}"] = {
            "observed": comparison["median_search_time_ratio"],
            "threshold": gate["maximum_median_search_time_ratio"],
            "passed": float(comparison["median_search_time_ratio"])
            <= float(gate["maximum_median_search_time_ratio"]),
        }
    passed = all(bool(check["passed"]) for check in checks.values())
    return {
        "schema_version": 1,
        "decision": "CONTINUE_TO_EQUAL_TIME" if passed else "STOP_CONFIRMATORY",
        "gate_passed": passed,
        "checks": checks,
    }


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.worker_task is not None:
        if (
            args.worker_seed is None
            or args.worker_arm is None
            or args.worker_result is None
        ):
            raise ValueError("worker mode requires task, seed, arm, and result")
        run_worker(
            config_path,
            output,
            task_id=args.worker_task,
            seed=args.worker_seed,
            arm=args.worker_arm,
            result_path=args.worker_result.resolve(),
        )
        return 0

    config = load_config(config_path)
    runs = []
    for task in config["tasks"]:
        for seed in config["seeds"]:
            order = randomized_arm_order(
                str(config["study_id"]),
                str(task["id"]),
                int(seed),
                list(config["arms"]),
            )
            for arm in order:
                print(
                    f"[pysr-objective] {task['id']} seed={seed} arm={arm}",
                    flush=True,
                )
                runs.append(
                    run_fresh_worker(
                        config_path,
                        output,
                        task_id=str(task["id"]),
                        seed=int(seed),
                        arm=arm,
                    )
                )
    aggregation = aggregate(config, runs)
    report = {
        "schema_version": 1,
        "study_id": config["study_id"],
        "result_bearing": False,
        "config_sha256": sha256_file(config_path),
        "objective_sha256": sha256_file(OBJECTIVE),
        "run_count": len(runs),
        **aggregation,
        "runs": runs,
        "claims": [],
    }
    report_path = output / "report.json"
    report_path.write_text(
        json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    artifact_names = ["report.json"] + [
        f"run-{run['task_id']}-seed-{run['seed']}-{run['arm']}.json" for run in runs
    ]
    decision = None
    if "gate" in config:
        decision = apply_gate(config, aggregation, len(runs))
        (output / "decision.json").write_text(
            json.dumps(decision, allow_nan=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        artifact_names.insert(1, "decision.json")
    with (output / "SHA256SUMS").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(
            "".join(
                f"{sha256_file(output / name)}  {name}\n" for name in artifact_names
            )
        )
    print(
        json.dumps(
            decision if decision is not None else report,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if decision is None or decision["gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())