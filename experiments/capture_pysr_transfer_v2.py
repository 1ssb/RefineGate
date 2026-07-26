#!/usr/bin/env python3
"""Capture passive PySR population snapshots for frozen transfer tasks."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import sympy as sp
from pysr import PySRRegressor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from refinegate.pysr_snapshots import (  # noqa: E402
    PopulationSnapshotLoggerSpec,
    read_population_snapshots,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker-task")
    parser.add_argument("--worker-seed", type=int)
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
        raise ValueError("transfer capture config must be frozen schema v1")
    return config


def task_by_id(config: dict[str, object], task_id: str) -> dict[str, object]:
    for task in config["tasks"]:
        if task["id"] == task_id:
            return dict(task)
    raise KeyError(task_id)


def make_dataset(
    task: dict[str, object],
    *,
    seed: int,
    fit_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    low, high = (float(value) for value in task["fit_range"])
    x = np.sort(rng.uniform(low, high, fit_samples))
    symbol = sp.Symbol("x0")
    expression = sp.sympify(
        task["target"],
        locals={"x0": symbol, "sin": sp.sin, "exp": sp.exp, "log": sp.log},
    )
    function = sp.lambdify((symbol,), expression, "numpy")
    y = np.asarray(function(x), dtype=np.float64)
    return x[:, None], np.reshape(y, x.shape)


def run_worker(
    config_path: Path,
    output: Path,
    *,
    task_id: str,
    seed: int,
    result_path: Path,
) -> None:
    config = load_config(config_path)
    task = task_by_id(config, task_id)
    X, y = make_dataset(
        task,
        seed=seed,
        fit_samples=int(config["fit_samples"]),
    )
    snapshot_name = f"snapshots-{task_id}-seed-{seed}.jsonl"
    snapshot_path = output / snapshot_name
    logger = PopulationSnapshotLoggerSpec(snapshot_path, overwrite=True)
    pysr = dict(config["pysr"])
    estimator = PySRRegressor(
        **pysr,
        random_state=seed,
        deterministic=True,
        parallelism="serial",
        progress=False,
        verbosity=0,
        output_directory=str(output / "pysr"),
        run_id=f"{task_id}-seed-{seed}",
        temp_equation_file=False,
        delete_tempfiles=False,
        logger_spec=logger,
    )
    estimator.fit(X, y, variable_names=["x0"])
    snapshots = read_population_snapshots(snapshot_path)
    hall_of_fame = [
        {
            "complexity": int(row["complexity"]),
            "loss": float(row["loss"]),
            "equation": str(row["equation"]),
        }
        for _, row in estimator.equations_.iterrows()
    ]
    payload = {
        "schema_version": 1,
        "task": task,
        "seed": seed,
        "snapshot_path": snapshot_name,
        "snapshot_sha256": sha256_file(snapshot_path),
        "snapshot_record_count": len(snapshots),
        "snapshot_steps": sorted({item.snapshot_step for item in snapshots}),
        "unique_expression_count": len({item.expression for item in snapshots}),
        "hall_of_fame": hall_of_fame,
    }
    result_path.write_text(
        json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def run_fresh_worker(
    config_path: Path,
    output: Path,
    task_id: str,
    seed: int,
) -> dict[str, object]:
    result_path = output / f"run-{task_id}-seed-{seed}.json"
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
        "--worker-result",
        str(result_path),
    )
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"capture worker failed for {task_id}/{seed}:\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    return json.loads(result_path.read_text(encoding="utf-8"))


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.worker_task is not None:
        if args.worker_seed is None or args.worker_result is None:
            raise ValueError("worker mode requires seed and result path")
        run_worker(
            config_path,
            output,
            task_id=args.worker_task,
            seed=args.worker_seed,
            result_path=args.worker_result.resolve(),
        )
        return 0

    config = load_config(config_path)
    runs = []
    for task in config["tasks"]:
        for seed in config["seeds"]:
            print(f"[pysr-capture] {task['id']} seed={seed}", flush=True)
            runs.append(
                run_fresh_worker(config_path, output, str(task["id"]), int(seed))
            )
    manifest = {
        "schema_version": 1,
        "study_id": config["study_id"],
        "result_bearing": False,
        "capture_mode": "population_snapshots",
        "config_sha256": sha256_file(config_path),
        "run_count": len(runs),
        "runs": runs,
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    artifact_names = ["manifest.json"] + [
        str(run["snapshot_path"]) for run in runs
    ]
    with (output / "SHA256SUMS").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(
            "".join(
                f"{sha256_file(output / name)}  {name}\n" for name in artifact_names
            )
        )
    print(json.dumps(manifest, allow_nan=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())