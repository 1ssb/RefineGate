#!/usr/bin/env python3
"""Run the frozen CPU falsification study for decision-aware refinement."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import scipy  # noqa: E402

from refinegate.decision_study import (  # noqa: E402
    TaskEvidence,
    build_task_evidence,
    run_study,
    write_study_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run decision-aware CPU calibration and tournament replay."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "refinegate_v2" / "smoke.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported v2 study configuration")
    if payload.get("frozen") is not True:
        raise ValueError("result-bearing v2 configurations must be frozen")
    families = payload.get("families")
    if not isinstance(families, list) or not families:
        raise ValueError("families must be a non-empty list")
    return payload


def build_split(
    config: dict[str, object],
    *,
    split: str,
) -> tuple[TaskEvidence, ...]:
    families = [str(value) for value in config["families"]]
    if split == "calibration":
        task_seed_base = int(config["calibration_seed_base"])
        population_offset = 0
    elif split == "test":
        task_seed_base = int(config["test_seed_base"])
        population_offset = 10000
    else:
        raise ValueError(f"unknown split: {split}")
    tasks = []
    for index, family in enumerate(families):
        print(
            f"[decision-aware] {split} {index + 1}/{len(families)} {family}",
            flush=True,
        )
        tasks.append(
            build_task_evidence(
                family,
                task_seed=task_seed_base + index,
                population_seed=(
                    int(config["population_seed_base"])
                    + population_offset
                    + index
                ),
                population_size=int(config["population_size"]),
                noise_fraction=float(config["noise_fraction"]),
                restarts=int(config["high_fidelity_restarts"]),
                max_nfev=int(config["high_fidelity_max_nfev"]),
            )
        )
    return tuple(tasks)


def write_candidate_evidence(
    path: Path,
    calibration: tuple[TaskEvidence, ...],
    test: tuple[TaskEvidence, ...],
) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for split, tasks in (("calibration", calibration), ("test", test)):
            for task in tasks:
                for evidence in task.candidates:
                    payload = {
                        "schema_version": 1,
                        "split": split,
                        "task_id": task.task.task_id,
                        "family": task.task.family,
                        "candidate_key": evidence.candidate.candidate_key,
                        "model_name": evidence.candidate.model_name,
                        "initial_parameters": (
                            evidence.candidate.initial_parameters.tolist()
                        ),
                        "raw_score": evidence.proxy.raw_score,
                        "proxy_score": evidence.proxy.proxy_score,
                        "proxy_parameters": evidence.proxy.proxy_parameters.tolist(),
                        "refined_score": evidence.refined.score,
                        "fit_loss": evidence.refined.fit_loss,
                        "fitted_parameters": (
                            evidence.refined.fitted_parameters.tolist()
                        ),
                        "refinement_seconds": evidence.refined.cost_seconds,
                    }
                    handle.write(
                        json.dumps(payload, allow_nan=False, sort_keys=True) + "\n"
                    )


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = load_config(config_path)
    shutil.copyfile(config_path, output / "resolved_config.json")

    calibration = build_split(config, split="calibration")
    test = build_split(config, split="test")
    report = run_study(
        calibration,
        test,
        alpha=float(config["alpha"]),
        tournament_count=int(config["tournament_count"]),
        tournament_size=int(config["tournament_size"]),
        keep_count=int(config["keep_count"]),
        max_new_refinements_per_event=int(
            config["max_new_refinements_per_event"]
        ),
        seed=int(config["study_seed"]),
    )
    write_study_report(output / "report.json", report)
    write_candidate_evidence(output / "candidates.jsonl", calibration, test)
    environment = {
        "schema_version": 1,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "config_sha256": sha256_file(output / "resolved_config.json"),
    }
    (output / "environment.json").write_text(
        json.dumps(environment, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    artifact_names = (
        "resolved_config.json",
        "environment.json",
        "candidates.jsonl",
        "report.json",
    )
    with (output / "SHA256SUMS").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(
            "".join(
                f"{sha256_file(output / name)}  {name}\n"
                for name in artifact_names
            )
        )
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())