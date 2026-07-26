#!/usr/bin/env python3
"""Run the frozen untouched-seed MetaRefine CPU confirmation study."""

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

from refinegate.decision_study import TaskEvidence, build_task_evidence  # noqa: E402
from refinegate.meta_study import MetaStudyReport, run_meta_study  # noqa: E402
from refinegate.surrogate import (  # noqa: E402
    examples_from_tasks,
    fit_post_refinement_surrogate,
    leave_task_out_residual_scales,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the frozen MetaRefine confirmation protocol."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "refinegate_v2" / "confirmatory.json",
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
        raise ValueError("unsupported confirmatory configuration")
    if payload.get("frozen") is not True:
        raise ValueError("confirmatory configuration must be frozen")
    if not isinstance(payload.get("gate"), dict):
        raise ValueError("confirmatory configuration requires a gate")
    return payload


def build_tasks(
    config: dict[str, object],
    *,
    split: str,
) -> tuple[TaskEvidence, ...]:
    families = [str(value) for value in config["families"]]
    if split == "training":
        seed_bases = [int(value) for value in config["training_seed_bases"]]
        population_offset = 0
    elif split == "calibration":
        seed_bases = [int(config["calibration_seed_base"])]
        population_offset = 100000
    elif split == "test":
        base = int(config["test_seed_base"])
        replicates = int(config["test_replicates_per_family"])
        seed_bases = [base + 1000 * replicate for replicate in range(replicates)]
        population_offset = 200000
    else:
        raise ValueError(f"unknown split: {split}")

    tasks = []
    total = len(seed_bases) * len(families)
    for replicate, seed_base in enumerate(seed_bases):
        for family_index, family in enumerate(families):
            ordinal = replicate * len(families) + family_index
            print(
                f"[meta-refine] {split} {ordinal + 1}/{total} {family}",
                flush=True,
            )
            tasks.append(
                build_task_evidence(
                    family,
                    task_seed=seed_base + family_index,
                    population_seed=(
                        int(config["population_seed_base"])
                        + population_offset
                        + ordinal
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
    splits: tuple[tuple[str, tuple[TaskEvidence, ...]], ...],
) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for split, tasks in splits:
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


def apply_gate(
    report: MetaStudyReport,
    gate: dict[str, object],
) -> dict[str, object]:
    comparisons = {
        str(comparison["baseline"]): comparison
        for comparison in report.paired_comparisons
    }
    surrogate_random = comparisons["surrogate_random_refinement"]
    proxy_random = comparisons["proxy_random_refinement"]
    meta = next(
        item for item in report.strategy_reports if item.strategy == "meta_refine"
    )
    work_reduction = 1.0 / meta.refinement_fraction
    family_differences = [
        float(item["paired_recall_difference"]) for item in report.family_reports
    ]
    checks = {
        "recall_gain_vs_surrogate_random": {
            "observed": surrogate_random["recall_difference"],
            "threshold": gate["minimum_recall_gain_vs_surrogate_random"],
            "passed": float(surrogate_random["recall_difference"])
            >= float(gate["minimum_recall_gain_vs_surrogate_random"]),
        },
        "recall_gain_vs_proxy_random": {
            "observed": proxy_random["recall_difference"],
            "threshold": gate["minimum_recall_gain_vs_proxy_random"],
            "passed": float(proxy_random["recall_difference"])
            >= float(gate["minimum_recall_gain_vs_proxy_random"]),
        },
        "recall_ci_vs_surrogate_random": {
            "observed_lower": surrogate_random["recall_difference_95_ci"][0],
            "threshold": 0.0,
            "passed": float(surrogate_random["recall_difference_95_ci"][0]) > 0.0,
        },
        "recall_ci_vs_proxy_random": {
            "observed_lower": proxy_random["recall_difference_95_ci"][0],
            "threshold": 0.0,
            "passed": float(proxy_random["recall_difference_95_ci"][0]) > 0.0,
        },
        "regret_ci_vs_surrogate_random": {
            "observed_lower": surrogate_random["log_regret_reduction_95_ci"][0],
            "threshold": 0.0,
            "passed": float(surrogate_random["log_regret_reduction_95_ci"][0]) > 0.0,
        },
        "full_refinement_work_reduction": {
            "observed": work_reduction,
            "threshold": gate["minimum_full_refinement_work_reduction"],
            "passed": work_reduction
            >= float(gate["minimum_full_refinement_work_reduction"]),
        },
        "nonnegative_families": {
            "observed": sum(value >= 0.0 for value in family_differences),
            "threshold": gate["minimum_nonnegative_family_count"],
            "passed": sum(value >= 0.0 for value in family_differences)
            >= int(gate["minimum_nonnegative_family_count"]),
        },
        "worst_family_regression": {
            "observed": min(family_differences),
            "threshold": gate["maximum_allowed_family_recall_regression"],
            "passed": min(family_differences)
            >= float(gate["maximum_allowed_family_recall_regression"]),
        },
        "population_coverage": {
            "observed": report.test_population_coverage,
            "threshold": gate["minimum_population_coverage"],
            "passed": report.test_population_coverage
            >= float(gate["minimum_population_coverage"]),
        },
    }
    passed = all(bool(check["passed"]) for check in checks.values())
    return {
        "schema_version": 1,
        "decision": "CONTINUE_TO_MATURE_HOST" if passed else "STOP_AFTER_CPU",
        "gate_passed": passed,
        "checks": checks,
    }


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = load_config(config_path)
    shutil.copyfile(config_path, output / "resolved_config.json")

    training = build_tasks(config, split="training")
    calibration = build_tasks(config, split="calibration")
    test = build_tasks(config, split="test")
    report = run_meta_study(
        training,
        calibration,
        test,
        budget_fraction=float(config["budget_fraction"]),
        tournament_count=int(config["tournament_count"]),
        tournament_size=int(config["tournament_size"]),
        keep_count=int(config["keep_count"]),
        ridge=float(config["ridge"]),
        surrogate_target_mode=str(config.get("surrogate_target_mode", "absolute")),
        uncertainty_quantile=float(config["uncertainty_quantile"]),
        optimism_beta=float(config["optimism_beta"]),
        conformal_alpha=float(config["conformal_alpha"]),
        bootstrap_resamples=int(config["bootstrap_resamples"]),
        seed=int(config["study_seed"]),
    )
    (output / "report.json").write_text(
        json.dumps(report.to_dict(), allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    decision = apply_gate(report, dict(config["gate"]))
    (output / "decision.json").write_text(
        json.dumps(decision, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_candidate_evidence(
        output / "candidates.jsonl",
        (("training", training), ("calibration", calibration), ("test", test)),
    )
    training_examples = examples_from_tasks(training)
    surrogate = fit_post_refinement_surrogate(
        training_examples,
        ridge=float(config["ridge"]),
        target_mode=str(config.get("surrogate_target_mode", "absolute")),
    )
    scales = leave_task_out_residual_scales(
        training_examples,
        ridge=float(config["ridge"]),
        quantile=float(config["uncertainty_quantile"]),
        target_mode=str(config.get("surrogate_target_mode", "absolute")),
    )
    surrogate_payload = {
        "schema_version": 1,
        "coefficients": surrogate.coefficients.tolist(),
        "feature_mean": surrogate.feature_mean.tolist(),
        "feature_scale": surrogate.feature_scale.tolist(),
        "ridge": surrogate.ridge,
        "epsilon": surrogate.epsilon,
        "target_mode": surrogate.target_mode,
        "model_residual_scales": scales,
    }
    (output / "surrogate.json").write_text(
        json.dumps(surrogate_payload, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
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
        "surrogate.json",
        "candidates.jsonl",
        "report.json",
        "decision.json",
    )
    with (output / "SHA256SUMS").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(
            "".join(
                f"{sha256_file(output / name)}  {name}\n"
                for name in artifact_names
            )
        )
    print(json.dumps(decision, indent=2, sort_keys=True))
    return 0 if decision["gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())