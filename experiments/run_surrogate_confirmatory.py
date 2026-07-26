#!/usr/bin/env python3
"""Run the frozen untouched-seed zero-fit surrogate confirmation."""

from __future__ import annotations

import argparse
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

from experiments.run_meta_refine_confirmatory import (  # noqa: E402
    build_tasks,
    load_config,
    sha256_file,
    write_candidate_evidence,
)
from refinegate.meta_study import (  # noqa: E402
    MetaStudyReport,
    TaskStrategyResult,
    paired_task_comparison,
    run_meta_study,
)
from refinegate.surrogate import (  # noqa: E402
    examples_from_tasks,
    fit_post_refinement_surrogate,
    leave_task_out_residual_scales,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the frozen zero-fit surrogate confirmation protocol."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=(
            ROOT / "configs" / "refinegate_v2" / "surrogate_confirmatory.json"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _strategy_results(
    report: MetaStudyReport,
    strategy: str,
) -> list[TaskStrategyResult]:
    return [result for result in report.task_results if result.strategy == strategy]


def apply_surrogate_gate(
    report: MetaStudyReport,
    gate: dict[str, object],
    *,
    treatment_strategy: str,
    bootstrap_resamples: int,
    seed: int,
) -> dict[str, object]:
    surrogate_results = _strategy_results(report, treatment_strategy)
    proxy_results = _strategy_results(report, "proxy")
    comparison = paired_task_comparison(
        surrogate_results,
        proxy_results,
        resamples=bootstrap_resamples,
        seed=seed,
    )
    surrogate_report = next(
        item for item in report.strategy_reports if item.strategy == treatment_strategy
    )
    proxy_by_task = {result.task_id: result for result in proxy_results}
    family_differences = []
    for family in sorted({result.family for result in surrogate_results}):
        family_surrogate = sorted(
            (result for result in surrogate_results if result.family == family),
            key=lambda result: result.task_id,
        )
        family_differences.append(
            (
                family,
                float(
                    np.mean(
                        [
                            result.mean_top_k_recall
                            - proxy_by_task[result.task_id].mean_top_k_recall
                            for result in family_surrogate
                        ]
                    )
                ),
            )
        )
    checks = {
        "recall_gain_vs_proxy": {
            "observed": comparison["recall_difference"],
            "threshold": gate["minimum_recall_gain_vs_proxy"],
            "passed": float(comparison["recall_difference"])
            >= float(gate["minimum_recall_gain_vs_proxy"]),
        },
        "recall_ci_vs_proxy": {
            "observed_lower": comparison["recall_difference_95_ci"][0],
            "threshold": 0.0,
            "passed": float(comparison["recall_difference_95_ci"][0]) > 0.0,
        },
        "log_regret_reduction": {
            "observed": comparison["log_regret_reduction"],
            "threshold": gate["minimum_log_regret_reduction"],
            "passed": float(comparison["log_regret_reduction"])
            >= float(gate["minimum_log_regret_reduction"]),
        },
        "log_regret_reduction_ci": {
            "observed_lower": comparison["log_regret_reduction_95_ci"][0],
            "threshold": 0.0,
            "passed": float(comparison["log_regret_reduction_95_ci"][0]) > 0.0,
        },
        "nonnegative_families": {
            "observed": sum(value >= 0.0 for _, value in family_differences),
            "threshold": gate["minimum_nonnegative_family_count"],
            "passed": sum(value >= 0.0 for _, value in family_differences)
            >= int(gate["minimum_nonnegative_family_count"]),
        },
        "worst_family_regression": {
            "observed": min(value for _, value in family_differences),
            "threshold": gate["maximum_allowed_family_recall_regression"],
            "passed": min(value for _, value in family_differences)
            >= float(gate["maximum_allowed_family_recall_regression"]),
        },
        "population_coverage": {
            "observed": report.test_population_coverage,
            "threshold": gate["minimum_population_coverage"],
            "passed": report.test_population_coverage
            >= float(gate["minimum_population_coverage"]),
        },
        "online_high_fidelity_fits": {
            "observed": surrogate_report.unique_refinement_count,
            "threshold": gate["maximum_online_high_fidelity_fits"],
            "passed": surrogate_report.unique_refinement_count
            <= int(gate["maximum_online_high_fidelity_fits"]),
        },
    }
    passed = all(bool(check["passed"]) for check in checks.values())
    return {
        "schema_version": 1,
        "decision": "CONTINUE_TO_PYSR_TRANSFER" if passed else "STOP_SURROGATE",
        "gate_passed": passed,
        "treatment_strategy": treatment_strategy,
        "primary_comparison": comparison,
        "family_recall_differences": [
            {"family": family, "recall_difference": value}
            for family, value in family_differences
        ],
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
    decision = apply_surrogate_gate(
        report,
        dict(config["gate"]),
        treatment_strategy=str(config.get("treatment_strategy", "surrogate")),
        bootstrap_resamples=int(config["bootstrap_resamples"]),
        seed=int(config["study_seed"]) + 100,
    )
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
    (output / "surrogate.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "coefficients": surrogate.coefficients.tolist(),
                "feature_mean": surrogate.feature_mean.tolist(),
                "feature_scale": surrogate.feature_scale.tolist(),
                "ridge": surrogate.ridge,
                "epsilon": surrogate.epsilon,
                "target_mode": surrogate.target_mode,
                "model_residual_scales": scales,
            },
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (output / "environment.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "python": sys.version,
                "platform": platform.platform(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "config_sha256": sha256_file(output / "resolved_config.json"),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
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