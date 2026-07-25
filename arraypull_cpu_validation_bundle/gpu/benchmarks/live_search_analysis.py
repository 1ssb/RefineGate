#!/usr/bin/env python
"""Paired analysis for the controlled generational live-search study."""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from gpu.common import robust_summary, write_json


def _mapping(value: DictConfig) -> dict[str, Any]:
    converted = OmegaConf.to_container(value, resolve=True)
    if not isinstance(converted, dict):
        raise TypeError("expected a mapping")
    return converted


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected an object in {path}")
    return value


def _bootstrap_mean_ci(
    values: Iterable[float],
    *,
    seed: int,
    resamples: int,
) -> dict[str, float | int]:
    data = np.asarray(list(values), dtype=np.float64)
    data = data[np.isfinite(data)]
    if not data.size:
        return {
            "low": math.nan,
            "mean": math.nan,
            "high": math.nan,
            "resamples": 0,
        }
    if data.size == 1:
        point = float(data[0])
        return {
            "low": point,
            "mean": point,
            "high": point,
            "resamples": 1,
        }
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, data.size, size=(int(resamples), data.size))
    samples = np.mean(data[indices], axis=1)
    return {
        "low": float(np.quantile(samples, 0.025)),
        "mean": float(np.mean(data)),
        "high": float(np.quantile(samples, 0.975)),
        "resamples": int(resamples),
    }


def _finite_pair(
    method: list[float],
    baseline: list[float],
) -> tuple[np.ndarray, np.ndarray]:
    left = np.asarray(method, dtype=np.float64)
    right = np.asarray(baseline, dtype=np.float64)
    finite = np.isfinite(left) & np.isfinite(right)
    return left[finite], right[finite]


def _paired_rows(
    records: list[dict[str, Any]],
) -> dict[tuple[str, int, float], dict[str, dict[str, Any]]]:
    paired: dict[
        tuple[str, int, float], dict[str, dict[str, Any]]
    ] = defaultdict(dict)
    for row in records:
        key = (
            str(row["equation"]),
            int(row["problem_seed"]),
            float(row["noise"]),
        )
        arm = str(row["arm"])
        if arm in paired[key]:
            raise ValueError(f"duplicate arm {arm!r} for paired key {key}")
        paired[key][arm] = row
    return paired


def _summary_value(
    row: dict[str, Any],
    budget: str,
    field: str,
    *,
    default: float = math.nan,
) -> float:
    value = row[f"{budget}_summary"].get(field, default)
    if value is None:
        return default
    return float(value)


def _timing_evidence_scope(
    raw: dict[str, Any],
    *,
    controlled_protocol_complete: bool,
) -> dict[str, Any]:
    """Describe what the accounted live-search clock did and did not measure."""

    compile_evidence = raw["compile"]
    search = raw["search"]
    return {
        "clock": "accounted_decision_path",
        "decision_path_accounted_time_to_equation_measured": bool(
            controlled_protocol_complete
        ),
        "literal_end_to_end_wall_time_to_equation_measured": False,
        "scorer_timing": {
            "physical_invocations_per_generation": int(
                search["scorer_timing_repeats"]
            ),
            "accounted_invocations_per_generation": 1,
            "accounted_statistic": (
                "median synchronized wall invocation plus staging"
            ),
        },
        "excluded_from_accounted_clock": [
            "lineage_audit",
            "heldout_evaluation",
            "extrapolation_evaluation",
            "high_precision_recovery_audit",
        ],
        "legacy_wall_budget_summary": {
            "is_literal_wall_time": False,
            "interpretation": (
                "checkpoint against the predeclared accounted decision-path "
                "budget"
            ),
        },
        "arraypull_cold": {
            "evidence_kind": (
                "counterfactual_single_compile_sample_on_warm_trajectories"
            ),
            "compile_measurement_sample_count": 1,
            "compile_charge_seconds": float(
                compile_evidence["arraypull_population_seconds"]
            ),
            "compile_charge_reapplied_per_trajectory": True,
            "repeated_cold_trajectory_runs_observed": False,
            "trajectory_runtime_state": "warm_compiled_runtime",
        },
        "hybrid_arraypull_xla": {
            "elite_size": int(search["hybrid_elite_size"]),
            "cache_contract_scope": "hybrid_specific_exact_48_elite_shape",
            "xla_elite_compile_shared_by_all_arms": False,
            "xla_elite_compile_included_in_accounted_clock": False,
            "xla_elite_one_step_compile_seconds_excluded": float(
                compile_evidence[
                    "xla_hybrid_elite_one_step_seconds_excluded"
                ]
            ),
            "xla_elite_full_compile_seconds_excluded": float(
                compile_evidence["xla_hybrid_elite_full_seconds_excluded"]
            ),
            "cache_contract": str(
                compile_evidence["elite_fitter_cache_contract"]
            ),
        },
    }


def _arm_comparison(
    pairs: dict[tuple[str, int, float], dict[str, dict[str, Any]]],
    *,
    arm: str,
    baseline: str,
    seed: int,
    resamples: int,
    gate: dict[str, Any],
) -> dict[str, Any]:
    usable = [
        rows
        for rows in pairs.values()
        if arm in rows and baseline in rows
    ]
    candidate_recovery_delta = [
        _summary_value(rows[arm], "candidate_budget", "recovered", default=0.0)
        - _summary_value(
            rows[baseline], "candidate_budget", "recovered", default=0.0
        )
        for rows in usable
    ]
    wall_recovery_delta = [
        _summary_value(rows[arm], "wall_budget", "recovered", default=0.0)
        - _summary_value(rows[baseline], "wall_budget", "recovered", default=0.0)
        for rows in usable
    ]
    arm_wall_recovery = [
        _summary_value(rows[arm], "wall_budget", "recovered", default=0.0)
        for rows in usable
    ]
    base_wall_recovery = [
        _summary_value(
            rows[baseline], "wall_budget", "recovered", default=0.0
        )
        for rows in usable
    ]

    refinement_reductions = []
    candidate_reductions = []
    heldout_improvements = []
    extrapolation_improvements = []
    complexity_improvements = []
    for rows in usable:
        method_wall = rows[arm]["wall_budget_summary"]
        base_wall = rows[baseline]["wall_budget_summary"]
        method_refinements = float(method_wall["full_refinements"])
        base_refinements = float(base_wall["full_refinements"])
        if base_refinements > 0:
            refinement_reductions.append(
                (base_refinements - method_refinements) / base_refinements
            )

        method_candidates = method_wall.get("candidates_to_first_recovery")
        base_candidates = base_wall.get("candidates_to_first_recovery")
        if (
            bool(method_wall["recovered"])
            and bool(base_wall["recovered"])
            and method_candidates is not None
            and base_candidates is not None
            and float(base_candidates) > 0
        ):
            candidate_reductions.append(
                (float(base_candidates) - float(method_candidates))
                / float(base_candidates)
            )

        for field, destination in (
            ("best_heldout_relative_rmse", heldout_improvements),
            ("best_extrapolation_relative_rmse", extrapolation_improvements),
            ("best_complexity", complexity_improvements),
        ):
            method_value = method_wall.get(field)
            base_value = base_wall.get(field)
            if method_value is None or base_value is None:
                continue
            method_float = float(method_value)
            base_float = float(base_value)
            if math.isfinite(method_float) and math.isfinite(base_float):
                destination.append(base_float - method_float)

    intervals = {
        "candidate_budget_recovery_rate_gain": _bootstrap_mean_ci(
            candidate_recovery_delta,
            seed=seed + 1,
            resamples=resamples,
        ),
        "wall_budget_recovery_rate_gain": _bootstrap_mean_ci(
            wall_recovery_delta,
            seed=seed + 2,
            resamples=resamples,
        ),
        "full_refinement_relative_reduction": _bootstrap_mean_ci(
            refinement_reductions,
            seed=seed + 3,
            resamples=resamples,
        ),
        "candidates_to_recovery_relative_reduction": _bootstrap_mean_ci(
            candidate_reductions,
            seed=seed + 4,
            resamples=resamples,
        ),
        "heldout_relative_rmse_improvement": _bootstrap_mean_ci(
            heldout_improvements,
            seed=seed + 5,
            resamples=resamples,
        ),
        "extrapolation_relative_rmse_improvement": _bootstrap_mean_ci(
            extrapolation_improvements,
            seed=seed + 6,
            resamples=resamples,
        ),
        "complexity_improvement": _bootstrap_mean_ci(
            complexity_improvements,
            seed=seed + 7,
            resamples=resamples,
        ),
    }
    wall_gain = intervals["wall_budget_recovery_rate_gain"]
    refinement_gain = intervals["full_refinement_relative_reduction"]
    candidate_gain = intervals[
        "candidates_to_recovery_relative_reduction"
    ]
    heldout_gain = intervals["heldout_relative_rmse_improvement"]
    complexity_gain = intervals["complexity_improvement"]
    directional = float(gate["directional_ci_lower_bound"])
    method_recovery_rate = float(np.mean(arm_wall_recovery)) if usable else 0.0
    baseline_recovery_rate = (
        float(np.mean(base_wall_recovery)) if usable else 0.0
    )
    gate_checks = {
        "wall_recovery_gain": bool(
            float(wall_gain["mean"]) >= float(gate["exact_recovery_gain"])
            and float(wall_gain["low"]) > directional
        ),
        "same_recovery_fewer_refinements": bool(
            baseline_recovery_rate > 0.0
            and method_recovery_rate > 0.0
            and method_recovery_rate
            >= baseline_recovery_rate - 0.05
            and float(refinement_gain["mean"])
            >= float(gate["full_refinement_reduction"])
            and float(refinement_gain["low"]) > directional
        ),
        "fewer_candidates_to_recovery": bool(
            int(candidate_gain["resamples"]) > 0
            and float(candidate_gain["mean"])
            >= float(gate["candidate_reduction"])
            and float(candidate_gain["low"]) > directional
        ),
        "better_error_or_complexity": bool(
            (
                int(heldout_gain["resamples"]) > 0
                and float(heldout_gain["low"]) > directional
            )
            or (
                int(complexity_gain["resamples"]) > 0
                and float(complexity_gain["low"]) > directional
            )
        ),
    }
    return {
        "arm": arm,
        "baseline": baseline,
        "paired_runs": len(usable),
        "candidate_budget_recovery_rate": float(
            np.mean(
                [
                    _summary_value(
                        rows[arm],
                        "candidate_budget",
                        "recovered",
                        default=0.0,
                    )
                    for rows in usable
                ]
            )
        )
        if usable
        else 0.0,
        "wall_budget_recovery_rate": method_recovery_rate,
        "baseline_wall_budget_recovery_rate": baseline_recovery_rate,
        "paired_intervals": intervals,
        "application_gate_checks": gate_checks,
        "passes_application_gate": any(gate_checks.values()),
    }


def analyze(
    raw: dict[str, Any],
    *,
    analysis: dict[str, Any],
    gate: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    records = raw["records"]
    if not isinstance(records, list):
        raise TypeError("raw records must be a list")
    pairs = _paired_rows(records)
    expected_arms = [str(item) for item in raw["search"]["arms"]]
    missing = {
        str(key): sorted(set(expected_arms) - set(rows))
        for key, rows in pairs.items()
        if set(expected_arms) - set(rows)
    }
    if missing:
        raise ValueError(f"incomplete paired arms: {missing}")

    seed = int(analysis["seed"])
    resamples = int(analysis["bootstrap_resamples"])
    comparisons = {
        arm: _arm_comparison(
            pairs,
            arm=arm,
            baseline="raw_loss",
            seed=seed + 100 * index,
            resamples=resamples,
            gate=gate,
        )
        for index, arm in enumerate(expected_arms)
        if arm != "raw_loss"
    }
    family_rates: dict[str, dict[str, dict[str, float]]] = {}
    family_comparisons: dict[str, dict[str, dict[str, Any]]] = {}
    for family_index, equation in enumerate(
        sorted({key[0] for key in pairs})
    ):
        family_rates[equation] = {}
        equation_pairs = {
            key: rows for key, rows in pairs.items() if key[0] == equation
        }
        family_pairs = list(equation_pairs.values())
        for arm in expected_arms:
            family_rates[equation][arm] = {
                "candidate_budget_recovery_rate": float(
                    np.mean(
                        [
                            _summary_value(
                                rows[arm],
                                "candidate_budget",
                                "recovered",
                                default=0.0,
                            )
                            for rows in family_pairs
                        ]
                    )
                ),
                "wall_budget_recovery_rate": float(
                    np.mean(
                        [
                            _summary_value(
                                rows[arm],
                                "wall_budget",
                                "recovered",
                                default=0.0,
                            )
                            for rows in family_pairs
                        ]
                    )
                ),
            }
        family_comparisons[equation] = {
            arm: _arm_comparison(
                equation_pairs,
                arm=arm,
                baseline="raw_loss",
                seed=seed + 10000 * (family_index + 1) + 100 * arm_index,
                resamples=resamples,
                gate=gate,
            )
            for arm_index, arm in enumerate(expected_arms)
            if arm != "raw_loss"
        }

    seeds_by_family: dict[str, set[int]] = defaultdict(set)
    for equation, problem_seed, _noise in pairs:
        seeds_by_family[equation].add(problem_seed)
    minimum_seeds = min(map(len, seeds_by_family.values()), default=0)
    quick = bool(raw["search"]["quick"])
    controlled_protocol_complete = bool(
        not quick
        and minimum_seeds >= 10
        and set(expected_arms)
        == {
            "raw_loss",
            "one_adam",
            "xla_gn",
            "arraypull_cold",
            "arraypull_cached",
            "hybrid_arraypull_xla",
        }
    )
    passing_arms = [
        name
        for name, value in comparisons.items()
        if value["passes_application_gate"]
    ]
    algorithmic_arms = {
        "xla_gn",
        "arraypull_cached",
        "arraypull_cold",
        "hybrid_arraypull_xla",
    }
    algorithmic_gate_passed = any(
        arm in algorithmic_arms for arm in passing_arms
    )
    arraypull_cold_gate_passed = bool(
        comparisons.get("arraypull_cold", {}).get(
            "passes_application_gate", False
        )
    )
    wall_gain_families = {
        arm: [
            equation
            for equation, arm_values in family_comparisons.items()
            if arm_values.get(arm, {})
            .get("application_gate_checks", {})
            .get("wall_recovery_gain", False)
        ]
        for arm in comparisons
    }
    xla_candidate_interval = comparisons["xla_gn"][
        "paired_intervals"
    ]["candidate_budget_recovery_rate_gain"]
    algorithmic_candidate_budget_supported = bool(
        float(xla_candidate_interval["mean"])
        >= float(gate["exact_recovery_gain"])
        and float(xla_candidate_interval["low"])
        > float(gate["directional_ci_lower_bound"])
    )
    timing_evidence_scope = _timing_evidence_scope(
        raw,
        controlled_protocol_complete=controlled_protocol_complete,
    )
    decision = {
        "quick": quick,
        "controlled_live_search_protocol_complete": controlled_protocol_complete,
        "decision_path_accounted_time_to_equation_measured": (
            controlled_protocol_complete
        ),
        "literal_end_to_end_wall_time_to_equation_measured": False,
        "controlled_host_time_to_equation_measured": False,
        "application_gate_passed": bool(passing_arms),
        "passing_arms": passing_arms,
        "algorithmic_lookahead_application_gate_passed": algorithmic_gate_passed,
        "algorithmic_candidate_budget_recovery_supported": (
            algorithmic_candidate_budget_supported
        ),
        "arraypull_cold_application_gate_passed": arraypull_cold_gate_passed,
        "arraypull_cold_timing_evidence_kind": (
            "counterfactual_single_compile_sample_on_warm_trajectories"
        ),
        "arraypull_cold_repeated_cold_runs_measured": False,
        "hybrid_xla_elite_compile_included_in_accounted_clock": False,
        "arraypull_equal_time_systems_claim_authorized": False,
        "mature_symbolic_regression_baseline_included": False,
        "second_gpu_architecture_included": False,
        "main_track_scientific_gate_passed": False,
        "wall_recovery_gain_families_by_arm": wall_gain_families,
        "timing_evidence_scope": timing_evidence_scope,
        "attribution": (
            "Any gain shared by matched XLA and ArrayPull arms belongs to "
            "Gauss-Newton lookahead. Cached-only ArrayPull gains are limited "
            "to the declared precompiled service contract. The cold-arm clock "
            "counterfactually reapplies one compile sample to warm trajectories; "
            f"the hybrid arm excludes its {int(raw['search']['hybrid_elite_size'])}"
            "-elite XLA fitter compilation under a hybrid-specific "
            "cached-infrastructure contract."
        ),
        "blocking_failures": [],
    }
    if not controlled_protocol_complete:
        decision["blocking_failures"].append(
            "The run is quick or has fewer than ten paired seeds per family."
        )
    if not passing_arms:
        decision["blocking_failures"].append(
            "No arm cleared a configured live-search application gate."
        )
    if not arraypull_cold_gate_passed:
        decision["blocking_failures"].append(
            "The counterfactual single-sample compile-charged ArrayPull arm did "
            "not clear its application gate."
        )
    decision["blocking_failures"].extend(
        [
            "Repeated cold ArrayPull trajectories were not measured; one compile "
            "sample was counterfactually charged to warm trajectories.",
            "No mature symbolic-regression baseline is installed in the canonical environment.",
            "Only one GPU architecture is locally available.",
        ]
    )
    result = {
        "run_id": raw["run_id"],
        "paired_runs": len(pairs),
        "minimum_seeds_per_family": minimum_seeds,
        "families": family_rates,
        "family_comparisons_against_raw": family_comparisons,
        "comparisons_against_raw": comparisons,
        "timing": {
            arm: robust_summary(
                [
                    float(row["total_accounted_seconds"])
                    for row in records
                    if row["arm"] == arm
                ]
            )
            for arm in expected_arms
        },
        "timing_evidence_scope": timing_evidence_scope,
        "decision": decision,
    }
    return result, decision


@hydra.main(
    version_base=None,
    config_path="config",
    config_name="live_search_analysis",
)
def main(cfg: DictConfig) -> None:
    raw = _read_object(ROOT / str(cfg.input.raw))
    result, decision = analyze(
        raw,
        analysis=_mapping(cfg.analysis),
        gate=_mapping(cfg.gate),
    )
    write_json(ROOT / str(cfg.output.analysis), result)
    write_json(ROOT / str(cfg.output.decision), decision)
    write_json(ROOT / str(cfg.output.latest_decision), decision)
    print(ROOT / str(cfg.output.analysis))
    print(ROOT / str(cfg.output.decision))


if __name__ == "__main__":
    main()
