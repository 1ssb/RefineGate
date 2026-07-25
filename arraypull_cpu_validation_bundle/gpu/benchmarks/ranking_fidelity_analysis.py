#!/usr/bin/env python
"""Paired statistical analysis for the frozen ranking-fidelity run."""

from __future__ import annotations

import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from gpu.common import bootstrap_median_ci, robust_summary, write_json


def _mapping(config: DictConfig) -> dict[str, Any]:
    value = OmegaConf.to_container(config, resolve=True)
    assert isinstance(value, dict)
    return value


def _read_json(path: Path) -> dict[str, Any]:
    import json

    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected an object in {path}")
    return value


def _deltas(row: dict[str, Any]) -> dict[str, float]:
    raw = row["metrics"]["raw_mse"]
    arraypull = row["metrics"]["arraypull_gn"]
    return {
        "top_recall_gain": float(
            arraypull["top_recall"] - raw["top_recall"]
        ),
        "kendall_gain": float(
            arraypull["kendall_tau"] - raw["kendall_tau"]
        ),
        "false_discard_relative_reduction": float(
            (
                raw["false_discard_rate"]
                - arraypull["false_discard_rate"]
            )
            / max(float(raw["false_discard_rate"]), 1e-12)
        ),
        "elite_reference_recall_gain": float(
            arraypull["elite_reference_recall"]
            - raw["elite_reference_recall"]
        ),
        "target_best_rank_improvement": float(
            raw["target_best_rank"] - arraypull["target_best_rank"]
        ),
    }


def _paired_statistics(
    values: dict[str, list[float]],
    *,
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    return {
        name: {
            **robust_summary(samples),
            "bootstrap_median_95pct": bootstrap_median_ci(
                samples,
                seed=seed + index,
                resamples=resamples,
            ),
        }
        for index, (name, samples) in enumerate(sorted(values.items()))
    }


def _metric_passes(
    statistics: dict[str, Any],
    gate: dict[str, Any],
) -> dict[str, bool]:
    threshold_by_metric = {
        "top_recall_gain": float(gate["top_recall_absolute_gain"]),
        "false_discard_relative_reduction": float(
            gate["false_discard_relative_reduction"]
        ),
        "kendall_gain": float(gate["kendall_absolute_gain"]),
    }
    directional_bound = float(gate["directional_ci_lower_bound"])
    return {
        name: bool(
            float(statistics[name]["median"]) >= threshold
            and float(
                statistics[name]["bootstrap_median_95pct"]["low"]
            )
            > directional_bound
        )
        for name, threshold in threshold_by_metric.items()
    }


@hydra.main(
    version_base=None,
    config_path="config",
    config_name="ranking_fidelity_analysis",
)
def main(cfg: DictConfig) -> None:
    ranking = _read_json(ROOT / str(cfg.input.ranking_raw))
    structural = _read_json(ROOT / str(cfg.input.structural_raw))
    analysis_cfg = _mapping(cfg.analysis)
    gate = _mapping(cfg.gate)
    records = ranking["records"]
    seed = int(analysis_cfg["seed"])
    resamples = int(analysis_cfg["bootstrap_resamples"])

    aggregate_values: dict[str, list[float]] = defaultdict(list)
    family_values: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    noise_values: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in records:
        values = _deltas(row)
        for name, value in values.items():
            aggregate_values[name].append(value)
            family_values[str(row["equation"])][name].append(value)
            noise_values[str(row["configured_noise"])][name].append(value)

    aggregate = _paired_statistics(
        aggregate_values,
        seed=seed,
        resamples=resamples,
    )
    families = {}
    for family_index, (family, values) in enumerate(
        sorted(family_values.items())
    ):
        statistics = _paired_statistics(
            values,
            seed=seed + 1000 * (family_index + 1),
            resamples=resamples,
        )
        metric_passes = _metric_passes(statistics, gate)
        families[family] = {
            "paired_statistics": statistics,
            "metric_passes": metric_passes,
            "passes_family_gate": any(metric_passes.values()),
        }
    noise_levels = {
        noise: _paired_statistics(
            values,
            seed=seed + 20000 + index * 1000,
            resamples=resamples,
        )
        for index, (noise, values) in enumerate(
            sorted(noise_values.items(), key=lambda item: float(item[0]))
        )
    }

    passing_families = sum(
        bool(value["passes_family_gate"]) for value in families.values()
    )
    required_families = math.ceil(
        len(families) * float(gate["required_family_fraction"])
    )
    agreement_rows = [row["agreement"] for row in records]
    agreement = {
        "minimum_top_decile_recall": float(
            min(row["top_recall"] for row in agreement_rows)
        ),
        "median_top_decile_recall": float(
            np.median([row["top_recall"] for row in agreement_rows])
        ),
        "minimum_kendall_tau": float(
            min(row["kendall_tau"] for row in agreement_rows)
        ),
        "median_kendall_tau": float(
            np.median([row["kendall_tau"] for row in agreement_rows])
        ),
        "maximum_competitive_p99_relative_difference": float(
            max(
                row["competitive_p99_relative_difference"]
                for row in agreement_rows
            )
        ),
        "median_competitive_p99_relative_difference": float(
            np.median(
                [
                    row["competitive_p99_relative_difference"]
                    for row in agreement_rows
                ]
            )
        ),
    }
    agreement_passed = bool(
        agreement["minimum_top_decile_recall"]
        >= float(gate["cross_framework_min_top_recall"])
        and agreement["minimum_kendall_tau"]
        >= float(gate["cross_framework_min_kendall_tau"])
        and agreement["maximum_competitive_p99_relative_difference"]
        <= float(
            gate[
                "cross_framework_max_competitive_p99_relative_difference"
            ]
        )
    )
    ranking_passed = bool(
        passing_families >= required_families and agreement_passed
    )
    systems_passed = bool(
        structural["decision"]["structural_amortization_gate_passed"]
    )
    decision = {
        "scientific_ranking_hypothesis_supported": ranking_passed,
        "ranking_fidelity_gate_passed": ranking_passed,
        "cross_framework_agreement_passed": agreement_passed,
        "equal_time_systems_gate_passed": systems_passed,
        "continuation_gate_passed": ranking_passed and systems_passed,
        "host_search_integration_authorized": (
            ranking_passed and systems_passed
        ),
        "passing_equation_families": passing_families,
        "required_equation_families": required_families,
        "equation_families_tested": len(families),
        "fresh_compile_amortization_population_evaluations": structural[
            "decision"
        ]["median_compile_amortization_population_evaluations"],
        "realistic_invocation_ceiling": structural["decision"][
            "realistic_invocation_ceiling"
        ],
        "blocking_failures": [],
        "supported_claims": [
            "One damped Gauss-Newton lookahead improves fixed-bank ranking fidelity over raw initial-constant loss on the tested mixed-expression families.",
            "The fused ArrayPull generic interpreter is faster than the matched padded XLA one-step scorer in warm steady state on the tested RTX 4090 shape.",
        ],
        "unsupported_claims": [
            "ArrayPull improves end-to-end time-to-equation.",
            "ArrayPull is faster than XLA for a fresh or short symbolic-search run.",
            "Signature-specialized or adaptive hot/cold execution is established.",
            "The result generalizes to EvoGP, PySR, SRBench, another GPU architecture, or real scientific discovery workloads.",
        ],
    }
    if not ranking_passed:
        decision["blocking_failures"].append(
            "The paired ranking-fidelity or numerical-agreement gate failed."
        )
    if not systems_passed:
        decision["blocking_failures"].append(
            "Fresh compilation does not amortize within the configured 512-population search horizon; matched XLA remains faster compile-inclusive."
        )
    if not structural["decision"]["signature_specialization_implemented"]:
        decision["blocking_failures"].append(
            "Signature-specialized and adaptive execution are unimplemented."
        )

    analysis = {
        "source_ranking_artifact": str(cfg.input.ranking_raw),
        "source_structural_artifact": str(cfg.input.structural_raw),
        "paired_records": len(records),
        "aggregate": aggregate,
        "families": families,
        "noise_levels": noise_levels,
        "cross_framework_agreement": agreement,
        "ranking_compile": ranking["compile"],
        "structural_amortization": structural["decision"],
        "gate": gate,
        "decision": decision,
    }
    write_json(ROOT / str(cfg.output.analysis), analysis)
    write_json(ROOT / str(cfg.output.strict_decision), decision)
    write_json(ROOT / str(cfg.output.latest_decision), decision)
    print(ROOT / str(cfg.output.analysis))
    print(ROOT / str(cfg.output.strict_decision))


if __name__ == "__main__":
    main()
