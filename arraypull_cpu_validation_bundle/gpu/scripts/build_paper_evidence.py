#!/usr/bin/env python
"""Aggregate canonical benchmark artifacts into a machine-readable claim decision."""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hydra
from omegaconf import DictConfig, OmegaConf

from gpu.common import write_json


def _read(relative: str) -> dict[str, Any]:
    with (ROOT / relative).open(encoding="utf-8") as handle:
        return json.load(handle)


def _test_report(relative: str) -> dict[str, Any]:
    root = ET.parse(ROOT / relative).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    if suite is None:
        raise ValueError(f"no testsuite found in {relative}")
    return {
        "path": relative,
        "tests": int(suite.attrib.get("tests", 0)),
        "failures": int(suite.attrib.get("failures", 0)),
        "errors": int(suite.attrib.get("errors", 0)),
        "skipped": int(suite.attrib.get("skipped", 0)),
        "time_seconds": float(suite.attrib.get("time", 0.0)),
    }


def _median(metric: dict[str, Any]) -> float:
    return float(metric["bootstrap_median_95pct"]["median"])


def _ci(metric: dict[str, Any]) -> list[float]:
    interval = metric["bootstrap_median_95pct"]
    return [float(interval["low"]), float(interval["high"])]


def _summary(raw: dict[str, Any], method: str, steps: int) -> dict[str, Any]:
    candidates = [
        row for row in raw["summaries"] if row["method"] == method and row["steps"] == steps
    ]
    if len(candidates) != 1:
        raise ValueError(f"expected one summary for {method}, found {len(candidates)}")
    row = candidates[0]
    return {
        "method": method,
        "wall_seconds_median": _median(row["wall_seconds"]),
        "wall_seconds_ci95": _ci(row["wall_seconds"]),
        "successful_refinements_per_second_median": _median(
            row["successful_refinements_per_second"]
        ),
        "successful_refinements_per_second_ci95": _ci(
            row["successful_refinements_per_second"]
        ),
        "success_rate_median": _median(row["success_rate"]),
        "final_loss_median": _median(row["median_final_loss"]),
    }


def _comparison(raw: dict[str, Any], baseline: str, steps: int) -> dict[str, Any]:
    candidates = [
        row
        for row in raw["matched_fused_comparisons"]
        if row["baseline"] == baseline and row["steps"] == steps
    ]
    if len(candidates) != 1:
        raise ValueError(f"expected one matched comparison for {baseline}, found {len(candidates)}")
    row = candidates[0]
    return {
        "baseline": baseline,
        "time_speedup_median": _median(row["time_speedup"]),
        "time_speedup_ci95": _ci(row["time_speedup"]),
        "successful_throughput_speedup_median": _median(
            row["successful_throughput_speedup"]
        ),
        "successful_throughput_speedup_ci95": _ci(row["successful_throughput_speedup"]),
        "success_rate_delta_median": _median(row["success_rate_delta"]),
    }


def _same_algorithm_row(raw: dict[str, Any]) -> dict[str, Any]:
    selected_steps = max(int(row["steps"]) for row in raw["summaries"])
    first = next(row for row in raw["summaries"] if row["steps"] == selected_steps)
    return {
        "run_id": raw["run_id"],
        "shape": {
            "family": first["family"],
            "programs": int(first["programs"]),
            "samples": int(first["samples"]),
            "parameter_slots": int(first["parameter_slots"]),
            "steps": int(first["steps"]),
            "noise": float(first["noise"]),
        },
        "methods": [
            _summary(raw, method, selected_steps)
            for method in (
                "arraypull_fused_lm",
                "arraypull_materialized_lm",
                "pytorch_func_lm",
                "jax_jit_lm",
            )
        ],
        "comparisons": [
            _comparison(raw, baseline, selected_steps)
            for baseline in ("arraypull_materialized_lm", "pytorch_func_lm", "jax_jit_lm")
        ],
    }


def _memory(raw: dict[str, Any]) -> dict[str, Any]:
    selected_steps = max(int(row["steps"]) for row in raw["records"])
    medians: dict[str, int] = {}
    for method in ("arraypull_fused_lm", "arraypull_materialized_lm", "pytorch_func_lm"):
        values = sorted(
            int(row["peak_allocated_bytes"])
            for row in raw["records"]
            if row["method"] == method
            and row["steps"] == selected_steps
            and row["peak_allocated_bytes"] is not None
        )
        medians[method] = values[len(values) // 2]
    fused = medians["arraypull_fused_lm"]
    reductions = {
        baseline: 1.0 - fused / medians[baseline]
        for baseline in ("arraypull_materialized_lm", "pytorch_func_lm")
    }
    jax_records = [
        row
        for row in raw["records"]
        if row["method"] == "jax_jit_lm" and row["steps"] == selected_steps
    ]
    jax_analysis = next(
        (row["jax_memory_analysis"] for row in jax_records if row["jax_memory_analysis"]),
        {},
    )
    return {
        "pytorch_peak_allocated_bytes_median": medians,
        "arraypull_reduction_fraction": reductions,
        "jax_xla_static_memory_analysis": jax_analysis,
        "comparability_note": (
            "PyTorch allocator peaks and XLA static executable memory analysis are "
            "different measures and are not used for a cross-framework memory claim."
        ),
    }


def _mixed_summary(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "family": row["family"],
        "method": row["method"],
        "fits": int(row["fits"]),
        "samples": int(row["samples"]),
        "steps": int(row["steps"]),
        "noise": float(row["noise"]),
        "wall_seconds_median": _median(row["wall_seconds"]),
        "wall_seconds_ci95": _ci(row["wall_seconds"]),
        "successful_refinements_per_second_median": _median(
            row["successful_refinements_per_second"]
        ),
        "successful_refinements_per_second_ci95": _ci(
            row["successful_refinements_per_second"]
        ),
        "success_rate_median": _median(row["success_rate"]),
        "final_loss_median": _median(row["median_final_loss"]),
    }


def _cold_call_observations(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[float]] = {}
    for row in records:
        value = row.get("compile_and_first_run_seconds")
        if value is None:
            continue
        key = (str(row["family"]), str(row["method"]))
        grouped.setdefault(key, []).append(float(value))
    return [
        {
            "family": family,
            "method": method,
            "observations": len(values),
            "minimum_seconds": min(values),
            "median_seconds": sorted(values)[len(values) // 2],
            "maximum_seconds": max(values),
            "interpretation": (
                "maximum retains the first process-level cold observation; subsequent "
                "values may use framework compiler caches"
            ),
        }
        for (family, method), values in sorted(grouped.items())
    ]


def _live_timing_scope(decision: dict[str, Any]) -> dict[str, bool]:
    """Resolve legacy and explicit live-search clock declarations."""

    accounted_clock_measured = bool(
        decision.get(
            "decision_path_accounted_time_to_equation_measured",
            decision.get(
                "accounted_decision_path_clock_measured",
                decision.get(
                    "accounted_decision_path_timing_measured",
                    decision.get("controlled_host_time_to_equation_measured"),
                ),
            ),
        )
    )
    literal_wall_clock_measured = bool(
        decision.get(
            "literal_end_to_end_wall_time_to_equation_measured",
            decision.get(
                "literal_end_to_end_wall_time_measured",
                decision.get(
                    "literal_end_to_end_time_to_equation_measured", False
                ),
            ),
        )
    )
    return {
        "accounted_decision_path_clock_measured": accounted_clock_measured,
        "literal_end_to_end_wall_time_measured": literal_wall_clock_measured,
    }


def _validated_live_search(
    raw: dict[str, Any],
    analysis: dict[str, Any],
    decision: dict[str, Any],
    latest_decision: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and retain the complete canonical controlled-host evidence."""

    run_id = str(raw["run_id"])
    if str(analysis["run_id"]) != run_id:
        raise ValueError("live-search raw and paired-analysis run IDs differ")
    if analysis.get("decision") != decision:
        raise ValueError(
            "live-search paired-analysis and standalone decisions differ"
        )
    if latest_decision is not None and latest_decision != decision:
        raise ValueError(
            "canonical and latest live-search decisions differ"
        )
    records = raw.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("live-search raw evidence has no records")
    trace_paths = [str(row["trace_artifact"]) for row in records]
    if len(set(trace_paths)) != len(records):
        raise ValueError("live-search trace artifacts are not one-to-one with records")
    timing_scope = _live_timing_scope(decision)
    accounted_clock_measured = timing_scope[
        "accounted_decision_path_clock_measured"
    ]
    literal_wall_clock_measured = timing_scope[
        "literal_end_to_end_wall_time_measured"
    ]
    if (
        "decision_path_accounted_time_to_equation_measured" in decision
        and decision.get("controlled_host_time_to_equation_measured")
        and not literal_wall_clock_measured
    ):
        raise ValueError(
            "the broad controlled-host time-to-equation flag cannot represent "
            "an accounted decision-path clock"
        )
    if accounted_clock_measured and not decision.get(
        "controlled_live_search_protocol_complete"
    ):
        raise ValueError(
            "time-to-equation cannot be canonical when the controlled protocol "
            "is incomplete"
        )
    if (
        decision.get("arraypull_equal_time_systems_claim_authorized")
        and not decision.get("arraypull_cold_application_gate_passed")
    ):
        raise ValueError(
            "an ArrayPull equal-time claim requires the compile-charged arm"
        )
    if (
        decision.get("arraypull_equal_time_systems_claim_authorized")
        and decision.get("arraypull_cold_repeated_cold_runs_measured") is False
    ):
        raise ValueError(
            "counterfactual cold timing cannot authorize an ArrayPull systems claim"
        )
    if decision.get("main_track_scientific_gate_passed") and (
        not decision.get("mature_symbolic_regression_baseline_included")
        or not decision.get("second_gpu_architecture_included")
    ):
        raise ValueError(
            "the main-track scientific gate requires a mature baseline and "
            "second GPU architecture"
        )
    return {
        "run_id": run_id,
        "record_count": len(records),
        "raw": raw,
        "paired_analysis": analysis,
        "decision": decision,
        "latest_decision": decision if latest_decision is None else latest_decision,
        "timing_scope": timing_scope,
    }


def _live_supported_claims(decision: dict[str, Any]) -> list[str]:
    claims: list[str] = []
    timing_scope = _live_timing_scope(decision)
    if (
        decision.get("controlled_live_search_protocol_complete")
        and timing_scope["accounted_decision_path_clock_measured"]
    ):
        claims.append(
            "The configured controlled host measured exact recovery by "
            "candidate count and its predeclared accounted decision-path clock "
            "across paired generational searches."
        )
    if decision.get("algorithmic_candidate_budget_recovery_supported"):
        claims.append(
            "Matched Gauss-Newton lookahead improves candidate-budget exact "
            "recovery over raw selection in the configured controlled host."
        )
    if decision.get("algorithmic_lookahead_application_gate_passed"):
        claims.append(
            "At least one lookahead arm clears the configured controlled-host "
            "application gate; this is an algorithmic search result."
        )
    passing_arms = set(decision.get("passing_arms", []))
    if (
        "arraypull_cached" in passing_arms
        and timing_scope["accounted_decision_path_clock_measured"]
    ):
        claims.append(
            "The cached ArrayPull scorer arm clears the configured application "
            "gate under its declared exact-shape precompiled-cache contract and "
            "accounted decision-path clock."
        )
    if (
        "hybrid_arraypull_xla" in passing_arms
        and timing_scope["accounted_decision_path_clock_measured"]
    ):
        hybrid_scope = decision.get("timing_evidence_scope", {}).get(
            "hybrid_arraypull_xla", {}
        )
        elite_size = hybrid_scope.get("elite_size")
        elite_description = (
            f"{int(elite_size)}-elite " if elite_size is not None else ""
        )
        claims.append(
            "The hybrid ArrayPull/XLA arm clears the configured application "
            f"gate under cached infrastructure; its {elite_description}XLA "
            "fitter compilation is excluded from the accounted clock."
        )
    return claims


def _live_unsupported_claims(decision: dict[str, Any]) -> list[str]:
    claims: list[str] = []
    if not decision.get("arraypull_equal_time_systems_claim_authorized"):
        claims.append(
            "Compile-charged ArrayPull has an equal-time live-search systems "
            "advantage over matched XLA."
        )
    if decision.get("arraypull_cold_repeated_cold_runs_measured") is False:
        claims.append(
            "The controlled-host result measures repeated genuinely cold "
            "ArrayPull search trajectories."
        )
    if not decision.get("mature_symbolic_regression_baseline_included"):
        claims.append(
            "The controlled-host result establishes superiority over a mature "
            "symbolic-regression baseline."
        )
    if not decision.get("second_gpu_architecture_included"):
        claims.append(
            "The controlled live-search result reproduces on a second GPU "
            "architecture."
        )
    if not decision.get("main_track_scientific_gate_passed"):
        claims.append(
            "The controlled live-search result clears the main-track scientific "
            "submission gate."
        )
    if not _live_timing_scope(decision)[
        "literal_end_to_end_wall_time_measured"
    ]:
        claims.append(
            "The controlled-host result establishes literal end-to-end "
            "wall-clock time-to-equation."
        )
    return claims


def _update_gpu_gate_decisions(evidence: dict[str, Any], paper_decision: dict[str, Any]) -> None:
    paths = (
        ROOT / "gpu/results/local_gpu_gate_decision.json",
        ROOT / "gpu/results/gpu_gate_decision.json",
    )
    stale_blockers = (
        "canonical Python 3.11",
        "non-canonical Python/PyTorch",
        "mixed native formulas use a materialized",
        "time-to-equation and mature symbolic-search",
        "No structural-search or time-to-equation experiment was run because",
        "matched JAX/XLA LM is approximately",
        "no live structural-search or time-to-equation experiment",
    )
    stale_unsupported = (
        "complete mixed-operator ExpressionIR",
        "fused native mixed-operator formula execution",
        "time-to-equation improvement under an equal search budget",
    )
    stale_supported_exact = (
        "canonical Python 3.11 / PyTorch 2.11 CUDA correctness passed on the local RTX 4090",
        "a fused mixed-operator Triton interpreter constructs population-level loss, J^T r, and J^T J without a population Jacobian on the tested shape",
    )
    paper_artifacts = {
        "canonical_environment": str(
            ROOT / "gpu/results/paper/environment_py311_torch2.11_cu128.json"
        ),
        "canonical_environment_validation": str(
            ROOT / "gpu/results/paper/environment_validation.json"
        ),
        "paper_evidence": str(ROOT / "gpu/results/paper/central_results.json"),
        "paper_decision": str(ROOT / "gpu/results/paper/paper_readiness_decision.json"),
        "constant_refinement_profile": str(
            ROOT
            / "gpu/results/paper/profiles/constant_refinement_profile_summary.json"
        ),
        "ranking_fidelity": str(
            ROOT / evidence["artifact_paths"]["ranking_analysis"]
        ),
        "structural_amortization": str(
            ROOT / evidence["artifact_paths"]["structural_amortization"]
        ),
        "heterogeneous_correctness": str(
            ROOT / evidence["artifact_paths"]["heterogeneous_correctness"]
        ),
        "live_search_raw": str(
            ROOT / evidence["artifact_paths"]["live_search_raw"]
        ),
        "live_search_analysis": str(
            ROOT / evidence["artifact_paths"]["live_search_analysis"]
        ),
        "live_search_decision": str(
            ROOT / evidence["artifact_paths"]["live_search_decision"]
        ),
        "live_search_latest_decision": str(
            ROOT / evidence["artifact_paths"]["live_search_latest_decision"]
        ),
        "research_identity_decision": str(
            ROOT / "gpu/results/research_identity_decision.json"
        ),
        "paper_story": str(ROOT / "PAPER_STORY.md"),
    }
    live_report = ROOT / "LIVE_SEARCH_REPORT.md"
    if live_report.exists():
        paper_artifacts["live_search_report"] = str(live_report)
    paper_audit = {
        "paper_ready": False,
        "same_algorithm_pytorch_gate_passed": paper_decision[
            "same_algorithm_pytorch_gate_passed"
        ],
        "strongest_baseline_gate_passed": paper_decision[
            "strongest_baseline_gate_passed"
        ],
        "strongest_baseline_result": (
            "matched JAX/XLA LM is 15.6x-19.0x faster end to end"
        ),
        "mixed_formula_runtime": (
            "FormulaProgram remains a materialized reference; a separate fused "
            "heterogeneous Triton statistics interpreter is implemented"
        ),
        "ranking_fidelity_gate_passed": paper_decision[
            "ranking_fidelity_gate_passed"
        ],
        "equal_time_systems_gate_passed": paper_decision[
            "equal_time_systems_gate_passed"
        ],
        "controlled_host_search_experiment_justified": paper_decision[
            "controlled_host_search_experiment_justified"
        ],
        "controlled_host_search_measured": paper_decision[
            "controlled_host_search_measured"
        ],
        "controlled_host_time_to_equation_measured": paper_decision[
            "controlled_host_time_to_equation_measured"
        ],
        "decision_path_accounted_time_to_equation_measured": paper_decision[
            "decision_path_accounted_time_to_equation_measured"
        ],
        "time_to_equation_measured": paper_decision[
            "time_to_equation_measured"
        ],
        "time_to_equation_clock_basis": paper_decision[
            "time_to_equation_clock_basis"
        ],
        "decision_path_time_to_equation_clock_basis": paper_decision[
            "decision_path_time_to_equation_clock_basis"
        ],
        "literal_end_to_end_wall_time_measured": paper_decision[
            "literal_end_to_end_wall_time_measured"
        ],
        "literal_end_to_end_wall_time_to_equation_measured": paper_decision[
            "literal_end_to_end_wall_time_to_equation_measured"
        ],
        "live_search_timing_evidence_scope": paper_decision[
            "live_search_timing_evidence_scope"
        ],
        "arraypull_cold_repeated_cold_runs_measured": paper_decision[
            "arraypull_cold_repeated_cold_runs_measured"
        ],
        "hybrid_xla_elite_compile_included_in_accounted_clock": paper_decision[
            "hybrid_xla_elite_compile_included_in_accounted_clock"
        ],
        "live_search_application_gate_passed": paper_decision[
            "live_search_application_gate_passed"
        ],
        "main_track_scientific_gate_passed": paper_decision[
            "main_track_scientific_gate_passed"
        ],
        "mature_symbolic_regression_baseline_included": paper_decision[
            "mature_symbolic_regression_baseline_included"
        ],
        "arraypull_specific_equal_time_claim_authorized": paper_decision[
            "arraypull_specific_equal_time_claim_authorized"
        ],
        "bounded_heterogeneous_correctness_passed": paper_decision[
            "bounded_heterogeneous_correctness_passed"
        ],
        "unconditional_fp32_scientific_correctness_passed": paper_decision[
            "unconditional_fp32_scientific_correctness_passed"
        ],
    }
    supported_additions = (
        "the canonical Python 3.11 / PyTorch 2.11 CUDA unit test suite passed on the local RTX 4090",
        "fused depth-1 EML normal equations beat materialized analytical and torch.func providers under the same PyTorch LM core on three configured rows",
        "a mixed native formula IR and SymPy frontend pass the configured correctness tests",
        "a fused mixed-operator Triton interpreter constructs population-level loss, J^T r, and J^T J without a population Jacobian and agrees with FP64 on the configured FP32-reference-stable subset",
        "one damped Gauss-Newton lookahead improves fixed-bank ranking fidelity over raw loss on ten configured equation families",
        *_live_supported_claims(evidence["live_search"]["decision"]),
    )
    unsupported_additions = (
        "end-to-end constant-refinement superiority over matched JAX/XLA",
        "compile-inclusive superiority over matched XLA for a fresh or short symbolic-search run",
        "signature-specialized or adaptive hot/cold execution",
        "unconditional FP32 scientific correctness for numerically unstable mixed expressions",
        "ICLR paper readiness",
        *_live_unsupported_claims(evidence["live_search"]["decision"]),
    )
    blocker_additions = (
        "matched JAX/XLA LM is 15.6x-19.0x faster than the current complete ArrayPull/PyTorch refiner",
        "only one fused depth-1 EML formula family has same-algorithm evidence",
        "fresh ArrayPull compilation does not amortize within the configured 512-population search horizon",
        "signature-specialized and adaptive hot/cold execution remain unimplemented",
        "finite but ill-conditioned FP32 expressions with algebraically cancelling parameters can produce unstable sufficient statistics",
        *evidence["live_search"]["decision"]["blocking_failures"],
    )

    for path in paths:
        payload = _read(str(path.relative_to(ROOT)))
        payload["canonical_environment"] = bool(
            paper_decision["canonical_environment_passed"]
        )
        payload["correctness_passed"] = bool(paper_decision["correctness_passed"])
        payload["paper_audit"] = paper_audit
        payload.setdefault("artifacts", {}).update(paper_artifacts)
        payload["blocking_failures"] = [
            item
            for item in payload.get("blocking_failures", [])
            if not any(stale in item for stale in stale_blockers)
        ]
        for item in blocker_additions:
            if item not in payload["blocking_failures"]:
                payload["blocking_failures"].append(item)
        payload["supported_claims"] = [
            item
            for item in payload.get("supported_claims", [])
            if not any(stale in item for stale in stale_unsupported)
            and item not in stale_supported_exact
        ]
        for item in supported_additions:
            if item not in payload["supported_claims"]:
                payload["supported_claims"].append(item)
        payload["unsupported_claims"] = [
            item
            for item in payload.get("unsupported_claims", [])
            if not any(stale in item for stale in stale_unsupported)
        ]
        for item in unsupported_additions:
            if item not in payload["unsupported_claims"]:
                payload["unsupported_claims"].append(item)
        if "gpu_gate_passed" in payload:
            payload["gpu_gate_passed"] = False
            payload["environment"] = evidence["environment"]
        if "local_gpu_gate_passed" in payload:
            payload["local_gpu_gate_passed"] = False
            payload["cpu_bundle_verified"] = True
            payload["environment"] = evidence["environment"]
        write_json(path, payload)


@hydra.main(version_base=None, config_path="../benchmarks/config", config_name="paper_evidence")
def main(cfg: DictConfig) -> None:
    canonical = OmegaConf.to_container(cfg.canonical, resolve=True)
    thresholds = OmegaConf.to_container(cfg.thresholds, resolve=True)
    scope = OmegaConf.to_container(cfg.observed_scope, resolve=True)
    assert isinstance(canonical, dict)
    assert isinstance(thresholds, dict)
    assert isinstance(scope, dict)

    same_rows = [_same_algorithm_row(_read(path)) for path in canonical["same_algorithm_runs"]]
    memory = _memory(_read(canonical["memory_run"]))
    mixed = _read(canonical["mixed_formula_run"])
    ranking = _read(canonical["ranking_analysis"])
    structural = _read(canonical["structural_amortization"])
    heterogeneous_correctness = _read(canonical["heterogeneous_correctness"])
    live_search = _validated_live_search(
        _read(canonical["live_search_raw"]),
        _read(canonical["live_search_analysis"]),
        _read(canonical["live_search_decision"]),
        _read(canonical["live_search_latest_decision"]),
    )
    tests = _test_report(canonical["test_report"])
    evidence = {
        "artifact_paths": canonical,
        "environment": _read(canonical["environment"]),
        "environment_validation": _read(canonical["environment_validation"]),
        "same_algorithm_rows": same_rows,
        "memory": memory,
        "mixed_formula_run": {
            "run_id": mixed["run_id"],
            "scope": mixed["scope"],
            "summaries": [_mixed_summary(row) for row in mixed["summaries"]],
            "cold_plus_first_call": _cold_call_observations(mixed["records"]),
        },
        "profiling": _read(canonical["profile_summary"]),
        "ranking_fidelity": ranking,
        "structural_amortization": structural,
        "heterogeneous_correctness": heterogeneous_correctness,
        "live_search": live_search,
        "tests": tests,
        "observed_scope": scope,
        "thresholds": thresholds,
    }

    pytorch_comparisons = [
        comparison
        for row in same_rows
        for comparison in row["comparisons"]
        if comparison["baseline"] in {"arraypull_materialized_lm", "pytorch_func_lm"}
    ]
    jax_comparisons = [
        comparison
        for row in same_rows
        for comparison in row["comparisons"]
        if comparison["baseline"] == "jax_jit_lm"
    ]
    same_pytorch_rows_pass = all(
        row["time_speedup_median"] >= thresholds["same_pytorch_algorithm_speedup"]
        and row["time_speedup_ci95"][0] > thresholds["same_pytorch_algorithm_ci_low"]
        for row in pytorch_comparisons
    )
    strongest_baseline_rows_pass = all(
        row["successful_throughput_speedup_median"]
        >= thresholds["strongest_baseline_successful_throughput_speedup"]
        or 1.0 / row["time_speedup_median"] <= thresholds["strongest_baseline_time_ratio"]
        for row in jax_comparisons
    )
    test_suite_passed = tests["failures"] == 0 and tests["errors"] == 0
    bounded_heterogeneous_correctness = bool(
        heterogeneous_correctness["decision"][
            "bounded_fp32_kernel_correctness_passed"
        ]
    )
    unconditional_fp32_correctness = bool(
        heterogeneous_correctness["decision"][
            "unconditional_fp32_scientific_correctness_passed"
        ]
    )
    crossover = float(
        structural["decision"][
            "median_compile_amortization_population_evaluations"
        ]
    )
    ranking_gate_passed = bool(
        ranking["decision"]["ranking_fidelity_gate_passed"]
    )
    equal_time_systems_gate_passed = bool(
        ranking["decision"]["equal_time_systems_gate_passed"]
    )
    historical_host_authorization = bool(
        ranking["decision"]["host_search_integration_authorized"]
    )
    live_decision = live_search["decision"]
    controlled_protocol_complete = bool(
        live_decision["controlled_live_search_protocol_complete"]
    )
    controlled_host_search_measured = controlled_protocol_complete
    decision_path_accounted_time_measured = bool(
        controlled_protocol_complete
        and live_search["timing_scope"][
            "accounted_decision_path_clock_measured"
        ]
    )
    literal_wall_time_to_equation_measured = bool(
        controlled_protocol_complete
        and live_search["timing_scope"][
            "literal_end_to_end_wall_time_measured"
        ]
    )
    if (
        bool(scope["structural_search_implemented"])
        != controlled_host_search_measured
    ):
        raise ValueError(
            "observed structural-search scope disagrees with canonical live evidence"
        )
    if (
        bool(scope["controlled_host_search_measured"])
        != controlled_host_search_measured
    ):
        raise ValueError(
            "observed controlled-host scope disagrees with canonical live evidence"
        )
    if bool(
        scope["decision_path_accounted_time_to_equation_measured"]
    ) != decision_path_accounted_time_measured:
        raise ValueError(
            "observed accounted decision-path timing scope disagrees with "
            "canonical live evidence"
        )
    if (
        bool(scope["time_to_equation_measured"])
        != literal_wall_time_to_equation_measured
    ):
        raise ValueError(
            "observed time-to-equation scope disagrees with canonical live evidence"
        )
    if bool(scope["mature_symbolic_regression_baseline_included"]) != bool(
        live_decision["mature_symbolic_regression_baseline_included"]
    ):
        raise ValueError(
            "observed mature-baseline scope disagrees with canonical live evidence"
        )
    arraypull_equal_time_authorized = bool(
        equal_time_systems_gate_passed
        and live_decision["arraypull_equal_time_systems_claim_authorized"]
    )
    base_supported_claims = [
        "Fused depth-1 EML normal-equation construction improves the same PyTorch LM loop over materialized and torch.func Jacobian providers on the tested RTX 4090 rows.",
        "The mixed native formula IR evaluates and differentiates the tested operator set and passes 25 SymPy formula round trips.",
        "The fused heterogeneous Triton interpreter directly constructs population-level loss, J^T r, and J^T J for the tested mixed postfix programs and passes the configured FP64 comparison on reference-stable programs.",
        "One Gauss-Newton lookahead improves fixed-bank top-decile recall, Kendall correlation, and elite selection survival over raw initial-constant loss on the configured ten-family study.",
        "ArrayPull heterogeneous lookahead is faster than matched padded XLA in warm steady state on the tested RTX 4090 shape.",
        "The canonical Python 3.11, PyTorch 2.11, CUDA 12.8 unit test suite passes on the local RTX 4090.",
    ]
    base_unsupported_claims = [
        "ArrayPull is faster than the strongest compiled constant-refinement baseline.",
        "ArrayPull is faster than matched XLA for a fresh or short heterogeneous search.",
        "Signature-specialized or adaptive hot/cold execution is established.",
        "Unconditional FP32 scientific correctness on numerically unstable expressions.",
        "Results reproduce across GPU architectures.",
        "ArrayPull is ready for an ICLR systems performance claim.",
    ]
    base_blocking_failures = [
        "JAX/XLA is 15.6x-19.0x faster end to end on the matched fixed-topology LM rows.",
        "Only one fused EML formula family is benchmarked; three distinct fused families are required.",
        f"Fresh heterogeneous ArrayPull compilation amortizes only after roughly {crossover:,.0f} population evaluations; no tested reuse row wins within the configured 512-evaluation horizon.",
        "Signature-specialized and adaptive hot/cold execution are unimplemented.",
        "The worst-case-enriched FP32 audit finds finite but numerically unstable expressions with algebraically cancelling parameters; unconditional scientific correctness is not established.",
    ]
    decision = {
        "paper_ready": False,
        "same_algorithm_pytorch_gate_passed": same_pytorch_rows_pass,
        "strongest_baseline_gate_passed": strongest_baseline_rows_pass,
        "canonical_environment_passed": bool(
            evidence["environment_validation"]["passed"]
        ),
        "test_suite_passed": test_suite_passed,
        "bounded_heterogeneous_correctness_passed": (
            bounded_heterogeneous_correctness
        ),
        "unconditional_fp32_scientific_correctness_passed": (
            unconditional_fp32_correctness
        ),
        "correctness_passed": (
            test_suite_passed and unconditional_fp32_correctness
        ),
        "mixed_formula_correctness_passed": scope["randomized_native_formulas_tested"] >= 25,
        "fused_formula_families": scope["fused_formula_families"],
        "gpu_architectures_tested": scope["gpu_architectures"],
        "real_workloads_tested": scope["real_workloads"],
        "structural_search_implemented": bool(
            scope["structural_search_implemented"]
        ),
        "controlled_host_search_measured": controlled_host_search_measured,
        "controlled_host_time_to_equation_measured": (
            literal_wall_time_to_equation_measured
        ),
        "decision_path_accounted_time_to_equation_measured": (
            decision_path_accounted_time_measured
        ),
        "time_to_equation_measured": literal_wall_time_to_equation_measured,
        "time_to_equation_clock_basis": (
            "literal_end_to_end_wall"
            if literal_wall_time_to_equation_measured
            else "not_measured"
        ),
        "decision_path_time_to_equation_clock_basis": (
            "accounted_decision_path"
        ),
        "literal_end_to_end_wall_time_measured": (
            literal_wall_time_to_equation_measured
        ),
        "literal_end_to_end_wall_time_to_equation_measured": (
            literal_wall_time_to_equation_measured
        ),
        "controlled_live_search_protocol_complete": (
            controlled_protocol_complete
        ),
        "live_search_timing_evidence_scope": live_decision.get(
            "timing_evidence_scope",
            {
                "clock": "accounted_decision_path",
                "legacy_schema_fallback": True,
            },
        ),
        "arraypull_cold_repeated_cold_runs_measured": bool(
            live_decision.get(
                "arraypull_cold_repeated_cold_runs_measured", False
            )
        ),
        "hybrid_xla_elite_compile_included_in_accounted_clock": bool(
            live_decision.get(
                "hybrid_xla_elite_compile_included_in_accounted_clock",
                False,
            )
        ),
        "live_search_application_gate_passed": bool(
            live_decision["application_gate_passed"]
        ),
        "algorithmic_lookahead_application_gate_passed": bool(
            live_decision["algorithmic_lookahead_application_gate_passed"]
        ),
        "algorithmic_candidate_budget_recovery_supported": bool(
            live_decision["algorithmic_candidate_budget_recovery_supported"]
        ),
        "arraypull_cold_application_gate_passed": bool(
            live_decision["arraypull_cold_application_gate_passed"]
        ),
        "mature_symbolic_regression_baseline_included": bool(
            live_decision["mature_symbolic_regression_baseline_included"]
        ),
        "second_gpu_architecture_included": bool(
            live_decision["second_gpu_architecture_included"]
        ),
        "main_track_scientific_gate_passed": bool(
            live_decision["main_track_scientific_gate_passed"]
        ),
        "fused_heterogeneous_statistics_engine": bool(
            scope["fused_heterogeneous_statistics_engine"]
        ),
        "ranking_fidelity_gate_passed": ranking_gate_passed,
        "equal_time_systems_gate_passed": equal_time_systems_gate_passed,
        "historical_continuation_host_search_authorized": (
            historical_host_authorization
        ),
        "controlled_host_search_experiment_justified": ranking_gate_passed,
        "host_search_integration_authorized": ranking_gate_passed,
        "arraypull_specific_equal_time_claim_authorized": (
            arraypull_equal_time_authorized
        ),
        "supported_claims": [
            *base_supported_claims,
            *_live_supported_claims(live_decision),
        ],
        "unsupported_claims": [
            *base_unsupported_claims,
            *_live_unsupported_claims(live_decision),
        ],
        "blocking_failures": [
            *base_blocking_failures,
            *live_decision["blocking_failures"],
        ],
    }
    if not decision["canonical_environment_passed"]:
        decision["blocking_failures"].insert(
            0, "The active environment does not match the exact canonical lock."
        )
    write_json(ROOT / str(cfg.output.evidence), evidence)
    write_json(ROOT / str(cfg.output.decision), decision)
    identity_decision = {
        "recommended_identity": (
            "CurvSift uses Gauss-Newton lookahead to rank symbolic programs by "
            "post-refinement potential; ArrayPull is its fused "
            "sufficient-statistics backend."
        ),
        "paper_title_candidate": (
            "Rank Before You Refine: "
            "Gauss-Newton Lookahead for Symbolic Program Selection"
        ),
        "paper_ready": False,
        "scientific_ranking_hypothesis_supported": decision[
            "ranking_fidelity_gate_passed"
        ],
        "arraypull_equal_time_systems_advantage_supported": decision[
            "arraypull_specific_equal_time_claim_authorized"
        ],
        "time_to_equation_supported": False,
        "controlled_host_accounted_time_to_equation_supported": bool(
            decision[
                "decision_path_accounted_time_to_equation_measured"
            ]
            and decision["algorithmic_lookahead_application_gate_passed"]
        ),
        "decision_path_accounted_time_to_equation_measured": decision[
            "decision_path_accounted_time_to_equation_measured"
        ],
        "time_to_equation_measured": decision[
            "time_to_equation_measured"
        ],
        "time_to_equation_scope": (
            "predeclared accounted decision-path clock in the configured "
            "controlled host only; not literal end-to-end wall time, and no "
            "mature symbolic-regression baseline or second GPU architecture"
        ),
        "literal_end_to_end_wall_time_measured": decision[
            "literal_end_to_end_wall_time_measured"
        ],
        "literal_end_to_end_wall_time_to_equation_measured": decision[
            "literal_end_to_end_wall_time_to_equation_measured"
        ],
        "controlled_host_time_to_equation_measured": decision[
            "controlled_host_time_to_equation_measured"
        ],
        "live_search_timing_evidence_scope": decision[
            "live_search_timing_evidence_scope"
        ],
        "controlled_host_application_gate_passed": decision[
            "live_search_application_gate_passed"
        ],
        "main_track_scientific_gate_passed": decision[
            "main_track_scientific_gate_passed"
        ],
        "mature_symbolic_regression_baseline_included": decision[
            "mature_symbolic_regression_baseline_included"
        ],
        "historical_continuation_host_search_authorized": (
            decision["historical_continuation_host_search_authorized"]
        ),
        "controlled_host_search_experiment_justified": decision[
            "controlled_host_search_experiment_justified"
        ],
        "host_search_integration_authorized": decision[
            "host_search_integration_authorized"
        ],
        "arraypull_specific_equal_time_claim_authorized": decision[
            "arraypull_specific_equal_time_claim_authorized"
        ],
        "strongest_positive_result": {
            "top_decile_recall_gain_median": ranking["aggregate"][
                "top_recall_gain"
            ]["median"],
            "top_decile_recall_gain_ci95": [
                ranking["aggregate"]["top_recall_gain"][
                    "bootstrap_median_95pct"
                ]["low"],
                ranking["aggregate"]["top_recall_gain"][
                    "bootstrap_median_95pct"
                ]["high"],
            ],
            "kendall_gain_median": ranking["aggregate"]["kendall_gain"][
                "median"
            ],
            "elite_reference_recall_gain_median": ranking["aggregate"][
                "elite_reference_recall_gain"
            ]["median"],
            "target_best_rank_improvement_median": ranking["aggregate"][
                "target_best_rank_improvement"
            ]["median"],
            "target_best_rank_improvement_ci95": [
                ranking["aggregate"]["target_best_rank_improvement"][
                    "bootstrap_median_95pct"
                ]["low"],
                ranking["aggregate"]["target_best_rank_improvement"][
                    "bootstrap_median_95pct"
                ]["high"],
            ],
            "controlled_live_search": {
                "run_id": live_search["run_id"],
                "paired_runs": live_search["paired_analysis"]["paired_runs"],
                "minimum_seeds_per_family": live_search["paired_analysis"][
                    "minimum_seeds_per_family"
                ],
                "passing_arms": live_decision["passing_arms"],
                "application_gate_passed": live_decision[
                    "application_gate_passed"
                ],
                "decision_path_accounted_time_to_equation_measured": (
                    decision_path_accounted_time_measured
                ),
                "literal_end_to_end_wall_time_to_equation_measured": (
                    literal_wall_time_to_equation_measured
                ),
                "timing_evidence_scope": decision[
                    "live_search_timing_evidence_scope"
                ],
                "algorithmic_candidate_budget_recovery_supported": (
                    live_decision[
                        "algorithmic_candidate_budget_recovery_supported"
                    ]
                ),
                "xla_gn_candidate_budget_recovery_rate_gain": live_search[
                    "paired_analysis"
                ]["comparisons_against_raw"]["xla_gn"]["paired_intervals"][
                    "candidate_budget_recovery_rate_gain"
                ],
            },
        },
        "decisive_negative_result": {
            "fresh_arraypull_compile_seconds": structural["compile_seconds"][
                "arraypull"
            ],
            "fresh_jax_compile_seconds": structural["compile_seconds"]["jax"],
            "median_crossover_population_evaluations": structural["decision"][
                "median_compile_amortization_population_evaluations"
            ],
            "arraypull_winning_rows_at_512_evaluations": structural[
                "decision"
            ]["winning_reuse_rows_at_ceiling"],
        },
        "next_claim_gate": (
            "Compare the controlled-host result with a mature symbolic-regression "
            "baseline and reproduce it on a second GPU architecture. In parallel, "
            "detect or safely handle unstable finite FP32 programs. ArrayPull-"
            "specific equal-time superiority remains blocked because the compile-"
            "charged arm did not clear the live-search application gate."
        ),
        "blocking_failures": decision["blocking_failures"],
    }
    write_json(ROOT / str(cfg.output.identity_decision), identity_decision)
    _update_gpu_gate_decisions(evidence, decision)
    print(ROOT / str(cfg.output.evidence))
    print(ROOT / str(cfg.output.decision))


if __name__ == "__main__":
    main()
