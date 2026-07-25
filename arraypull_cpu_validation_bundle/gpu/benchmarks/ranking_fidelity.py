#!/usr/bin/env python
"""Bounded ranking-fidelity falsification experiment."""

from __future__ import annotations

import dataclasses
import math
import os
import random
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
_CREATED_TRITON_CACHE = "TRITON_CACHE_DIR" not in os.environ
if _CREATED_TRITON_CACHE:
    os.environ["TRITON_CACHE_DIR"] = tempfile.mkdtemp(
        prefix="arraypull-ranking-triton-"
    )

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from arraypull.kernels.heterogeneous_stats import heterogeneous_normal_equations
from arraypull.search.lookahead import (
    adam_lookahead,
    gauss_newton_lookahead,
    raw_scores,
)
from arraypull.search.ranking import ranking_metrics
from gpu.benchmarks.candidate_bank import CandidateBank, build_candidate_bank
from gpu.benchmarks.high_budget_reference import (
    JaxHeterogeneousRuntime,
    build_jax_runtime,
    jax_inputs,
)
from gpu.common import (
    bootstrap_median_ci,
    environment_snapshot,
    robust_summary,
    utc_stamp,
    write_json,
)


def _active_experiment(cfg: DictConfig) -> dict[str, Any]:
    experiment = OmegaConf.to_container(cfg.experiment, resolve=True)
    assert isinstance(experiment, dict)
    if experiment["quick"]:
        quick = OmegaConf.to_container(cfg.quick, resolve=True)
        assert isinstance(quick, dict)
        experiment.update(
            {
                key: value
                for key, value in quick.items()
                if key != "full_steps"
            }
        )
    return experiment


def _reference_settings(cfg: DictConfig, experiment: dict[str, Any]) -> dict[str, Any]:
    settings = OmegaConf.to_container(cfg.reference, resolve=True)
    assert isinstance(settings, dict)
    if experiment["quick"]:
        settings["full_steps"] = int(cfg.quick.full_steps)
    return settings


def _equations(cfg: DictConfig, names: list[str]) -> list[dict[str, Any]]:
    selected = set(names)
    equations = OmegaConf.to_container(cfg.equations, resolve=True)
    assert isinstance(equations, list)
    result = [
        equation
        for equation in equations
        if isinstance(equation, dict) and equation["name"] in selected
    ]
    missing = selected - {str(equation["name"]) for equation in result}
    if missing:
        raise ValueError(f"unknown equation names: {sorted(missing)}")
    return result


def _block_jax(output: tuple[Any, ...], index: int) -> None:
    output[index].block_until_ready()


def _timed_methods(
    methods: dict[str, tuple[Callable[[], Any], Callable[[Any], None]]],
    *,
    warmups: int,
    repeats: int,
    seed: int,
) -> tuple[dict[str, list[float]], dict[str, Any]]:
    for function, blocker in methods.values():
        result = function()
        blocker(result)
    for _ in range(max(0, warmups - 1)):
        for function, blocker in methods.values():
            result = function()
            blocker(result)

    rng = random.Random(int(seed))
    samples = {name: [] for name in methods}
    latest: dict[str, Any] = {}
    names = list(methods)
    for _ in range(repeats):
        order = names[:]
        rng.shuffle(order)
        for name in order:
            function, blocker = methods[name]
            started = time.perf_counter()
            result = function()
            blocker(result)
            samples[name].append(time.perf_counter() - started)
            latest[name] = result
    return samples, latest


def _torch_block(_result: Any) -> None:
    torch.cuda.synchronize()


def _numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()


def _metrics(
    score: np.ndarray,
    reference: np.ndarray,
    bank: CandidateBank,
    *,
    top_fraction: float,
    elite_fraction: float,
) -> dict[str, Any]:
    top = ranking_metrics(
        score,
        reference,
        top_fraction=top_fraction,
        target_mask=_numpy(bank.target_structure_mask),
    )
    elite = ranking_metrics(
        score,
        reference,
        top_fraction=elite_fraction,
        target_mask=_numpy(bank.target_structure_mask),
    )
    return {
        **dataclasses.asdict(top),
        "elite_fraction": float(elite_fraction),
        "elite_reference_recall": elite.top_recall,
        "elite_false_discard_rate": elite.false_discard_rate,
    }


def _hybrid_scores(
    approximate: np.ndarray,
    reference: np.ndarray,
    elite_fraction: float,
) -> np.ndarray:
    keep = max(1, int(math.ceil(approximate.size * elite_fraction)))
    safe = np.where(np.isfinite(approximate), approximate, np.inf)
    selected = np.argsort(safe, kind="stable")[:keep]
    hybrid = np.full_like(reference, np.inf)
    hybrid[selected] = reference[selected]
    return hybrid


def _peak_allocated(function: Callable[[], Any]) -> int:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    result = function()
    _torch_block(result)
    return int(torch.cuda.max_memory_allocated())


def _run_bank(
    bank: CandidateBank,
    runtime: JaxHeterogeneousRuntime,
    cfg: DictConfig,
    experiment: dict[str, Any],
    *,
    record_seed: int,
) -> dict[str, Any]:
    lookahead = OmegaConf.to_container(cfg.lookahead, resolve=True)
    assert isinstance(lookahead, dict)
    device_started = time.perf_counter()
    cuda_bank = bank.to("cuda")
    torch.cuda.synchronize()
    arraypull_staging_seconds = time.perf_counter() - device_started
    jax_started = time.perf_counter()
    jax_bank = jax_inputs(bank)
    jax_bank.parameters.block_until_ready()
    jax_staging_seconds = time.perf_counter() - jax_started

    def raw_call():
        return raw_scores(
            cuda_bank.batch,
            cuda_bank.X_train,
            cuda_bank.y_train,
            engine="triton",
            complexity_weight=float(lookahead["complexity_weight"]),
        )

    def adam_call():
        return adam_lookahead(
            cuda_bank.batch,
            cuda_bank.X_train,
            cuda_bank.y_train,
            engine="triton",
            learning_rate=float(lookahead["adam_learning_rate"]),
            max_abs_parameter=float(lookahead["max_abs_parameter"]),
            complexity_weight=float(lookahead["complexity_weight"]),
        )

    def arraypull_call():
        return gauss_newton_lookahead(
            cuda_bank.batch,
            cuda_bank.X_train,
            cuda_bank.y_train,
            engine="triton",
            damping=float(lookahead["damping"]),
            diagonal_scaling=bool(lookahead["diagonal_scaling"]),
            scale_floor=float(lookahead["scale_floor"]),
            max_step_norm=float(lookahead["max_step_norm"]),
            max_abs_parameter=float(lookahead["max_abs_parameter"]),
            complexity_weight=float(lookahead["complexity_weight"]),
        )

    methods = {
        "raw_mse": (raw_call, _torch_block),
        "one_adam": (adam_call, _torch_block),
        "arraypull_gn": (arraypull_call, _torch_block),
        "jax_gn": (
            lambda: runtime.one_step(*jax_bank.one_step_arguments()),
            lambda output: _block_jax(output, 3),
        ),
        "jax_full": (
            lambda: runtime.full_refine(*jax_bank.full_arguments()),
            lambda output: _block_jax(output, 2),
        ),
    }
    timing_samples, outputs = _timed_methods(
        methods,
        warmups=int(experiment["warmup_runs"]),
        repeats=int(experiment["measured_repeats"]),
        seed=int(record_seed),
    )

    raw_score = _numpy(outputs["raw_mse"][0])
    adam_score = _numpy(outputs["one_adam"].scores)
    arraypull_result = outputs["arraypull_gn"]
    arraypull_score = _numpy(arraypull_result.scores)
    gradient_norm = _numpy(
        torch.linalg.vector_norm(arraypull_result.gradient, dim=1)
    )
    complexity_penalty = float(lookahead["complexity_weight"]) * _numpy(
        cuda_bank.batch.complexities
    )
    jax_score = np.asarray(outputs["jax_gn"][3]) + complexity_penalty
    reference = np.asarray(outputs["jax_full"][2])
    target_mask = _numpy(cuda_bank.target_structure_mask)
    scorers = {
        "raw_mse": raw_score,
        "gradient_norm": gradient_norm,
        "one_adam": adam_score,
        "arraypull_gn": arraypull_score,
        "jax_gn": jax_score,
        "jax_full": reference,
        "raw_plus_xla_elite": _hybrid_scores(
            raw_score, reference, float(experiment["elite_fraction"])
        ),
        "arraypull_plus_xla_elite": _hybrid_scores(
            arraypull_score, reference, float(experiment["elite_fraction"])
        ),
    }
    metrics = {
        name: _metrics(
            scores,
            reference,
            cuda_bank,
            top_fraction=float(experiment["top_fraction"]),
            elite_fraction=float(experiment["elite_fraction"]),
        )
        for name, scores in scorers.items()
    }
    finite_pair = np.isfinite(arraypull_score) & np.isfinite(jax_score)
    relative_difference = np.abs(arraypull_score[finite_pair] - jax_score[finite_pair]) / np.maximum(
        np.maximum(
            np.abs(arraypull_score[finite_pair]),
            np.abs(jax_score[finite_pair]),
        ),
        1.0,
    )
    cross_framework_ranking = ranking_metrics(
        arraypull_score,
        jax_score,
        top_fraction=float(experiment["top_fraction"]),
    )
    competitive_keep = max(
        1, int(math.ceil(jax_score.size * float(experiment["elite_fraction"])))
    )
    competitive_indices = np.argsort(
        np.where(np.isfinite(jax_score), jax_score, np.inf),
        kind="stable",
    )[:competitive_keep]
    competitive_pair = finite_pair[competitive_indices]
    competitive_relative = (
        np.abs(
            arraypull_score[competitive_indices][competitive_pair]
            - jax_score[competitive_indices][competitive_pair]
        )
        / np.maximum(
            np.maximum(
                np.abs(arraypull_score[competitive_indices][competitive_pair]),
                np.abs(jax_score[competitive_indices][competitive_pair]),
            ),
            1.0,
        )
    )
    max_trial_difference = (
        float(np.max(np.abs(arraypull_score[finite_pair] - jax_score[finite_pair])))
        if np.any(finite_pair)
        else math.nan
    )
    timing = {
        name: {
            **robust_summary(values),
            "bootstrap_median_95pct": bootstrap_median_ci(
                values,
                seed=int(record_seed) ^ 0xA531,
                resamples=int(experiment["bootstrap_resamples"]),
            ),
        }
        for name, values in timing_samples.items()
    }
    timing["gradient_norm"] = timing["raw_mse"]
    for name, metric in metrics.items():
        timing_name = name
        if name in {"raw_plus_xla_elite", "arraypull_plus_xla_elite"}:
            source = "raw_mse" if name.startswith("raw") else "arraypull_gn"
            timing_name = source
        elapsed = float(timing[timing_name]["median"])
        metric["top_recall_per_millisecond"] = (
            metric["top_recall"] / (elapsed * 1000.0)
            if elapsed > 0
            else math.nan
        )

    category_counts = Counter(bank.categories)
    return {
        "equation": bank.equation,
        "seed": bank.seed,
        "noise": float(torch.std(bank.y_train - _target_without_noise(bank))),
        "programs": bank.batch.programs,
        "train_samples": int(bank.X_train.shape[0]),
        "validation_samples": int(bank.X_validation.shape[0]),
        "parameter_slots": bank.batch.parameter_slots,
        "max_nodes": bank.batch.max_nodes,
        "max_stack": bank.batch.max_stack,
        "unique_signatures": bank.batch.unique_signatures,
        "reuse_ratio": bank.batch.reuse_ratio,
        "signature_entropy": bank.batch.signature_entropy,
        "category_counts": dict(sorted(category_counts.items())),
        "target_structure_candidates": int(np.sum(target_mask)),
        "staging_seconds": {
            "arraypull": arraypull_staging_seconds,
            "jax": jax_staging_seconds,
        },
        "timing": timing,
        "metrics": metrics,
        "agreement": {
            "finite_candidates": int(np.sum(finite_pair)),
            "max_arraypull_jax_trial_loss_difference": max_trial_difference,
            "median_relative_trial_loss_difference": (
                float(np.median(relative_difference))
                if relative_difference.size
                else math.nan
            ),
            "p99_relative_trial_loss_difference": (
                float(np.quantile(relative_difference, 0.99))
                if relative_difference.size
                else math.nan
            ),
            "max_relative_trial_loss_difference": (
                float(np.max(relative_difference))
                if relative_difference.size
                else math.nan
            ),
            "top_recall": cross_framework_ranking.top_recall,
            "kendall_tau": cross_framework_ranking.kendall_tau,
            "competitive_candidates": int(competitive_relative.size),
            "competitive_median_relative_difference": (
                float(np.median(competitive_relative))
                if competitive_relative.size
                else math.nan
            ),
            "competitive_p99_relative_difference": (
                float(np.quantile(competitive_relative, 0.99))
                if competitive_relative.size
                else math.nan
            ),
        },
        "peak_allocated_bytes": {
            "raw_mse": _peak_allocated(raw_call),
            "one_adam": _peak_allocated(adam_call),
            "arraypull_gn": _peak_allocated(arraypull_call),
        },
        "reference": {
            "finite_candidates": int(np.sum(np.isfinite(reference))),
            "best_validation_loss": float(np.min(reference)),
            "median_finite_validation_loss": (
                float(np.median(reference[np.isfinite(reference)]))
                if np.any(np.isfinite(reference))
                else math.inf
            ),
        },
        "_score_arrays": {
            **scorers,
            "target_structure_mask": target_mask,
            "initial_parameters": _numpy(cuda_bank.batch.parameters),
            "categories": np.asarray(bank.categories),
        },
    }


def _target_without_noise(bank: CandidateBank) -> torch.Tensor:
    program = __import__("arraypull").compile_formula(
        bank.true_ir,
        parameters=bank.true_parameters.reshape(1, -1),
        domain_mode="strict",
    )
    return program.evaluate(bank.X_train)[0]


def _paired_summary(
    records: list[dict[str, Any]],
    cfg: DictConfig,
    experiment: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    thresholds = OmegaConf.to_container(cfg.gate, resolve=True)
    assert isinstance(thresholds, dict)
    deltas: dict[str, list[float]] = defaultdict(list)
    family_values: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in records:
        raw = row["metrics"]["raw_mse"]
        arraypull = row["metrics"]["arraypull_gn"]
        values = {
            "top_recall_gain": arraypull["top_recall"] - raw["top_recall"],
            "kendall_gain": arraypull["kendall_tau"] - raw["kendall_tau"],
            "false_discard_relative_reduction": (
                (raw["false_discard_rate"] - arraypull["false_discard_rate"])
                / max(raw["false_discard_rate"], 1e-12)
            ),
        }
        for name, value in values.items():
            deltas[name].append(float(value))
            family_values[row["equation"]][name].append(float(value))

    paired = {
        name: {
            **robust_summary(values),
            "bootstrap_median_95pct": bootstrap_median_ci(
                values,
                seed=int(experiment["seed"]) ^ index,
                resamples=int(experiment["bootstrap_resamples"]),
            ),
        }
        for index, (name, values) in enumerate(sorted(deltas.items()))
    }
    family_decisions = {}
    for family, values in sorted(family_values.items()):
        medians = {
            name: float(np.median(samples)) for name, samples in values.items()
        }
        passes = (
            medians["top_recall_gain"]
            >= float(thresholds["top_recall_absolute_gain"])
            or medians["false_discard_relative_reduction"]
            >= float(thresholds["false_discard_relative_reduction"])
            or medians["kendall_gain"]
            >= float(thresholds["kendall_absolute_gain"])
        )
        family_decisions[family] = {**medians, "passes_metric_gate": passes}

    required_families = math.ceil(
        len(family_decisions) * float(thresholds["required_family_fraction"])
    )
    passing_families = sum(
        bool(row["passes_metric_gate"]) for row in family_decisions.values()
    )
    arraypull_times = [
        float(row["timing"]["arraypull_gn"]["median"]) for row in records
    ]
    jax_times = [float(row["timing"]["jax_gn"]["median"]) for row in records]
    systems_ratio = float(np.median(np.asarray(jax_times) / np.asarray(arraypull_times)))
    decision = {
        "ranking_fidelity_gate_passed": passing_families >= required_families,
        "equal_time_systems_gate_passed": systems_ratio >= 1.0,
        "continuation_gate_passed": (
            passing_families >= required_families and systems_ratio >= 1.0
        ),
        "passing_equation_families": passing_families,
        "required_equation_families": required_families,
        "equation_families_tested": len(family_decisions),
        "median_jax_over_arraypull_warm_time_ratio": systems_ratio,
        "thresholds": thresholds,
        "family_decisions": family_decisions,
        "blocking_failures": [],
    }
    if not decision["ranking_fidelity_gate_passed"]:
        decision["blocking_failures"].append(
            "Gauss-Newton lookahead did not clear the configured ranking-fidelity threshold across a majority of equation families."
        )
    if not decision["equal_time_systems_gate_passed"]:
        decision["blocking_failures"].append(
            "Matched JAX/XLA heterogeneous one-step scoring was faster in warm steady state."
        )
    return paired, decision


@hydra.main(
    version_base=None,
    config_path="config",
    config_name="ranking_fidelity",
)
def main(cfg: DictConfig) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    experiment = _active_experiment(cfg)
    reference = _reference_settings(cfg, experiment)
    equation_configs = _equations(
        cfg, [str(name) for name in experiment["equation_names"]]
    )
    lookahead = OmegaConf.to_container(cfg.lookahead, resolve=True)
    assert isinstance(lookahead, dict)

    run_id = utc_stamp("ranking_fidelity")
    output = ROOT / str(cfg.output.directory) / run_id
    output.mkdir(parents=True, exist_ok=True)
    (output / "scores").mkdir(parents=True, exist_ok=True)
    (output / "resolved_config.yaml").write_text(
        OmegaConf.to_yaml(cfg, resolve=True),
        encoding="utf-8",
    )

    first_experiment = dict(experiment)
    first_experiment["noise"] = float(experiment["noise_levels"][0])
    build_started = time.perf_counter()
    first_bank = build_candidate_bank(
        equation_configs[0],
        first_experiment,
        seed=int(experiment["seed"]) + int(experiment["bank_seeds"][0]),
    )
    first_build_seconds = time.perf_counter() - build_started
    first_cuda = first_bank.to("cuda")
    torch.cuda.synchronize()
    compile_started = time.perf_counter()
    heterogeneous_normal_equations(
        first_cuda.batch,
        first_cuda.X_train,
        first_cuda.y_train,
    )
    torch.cuda.synchronize()
    arraypull_compile_seconds = time.perf_counter() - compile_started

    first_jax = jax_inputs(first_bank)
    jax_runtime = build_jax_runtime(
        first_jax,
        max_stack=int(experiment["max_stack"]),
        parameter_slots=int(experiment["parameter_slots"]),
        full_steps=int(reference["full_steps"]),
        damping=float(lookahead["damping"]),
        diagonal_scaling=bool(lookahead["diagonal_scaling"]),
        scale_floor=float(lookahead["scale_floor"]),
        max_step_norm=float(lookahead["max_step_norm"]),
        max_abs_parameter=float(lookahead["max_abs_parameter"]),
        acceptance_threshold=float(reference["acceptance_threshold"]),
    )

    records: list[dict[str, Any]] = []
    total_started = time.perf_counter()
    for equation_index, equation in enumerate(equation_configs):
        for noise_index, noise in enumerate(experiment["noise_levels"]):
            active = dict(experiment)
            active["noise"] = float(noise)
            for seed_index, bank_seed in enumerate(experiment["bank_seeds"]):
                combined_seed = (
                    int(experiment["seed"])
                    + 100003 * equation_index
                    + 1009 * noise_index
                    + int(bank_seed)
                )
                if (
                    equation_index == 0
                    and noise_index == 0
                    and seed_index == 0
                ):
                    bank = first_bank
                    build_seconds = first_build_seconds
                else:
                    started = time.perf_counter()
                    bank = build_candidate_bank(
                        equation,
                        active,
                        seed=combined_seed,
                    )
                    build_seconds = time.perf_counter() - started
                row = _run_bank(
                    bank,
                    jax_runtime,
                    cfg,
                    experiment,
                    record_seed=combined_seed,
                )
                score_arrays = row.pop("_score_arrays")
                score_name = (
                    f"{bank.equation}-noise{float(noise):.3f}-seed{int(bank_seed)}.npz"
                )
                score_path = output / "scores" / score_name
                np.savez_compressed(score_path, **score_arrays)
                row["score_artifact"] = str(score_path.relative_to(ROOT))
                row["candidate_bank_build_seconds"] = build_seconds
                row["configured_noise"] = float(noise)
                records.append(row)
                print(
                    f"{bank.equation} noise={noise} seed={bank_seed}: "
                    f"raw recall={row['metrics']['raw_mse']['top_recall']:.3f}, "
                    f"ArrayPull recall={row['metrics']['arraypull_gn']['top_recall']:.3f}"
                )
    measured_seconds = time.perf_counter() - total_started
    paired, decision = _paired_summary(records, cfg, experiment)
    arraypull_total = arraypull_compile_seconds + sum(
        float(row["timing"]["arraypull_gn"]["median"]) for row in records
    )
    jax_total = jax_runtime.one_step_compile_seconds + sum(
        float(row["timing"]["jax_gn"]["median"]) for row in records
    )
    compile_inclusive_ratio = jax_total / arraypull_total
    median_arraypull_time = float(
        np.median(
            [row["timing"]["arraypull_gn"]["median"] for row in records]
        )
    )
    median_jax_time = float(
        np.median([row["timing"]["jax_gn"]["median"] for row in records])
    )
    compile_delta = arraypull_compile_seconds - jax_runtime.one_step_compile_seconds
    runtime_advantage = median_jax_time - median_arraypull_time
    crossover_population_evaluations = (
        max(0.0, compile_delta) / runtime_advantage
        if runtime_advantage > 0
        else math.inf
    )
    decision["compile_inclusive_jax_over_arraypull_time_ratio"] = (
        compile_inclusive_ratio
    )
    decision["compile_amortization_population_evaluations"] = (
        crossover_population_evaluations
    )
    decision["equal_time_systems_gate_passed"] = bool(
        decision["equal_time_systems_gate_passed"]
        and compile_inclusive_ratio >= 1.0
    )
    decision["continuation_gate_passed"] = bool(
        decision["ranking_fidelity_gate_passed"]
        and decision["equal_time_systems_gate_passed"]
    )
    if compile_inclusive_ratio < 1.0:
        decision["blocking_failures"].append(
            "Matched JAX/XLA one-step scoring was faster after including one compilation per padded shape."
        )
    decision.update(
        {
            "quick": bool(experiment["quick"]),
            "arraypull_compile_seconds": arraypull_compile_seconds,
            "jax_one_step_compile_seconds": jax_runtime.one_step_compile_seconds,
            "jax_full_compile_seconds": jax_runtime.full_refine_compile_seconds,
        }
    )
    payload = {
        "run_id": run_id,
        "environment": environment_snapshot(),
        "experiment": experiment,
        "reference": reference,
        "compile": {
            "arraypull_seconds": arraypull_compile_seconds,
            "jax_one_step_seconds": jax_runtime.one_step_compile_seconds,
            "jax_full_seconds": jax_runtime.full_refine_compile_seconds,
            "jax_one_step_memory_analysis": jax_runtime.one_step_memory_analysis,
            "jax_full_memory_analysis": jax_runtime.full_refine_memory_analysis,
        },
        "records": records,
        "paired_summary": paired,
        "decision": decision,
        "measured_loop_seconds": measured_seconds,
    }
    write_json(output / "raw.json", payload)
    write_json(output / "decision.json", decision)
    write_json(ROOT / str(cfg.output.decision), decision)
    if _CREATED_TRITON_CACHE:
        shutil.rmtree(os.environ["TRITON_CACHE_DIR"], ignore_errors=True)
    print(output / "raw.json")
    print(ROOT / str(cfg.output.decision))


if __name__ == "__main__":
    main()
