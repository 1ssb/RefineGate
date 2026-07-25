#!/usr/bin/env python
"""Measure the compile-amortization boundary for heterogeneous lookahead."""

from __future__ import annotations

import dataclasses
import math
import os
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
_CREATED_TRITON_CACHE = "TRITON_CACHE_DIR" not in os.environ
if _CREATED_TRITON_CACHE:
    os.environ["TRITON_CACHE_DIR"] = tempfile.mkdtemp(
        prefix="arraypull-amortization-triton-"
    )

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

import arraypull as ap
from arraypull.search.lookahead import gauss_newton_lookahead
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


def _mapping(config: DictConfig) -> dict[str, Any]:
    value = OmegaConf.to_container(config, resolve=True)
    assert isinstance(value, dict)
    return value


def _candidate_experiment(
    experiment: dict[str, Any],
    pool: dict[str, Any],
) -> dict[str, Any]:
    return {
        "population": int(experiment["pool_batch_size"]),
        "train_samples": int(experiment["samples"]),
        "validation_samples": int(experiment["samples"]),
        "parameter_slots": int(experiment["parameter_slots"]),
        "variables": list(experiment["variables"]),
        "max_nodes": int(experiment["max_nodes"]),
        "max_stack": int(experiment["max_stack"]),
        "random_depth": int(experiment["random_depth"]),
        "initial_parameter_range": list(
            experiment["initial_parameter_range"]
        ),
        "category_fractions": dict(pool["category_fractions"]),
        "noise": float(pool["noise"]),
    }


def _unique_ir_pool(
    equation: dict[str, Any],
    experiment: dict[str, Any],
    pool: dict[str, Any],
) -> tuple[list[ap.NativeExpressionIR], CandidateBank, int]:
    required = int(experiment["population"])
    unique: dict[str, ap.NativeExpressionIR] = {}
    template: CandidateBank | None = None
    attempts = 0
    candidate_experiment = _candidate_experiment(experiment, pool)
    while len(unique) < required and attempts < int(
        experiment["pool_max_attempts"]
    ):
        bank = build_candidate_bank(
            equation,
            candidate_experiment,
            seed=int(experiment["seed"]) + 7919 * attempts,
        )
        if template is None:
            template = bank
        for signature, ir in zip(
            bank.batch.signatures,
            bank.batch.irs,
            strict=True,
        ):
            unique.setdefault(signature, ir)
        attempts += 1
    if template is None or len(unique) < required:
        raise RuntimeError(
            f"generated {len(unique)} unique signatures, required {required}"
        )
    irs = list(unique.values())
    rng = random.Random(int(experiment["seed"]) ^ 0x71A5)
    rng.shuffle(irs)
    return irs[:required], template, attempts


def _controlled_bank(
    ir_pool: list[ap.NativeExpressionIR],
    template: CandidateBank,
    experiment: dict[str, Any],
    *,
    reuse_ratio: int,
) -> CandidateBank:
    population = int(experiment["population"])
    if population % reuse_ratio:
        raise ValueError("population must be divisible by every reuse ratio")
    signatures = population // reuse_ratio
    selected = ir_pool[:signatures]
    irs = [
        selected[signature_index]
        for signature_index in range(signatures)
        for _ in range(reuse_ratio)
    ]
    rng = np.random.default_rng(
        int(experiment["seed"]) + 104729 * int(reuse_ratio)
    )
    permutation = rng.permutation(population)
    irs = [irs[int(index)] for index in permutation]
    lower, upper = map(float, experiment["initial_parameter_range"])
    parameters = torch.tensor(
        rng.uniform(
            lower,
            upper,
            size=(population, int(experiment["parameter_slots"])),
        ),
        dtype=torch.float32,
    )
    batch = ap.ProgramBatch.from_irs(
        irs,
        parameters,
        max_nodes=int(experiment["max_nodes"]),
        max_stack=int(experiment["max_stack"]),
        parameter_slots=int(experiment["parameter_slots"]),
    )
    if batch.unique_signatures != signatures:
        raise AssertionError(
            f"expected {signatures} signatures, got {batch.unique_signatures}"
        )
    return dataclasses.replace(
        template,
        batch=batch,
        categories=("controlled",) * population,
        target_structure_mask=torch.zeros(population, dtype=torch.bool),
    )


def _torch_block(_result: Any) -> None:
    torch.cuda.synchronize()


def _jax_block(result: tuple[Any, ...]) -> None:
    result[3].block_until_ready()


def _timed_pair(
    methods: dict[str, tuple[Callable[[], Any], Callable[[Any], None]]],
    *,
    warmups: int,
    repeats: int,
    seed: int,
) -> tuple[dict[str, list[float]], dict[str, Any]]:
    for _ in range(warmups):
        for function, blocker in methods.values():
            result = function()
            blocker(result)
    samples = {name: [] for name in methods}
    latest: dict[str, Any] = {}
    names = list(methods)
    rng = random.Random(seed)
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


def _ratio_interval(
    arraypull_samples: list[float],
    jax_samples: list[float],
    *,
    arraypull_compile: float,
    jax_compile: float,
    invocations: int,
    seed: int,
    resamples: int,
) -> dict[str, float | int]:
    rng = np.random.default_rng(seed)
    arraypull = np.asarray(arraypull_samples, dtype=np.float64)
    jax = np.asarray(jax_samples, dtype=np.float64)
    ratios = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        ap_median = float(
            np.median(rng.choice(arraypull, size=arraypull.size, replace=True))
        )
        jax_median = float(
            np.median(rng.choice(jax, size=jax.size, replace=True))
        )
        ratios[index] = (
            jax_compile + invocations * jax_median
        ) / (
            arraypull_compile + invocations * ap_median
        )
    return {
        "median": float(np.median(ratios)),
        "low": float(np.quantile(ratios, 0.025)),
        "high": float(np.quantile(ratios, 0.975)),
        "resamples": int(resamples),
    }


def _peak_allocated(function: Callable[[], Any]) -> int:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    result = function()
    torch.cuda.synchronize()
    return int(torch.cuda.max_memory_allocated())


def _run_row(
    bank: CandidateBank,
    runtime: JaxHeterogeneousRuntime,
    cfg: DictConfig,
    experiment: dict[str, Any],
    *,
    reuse_ratio: int,
    compile_seconds: dict[str, float],
) -> dict[str, Any]:
    lookahead = _mapping(cfg.lookahead)
    cuda_bank = bank.to("cuda")
    jax_bank = jax_inputs(bank)
    jax_bank.parameters.block_until_ready()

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

    def jax_call():
        return runtime.one_step(*jax_bank.one_step_arguments())

    samples, latest = _timed_pair(
        {
            "arraypull_generic": (arraypull_call, _torch_block),
            "jax_xla_padded": (jax_call, _jax_block),
        },
        warmups=int(experiment["warmup_runs"]),
        repeats=int(experiment["measured_repeats"]),
        seed=int(experiment["seed"]) + reuse_ratio,
    )
    arraypull_scores = (
        latest["arraypull_generic"].scores.detach().cpu().numpy()
    )
    jax_scores = np.asarray(latest["jax_xla_padded"][3])
    agreement = ranking_metrics(
        arraypull_scores,
        jax_scores,
        top_fraction=0.10,
    )
    timing = {
        name: {
            **robust_summary(values),
            "bootstrap_median_95pct": bootstrap_median_ci(
                values,
                seed=int(experiment["seed"]) ^ (reuse_ratio + index),
                resamples=int(experiment["bootstrap_resamples"]),
            ),
        }
        for index, (name, values) in enumerate(samples.items())
    }
    ap_median = float(timing["arraypull_generic"]["median"])
    jax_median = float(timing["jax_xla_padded"]["median"])
    runtime_advantage = jax_median - ap_median
    compile_delta = (
        float(compile_seconds["arraypull"])
        - float(compile_seconds["jax"])
    )
    crossover = (
        max(0.0, compile_delta) / runtime_advantage
        if runtime_advantage > 0
        else math.inf
    )
    projections = []
    for invocations in experiment["invocation_counts"]:
        invocations = int(invocations)
        ratio_ci = _ratio_interval(
            samples["arraypull_generic"],
            samples["jax_xla_padded"],
            arraypull_compile=float(compile_seconds["arraypull"]),
            jax_compile=float(compile_seconds["jax"]),
            invocations=invocations,
            seed=int(experiment["seed"]) + reuse_ratio * 10000 + invocations,
            resamples=int(experiment["bootstrap_resamples"]),
        )
        projections.append(
            {
                "population_evaluations": invocations,
                "effective_reuse": reuse_ratio * invocations,
                "arraypull_total_seconds": (
                    float(compile_seconds["arraypull"])
                    + invocations * ap_median
                ),
                "jax_total_seconds": (
                    float(compile_seconds["jax"])
                    + invocations * jax_median
                ),
                "jax_over_arraypull_total_time_ratio": (
                    float(compile_seconds["jax"])
                    + invocations * jax_median
                )
                / (
                    float(compile_seconds["arraypull"])
                    + invocations * ap_median
                ),
                "ratio_bootstrap_95pct": ratio_ci,
            }
        )
    return {
        "reuse_ratio": int(reuse_ratio),
        "programs": bank.batch.programs,
        "unique_signatures": bank.batch.unique_signatures,
        "signature_entropy": bank.batch.signature_entropy,
        "warm_timing": timing,
        "warm_jax_over_arraypull_ratio": jax_median / ap_median,
        "compile_amortization_population_evaluations": crossover,
        "compile_inclusive_projections": projections,
        "agreement": dataclasses.asdict(agreement),
        "peak_allocated_bytes": {
            "arraypull_generic": _peak_allocated(arraypull_call),
            "jax_xla_padded_static_temp": runtime.one_step_memory_analysis.get(
                "temp_size_in_bytes"
            ),
        },
        "raw_timing_samples": samples,
    }


@hydra.main(
    version_base=None,
    config_path="config",
    config_name="structural_amortization",
)
def main(cfg: DictConfig) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    experiment = _mapping(cfg.experiment)
    pool = _mapping(cfg.candidate_pool)
    equation = _mapping(cfg.equation)
    lookahead = _mapping(cfg.lookahead)
    reference = _mapping(cfg.reference)
    reuse_ratios = [int(value) for value in experiment["reuse_ratios"]]
    if any(int(experiment["population"]) % value for value in reuse_ratios):
        raise ValueError("all reuse ratios must divide the configured population")

    run_id = utc_stamp("structural_amortization")
    output = ROOT / str(cfg.output.directory) / run_id
    output.mkdir(parents=True, exist_ok=True)
    (output / "resolved_config.yaml").write_text(
        OmegaConf.to_yaml(cfg, resolve=True),
        encoding="utf-8",
    )

    pool_started = time.perf_counter()
    ir_pool, template, pool_attempts = _unique_ir_pool(
        equation,
        experiment,
        pool,
    )
    pool_seconds = time.perf_counter() - pool_started
    first_bank = _controlled_bank(
        ir_pool,
        template,
        experiment,
        reuse_ratio=reuse_ratios[0],
    )
    first_cuda = first_bank.to("cuda")
    torch.cuda.synchronize()
    arraypull_compile_started = time.perf_counter()
    first_arraypull = gauss_newton_lookahead(
        first_cuda.batch,
        first_cuda.X_train,
        first_cuda.y_train,
        engine="triton",
        damping=float(lookahead["damping"]),
        diagonal_scaling=bool(lookahead["diagonal_scaling"]),
        scale_floor=float(lookahead["scale_floor"]),
        max_step_norm=float(lookahead["max_step_norm"]),
        max_abs_parameter=float(lookahead["max_abs_parameter"]),
        complexity_weight=float(lookahead["complexity_weight"]),
    )
    torch.cuda.synchronize()
    arraypull_compile_seconds = (
        time.perf_counter() - arraypull_compile_started
    )
    del first_arraypull

    first_jax = jax_inputs(first_bank)
    runtime = build_jax_runtime(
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
    compile_seconds = {
        "arraypull": arraypull_compile_seconds,
        "jax": runtime.one_step_compile_seconds,
    }

    rows = []
    for reuse_ratio in reuse_ratios:
        bank = _controlled_bank(
            ir_pool,
            template,
            experiment,
            reuse_ratio=reuse_ratio,
        )
        row = _run_row(
            bank,
            runtime,
            cfg,
            experiment,
            reuse_ratio=reuse_ratio,
            compile_seconds=compile_seconds,
        )
        rows.append(row)
        print(
            f"rho={reuse_ratio}: warm JAX/ArrayPull="
            f"{row['warm_jax_over_arraypull_ratio']:.3f}x, "
            f"crossover={row['compile_amortization_population_evaluations']:.1f}"
        )

    ceiling = int(experiment["realistic_invocation_ceiling"])
    ceiling_results = []
    for row in rows:
        projection = next(
            item
            for item in row["compile_inclusive_projections"]
            if int(item["population_evaluations"]) == ceiling
        )
        ceiling_results.append(
            float(projection["jax_over_arraypull_total_time_ratio"])
        )
    winning_rows = sum(value >= 1.0 for value in ceiling_results)
    decision = {
        "structural_amortization_gate_passed": (
            winning_rows > len(rows) / 2
        ),
        "realistic_invocation_ceiling": ceiling,
        "winning_reuse_rows_at_ceiling": winning_rows,
        "reuse_rows_tested": len(rows),
        "median_compile_amortization_population_evaluations": float(
            np.median(
                [
                    row["compile_amortization_population_evaluations"]
                    for row in rows
                ]
            )
        ),
        "median_warm_jax_over_arraypull_ratio": float(
            np.median(
                [row["warm_jax_over_arraypull_ratio"] for row in rows]
            )
        ),
        "signature_specialization_implemented": False,
        "adaptive_schedule_implemented": False,
        "blocking_failures": [],
    }
    if not decision["structural_amortization_gate_passed"]:
        decision["blocking_failures"].append(
            "Fresh ArrayPull compilation did not amortize within the configured realistic search horizon."
        )
    decision["blocking_failures"].append(
        "Signature-specialized and adaptive hot/cold execution remain unimplemented; no specialization claim is supported."
    )
    payload = {
        "run_id": run_id,
        "environment": environment_snapshot(),
        "experiment": experiment,
        "compile_seconds": compile_seconds,
        "candidate_pool": {
            "generation_seconds": pool_seconds,
            "attempts": pool_attempts,
            "unique_signatures": len(ir_pool),
        },
        "rows": rows,
        "decision": decision,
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
