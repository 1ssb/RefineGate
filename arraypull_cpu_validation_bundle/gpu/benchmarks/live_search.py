#!/usr/bin/env python
"""Controlled six-arm generational structural-search experiment.

The host intentionally keeps structural variation independent of the target
and of every scoring engine.  Scorer trial parameters are selection signals
only; all arms receive the same birth-parameter stream and only selected
structures feed the next generation.
"""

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
from types import SimpleNamespace
from typing import Any, Callable, Sequence

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
_CREATED_TRITON_CACHE = "TRITON_CACHE_DIR" not in os.environ
if _CREATED_TRITON_CACHE:
    os.environ["TRITON_CACHE_DIR"] = tempfile.mkdtemp(
        prefix="arraypull-live-search-triton-"
    )

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hydra
import jax
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

import arraypull as ap
from arraypull.kernels.heterogeneous_stats import (
    heterogeneous_loss_gradient_reference,
    heterogeneous_loss_reference,
)
from arraypull.search import (
    BreedingConfig,
    CandidateGenome,
    RecoveryEvaluationError,
    SearchGrammar,
    SearchLimits,
    breed_next_generation,
    gauss_newton_lookahead,
    mark_target_equivalence,
    parameterized_symbolic_equivalence,
    random_initial_population,
    verify_exact_recovery,
)
from arraypull.search.ranking import ranking_metrics
from gpu.benchmarks.high_budget_reference import (
    JaxHeterogeneousRuntime,
    build_jax_runtime,
    jax_inputs,
)
from gpu.common import (
    environment_snapshot,
    robust_summary,
    utc_stamp,
    write_json,
)


@dataclasses.dataclass(frozen=True)
class SearchProblem:
    equation: str
    seed: int
    noise: float
    target_ir: ap.NativeExpressionIR
    true_parameters: torch.Tensor
    X_train: torch.Tensor
    y_train: torch.Tensor
    X_selection: torch.Tensor
    y_selection: torch.Tensor
    X_heldout: torch.Tensor
    y_heldout: torch.Tensor
    X_extrapolation: torch.Tensor
    y_extrapolation: torch.Tensor


@dataclasses.dataclass(frozen=True)
class RuntimeSet:
    score: JaxHeterogeneousRuntime
    audit_elite: JaxHeterogeneousRuntime
    hybrid_elite: JaxHeterogeneousRuntime
    compile: dict[str, Any]


@dataclasses.dataclass(frozen=True)
class ScoreResult:
    scores: np.ndarray
    timing: dict[str, Any]
    finite_candidates: int


@dataclasses.dataclass(frozen=True)
class EliteFitResult:
    population_indices: np.ndarray
    parameters: np.ndarray
    train_loss: np.ndarray
    selection_loss: np.ndarray
    heldout_relative_rmse: np.ndarray
    extrapolation_relative_rmse: np.ndarray
    complexities: np.ndarray
    fit_seconds: float
    staging_seconds: float
    audit_seconds: float
    recovery_prefilter_candidates: int
    symbolic_equivalent_candidates: int
    recovery_audits: tuple[dict[str, Any], ...]


def _mapping(value: DictConfig) -> dict[str, Any]:
    converted = OmegaConf.to_container(value, resolve=True)
    if not isinstance(converted, dict):
        raise TypeError("expected a mapping")
    return converted


def _active_configuration(
    cfg: DictConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    search = _mapping(cfg.search)
    refinement = _mapping(cfg.refinement)
    if bool(search["quick"]):
        quick = _mapping(cfg.quick)
        refinement["full_steps"] = int(quick["full_steps"])
        quick_search_keys = {
            "population",
            "candidate_budget_generations",
            "maximum_generations",
            "wall_time_budget_seconds",
            "train_samples",
            "selection_samples",
            "heldout_samples",
            "extrapolation_samples",
            "max_nodes",
            "max_stack",
            "initial_max_depth",
            "offspring_max_depth",
            "problem_seeds",
            "noise_levels",
            "equation_names",
            "scorer_timing_repeats",
            "bootstrap_resamples",
            "parent_pool_size",
            "audit_elite_size",
            "hybrid_elite_size",
            "lineage_probe_samples",
        }
        search.update(
            {
                key: quick[key]
                for key in quick_search_keys
                if key in quick
            }
        )
        search["quick"] = True
    return search, refinement


def _selected_equations(
    cfg: DictConfig,
    names: Sequence[str],
) -> list[dict[str, Any]]:
    equations = OmegaConf.to_container(cfg.equations, resolve=True)
    if not isinstance(equations, list):
        raise TypeError("equations must be a list")
    selected = set(map(str, names))
    result = [
        item
        for item in equations
        if isinstance(item, dict) and str(item.get("name")) in selected
    ]
    missing = selected - {str(item["name"]) for item in result}
    if missing:
        raise ValueError(f"unknown equations: {sorted(missing)}")
    return result


def _sample_inputs(
    rng: np.random.Generator,
    ranges: Sequence[Sequence[float]],
    samples: int,
    *,
    extrapolation_factor: float = 1.0,
) -> torch.Tensor:
    columns = []
    for bounds in ranges:
        low, high = map(float, bounds)
        center = 0.5 * (low + high)
        half_width = 0.5 * (high - low) * float(extrapolation_factor)
        columns.append(
            rng.uniform(
                center - half_width,
                center + half_width,
                size=int(samples),
            )
        )
    return torch.tensor(np.stack(columns, axis=1), dtype=torch.float32)


def _target_values(
    ir: ap.NativeExpressionIR,
    X: torch.Tensor,
    parameters: torch.Tensor,
) -> torch.Tensor:
    program = ap.compile_formula(
        ir,
        parameters=parameters.reshape(1, -1),
        domain_mode="strict",
    )
    values = program.evaluate(X)[0]
    if not bool(torch.all(torch.isfinite(values))):
        raise ValueError("target is invalid on a configured data split")
    return values


def _build_problem(
    equation: dict[str, Any],
    search: dict[str, Any],
    *,
    seed: int,
    noise: float,
) -> SearchProblem:
    variables = tuple(map(str, search["variables"]))
    parameter_slots = int(search["parameter_slots"])
    parameters = tuple(f"p{index}" for index in range(parameter_slots))
    target_ir = ap.NativeExpressionIR.from_postfix(
        equation["tokens"],
        variables=variables,
        parameters=parameters,
    )
    true_parameters = torch.tensor(
        equation["true_parameters"], dtype=torch.float32
    )
    if int(true_parameters.numel()) != parameter_slots:
        raise ValueError("true parameters do not match parameter_slots")
    rng = np.random.default_rng(int(seed) ^ 0x74B1)
    ranges = equation["ranges"]
    X_train = _sample_inputs(
        rng, ranges, int(search["train_samples"])
    )
    X_selection = _sample_inputs(
        rng, ranges, int(search["selection_samples"])
    )
    X_heldout = _sample_inputs(
        rng, ranges, int(search["heldout_samples"])
    )
    X_extrapolation = _sample_inputs(
        rng,
        ranges,
        int(search["extrapolation_samples"]),
        extrapolation_factor=2.0,
    )
    y_train = _target_values(target_ir, X_train, true_parameters)
    y_selection = _target_values(
        target_ir, X_selection, true_parameters
    )
    y_heldout = _target_values(target_ir, X_heldout, true_parameters)
    y_extrapolation = _target_values(
        target_ir, X_extrapolation, true_parameters
    )
    if float(noise):
        scale = max(float(torch.std(y_train)), 1.0e-6)
        generator = torch.Generator().manual_seed(int(seed) ^ 0x1CEB)
        y_train = y_train + float(noise) * scale * torch.randn(
            y_train.shape,
            generator=generator,
            dtype=y_train.dtype,
        )
    return SearchProblem(
        equation=str(equation["name"]),
        seed=int(seed),
        noise=float(noise),
        target_ir=target_ir,
        true_parameters=true_parameters,
        X_train=X_train,
        y_train=y_train,
        X_selection=X_selection,
        y_selection=y_selection,
        X_heldout=X_heldout,
        y_heldout=y_heldout,
        X_extrapolation=X_extrapolation,
        y_extrapolation=y_extrapolation,
    )


def _search_grammar(
    search: dict[str, Any],
    grammar_cfg: dict[str, Any],
) -> SearchGrammar:
    return SearchGrammar(
        variables=tuple(map(str, search["variables"])),
        parameters=tuple(
            f"p{index}" for index in range(int(search["parameter_slots"]))
        ),
        constants=tuple(map(float, grammar_cfg["constants"])),
        unary_operators=tuple(map(str, grammar_cfg["unary_operators"])),
        binary_operators=tuple(map(str, grammar_cfg["binary_operators"])),
        operator_probability=float(grammar_cfg["operator_probability"]),
        unary_probability=float(grammar_cfg["unary_probability"]),
    )


def _breeding_configuration(
    population: int,
    grammar_cfg: dict[str, Any],
) -> BreedingConfig:
    elite = max(
        1, int(round(population * float(grammar_cfg["elitism_fraction"])))
    )
    immigrants = max(
        1, int(round(population * float(grammar_cfg["immigrant_fraction"])))
    )
    variation_fractions = (
        ("crossover", float(grammar_cfg["crossover_fraction"])),
        (
            "subtree_mutation",
            float(grammar_cfg["subtree_mutation_fraction"]),
        ),
        ("point_mutation", float(grammar_cfg["point_mutation_fraction"])),
    )
    schedule = tuple(
        kind
        for kind, fraction in variation_fractions
        for _ in range(max(1, int(round(100 * fraction))))
    )
    return BreedingConfig(
        population_size=int(population),
        elite_count=elite,
        immigrant_count=immigrants,
        variation_schedule=schedule,
    )


def _initial_parameters(
    search: dict[str, Any],
    *,
    seed: int,
    generation: int,
) -> torch.Tensor:
    low, high = map(float, search["initial_parameter_range"])
    rng = np.random.default_rng(
        int(seed) ^ (0x5F21 + 104729 * int(generation))
    )
    return torch.tensor(
        rng.uniform(
            low,
            high,
            size=(
                int(search["population"]),
                int(search["parameter_slots"]),
            ),
        ),
        dtype=torch.float32,
    )


def _population_batch(
    population: Sequence[CandidateGenome],
    grammar: SearchGrammar,
    search: dict[str, Any],
    *,
    seed: int,
    generation: int,
) -> ap.ProgramBatch:
    parameters = _initial_parameters(
        search, seed=seed, generation=generation
    )
    return ap.ProgramBatch.from_irs(
        [candidate.to_ir(grammar) for candidate in population],
        parameters,
        max_nodes=int(search["max_nodes"]),
        max_stack=int(search["max_stack"]),
        parameter_slots=int(search["parameter_slots"]),
    )


def _bank_view(
    batch: ap.ProgramBatch,
    problem: SearchProblem,
) -> SimpleNamespace:
    return SimpleNamespace(
        batch=batch,
        X_train=problem.X_train,
        y_train=problem.y_train,
        X_validation=problem.X_selection,
        y_validation=problem.y_selection,
    )


def _compile_runtimes(
    batch: ap.ProgramBatch,
    problem: SearchProblem,
    search: dict[str, Any],
    lookahead: dict[str, Any],
    refinement: dict[str, Any],
) -> RuntimeSet:
    cuda_batch = batch.to("cuda")
    X_cuda = problem.X_train.to("cuda")
    y_cuda = problem.y_train.to("cuda")
    torch.cuda.synchronize()
    started = time.perf_counter()
    arraypull_calibration = gauss_newton_lookahead(
        cuda_batch,
        X_cuda,
        y_cuda,
        engine="triton",
        damping=float(lookahead["damping"]),
        diagonal_scaling=bool(lookahead["diagonal_scaling"]),
        scale_floor=float(lookahead["scale_floor"]),
        max_step_norm=float(lookahead["max_step_norm"]),
        max_abs_parameter=float(lookahead["max_abs_parameter"]),
    )
    torch.cuda.synchronize()
    arraypull_seconds = time.perf_counter() - started

    score_inputs = jax_inputs(_bank_view(batch, problem))
    score_runtime = build_jax_runtime(
        score_inputs,
        max_stack=int(search["max_stack"]),
        parameter_slots=int(search["parameter_slots"]),
        full_steps=int(refinement["full_steps"]),
        damping=float(lookahead["damping"]),
        diagonal_scaling=bool(lookahead["diagonal_scaling"]),
        scale_floor=float(lookahead["scale_floor"]),
        max_step_norm=float(lookahead["max_step_norm"]),
        max_abs_parameter=float(lookahead["max_abs_parameter"]),
        acceptance_threshold=float(refinement["acceptance_threshold"]),
    )
    xla_calibration = score_runtime.one_step(
        *score_inputs.one_step_arguments()
    )
    xla_calibration[3].block_until_ready()
    arraypull_scores = (
        arraypull_calibration.scores.detach().cpu().numpy()
    )
    xla_scores = np.asarray(jax.device_get(xla_calibration[3]))
    finite_pair = np.isfinite(arraypull_scores) & np.isfinite(xla_scores)
    agreement = ranking_metrics(
        arraypull_scores,
        xla_scores,
        top_fraction=0.10,
    )
    relative = (
        np.abs(arraypull_scores[finite_pair] - xla_scores[finite_pair])
        / np.maximum(
            np.maximum(
                np.abs(arraypull_scores[finite_pair]),
                np.abs(xla_scores[finite_pair]),
            ),
            1.0,
        )
    )

    def elite_runtime(size: int) -> JaxHeterogeneousRuntime:
        indices = list(range(int(size)))
        subset = ap.ProgramBatch.from_irs(
            [batch.irs[index] for index in indices],
            batch.parameters[indices],
            max_nodes=int(search["max_nodes"]),
            max_stack=int(search["max_stack"]),
            parameter_slots=int(search["parameter_slots"]),
        )
        return build_jax_runtime(
            jax_inputs(_bank_view(subset, problem)),
            max_stack=int(search["max_stack"]),
            parameter_slots=int(search["parameter_slots"]),
            full_steps=int(refinement["full_steps"]),
            damping=float(lookahead["damping"]),
            diagonal_scaling=bool(lookahead["diagonal_scaling"]),
            scale_floor=float(lookahead["scale_floor"]),
            max_step_norm=float(lookahead["max_step_norm"]),
            max_abs_parameter=float(lookahead["max_abs_parameter"]),
            acceptance_threshold=float(refinement["acceptance_threshold"]),
        )

    audit_runtime = elite_runtime(int(search["audit_elite_size"]))
    hybrid_runtime = elite_runtime(int(search["hybrid_elite_size"]))
    return RuntimeSet(
        score=score_runtime,
        audit_elite=audit_runtime,
        hybrid_elite=hybrid_runtime,
        compile={
            "arraypull_population_seconds": arraypull_seconds,
            "xla_population_one_step_seconds": (
                score_runtime.one_step_compile_seconds
            ),
            "xla_population_full_seconds_excluded": (
                score_runtime.full_refine_compile_seconds
            ),
            "xla_audit_elite_one_step_seconds_excluded": (
                audit_runtime.one_step_compile_seconds
            ),
            "xla_audit_elite_full_seconds_excluded": (
                audit_runtime.full_refine_compile_seconds
            ),
            "xla_hybrid_elite_one_step_seconds_excluded": (
                hybrid_runtime.one_step_compile_seconds
            ),
            "xla_hybrid_elite_full_seconds_excluded": (
                hybrid_runtime.full_refine_compile_seconds
            ),
            "arraypull_cache_contract": search["cache_contract"][
                "arraypull_cached"
            ],
            "elite_fitter_cache_contract": search["cache_contract"][
                "elite_fitter"
            ],
            "initial_score_calibration": {
                "finite_pairs": int(np.sum(finite_pair)),
                "top_decile_overlap": agreement.top_recall,
                "kendall_tau": agreement.kendall_tau,
                "maximum_relative_score_difference": (
                    float(np.max(relative)) if relative.size else math.nan
                ),
            },
        },
    )


def _synchronized_samples(
    function: Callable[[], Any],
    blocker: Callable[[Any], None],
    *,
    repeats: int,
) -> tuple[Any, dict[str, Any]]:
    walls: list[float] = []
    device: list[float] = []
    output: Any = None
    for _ in range(int(repeats)):
        torch.cuda.synchronize()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        started = time.perf_counter()
        output = function()
        blocker(output)
        end_event.record()
        torch.cuda.synchronize()
        walls.append(time.perf_counter() - started)
        device.append(float(start_event.elapsed_time(end_event)) / 1000.0)
    return output, {
        "wall": robust_summary(walls),
        "cuda_event": robust_summary(device),
    }


def _one_adam_score(
    batch: ap.ProgramBatch,
    X: torch.Tensor,
    target: torch.Tensor,
    lookahead: dict[str, Any],
    complexity_weight: float,
) -> torch.Tensor:
    losses, gradient, _diagnostics = heterogeneous_loss_gradient_reference(
        batch, X, target
    )
    step = -float(lookahead["adam_learning_rate"]) * gradient / (
        torch.abs(gradient) + 1.0e-8
    )
    step = torch.where(
        batch.active_parameter_mask,
        step,
        torch.zeros_like(step),
    )
    trial = torch.clamp(
        batch.parameters + step,
        -float(lookahead["max_abs_parameter"]),
        float(lookahead["max_abs_parameter"]),
    )
    trial_loss, _trial_diagnostics = heterogeneous_loss_reference(
        batch, X, target, trial
    )
    return trial_loss + float(complexity_weight) * batch.complexities


def _score_population(
    arm: str,
    batch: ap.ProgramBatch,
    problem: SearchProblem,
    runtimes: RuntimeSet,
    search: dict[str, Any],
    lookahead: dict[str, Any],
) -> ScoreResult:
    staging_started = time.perf_counter()
    cuda_batch = batch.to("cuda")
    X_cuda = problem.X_train.to("cuda")
    y_cuda = problem.y_train.to("cuda")
    torch.cuda.synchronize()
    cuda_staging = time.perf_counter() - staging_started
    complexity_weight = float(search["complexity_weight"])
    repeats = int(search["scorer_timing_repeats"])

    if arm == "raw_loss":
        def call() -> torch.Tensor:
            return (
                heterogeneous_loss_reference(cuda_batch, X_cuda, y_cuda)[0]
                + complexity_weight * cuda_batch.complexities
            )

        output, timing = _synchronized_samples(
            call,
            lambda _value: None,
            repeats=repeats,
        )
        scores = output.detach().cpu().numpy()
        jax_staging = 0.0
    elif arm == "one_adam":
        def call() -> torch.Tensor:
            return _one_adam_score(
                cuda_batch,
                X_cuda,
                y_cuda,
                lookahead,
                complexity_weight,
            )

        output, timing = _synchronized_samples(
            call,
            lambda _value: None,
            repeats=repeats,
        )
        scores = output.detach().cpu().numpy()
        jax_staging = 0.0
    elif arm == "xla_gn":
        jax_started = time.perf_counter()
        inputs = jax_inputs(_bank_view(batch, problem))
        inputs.parameters.block_until_ready()
        jax_staging = time.perf_counter() - jax_started
        output, timing = _synchronized_samples(
            lambda: runtimes.score.one_step(*inputs.one_step_arguments()),
            lambda value: value[3].block_until_ready(),
            repeats=repeats,
        )
        scores = (
            np.asarray(jax.device_get(output[3]))
            + complexity_weight
            * batch.complexities.detach().cpu().numpy()
        )
    else:
        output, timing = _synchronized_samples(
            lambda: gauss_newton_lookahead(
                cuda_batch,
                X_cuda,
                y_cuda,
                engine="triton",
                damping=float(lookahead["damping"]),
                diagonal_scaling=bool(lookahead["diagonal_scaling"]),
                scale_floor=float(lookahead["scale_floor"]),
                max_step_norm=float(lookahead["max_step_norm"]),
                max_abs_parameter=float(lookahead["max_abs_parameter"]),
                complexity_weight=complexity_weight,
            ),
            lambda _value: None,
            repeats=repeats,
        )
        scores = output.scores.detach().cpu().numpy()
        jax_staging = 0.0
    timing["cuda_staging_seconds"] = cuda_staging
    timing["jax_staging_seconds"] = jax_staging
    timing["accounted_seconds"] = (
        cuda_staging
        + jax_staging
        + float(timing["wall"]["median"])
    )
    return ScoreResult(
        scores=np.asarray(scores, dtype=np.float64),
        timing=timing,
        finite_candidates=int(np.sum(np.isfinite(scores))),
    )


def _relative_rmse(losses: np.ndarray, target: torch.Tensor) -> np.ndarray:
    scale = max(
        float(torch.sqrt(torch.mean(target.double() ** 2))),
        1.0e-12,
    )
    return np.sqrt(np.maximum(2.0 * losses, 0.0)) / scale


def _elite_fit(
    population: Sequence[CandidateGenome],
    batch: ap.ProgramBatch,
    indices: np.ndarray,
    problem: SearchProblem,
    runtime: JaxHeterogeneousRuntime,
    search: dict[str, Any],
    recovery_cfg: dict[str, Any],
    symbolic_cache: dict[tuple[Any, ...], Any],
) -> EliteFitResult:
    staging_started = time.perf_counter()
    index_list = [int(index) for index in indices]
    elite = ap.ProgramBatch.from_irs(
        [batch.irs[index] for index in index_list],
        batch.parameters[index_list],
        max_nodes=int(search["max_nodes"]),
        max_stack=int(search["max_stack"]),
        parameter_slots=int(search["parameter_slots"]),
    )
    inputs = jax_inputs(_bank_view(elite, problem))
    inputs.parameters.block_until_ready()
    staging_seconds = time.perf_counter() - staging_started
    started = time.perf_counter()
    output = runtime.full_refine(*inputs.full_arguments())
    output[2].block_until_ready()
    fit_seconds = time.perf_counter() - started
    parameters = np.asarray(jax.device_get(output[0]))
    train_loss = np.asarray(jax.device_get(output[1]))
    selection_loss = np.asarray(jax.device_get(output[2]))

    audit_started = time.perf_counter()
    cuda_elite = elite.to("cuda")
    fitted = torch.tensor(parameters, device="cuda", dtype=torch.float32)
    heldout_loss = heterogeneous_loss_reference(
        cuda_elite,
        problem.X_heldout.to("cuda"),
        problem.y_heldout.to("cuda"),
        fitted,
    )[0]
    extrapolation_loss = heterogeneous_loss_reference(
        cuda_elite,
        problem.X_extrapolation.to("cuda"),
        problem.y_extrapolation.to("cuda"),
        fitted,
    )[0]
    torch.cuda.synchronize()
    heldout_numpy = heldout_loss.detach().cpu().numpy()
    extrapolation_numpy = extrapolation_loss.detach().cpu().numpy()
    heldout_relative = _relative_rmse(
        heldout_numpy, problem.y_heldout
    )
    extrapolation_relative = _relative_rmse(
        extrapolation_numpy, problem.y_extrapolation
    )
    recovery_audits: list[dict[str, Any]] = []
    recovery_prefilter_candidates = 0
    symbolic_equivalent_candidates = 0
    for elite_index, population_index in enumerate(index_list):
        if not (
            np.isfinite(heldout_relative[elite_index])
            and np.isfinite(extrapolation_relative[elite_index])
            and heldout_relative[elite_index]
            <= 2.0 * float(recovery_cfg["heldout_relative_rmse"])
            and extrapolation_relative[elite_index]
            <= 2.0 * float(
                recovery_cfg["extrapolation_relative_rmse"]
            )
        ):
            continue
        recovery_prefilter_candidates += 1
        key = tuple(population[population_index].tokens)
        symbolic = symbolic_cache.get(key)
        if symbolic is None:
            symbolic = parameterized_symbolic_equivalence(
                batch.irs[population_index], problem.target_ir
            )
            symbolic_cache[key] = symbolic
        if not bool(symbolic.equivalent):
            continue
        symbolic_equivalent_candidates += 1
        try:
            audit = verify_exact_recovery(
                batch.irs[population_index],
                problem.target_ir,
                candidate_parameters=parameters[elite_index],
                target_parameters=problem.true_parameters.numpy(),
                heldout_inputs=problem.X_heldout.numpy(),
                extrapolation_inputs=problem.X_extrapolation.numpy(),
                absolute_tolerance=float(recovery_cfg["absolute_error"]),
                relative_tolerance=float(recovery_cfg["relative_error"]),
                precision_digits=int(recovery_cfg["high_precision_digits"]),
            )
            payload = dataclasses.asdict(audit)
        except RecoveryEvaluationError as exc:
            payload = {
                "exact_recovery": False,
                "reason": repr(exc),
            }
        payload.update(
            {
                "population_index": population_index,
                "candidate_id": population[population_index].candidate_id,
                "tokens": list(population[population_index].tokens),
                "fitted_parameters": parameters[elite_index].tolist(),
                "heldout_relative_rmse": float(
                    heldout_relative[elite_index]
                ),
                "extrapolation_relative_rmse": float(
                    extrapolation_relative[elite_index]
                ),
            }
        )
        recovery_audits.append(payload)
    audit_seconds = time.perf_counter() - audit_started
    return EliteFitResult(
        population_indices=np.asarray(index_list, dtype=np.int64),
        parameters=parameters,
        train_loss=train_loss,
        selection_loss=selection_loss,
        heldout_relative_rmse=heldout_relative,
        extrapolation_relative_rmse=extrapolation_relative,
        complexities=batch.complexities[index_list].detach().cpu().numpy(),
        fit_seconds=fit_seconds,
        staging_seconds=staging_seconds,
        audit_seconds=audit_seconds,
        recovery_prefilter_candidates=recovery_prefilter_candidates,
        symbolic_equivalent_candidates=symbolic_equivalent_candidates,
        recovery_audits=tuple(recovery_audits),
    )


def _target_equivalent_indices(
    population: Sequence[CandidateGenome],
    batch: ap.ProgramBatch,
    problem: SearchProblem,
    search: dict[str, Any],
    symbolic_cache: dict[tuple[Any, ...], Any],
) -> tuple[list[int], float]:
    started = time.perf_counter()
    samples = min(
        int(search["lineage_probe_samples"]),
        int(problem.X_heldout.shape[0]),
    )
    probe_X = problem.X_heldout[:samples]
    suspect_mask = torch.ones(batch.programs, dtype=torch.bool)
    # Giving every slot the same value makes this cheap fingerprint invariant
    # to parameter-slot permutations. SymPy then removes collisions, including
    # candidates that incorrectly reuse one slot.
    for probe_parameter in (-0.731, 0.619):
        parameters = torch.full_like(
            batch.parameters, float(probe_parameter)
        )
        probe_y = _target_values(
            problem.target_ir,
            probe_X,
            parameters[0],
        )
        losses = heterogeneous_loss_reference(
            batch, probe_X, probe_y, parameters
        )[0]
        suspect_mask &= torch.isfinite(losses) & (losses <= 1.0e-10)
    suspects = torch.nonzero(suspect_mask, as_tuple=False).flatten()
    equivalent: list[int] = []
    for raw_index in suspects.tolist():
        index = int(raw_index)
        key = tuple(population[index].tokens)
        evidence = symbolic_cache.get(key)
        if evidence is None:
            evidence = parameterized_symbolic_equivalence(
                batch.irs[index], problem.target_ir
            )
            symbolic_cache[key] = evidence
        if bool(evidence.equivalent):
            equivalent.append(index)
    return equivalent, time.perf_counter() - started


def _compile_charge(
    arm: str,
    compile_record: dict[str, Any],
) -> tuple[float, str]:
    if arm == "xla_gn":
        return (
            float(compile_record["xla_population_one_step_seconds"]),
            "fresh matched-XLA scorer compilation charged",
        )
    if arm == "arraypull_cold":
        return (
            float(compile_record["arraypull_population_seconds"]),
            "fresh ArrayPull/Triton scorer compilation charged",
        )
    if arm in {"arraypull_cached", "hybrid_arraypull_xla"}:
        return 0.0, "declared exact-shape ArrayPull cache contract"
    return 0.0, "noncompiled PyTorch reference scorer"


def _ordered_indices(scores: np.ndarray, count: int) -> np.ndarray:
    safe = np.where(np.isfinite(scores), scores, np.inf)
    return np.argsort(safe, kind="stable")[: int(count)]


def _empty_budget_summary(
    budget: float,
    compile_seconds: float,
) -> dict[str, Any]:
    return {
        "budget": budget,
        "generations_completed": 0,
        "candidates_generated": 0,
        "full_refinements": 0,
        "recovered": False,
        "generation_to_first_recovery": None,
        "candidates_to_first_recovery": None,
        "seconds_to_first_recovery": None,
        "best_heldout_relative_rmse": None,
        "best_extrapolation_relative_rmse": None,
        "best_complexity": None,
        "correct_structure_candidates": 0,
        "correct_lineage_candidates": 0,
        "compile_seconds": compile_seconds,
        "accounted_seconds": compile_seconds,
    }


def _snapshot_summary(
    entry: dict[str, Any],
    *,
    budget: float,
    compile_seconds: float,
) -> dict[str, Any]:
    return {
        "budget": budget,
        "generations_completed": int(entry["generation"]) + 1,
        "candidates_generated": int(entry["candidates_generated"]),
        "full_refinements": int(entry["cumulative_full_refinements"]),
        "recovered": bool(entry["cumulative_recovered"]),
        "generation_to_first_recovery": entry[
            "generation_to_first_recovery"
        ],
        "candidates_to_first_recovery": entry[
            "candidates_to_first_recovery"
        ],
        "seconds_to_first_recovery": entry["seconds_to_first_recovery"],
        "best_heldout_relative_rmse": entry[
            "best_heldout_relative_rmse"
        ],
        "best_extrapolation_relative_rmse": entry[
            "best_extrapolation_relative_rmse"
        ],
        "best_complexity": entry["best_complexity"],
        "correct_structure_candidates": int(
            entry["correct_structure_candidates"]
        ),
        "correct_lineage_candidates": int(
            entry["correct_lineage_candidates"]
        ),
        "compile_seconds": compile_seconds,
        "accounted_seconds": float(entry["decision_accounted_seconds"]),
    }


def _budget_summaries(
    trajectory: list[dict[str, Any]],
    search: dict[str, Any],
    *,
    compile_seconds: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    candidate_budget = int(search["population"]) * int(
        search["candidate_budget_generations"]
    )
    candidate_entry = next(
        (
            entry
            for entry in trajectory
            if int(entry["candidates_generated"]) >= candidate_budget
        ),
        None,
    )
    if candidate_entry is None:
        candidate_summary = _empty_budget_summary(
            float(candidate_budget), compile_seconds
        )
    else:
        candidate_summary = _snapshot_summary(
            candidate_entry,
            budget=float(candidate_budget),
            compile_seconds=compile_seconds,
        )
    wall_budget = float(search["wall_time_budget_seconds"])
    wall_entries = [
        entry
        for entry in trajectory
        if float(entry["decision_accounted_seconds"]) <= wall_budget
    ]
    if wall_entries:
        wall_summary = _snapshot_summary(
            wall_entries[-1],
            budget=wall_budget,
            compile_seconds=compile_seconds,
        )
    else:
        wall_summary = _empty_budget_summary(
            wall_budget, compile_seconds
        )
    return candidate_summary, wall_summary


def _run_arm(
    arm: str,
    initial_population: tuple[CandidateGenome, ...],
    initial_generation_seconds: float,
    problem: SearchProblem,
    grammar: SearchGrammar,
    initial_limits: SearchLimits,
    offspring_limits: SearchLimits,
    breeding: BreedingConfig,
    runtimes: RuntimeSet,
    search: dict[str, Any],
    lookahead: dict[str, Any],
    recovery_cfg: dict[str, Any],
    symbolic_cache: dict[tuple[Any, ...], Any],
    *,
    search_seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    del initial_limits
    population = initial_population
    compile_seconds, compile_policy = _compile_charge(
        arm, runtimes.compile
    )
    accounted = compile_seconds + initial_generation_seconds
    trajectory: list[dict[str, Any]] = []
    cumulative_refinements = 0
    cumulative_recovered = False
    first_recovery_generation: int | None = None
    first_recovery_candidates: int | None = None
    first_recovery_seconds: float | None = None
    best_heldout = math.inf
    best_extrapolation = math.inf
    best_complexity = math.inf
    best_candidate: dict[str, Any] | None = None
    actual_started = time.perf_counter()

    for generation in range(int(search["maximum_generations"])):
        need_candidate_budget = generation < int(
            search["candidate_budget_generations"]
        )
        need_wall_budget = accounted < float(
            search["wall_time_budget_seconds"]
        )
        if not (need_candidate_budget or need_wall_budget):
            break

        build_started = time.perf_counter()
        batch = _population_batch(
            population,
            grammar,
            search,
            seed=search_seed,
            generation=generation,
        )
        batch_build_seconds = time.perf_counter() - build_started
        score = _score_population(
            arm,
            batch,
            problem,
            runtimes,
            search,
            lookahead,
        )
        lineage_indices, lineage_audit_seconds = (
            _target_equivalent_indices(
                population,
                batch,
                problem,
                search,
                symbolic_cache,
            )
        )
        marked_population = mark_target_equivalence(
            population, lineage_indices
        )

        selection_started = time.perf_counter()
        if arm == "hybrid_arraypull_xla":
            elite_indices = _ordered_indices(
                score.scores, int(search["hybrid_elite_size"])
            )
            fit = _elite_fit(
                marked_population,
                batch,
                elite_indices,
                problem,
                runtimes.hybrid_elite,
                search,
                recovery_cfg,
                symbolic_cache,
            )
            rerank = fit.selection_loss + float(
                search["complexity_weight"]
            ) * fit.complexities
            selected = fit.population_indices[
                np.argsort(
                    np.where(np.isfinite(rerank), rerank, np.inf),
                    kind="stable",
                )[: int(search["parent_pool_size"])]
            ]
        else:
            selected = _ordered_indices(
                score.scores, int(search["parent_pool_size"])
            )
            elite_indices = _ordered_indices(
                score.scores, int(search["audit_elite_size"])
            )
            fit = _elite_fit(
                marked_population,
                batch,
                elite_indices,
                problem,
                runtimes.audit_elite,
                search,
                recovery_cfg,
                symbolic_cache,
            )
        selection_seconds = time.perf_counter() - selection_started
        selection_seconds = max(
            0.0,
            selection_seconds
            - fit.fit_seconds
            - fit.staging_seconds
            - fit.audit_seconds,
        )

        cumulative_refinements += int(fit.population_indices.size)
        exact_events = [
            event
            for event in fit.recovery_audits
            if bool(event.get("exact_recovery", False))
        ]
        decision_increment = (
            batch_build_seconds
            + float(score.timing["accounted_seconds"])
            + selection_seconds
            + fit.staging_seconds
            + fit.fit_seconds
        )
        decision_accounted = accounted + decision_increment
        candidates_generated = int(search["population"]) * (
            generation + 1
        )
        if exact_events and not cumulative_recovered:
            cumulative_recovered = True
            first_recovery_generation = generation
            first_recovery_candidates = candidates_generated
            first_recovery_seconds = decision_accounted

        finite_heldout = np.isfinite(fit.heldout_relative_rmse)
        if bool(np.any(finite_heldout)):
            best_index = int(
                np.argmin(
                    np.where(
                        finite_heldout,
                        fit.heldout_relative_rmse,
                        np.inf,
                    )
                )
            )
            candidate_heldout = float(
                fit.heldout_relative_rmse[best_index]
            )
            candidate_extrapolation = float(
                fit.extrapolation_relative_rmse[best_index]
            )
            candidate_complexity = float(fit.complexities[best_index])
            if (
                candidate_heldout < best_heldout
                or (
                    candidate_heldout == best_heldout
                    and candidate_complexity < best_complexity
                )
            ):
                best_heldout = candidate_heldout
                best_extrapolation = candidate_extrapolation
                best_complexity = candidate_complexity
                population_index = int(
                    fit.population_indices[best_index]
                )
                best_candidate = {
                    "candidate_id": marked_population[
                        population_index
                    ].candidate_id,
                    "tokens": list(
                        marked_population[population_index].tokens
                    ),
                    "parameters": fit.parameters[best_index].tolist(),
                    "heldout_relative_rmse": best_heldout,
                    "extrapolation_relative_rmse": best_extrapolation,
                    "complexity": best_complexity,
                }

        mutation_started = time.perf_counter()
        next_population = breed_next_generation(
            marked_population,
            selected.tolist(),
            grammar,
            offspring_limits,
            breeding,
            seed=(
                int(search_seed)
                ^ (0x693D + 1000003 * (generation + 1))
            ),
        )
        mutation_seconds = time.perf_counter() - mutation_started
        accounted = decision_accounted + mutation_seconds
        lineage_count = sum(
            candidate.target_lineage for candidate in marked_population
        )
        entry = {
            "generation": generation,
            "candidates_generated": candidates_generated,
            "finite_scores": score.finite_candidates,
            "correct_structure_candidates": len(lineage_indices),
            "correct_lineage_candidates": lineage_count,
            "selected_correct_structure_candidates": int(
                sum(int(index) in set(lineage_indices) for index in selected)
            ),
            "selected_correct_lineage_candidates": int(
                sum(
                    marked_population[int(index)].target_lineage
                    for index in selected
                )
            ),
            "full_refinements_this_generation": int(
                fit.population_indices.size
            ),
            "cumulative_full_refinements": cumulative_refinements,
            "exact_recoveries_this_generation": len(exact_events),
            "recovery_prefilter_candidates": (
                fit.recovery_prefilter_candidates
            ),
            "symbolic_equivalent_elite_candidates": (
                fit.symbolic_equivalent_candidates
            ),
            "cumulative_recovered": cumulative_recovered,
            "generation_to_first_recovery": first_recovery_generation,
            "candidates_to_first_recovery": first_recovery_candidates,
            "seconds_to_first_recovery": first_recovery_seconds,
            "best_heldout_relative_rmse": (
                best_heldout if math.isfinite(best_heldout) else None
            ),
            "best_extrapolation_relative_rmse": (
                best_extrapolation
                if math.isfinite(best_extrapolation)
                else None
            ),
            "best_complexity": (
                best_complexity if math.isfinite(best_complexity) else None
            ),
            "score_timing": score.timing,
            "phase_seconds": {
                "batch_build": batch_build_seconds,
                "scoring_accounted": score.timing["accounted_seconds"],
                "selection": selection_seconds,
                "elite_staging": fit.staging_seconds,
                "elite_fit": fit.fit_seconds,
                "mutation": mutation_seconds,
                "lineage_audit_excluded": lineage_audit_seconds,
                "recovery_audit_excluded": fit.audit_seconds,
            },
            "decision_accounted_seconds": decision_accounted,
            "accounted_seconds_after_mutation": accounted,
            "recovery_audits": list(fit.recovery_audits),
            "selected_parent_ids": [
                marked_population[int(index)].candidate_id
                for index in selected
            ],
        }
        trajectory.append(entry)
        population = next_population

    candidate_summary, wall_summary = _budget_summaries(
        trajectory, search, compile_seconds=compile_seconds
    )
    trace = {
        "equation": problem.equation,
        "problem_seed": problem.seed,
        "noise": problem.noise,
        "arm": arm,
        "compile_seconds_charged": compile_seconds,
        "compile_policy": compile_policy,
        "initial_generation_seconds": initial_generation_seconds,
        "trajectory": trajectory,
        "best_candidate": best_candidate,
    }
    record = {
        "equation": problem.equation,
        "problem_seed": problem.seed,
        "noise": problem.noise,
        "arm": arm,
        "compile_seconds_charged": compile_seconds,
        "compile_policy": compile_policy,
        "candidate_budget_summary": candidate_summary,
        "wall_budget_summary": wall_summary,
        "total_accounted_seconds": accounted,
        "actual_worker_seconds": time.perf_counter() - actual_started,
        "maximum_generation_censored": bool(
            len(trajectory) >= int(search["maximum_generations"])
            and accounted < float(search["wall_time_budget_seconds"])
        ),
    }
    return record, trace


@hydra.main(
    version_base=None,
    config_path="config",
    config_name="live_search",
)
def main(cfg: DictConfig) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    search, refinement = _active_configuration(cfg)
    grammar_cfg = _mapping(cfg.grammar)
    lookahead = _mapping(cfg.lookahead)
    recovery_cfg = _mapping(cfg.recovery)
    equations = _selected_equations(
        cfg, [str(name) for name in search["equation_names"]]
    )
    population_size = int(search["population"])
    for name in (
        "audit_elite_size",
        "hybrid_elite_size",
        "parent_pool_size",
    ):
        if not 0 < int(search[name]) <= population_size:
            raise ValueError(f"{name} must lie in [1, population]")
    if int(search["hybrid_elite_size"]) < int(search["parent_pool_size"]):
        raise ValueError("hybrid_elite_size must cover the parent pool")

    run_id = utc_stamp("live_search")
    output = ROOT / str(cfg.output.directory) / run_id
    traces = output / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    (output / "resolved_config.yaml").write_text(
        OmegaConf.to_yaml(cfg, resolve=True),
        encoding="utf-8",
    )
    grammar = _search_grammar(search, grammar_cfg)
    initial_limits = SearchLimits(
        max_depth=int(search["initial_max_depth"]),
        max_nodes=int(search["max_nodes"]),
    )
    offspring_limits = SearchLimits(
        max_depth=int(search["offspring_max_depth"]),
        max_nodes=int(search["max_nodes"]),
    )
    breeding = _breeding_configuration(population_size, grammar_cfg)

    first_seed = int(search["seed"]) + int(search["problem_seeds"][0])
    first_problem = _build_problem(
        equations[0],
        search,
        seed=first_seed,
        noise=float(search["noise_levels"][0]),
    )
    initial_started = time.perf_counter()
    first_population = random_initial_population(
        grammar,
        initial_limits,
        population_size=population_size,
        seed=first_seed,
    )
    first_initial_seconds = time.perf_counter() - initial_started
    first_batch = _population_batch(
        first_population,
        grammar,
        search,
        seed=first_seed,
        generation=0,
    )
    runtimes = _compile_runtimes(
        first_batch,
        first_problem,
        search,
        lookahead,
        refinement,
    )

    records: list[dict[str, Any]] = []
    arm_orders: list[dict[str, Any]] = []
    measured_started = time.perf_counter()
    equation_symbolic_caches: dict[
        str, dict[tuple[Any, ...], Any]
    ] = {}
    for equation_index, equation in enumerate(equations):
        symbolic_cache = equation_symbolic_caches.setdefault(
            str(equation["name"]), {}
        )
        for noise_index, noise in enumerate(search["noise_levels"]):
            for seed_index, seed_offset in enumerate(
                search["problem_seeds"]
            ):
                combined_seed = (
                    int(search["seed"])
                    + 100003 * equation_index
                    + 1009 * noise_index
                    + int(seed_offset)
                )
                if (
                    equation_index == 0
                    and noise_index == 0
                    and seed_index == 0
                ):
                    problem = first_problem
                    initial_population = first_population
                    initial_seconds = first_initial_seconds
                else:
                    problem = _build_problem(
                        equation,
                        search,
                        seed=combined_seed,
                        noise=float(noise),
                    )
                    initial_started = time.perf_counter()
                    initial_population = random_initial_population(
                        grammar,
                        initial_limits,
                        population_size=population_size,
                        seed=combined_seed,
                    )
                    initial_seconds = (
                        time.perf_counter() - initial_started
                    )
                arms = [str(arm) for arm in search["arms"]]
                random.Random(combined_seed ^ 0xA8F3).shuffle(arms)
                arm_orders.append(
                    {
                        "equation": problem.equation,
                        "problem_seed": problem.seed,
                        "noise": problem.noise,
                        "order": arms,
                    }
                )
                for arm in arms:
                    record, trace = _run_arm(
                        arm,
                        initial_population,
                        initial_seconds,
                        problem,
                        grammar,
                        initial_limits,
                        offspring_limits,
                        breeding,
                        runtimes,
                        search,
                        lookahead,
                        recovery_cfg,
                        symbolic_cache,
                        search_seed=combined_seed,
                    )
                    trace_name = (
                        f"{problem.equation}-noise{float(noise):.3f}"
                        f"-seed{int(seed_offset)}-{arm}.json"
                    )
                    trace_path = traces / trace_name
                    write_json(trace_path, trace)
                    record["trace_artifact"] = str(
                        trace_path.relative_to(ROOT)
                    )
                    record["arm_order"] = arms
                    records.append(record)
                    print(
                        f"{problem.equation} seed={seed_offset} {arm}: "
                        f"candidate-recovered="
                        f"{record['candidate_budget_summary']['recovered']} "
                        f"wall-recovered="
                        f"{record['wall_budget_summary']['recovered']}"
                    )
    payload = {
        "run_id": run_id,
        "environment": environment_snapshot(),
        "search": search,
        "grammar": grammar_cfg,
        "lookahead": lookahead,
        "refinement": refinement,
        "recovery": recovery_cfg,
        "compile": runtimes.compile,
        "arm_orders": arm_orders,
        "records": records,
        "measured_loop_seconds": time.perf_counter() - measured_started,
    }
    write_json(output / "raw.json", payload)
    if _CREATED_TRITON_CACHE:
        shutil.rmtree(os.environ["TRITON_CACHE_DIR"], ignore_errors=True)
    print(output / "raw.json")


if __name__ == "__main__":
    main()
