#!/usr/bin/env python
"""Same-algorithm LM ablation driven by a resolved Hydra configuration."""

from __future__ import annotations

import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

import arraypull as ap
from gpu.common import bootstrap_median_ci, environment_snapshot, robust_summary, utc_stamp, write_json


def _active_grid(cfg: DictConfig) -> dict[str, Any]:
    source = cfg.quick if bool(cfg.experiment.quick) else cfg.grid
    return OmegaConf.to_container(source, resolve=True)  # type: ignore[return-value]


def _make_problem(
    *,
    family: str,
    programs: int,
    samples: int,
    parameter_slots: int,
    noise: float,
    seed: int,
    alpha: float,
) -> tuple[ap.ExpressionForest, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    feature = 0.8 + 1.2 * torch.rand((samples, 1), generator=generator, dtype=torch.float32)
    true_parameter = 1.7
    if family == "parameter_left":
        leaf_types = torch.tensor([[ap.LEAF_PARAMETER, ap.LEAF_VARIABLE]], dtype=torch.int8).repeat(programs, 1)
        clean = torch.exp(torch.tensor(alpha * true_parameter)) - torch.log(feature[:, 0])
        initial_first = 0.3 + 2.6 * torch.rand((programs, 1), generator=generator)
    elif family == "parameter_right":
        leaf_types = torch.tensor([[ap.LEAF_VARIABLE, ap.LEAF_PARAMETER]], dtype=torch.int8).repeat(programs, 1)
        clean = torch.exp(alpha * feature[:, 0]) - math.log(true_parameter)
        initial_first = 0.4 + 2.6 * torch.rand((programs, 1), generator=generator)
    else:
        raise ValueError(f"unknown family {family!r}")
    if noise:
        clean = clean + float(noise) * torch.randn(clean.shape, generator=generator)
    leaf_indices = torch.zeros((programs, 2), dtype=torch.int16)
    parameters = torch.ones((programs, parameter_slots), dtype=torch.float32)
    parameters[:, :1] = initial_first
    if parameter_slots > 1:
        parameters[:, 1:] = 0.5 + torch.rand((programs, parameter_slots - 1), generator=generator)
    forest = ap.ExpressionForest.from_eml(
        depth=1,
        leaf_types=leaf_types.cuda(),
        leaf_indices=leaf_indices.cuda(),
        parameters=parameters.cuda(),
        alpha=float(alpha),
        variable_names=("x",),
    )
    return forest, feature.cuda(), clean.cuda(), parameters.cuda(), true_parameter


def _torch_run(
    forest: ap.ExpressionForest,
    X: torch.Tensor,
    target: torch.Tensor,
    initial: torch.Tensor,
    *,
    steps: int,
    implementation: str,
    lm_options: dict[str, Any],
) -> tuple[Any, float, float, int, int]:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    started = time.perf_counter()
    start_event.record()
    result = forest.fit(
        X,
        target,
        optimizer="levenberg_marquardt",
        steps=int(steps),
        parameters=initial,
        normal_equation_implementation=implementation,
        **lm_options,
    )
    end_event.record()
    torch.cuda.synchronize()
    wall = time.perf_counter() - started
    device_ms = float(start_event.elapsed_time(end_event))
    return (
        result,
        wall,
        device_ms,
        int(torch.cuda.max_memory_allocated()),
        int(torch.cuda.max_memory_reserved()),
    )


_JAX_RUNNERS: dict[tuple[object, ...], Any] = {}
_JAX_MEMORY_ANALYSIS: dict[tuple[object, ...], dict[str, int | None]] = {}


def _jax_key(
    family: str,
    programs: int,
    samples: int,
    parameter_slots: int,
    steps: int,
    lm: dict[str, Any],
) -> tuple[object, ...]:
    return (
        family,
        programs,
        samples,
        parameter_slots,
        steps,
        tuple(sorted((name, str(value)) for name, value in lm.items())),
    )


def _jax_memory_analysis(compiled) -> dict[str, int | None]:
    try:
        analysis = compiled.memory_analysis()
    except Exception:
        return {}
    fields = (
        "argument_size_in_bytes",
        "output_size_in_bytes",
        "alias_size_in_bytes",
        "temp_size_in_bytes",
        "host_argument_size_in_bytes",
        "host_output_size_in_bytes",
        "host_temp_size_in_bytes",
        "generated_code_size_in_bytes",
    )
    return {
        field: (int(getattr(analysis, field)) if getattr(analysis, field, None) is not None else None)
        for field in fields
    }


def _jax_runner(family: str, programs: int, samples: int, parameter_slots: int, steps: int, lm: dict[str, Any]):
    key = _jax_key(family, programs, samples, parameter_slots, steps, lm)
    if key in _JAX_RUNNERS:
        return _JAX_RUNNERS[key]
    import jax
    import jax.numpy as jnp

    alpha = float(lm["_alpha"])
    initial_damping = float(lm["initial_damping"])
    acceptance_threshold = float(lm["acceptance_threshold"])
    max_step_norm = float(lm["max_step_norm"])
    gradient_tol = float(lm["gradient_tol"])
    step_tol = float(lm["step_tol"])
    cost_tol = float(lm["cost_tol"])
    max_abs_parameter = float(lm["max_abs_parameter"])
    scale_floor = float(lm["scale_floor"])
    diagonal_scaling = bool(lm["diagonal_scaling"])
    damping_decrease_floor = 1.0 / 3.0

    def normal_equations(X, target, parameters):
        if family == "parameter_left":
            exp_parameter = jnp.exp(alpha * parameters[:, 0:1])
            prediction = exp_parameter - jnp.log(X[:, 0])[None, :]
            derivative = jnp.broadcast_to(alpha * exp_parameter, (programs, samples))
            valid = jnp.isfinite(prediction)
        else:
            safe_parameter = jnp.where(parameters[:, 0:1] > 0, parameters[:, 0:1], 1.0)
            prediction = jnp.exp(alpha * X[:, 0])[None, :] - jnp.log(safe_parameter)
            derivative = jnp.broadcast_to(-1.0 / safe_parameter, (programs, samples))
            valid = (parameters[:, 0:1] > 0) & jnp.isfinite(prediction)
        residual = prediction - target[None, :]
        row_valid = jnp.all(valid & jnp.isfinite(target)[None, :], axis=1)
        safe_residual = jnp.where(row_valid[:, None], residual, 0.0)
        safe_derivative = jnp.where(row_valid[:, None], derivative, 0.0)
        loss = 0.5 * jnp.mean(safe_residual * safe_residual, axis=1)
        gradient0 = jnp.mean(safe_residual * safe_derivative, axis=1)
        normal0 = jnp.mean(safe_derivative * safe_derivative, axis=1)
        gradient = jnp.zeros((programs, parameter_slots), dtype=parameters.dtype).at[:, 0].set(gradient0)
        normal = jnp.zeros((programs, parameter_slots, parameter_slots), dtype=parameters.dtype).at[:, 0, 0].set(normal0)
        return jnp.where(row_valid, loss, jnp.inf), gradient, normal

    def run(X, target, initial):
        losses, gradient, normal = normal_equations(X, target, initial)
        state = (
            initial,
            losses,
            gradient,
            normal,
            jnp.full((programs,), initial_damping, dtype=initial.dtype),
            jnp.full((programs,), 2.0, dtype=initial.dtype),
            jnp.zeros((programs,), dtype=jnp.bool_),
            jnp.zeros((programs,), dtype=jnp.int32),
            jnp.zeros((programs,), dtype=jnp.int32),
        )

        def body(_iteration, state):
            parameters, losses, gradient, normal, damping, multiplier, converged, accepted_count, rejected_count = state
            gradient_norm = jnp.linalg.norm(jnp.where(jnp.isfinite(gradient), gradient, 0.0), axis=1)
            converged = converged | (jnp.isfinite(losses) & (gradient_norm <= gradient_tol))
            active = (~converged) & jnp.isfinite(losses)
            diagonal = (
                jnp.maximum(jnp.abs(jnp.diagonal(normal, axis1=-2, axis2=-1)), scale_floor)
                if diagonal_scaling
                else jnp.ones((programs, parameter_slots), dtype=initial.dtype)
            )
            system = normal + damping[:, None, None] * jax.vmap(jnp.diag)(diagonal)
            delta = jnp.linalg.solve(system, -gradient[..., None])[..., 0]
            solve_ok = jnp.all(jnp.isfinite(delta), axis=1)
            delta_norm = jnp.linalg.norm(delta, axis=1)
            delta_scale = jnp.minimum(1.0, max_step_norm / (delta_norm + jnp.finfo(initial.dtype).eps))
            delta = delta * delta_scale[:, None]
            delta_norm = jnp.linalg.norm(delta, axis=1)
            trial_parameters = jnp.clip(parameters + delta, -max_abs_parameter, max_abs_parameter)
            trial_loss, trial_gradient, trial_normal = normal_equations(X, target, trial_parameters)
            predicted = -(jnp.sum(gradient * delta, axis=1) + 0.5 * jnp.einsum("pi,pij,pj->p", delta, normal, delta))
            actual = losses - trial_loss
            gain = jnp.where(predicted > 0, actual / predicted, -jnp.inf)
            accepted = active & solve_ok & jnp.isfinite(trial_loss) & (actual > 0) & (gain > acceptance_threshold)
            rejected = active & (~accepted)
            parameters = jnp.where(accepted[:, None], trial_parameters, parameters)
            losses = jnp.where(accepted, trial_loss, losses)
            gradient = jnp.where(accepted[:, None], trial_gradient, gradient)
            normal = jnp.where(accepted[:, None, None], trial_normal, normal)
            factor = jnp.clip(1.0 - (2.0 * gain - 1.0) ** 3, damping_decrease_floor, 0.95)
            damping = jnp.where(
                accepted,
                jnp.maximum(damping * factor, 1e-12),
                jnp.where(rejected, jnp.minimum(damping * multiplier, 1e12), damping),
            )
            multiplier = jnp.where(accepted, 2.0, jnp.where(rejected, jnp.minimum(multiplier * 2.0, 1e6), multiplier))
            accepted_count = accepted_count + accepted.astype(jnp.int32)
            rejected_count = rejected_count + rejected.astype(jnp.int32)
            gradient_norm = jnp.linalg.norm(jnp.where(jnp.isfinite(gradient), gradient, 0.0), axis=1)
            parameter_norm = jnp.linalg.norm(parameters, axis=1)
            small_step = accepted & (delta_norm <= step_tol * (step_tol + parameter_norm))
            small_cost = accepted & (jnp.abs(actual) <= cost_tol * jnp.maximum(jnp.abs(losses), 1.0))
            converged = converged | (jnp.isfinite(losses) & ((gradient_norm <= gradient_tol) | small_step | small_cost))
            return parameters, losses, gradient, normal, damping, multiplier, converged, accepted_count, rejected_count

        return jax.lax.fori_loop(0, int(steps), body, state)

    runner = jax.jit(run)
    _JAX_RUNNERS[key] = runner
    return runner


def _jax_run(
    *,
    family: str,
    X: torch.Tensor,
    target: torch.Tensor,
    initial: torch.Tensor,
    steps: int,
    lm_options: dict[str, Any],
    alpha: float,
) -> tuple[dict[str, Any], float, float]:
    import jax
    import jax.numpy as jnp

    X_jax = jnp.asarray(X.detach().cpu().numpy())
    target_jax = jnp.asarray(target.detach().cpu().numpy())
    initial_jax = jnp.asarray(initial.detach().cpu().numpy())
    runner_options = dict(lm_options)
    runner_options["_alpha"] = float(alpha)
    key = _jax_key(
        family,
        int(initial.shape[0]),
        int(X.shape[0]),
        int(initial.shape[1]),
        int(steps),
        runner_options,
    )
    compile_seconds = 0.0
    if key not in _JAX_RUNNERS:
        started_compile = time.perf_counter()
        runner = _jax_runner(
            family,
            int(initial.shape[0]),
            int(X.shape[0]),
            int(initial.shape[1]),
            int(steps),
            runner_options,
        )
        compiled = runner.lower(X_jax, target_jax, initial_jax).compile()
        _JAX_RUNNERS[key] = compiled
        _JAX_MEMORY_ANALYSIS[key] = _jax_memory_analysis(compiled)
        runner = compiled
        compile_seconds = time.perf_counter() - started_compile
    else:
        runner = _JAX_RUNNERS[key]
    started = time.perf_counter()
    output = runner(X_jax, target_jax, initial_jax)
    output[1].block_until_ready()
    elapsed = time.perf_counter() - started
    parameters, losses, _gradient, _normal, _damping, _multiplier, converged, accepted, rejected = output
    result = {
        "parameters": np.asarray(jax.device_get(parameters)),
        "losses": np.asarray(jax.device_get(losses)),
        "converged": np.asarray(jax.device_get(converged)),
        "accepted_steps": np.asarray(jax.device_get(accepted)),
        "rejected_steps": np.asarray(jax.device_get(rejected)),
    }
    result["memory_analysis"] = _JAX_MEMORY_ANALYSIS.get(key, {})
    return result, elapsed, compile_seconds


def _method_record(
    *,
    method: str,
    family: str,
    forest: ap.ExpressionForest,
    X: torch.Tensor,
    target: torch.Tensor,
    initial: torch.Tensor,
    true_parameter: float,
    steps: int,
    target_loss: float,
    lm_options: dict[str, Any],
    alpha: float,
) -> dict[str, Any]:
    if method == "jax_jit_lm":
        result, wall_seconds, compile_seconds = _jax_run(
            family=family,
            X=X,
            target=target,
            initial=initial,
            steps=steps,
            lm_options=lm_options,
            alpha=alpha,
        )
        losses = result["losses"]
        parameters = result["parameters"]
        converged = result["converged"]
        accepted = result["accepted_steps"]
        rejected = result["rejected_steps"]
        device_ms = None
        peak_allocated = None
        peak_reserved = None
        jax_memory_analysis = result["memory_analysis"]
    else:
        implementation = {
            "arraypull_fused_lm": "fused",
            "arraypull_materialized_lm": "materialized",
            "pytorch_func_lm": "torch_func",
        }[method]
        result, wall_seconds, device_ms, peak_allocated, peak_reserved = _torch_run(
            forest,
            X,
            target,
            initial,
            steps=steps,
            implementation=implementation,
            lm_options=lm_options,
        )
        losses = result.losses.detach().cpu().numpy()
        parameters = result.parameters.detach().cpu().numpy()
        converged = result.converged.detach().cpu().numpy()
        accepted = result.accepted_steps.detach().cpu().numpy()
        rejected = result.rejected_steps.detach().cpu().numpy()
        compile_seconds = 0.0
        jax_memory_analysis = None

    finite = np.isfinite(losses)
    successful = finite & (losses <= float(target_loss))
    successes = int(np.sum(successful))
    return {
        "method": method,
        "steps": int(steps),
        "wall_seconds": float(wall_seconds),
        "device_elapsed_ms": device_ms,
        "compile_seconds": float(compile_seconds),
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "jax_memory_analysis": jax_memory_analysis,
        "successes": successes,
        "success_rate": float(np.mean(successful)),
        "successful_refinements_per_second": float(successes / wall_seconds) if wall_seconds > 0 else math.inf,
        "finite_rate": float(np.mean(finite)),
        "converged_rate": float(np.mean(converged)),
        "median_final_loss": float(np.median(losses[finite])) if np.any(finite) else math.inf,
        "median_parameter_error": float(np.median(np.abs(parameters[:, 0] - true_parameter))),
        "median_accepted_steps": float(np.median(accepted)),
        "median_rejected_steps": float(np.median(rejected)),
    }


def _summarize(records: list[dict[str, Any]], bootstrap_resamples: int, seed: int) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    keys = ("family", "programs", "samples", "parameter_slots", "noise", "steps", "method")
    for record in records:
        grouped[tuple(record[key] for key in keys)].append(record)
    summaries = []
    for group_key, rows in sorted(grouped.items(), key=lambda item: tuple(map(str, item[0]))):
        summary = dict(zip(keys, group_key))
        for metric in (
            "wall_seconds",
            "success_rate",
            "successful_refinements_per_second",
            "median_final_loss",
            "median_parameter_error",
        ):
            values = [float(row[metric]) for row in rows]
            summary[metric] = {
                "summary": robust_summary(values),
                "bootstrap_median_95pct": bootstrap_median_ci(
                    values,
                    seed=seed + len(summaries) * 17 + len(metric),
                    resamples=int(bootstrap_resamples),
                ),
            }
        summaries.append(summary)
    return summaries


def _matched_comparisons(
    records: list[dict[str, Any]],
    *,
    bootstrap_resamples: int,
    seed: int,
) -> list[dict[str, Any]]:
    identity_keys = (
        "family",
        "programs",
        "samples",
        "parameter_slots",
        "noise",
        "steps",
        "seed",
        "repeat",
    )
    by_identity: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    for record in records:
        identity = tuple(record[key] for key in identity_keys)
        by_identity[identity][str(record["method"])] = record
    comparisons: dict[tuple[Any, ...], list[dict[str, float]]] = defaultdict(list)
    for identity, methods in by_identity.items():
        fused = methods.get("arraypull_fused_lm")
        if fused is None:
            continue
        for baseline_name, baseline in methods.items():
            if baseline_name == "arraypull_fused_lm":
                continue
            key = identity[:6] + (baseline_name,)
            comparisons[key].append(
                {
                    "time_speedup": float(baseline["wall_seconds"]) / float(fused["wall_seconds"]),
                    "successful_throughput_speedup": (
                        float(fused["successful_refinements_per_second"])
                        / float(baseline["successful_refinements_per_second"])
                        if float(baseline["successful_refinements_per_second"]) > 0
                        else math.inf
                    ),
                    "success_rate_delta": float(fused["success_rate"]) - float(baseline["success_rate"]),
                }
            )
    output = []
    comparison_keys = identity_keys[:6] + ("baseline",)
    for index, (key, rows) in enumerate(sorted(comparisons.items(), key=lambda item: tuple(map(str, item[0])))):
        item = dict(zip(comparison_keys, key))
        for metric in ("time_speedup", "successful_throughput_speedup", "success_rate_delta"):
            values = [row[metric] for row in rows]
            item[metric] = {
                "summary": robust_summary(values),
                "bootstrap_median_95pct": bootstrap_median_ci(
                    values,
                    seed=seed + index * 31 + len(metric),
                    resamples=int(bootstrap_resamples),
                ),
            }
        output.append(item)
    return output


@hydra.main(version_base=None, config_path="config", config_name="same_algorithm_lm")
def main(cfg: DictConfig) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    grid = _active_grid(cfg)
    lm_options = OmegaConf.to_container(cfg.lm, resolve=True)
    assert isinstance(lm_options, dict)
    methods = [str(item) for item in cfg.methods]
    run_id = utc_stamp("same_algorithm_lm")
    output_directory = ROOT / str(cfg.output.directory) / run_id
    output_directory.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, output_directory / "resolved_config.yaml", resolve=True)

    records: list[dict[str, Any]] = []
    rng = random.Random(int(cfg.experiment.seed))
    for family in grid["families"]:
        for programs in grid["programs"]:
            for samples in grid["samples"]:
                for parameter_slots in grid["parameter_slots"]:
                    for noise in grid["noise"]:
                        target_loss = (
                            float(cfg.experiment.target_loss_noiseless)
                            if float(noise) == 0
                            else max(
                                float(cfg.experiment.target_loss_noiseless),
                                float(cfg.experiment.target_loss_noise_multiplier) * float(noise) ** 2,
                            )
                        )
                        for seed_index in range(int(grid["seeds"])):
                            problem_seed = (
                                int(cfg.experiment.seed)
                                + seed_index
                                + int(programs) * 3
                                + int(samples) * 5
                                + int(parameter_slots) * 7
                            )
                            forest, X, target, initial, true_parameter = _make_problem(
                                family=str(family),
                                programs=int(programs),
                                samples=int(samples),
                                parameter_slots=int(parameter_slots),
                                noise=float(noise),
                                seed=problem_seed,
                                alpha=float(cfg.experiment.alpha),
                            )
                            for steps in grid["step_budgets"]:
                                compile_and_first_run: dict[str, float] = {}
                                for method in methods:
                                    for _ in range(int(cfg.experiment.warmup_runs)):
                                        warmup = _method_record(
                                            method=method,
                                            family=str(family),
                                            forest=forest,
                                            X=X,
                                            target=target,
                                            initial=initial,
                                            true_parameter=true_parameter,
                                            steps=int(steps),
                                            target_loss=target_loss,
                                            lm_options=lm_options,
                                            alpha=float(cfg.experiment.alpha),
                                        )
                                        compile_and_first_run.setdefault(
                                            method,
                                            float(warmup["wall_seconds"]) + float(warmup["compile_seconds"]),
                                        )
                                repeats = int(grid.get("measure_repeats", cfg.experiment.measure_repeats))
                                for repeat_index in range(repeats):
                                    order = methods[:]
                                    rng.shuffle(order)
                                    for method in order:
                                        record = _method_record(
                                            method=method,
                                            family=str(family),
                                            forest=forest,
                                            X=X,
                                            target=target,
                                            initial=initial,
                                            true_parameter=true_parameter,
                                            steps=int(steps),
                                            target_loss=target_loss,
                                            lm_options=lm_options,
                                            alpha=float(cfg.experiment.alpha),
                                        )
                                        record.update(
                                            {
                                                "family": str(family),
                                                "programs": int(programs),
                                                "samples": int(samples),
                                                "parameter_slots": int(parameter_slots),
                                                "noise": float(noise),
                                                "seed": int(problem_seed),
                                                "repeat": repeat_index,
                                                "target_loss": target_loss,
                                                "method_order": order,
                                                "compile_and_first_run_seconds": compile_and_first_run.get(method),
                                            }
                                        )
                                        records.append(record)

    payload = {
        "run_id": run_id,
        "scope": {
            "central_claim": "same LM state machine; normal-equation producer differs",
            "fused_formula_families": 1,
            "family_rows": list(grid["families"]),
            "warning": (
                "parameter_left and parameter_right are orientation/data ablations "
                "of one depth-1 EML operator family, not three independent formula families"
            ),
        },
        "resolved_config": OmegaConf.to_container(cfg, resolve=True),
        "environment": environment_snapshot(),
        "records": records,
        "summaries": _summarize(
            records,
            bootstrap_resamples=int(cfg.experiment.bootstrap_resamples),
            seed=int(cfg.experiment.seed),
        ),
        "matched_fused_comparisons": _matched_comparisons(
            records,
            bootstrap_resamples=int(cfg.experiment.bootstrap_resamples),
            seed=int(cfg.experiment.seed),
        ),
    }
    write_json(output_directory / "raw.json", payload)
    write_json(ROOT / "gpu" / "results" / "paper" / "same_algorithm_lm_latest.json", payload)
    print(output_directory)


if __name__ == "__main__":
    main()
