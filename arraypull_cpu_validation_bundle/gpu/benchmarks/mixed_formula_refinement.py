#!/usr/bin/env python
"""Mixed-formula refinement benchmark with Hydra-managed formula families."""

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
import sympy as sp
import torch
from omegaconf import DictConfig, OmegaConf

import arraypull as ap
from gpu.common import bootstrap_median_ci, environment_snapshot, robust_summary, utc_stamp, write_json


def _active_grid(cfg: DictConfig) -> dict[str, Any]:
    source = cfg.quick if bool(cfg.experiment.quick) else cfg.grid
    return OmegaConf.to_container(source, resolve=True)  # type: ignore[return-value]


def _make_problem(
    formula_cfg: DictConfig,
    *,
    fits: int,
    samples: int,
    noise: float,
    seed: int,
) -> tuple[ap.FormulaProgram, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, object]:
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    variable_symbols = tuple(sp.Symbol(str(name)) for name in formula_cfg.variables)
    parameter_symbols = tuple(sp.Symbol(str(name)) for name in formula_cfg.parameters)
    expression = sp.sympify(str(formula_cfg.expression))
    true_parameters = torch.tensor(list(formula_cfg.true_parameters), dtype=torch.float32)
    low = torch.tensor(list(formula_cfg.initial_low), dtype=torch.float32)
    high = torch.tensor(list(formula_cfg.initial_high), dtype=torch.float32)
    initial = low + (high - low) * torch.rand((fits, len(parameter_symbols)), generator=generator)
    X = torch.linspace(
        float(formula_cfg.x_low),
        float(formula_cfg.x_high),
        int(samples),
        dtype=torch.float32,
    ).reshape(-1, len(variable_symbols))
    truth_program = ap.compile_sympy(
        expression,
        variables=variable_symbols,
        parameter_symbols=parameter_symbols,
        parameters=true_parameters.reshape(1, -1),
    )
    target = truth_program.evaluate(X)[0]
    if float(noise):
        target = target + float(noise) * torch.randn(target.shape, generator=generator)
    X = X.cuda()
    target = target.cuda()
    initial = initial.cuda()
    program = ap.compile_sympy(
        expression,
        variables=variable_symbols,
        parameter_symbols=parameter_symbols,
        parameters=initial,
    )
    return program, X, target, initial, true_parameters.numpy(), expression


def _arraypull_record(
    *,
    method: str,
    program: ap.FormulaProgram,
    X: torch.Tensor,
    target: torch.Tensor,
    initial: torch.Tensor,
    true_parameters: np.ndarray,
    steps: int,
    target_loss: float,
    lm_options: dict[str, Any],
) -> dict[str, Any]:
    implementation = {
        "arraypull_native_eager_lm": "eager",
        "torch_compile_native_lm": "torch_compile",
    }[method]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    started = time.perf_counter()
    start_event.record()
    result = program.fit(
        X,
        target,
        parameters=initial,
        steps=int(steps),
        implementation=implementation,
        **lm_options,
    )
    end_event.record()
    torch.cuda.synchronize()
    wall = time.perf_counter() - started
    losses = result.losses.detach().cpu().numpy()
    parameters = result.parameters.detach().cpu().numpy()
    success = np.isfinite(losses) & (losses <= float(target_loss))
    parameter_error = np.linalg.norm(parameters - true_parameters[None, :], axis=1)
    return {
        "method": method,
        "steps": int(steps),
        "wall_seconds": float(wall),
        "device_elapsed_ms": float(start_event.elapsed_time(end_event)),
        "fits_timed": int(parameters.shape[0]),
        "successful_fits": int(np.sum(success)),
        "success_rate": float(np.mean(success)),
        "successful_refinements_per_second": float(np.sum(success) / wall),
        "median_final_loss": float(np.median(losses[np.isfinite(losses)])),
        "median_parameter_error": float(np.median(parameter_error)),
        "invalid_rate": float(np.mean(result.invalid.detach().cpu().numpy())),
        "converged_rate": float(np.mean(result.converged.detach().cpu().numpy())),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "normal_equation_implementation": result.normal_equation_implementation,
    }


def _scipy_record(
    *,
    expression,
    formula_cfg: DictConfig,
    X: torch.Tensor,
    target: torch.Tensor,
    initial: torch.Tensor,
    true_parameters: np.ndarray,
    steps: int,
    target_loss: float,
    fits: int,
    method: str,
) -> dict[str, Any]:
    import scipy.optimize

    variable_symbols = tuple(sp.Symbol(str(name)) for name in formula_cfg.variables)
    parameter_symbols = tuple(sp.Symbol(str(name)) for name in formula_cfg.parameters)
    function = sp.lambdify((*variable_symbols, *parameter_symbols), expression, modules="numpy")
    derivative_functions = [
        sp.lambdify((*variable_symbols, *parameter_symbols), sp.diff(expression, parameter), modules="numpy")
        for parameter in parameter_symbols
    ]
    X_numpy = X.detach().cpu().numpy()
    target_numpy = target.detach().cpu().numpy()
    initial_numpy = initial[:fits].detach().cpu().numpy()

    def arguments(theta):
        return tuple(X_numpy[:, index] for index in range(X_numpy.shape[1])) + tuple(theta)

    losses = []
    parameters = []
    successes = []
    evaluations = []
    started = time.perf_counter()
    for initial_row in initial_numpy:
        def residual(theta):
            value = np.asarray(function(*arguments(theta)), dtype=np.float64)
            return np.broadcast_to(value, target_numpy.shape) - target_numpy

        def jacobian(theta):
            columns = []
            for derivative in derivative_functions:
                value = np.asarray(derivative(*arguments(theta)), dtype=np.float64)
                columns.append(np.broadcast_to(value, target_numpy.shape))
            return np.stack(columns, axis=1)

        result = scipy.optimize.least_squares(
            residual,
            initial_row,
            jac=jacobian,
            method=str(method),
            max_nfev=int(steps),
        )
        loss = 0.5 * float(np.mean(result.fun * result.fun))
        losses.append(loss)
        parameters.append(result.x)
        successes.append(math.isfinite(loss) and loss <= float(target_loss))
        evaluations.append(int(result.nfev))
    wall = time.perf_counter() - started
    parameter_array = np.asarray(parameters)
    parameter_error = np.linalg.norm(parameter_array - true_parameters[None, :], axis=1)
    successes_count = int(np.sum(successes))
    return {
        "method": "scipy_least_squares",
        "steps": int(steps),
        "wall_seconds": float(wall),
        "device_elapsed_ms": None,
        "fits_timed": int(fits),
        "successful_fits": successes_count,
        "success_rate": float(np.mean(successes)),
        "successful_refinements_per_second": float(successes_count / wall),
        "median_final_loss": float(np.median(losses)),
        "median_parameter_error": float(np.median(parameter_error)),
        "invalid_rate": float(np.mean(~np.isfinite(losses))),
        "converged_rate": float(np.mean(successes)),
        "median_function_evaluations": float(np.median(evaluations)),
        "peak_allocated_bytes": None,
        "peak_reserved_bytes": None,
        "normal_equation_implementation": "scipy_exact_jacobian_minpack",
    }


_JAX_RUNNERS: dict[tuple[object, ...], object] = {}
_JAX_MEMORY_ANALYSIS: dict[tuple[object, ...], dict[str, int | None]] = {}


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


def _jax_record(
    *,
    expression,
    formula_cfg: DictConfig,
    X: torch.Tensor,
    target: torch.Tensor,
    initial: torch.Tensor,
    true_parameters: np.ndarray,
    steps: int,
    target_loss: float,
    lm_options: dict[str, Any],
) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp

    fits = int(initial.shape[0])
    samples = int(X.shape[0])
    parameter_count = int(initial.shape[1])
    key = (
        str(expression),
        fits,
        samples,
        parameter_count,
        int(steps),
        tuple(sorted((key, str(value)) for key, value in lm_options.items())),
    )
    runner = _JAX_RUNNERS.get(key)
    compile_seconds = 0.0
    if runner is None:
        variable_symbols = tuple(sp.Symbol(str(name)) for name in formula_cfg.variables)
        parameter_symbols = tuple(sp.Symbol(str(name)) for name in formula_cfg.parameters)
        formula = sp.lambdify((*variable_symbols, *parameter_symbols), expression, modules="jax")
        initial_damping = float(lm_options["initial_damping"])
        acceptance_threshold = float(lm_options["acceptance_threshold"])
        max_step_norm = float(lm_options["max_step_norm"])
        gradient_tol = float(lm_options["gradient_tol"])
        step_tol = float(lm_options["step_tol"])
        cost_tol = float(lm_options["cost_tol"])
        max_abs_parameter = float(lm_options["max_abs_parameter"])
        scale_floor = float(lm_options["scale_floor"])

        def evaluate_one(X_value, parameter_row):
            arguments = tuple(X_value[:, index] for index in range(len(variable_symbols)))
            values = formula(*arguments, *tuple(parameter_row[index] for index in range(parameter_count)))
            return jnp.broadcast_to(jnp.asarray(values), (samples,))

        jacobian_one = jax.jacfwd(evaluate_one, argnums=1)

        def normal_equations(X_value, target_value, parameters):
            predictions = jax.vmap(evaluate_one, in_axes=(None, 0))(X_value, parameters)
            jacobian = jax.vmap(jacobian_one, in_axes=(None, 0))(X_value, parameters)
            finite = jnp.isfinite(predictions) & jnp.isfinite(target_value)[None, :]
            row_valid = jnp.all(finite, axis=1)
            residual = jnp.where(row_valid[:, None], predictions - target_value[None, :], 0.0)
            jacobian = jnp.where(row_valid[:, None, None], jacobian, 0.0)
            loss = 0.5 * jnp.mean(residual * residual, axis=1)
            gradient = jnp.einsum("pn,pnk->pk", residual, jacobian) / samples
            normal = jnp.einsum("pni,pnj->pij", jacobian, jacobian) / samples
            return jnp.where(row_valid, loss, jnp.inf), gradient, normal

        def run(X_value, target_value, initial_value):
            losses, gradient, normal = normal_equations(X_value, target_value, initial_value)
            state = (
                initial_value,
                losses,
                gradient,
                normal,
                jnp.full((fits,), initial_damping, dtype=initial_value.dtype),
                jnp.full((fits,), 2.0, dtype=initial_value.dtype),
                jnp.zeros((fits,), dtype=jnp.bool_),
            )

            def body(_iteration, state):
                parameters, losses, gradient, normal, damping, multiplier, converged = state
                gradient_norm = jnp.linalg.norm(jnp.where(jnp.isfinite(gradient), gradient, 0.0), axis=1)
                converged = converged | (jnp.isfinite(losses) & (gradient_norm <= gradient_tol))
                active = (~converged) & jnp.isfinite(losses)
                diagonal = jnp.maximum(jnp.abs(jnp.diagonal(normal, axis1=-2, axis2=-1)), scale_floor)
                system = normal + damping[:, None, None] * jax.vmap(jnp.diag)(diagonal)
                delta = jnp.linalg.solve(system, -gradient[..., None])[..., 0]
                solve_ok = jnp.all(jnp.isfinite(delta), axis=1)
                delta_norm = jnp.linalg.norm(delta, axis=1)
                delta = delta * jnp.minimum(
                    1.0,
                    max_step_norm / (delta_norm + jnp.finfo(initial_value.dtype).eps),
                )[:, None]
                delta_norm = jnp.linalg.norm(delta, axis=1)
                trial_parameters = jnp.clip(parameters + delta, -max_abs_parameter, max_abs_parameter)
                trial_loss, trial_gradient, trial_normal = normal_equations(X_value, target_value, trial_parameters)
                predicted = -(
                    jnp.sum(gradient * delta, axis=1)
                    + 0.5 * jnp.einsum("pi,pij,pj->p", delta, normal, delta)
                )
                actual = losses - trial_loss
                gain = jnp.where(predicted > 0, actual / predicted, -jnp.inf)
                accepted = (
                    active
                    & solve_ok
                    & jnp.isfinite(trial_loss)
                    & (actual > 0)
                    & (gain > acceptance_threshold)
                )
                rejected = active & (~accepted)
                parameters = jnp.where(accepted[:, None], trial_parameters, parameters)
                losses = jnp.where(accepted, trial_loss, losses)
                gradient = jnp.where(accepted[:, None], trial_gradient, gradient)
                normal = jnp.where(accepted[:, None, None], trial_normal, normal)
                factor = jnp.clip(1.0 - (2.0 * gain - 1.0) ** 3, 1.0 / 3.0, 0.95)
                damping = jnp.where(
                    accepted,
                    jnp.maximum(damping * factor, 1e-12),
                    jnp.where(rejected, jnp.minimum(damping * multiplier, 1e12), damping),
                )
                multiplier = jnp.where(
                    accepted,
                    2.0,
                    jnp.where(rejected, jnp.minimum(multiplier * 2.0, 1e6), multiplier),
                )
                gradient_norm = jnp.linalg.norm(jnp.where(jnp.isfinite(gradient), gradient, 0.0), axis=1)
                parameter_norm = jnp.linalg.norm(parameters, axis=1)
                small_step = accepted & (delta_norm <= step_tol * (step_tol + parameter_norm))
                small_cost = accepted & (
                    jnp.abs(actual) <= cost_tol * jnp.maximum(jnp.abs(losses), 1.0)
                )
                converged = converged | (
                    jnp.isfinite(losses)
                    & ((gradient_norm <= gradient_tol) | small_step | small_cost)
                )
                return parameters, losses, gradient, normal, damping, multiplier, converged

            return jax.lax.fori_loop(0, int(steps), body, state)

        runner = jax.jit(run)

    X_jax = jnp.asarray(X.detach().cpu().numpy())
    target_jax = jnp.asarray(target.detach().cpu().numpy())
    initial_jax = jnp.asarray(initial.detach().cpu().numpy())
    if key not in _JAX_RUNNERS:
        started_compile = time.perf_counter()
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
    wall = time.perf_counter() - started
    parameters = np.asarray(jax.device_get(output[0]))
    losses = np.asarray(jax.device_get(output[1]))
    converged = np.asarray(jax.device_get(output[-1]))
    success = np.isfinite(losses) & (losses <= float(target_loss))
    parameter_error = np.linalg.norm(parameters - true_parameters[None, :], axis=1)
    return {
        "method": "jax_jit_autodiff_lm",
        "steps": int(steps),
        "wall_seconds": float(wall),
        "compile_seconds": float(compile_seconds),
        "device_elapsed_ms": None,
        "fits_timed": fits,
        "successful_fits": int(np.sum(success)),
        "success_rate": float(np.mean(success)),
        "successful_refinements_per_second": float(np.sum(success) / wall),
        "median_final_loss": float(np.median(losses[np.isfinite(losses)])),
        "median_parameter_error": float(np.median(parameter_error)),
        "invalid_rate": float(np.mean(~np.isfinite(losses))),
        "converged_rate": float(np.mean(converged)),
        "peak_allocated_bytes": None,
        "peak_reserved_bytes": None,
        "jax_memory_analysis": _JAX_MEMORY_ANALYSIS.get(key, {}),
        "normal_equation_implementation": "jax_jit_jacfwd_materialized",
    }


def _summaries(records: list[dict[str, Any]], *, resamples: int, seed: int) -> list[dict[str, Any]]:
    keys = ("family", "fits", "samples", "noise", "steps", "method")
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[tuple(record[key] for key in keys)].append(record)
    output = []
    for index, (group, rows) in enumerate(sorted(grouped.items(), key=lambda item: tuple(map(str, item[0])))):
        item = dict(zip(keys, group))
        for metric in (
            "wall_seconds",
            "success_rate",
            "successful_refinements_per_second",
            "median_final_loss",
            "median_parameter_error",
        ):
            values = [float(row[metric]) for row in rows]
            item[metric] = {
                "summary": robust_summary(values),
                "bootstrap_median_95pct": bootstrap_median_ci(
                    values,
                    seed=seed + index * 23 + len(metric),
                    resamples=int(resamples),
                ),
            }
        output.append(item)
    return output


@hydra.main(version_base=None, config_path="config", config_name="mixed_formula_refinement")
def main(cfg: DictConfig) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    grid = _active_grid(cfg)
    lm_options = OmegaConf.to_container(cfg.lm, resolve=True)
    assert isinstance(lm_options, dict)
    run_id = utc_stamp("mixed_formula_refinement")
    output_directory = ROOT / str(cfg.output.directory) / run_id
    output_directory.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, output_directory / "resolved_config.yaml", resolve=True)
    rng = random.Random(int(cfg.experiment.seed))
    records: list[dict[str, Any]] = []

    for family in grid["families"]:
        formula_cfg = cfg.formulas[str(family)]
        for fits in grid["fits"]:
            for samples in grid["samples"]:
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
                        problem_seed = int(cfg.experiment.seed) + seed_index + int(fits) * 3 + int(samples) * 7
                        program, X, target, initial, truth, expression = _make_problem(
                            formula_cfg,
                            fits=int(fits),
                            samples=int(samples),
                            noise=float(noise),
                            seed=problem_seed,
                        )
                        for steps in grid["steps"]:
                            methods = [str(item) for item in cfg.methods]
                            compile_and_first_run: dict[str, float] = {}
                            for method in methods:
                                if method in {"scipy_least_squares", "jax_jit_autodiff_lm"}:
                                    continue
                                for _ in range(int(cfg.experiment.warmup_runs)):
                                    warmup = _arraypull_record(
                                        method=method,
                                        program=program,
                                        X=X,
                                        target=target,
                                        initial=initial,
                                        true_parameters=truth,
                                        steps=int(steps),
                                        target_loss=target_loss,
                                        lm_options=lm_options,
                                    )
                                    compile_and_first_run.setdefault(
                                        method,
                                        float(warmup["wall_seconds"]),
                                    )
                            repeats = int(grid.get("measure_repeats", cfg.experiment.measure_repeats))
                            for repeat_index in range(repeats):
                                order = methods[:]
                                rng.shuffle(order)
                                for method in order:
                                    if method == "scipy_least_squares":
                                        record = _scipy_record(
                                            expression=expression,
                                            formula_cfg=formula_cfg,
                                            X=X,
                                            target=target,
                                            initial=initial,
                                            true_parameters=truth,
                                            steps=int(steps),
                                            target_loss=target_loss,
                                            fits=min(int(cfg.scipy.fits), int(fits)),
                                            method=str(cfg.scipy.method),
                                        )
                                    elif method == "jax_jit_autodiff_lm":
                                        record = _jax_record(
                                            expression=expression,
                                            formula_cfg=formula_cfg,
                                            X=X,
                                            target=target,
                                            initial=initial,
                                            true_parameters=truth,
                                            steps=int(steps),
                                            target_loss=target_loss,
                                            lm_options=lm_options,
                                        )
                                    else:
                                        record = _arraypull_record(
                                            method=method,
                                            program=program,
                                            X=X,
                                            target=target,
                                            initial=initial,
                                            true_parameters=truth,
                                            steps=int(steps),
                                            target_loss=target_loss,
                                            lm_options=lm_options,
                                        )
                                    record.update(
                                        {
                                            "family": str(family),
                                            "expression": str(formula_cfg.expression),
                                            "fits": int(fits),
                                            "samples": int(samples),
                                            "noise": float(noise),
                                            "seed": int(problem_seed),
                                            "repeat": int(repeat_index),
                                            "target_loss": target_loss,
                                            "method_order": order,
                                        }
                                    )
                                    if method == "jax_jit_autodiff_lm" and float(
                                        record.get("compile_seconds", 0.0)
                                    ) > 0:
                                        compile_and_first_run.setdefault(
                                            method,
                                            float(record["compile_seconds"])
                                            + float(record["wall_seconds"]),
                                        )
                                    record["compile_and_first_run_seconds"] = (
                                        compile_and_first_run.get(method)
                                    )
                                    records.append(record)

    payload = {
        "run_id": run_id,
        "scope": {
            "execution": "native mixed-operator materialized forward mode",
            "fused": False,
            "scipy_note": "SciPy is timed on an explicitly reported subset and is not a same-population throughput row",
        },
        "resolved_config": OmegaConf.to_container(cfg, resolve=True),
        "environment": environment_snapshot(),
        "records": records,
        "summaries": _summaries(
            records,
            resamples=int(cfg.experiment.bootstrap_resamples),
            seed=int(cfg.experiment.seed),
        ),
    }
    write_json(output_directory / "raw.json", payload)
    write_json(ROOT / "gpu" / "results" / "paper" / "mixed_formula_refinement_latest.json", payload)
    print(output_directory)


if __name__ == "__main__":
    main()
