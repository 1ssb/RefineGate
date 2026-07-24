"""Independent numerical-optimization validation and crossover experiments."""

from __future__ import annotations

import statistics
import time
from typing import Any

import numpy as np

from .common import Ledger, maximum_absolute_error, paired_benchmark, robust_summary


def _imports():
    from pullback import gauss_newton_product, jacrev, scipy_value_and_grad

    return gauss_newton_product, jacrev, scipy_value_and_grad


def _optimization_problem(dimension: int, seed: int):
    rng = np.random.default_rng(seed)
    rows = 2 * dimension
    matrix = rng.normal(size=(rows, dimension)) / np.sqrt(dimension)
    target = rng.normal(size=dimension) * 0.3
    rhs = matrix @ target

    def objective(x):
        residual = matrix @ x - rhs
        regularizer = np.logaddexp(0.0, x) + np.log1p(x * x)
        return 0.5 * np.mean(residual * residual) + 0.02 * np.mean(regularizer)

    return objective, np.zeros(dimension, dtype=np.float64)


def run_scipy(config: dict[str, Any], ledger: Ledger) -> dict[str, Any]:
    try:
        from scipy.optimize import minimize
    except ImportError:
        ledger.add(
            "optimization_scipy",
            "scipy_available",
            False,
            metric="unavailable",
            threshold="installed",
        )
        return {"available": False}

    _, _, scipy_value_and_grad = _imports()
    rows: list[dict[str, Any]] = []
    repeats = int(config["optimization"]["repeats"])
    for dimension in config["optimization"]["dimensions"]:
        objective, x0 = _optimization_problem(int(dimension), 1000 + int(dimension))
        exact_times: list[float] = []
        finite_times: list[float] = []
        exact_results = []
        finite_results = []
        for repeat in range(repeats):
            order = ("exact", "finite") if repeat % 2 == 0 else ("finite", "exact")
            for mode in order:
                start = time.perf_counter()
                if mode == "exact":
                    result = minimize(
                        scipy_value_and_grad(objective),
                        x0,
                        jac=True,
                        method="L-BFGS-B",
                        options={"maxiter": 600, "gtol": 1e-9, "ftol": 1e-14},
                    )
                    exact_times.append(time.perf_counter() - start)
                    exact_results.append(result)
                else:
                    result = minimize(
                        lambda x: float(objective(x)),
                        x0,
                        jac="2-point",
                        method="L-BFGS-B",
                        options={"maxiter": 600, "gtol": 1e-9, "ftol": 1e-14},
                    )
                    finite_times.append(time.perf_counter() - start)
                    finite_results.append(result)

        exact = exact_results[-1]
        finite = finite_results[-1]
        objective_gap = abs(float(exact.fun) - float(finite.fun))
        solution_gap = maximum_absolute_error(exact.x, finite.x)
        speed_samples = [f / e for e, f in zip(exact_times, finite_times)]
        evaluation_reduction = float(finite.nfev) / max(1.0, float(exact.nfev))
        ledger.add(
            "optimization_scipy",
            f"dimension={dimension}:exact_success",
            bool(exact.success),
            metric=str(exact.message),
            threshold="success",
        )
        ledger.add(
            "optimization_scipy",
            f"dimension={dimension}:objective_agreement",
            objective_gap < 5e-8,
            metric=objective_gap,
            threshold=5e-8,
        )
        # This is a diagnostic gate, not a demand that tiny problems must speed up.
        ledger.add(
            "optimization_scipy",
            f"dimension={dimension}:evaluation_reduction",
            evaluation_reduction > 1.5,
            metric=evaluation_reduction,
            threshold=1.5,
        )
        rows.append(
            {
                "dimension": int(dimension),
                "exact_ad": {
                    "success": bool(exact.success),
                    "objective": float(exact.fun),
                    "iterations": int(exact.nit),
                    "function_evaluations": int(exact.nfev),
                    "gradient_evaluations": int(getattr(exact, "njev", 0)),
                    "timings_seconds": robust_summary(exact_times),
                },
                "two_point_finite_difference": {
                    "success": bool(finite.success),
                    "objective": float(finite.fun),
                    "iterations": int(finite.nit),
                    "function_evaluations": int(finite.nfev),
                    "gradient_evaluations": int(getattr(finite, "njev", 0)),
                    "timings_seconds": robust_summary(finite_times),
                },
                "objective_gap": objective_gap,
                "solution_max_gap": solution_gap,
                "function_evaluation_reduction_factor": evaluation_reduction,
                "paired_speedup_samples": speed_samples,
                "median_speedup": statistics.median(speed_samples),
            }
        )
    return {"available": True, "rows": rows}


def run_matrix_free(config: dict[str, Any], ledger: Ledger) -> dict[str, Any]:
    gauss_newton_product, jacrev, _ = _imports()
    rows: list[dict[str, Any]] = []
    repeats = max(5, int(config["optimization"]["repeats"]))
    for n_parameters, n_residuals in config["optimization"]["matrix_free_shapes"]:
        n_parameters, n_residuals = int(n_parameters), int(n_residuals)
        rng = np.random.default_rng(5000 + n_parameters + n_residuals)
        matrix = rng.normal(size=(n_residuals, n_parameters)) / np.sqrt(n_parameters)
        x = rng.normal(size=n_parameters)
        vector = rng.normal(size=n_parameters)

        def residual(z):
            q = matrix @ z
            return np.sin(q) + 0.05 * q * q

        def matrix_free():
            return gauss_newton_product(residual, x, vector)

        def dense():
            jacobian = jacrev(residual)(x).reshape(n_residuals, n_parameters)
            return jacobian.T @ (jacobian @ vector)

        got = matrix_free()
        expected = dense()
        error = maximum_absolute_error(got, expected)
        ledger.add(
            "optimization_matrix_free",
            f"shape={n_residuals}x{n_parameters}:correctness",
            error < 2e-10,
            metric=error,
            threshold=2e-10,
        )
        iterations = max(1, min(20, 10_000 // max(1, n_parameters * n_residuals)))
        timing = paired_benchmark(
            {"dense": dense, "matrix_free": matrix_free},
            baseline="dense",
            warmups=2,
            repeats=repeats,
            iterations=iterations,
            seed=7000 + n_parameters,
        )
        rows.append(
            {
                "n_parameters": n_parameters,
                "n_residuals": n_residuals,
                "dense_jacobian_elements": n_parameters * n_residuals,
                "matrix_free_largest_vector_elements": max(n_parameters, n_residuals),
                "max_error": error,
                "timing": timing,
            }
        )
    return {"rows": rows}


def run(config: dict[str, Any], ledger: Ledger) -> dict[str, Any]:
    return {
        "scipy_lbfgsb": run_scipy(config, ledger),
        "matrix_free_gauss_newton": run_matrix_free(config, ledger),
    }
