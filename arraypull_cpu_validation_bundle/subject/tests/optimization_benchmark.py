"""AD and numerical-optimization benchmark for the Pullback paper."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from pullback import (
    Tensor,
    checkpoint,
    gauss_newton_product,
    grad,
    jacrev,
    jvp,
    least_squares,
    scipy_value_and_grad,
    vjp,
)


CASES = 128


def _directional_difference(fun, x, direction, eps=1e-6):
    return (fun(x + eps * direction) - fun(x - eps * direction)) / (2.0 * eps)


def jvp_directional_cases(rng):
    passed = 0
    max_error = 0.0
    for _ in range(CASES):
        x = rng.normal(size=12)
        direction = rng.normal(size=12)
        direction /= np.linalg.norm(direction)
        a = rng.normal(size=(9, 12)) / np.sqrt(12)

        def fun(z):
            u = a @ z
            return np.mean(np.sin(u) * np.exp(-0.2 * u * u) + np.log1p(u * u))

        _, tangent = jvp(fun, x, direction)
        numeric = _directional_difference(fun, x, direction)
        error = abs(float(tangent) - float(numeric))
        max_error = max(max_error, error)
        passed += int(error < 2e-6)
    return passed, CASES, max_error


def transpose_identity_cases(rng):
    passed = 0
    max_error = 0.0
    for _ in range(CASES):
        n, m = 8, 13
        a = rng.normal(size=(m, n)) / np.sqrt(n)
        b = rng.normal(size=(m, n)) / np.sqrt(n)
        x = rng.normal(size=n)
        vector = rng.normal(size=n)
        cotangent = rng.normal(size=m)

        def fun(z):
            az, bz = a @ z, b @ z
            return np.sin(az) + 0.1 * bz * bz + np.logaddexp(0.0, az)

        _, jv = jvp(fun, x, vector)
        _, pullback = vjp(fun, x)
        jtw = pullback(cotangent)
        error = abs(float(np.vdot(cotangent, jv)) - float(np.vdot(vector, jtw)))
        max_error = max(max_error, error)
        passed += int(error < 2e-10)
    return passed, CASES, max_error


def gauss_newton_cases(rng):
    passed = 0
    max_error = 0.0
    min_curvature = np.inf
    for _ in range(CASES):
        n, m = 7, 11
        a = rng.normal(size=(m, n)) / np.sqrt(n)
        x = rng.normal(size=n)
        u = rng.normal(size=n)
        v = rng.normal(size=n)

        def residual(z):
            q = a @ z
            return np.sin(q) + 0.05 * q * q

        gu = gauss_newton_product(residual, x, u)
        gv = gauss_newton_product(residual, x, v)
        symmetry = abs(float(np.vdot(u, gv)) - float(np.vdot(v, gu)))
        curvature = float(np.vdot(v, gv))
        error = max(symmetry, max(0.0, -curvature))
        max_error = max(max_error, error)
        min_curvature = min(min_curvature, curvature)
        passed += int(symmetry < 2e-10 and curvature > -2e-10)
    return passed, CASES, max_error, min_curvature


def checkpoint_correctness_cases(rng, cases=32):
    passed = 0
    max_error = 0.0

    def block(z):
        for _ in range(12):
            z = np.tanh(0.97 * z + 0.03)
        return z

    rematerialized = checkpoint(block)
    for _ in range(cases):
        x0 = rng.normal(size=16)
        x1 = Tensor(x0.copy())
        y1 = x1
        for _ in range(8):
            y1 = block(y1)
        y1.sum().backward()

        x2 = Tensor(x0.copy())
        y2 = x2
        for _ in range(8):
            y2 = rematerialized(y2)
        y2.sum().backward()

        error = max(
            float(np.max(np.abs(y1.data - y2.data))),
            float(np.max(np.abs(x1.grad - x2.grad))),
        )
        max_error = max(max_error, error)
        passed += int(error < 2e-12)
    return passed, cases, max_error


def curve_fit_cases(rng, cases=32):
    passed = 0
    max_parameter_error = 0.0
    max_cost = 0.0
    iterations = []
    grid = np.linspace(0.0, 1.0, 96)
    for _ in range(cases):
        truth = np.array(
            [
                rng.uniform(0.8, 2.5),
                rng.uniform(-2.0, -0.3),
                rng.uniform(-0.4, 0.6),
            ]
        )
        observations = truth[0] * np.exp(truth[1] * grid) + truth[2]

        def residual(parameters):
            return parameters[0] * np.exp(parameters[1] * grid) + parameters[2] - observations

        start = truth + rng.normal(scale=np.array([0.25, 0.25, 0.2]))
        result = least_squares(
            residual,
            start,
            max_iter=30,
            damping=1e-2,
            gtol=2e-9,
            ftol=1e-14,
            cg_tol=1e-10,
        )
        error = float(np.max(np.abs(result.x - truth)))
        max_parameter_error = max(max_parameter_error, error)
        max_cost = max(max_cost, result.cost)
        iterations.append(result.nit)
        passed += int(result.success and error < 2e-5 and result.cost < 1e-10)
    return (
        passed,
        cases,
        max_parameter_error,
        max_cost,
        float(np.median(iterations)),
    )


def scipy_adapter_cases(rng, cases=16):
    try:
        from scipy.optimize import minimize
    except ImportError:
        return 0, 0, 0.0

    passed = 0
    max_error = 0.0
    for _ in range(cases):
        n = 10
        diagonal = np.exp(rng.uniform(-1.0, 1.0, size=n))
        target = rng.normal(size=n)

        def objective(x):
            d = x - target
            return 0.5 * np.sum(diagonal * d * d)

        start = rng.normal(size=n)
        result = minimize(
            scipy_value_and_grad(objective),
            start,
            jac=True,
            method="BFGS",
            options={"gtol": 1e-10, "maxiter": 300},
        )
        error = float(np.max(np.abs(result.x - target)))
        max_error = max(max_error, error)
        passed += int(error < 2e-5 and np.linalg.norm(result.jac, ord=np.inf) < 2e-6)
    return passed, cases, max_error


def _dense_vs_matrix_free(seed=71, trials=7, n=48, m=96):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(m, n)) / np.sqrt(n)
    b = rng.normal(size=(m, n)) / np.sqrt(n)
    x = rng.normal(size=n)
    vector = rng.normal(size=n)

    def residual(z):
        az, bz = a @ z, b @ z
        return np.sin(az) + 0.05 * bz * bz

    # Warm-up and equivalence.
    matrix_free = gauss_newton_product(residual, x, vector)
    dense_jac = jacrev(residual)(x).reshape(m, n)
    dense = dense_jac.T @ (dense_jac @ vector)
    max_error = float(np.max(np.abs(matrix_free - dense)))

    mf_samples, dense_samples, ratios = [], [], []
    for trial in range(trials):
        order = ("matrix_free", "dense") if trial % 2 == 0 else ("dense", "matrix_free")
        measured = {}
        for mode in order:
            start = time.perf_counter()
            if mode == "matrix_free":
                gauss_newton_product(residual, x, vector)
            else:
                jac = jacrev(residual)(x).reshape(m, n)
                jac.T @ (jac @ vector)
            measured[mode] = time.perf_counter() - start
        mf_samples.append(measured["matrix_free"])
        dense_samples.append(measured["dense"])
        ratios.append(measured["dense"] / measured["matrix_free"])

    return {
        "n_parameters": n,
        "n_residuals": m,
        "max_error": max_error,
        "matrix_free_median_seconds": float(np.median(mf_samples)),
        "dense_median_seconds": float(np.median(dense_samples)),
        "speedup": float(np.median(ratios)),
        "dense_jacobian_elements": n * m,
        "matrix_free_largest_vector_elements": max(n, m),
    }


def _checkpoint_profile(width=256, blocks=20, steps_per_block=50, trials=7):
    def block(z):
        for _ in range(steps_per_block):
            z = np.tanh(0.999 * z + 0.001)
        return z

    rematerialized = checkpoint(block)

    def run(use_checkpoint):
        x = Tensor(np.linspace(-1.0, 1.0, width))
        y = x
        for _ in range(blocks):
            y = rematerialized(y) if use_checkpoint else block(y)
        loss = y.sum()
        nodes = loss.graph_size()
        loss.backward()
        return nodes, x.grad

    direct_nodes, direct_grad = run(False)
    checkpoint_nodes, checkpoint_grad = run(True)
    error = float(np.max(np.abs(direct_grad - checkpoint_grad)))

    direct_samples, checkpoint_samples, ratios = [], [], []
    for trial in range(trials):
        order = (False, True) if trial % 2 == 0 else (True, False)
        measured = {}
        for use_checkpoint in order:
            start = time.perf_counter()
            run(use_checkpoint)
            measured[use_checkpoint] = time.perf_counter() - start
        direct_samples.append(measured[False])
        checkpoint_samples.append(measured[True])
        ratios.append(measured[True] / measured[False])

    return {
        "blocks": blocks,
        "steps_per_block": steps_per_block,
        "direct_nodes": direct_nodes,
        "checkpoint_nodes": checkpoint_nodes,
        "retained_node_reduction_fraction": 1.0 - checkpoint_nodes / direct_nodes,
        "gradient_max_error": error,
        "direct_median_seconds": float(np.median(direct_samples)),
        "checkpoint_median_seconds": float(np.median(checkpoint_samples)),
        "time_overhead": float(np.median(ratios)),
    }


def run(seed=2026):
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    rows = {}
    max_errors = {}

    for name, fn in (
        ("jvp_directional", jvp_directional_cases),
        ("jvp_vjp_transpose", transpose_identity_cases),
    ):
        passed, total, error = fn(rng)
        rows[name] = {"passed": passed, "total": total}
        max_errors[name] = error

    passed, total, error, min_curvature = gauss_newton_cases(rng)
    rows["gauss_newton_operator"] = {"passed": passed, "total": total}
    max_errors["gauss_newton_operator"] = error

    passed, total, error = checkpoint_correctness_cases(rng)
    rows["checkpoint_correctness"] = {"passed": passed, "total": total}
    max_errors["checkpoint_correctness"] = error

    p, t, parameter_error, max_cost, median_iterations = curve_fit_cases(rng)
    rows["matrix_free_least_squares"] = {"passed": p, "total": t}

    p, t, scipy_error = scipy_adapter_cases(rng)
    if t:
        rows["scipy_one_line_adapter"] = {"passed": p, "total": t}

    passed_total = sum(row["passed"] for row in rows.values())
    case_total = sum(row["total"] for row in rows.values())
    return {
        "categories": rows,
        "passed": passed_total,
        "total": case_total,
        "max_errors": max_errors,
        "minimum_gauss_newton_curvature": min_curvature,
        "max_curve_parameter_error": parameter_error,
        "max_curve_fit_cost": max_cost,
        "median_curve_fit_iterations": median_iterations,
        "max_scipy_solution_error": scipy_error,
        "dense_vs_matrix_free": _dense_vs_matrix_free(),
        "checkpoint_profile": _checkpoint_profile(),
        "elapsed_seconds": time.perf_counter() - start,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = run(args.seed)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return

    print("=" * 72)
    print(f"{'Differentiation / optimization':32s} {'passed':>8s} / {'total':<8s}")
    print("-" * 72)
    for name, row in result["categories"].items():
        print(f"{name:32s} {row['passed']:8d} / {row['total']:<8d}")
    print("-" * 72)
    print(f"{'TOTAL':32s} {result['passed']:8d} / {result['total']:<8d}")
    dense = result["dense_vs_matrix_free"]
    ckpt = result["checkpoint_profile"]
    print(f"matrix-free J^T J v speedup={dense['speedup']:.2f}x")
    print(f"checkpoint retained-node reduction={100*ckpt['retained_node_reduction_fraction']:.1f}%")
    print(f"checkpoint time overhead={ckpt['time_overhead']:.2f}x")
    print(f"elapsed={result['elapsed_seconds']:.3f}s")
    print("=" * 72)


if __name__ == "__main__":
    main()
