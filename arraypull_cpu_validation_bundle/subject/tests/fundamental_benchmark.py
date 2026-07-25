"""Reproducible AD-focused benchmark for the protocol-first revision."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from eml_autograd import (
    SUPPORTED_NUMPY_FUNCTIONS,
    SUPPORTED_NUMPY_UFUNCS,
    Tensor,
    grad,
    register_primitive,
    vjp,
)
from eml_autograd import eml as E


CASES = 128


def _directional_difference(fun, x, direction, eps=1e-6):
    return (fun(x + eps * direction) - fun(x - eps * direction)) / (2.0 * eps)


def numpy_protocol_cases(rng):
    passed = 0
    max_error = 0.0
    for i in range(CASES):
        x = rng.normal(size=8)
        direction = rng.normal(size=8)
        direction /= np.linalg.norm(direction)
        scale = 0.3 + 0.01 * (i % 7)

        def fun(z):
            core = np.sin(z) * np.exp(-scale * z * z)
            stable = np.logaddexp(0.0, z) + np.log1p(z * z)
            return np.mean(core + stable)

        auto = float(np.vdot(grad(fun)(x), direction))
        numeric = float(_directional_difference(fun, x, direction))
        error = abs(auto - numeric)
        max_error = max(max_error, error)
        passed += int(error < 2e-6)
    return passed, CASES, max_error


def broadcast_and_shape_cases(rng):
    passed = 0
    max_error = 0.0
    offsets = np.linspace(-0.7, 0.9, 5)
    for _ in range(CASES):
        x = rng.normal(size=6)
        direction = rng.normal(size=6)
        direction /= np.linalg.norm(direction)

        def fun(z):
            matrix = np.reshape(z, (2, 3)).T
            joined = np.concatenate([matrix, -matrix], axis=1)
            mixed = np.logaddexp(joined[:, :, None], offsets[None, None, :])
            return np.mean(mixed)

        auto = float(np.vdot(grad(fun)(x), direction))
        numeric = float(_directional_difference(fun, x, direction))
        error = abs(auto - numeric)
        max_error = max(max_error, error)
        passed += int(error < 2e-6)
    return passed, CASES, max_error


def vjp_cases(rng):
    passed = 0
    max_error = 0.0
    for _ in range(CASES):
        x = rng.normal(size=16)
        cotangent = rng.normal(size=16)
        _, pullback = vjp(lambda z: np.sin(z) * np.exp(0.2 * z), x)
        got = pullback(cotangent)
        expected = cotangent * np.exp(0.2 * x) * (np.cos(x) + 0.2 * np.sin(x))
        error = float(np.max(np.abs(got - expected)))
        max_error = max(max_error, error)
        passed += int(error < 2e-12)
    return passed, CASES, max_error


def fused_eml_cases(rng):
    passed = 0
    max_error = 0.0
    for _ in range(CASES):
        x0 = rng.normal(size=12)
        y0 = np.exp(rng.normal(size=12)) + 0.1
        x1, y1 = Tensor(x0.copy()), Tensor(y0.copy())
        f1 = E.eml(x1, y1).sum()
        f1.backward()
        x2, y2 = Tensor(x0.copy()), Tensor(y0.copy())
        f2 = E.eml_decomposed(x2, y2).sum()
        f2.backward()
        error = max(
            float(np.max(np.abs(f1.data - f2.data))),
            float(np.max(np.abs(x1.grad - x2.grad))),
            float(np.max(np.abs(y1.grad - y2.grad))),
        )
        max_error = max(max_error, error)
        passed += int(error < 2e-12)
    return passed, CASES, max_error


def external_primitive_cases(rng):
    ufunc = np.frompyfunc(lambda x: x**3 + 2.0 * x, 1, 1)
    register_primitive(
        ufunc,
        lambda g, out, x: (g * (3.0 * x * x + 2.0),),
        name="cubic_external",
    )
    passed = 0
    max_error = 0.0
    for _ in range(CASES):
        x = rng.normal(size=10)

        def fun(z):
            return np.mean(ufunc(z))

        got = grad(fun)(x)
        expected = (3.0 * x * x + 2.0) / x.size
        error = float(np.max(np.abs(got - expected)))
        max_error = max(max_error, error)
        passed += int(error < 2e-12)
    return passed, CASES, max_error


def deep_tape_case(depth=10000):
    x = Tensor(np.array(0.25))
    y = x
    for _ in range(depth):
        y = y * 1.000001 + 0.0001
    y.backward()
    expected = 1.000001**depth
    error = abs(float(x.grad) - expected)
    return int(error < 2e-10), 1, error, y.graph_size()


def build_eml_chain(fused, width=4096, depth=64):
    x = Tensor(np.full(width, 0.15))
    y = Tensor(np.full(width, 1.7))
    z = x
    op = E.eml if fused else E.eml_decomposed
    for _ in range(depth):
        z = op(z * 0.01, y)
    loss = z.sum()
    loss.backward()
    return loss.graph_size()


def time_eml_chains(trials=21, width=1024, depth=256):
    """Paired, order-balanced forward+reverse timings."""
    for _ in range(3):
        build_eml_chain(True, width=width, depth=depth)
        build_eml_chain(False, width=width, depth=depth)
    fused_samples, decomposed_samples, ratios = [], [], []
    for trial in range(trials):
        order = (True, False) if trial % 2 == 0 else (False, True)
        measured = {}
        for fused in order:
            start = time.perf_counter()
            build_eml_chain(fused, width=width, depth=depth)
            measured[fused] = time.perf_counter() - start
        fused_samples.append(measured[True])
        decomposed_samples.append(measured[False])
        ratios.append(measured[False] / measured[True])
    return (
        float(np.median(fused_samples)),
        float(np.median(decomposed_samples)),
        float(np.median(ratios)),
    )


def time_reusable_pullback(seed=17, trials=11, cotangents=64, width=4096):
    """Compare one retained linearization with retracing for every cotangent."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=width)
    seeds = rng.normal(size=(cotangents, width))

    def fun(z):
        return np.sin(z) * np.exp(0.2 * z) + np.log1p(z * z)

    for _ in range(3):
        _, pullback = vjp(fun, x)
        pullback(seeds[0])

    reuse_samples, retrace_samples, ratios = [], [], []
    for trial in range(trials):
        order = ("reuse", "retrace") if trial % 2 == 0 else ("retrace", "reuse")
        measured = {}
        for mode in order:
            start = time.perf_counter()
            if mode == "reuse":
                _, pullback = vjp(fun, x)
                for seed_vector in seeds:
                    pullback(seed_vector)
            else:
                for seed_vector in seeds:
                    _, pullback = vjp(fun, x)
                    pullback(seed_vector)
            measured[mode] = time.perf_counter() - start
        reuse_samples.append(measured["reuse"])
        retrace_samples.append(measured["retrace"])
        ratios.append(measured["retrace"] / measured["reuse"])
    return (
        float(np.median(reuse_samples)),
        float(np.median(retrace_samples)),
        float(np.median(ratios)),
    )


def run(seed=2026):
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    rows = {}
    max_errors = {}

    for name, fn in (
        ("numpy_protocol", numpy_protocol_cases),
        ("broadcast_shape", broadcast_and_shape_cases),
        ("vjp", vjp_cases),
        ("fused_eml_equivalence", fused_eml_cases),
        ("external_primitive", external_primitive_cases),
    ):
        passed, total, error = fn(rng)
        rows[name] = {"passed": passed, "total": total}
        max_errors[name] = error

    deep_pass, deep_total, deep_error, deep_nodes = deep_tape_case()
    rows["deep_tape"] = {"passed": deep_pass, "total": deep_total}
    max_errors["deep_tape"] = deep_error

    fused_nodes = build_eml_chain(True, width=64, depth=64)
    decomposed_nodes = build_eml_chain(False, width=64, depth=64)
    fused_time, decomposed_time, speedup = time_eml_chains()
    reuse_time, retrace_time, reuse_speedup = time_reusable_pullback()

    passed = sum(row["passed"] for row in rows.values())
    total = sum(row["total"] for row in rows.values())
    return {
        "categories": rows,
        "passed": passed,
        "total": total,
        "max_errors": max_errors,
        "elapsed_seconds": time.perf_counter() - start,
        "supported_numpy_ufuncs": len(SUPPORTED_NUMPY_UFUNCS),
        "supported_numpy_functions": len(SUPPORTED_NUMPY_FUNCTIONS),
        "deep_tape_depth": 10000,
        "deep_tape_graph_nodes": deep_nodes,
        "single_eml_fused_nodes": E.eml(Tensor(0.2), Tensor(1.7)).graph_size(),
        "single_eml_decomposed_nodes": E.eml_decomposed(
            Tensor(0.2), Tensor(1.7)
        ).graph_size(),
        "chain_fused_nodes": fused_nodes,
        "chain_decomposed_nodes": decomposed_nodes,
        "chain_node_reduction_fraction": 1.0 - fused_nodes / decomposed_nodes,
        "fused_median_seconds": fused_time,
        "decomposed_median_seconds": decomposed_time,
        "fused_speedup": speedup,
        "pullback_reuse_median_seconds": reuse_time,
        "pullback_retrace_median_seconds": retrace_time,
        "pullback_reuse_speedup": reuse_speedup,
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

    print("=" * 70)
    print(f"{'Fundamental AD category':30s} {'passed':>8s} / {'total':<8s}")
    print("-" * 70)
    for name, row in result["categories"].items():
        print(f"{name:30s} {row['passed']:8d} / {row['total']:<8d}")
    print("-" * 70)
    print(f"{'TOTAL':30s} {result['passed']:8d} / {result['total']:<8d}")
    print(f"protocol surface={result['supported_numpy_ufuncs']} ufuncs + "
          f"{result['supported_numpy_functions']} functions")
    print(f"deep tape={result['deep_tape_depth']} affine steps, "
          f"{result['deep_tape_graph_nodes']} active nodes")
    print(f"single EML nodes: fused={result['single_eml_fused_nodes']}, "
          f"decomposed={result['single_eml_decomposed_nodes']}")
    print(f"64-level chain nodes: fused={result['chain_fused_nodes']}, "
          f"decomposed={result['chain_decomposed_nodes']}")
    print(f"node reduction={100*result['chain_node_reduction_fraction']:.1f}%")
    print(f"median fused-EML speedup={result['fused_speedup']:.2f}x")
    print(f"reusable-pullback speedup={result['pullback_reuse_speedup']:.2f}x")
    print(f"elapsed={result['elapsed_seconds']:.3f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()
