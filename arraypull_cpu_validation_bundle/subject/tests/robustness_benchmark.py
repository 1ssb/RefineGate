"""Deterministic robustness checks that complement the original 360 cases."""

from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np

from eml_autograd import Tensor, MLP
from eml_autograd import eml as E
from eml_autograd import symbolic as S


N = 64


def _safe_case(fn):
    try:
        return bool(fn())
    except Exception:
        return False


def check_requires_grad(rng):
    passed = 0
    for _ in range(N):
        x0 = rng.normal(size=7)
        c0 = rng.normal(size=7)

        def case():
            x = Tensor(x0.copy(), requires_grad=True)
            c = Tensor(c0.copy(), requires_grad=False)
            y = (x * c).sum()
            y.backward()
            z = (c * 2.0 + 1.0).sum()
            return (
                y.requires_grad
                and not z.requires_grad
                and np.allclose(x.grad, c0, atol=1e-12, rtol=0)
                and np.array_equal(c.grad, np.zeros_like(c0))
            )

        passed += _safe_case(case)
    return passed, N


def check_repeated_backward(rng):
    passed = 0
    for _ in range(N):
        x0 = rng.normal(size=7)

        def case():
            x = Tensor(x0.copy())
            y = (x * x + 3.0 * x).sum()
            expected = 2.0 * x0 + 3.0
            y.backward()
            first_ok = np.allclose(x.grad, expected, atol=1e-12, rtol=0)
            y.backward()
            second_ok = np.allclose(x.grad, 2.0 * expected, atol=1e-12, rtol=0)
            return first_ok and second_ok

        passed += _safe_case(case)
    return passed, N


def check_matmul(rng):
    passed = 0
    for i in range(N):
        mode = i % 4

        def case():
            if mode == 0:  # vector @ vector
                a0, b0 = rng.normal(size=5), rng.normal(size=5)
                a, b = Tensor(a0.copy()), Tensor(b0.copy())
                (a @ b).backward()
                return np.allclose(a.grad, b0) and np.allclose(b.grad, a0)

            if mode == 1:  # matrix @ vector
                a0, b0 = rng.normal(size=(3, 5)), rng.normal(size=5)
                a, b = Tensor(a0.copy()), Tensor(b0.copy())
                (a @ b).sum().backward()
                ga = np.ones(3)[:, None] * b0[None, :]
                gb = a0.T @ np.ones(3)
                return np.allclose(a.grad, ga) and np.allclose(b.grad, gb)

            if mode == 2:  # vector @ matrix
                a0, b0 = rng.normal(size=5), rng.normal(size=(5, 4))
                a, b = Tensor(a0.copy()), Tensor(b0.copy())
                (a @ b).sum().backward()
                ga = b0 @ np.ones(4)
                gb = a0[:, None] * np.ones((1, 4))
                return np.allclose(a.grad, ga) and np.allclose(b.grad, gb)

            # batched matrix @ broadcast matrix
            a0, b0 = rng.normal(size=(2, 3, 5)), rng.normal(size=(5, 4))
            a, b = Tensor(a0.copy()), Tensor(b0.copy())
            (a @ b).sum().backward()
            gout = np.ones((2, 3, 4))
            ga = gout @ b0.T
            gb = sum(a0[j].T @ gout[j] for j in range(2))
            return np.allclose(a.grad, ga) and np.allclose(b.grad, gb)

        passed += _safe_case(case)
    return passed, N


def check_tuple_reductions(rng):
    passed = 0
    for _ in range(N):
        x0 = rng.normal(size=(2, 3, 4))

        def case():
            x = Tensor(x0.copy())
            x.mean(axis=(0, 2)).sum().backward()
            expected = np.full_like(x0, 1.0 / 8.0)
            return np.allclose(x.grad, expected, atol=1e-12, rtol=0)

        passed += _safe_case(case)
    return passed, N


def _stable_sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + np.exp(-x))
    e = np.exp(x)
    return e / (1.0 + e)


def check_extreme_activations(_rng):
    magnitudes = np.geomspace(20.0, 1000.0, N // 2)
    values = np.concatenate([-magnitudes, magnitudes])
    passed = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for x0 in values:

                def case():
                    x = Tensor(np.array(x0))
                    t, s, p = E.tanh(x), E.sigmoid(x), E.softplus(x)
                    y = t + s + p
                    y.backward()
                    ref_t = np.tanh(x0)
                    ref_s = _stable_sigmoid(float(x0))
                    ref_p = np.logaddexp(0.0, x0)
                    ref_g = (1.0 - ref_t**2) + ref_s * (1.0 - ref_s) + ref_s
                    vals = np.array([float(t.data), float(s.data), float(p.data), float(x.grad)])
                    refs = np.array([ref_t, ref_s, ref_p, ref_g])
                    return np.all(np.isfinite(vals)) and np.allclose(
                        vals, refs, atol=1e-10, rtol=1e-10
                    )

                passed += _safe_case(case)
    return passed, N


def check_pure_eml_log(rng):
    passed = 0
    for _ in range(N):
        x0 = float(np.exp(rng.uniform(-2.0, 2.0)))

        def case():
            if not hasattr(E, "pure_ln"):
                return False
            x = Tensor(np.array(x0))
            y = E.pure_ln(x)
            y.backward()
            return (
                abs(float(y.data) - np.log(x0)) < 1e-10
                and abs(float(x.grad) - 1.0 / x0) < 1e-10
            )

        passed += _safe_case(case)
    return passed, N


def check_trainable_eml_constants():
    targets = (-0.6, 0.2, 0.7, 1.3)
    passed = 0
    errors = []
    mses = []
    for i, theta in enumerate(targets):
        x = np.linspace(0.5, 2.0, 64)
        y = np.exp(theta) - np.log(x)
        tree = S.build_full_tree(1, ("const", "x"), np.random.default_rng(100 + i))
        mse, tree = S.fit_tree(tree, x, y, steps=1200, lr=0.03)
        estimate = float(tree.params()[0].data)
        error = abs(estimate - theta)
        errors.append(error)
        mses.append(mse)
        passed += int(error < 2e-4 and mse < 1e-10)
    return passed, len(targets), max(errors), max(mses)


def graph_node_count():
    x = Tensor(np.linspace(-1, 1, 128).reshape(-1, 1), requires_grad=False)
    net = MLP([1, 32, 32, 1], activation="tanh", seed=0)
    out = net(x)
    seen = set()

    def visit(v):
        if id(v) in seen:
            return
        seen.add(id(v))
        for p in v._parents:
            visit(p)

    visit(out)
    return len(seen)


def run(seed=2026):
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    rows = {
        "requires_grad": check_requires_grad(rng),
        "repeated_backward": check_repeated_backward(rng),
        "matmul_general": check_matmul(rng),
        "tuple_reductions": check_tuple_reductions(rng),
        "extreme_activations": check_extreme_activations(rng),
        "pure_eml_log": check_pure_eml_log(rng),
    }
    sym_p, sym_t, sym_err, sym_mse = check_trainable_eml_constants()
    rows["trained_constants"] = (sym_p, sym_t)
    elapsed = time.perf_counter() - t0
    return {
        "categories": {k: {"passed": v[0], "total": v[1]} for k, v in rows.items()},
        "passed": int(sum(v[0] for v in rows.values())),
        "total": int(sum(v[1] for v in rows.values())),
        "elapsed_seconds": elapsed,
        "max_constant_parameter_error": sym_err,
        "max_constant_recovery_mse": sym_mse,
        "mlp_forward_graph_nodes": graph_node_count(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    result = run(args.seed)
    if args.json:
        print(json.dumps(result, sort_keys=True))
        return

    print("=" * 66)
    print(f"{'Robustness category':26s} {'passed':>8s} / {'total':<8s}")
    print("-" * 66)
    for name, row in result["categories"].items():
        print(f"{name:26s} {row['passed']:8d} / {row['total']:<8d}")
    print("-" * 66)
    print(f"{'TOTAL':26s} {result['passed']:8d} / {result['total']:<8d}")
    print(f"elapsed={result['elapsed_seconds']:.3f}s")
    print(f"max constant error={result['max_constant_parameter_error']:.3e}")
    print(f"max constant MSE={result['max_constant_recovery_mse']:.3e}")
    print(f"MLP forward graph nodes={result['mlp_forward_graph_nodes']}")
    print("=" * 66)


if __name__ == "__main__":
    main()
