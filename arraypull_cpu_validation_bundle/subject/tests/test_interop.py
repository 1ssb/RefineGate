"""Correctness tests for NumPy dispatch and function transformations."""

from __future__ import annotations

import numpy as np

from eml_autograd import (
    Tensor,
    grad,
    jacrev,
    register_primitive,
    value_and_grad,
    vjp,
)
from eml_autograd import eml as E


def numeric_grad(fun, x, eps=1e-6):
    x = np.asarray(x, dtype=float)
    result = np.zeros_like(x)
    for index in np.ndindex(x.shape):
        xp, xm = x.copy(), x.copy()
        xp[index] += eps
        xm[index] -= eps
        result[index] = (fun(xp) - fun(xm)) / (2.0 * eps)
    return result


def assert_grad(fun, x, tol=2e-5):
    auto = grad(fun)(x)
    numeric = numeric_grad(fun, x)
    error = float(np.max(np.abs(auto - numeric)))
    assert error < tol, error
    return error


def run():
    rng = np.random.default_rng(2026)
    errors = []

    # The function is ordinary NumPy code; only grad(fun) introduces AD.
    def scientific_objective(x):
        return np.mean(np.sin(x) * np.exp(-x * x) + np.log(x * x + 2.0))

    errors.append(assert_grad(scientific_objective, rng.normal(size=9)))

    def broadcast_objective(x):
        offsets = np.linspace(-0.4, 0.7, 5)
        return np.sum(np.logaddexp(x[:, None], offsets[None, :]))

    errors.append(assert_grad(broadcast_objective, rng.normal(size=6)))

    def shape_objective(x):
        y = np.reshape(x, (2, 3)).T
        z = np.concatenate([y, -y], axis=1)
        return np.mean(np.square(z))

    errors.append(assert_grad(shape_objective, rng.normal(size=6)))

    def branch_objective(x):
        y = np.where(x > 0, x * x, -0.5 * x)
        return np.sum(np.clip(y, -0.25, 1.5))

    # Avoid nondifferentiable branch/clip boundaries in the test sample.
    sample = np.array([-1.3, -0.8, -0.4, 0.2, 0.6, 1.1])
    errors.append(assert_grad(branch_objective, sample))

    def norm_objective(x):
        return np.linalg.norm(np.reshape(x, (3, 2)))

    errors.append(assert_grad(norm_objective, rng.normal(size=6)))

    x = rng.normal(size=7)
    value, gradient = value_and_grad(scientific_objective)(x)
    assert np.asarray(value).size == 1
    assert np.allclose(gradient, grad(scientific_objective)(x))

    output, pullback = vjp(lambda z: np.sin(z) * z, x)
    cotangent = rng.normal(size=x.shape)
    expected = cotangent * (np.sin(x) + x * np.cos(x))
    assert np.allclose(pullback(cotangent), expected, atol=1e-12, rtol=1e-12)
    assert output.shape == x.shape

    jac = jacrev(lambda z: np.sin(z))(x)
    assert np.allclose(jac, np.diag(np.cos(x)), atol=1e-12, rtol=1e-12)

    # One-statement extension for an external ufunc.
    cube_plus_one_ufunc = np.frompyfunc(lambda q: q**3 + 1.0, 1, 1)
    register_primitive(
        cube_plus_one_ufunc,
        lambda g, out, q: (g * 3.0 * q * q,),
        name="cube_plus_one",
    )

    def external_objective(z):
        return np.mean(cube_plus_one_ufunc(z))

    errors.append(assert_grad(external_objective, rng.normal(size=5)))

    # Fused and decomposed EML are exactly equivalent in value and VJP.
    a0 = rng.normal(size=11)
    b0 = np.exp(rng.normal(size=11)) + 0.2
    a1, b1 = Tensor(a0.copy()), Tensor(b0.copy())
    fused = E.eml(a1, b1).sum()
    fused.backward()
    a2, b2 = Tensor(a0.copy()), Tensor(b0.copy())
    decomposed = E.eml_decomposed(a2, b2).sum()
    decomposed.backward()
    assert np.allclose(fused.data, decomposed.data)
    assert np.allclose(a1.grad, a2.grad)
    assert np.allclose(b1.grad, b2.grad)
    assert E.eml(Tensor(0.2), Tensor(1.7)).graph_size() == 3
    assert E.eml_decomposed(Tensor(0.2), Tensor(1.7)).graph_size() == 6

    # An iterative reverse traversal handles graphs beyond Python's recursion
    # limit while preserving the analytic derivative.
    depth = 5000
    q = Tensor(np.array(0.3))
    r = q
    for _ in range(depth):
        r = r * 1.000001 + 0.0001
    r.backward()
    assert abs(float(q.grad) - 1.000001**depth) < 1e-10

    print(f"[PASS] NumPy protocol and transform checks; max_err={max(errors):.3e}")


if __name__ == "__main__":
    run()
