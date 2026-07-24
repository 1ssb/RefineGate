"""Correctness checks for JVPs, rematerialization, and solver adapters."""

from __future__ import annotations

import numpy as np

from pullback import (
    Tensor,
    checkpoint,
    grad,
    jacfwd,
    jacrev,
    jvp,
    least_squares,
    register_primitive,
    vjp,
)


def run():
    rng = np.random.default_rng(7)

    for _ in range(64):
        x = rng.normal(size=9)
        v = rng.normal(size=9)
        a = rng.normal(size=(7, 9))

        def fun(z):
            q = a @ z
            return np.sin(q) * np.exp(-0.1 * q * q) + np.log1p(q * q)

        value, jv = jvp(fun, x, v)
        eps = 1e-6
        numeric = (fun(x + eps * v) - fun(x - eps * v)) / (2 * eps)
        assert np.max(np.abs(jv - numeric)) < 2e-6

        cotangent = rng.normal(size=value.shape)
        _, pullback = vjp(fun, x)
        assert abs(np.vdot(cotangent, jv) - np.vdot(v, pullback(cotangent))) < 2e-10

    x = rng.normal(size=6)
    jf = jacfwd(lambda z: np.sin(z) + z * z)(x)
    jr = jacrev(lambda z: np.sin(z) + z * z)(x)
    assert np.max(np.abs(jf - jr)) < 2e-12

    cubic = np.frompyfunc(lambda x: x**3 + 2.0 * x, 1, 1)
    register_primitive(
        cubic,
        lambda g, y, x: (g * (3.0 * x * x + 2.0),),
        jvp=lambda tangents, y, x: tangents[0] * (3.0 * x * x + 2.0),
        name="cubic_both_modes",
    )
    x = rng.normal(size=10)
    v = rng.normal(size=10)
    _, got = jvp(lambda z: cubic(z), x, v)
    assert np.max(np.abs(got - v * (3 * x * x + 2))) < 2e-12

    def block(z):
        for _ in range(20):
            z = np.tanh(0.98 * z + 0.02)
        return z

    remat = checkpoint(block)
    x0 = rng.normal(size=12)
    x1, x2 = Tensor(x0.copy()), Tensor(x0.copy())
    direct, stored = block(x1), remat(x2)
    direct.sum().backward()
    stored.sum().backward()
    assert np.max(np.abs(direct.data - stored.data)) < 2e-12
    assert np.max(np.abs(x1.grad - x2.grad)) < 2e-12
    assert stored.graph_size() < direct.graph_size() / 10

    grid = np.linspace(0.0, 1.0, 80)
    truth = np.array([1.8, -1.2, 0.25])
    observations = truth[0] * np.exp(truth[1] * grid) + truth[2]

    def residual(p):
        return p[0] * np.exp(p[1] * grid) + p[2] - observations

    result = least_squares(residual, np.array([1.0, -0.4, 0.0]), max_iter=30)
    assert result.success
    assert np.max(np.abs(result.x - truth)) < 2e-5

    # The reverse transform still handles scalar objectives built from the same code.
    objective = lambda p: 0.5 * np.sum(residual(p) ** 2)
    assert np.linalg.norm(grad(objective)(result.x), ord=np.inf) < 2e-7

    print("[PASS] forward mode, transpose identity, checkpointing, and matrix-free LM")


if __name__ == "__main__":
    run()
