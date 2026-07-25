"""
Gradient-correctness tests: compare autograd against central finite differences.
Run: python -m tests.test_engine   (from repo root)
"""

import numpy as np
from eml_autograd import Tensor
from eml_autograd import eml as E


def numeric_grad(f, x0, eps=1e-6):
    g = np.zeros_like(x0)
    it = np.nditer(x0, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        xp = x0.copy(); xp[idx] += eps
        xm = x0.copy(); xm[idx] -= eps
        g[idx] = (f(xp) - f(xm)) / (2 * eps)
        it.iternext()
    return g


def check(fn_tensor, fn_numpy, x0, name, tol=1e-4):
    # autograd
    x = Tensor(x0.copy())
    out = fn_tensor(x)
    loss = out.sum()
    loss.backward()
    ag = x.grad.copy()
    # numeric
    ng = numeric_grad(lambda v: fn_numpy(v).sum(), x0.copy())
    err = np.max(np.abs(ag - ng))
    ok = err < tol
    print(f"[{'PASS' if ok else 'FAIL'}] {name:20s} max_err={err:.2e}")
    assert ok, f"{name}: grad mismatch {err}"


def run():
    rng = np.random.default_rng(0)
    xpos = rng.uniform(0.3, 2.5, size=(4, 3))   # positive domain for log/sqrt
    xreal = rng.uniform(-1.5, 1.5, size=(4, 3))

    check(lambda x: E.exp(x),         lambda v: np.exp(v),                 xreal, "exp")
    check(lambda x: E.ln(x),          lambda v: np.log(v),                 xpos,  "ln")
    check(lambda x: E.sqrt(x),        lambda v: np.sqrt(v),                xpos,  "sqrt")
    check(lambda x: E.reciprocal(x),  lambda v: 1.0 / v,                   xpos,  "reciprocal")
    check(lambda x: E.tanh(x),        lambda v: np.tanh(v),                xreal, "tanh")
    check(lambda x: E.sigmoid(x),     lambda v: 1/(1+np.exp(-v)),          xreal, "sigmoid")
    check(lambda x: E.softplus(x),    lambda v: np.log1p(np.exp(v)),       xreal, "softplus")
    check(lambda x: E.sinh(x),        lambda v: np.sinh(v),                xreal, "sinh")
    check(lambda x: E.cosh(x),        lambda v: np.cosh(v),                xreal, "cosh")
    check(lambda x: E.gauss(x),       lambda v: np.exp(-v**2),             xreal, "gauss")
    check(lambda x: E.eml(x, x + 3),  lambda v: np.exp(v) - np.log(v + 3), xreal, "eml(x,x+3)")
    check(lambda x: E.power(x, 2.5),  lambda v: v ** 2.5,                  xpos,  "power(x,2.5)")

    # composed / reused-subgraph test: f = tanh(x)*sigmoid(x) + exp(x)
    def ft(x): return E.tanh(x) * E.sigmoid(x) + E.exp(x)
    def fn(v): return np.tanh(v) * (1/(1+np.exp(-v))) + np.exp(v)
    check(ft, fn, xreal, "composed")

    # matmul gradient
    A0 = rng.normal(size=(3, 4)); B0 = rng.normal(size=(4, 2))
    A = Tensor(A0.copy()); B = Tensor(B0.copy())
    (A @ B).sum().backward()
    gA_num = numeric_grad(lambda M: (M @ B0).sum(), A0.copy())
    assert np.max(np.abs(A.grad - gA_num)) < 1e-4
    print(f"[PASS] {'matmul':20s} max_err={np.max(np.abs(A.grad - gA_num)):.2e}")

    print("\nAll gradient checks passed.")


if __name__ == "__main__":
    run()
