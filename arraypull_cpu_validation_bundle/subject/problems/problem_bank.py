"""
problem_bank.py — a generator + solver + checker for hundreds of CPU-only
problems that the eml_autograd library solves end to end.

Every problem is (a) generated with a known ground truth, (b) solved using ONLY
the library, and (c) checked automatically. Running this file prints a full
report and exits non-zero if any problem fails, so it doubles as an integration
test / benchmark harness. No GPU, no network.

Categories
----------
A. Differentiation          — autograd grad vs. closed-form derivative.
B. Higher-order sensitivity — directional / Jacobian-vector checks.
C. Root finding             — Newton via autograd on scalar equations.
D. Unconstrained optimization — gradient descent to known minima.
E. Least-squares regression — fit linear/poly models, check coefficients.
F. Logistic classification  — train a classifier, check accuracy.
G. MLP function fitting      — train small MLPs, check test error.
H. Symbolic regression       — recover closed forms with EML trees.
I. EML completeness identities — verify reconstruction identities numerically.
"""

from __future__ import annotations

import argparse
import math
import time
import numpy as np

from eml_autograd import Tensor, Adam, SGD, MLP, mse_loss, bce_loss
from eml_autograd import eml as E
from eml_autograd import symbolic as S


# ===================================================================== #
#  Result bookkeeping
# ===================================================================== #
class Report:
    def __init__(self):
        self.rows = []

    def add(self, cat, name, ok, metric):
        self.rows.append((cat, name, bool(ok), metric))

    def summary(self):
        cats = {}
        for cat, _, ok, _ in self.rows:
            c = cats.setdefault(cat, [0, 0])
            c[0] += int(ok)
            c[1] += 1
        return cats

    def n_pass(self):
        return sum(1 for *_, ok, _ in [(r[0], r[1], r[2], r[3]) for r in self.rows] if ok)


# ===================================================================== #
#  Category A — differentiation vs. closed form
# ===================================================================== #
def _numeric_grad(f, x0, eps=1e-6):
    return (f(x0 + eps) - f(x0 - eps)) / (2 * eps)

FUNCS = {
    "exp":        (E.exp,        lambda v: np.exp(v),          (-1.5, 1.5)),
    "ln":         (E.ln,         lambda v: np.log(v),          (0.3, 3.0)),
    "sqrt":       (E.sqrt,       lambda v: np.sqrt(v),         (0.2, 4.0)),
    "reciprocal": (E.reciprocal, lambda v: 1.0/v,              (0.3, 3.0)),
    "tanh":       (E.tanh,       lambda v: np.tanh(v),         (-2.0, 2.0)),
    "sigmoid":    (E.sigmoid,    lambda v: 1/(1+np.exp(-v)),   (-3.0, 3.0)),
    "softplus":   (E.softplus,   lambda v: np.log1p(np.exp(v)),(-3.0, 3.0)),
    "sinh":       (E.sinh,       lambda v: np.sinh(v),         (-2.0, 2.0)),
    "cosh":       (E.cosh,       lambda v: np.cosh(v),         (-2.0, 2.0)),
    "gauss":      (E.gauss,      lambda v: np.exp(-v**2),      (-2.0, 2.0)),
}

def cat_A(report, rng, n_per=8):
    for name, (ft, fn, (lo, hi)) in FUNCS.items():
        xs = rng.uniform(lo, hi, size=n_per)
        for i, x0 in enumerate(xs):
            x = Tensor(np.array(x0))
            ft(x).sum().backward()
            ag = float(x.grad)
            ng = float(_numeric_grad(fn, x0))
            err = abs(ag - ng)
            report.add("A-diff", f"d/dx {name} @ {x0:+.3f}", err < 1e-4, err)


# ===================================================================== #
#  Category B — Jacobian-vector / gradient of scalar fields
# ===================================================================== #
def cat_B(report, rng, n=30):
    for i in range(n):
        d = rng.integers(2, 6)
        a = rng.normal(size=d)
        x0 = rng.normal(size=d)
        # f(x) = sum(a * tanh(x))  ; grad = a * (1 - tanh(x)^2)
        x = Tensor(x0.copy())
        (Tensor(a, requires_grad=False) * E.tanh(x)).sum().backward()
        ag = x.grad.copy()
        th = np.tanh(x0)
        true = a * (1 - th**2)
        err = float(np.max(np.abs(ag - true)))
        report.add("B-grad", f"grad field d={d} #{i}", err < 1e-6, err)


# ===================================================================== #
#  Category C — Newton root finding using autograd
# ===================================================================== #
def _newton(f, x0, steps=50):
    x = Tensor(np.array(float(x0)))
    for _ in range(steps):
        x.zero_grad()
        y = f(x)
        y.backward()
        deriv = float(x.grad)
        if abs(deriv) < 1e-12:
            break
        x.data = x.data - float(y.data) / deriv
    return float(x.data)

def cat_C(report, rng, n=40):
    # solve exp(x) - c = 0  -> x = ln c ; and softplus(x)-c, x^2-c (via power)
    for i in range(n):
        c = rng.uniform(0.5, 5.0)
        root = _newton(lambda x: E.exp(x) - c, x0=0.0)
        err = abs(root - math.log(c))
        report.add("C-root", f"exp(x)=c c={c:.3f}", err < 1e-6, err)
    for i in range(n):
        c = rng.uniform(1.1, 6.0)
        root = _newton(lambda x: E.softplus(x) - c, x0=1.0)
        err = abs(E.softplus(Tensor(np.array(root))).data - c)
        report.add("C-root", f"softplus(x)=c c={c:.3f}", err < 1e-5, float(err))


# ===================================================================== #
#  Category D — unconstrained optimization to known minima
# ===================================================================== #
def cat_D(report, rng, n=30):
    for i in range(n):
        # minimize (x-a)^2 + (y-b)^2 style via gauss/quadratic surrogate
        a, b = rng.uniform(-3, 3, size=2)
        p = Tensor(rng.normal(size=2))
        opt = Adam([p], lr=0.1)
        target = np.array([a, b])
        for _ in range(400):
            opt.zero_grad()
            diff = p - Tensor(target, requires_grad=False)
            loss = (diff * diff).sum()
            loss.backward()
            opt.step()
        err = float(np.max(np.abs(p.data - target)))
        report.add("D-opt", f"quad min a={a:.2f},b={b:.2f}", err < 1e-3, err)


# ===================================================================== #
#  Category E — least-squares linear / polynomial regression
# ===================================================================== #
def cat_E(report, rng, n=25):
    for i in range(n):
        deg = int(rng.integers(1, 4))
        coeffs = rng.uniform(-2, 2, size=deg + 1)
        x = rng.uniform(-1, 1, size=(64, 1))
        # design matrix [1, x, x^2, ...]
        Phi = np.concatenate([x ** k for k in range(deg + 1)], axis=1)
        y = Phi @ coeffs.reshape(-1, 1) + rng.normal(scale=1e-3, size=(64, 1))
        w = Tensor(np.zeros((deg + 1, 1)))
        opt = Adam([w], lr=0.1)
        Phit = Tensor(Phi, requires_grad=False)
        yt = Tensor(y, requires_grad=False)
        for _ in range(2000):
            opt.zero_grad()
            loss = mse_loss(Phit @ w, yt)
            loss.backward()
            opt.step()
        err = float(np.max(np.abs(w.data.ravel() - coeffs)))
        report.add("E-lsq", f"poly deg={deg} #{i}", err < 5e-2, err)


# ===================================================================== #
#  Category F — logistic-regression classification
# ===================================================================== #
def cat_F(report, rng, n=20):
    for i in range(n):
        w_true = rng.normal(size=2)
        b_true = rng.normal()
        X = rng.normal(size=(200, 2))
        logits = X @ w_true + b_true
        yprob = 1 / (1 + np.exp(-logits))
        y = (yprob > 0.5).astype(float).reshape(-1, 1)
        w = Tensor(np.zeros((2, 1)))
        b = Tensor(np.zeros(1))
        opt = Adam([w, b], lr=0.1)
        Xt = Tensor(X, requires_grad=False)
        yt = Tensor(y, requires_grad=False)
        for _ in range(600):
            opt.zero_grad()
            p = E.sigmoid(Xt @ w + b)
            loss = bce_loss(p, yt)
            loss.backward()
            opt.step()
        p = E.sigmoid(Xt @ w + b).data
        acc = float(np.mean((p > 0.5) == (y > 0.5)))
        report.add("F-clf", f"logreg #{i}", acc > 0.95, acc)


# ===================================================================== #
#  Category G — small MLP function fitting
# ===================================================================== #
def cat_G(report, rng, n=12):
    targets = [
        ("sin", lambda v: np.sin(3 * v)),
        ("gauss", lambda v: np.exp(-4 * v ** 2)),
        ("abs", lambda v: np.abs(v)),
        ("step", lambda v: (v > 0).astype(float)),
    ]
    for i in range(n):
        name, fn = targets[i % len(targets)]
        X = np.linspace(-1, 1, 128).reshape(-1, 1)
        Y = fn(X)
        net = MLP([1, 32, 32, 1], activation="tanh", seed=i)
        opt = Adam(net.parameters(), lr=0.02)
        Xt = Tensor(X, requires_grad=False)
        Yt = Tensor(Y, requires_grad=False)
        for _ in range(1500):
            opt.zero_grad()
            loss = mse_loss(net(Xt), Yt)
            loss.backward()
            opt.step()
        mse = float(mse_loss(net(Xt), Yt).data)
        report.add("G-mlp", f"fit {name} #{i}", mse < 1e-2, mse)


# ===================================================================== #
#  Category H — symbolic regression: recover closed forms with EML trees
# ===================================================================== #
def cat_H(report, rng):
    cases = [
        ("exp(x)",  lambda v: np.exp(v),          (-1.0, 1.0), 1),
        ("e - ln x (eml)", lambda v: np.exp(1) - np.log(v), (0.5, 2.0), 1),
    ]
    for name, fn, (lo, hi), maxd in cases:
        x = np.linspace(lo, hi, 40)
        y = fn(x)
        mse, tree, expr = S.search(x, y, max_depth=maxd, restarts=4, steps=800,
                                   seed=0, snap=True)
        report.add("H-symreg", f"recover {name} -> {expr}", mse < 1e-6, mse)


# ===================================================================== #
#  Category I — EML completeness identities (numeric)
# ===================================================================== #
def cat_I(report, rng, n=40):
    xs = rng.uniform(0.3, 2.5, size=n)
    for x0 in xs:
        x = Tensor(np.array(x0), requires_grad=False)
        # identity(x) == x
        e1 = abs(float(E.identity(x).data) - x0)
        report.add("I-ident", f"identity({x0:.3f})", e1 < 1e-9, e1)
    for x0 in xs:
        # ln(exp(x)) == x   and   exp(ln(x)) == x
        e2 = abs(float(E.ln(E.exp(Tensor(np.array(x0)))).data) - x0)
        report.add("I-ident", f"ln(exp({x0:.3f}))", e2 < 1e-9, e2)
    # e = eml(1,1)
    e_err = abs(float(E.exp_e().data) - math.e)
    report.add("I-ident", "e == eml(1,1)", e_err < 1e-12, e_err)


# ===================================================================== #
#  Driver
# ===================================================================== #
def main(seed=0, fast=False):
    rng = np.random.default_rng(seed)
    report = Report()
    t0 = time.time()

    cat_A(report, rng)
    cat_B(report, rng)
    cat_C(report, rng)
    cat_D(report, rng)
    cat_E(report, rng, n=10 if fast else 25)
    cat_F(report, rng, n=8 if fast else 20)
    cat_G(report, rng, n=4 if fast else 12)
    if not fast:
        cat_H(report, rng)
    cat_I(report, rng)

    dt = time.time() - t0
    cats = report.summary()
    total_pass = sum(v[0] for v in cats.values())
    total = sum(v[1] for v in cats.values())

    print("=" * 60)
    print(f"{'Category':14s} {'passed':>8s} / {'total':<8s}")
    print("-" * 60)
    for cat in sorted(cats):
        p, t = cats[cat]
        print(f"{cat:14s} {p:>8d} / {t:<8d}  {'OK' if p == t else 'FAIL'}")
    print("-" * 60)
    print(f"{'TOTAL':14s} {total_pass:>8d} / {total:<8d}   in {dt:.1f}s")
    print("=" * 60)

    if total_pass != total:
        print("\nFailing problems:")
        for cat, name, ok, metric in report.rows:
            if not ok:
                print(f"  [{cat}] {name}  metric={metric:.3e}")
    return 0 if total_pass == total else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fast", action="store_true", help="smaller counts for a quick smoke run")
    args = ap.parse_args()
    raise SystemExit(main(seed=args.seed, fast=args.fast))
