"""
symbolic.py — EML trees as trainable circuits for symbolic regression.

Grammar (Odrzywolek, 2026):

        S  ->  leaf  |  eml(S, S)
        leaf -> 1  |  x  |  theta_k        (theta_k are trainable constants)

Every expression is a full binary tree of *identical* eml nodes with trainable
scalar leaves. Because eml is differentiable, the whole tree is differentiable
end to end, so we fit the leaf constants with the autograd engine + Adam. This
reproduces the paper's Sec. 4.3 recovery experiments on CPU.

Two search strategies are provided:
  * `fit_tree(depth, x, y)`      — fit one fixed-shape tree.
  * `search(x, y, max_depth)`    — enumerate shallow tree shapes / leaf slots,
                                   fit each, keep the best (lowest MSE), and
                                   optionally "snap" near-integer leaves.
"""

from __future__ import annotations

import itertools
import numpy as np

from .engine import Tensor
from .eml import eml
from .optim import Adam


# --------------------------------------------------------------------- #
#  Tree representation
# --------------------------------------------------------------------- #
class Leaf:
    """A leaf: either the input 'x', the literal 1, or a trainable constant."""

    def __init__(self, kind, value=None):
        self.kind = kind            # 'x' | 'one' | 'const'
        if kind == "const":
            self.param = Tensor(float(value if value is not None else 0.1))
        else:
            self.param = None

    def eval(self, x):
        if self.kind == "x":
            return x
        if self.kind == "one":
            return Tensor(1.0, requires_grad=False)
        return self.param

    def params(self):
        return [self.param] if self.kind == "const" else []

    def to_str(self):
        if self.kind == "x":
            return "x"
        if self.kind == "one":
            return "1"
        return f"{float(self.param.data):.4f}"


class Node:
    """An internal eml node with two children."""

    def __init__(self, left, right):
        self.left, self.right = left, right

    def eval(self, x):
        return eml(self.left.eval(x), self.right.eval(x))

    def params(self):
        return self.left.params() + self.right.params()

    def to_str(self):
        return f"eml({self.left.to_str()}, {self.right.to_str()})"


# --------------------------------------------------------------------- #
#  Tree builders
# --------------------------------------------------------------------- #
def _leaf(kind, rng):
    if kind == "const":
        return Leaf("const", value=rng.normal(0, 0.5))
    return Leaf(kind)


def build_full_tree(depth, leaf_kinds, rng):
    """Build a full binary tree of given depth; `leaf_kinds` fills leaves L->R."""
    it = iter(leaf_kinds)

    def rec(d):
        if d == 0:
            return _leaf(next(it), rng)
        return Node(rec(d - 1), rec(d - 1))

    return rec(depth)


def num_leaves(depth):
    return 2 ** depth


# --------------------------------------------------------------------- #
#  Fitting
# --------------------------------------------------------------------- #
def fit_tree(tree, x_np, y_np, steps=2000, lr=0.05, verbose=False):
    """Fit trainable leaves of `tree` to data (x_np -> y_np) with Adam."""
    params = tree.params()
    if not params:
        # nothing to fit; just measure
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            pred = tree.eval(Tensor(x_np, requires_grad=False))
        return float(np.mean((pred.data - y_np) ** 2)), tree

    opt = Adam(params, lr=lr)
    x = Tensor(x_np, requires_grad=False)
    y = Tensor(y_np, requires_grad=False)
    best = np.inf
    best_values = [p.data.copy() for p in params]
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        for t in range(steps):
            opt.zero_grad()
            pred = tree.eval(x)
            diff = pred - y
            loss = (diff * diff).mean()
            loss_value = float(loss.data)
            if not np.isfinite(loss_value):
                break
            loss.backward()
            if not all(np.all(np.isfinite(p.grad)) for p in params):
                break
            if loss_value < best:
                best = loss_value
                best_values = [p.data.copy() for p in params]
            opt.step()
            if verbose and t % 500 == 0:
                print(f"  step {t:5d}  mse={loss_value:.3e}")

    for p, value in zip(params, best_values):
        p.data = value
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        pred = tree.eval(x)
    return float(np.mean((pred.data - y_np) ** 2)), tree


def snap_constants(tree, tol=1e-2):
    """Round near-integer / near-simple constants to exact values in place."""
    for leaf in _iter_leaves(tree):
        if leaf.kind == "const":
            v = float(leaf.param.data)
            r = round(v)
            if abs(v - r) < tol:
                leaf.param.data = np.asarray(float(r), dtype=np.float64)
    return tree


def _iter_leaves(tree):
    if isinstance(tree, Leaf):
        yield tree
    else:
        yield from _iter_leaves(tree.left)
        yield from _iter_leaves(tree.right)


# --------------------------------------------------------------------- #
#  Shallow enumerative search
# --------------------------------------------------------------------- #
def search(x_np, y_np, max_depth=2, restarts=6, steps=1500, seed=0,
           snap=True, verbose=False):
    """
    Enumerate full trees up to `max_depth`, try several leaf-kind assignments
    and random restarts, fit each, and return the best (mse, tree, expr_str).
    """
    rng = np.random.default_rng(seed)
    best = (np.inf, None, "")

    for depth in range(0, max_depth + 1):
        nl = num_leaves(depth)
        # candidate leaf kinds per slot: x, one, const
        kind_space = ["x", "one", "const"]
        # limit combinatorial blow-up: require at least one 'x' leaf
        for kinds in itertools.product(kind_space, repeat=nl):
            if "x" not in kinds and depth > 0:
                continue
            for r in range(restarts):
                tree = build_full_tree(depth, kinds, rng)
                try:
                    mse, tree = fit_tree(tree, x_np, y_np, steps=steps,
                                         lr=0.05 if depth < 2 else 0.03)
                except FloatingPointError:
                    continue
                if snap and np.isfinite(mse):
                    snap_constants(tree)
                    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                        pred = tree.eval(Tensor(x_np, requires_grad=False))
                    smse = float(np.mean((pred.data - y_np) ** 2))
                    if np.isfinite(smse) and smse <= mse * 1.5:
                        mse = smse
                if mse < best[0]:
                    best = (mse, tree, tree.to_str())
                    if verbose:
                        print(f"depth={depth} kinds={kinds} r={r} -> mse={mse:.3e}  {tree.to_str()}")
                if best[0] < 1e-12:
                    return best
    return best
