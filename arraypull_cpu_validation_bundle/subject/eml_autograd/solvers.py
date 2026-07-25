"""Matrix-free numerical optimization built from JVPs and VJPs.

The main routine is a compact Levenberg-Marquardt / damped Gauss-Newton solver
for nonlinear least squares.  Its normal-equation operator is never assembled:
``J @ v`` is evaluated by forward mode and ``J.T @ w`` by a reusable reverse
pullback.  Conjugate gradients therefore require only vector storage in the
parameter and residual spaces, not a dense Jacobian or Gauss-Newton matrix.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Callable

import numpy as np

from .engine import Tensor
from .forward import jvp
from .transforms import vjp


def _array_output(value):
    if isinstance(value, Tensor):
        return value.data.copy()
    return np.asarray(value, dtype=np.float64)


@dataclass
class LeastSquaresResult:
    """Result returned by :func:`least_squares`."""

    x: np.ndarray
    cost: float
    fun: np.ndarray
    grad: np.ndarray
    optimality: float
    nit: int
    nfev: int
    njvp: int
    nvjp: int
    damping: float
    success: bool
    status: int
    message: str
    history: list[dict[str, float]] = field(default_factory=list)


def conjugate_gradient(
    matvec: Callable[[np.ndarray], np.ndarray],
    rhs,
    *,
    tol: float = 1e-6,
    max_iter: int | None = None,
):
    """Solve a symmetric positive-definite linear system by CG.

    Returns ``(solution, iterations, residual_norm)``.  The implementation uses
    only calls to ``matvec`` and dense vectors; it is suitable for implicit
    Gauss-Newton operators.
    """
    b = np.asarray(rhs, dtype=np.float64)
    x = np.zeros_like(b)
    r = b.copy()
    p = r.copy()
    rr = float(np.vdot(r, r))
    scale = max(1.0, float(np.linalg.norm(b)))
    if np.sqrt(rr) <= tol * scale:
        return x, 0, np.sqrt(rr)
    if max_iter is None:
        max_iter = max(10, min(10 * b.size, 500))

    for iteration in range(1, max_iter + 1):
        ap = np.asarray(matvec(p), dtype=np.float64)
        curvature = float(np.vdot(p, ap))
        if not np.isfinite(curvature) or curvature <= 0.0:
            break
        alpha = rr / curvature
        x = x + alpha * p
        r = r - alpha * ap
        rr_new = float(np.vdot(r, r))
        if np.sqrt(rr_new) <= tol * scale:
            return x, iteration, np.sqrt(rr_new)
        beta = rr_new / rr
        p = r + beta * p
        rr = rr_new
    return x, iteration, float(np.linalg.norm(r))


def gauss_newton_product(residual_fun: Callable, x, vector, *, pullback=None):
    """Compute ``J(x).T @ J(x) @ vector`` without materializing ``J``."""
    x = np.asarray(x, dtype=np.float64)
    vector = np.asarray(vector, dtype=np.float64)
    if pullback is None:
        _, pullback = vjp(residual_fun, x)
    _, jv = jvp(residual_fun, x, vector)
    return np.asarray(pullback(jv), dtype=np.float64)


def least_squares(
    residual_fun: Callable,
    x0,
    *,
    max_iter: int = 50,
    damping: float = 1e-3,
    min_damping: float = 1e-12,
    max_damping: float = 1e12,
    gtol: float = 1e-8,
    xtol: float = 1e-10,
    ftol: float = 1e-12,
    cg_tol: float = 1e-7,
    cg_max_iter: int | None = None,
    callback: Callable[[dict[str, float]], None] | None = None,
):
    """Minimize ``0.5 * ||residual_fun(x)||^2`` with matrix-free LM.

    At each accepted iterate the method linearizes the residual, approximately
    solves

    ``(J.T @ J + damping * I) step = -J.T @ residual``

    by conjugate gradients, and updates the damping from the ratio between
    actual and predicted reduction.  This is a trust-region interpretation of
    Levenberg-Marquardt.  Only JVPs and a reusable VJP are required.
    """
    x = np.asarray(x0, dtype=np.float64).copy()
    lam = float(damping)
    if lam <= 0:
        raise ValueError("damping must be positive")

    nfev = njvp = nvjp = 0
    history: list[dict[str, float]] = []
    status = 0
    message = "maximum iterations reached"
    success = False
    previous_cost = np.inf

    for iteration in range(max_iter + 1):
        residual, pullback = vjp(residual_fun, x)
        nfev += 1
        residual = np.asarray(residual, dtype=np.float64)
        cost = 0.5 * float(np.vdot(residual, residual))
        gradient = np.asarray(pullback(residual), dtype=np.float64)
        nvjp += 1
        optimality = float(np.linalg.norm(gradient.ravel(), ord=np.inf))

        row = {
            "iteration": float(iteration),
            "cost": cost,
            "optimality": optimality,
            "damping": lam,
            "accepted": 1.0,
        }
        history.append(row)
        if callback is not None:
            callback(dict(row))

        if not np.isfinite(cost) or not np.all(np.isfinite(gradient)):
            status = -1
            message = "non-finite residual or gradient"
            break
        if optimality <= gtol:
            status = 1
            message = "gradient infinity norm reached gtol"
            success = True
            break
        if iteration == max_iter:
            break

        def normal_operator(vector):
            nonlocal njvp, nvjp
            _, jv = jvp(residual_fun, x, vector)
            njvp += 1
            result = np.asarray(pullback(jv), dtype=np.float64)
            nvjp += 1
            return result + lam * np.asarray(vector, dtype=np.float64)

        step, cg_iterations, cg_residual = conjugate_gradient(
            normal_operator,
            -gradient,
            tol=cg_tol,
            max_iter=cg_max_iter,
        )
        step_norm = float(np.linalg.norm(step))
        if step_norm <= xtol * (xtol + float(np.linalg.norm(x))):
            status = 2
            message = "step norm reached xtol"
            success = True
            break

        # The same implicit normal operator defines the local quadratic model.
        a_step = normal_operator(step)
        predicted = -float(np.vdot(gradient, step)) - 0.5 * float(
            np.vdot(step, a_step)
        )

        trial_x = x + step
        trial_residual = _array_output(residual_fun(trial_x))
        nfev += 1
        trial_cost = 0.5 * float(np.vdot(trial_residual, trial_residual))
        actual = cost - trial_cost
        ratio = actual / predicted if predicted > 0.0 else -np.inf
        accepted = bool(np.isfinite(trial_cost) and ratio > 1e-4)

        history[-1].update(
            {
                "step_norm": step_norm,
                "predicted_reduction": predicted,
                "actual_reduction": actual,
                "ratio": float(ratio),
                "cg_iterations": float(cg_iterations),
                "cg_residual": float(cg_residual),
                "accepted": float(accepted),
            }
        )

        if accepted:
            x = trial_x
            if ratio > 0.75:
                lam = max(min_damping, lam / 3.0)
            elif ratio < 0.25:
                lam = min(max_damping, lam * 2.0)

            if abs(actual) <= ftol * max(1.0, cost):
                # Re-evaluate at the accepted point for a consistent result.
                residual, pullback = vjp(residual_fun, x)
                nfev += 1
                residual = np.asarray(residual, dtype=np.float64)
                cost = 0.5 * float(np.vdot(residual, residual))
                gradient = np.asarray(pullback(residual), dtype=np.float64)
                nvjp += 1
                optimality = float(np.linalg.norm(gradient.ravel(), ord=np.inf))
                status = 3
                message = "cost reduction reached ftol"
                success = True
                break
            previous_cost = cost
        else:
            lam = min(max_damping, lam * 4.0)
            if lam >= max_damping:
                status = -2
                message = "damping reached max_damping"
                break

    # Ensure returned residual and gradient correspond exactly to returned x.
    residual, pullback = vjp(residual_fun, x)
    nfev += 1
    residual = np.asarray(residual, dtype=np.float64)
    cost = 0.5 * float(np.vdot(residual, residual))
    gradient = np.asarray(pullback(residual), dtype=np.float64)
    nvjp += 1
    optimality = float(np.linalg.norm(gradient.ravel(), ord=np.inf))

    return LeastSquaresResult(
        x=x,
        cost=cost,
        fun=residual,
        grad=gradient,
        optimality=optimality,
        nit=min(iteration, max_iter),
        nfev=nfev,
        njvp=njvp,
        nvjp=nvjp,
        damping=lam,
        success=success,
        status=status,
        message=message,
        history=history,
    )
