"""Adapters from Pullback transforms to established scientific solvers."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .forward import jacfwd, jvp
from .transforms import jacrev, value_and_grad, vjp


def scipy_value_and_grad(fun: Callable):
    """Return a SciPy-compatible callable that yields ``(value, gradient)``.

    It can be passed directly to ``scipy.optimize.minimize`` with ``jac=True``::

        result = scipy.optimize.minimize(
            scipy_value_and_grad(objective), x0, jac=True, method="L-BFGS-B"
        )
    """
    transformed = value_and_grad(fun)

    def wrapped(x, *args, **kwargs):
        value, gradient = transformed(x, *args, **kwargs)
        return float(np.asarray(value)), np.asarray(gradient, dtype=np.float64)

    return wrapped


def scipy_jacobian(fun: Callable, mode: str = "auto"):
    """Return a dense Jacobian callable compatible with SciPy.

    ``mode='auto'`` evaluates the output shape and chooses forward mode when
    the number of input variables does not exceed the number of outputs,
    otherwise reverse mode.
    """
    if mode not in {"auto", "forward", "reverse"}:
        raise ValueError("mode must be 'auto', 'forward', or 'reverse'")

    jf = jacfwd(fun)
    jr = jacrev(fun)

    def wrapped(x, *args, **kwargs):
        if args or kwargs:
            local = lambda z: fun(z, *args, **kwargs)
            output = np.asarray(local(np.asarray(x, dtype=np.float64)))
            use_forward = mode == "forward" or (
                mode == "auto" and np.asarray(x).size <= output.size
            )
            return (jacfwd(local) if use_forward else jacrev(local))(x).reshape(
                output.size, np.asarray(x).size
            )
        output = np.asarray(fun(np.asarray(x, dtype=np.float64)))
        use_forward = mode == "forward" or (
            mode == "auto" and np.asarray(x).size <= output.size
        )
        jac = jf(x) if use_forward else jr(x)
        return np.asarray(jac).reshape(output.size, np.asarray(x).size)

    return wrapped


def scipy_linear_operator(fun: Callable, x):
    """Return a SciPy ``LinearOperator`` representing the Jacobian at ``x``.

    The operator implements ``matvec`` with a JVP and ``rmatvec`` with a reused
    VJP, so the dense Jacobian is never formed.  SciPy is imported lazily and is
    therefore not a runtime dependency of the core package.
    """
    try:
        from scipy.sparse.linalg import LinearOperator
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("scipy_linear_operator requires SciPy") from exc

    x = np.asarray(x, dtype=np.float64)
    output, pullback = vjp(fun, x)
    output = np.asarray(output, dtype=np.float64)

    def matvec(vector):
        _, tangent = jvp(fun, x, np.asarray(vector).reshape(x.shape))
        return np.asarray(tangent).reshape(-1)

    def rmatvec(cotangent):
        gradient = pullback(np.asarray(cotangent).reshape(output.shape))
        return np.asarray(gradient).reshape(-1)

    return LinearOperator(
        shape=(output.size, x.size),
        matvec=matvec,
        rmatvec=rmatvec,
        dtype=np.float64,
    )


def scipy_linear_operator_jac(fun: Callable):
    """Return ``jac(x)`` for SciPy least-squares methods using LinearOperator."""

    def jac(x, *args, **kwargs):
        if args or kwargs:
            local = lambda z: fun(z, *args, **kwargs)
            return scipy_linear_operator(local, x)
        return scipy_linear_operator(fun, x)

    return jac
