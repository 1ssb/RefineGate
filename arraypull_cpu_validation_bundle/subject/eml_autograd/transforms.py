"""Function transformations built on the reverse-mode Tensor tape."""

from __future__ import annotations

import numbers
from collections.abc import Callable

import numpy as np

from .engine import Tensor


def _normalize_argnums(argnums, nargs):
    single = isinstance(argnums, numbers.Integral)
    values = (int(argnums),) if single else tuple(int(i) for i in argnums)
    values = tuple(i % nargs for i in values)
    if len(set(values)) != len(values):
        raise ValueError("argnums contains duplicates")
    return values, single


def _variable(value):
    if isinstance(value, Tensor):
        return Tensor(value.data.copy(), requires_grad=True)
    return Tensor(value, requires_grad=True)


def _tensor_output(value):
    return value if isinstance(value, Tensor) else Tensor(value, requires_grad=False)


def value_and_grad(fun: Callable, argnums=0):
    """Return a function computing a scalar value and reverse-mode gradient(s)."""

    def transformed(*args, **kwargs):
        selected, single = _normalize_argnums(argnums, len(args))
        traced = list(args)
        variables = []
        for index in selected:
            variable = _variable(args[index])
            traced[index] = variable
            variables.append(variable)

        output = _tensor_output(fun(*traced, **kwargs))
        if output.size != 1:
            raise ValueError(
                "grad requires a scalar-output function; use vjp or jacrev "
                "for vector outputs"
            )
        output.backward()
        gradients = tuple(v.grad.copy() for v in variables)
        result = gradients[0] if single else gradients
        return output.data.copy(), result

    return transformed


def grad(fun: Callable, argnums=0):
    """Transform ``fun`` into a function that evaluates its gradient."""
    value_grad = value_and_grad(fun, argnums=argnums)

    def transformed(*args, **kwargs):
        return value_grad(*args, **kwargs)[1]

    return transformed


def vjp(fun: Callable, *primals):
    """Evaluate ``fun`` and return a reusable vector-Jacobian pullback."""
    variables = tuple(_variable(x) for x in primals)
    output = _tensor_output(fun(*variables))

    def pullback(cotangent=None):
        for variable in variables:
            variable.zero_grad()
        output.backward(cotangent)
        grads = tuple(variable.grad.copy() for variable in variables)
        return grads[0] if len(grads) == 1 else grads

    return output.data.copy(), pullback


def jacrev(fun: Callable, argnum=0):
    """Construct a dense Jacobian by repeated reverse-mode pullbacks.

    This is intended for verification and small scientific problems; it avoids
    materializing local Jacobians but does materialize the final dense result.
    """

    def transformed(*args):
        argnum_norm = int(argnum) % len(args)
        value, pullback = vjp(fun, *args)
        value_array = np.asarray(value)
        input_shape = np.asarray(args[argnum_norm]).shape
        rows = []
        for i in range(value_array.size):
            basis = np.zeros_like(value_array)
            basis.flat[i] = 1.0
            grads = pullback(basis)
            selected = grads if len(args) == 1 else grads[argnum_norm]
            rows.append(np.asarray(selected).reshape(-1))
        return np.stack(rows).reshape(value_array.shape + input_shape)

    return transformed


def stop_gradient(x):
    """Return a detached Tensor constant."""
    return x.detach() if isinstance(x, Tensor) else Tensor(x, requires_grad=False)


def checkpoint(fun: Callable):
    """Rematerialize ``fun`` during the reverse pass instead of retaining it.

    The wrapped function must return one array-valued result.  Its forward pass
    is evaluated on raw NumPy arrays, so internal nodes are not retained.  On
    the reverse pass the function is re-evaluated on fresh active ``Tensor``
    inputs and its local pullback is applied.  This is selective checkpointing:
    retained tape memory is exchanged for deterministic recomputation.
    """

    def wrapped(*args, **kwargs):
        tensors = tuple(
            arg if isinstance(arg, Tensor) else Tensor(arg, requires_grad=False)
            for arg in args
        )
        active = tuple(t for t in tensors if t.requires_grad)
        primal_args = tuple(t.data for t in tensors)
        forward_value = fun(*primal_args, **kwargs)
        if isinstance(forward_value, Tensor):
            value = forward_value.data.copy()
        else:
            value = np.asarray(forward_value, dtype=np.float64)
        out = Tensor(value, active, "checkpoint", bool(active))

        def _backward():
            if not active:
                return
            replay_args = []
            replay_active = []
            for tensor in tensors:
                replay = Tensor(tensor.data.copy(), requires_grad=tensor.requires_grad)
                replay_args.append(replay)
                if tensor.requires_grad:
                    replay_active.append((tensor, replay))
            replay_output = fun(*replay_args, **kwargs)
            replay_output = _tensor_output(replay_output)
            if not replay_output.requires_grad:
                raise RuntimeError(
                    "checkpointed function disconnected its output from all active inputs"
                )
            replay_output.backward(out.grad)
            for original, replay in replay_active:
                original.grad += replay.grad

        out._backward = _backward
        return out

    return wrapped
