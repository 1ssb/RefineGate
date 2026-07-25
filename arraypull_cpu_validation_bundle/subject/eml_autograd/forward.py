"""Forward-mode automatic differentiation and Jacobian-vector products.

``Dual`` pairs a primal array with a tangent array and participates in ordinary
NumPy expressions through the same official dispatch protocols used by the
reverse-mode ``Tensor``.  The resulting ``jvp`` transform complements reverse
``vjp``: together they provide matrix-free products with a Jacobian and its
transpose, the basic interface required by Krylov and Gauss-Newton methods.
"""

from __future__ import annotations

import numbers
from collections.abc import Sequence

import numpy as np

from .engine import _CUSTOM_JVP_RULES, _axes_tuple


def _array(x):
    if isinstance(x, np.ndarray):
        return x.astype(np.float64, copy=False)
    return np.asarray(x, dtype=np.float64)


def _dual(x):
    if isinstance(x, Dual):
        return x
    primal = _array(x)
    return Dual(primal, np.zeros_like(primal))


class Dual:
    """A primal value paired with a directional derivative (tangent)."""

    __array_priority__ = 2000
    __slots__ = ("primal", "tangent")

    def __init__(self, primal, tangent):
        primal = _array(primal)
        tangent = _array(tangent)
        try:
            tangent = np.broadcast_to(tangent, primal.shape).copy()
        except ValueError as exc:
            raise ValueError(
                f"tangent shape {tangent.shape} is incompatible with primal "
                f"shape {primal.shape}"
            ) from exc
        self.primal = primal
        self.tangent = tangent

    @property
    def shape(self):
        return self.primal.shape

    @property
    def ndim(self):
        return self.primal.ndim

    @property
    def size(self):
        return self.primal.size

    @property
    def dtype(self):
        return self.primal.dtype

    @property
    def T(self):
        return self.transpose()

    def __len__(self):
        return len(self.primal)

    def __repr__(self):
        return f"Dual(primal={self.primal}, tangent={self.tangent})"

    def __array_namespace__(self, api_version=None):
        return np

    # ------------------------------------------------------------------ #
    # Elementwise arithmetic
    # ------------------------------------------------------------------ #
    def __add__(self, other):
        other = _dual(other)
        return Dual(self.primal + other.primal, self.tangent + other.tangent)

    def __mul__(self, other):
        other = _dual(other)
        return Dual(
            self.primal * other.primal,
            self.tangent * other.primal + self.primal * other.tangent,
        )

    def __pow__(self, power):
        if isinstance(power, Dual) or not isinstance(power, numbers.Real):
            raise TypeError("only scalar real powers are supported")
        value = self.primal**power
        tangent = power * self.primal ** (power - 1) * self.tangent
        return Dual(value, tangent)

    def exp(self):
        value = np.exp(self.primal)
        return Dual(value, value * self.tangent)

    def expm1(self):
        value = np.expm1(self.primal)
        return Dual(value, (value + 1.0) * self.tangent)

    def log(self):
        return Dual(np.log(self.primal), self.tangent / self.primal)

    def log1p(self):
        return Dual(np.log1p(self.primal), self.tangent / (1.0 + self.primal))

    def sqrt(self):
        value = np.sqrt(self.primal)
        return Dual(value, 0.5 * self.tangent / value)

    def sin(self):
        return Dual(np.sin(self.primal), np.cos(self.primal) * self.tangent)

    def cos(self):
        return Dual(np.cos(self.primal), -np.sin(self.primal) * self.tangent)

    def sinh(self):
        return Dual(np.sinh(self.primal), np.cosh(self.primal) * self.tangent)

    def cosh(self):
        return Dual(np.cosh(self.primal), np.sinh(self.primal) * self.tangent)

    def tanh(self):
        value = np.tanh(self.primal)
        return Dual(value, (1.0 - value * value) * self.tangent)

    def absolute(self):
        return Dual(np.abs(self.primal), np.sign(self.primal) * self.tangent)

    def maximum(self, other):
        other = _dual(other)
        left = self.primal >= other.primal
        value = np.maximum(self.primal, other.primal)
        tangent = np.where(left, self.tangent, other.tangent)
        return Dual(value, tangent)

    def minimum(self, other):
        return -((-self).maximum(-_dual(other)))

    def logaddexp(self, other):
        other = _dual(other)
        value = np.logaddexp(self.primal, other.primal)
        wa = np.exp(self.primal - value)
        wb = np.exp(other.primal - value)
        return Dual(value, wa * self.tangent + wb * other.tangent)

    def sigmoid(self):
        flat = self.primal.ravel()
        result = np.empty_like(flat)
        pos = flat >= 0
        result[pos] = 1.0 / (1.0 + np.exp(-flat[pos]))
        neg_exp = np.exp(flat[~pos])
        result[~pos] = neg_exp / (1.0 + neg_exp)
        value = result.reshape(self.shape)
        return Dual(value, value * (1.0 - value) * self.tangent)

    def softplus(self):
        value = np.logaddexp(0.0, self.primal)
        sig = _dual(self).sigmoid().primal
        return Dual(value, sig * self.tangent)

    def eml(self, other):
        other = _dual(other)
        exp_x = np.exp(self.primal)
        value = exp_x - np.log(other.primal)
        tangent = exp_x * self.tangent - other.tangent / other.primal
        return Dual(value, tangent)

    # ------------------------------------------------------------------ #
    # Linear algebra, reductions, and shapes
    # ------------------------------------------------------------------ #
    def matmul(self, other):
        other = _dual(other)
        return Dual(
            np.matmul(self.primal, other.primal),
            np.matmul(self.tangent, other.primal)
            + np.matmul(self.primal, other.tangent),
        )

    def sum(self, axis=None, keepdims=False):
        axes = _axes_tuple(axis, self.ndim) if axis is not None else None
        np_axis = axes[0] if axes is not None and len(axes) == 1 else axes
        return Dual(
            self.primal.sum(axis=np_axis, keepdims=keepdims),
            self.tangent.sum(axis=np_axis, keepdims=keepdims),
        )

    def mean(self, axis=None, keepdims=False):
        axes = _axes_tuple(axis, self.ndim) if axis is not None else None
        np_axis = axes[0] if axes is not None and len(axes) == 1 else axes
        return Dual(
            self.primal.mean(axis=np_axis, keepdims=keepdims),
            self.tangent.mean(axis=np_axis, keepdims=keepdims),
        )

    def reshape(self, *shape, order="C"):
        if len(shape) == 1 and isinstance(shape[0], Sequence):
            shape = tuple(shape[0])
        if order != "C":
            raise NotImplementedError("only C-order reshape is differentiable")
        return Dual(
            self.primal.reshape(*shape, order=order),
            self.tangent.reshape(*shape, order=order),
        )

    def transpose(self, axes=None):
        if axes is not None:
            axes = tuple(axes)
        return Dual(
            np.transpose(self.primal, axes=axes),
            np.transpose(self.tangent, axes=axes),
        )

    def broadcast_to(self, shape):
        return Dual(
            np.broadcast_to(self.primal, shape),
            np.broadcast_to(self.tangent, shape),
        )

    def squeeze(self, axis=None):
        return Dual(
            np.squeeze(self.primal, axis=axis),
            np.squeeze(self.tangent, axis=axis),
        )

    def expand_dims(self, axis):
        return Dual(
            np.expand_dims(self.primal, axis=axis),
            np.expand_dims(self.tangent, axis=axis),
        )

    def __getitem__(self, index):
        return Dual(self.primal[index], self.tangent[index])

    # ------------------------------------------------------------------ #
    # Python operators and comparisons
    # ------------------------------------------------------------------ #
    def __neg__(self):
        return Dual(-self.primal, -self.tangent)

    def __sub__(self, other):
        return self + (-_dual(other))

    def __rsub__(self, other):
        return _dual(other) + (-self)

    def __truediv__(self, other):
        return self * (_dual(other) ** -1)

    def __rtruediv__(self, other):
        return _dual(other) * (self ** -1)

    def __abs__(self):
        return self.absolute()

    def __matmul__(self, other):
        return self.matmul(other)

    def __rmatmul__(self, other):
        return _dual(other).matmul(self)

    __radd__ = __add__
    __rmul__ = __mul__

    def __lt__(self, other):
        return self.primal < _dual(other).primal

    def __le__(self, other):
        return self.primal <= _dual(other).primal

    def __gt__(self, other):
        return self.primal > _dual(other).primal

    def __ge__(self, other):
        return self.primal >= _dual(other).primal

    def __eq__(self, other):
        return self.primal == _dual(other).primal

    def __ne__(self, other):
        return self.primal != _dual(other).primal

    # ------------------------------------------------------------------ #
    # NumPy protocol dispatch
    # ------------------------------------------------------------------ #
    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        out_arg = kwargs.pop("out", None)
        where_arg = kwargs.pop("where", True)
        if out_arg is not None or where_arg is not True:
            return NotImplemented
        if kwargs.get("dtype") is not None:
            return NotImplemented
        kwargs.pop("dtype", None)

        if method == "reduce" and ufunc is np.add:
            x = _dual(inputs[0])
            return x.sum(
                axis=kwargs.pop("axis", None),
                keepdims=kwargs.pop("keepdims", False),
            )
        if method != "__call__" or kwargs:
            return NotImplemented

        custom = _CUSTOM_JVP_RULES.get(ufunc)
        if custom is not None:
            duals = tuple(_dual(x) for x in inputs)
            primals = tuple(x.primal for x in duals)
            tangents = tuple(x.tangent for x in duals)
            output = _array(ufunc(*primals))
            tangent = _array(custom(tangents, output, *primals))
            return Dual(output, tangent)

        if ufunc is np.add:
            return _dual(inputs[0]) + inputs[1]
        if ufunc is np.subtract:
            return _dual(inputs[0]) - inputs[1]
        if ufunc is np.multiply:
            return _dual(inputs[0]) * inputs[1]
        if ufunc in (np.divide, np.true_divide):
            return _dual(inputs[0]) / inputs[1]
        if ufunc is np.negative:
            return -_dual(inputs[0])
        if ufunc is np.positive:
            return _dual(inputs[0])
        if ufunc in (np.power, np.float_power):
            return _dual(inputs[0]) ** inputs[1]
        if ufunc is np.square:
            x = _dual(inputs[0])
            return x * x
        if ufunc is np.reciprocal:
            return _dual(inputs[0]) ** -1
        if ufunc is np.exp:
            return _dual(inputs[0]).exp()
        if ufunc is np.expm1:
            return _dual(inputs[0]).expm1()
        if ufunc is np.log:
            return _dual(inputs[0]).log()
        if ufunc is np.log1p:
            return _dual(inputs[0]).log1p()
        if ufunc is np.sqrt:
            return _dual(inputs[0]).sqrt()
        if ufunc is np.sin:
            return _dual(inputs[0]).sin()
        if ufunc is np.cos:
            return _dual(inputs[0]).cos()
        if ufunc is np.sinh:
            return _dual(inputs[0]).sinh()
        if ufunc is np.cosh:
            return _dual(inputs[0]).cosh()
        if ufunc is np.tanh:
            return _dual(inputs[0]).tanh()
        if ufunc in (np.absolute, np.fabs):
            return _dual(inputs[0]).absolute()
        if ufunc is np.maximum:
            return _dual(inputs[0]).maximum(inputs[1])
        if ufunc is np.minimum:
            return _dual(inputs[0]).minimum(inputs[1])
        if ufunc is np.logaddexp:
            return _dual(inputs[0]).logaddexp(inputs[1])
        if ufunc is np.matmul:
            return _dual(inputs[0]).matmul(inputs[1])
        return NotImplemented

    def __array_function__(self, func, types, args, kwargs):
        if not all(issubclass(t, (Dual, np.ndarray)) for t in types):
            return NotImplemented

        if func is np.sum:
            if kwargs.get("out") is not None or kwargs.get("dtype") is not None:
                return NotImplemented
            if "initial" in kwargs or "where" in kwargs:
                return NotImplemented
            return _dual(args[0]).sum(
                axis=kwargs.get("axis", None),
                keepdims=kwargs.get("keepdims", False),
            )

        if func is np.mean:
            if kwargs.get("out") is not None or kwargs.get("dtype") is not None:
                return NotImplemented
            if "where" in kwargs:
                return NotImplemented
            return _dual(args[0]).mean(
                axis=kwargs.get("axis", None),
                keepdims=kwargs.get("keepdims", False),
            )

        if func is np.reshape:
            return _dual(args[0]).reshape(args[1], order=kwargs.get("order", "C"))

        if func is np.transpose:
            axes = args[1] if len(args) > 1 else kwargs.get("axes", None)
            return _dual(args[0]).transpose(axes)

        if func is np.ravel:
            return _dual(args[0]).reshape((-1,), order=kwargs.get("order", "C"))

        if func is np.squeeze:
            axis = args[1] if len(args) > 1 else kwargs.get("axis", None)
            return _dual(args[0]).squeeze(axis)

        if func is np.expand_dims:
            return _dual(args[0]).expand_dims(args[1])

        if func is np.broadcast_to:
            return _dual(args[0]).broadcast_to(args[1])

        if func is np.dot:
            a, b = _dual(args[0]), _dual(args[1])
            if a.ndim > 2 or b.ndim > 2:
                return NotImplemented
            return a.matmul(b)

        if func is np.concatenate:
            arrays = tuple(_dual(a) for a in args[0])
            axis = kwargs.get("axis", 0)
            return Dual(
                np.concatenate([a.primal for a in arrays], axis=axis),
                np.concatenate([a.tangent for a in arrays], axis=axis),
            )

        if func is np.stack:
            arrays = tuple(_dual(a) for a in args[0])
            axis = kwargs.get("axis", 0)
            return Dual(
                np.stack([a.primal for a in arrays], axis=axis),
                np.stack([a.tangent for a in arrays], axis=axis),
            )

        if func is np.where and len(args) == 3:
            condition, x, y = args
            x, y = _dual(x), _dual(y)
            return Dual(
                np.where(condition, x.primal, y.primal),
                np.where(condition, x.tangent, y.tangent),
            )

        if func is np.clip:
            a = _dual(args[0])
            a_min = args[1] if len(args) > 1 else kwargs.get("a_min", None)
            a_max = args[2] if len(args) > 2 else kwargs.get("a_max", None)
            if kwargs.get("out") is not None:
                return NotImplemented
            if a_min is not None:
                a = a.maximum(a_min)
            if a_max is not None:
                a = a.minimum(a_max)
            return a

        if func is np.linalg.norm:
            a = _dual(args[0])
            ord_value = kwargs.get("ord", None)
            axis = kwargs.get("axis", None)
            keepdims = kwargs.get("keepdims", False)
            if ord_value not in (None, 2, "fro"):
                return NotImplemented
            return (a * a).sum(axis=axis, keepdims=keepdims).sqrt()

        return NotImplemented


def _normalize_pair(values, name):
    if isinstance(values, tuple):
        return values, False
    if isinstance(values, list):
        return tuple(values), False
    return (values,), True


def jvp(fun, primals, tangents):
    """Evaluate ``fun`` and its Jacobian-vector product.

    ``primals`` and ``tangents`` may each be a single array or tuples of arrays.
    The return value is ``(primal_output, tangent_output)``.  No Jacobian is
    materialized.
    """
    primal_values, primal_single = _normalize_pair(primals, "primals")
    tangent_values, tangent_single = _normalize_pair(tangents, "tangents")
    if primal_single != tangent_single or len(primal_values) != len(tangent_values):
        raise ValueError("primals and tangents must have the same tree structure")
    duals = tuple(Dual(p, t) for p, t in zip(primal_values, tangent_values))
    output = fun(*duals)
    if isinstance(output, Dual):
        return output.primal.copy(), output.tangent.copy()
    value = _array(output)
    return value.copy(), np.zeros_like(value)


def jacfwd(fun, argnum=0):
    """Construct a dense Jacobian with repeated forward-mode JVPs."""

    def transformed(*args):
        index = int(argnum) % len(args)
        input_array = _array(args[index])
        columns = []
        output_shape = None
        for i in range(input_array.size):
            tangent = np.zeros_like(input_array)
            tangent.flat[i] = 1.0
            all_tangents = [np.zeros_like(_array(a)) for a in args]
            all_tangents[index] = tangent
            value, column = jvp(fun, tuple(args), tuple(all_tangents))
            output_shape = value.shape
            columns.append(np.asarray(column).reshape(-1))
        matrix = np.stack(columns, axis=-1)
        return matrix.reshape(output_shape + input_array.shape)

    return transformed
