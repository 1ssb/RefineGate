"""
engine.py - protocol-first reverse-mode automatic differentiation for NumPy.

The core abstraction is a primal value paired with a local vector-Jacobian
product (VJP).  A dynamic tape records only *active* parents, so constants do
not enter the reverse graph.  NumPy's ``__array_ufunc__`` and
``__array_function__`` protocols let ordinary NumPy-authored functions operate
on ``Tensor`` inputs without being rewritten.

The implementation is deliberately small, CPU-only, and dependency-free beyond
NumPy.  It supports broadcasting, general ``matmul``, tuple-axis reductions,
shape transforms, stable scalar kernels, reusable VJPs, and deep graphs through
an iterative topological traversal.
"""

from __future__ import annotations

import functools
import numbers
from collections.abc import Callable, Sequence

import numpy as np


ArrayLike = object
_CUSTOM_UFUNC_HANDLERS: dict[np.ufunc, Callable] = {}
_CUSTOM_JVP_RULES: dict[np.ufunc, Callable] = {}


def _as_array(x):
    if isinstance(x, np.ndarray):
        return x.astype(np.float64, copy=False)
    return np.asarray(x, dtype=np.float64)


def _tensor(x):
    return x if isinstance(x, Tensor) else Tensor(x, requires_grad=False)


def _parents(*xs):
    """Retain only active inputs: a small form of AD activity analysis."""
    return tuple(x for x in xs if x.requires_grad)


def _axes_tuple(axis, ndim):
    if axis is None:
        return None
    axes = (axis,) if isinstance(axis, numbers.Integral) else tuple(axis)
    norm = tuple(int(a) % ndim for a in axes)
    if len(set(norm)) != len(norm):
        raise ValueError("duplicate reduction axis")
    return norm


def unbroadcast(grad, shape):
    """Sum ``grad`` down to ``shape``, reversing NumPy broadcasting."""
    grad = np.asarray(grad, dtype=np.float64)
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, dim in enumerate(shape):
        if dim == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad.reshape(shape)


def primitive(name: str, forward: Callable, vjp: Callable):
    """Create a differentiable primitive from a primal rule and a VJP rule.

    ``forward(*arrays)`` computes the primal output. ``vjp(cotangent, output,
    *arrays)`` returns one cotangent per input.  The helper is intentionally
    small: external numerical operations can join the tape without modifying
    the engine itself.
    """

    @functools.wraps(forward)
    def apply(*args):
        tensors = tuple(_tensor(arg) for arg in args)
        arrays = tuple(t.data for t in tensors)
        value = _as_array(forward(*arrays))
        out = Tensor(
            value,
            _parents(*tensors),
            name,
            any(t.requires_grad for t in tensors),
        )

        def _backward():
            if not out.requires_grad:
                return
            grads = vjp(out.grad, out.data, *arrays)
            if not isinstance(grads, tuple):
                grads = (grads,)
            if len(grads) != len(tensors):
                raise RuntimeError(
                    f"primitive {name!r} returned {len(grads)} VJPs for "
                    f"{len(tensors)} inputs"
                )
            for tensor, grad in zip(tensors, grads):
                if tensor.requires_grad:
                    tensor.grad += unbroadcast(grad, tensor.shape)

        out._backward = _backward
        return out

    apply.__name__ = name
    return apply


def register_ufunc(ufunc: np.ufunc, implementation: Callable):
    """Register a Tensor implementation for an external NumPy-style ufunc."""
    if not isinstance(ufunc, np.ufunc):
        raise TypeError("register_ufunc expects a numpy.ufunc")
    _CUSTOM_UFUNC_HANDLERS[ufunc] = implementation
    return implementation


def register_primitive(
    ufunc: np.ufunc,
    vjp: Callable,
    *,
    jvp: Callable | None = None,
    name: str | None = None,
):
    """Attach an external ufunc to reverse and optional forward AD.

    The reverse rule has signature ``vjp(cotangent, output, *primals)`` and
    returns one input cotangent per primal.  The optional forward rule has
    signature ``jvp(tangents, output, *primals)`` and returns the output
    tangent.  A NumPy or SciPy ufunc can therefore join both transformation
    modes with one registration statement::

        erf = register_primitive(
            scipy.special.erf,
            lambda g, y, x: (g * 2 / np.sqrt(np.pi) * np.exp(-x*x),),
            jvp=lambda ts, y, x: ts[0] * 2 / np.sqrt(np.pi) * np.exp(-x*x),
        )
    """
    op = primitive(name or ufunc.__name__, lambda *xs: ufunc(*xs), vjp)
    register_ufunc(ufunc, op)
    if jvp is not None:
        _CUSTOM_JVP_RULES[ufunc] = jvp
    return op


class Tensor:
    """A value and a node in a dynamic reverse-mode computation graph."""

    __array_priority__ = 1000
    __slots__ = ("data", "grad", "_backward", "_parents", "requires_grad", "_op")

    def __init__(self, data, _parents=(), _op="", requires_grad=True):
        self.data = _as_array(data)
        self.grad = np.zeros_like(self.data)
        self._backward = lambda: None
        self._parents = tuple(_parents)
        self.requires_grad = bool(requires_grad)
        self._op = _op

    # ------------------------------------------------------------------ #
    # Array metadata and conversion
    # ------------------------------------------------------------------ #
    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def size(self):
        return self.data.size

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def T(self):
        return self.transpose()

    def __len__(self):
        return len(self.data)

    def __repr__(self):
        return (
            f"Tensor(data={self.data}, grad={self.grad}, "
            f"requires_grad={self.requires_grad}, op='{self._op}')"
        )

    def numpy(self):
        return self.data.copy()

    def item(self):
        return self.data.item()

    def detach(self):
        return Tensor(self.data.copy(), requires_grad=False)

    def clone(self):
        return Tensor(self.data.copy(), requires_grad=self.requires_grad)

    def __array_namespace__(self, api_version=None):
        # NumPy operations in this namespace dispatch back through the two
        # protocols implemented below. Creation/coercion routines are outside
        # the supported differentiable surface.
        return np

    # ------------------------------------------------------------------ #
    # Primitive arithmetic
    # ------------------------------------------------------------------ #
    def __add__(self, other):
        other = _tensor(other)
        out = Tensor(
            self.data + other.data,
            _parents(self, other),
            "+",
            self.requires_grad or other.requires_grad,
        )

        def _backward():
            if self.requires_grad:
                self.grad += unbroadcast(out.grad, self.shape)
            if other.requires_grad:
                other.grad += unbroadcast(out.grad, other.shape)

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = _tensor(other)
        out = Tensor(
            self.data * other.data,
            _parents(self, other),
            "*",
            self.requires_grad or other.requires_grad,
        )

        def _backward():
            if self.requires_grad:
                self.grad += unbroadcast(other.data * out.grad, self.shape)
            if other.requires_grad:
                other.grad += unbroadcast(self.data * out.grad, other.shape)

        out._backward = _backward
        return out

    def __pow__(self, p):
        if isinstance(p, Tensor) or not isinstance(p, numbers.Real):
            raise TypeError("only scalar real powers are supported")
        value = self.data**p
        out = Tensor(value, _parents(self), f"**{p}", self.requires_grad)

        def _backward():
            if self.requires_grad:
                self.grad += unbroadcast(
                    p * self.data ** (p - 1) * out.grad, self.shape
                )

        out._backward = _backward
        return out

    def exp(self):
        value = np.exp(self.data)
        out = Tensor(value, _parents(self), "exp", self.requires_grad)

        def _backward():
            if self.requires_grad:
                self.grad += unbroadcast(value * out.grad, self.shape)

        out._backward = _backward
        return out

    def expm1(self):
        value = np.expm1(self.data)
        deriv = value + 1.0
        out = Tensor(value, _parents(self), "expm1", self.requires_grad)

        def _backward():
            if self.requires_grad:
                self.grad += unbroadcast(deriv * out.grad, self.shape)

        out._backward = _backward
        return out

    def log(self):
        value = np.log(self.data)
        out = Tensor(value, _parents(self), "log", self.requires_grad)

        def _backward():
            if self.requires_grad:
                self.grad += unbroadcast(out.grad / self.data, self.shape)

        out._backward = _backward
        return out

    def log1p(self):
        value = np.log1p(self.data)
        out = Tensor(value, _parents(self), "log1p", self.requires_grad)

        def _backward():
            if self.requires_grad:
                self.grad += unbroadcast(out.grad / (1.0 + self.data), self.shape)

        out._backward = _backward
        return out

    def sqrt(self):
        value = np.sqrt(self.data)
        out = Tensor(value, _parents(self), "sqrt", self.requires_grad)

        def _backward():
            if self.requires_grad:
                self.grad += unbroadcast(0.5 * out.grad / value, self.shape)

        out._backward = _backward
        return out

    def sin(self):
        value = np.sin(self.data)
        deriv = np.cos(self.data)
        out = Tensor(value, _parents(self), "sin", self.requires_grad)

        def _backward():
            if self.requires_grad:
                self.grad += unbroadcast(deriv * out.grad, self.shape)

        out._backward = _backward
        return out

    def cos(self):
        value = np.cos(self.data)
        deriv = -np.sin(self.data)
        out = Tensor(value, _parents(self), "cos", self.requires_grad)

        def _backward():
            if self.requires_grad:
                self.grad += unbroadcast(deriv * out.grad, self.shape)

        out._backward = _backward
        return out

    def sinh(self):
        value = np.sinh(self.data)
        deriv = np.cosh(self.data)
        out = Tensor(value, _parents(self), "sinh", self.requires_grad)

        def _backward():
            if self.requires_grad:
                self.grad += unbroadcast(deriv * out.grad, self.shape)

        out._backward = _backward
        return out

    def cosh(self):
        value = np.cosh(self.data)
        deriv = np.sinh(self.data)
        out = Tensor(value, _parents(self), "cosh", self.requires_grad)

        def _backward():
            if self.requires_grad:
                self.grad += unbroadcast(deriv * out.grad, self.shape)

        out._backward = _backward
        return out

    def tanh(self):
        value = np.tanh(self.data)
        out = Tensor(value, _parents(self), "tanh", self.requires_grad)

        def _backward():
            if self.requires_grad:
                self.grad += unbroadcast((1.0 - value * value) * out.grad, self.shape)

        out._backward = _backward
        return out

    def sigmoid(self):
        flat = self.data.ravel()
        result = np.empty_like(flat)
        pos = flat >= 0
        result[pos] = 1.0 / (1.0 + np.exp(-flat[pos]))
        neg_exp = np.exp(flat[~pos])
        result[~pos] = neg_exp / (1.0 + neg_exp)
        value = result.reshape(self.shape)
        out = Tensor(value, _parents(self), "sigmoid", self.requires_grad)

        def _backward():
            if self.requires_grad:
                self.grad += unbroadcast(value * (1.0 - value) * out.grad, self.shape)

        out._backward = _backward
        return out

    def softplus(self):
        value = np.logaddexp(0.0, self.data)
        flat = self.data.ravel()
        sig = np.empty_like(flat)
        pos = flat >= 0
        sig[pos] = 1.0 / (1.0 + np.exp(-flat[pos]))
        neg_exp = np.exp(flat[~pos])
        sig[~pos] = neg_exp / (1.0 + neg_exp)
        deriv = sig.reshape(self.shape)
        out = Tensor(value, _parents(self), "softplus", self.requires_grad)

        def _backward():
            if self.requires_grad:
                self.grad += unbroadcast(deriv * out.grad, self.shape)

        out._backward = _backward
        return out

    def absolute(self):
        value = np.abs(self.data)
        deriv = np.sign(self.data)
        out = Tensor(value, _parents(self), "abs", self.requires_grad)

        def _backward():
            if self.requires_grad:
                self.grad += unbroadcast(deriv * out.grad, self.shape)

        out._backward = _backward
        return out

    def maximum(self, other):
        other = _tensor(other)
        value = np.maximum(self.data, other.data)
        out = Tensor(
            value,
            _parents(self, other),
            "maximum",
            self.requires_grad or other.requires_grad,
        )

        def _backward():
            # The derivative at ties is set deterministically to the left input.
            left = self.data >= other.data
            right = ~left
            if self.requires_grad:
                self.grad += unbroadcast(left * out.grad, self.shape)
            if other.requires_grad:
                other.grad += unbroadcast(right * out.grad, other.shape)

        out._backward = _backward
        return out

    def minimum(self, other):
        return -((-self).maximum(-_tensor(other)))

    def logaddexp(self, other):
        other = _tensor(other)
        value = np.logaddexp(self.data, other.data)
        da = np.exp(self.data - value)
        db = np.exp(other.data - value)
        out = Tensor(
            value,
            _parents(self, other),
            "logaddexp",
            self.requires_grad or other.requires_grad,
        )

        def _backward():
            if self.requires_grad:
                self.grad += unbroadcast(da * out.grad, self.shape)
            if other.requires_grad:
                other.grad += unbroadcast(db * out.grad, other.shape)

        out._backward = _backward
        return out

    def eml(self, other):
        """Fused ``exp(x) - log(y)`` node with a direct VJP."""
        other = _tensor(other)
        exp_x = np.exp(self.data)
        value = exp_x - np.log(other.data)
        out = Tensor(
            value,
            _parents(self, other),
            "eml",
            self.requires_grad or other.requires_grad,
        )

        def _backward():
            if self.requires_grad:
                self.grad += unbroadcast(exp_x * out.grad, self.shape)
            if other.requires_grad:
                other.grad += unbroadcast(-out.grad / other.data, other.shape)

        out._backward = _backward
        return out

    # ------------------------------------------------------------------ #
    # Linear algebra and shape operations
    # ------------------------------------------------------------------ #
    def matmul(self, other):
        other = _tensor(other)
        out = Tensor(
            np.matmul(self.data, other.data),
            _parents(self, other),
            "@",
            self.requires_grad or other.requires_grad,
        )

        def _backward():
            a, b, g = self.data, other.data, out.grad
            a_vec, b_vec = a.ndim == 1, b.ndim == 1
            a_mat = np.expand_dims(a, -2) if a_vec else a
            b_mat = np.expand_dims(b, -1) if b_vec else b

            if a_vec and b_vec:
                g_mat = np.asarray(g).reshape(1, 1)
            elif a_vec:
                g_mat = np.expand_dims(g, -2)
            elif b_vec:
                g_mat = np.expand_dims(g, -1)
            else:
                g_mat = g

            if self.requires_grad:
                ga = np.matmul(g_mat, np.swapaxes(b_mat, -1, -2))
                if a_vec:
                    ga = np.squeeze(ga, axis=-2)
                self.grad += unbroadcast(ga, self.shape)

            if other.requires_grad:
                gb = np.matmul(np.swapaxes(a_mat, -1, -2), g_mat)
                if b_vec:
                    gb = np.squeeze(gb, axis=-1)
                other.grad += unbroadcast(gb, other.shape)

        out._backward = _backward
        return out

    def sum(self, axis=None, keepdims=False):
        axes = _axes_tuple(axis, self.ndim) if axis is not None else None
        np_axis = axes[0] if axes is not None and len(axes) == 1 else axes
        out = Tensor(
            self.data.sum(axis=np_axis, keepdims=keepdims),
            _parents(self),
            "sum",
            self.requires_grad,
        )

        def _backward():
            if not self.requires_grad:
                return
            g = out.grad
            if axes is not None and not keepdims:
                for ax in sorted(axes):
                    g = np.expand_dims(g, ax)
            self.grad += np.broadcast_to(g, self.shape)

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        axes = _axes_tuple(axis, self.ndim) if axis is not None else None
        if axes is None:
            count = self.size
            np_axis = None
        else:
            count = int(np.prod([self.shape[a] for a in axes]))
            np_axis = axes[0] if len(axes) == 1 else axes
        return self.sum(axis=np_axis, keepdims=keepdims) * (1.0 / count)

    def reshape(self, *shape, order="C"):
        if len(shape) == 1 and isinstance(shape[0], Sequence):
            shape = tuple(shape[0])
        if order != "C":
            raise NotImplementedError("only C-order reshape is differentiable")
        out = Tensor(
            self.data.reshape(*shape, order=order),
            _parents(self),
            "reshape",
            self.requires_grad,
        )

        def _backward():
            if self.requires_grad:
                self.grad += out.grad.reshape(self.shape, order=order)

        out._backward = _backward
        return out

    def transpose(self, axes=None):
        if axes is not None:
            axes = tuple(axes)
        value = np.transpose(self.data, axes=axes)
        out = Tensor(value, _parents(self), "transpose", self.requires_grad)
        if axes is None:
            inverse = None
        else:
            inverse = tuple(np.argsort(axes))

        def _backward():
            if self.requires_grad:
                self.grad += np.transpose(out.grad, axes=inverse)

        out._backward = _backward
        return out

    def broadcast_to(self, shape):
        value = np.broadcast_to(self.data, shape)
        out = Tensor(value, _parents(self), "broadcast_to", self.requires_grad)

        def _backward():
            if self.requires_grad:
                self.grad += unbroadcast(out.grad, self.shape)

        out._backward = _backward
        return out

    def squeeze(self, axis=None):
        value = np.squeeze(self.data, axis=axis)
        out = Tensor(value, _parents(self), "squeeze", self.requires_grad)

        def _backward():
            if self.requires_grad:
                self.grad += out.grad.reshape(self.shape)

        out._backward = _backward
        return out

    def expand_dims(self, axis):
        value = np.expand_dims(self.data, axis=axis)
        out = Tensor(value, _parents(self), "expand_dims", self.requires_grad)

        def _backward():
            if self.requires_grad:
                self.grad += np.squeeze(out.grad, axis=axis)

        out._backward = _backward
        return out

    def __getitem__(self, index):
        value = self.data[index]
        out = Tensor(value, _parents(self), "slice", self.requires_grad)

        def _backward():
            if self.requires_grad:
                contribution = np.zeros_like(self.data)
                np.add.at(contribution, index, out.grad)
                self.grad += contribution

        out._backward = _backward
        return out

    def relu(self):
        return self.maximum(0.0)

    # ------------------------------------------------------------------ #
    # Python operators
    # ------------------------------------------------------------------ #
    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-_tensor(other))

    def __rsub__(self, other):
        return _tensor(other) + (-self)

    def __truediv__(self, other):
        return self * (_tensor(other) ** -1)

    def __rtruediv__(self, other):
        return _tensor(other) * (self ** -1)

    def __abs__(self):
        return self.absolute()

    # Comparisons deliberately return boolean NumPy arrays. They can select
    # branches (for example through np.where) but do not enter the AD tape.
    def __lt__(self, other):
        return self.data < _tensor(other).data

    def __le__(self, other):
        return self.data <= _tensor(other).data

    def __gt__(self, other):
        return self.data > _tensor(other).data

    def __ge__(self, other):
        return self.data >= _tensor(other).data

    def __eq__(self, other):
        return self.data == _tensor(other).data

    def __ne__(self, other):
        return self.data != _tensor(other).data

    __radd__ = __add__
    __rmul__ = __mul__

    def __matmul__(self, other):
        return self.matmul(other)

    def __rmatmul__(self, other):
        return _tensor(other).matmul(self)

    # ------------------------------------------------------------------ #
    # NumPy interoperability
    # ------------------------------------------------------------------ #
    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        out_arg = kwargs.pop("out", None)
        where = kwargs.pop("where", True)
        if out_arg is not None or where is not True:
            return NotImplemented
        if kwargs.get("dtype") is not None:
            return NotImplemented
        kwargs.pop("dtype", None)

        if method == "reduce" and ufunc is np.add:
            x = _tensor(inputs[0])
            return x.sum(
                axis=kwargs.pop("axis", None),
                keepdims=kwargs.pop("keepdims", False),
            )
        if method != "__call__" or kwargs:
            return NotImplemented

        custom = _CUSTOM_UFUNC_HANDLERS.get(ufunc)
        if custom is not None:
            return custom(*inputs)

        if ufunc is np.add:
            return _tensor(inputs[0]) + inputs[1]
        if ufunc is np.subtract:
            return _tensor(inputs[0]) - inputs[1]
        if ufunc is np.multiply:
            return _tensor(inputs[0]) * inputs[1]
        if ufunc in (np.divide, np.true_divide):
            return _tensor(inputs[0]) / inputs[1]
        if ufunc is np.negative:
            return -_tensor(inputs[0])
        if ufunc is np.positive:
            return _tensor(inputs[0])
        if ufunc in (np.power, np.float_power):
            return _tensor(inputs[0]) ** inputs[1]
        if ufunc is np.square:
            x = _tensor(inputs[0])
            return x * x
        if ufunc is np.reciprocal:
            return _tensor(inputs[0]) ** -1
        if ufunc is np.exp:
            return _tensor(inputs[0]).exp()
        if ufunc is np.expm1:
            return _tensor(inputs[0]).expm1()
        if ufunc is np.log:
            return _tensor(inputs[0]).log()
        if ufunc is np.log1p:
            return _tensor(inputs[0]).log1p()
        if ufunc is np.sqrt:
            return _tensor(inputs[0]).sqrt()
        if ufunc is np.sin:
            return _tensor(inputs[0]).sin()
        if ufunc is np.cos:
            return _tensor(inputs[0]).cos()
        if ufunc is np.sinh:
            return _tensor(inputs[0]).sinh()
        if ufunc is np.cosh:
            return _tensor(inputs[0]).cosh()
        if ufunc is np.tanh:
            return _tensor(inputs[0]).tanh()
        if ufunc in (np.absolute, np.fabs):
            return _tensor(inputs[0]).absolute()
        if ufunc is np.maximum:
            return _tensor(inputs[0]).maximum(inputs[1])
        if ufunc is np.minimum:
            return _tensor(inputs[0]).minimum(inputs[1])
        if ufunc is np.logaddexp:
            return _tensor(inputs[0]).logaddexp(inputs[1])
        if ufunc is np.matmul:
            return _tensor(inputs[0]).matmul(inputs[1])
        return NotImplemented

    def __array_function__(self, func, types, args, kwargs):
        if not all(issubclass(t, (Tensor, np.ndarray)) for t in types):
            return NotImplemented

        if func is np.sum:
            a = _tensor(args[0])
            if kwargs.get("out") is not None or kwargs.get("dtype") is not None:
                return NotImplemented
            if "initial" in kwargs or "where" in kwargs:
                return NotImplemented
            return a.sum(
                axis=kwargs.get("axis", None),
                keepdims=kwargs.get("keepdims", False),
            )

        if func is np.mean:
            a = _tensor(args[0])
            if kwargs.get("out") is not None or kwargs.get("dtype") is not None:
                return NotImplemented
            if "where" in kwargs:
                return NotImplemented
            return a.mean(
                axis=kwargs.get("axis", None),
                keepdims=kwargs.get("keepdims", False),
            )

        if func is np.reshape:
            a, shape = args[:2]
            return _tensor(a).reshape(shape, order=kwargs.get("order", "C"))

        if func is np.transpose:
            a = args[0]
            axes = args[1] if len(args) > 1 else kwargs.get("axes", None)
            return _tensor(a).transpose(axes)

        if func is np.ravel:
            a = args[0]
            order = kwargs.get("order", "C")
            return _tensor(a).reshape((-1,), order=order)

        if func is np.squeeze:
            a = args[0]
            axis = args[1] if len(args) > 1 else kwargs.get("axis", None)
            return _tensor(a).squeeze(axis)

        if func is np.expand_dims:
            return _tensor(args[0]).expand_dims(args[1])

        if func is np.broadcast_to:
            return _tensor(args[0]).broadcast_to(args[1])

        if func is np.dot:
            a, b = _tensor(args[0]), _tensor(args[1])
            if a.ndim > 2 or b.ndim > 2:
                return NotImplemented
            return a.matmul(b)

        if func is np.concatenate:
            arrays = args[0]
            axis = kwargs.get("axis", 0)
            return concatenate(arrays, axis=axis)

        if func is np.stack:
            arrays = args[0]
            axis = kwargs.get("axis", 0)
            return stack(arrays, axis=axis)

        if func is np.where and len(args) == 3:
            condition, x, y = args
            return where(condition, x, y)

        if func is np.clip:
            a = _tensor(args[0])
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
            a = _tensor(args[0])
            ord_value = kwargs.get("ord", None)
            axis = kwargs.get("axis", None)
            keepdims = kwargs.get("keepdims", False)
            if ord_value not in (None, 2, "fro"):
                return NotImplemented
            return (a * a).sum(axis=axis, keepdims=keepdims).sqrt()

        return NotImplemented

    # ------------------------------------------------------------------ #
    # Reverse-mode traversal
    # ------------------------------------------------------------------ #
    def _topological_order(self):
        """Iterative postorder traversal; safe for very deep computation graphs."""
        topo = []
        visited = set()
        stack = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            node_id = id(node)
            if expanded:
                topo.append(node)
                continue
            if node_id in visited:
                continue
            visited.add(node_id)
            stack.append((node, True))
            for parent in reversed(node._parents):
                if id(parent) not in visited:
                    stack.append((parent, False))
        return topo

    def backward(self, grad=None):
        """Accumulate a vector-Jacobian product into active leaves.

        Intermediate cotangents are cleared on every call, so the same retained
        tape can be pulled back repeatedly. Leaf gradients accumulate until
        ``zero_grad`` is called, matching optimizer-oriented conventions.
        """
        if not self.requires_grad:
            return

        topo = self._topological_order()
        for node in topo:
            if node._parents:
                node.grad = np.zeros_like(node.data)

        seed = np.ones_like(self.data) if grad is None else _as_array(grad)
        if seed.shape != self.shape:
            try:
                seed = np.broadcast_to(seed, self.shape).copy()
            except ValueError as exc:
                raise ValueError(
                    f"backward seed shape {seed.shape} is incompatible with {self.shape}"
                ) from exc

        if self._parents:
            self.grad = seed
        else:
            self.grad += seed

        for node in reversed(topo):
            node._backward()

    def zero_grad(self):
        self.grad = np.zeros_like(self.data)

    def graph_size(self):
        return len(self._topological_order())


def concatenate(arrays, axis=0):
    tensors = tuple(_tensor(a) for a in arrays)
    if not tensors:
        raise ValueError("need at least one array to concatenate")
    axis = int(axis) % tensors[0].ndim
    value = np.concatenate([t.data for t in tensors], axis=axis)
    out = Tensor(
        value,
        _parents(*tensors),
        "concatenate",
        any(t.requires_grad for t in tensors),
    )
    boundaries = np.cumsum([0] + [t.shape[axis] for t in tensors])

    def _backward():
        for i, tensor in enumerate(tensors):
            if not tensor.requires_grad:
                continue
            index = [slice(None)] * out.ndim
            index[axis] = slice(boundaries[i], boundaries[i + 1])
            tensor.grad += out.grad[tuple(index)]

    out._backward = _backward
    return out


def stack(arrays, axis=0):
    tensors = tuple(_tensor(a) for a in arrays)
    if not tensors:
        raise ValueError("need at least one array to stack")
    ndim = tensors[0].ndim + 1
    axis = int(axis) % ndim
    return concatenate([t.expand_dims(axis) for t in tensors], axis=axis)


def where(condition, x, y):
    condition = np.asarray(condition, dtype=bool)
    x, y = _tensor(x), _tensor(y)
    value = np.where(condition, x.data, y.data)
    out = Tensor(
        value,
        _parents(x, y),
        "where",
        x.requires_grad or y.requires_grad,
    )

    def _backward():
        if x.requires_grad:
            x.grad += unbroadcast(np.where(condition, out.grad, 0.0), x.shape)
        if y.requires_grad:
            y.grad += unbroadcast(np.where(condition, 0.0, out.grad), y.shape)

    out._backward = _backward
    return out


SUPPORTED_NUMPY_UFUNCS = (
    "add", "subtract", "multiply", "divide", "negative", "positive",
    "power", "square", "reciprocal", "exp", "expm1", "log", "log1p",
    "sqrt", "sin", "cos", "sinh", "cosh", "tanh", "absolute",
    "maximum", "minimum", "logaddexp", "matmul",
)

SUPPORTED_NUMPY_FUNCTIONS = (
    "sum", "mean", "reshape", "transpose", "ravel", "squeeze",
    "expand_dims", "broadcast_to", "dot", "concatenate", "stack",
    "where", "clip", "linalg.norm",
)
