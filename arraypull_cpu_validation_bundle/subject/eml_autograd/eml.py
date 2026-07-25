"""
EML operator and two complementary elementary-function layers.

``eml(x, y) = exp(x) - ln(y)`` is the uniform symbolic primitive. Functions
prefixed ``pure_`` are literal EML-and-1 constructions. The ordinary public
functions use compact, numerically stable Tensor kernels where that materially
improves training; symbolic trees continue to contain only EML nodes.
"""

from __future__ import annotations

import numpy as np

from .engine import Tensor
from .forward import Dual

ONE = Tensor(1.0, requires_grad=False)


def _tensor(x):
    return x if isinstance(x, (Tensor, Dual)) else Tensor(x, requires_grad=False)


# ---------------------------------------------------------------------- #
# Atomic operator and literal EML reconstructions
# ---------------------------------------------------------------------- #
def eml(x, y):
    """The differentiable binary operator ``exp(x) - log(y)``."""
    x, y = _tensor(x), _tensor(y)
    return x.eml(y)


def eml_decomposed(x, y):
    """Reference composition used to quantify fused-tape savings."""
    x, y = _tensor(x), _tensor(y)
    return x.exp() - y.log()


def pure_exp(x):
    """Literal EML construction: exp(x) = eml(x, 1)."""
    return eml(x, ONE)


def pure_ln(x):
    """Literal EML-and-1 construction of log(x), valid for x > 0."""
    # log(x) = eml(1, eml(eml(1, x), 1))
    return eml(ONE, eml(eml(ONE, x), ONE))


def pure_identity(x):
    """Literal EML construction of the identity map."""
    return pure_ln(pure_exp(x))


def exp_e():
    """The constant e = eml(1, 1)."""
    return eml(ONE, ONE)


# ---------------------------------------------------------------------- #
# Numerically efficient elementary layer
# ---------------------------------------------------------------------- #
def exp(x):
    return pure_exp(x)


def ln(x):
    return _tensor(x).log()


def identity(x):
    return _tensor(x)


def add(a, b):
    return _tensor(a) + _tensor(b)


def sub(a, b):
    return _tensor(a) - _tensor(b)


def mul(a, b):
    return _tensor(a) * _tensor(b)


def power(x, p):
    return _tensor(x) ** p


def sqrt(x):
    return power(x, 0.5)


def reciprocal(x):
    return power(x, -1.0)


def sinh(x):
    x = _tensor(x)
    return (exp(x) - exp(-x)) * 0.5


def cosh(x):
    x = _tensor(x)
    return (exp(x) + exp(-x)) * 0.5


def tanh(x):
    return _tensor(x).tanh()


def sigmoid(x):
    return _tensor(x).sigmoid()


def softplus(x):
    return _tensor(x).softplus()


def gauss(x):
    x = _tensor(x)
    return exp(-(x * x))


UNARY = {
    "exp": exp,
    "ln": ln,
    "sqrt": sqrt,
    "reciprocal": reciprocal,
    "sinh": sinh,
    "cosh": cosh,
    "tanh": tanh,
    "sigmoid": sigmoid,
    "softplus": softplus,
    "gauss": gauss,
    "identity": identity,
}

CONSTANTS = {
    "one": lambda: Tensor(1.0, requires_grad=False),
    "e": exp_e,
}
