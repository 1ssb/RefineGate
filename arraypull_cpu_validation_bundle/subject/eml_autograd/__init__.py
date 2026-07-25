"""Pullback core: protocol-native automatic differentiation for NumPy."""

from .engine import (
    Tensor,
    SUPPORTED_NUMPY_FUNCTIONS,
    SUPPORTED_NUMPY_UFUNCS,
    concatenate,
    primitive,
    register_primitive,
    register_ufunc,
    stack,
    unbroadcast,
    where,
)
from .forward import Dual, jacfwd, jvp
from .transforms import (
    checkpoint,
    grad,
    jacrev,
    stop_gradient,
    value_and_grad,
    vjp,
)
from .interop import (
    scipy_jacobian,
    scipy_linear_operator,
    scipy_linear_operator_jac,
    scipy_value_and_grad,
)
from .solvers import (
    LeastSquaresResult,
    conjugate_gradient,
    gauss_newton_product,
    least_squares,
)
from . import eml, nn, optim, symbolic
from .eml import (
    eml as eml_op,
    eml_decomposed,
    exp,
    exp_e,
    gauss,
    identity,
    ln,
    power,
    pure_exp,
    pure_identity,
    pure_ln,
    reciprocal,
    sigmoid,
    sinh,
    cosh,
    softplus,
    sqrt,
    tanh,
)
from .optim import Adam, SGD
from .nn import Linear, MLP, Module, bce_loss, mse_loss
from .symbolic import Leaf, Node, build_full_tree, fit_tree, search

__version__ = "0.4.0"

__all__ = [
    "Tensor", "Dual", "unbroadcast", "primitive", "register_primitive",
    "register_ufunc", "concatenate", "stack", "where",
    "SUPPORTED_NUMPY_UFUNCS", "SUPPORTED_NUMPY_FUNCTIONS",
    "grad", "value_and_grad", "vjp", "jvp", "jacrev", "jacfwd",
    "checkpoint", "stop_gradient", "scipy_value_and_grad",
    "scipy_jacobian", "scipy_linear_operator", "scipy_linear_operator_jac",
    "least_squares", "gauss_newton_product", "conjugate_gradient",
    "LeastSquaresResult", "eml", "optim", "nn", "symbolic", "eml_op",
    "eml_decomposed", "exp", "ln", "sqrt", "power", "reciprocal",
    "sinh", "cosh", "tanh", "sigmoid", "softplus", "gauss", "exp_e",
    "identity", "pure_exp", "pure_ln", "pure_identity", "SGD", "Adam",
    "Linear", "MLP", "Module", "mse_loss", "bce_loss", "search",
    "fit_tree", "Node", "Leaf", "build_full_tree", "__version__",
]
