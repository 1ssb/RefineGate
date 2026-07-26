"""Reference constant refinement for arbitrary captured symbolic expressions."""

from __future__ import annotations

import ast
import hashlib
import math
import time
from dataclasses import dataclass

import numpy as np
import sympy as sp

ALLOWED_FUNCTIONS = {
    "sin": sp.sin,
    "cos": sp.cos,
    "exp": sp.exp,
    "log": sp.log,
}


@dataclass(frozen=True, slots=True)
class ExpressionStructure:
    node_count: int
    depth: int
    parameter_count: int
    conditionally_linear: bool
    add_count: int
    subtract_count: int
    multiply_count: int
    divide_count: int
    power_count: int
    sin_count: int
    cos_count: int
    exp_count: int
    log_count: int


@dataclass(frozen=True, slots=True)
class ParameterizedExpression:
    source: str
    variable_names: tuple[str, ...]
    expression: sp.Expr
    parameters: tuple[sp.Symbol, ...]
    initial_parameters: np.ndarray
    structure: ExpressionStructure


@dataclass(frozen=True, slots=True)
class ExpressionProxyScore:
    raw_score: float
    proxy_score: float
    proxy_parameters: np.ndarray
    gradient_norm: float
    condition_number: float
    step_norm: float


@dataclass(frozen=True, slots=True)
class ExpressionRefinementScore:
    score: float
    fit_loss: float
    fitted_parameters: np.ndarray
    cost_seconds: float
    succeeded: bool


class _ExpressionBuilder:
    def __init__(self, variable_names: tuple[str, ...]) -> None:
        self.variables = {name: sp.Symbol(name) for name in variable_names}
        self.parameters: list[sp.Symbol] = []
        self.initial_values: list[float] = []
        self.counts = {
            "add": 0,
            "subtract": 0,
            "multiply": 0,
            "divide": 0,
            "power": 0,
            "sin": 0,
            "cos": 0,
            "exp": 0,
            "log": 0,
        }

    def parameter(self, value: float) -> sp.Symbol:
        symbol = sp.Symbol(f"p{len(self.parameters)}")
        self.parameters.append(symbol)
        self.initial_values.append(float(value))
        return symbol

    def build(self, node: ast.AST) -> sp.Expr:
        if isinstance(node, ast.Name):
            try:
                return self.variables[node.id]
            except KeyError as error:
                raise ValueError(f"unknown variable: {node.id}") from error
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return self.parameter(float(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            if isinstance(node.operand, ast.Constant) and isinstance(
                node.operand.value, int | float
            ):
                return self.parameter(-float(node.operand.value))
            return -self.build(node.operand)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            return self.build(node.operand)
        if isinstance(node, ast.BinOp):
            left = self.build(node.left)
            right = self.build(node.right)
            if isinstance(node.op, ast.Add):
                self.counts["add"] += 1
                return left + right
            if isinstance(node.op, ast.Sub):
                self.counts["subtract"] += 1
                return left - right
            if isinstance(node.op, ast.Mult):
                self.counts["multiply"] += 1
                return left * right
            if isinstance(node.op, ast.Div):
                self.counts["divide"] += 1
                return left / right
            if isinstance(node.op, ast.Pow):
                self.counts["power"] += 1
                return left**right
            raise ValueError(f"unsupported binary operator: {type(node.op).__name__}")
        if isinstance(node, ast.Call):
            if (
                not isinstance(node.func, ast.Name)
                or node.func.id not in ALLOWED_FUNCTIONS
                or len(node.args) != 1
                or node.keywords
            ):
                raise ValueError("unsupported symbolic function call")
            self.counts[node.func.id] += 1
            return ALLOWED_FUNCTIONS[node.func.id](self.build(node.args[0]))
        raise ValueError(f"unsupported expression syntax: {type(node).__name__}")


def _ast_depth(node: ast.AST) -> int:
    children = list(ast.iter_child_nodes(node))
    return 1 if not children else 1 + max(_ast_depth(child) for child in children)


def _conditionally_linear(
    expression: sp.Expr,
    parameters: tuple[sp.Symbol, ...],
) -> bool:
    return all(
        sp.diff(expression, first, second) == 0
        for first in parameters
        for second in parameters
    )


def parameterize_expression(
    source: str,
    *,
    variable_names: tuple[str, ...],
) -> ParameterizedExpression:
    parsed = ast.parse(source, mode="eval")
    builder = _ExpressionBuilder(variable_names)
    expression = builder.build(parsed.body)
    parameters = tuple(builder.parameters)
    structure = ExpressionStructure(
        node_count=sum(1 for _ in ast.walk(parsed.body)),
        depth=_ast_depth(parsed.body),
        parameter_count=len(parameters),
        conditionally_linear=_conditionally_linear(expression, parameters),
        add_count=builder.counts["add"],
        subtract_count=builder.counts["subtract"],
        multiply_count=builder.counts["multiply"],
        divide_count=builder.counts["divide"],
        power_count=builder.counts["power"],
        sin_count=builder.counts["sin"],
        cos_count=builder.counts["cos"],
        exp_count=builder.counts["exp"],
        log_count=builder.counts["log"],
    )
    return ParameterizedExpression(
        source=source,
        variable_names=variable_names,
        expression=expression,
        parameters=parameters,
        initial_parameters=np.asarray(builder.initial_values, dtype=np.float64),
        structure=structure,
    )


def _compiled_functions(
    candidate: ParameterizedExpression,
) -> tuple[object, tuple[object, ...]]:
    variables = tuple(sp.Symbol(name) for name in candidate.variable_names)
    arguments = variables + candidate.parameters
    function = sp.lambdify(arguments, candidate.expression, "numpy")
    derivatives = tuple(
        sp.lambdify(arguments, sp.diff(candidate.expression, parameter), "numpy")
        for parameter in candidate.parameters
    )
    return function, derivatives


def evaluate_parameterized(
    candidate: ParameterizedExpression,
    X: np.ndarray,
    parameters: np.ndarray,
) -> np.ndarray | None:
    if parameters.shape != candidate.initial_parameters.shape:
        raise ValueError("parameter vector has the wrong shape")
    function, _ = _compiled_functions(candidate)
    arguments = tuple(X[:, index] for index in range(X.shape[1])) + tuple(parameters)
    with np.errstate(all="ignore"):
        values = np.asarray(function(*arguments), dtype=np.float64)
    if values.ndim == 0:
        values = np.full(X.shape[0], float(values))
    values = np.reshape(values, (X.shape[0],))
    return values if np.all(np.isfinite(values)) else None


def parameterized_jacobian(
    candidate: ParameterizedExpression,
    X: np.ndarray,
    parameters: np.ndarray,
) -> np.ndarray | None:
    if not candidate.parameters:
        return np.empty((X.shape[0], 0), dtype=np.float64)
    _, derivatives = _compiled_functions(candidate)
    arguments = tuple(X[:, index] for index in range(X.shape[1])) + tuple(parameters)
    columns = []
    with np.errstate(all="ignore"):
        for derivative in derivatives:
            values = np.asarray(derivative(*arguments), dtype=np.float64)
            if values.ndim == 0:
                values = np.full(X.shape[0], float(values))
            columns.append(np.reshape(values, (X.shape[0],)))
    jacobian = np.column_stack(columns)
    return jacobian if np.all(np.isfinite(jacobian)) else None


def _mse(prediction: np.ndarray | None, target: np.ndarray) -> float:
    if prediction is None:
        return float("inf")
    return float(np.mean((prediction - target) ** 2))


def expression_one_step_proxy(
    candidate: ParameterizedExpression,
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_select: np.ndarray,
    y_select: np.ndarray,
    *,
    damping: float = 1e-2,
    parameter_bound: float = 20.0,
) -> ExpressionProxyScore:
    initial = candidate.initial_parameters
    raw_score = _mse(evaluate_parameterized(candidate, X_select, initial), y_select)
    if not candidate.parameters:
        return ExpressionProxyScore(raw_score, raw_score, initial.copy(), 0.0, 1.0, 0.0)
    fit_prediction = evaluate_parameterized(candidate, X_fit, initial)
    jacobian = parameterized_jacobian(candidate, X_fit, initial)
    if fit_prediction is None or jacobian is None:
        return ExpressionProxyScore(
            raw_score,
            raw_score,
            initial.copy(),
            float("inf"),
            float("inf"),
            0.0,
        )
    residual = fit_prediction - y_fit
    normal = jacobian.T @ jacobian / len(y_fit)
    gradient = jacobian.T @ residual / len(y_fit)
    system = (
        normal
        + damping * np.diag(np.diag(normal))
        + 1e-8 * np.eye(len(initial))
    )
    try:
        step = -np.linalg.solve(system, gradient)
    except np.linalg.LinAlgError:
        step = -np.linalg.pinv(system) @ gradient
    trial = np.clip(initial + step, -parameter_bound, parameter_bound)
    initial_fit_loss = _mse(fit_prediction, y_fit)
    trial_fit_loss = _mse(evaluate_parameterized(candidate, X_fit, trial), y_fit)
    if trial_fit_loss > initial_fit_loss:
        trial = initial.copy()
    condition = float(np.linalg.cond(system))
    return ExpressionProxyScore(
        raw_score=raw_score,
        proxy_score=_mse(evaluate_parameterized(candidate, X_select, trial), y_select),
        proxy_parameters=trial,
        gradient_norm=float(np.linalg.norm(gradient)),
        condition_number=condition,
        step_norm=float(np.linalg.norm(trial - initial)),
    )


def _candidate_seed(source: str) -> int:
    return int.from_bytes(hashlib.sha256(source.encode()).digest()[:8], "big")


def expression_multistart_refine(
    candidate: ParameterizedExpression,
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_select: np.ndarray,
    y_select: np.ndarray,
    *,
    restarts: int = 4,
    max_nfev: int = 100,
    parameter_bound: float = 20.0,
) -> ExpressionRefinementScore:
    if not candidate.parameters:
        score = _mse(
            evaluate_parameterized(candidate, X_select, candidate.initial_parameters),
            y_select,
        )
        return ExpressionRefinementScore(
            score,
            score,
            candidate.initial_parameters.copy(),
            0.0,
            math.isfinite(score),
        )
    from scipy.optimize import least_squares

    rng = np.random.default_rng(_candidate_seed(candidate.source))
    starts = [np.clip(candidate.initial_parameters, -parameter_bound, parameter_bound)]
    starts.extend(
        rng.uniform(-5.0, 5.0, len(candidate.parameters))
        for _ in range(restarts - 1)
    )
    started = time.perf_counter()
    best_parameters = starts[0]
    best_loss = float("inf")
    for start in starts:
        def residual(parameters: np.ndarray) -> np.ndarray:
            prediction = evaluate_parameterized(candidate, X_fit, parameters)
            if prediction is None:
                return np.full_like(y_fit, 1e12)
            return prediction - y_fit

        def jacobian(parameters: np.ndarray) -> np.ndarray:
            value = parameterized_jacobian(candidate, X_fit, parameters)
            if value is None:
                return np.zeros((len(y_fit), len(parameters)))
            return value

        try:
            result = least_squares(
                residual,
                start,
                jac=jacobian,
                bounds=(-parameter_bound, parameter_bound),
                max_nfev=max_nfev,
                method="trf",
            )
        except ValueError:
            continue
        fit_loss = _mse(
            evaluate_parameterized(candidate, X_fit, result.x),
            y_fit,
        )
        if fit_loss < best_loss:
            best_loss = fit_loss
            best_parameters = result.x
    score = _mse(
        evaluate_parameterized(candidate, X_select, best_parameters),
        y_select,
    )
    return ExpressionRefinementScore(
        score=score,
        fit_loss=best_loss,
        fitted_parameters=np.asarray(best_parameters),
        cost_seconds=time.perf_counter() - started,
        succeeded=math.isfinite(score) and math.isfinite(best_loss),
    )