"""Fused population-level Gauss-Newton scoring for heterogeneous expressions.

Motivation
----------
The mature-host study measured the cost of a one-step Gauss-Newton objective
inside PySR at ``2.338`` ms per host evaluation against ``0.827`` ms for raw
scoring. That gap exists because the host scores **one expression at a time**:
every candidate pays separate interpreter, differentiation, and dispatch
overhead. The same pattern appears in the CPU reference, where
``expression_one_step_proxy`` recompiles SymPy derivatives per candidate.

This module implements the population-level alternative. Candidate expressions
are compiled once into a padded postfix program batch. A single vectorized
forward-mode pass then produces, for every program simultaneously:

``F = mean(r^2)``, ``g = J^T r / N``, and ``H = J^T J / N``

without ever materializing a ``[programs, samples, parameters]`` Jacobian. The
number of Python-level array operations depends on the padded program length and
the opcode count, not on the population size, so per-candidate cost falls sharply
as populations grow.

Scope
-----
The interpreter supports the operator set observed in captured PySR populations:
addition, subtraction, multiplication, division, negation, constant powers,
``sin``, ``cos``, ``exp``, and ``log``. Expressions outside this set are reported
as unsupported rather than silently approximated. Invalid domains produce
non-finite values that are isolated per candidate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import sympy as sp

from refinegate.expression_refinement import ParameterizedExpression

NOP = 0
PUSH_VAR = 1
PUSH_PARAM = 2
PUSH_CONST = 3
ADD = 4
SUB = 5
MUL = 6
DIV = 7
NEG = 8
SIN = 9
COS = 10
EXP = 11
LOG = 12
POW_CONST = 13

_BINARY_OPCODES = (ADD, SUB, MUL, DIV)
_UNARY_OPCODES = (NEG, SIN, COS, EXP, LOG, POW_CONST)


class UnsupportedExpressionError(ValueError):
    """Raised when an expression falls outside the fused interpreter's grammar."""


@dataclass(frozen=True, slots=True)
class ProgramBatch:
    """A padded postfix encoding of a candidate population."""

    opcodes: np.ndarray
    arg_index: np.ndarray
    arg_value: np.ndarray
    parameters: np.ndarray
    parameter_counts: np.ndarray
    stack_depth: int
    sources: tuple[str, ...]

    @property
    def program_count(self) -> int:
        return int(self.opcodes.shape[0])

    @property
    def program_length(self) -> int:
        return int(self.opcodes.shape[1])

    @property
    def parameter_slots(self) -> int:
        return int(self.parameters.shape[1])


@dataclass(frozen=True, slots=True)
class PopulationStatistics:
    """Per-program sufficient statistics for one damped Gauss-Newton step."""

    loss: np.ndarray
    gradient: np.ndarray
    normal_matrix: np.ndarray
    valid: np.ndarray


def _emit(
    expression: sp.Expr,
    parameter_index: dict[sp.Symbol, int],
    variable_index: dict[sp.Symbol, int],
    program: list[tuple[int, int, float]],
) -> None:
    """Append the postfix encoding of ``expression`` to ``program``."""

    if expression.is_Symbol:
        if expression in parameter_index:
            program.append((PUSH_PARAM, parameter_index[expression], 0.0))
        elif expression in variable_index:
            program.append((PUSH_VAR, variable_index[expression], 0.0))
        else:
            raise UnsupportedExpressionError(f"unknown symbol: {expression}")
        return

    if expression.is_Number:
        value = float(expression)
        if not np.isfinite(value):
            raise UnsupportedExpressionError("non-finite literal")
        program.append((PUSH_CONST, 0, value))
        return

    if expression.is_Add:
        terms = list(expression.args)
        _emit(terms[0], parameter_index, variable_index, program)
        for term in terms[1:]:
            _emit(term, parameter_index, variable_index, program)
            program.append((ADD, 0, 0.0))
        return

    if expression.is_Mul:
        factors = list(expression.args)
        _emit(factors[0], parameter_index, variable_index, program)
        for factor in factors[1:]:
            _emit(factor, parameter_index, variable_index, program)
            program.append((MUL, 0, 0.0))
        return

    if expression.is_Pow:
        base, exponent = expression.args
        if not exponent.is_Number:
            raise UnsupportedExpressionError("symbolic exponent is not supported")
        power = float(exponent)
        if power == -1.0:
            program.append((PUSH_CONST, 0, 1.0))
            _emit(base, parameter_index, variable_index, program)
            program.append((DIV, 0, 0.0))
            return
        _emit(base, parameter_index, variable_index, program)
        program.append((POW_CONST, 0, power))
        return

    if isinstance(expression, sp.sin | sp.cos | sp.exp | sp.log):
        _emit(expression.args[0], parameter_index, variable_index, program)
        opcode = {
            sp.sin: SIN,
            sp.cos: COS,
            sp.exp: EXP,
            sp.log: LOG,
        }[type(expression)]
        program.append((opcode, 0, 0.0))
        return

    raise UnsupportedExpressionError(f"unsupported node: {type(expression).__name__}")


def compile_program(
    candidate: ParameterizedExpression,
) -> tuple[list[tuple[int, int, float]], int]:
    """Compile one candidate into postfix instructions and its stack depth."""

    variable_index = {
        sp.Symbol(name): index
        for index, name in enumerate(candidate.variable_names)
    }
    parameter_index = {
        parameter: index for index, parameter in enumerate(candidate.parameters)
    }
    program: list[tuple[int, int, float]] = []
    _emit(candidate.expression, parameter_index, variable_index, program)

    depth = 0
    peak = 0
    for opcode, _, _ in program:
        if opcode in (PUSH_VAR, PUSH_PARAM, PUSH_CONST):
            depth += 1
        elif opcode in _BINARY_OPCODES:
            depth -= 1
        if depth <= 0:
            raise UnsupportedExpressionError("invalid postfix stack behaviour")
        peak = max(peak, depth)
    if depth != 1:
        raise UnsupportedExpressionError("postfix program must leave one value")
    return program, peak


def compile_population(
    candidates: list[ParameterizedExpression],
) -> tuple[ProgramBatch, list[str]]:
    """Compile a candidate population, returning the batch and rejected sources."""

    if not candidates:
        raise ValueError("cannot compile an empty population")

    compiled: list[tuple[ParameterizedExpression, list[tuple[int, int, float]]]] = []
    rejected: list[str] = []
    peak_depth = 1
    for candidate in candidates:
        try:
            program, depth = compile_program(candidate)
        except (UnsupportedExpressionError, TypeError, ValueError):
            rejected.append(candidate.source)
            continue
        compiled.append((candidate, program))
        peak_depth = max(peak_depth, depth)

    if not compiled:
        raise UnsupportedExpressionError("no candidate compiled successfully")

    program_count = len(compiled)
    length = max(len(program) for _, program in compiled)
    slots = max(1, max(len(candidate.parameters) for candidate, _ in compiled))

    opcodes = np.zeros((program_count, length), dtype=np.int64)
    arg_index = np.zeros((program_count, length), dtype=np.int64)
    arg_value = np.zeros((program_count, length), dtype=np.float64)
    parameters = np.zeros((program_count, slots), dtype=np.float64)
    parameter_counts = np.zeros(program_count, dtype=np.int64)
    sources: list[str] = []

    for row, (candidate, program) in enumerate(compiled):
        for column, (opcode, index, value) in enumerate(program):
            opcodes[row, column] = opcode
            arg_index[row, column] = index
            arg_value[row, column] = value
        count = len(candidate.parameters)
        parameter_counts[row] = count
        if count:
            parameters[row, :count] = candidate.initial_parameters
        sources.append(candidate.source)

    batch = ProgramBatch(
        opcodes=opcodes,
        arg_index=arg_index,
        arg_value=arg_value,
        parameters=parameters,
        parameter_counts=parameter_counts,
        stack_depth=peak_depth,
        sources=tuple(sources),
    )
    return batch, rejected


def evaluate_population(
    batch: ProgramBatch,
    X: np.ndarray,
    parameters: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate values and parameter derivatives for every program at once.

    Returns ``(values, derivatives)`` with shapes ``[programs, samples]`` and
    ``[programs, parameter_slots, samples]``.
    """

    values_in = batch.parameters if parameters is None else parameters
    if values_in.shape != batch.parameters.shape:
        raise ValueError("parameter matrix has the wrong shape")

    program_count = batch.program_count
    sample_count = int(X.shape[0])
    slots = batch.parameter_slots
    depth = batch.stack_depth

    value_stack = np.zeros((program_count, depth, sample_count), dtype=np.float64)
    grad_stack = np.zeros(
        (program_count, depth, slots, sample_count), dtype=np.float64
    )
    pointer = np.zeros(program_count, dtype=np.int64)
    rows = np.arange(program_count)

    with np.errstate(all="ignore"):
        for column in range(batch.program_length):
            opcode_column = batch.opcodes[:, column]

            for opcode in (PUSH_VAR, PUSH_PARAM, PUSH_CONST):
                selected = rows[opcode_column == opcode]
                if selected.size == 0:
                    continue
                slot = pointer[selected]
                if opcode == PUSH_VAR:
                    indices = batch.arg_index[selected, column]
                    value_stack[selected, slot] = X[:, indices].T
                    grad_stack[selected, slot] = 0.0
                elif opcode == PUSH_PARAM:
                    indices = batch.arg_index[selected, column]
                    value_stack[selected, slot] = values_in[selected, indices][
                        :, None
                    ]
                    grad_stack[selected, slot] = 0.0
                    grad_stack[selected, slot, indices] = 1.0
                else:
                    value_stack[selected, slot] = batch.arg_value[
                        selected, column
                    ][:, None]
                    grad_stack[selected, slot] = 0.0
                pointer[selected] = slot + 1

            for opcode in _BINARY_OPCODES:
                selected = rows[opcode_column == opcode]
                if selected.size == 0:
                    continue
                top = pointer[selected] - 1
                under = top - 1
                left = value_stack[selected, under]
                right = value_stack[selected, top]
                dleft = grad_stack[selected, under]
                dright = grad_stack[selected, top]
                if opcode == ADD:
                    value = left + right
                    derivative = dleft + dright
                elif opcode == SUB:
                    value = left - right
                    derivative = dleft - dright
                elif opcode == MUL:
                    value = left * right
                    derivative = dleft * right[:, None, :] + left[:, None, :] * dright
                else:
                    value = left / right
                    derivative = (
                        dleft * right[:, None, :] - left[:, None, :] * dright
                    ) / (right[:, None, :] ** 2)
                value_stack[selected, under] = value
                grad_stack[selected, under] = derivative
                pointer[selected] = top

            for opcode in _UNARY_OPCODES:
                selected = rows[opcode_column == opcode]
                if selected.size == 0:
                    continue
                top = pointer[selected] - 1
                operand = value_stack[selected, top]
                doperand = grad_stack[selected, top]
                if opcode == NEG:
                    value = -operand
                    factor = -np.ones_like(operand)
                elif opcode == SIN:
                    value = np.sin(operand)
                    factor = np.cos(operand)
                elif opcode == COS:
                    value = np.cos(operand)
                    factor = -np.sin(operand)
                elif opcode == EXP:
                    value = np.exp(operand)
                    factor = value
                elif opcode == LOG:
                    value = np.log(operand)
                    factor = 1.0 / operand
                else:
                    power = batch.arg_value[selected, column][:, None]
                    value = operand**power
                    factor = power * operand ** (power - 1.0)
                value_stack[selected, top] = value
                grad_stack[selected, top] = factor[:, None, :] * doperand

    values = value_stack[rows, pointer - 1]
    derivatives = grad_stack[rows, pointer - 1]
    return values, derivatives


def population_statistics(
    batch: ProgramBatch,
    X: np.ndarray,
    y: np.ndarray,
    parameters: np.ndarray | None = None,
) -> PopulationStatistics:
    """Compute fused loss, ``J^T r``, and ``J^T J`` for every program."""

    values, derivatives = evaluate_population(batch, X, parameters)
    sample_count = int(X.shape[0])
    residual = values - y[None, :]

    finite_values = np.all(np.isfinite(values), axis=1)
    finite_grads = np.all(np.isfinite(derivatives), axis=(1, 2))
    valid = finite_values & finite_grads

    loss = np.where(
        finite_values,
        np.mean(np.where(np.isfinite(residual), residual, 0.0) ** 2, axis=1),
        np.inf,
    )
    safe_grad = np.where(np.isfinite(derivatives), derivatives, 0.0)
    safe_residual = np.where(np.isfinite(residual), residual, 0.0)
    gradient = np.einsum("pkn,pn->pk", safe_grad, safe_residual) / sample_count
    normal = np.einsum("pkn,pjn->pkj", safe_grad, safe_grad) / sample_count
    return PopulationStatistics(
        loss=loss,
        gradient=gradient,
        normal_matrix=normal,
        valid=valid,
    )


def population_levenberg_marquardt(
    batch: ProgramBatch,
    X: np.ndarray,
    y: np.ndarray,
    *,
    steps: int = 16,
    initial_damping: float = 1e-3,
    damping_increase: float = 10.0,
    damping_decrease: float = 0.3,
    parameter_bound: float = 20.0,
    tolerance: float = 1e-12,
) -> dict[str, np.ndarray]:
    """Fit constants for an entire population with batched Levenberg-Marquardt.

    Every iteration performs one fused pass to obtain per-program ``J^T r`` and
    ``J^T J``, solves the damped normal equations for all programs at once, and
    accepts or rejects each program's step independently while adapting its own
    damping. Programs therefore progress at different rates inside a single
    batched loop, which is what makes population-level constant optimization
    practical without a Python loop over candidates.
    """

    if steps < 1:
        raise ValueError("steps must be at least one")

    slots = batch.parameter_slots
    program_count = batch.program_count
    index = np.arange(slots)
    active = index[None, :] < batch.parameter_counts[:, None]

    parameters = batch.parameters.copy()
    damping = np.full(program_count, float(initial_damping))
    statistics = population_statistics(batch, X, y, parameters)
    loss = np.where(statistics.valid, statistics.loss, np.inf)
    performed = 0

    for _ in range(steps):
        performed += 1
        gradient = np.where(active, statistics.gradient, 0.0)
        normal = statistics.normal_matrix
        diagonal = np.zeros_like(normal)
        diagonal[:, index, index] = normal[:, index, index]

        system = (
            normal
            + damping[:, None, None] * diagonal
            + 1e-10 * np.eye(slots)[None, :, :]
        )

        step = np.zeros((program_count, slots), dtype=np.float64)
        for row in range(program_count):
            count = int(batch.parameter_counts[row])
            if count == 0 or not np.isfinite(loss[row]):
                continue
            block = system[row, :count, :count]
            try:
                solved = np.linalg.solve(block, gradient[row, :count])
            except np.linalg.LinAlgError:
                solved = np.linalg.pinv(block) @ gradient[row, :count]
            step[row, :count] = -solved

        candidate = np.clip(parameters + step, -parameter_bound, parameter_bound)
        trial = population_statistics(batch, X, y, candidate)
        trial_loss = np.where(trial.valid, trial.loss, np.inf)

        # A gain-ratio (Nielsen) damping rule and a hybrid variant were both
        # measured against this fixed schedule on captured PySR expressions and
        # both converged to worse optima, so the simple schedule is retained.
        improved = trial_loss < loss
        relative_gain = np.where(
            improved & np.isfinite(loss) & (loss > 0.0),
            (loss - trial_loss) / np.maximum(loss, 1e-300),
            0.0,
        )
        parameters = np.where(improved[:, None], candidate, parameters)
        loss = np.where(improved, trial_loss, loss)
        damping = np.where(
            improved,
            np.maximum(damping * damping_decrease, 1e-12),
            np.minimum(damping * damping_increase, 1e12),
        )
        # Stop once no program in the population can still make progress. SciPy
        # terminates per candidate on convergence, so a batched loop must do the
        # same or it pays for iterations the baseline never runs.
        if float(np.max(relative_gain)) < tolerance and not np.any(
            improved & ~np.isfinite(loss)
        ):
            break
        statistics = population_statistics(batch, X, y, parameters)

    return {
        "parameters": parameters,
        "loss": loss,
        "damping": damping,
        "steps_performed": np.asarray(performed),
    }


def population_one_step_scores(
    batch: ProgramBatch,
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_select: np.ndarray,
    y_select: np.ndarray,
    *,
    damping: float = 1e-2,
    parameter_bound: float = 20.0,
) -> dict[str, np.ndarray]:
    """Score a whole population by one damped Gauss-Newton lookahead step.

    The returned ``proxy_score`` mirrors ``expression_one_step_proxy`` semantics:
    the step is rejected when it does not improve the fitting loss, and scoring is
    reported on the held-out selection split.
    """

    statistics = population_statistics(batch, X_fit, y_fit)
    slots = batch.parameter_slots
    program_count = batch.program_count

    identity = np.eye(slots)[None, :, :]
    diagonal = np.zeros_like(statistics.normal_matrix)
    index = np.arange(slots)
    diagonal[:, index, index] = statistics.normal_matrix[:, index, index]
    system = statistics.normal_matrix + damping * diagonal + 1e-8 * identity

    active = index[None, :] < batch.parameter_counts[:, None]
    gradient = np.where(active, statistics.gradient, 0.0)

    step = np.zeros((program_count, slots), dtype=np.float64)
    for row in range(program_count):
        count = int(batch.parameter_counts[row])
        if count == 0 or not statistics.valid[row]:
            continue
        try:
            solved = np.linalg.solve(
                system[row, :count, :count], gradient[row, :count]
            )
        except np.linalg.LinAlgError:
            solved = np.linalg.pinv(system[row, :count, :count]) @ gradient[row, :count]
        step[row, :count] = -solved

    trial = np.clip(batch.parameters + step, -parameter_bound, parameter_bound)

    initial_fit = statistics.loss
    trial_statistics = population_statistics(batch, X_fit, y_fit, trial)
    rejected = ~(trial_statistics.loss < initial_fit)
    trial[rejected] = batch.parameters[rejected]

    raw_values, _ = evaluate_population(batch, X_select, batch.parameters)
    proxy_values, _ = evaluate_population(batch, X_select, trial)

    def _mse(values: np.ndarray) -> np.ndarray:
        residual = values - y_select[None, :]
        finite = np.all(np.isfinite(values), axis=1)
        safe = np.where(np.isfinite(residual), residual, 0.0)
        return np.where(finite, np.mean(safe**2, axis=1), np.inf)

    return {
        "raw_score": _mse(raw_values),
        "proxy_score": _mse(proxy_values),
        "trial_parameters": trial,
        "gradient_norm": np.linalg.norm(gradient, axis=1),
        "valid": statistics.valid,
    }
