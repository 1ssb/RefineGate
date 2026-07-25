"""Independent symbolic and high-precision exact-recovery audits.

The routines in this module are deliberately separate from search fitness.
They may inspect the known target after a run, but their evidence must never be
fed back into candidate selection.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Mapping, Sequence
from typing import Any

from arraypull.expression.native_ir import NativeExpressionIR, Opcode


class RecoveryEvaluationError(ValueError):
    """Raised when strict recovery evaluation encounters invalid data or math."""


@dataclasses.dataclass(frozen=True)
class SymbolicEquivalenceResult:
    """Evidence for parameterized symbolic equivalence.

    ``parameter_mapping`` maps active candidate parameter-slot indices to
    active target parameter-slot indices. Inactive declared slots are ignored.
    A successful mapping is one-to-one and covers every active slot in both
    expressions.
    """

    equivalent: bool
    candidate_expression: str
    target_expression: str
    mapped_candidate_expression: str | None
    simplified_difference: str | None
    parameter_mapping: Mapping[int, int]
    parameter_name_mapping: Mapping[str, str]
    active_candidate_parameters: tuple[int, ...]
    active_target_parameters: tuple[int, ...]
    permutations_tested: int
    reason: str | None


@dataclasses.dataclass(frozen=True)
class RecoveryAuditResult:
    """Complete evidence for a conservative fitted-candidate recovery decision.

    ``exact_recovery`` is true only when SymPy proves parameterized symbolic
    equivalence and strict high-precision evaluation passes the configured
    combined absolute/relative tolerance on every held-out and extrapolation
    input. Invalid domains and nonfinite values raise
    :class:`RecoveryEvaluationError` instead of being converted into a pass or
    silently discarded.
    """

    exact_recovery: bool
    symbolic_evidence: SymbolicEquivalenceResult
    parameter_mapping: Mapping[int, int]
    heldout_samples: int
    extrapolation_samples: int
    heldout_max_absolute_error: float
    heldout_max_relative_error: float
    extrapolation_max_absolute_error: float
    extrapolation_max_relative_error: float
    heldout_within_tolerance: bool
    extrapolation_within_tolerance: bool
    absolute_tolerance: float
    relative_tolerance: float
    relative_error_floor: float
    precision_digits: int


def _active_parameters(ir: NativeExpressionIR) -> tuple[int, ...]:
    return tuple(
        sorted(
            {
                int(node.index)
                for node in ir.nodes
                if node.opcode == Opcode.PARAMETER
            }
        )
    )


def _sympy_expression(
    ir: NativeExpressionIR,
    *,
    variables: Sequence[Any],
    parameters: Sequence[Any],
):
    import sympy as sp

    expressions: list[Any] = []
    for node in ir.nodes:
        if node.opcode == Opcode.VARIABLE:
            value = variables[node.index]
        elif node.opcode == Opcode.PARAMETER:
            value = parameters[node.index]
        elif node.opcode == Opcode.CONSTANT:
            # Rationalizing the shortest round-trip decimal makes algebraic
            # identities independent of SymPy's float simplification policy.
            value = sp.Rational(str(float(node.value)))
        elif node.opcode == Opcode.NEG:
            value = -expressions[node.lhs]
        elif node.opcode == Opcode.SQUARE:
            value = expressions[node.lhs] ** 2
        elif node.opcode == Opcode.EXP:
            value = sp.exp(expressions[node.lhs])
        elif node.opcode == Opcode.LOG:
            value = sp.log(expressions[node.lhs])
        elif node.opcode == Opcode.SIN:
            value = sp.sin(expressions[node.lhs])
        elif node.opcode == Opcode.COS:
            value = sp.cos(expressions[node.lhs])
        elif node.opcode == Opcode.ADD:
            value = expressions[node.lhs] + expressions[node.rhs]
        elif node.opcode == Opcode.SUB:
            value = expressions[node.lhs] - expressions[node.rhs]
        elif node.opcode == Opcode.MUL:
            value = expressions[node.lhs] * expressions[node.rhs]
        elif node.opcode == Opcode.DIV:
            value = expressions[node.lhs] / expressions[node.rhs]
        else:  # pragma: no cover - NativeExpressionIR validates opcodes.
            raise AssertionError(node.opcode)
        expressions.append(value)
    return expressions[ir.root]


def parameterized_symbolic_equivalence(
    candidate: NativeExpressionIR,
    target: NativeExpressionIR,
) -> SymbolicEquivalenceResult:
    """Prove equivalence modulo a permutation of active parameter slots.

    Variables are matched by their ordered IR slot, not by display name.
    Parameter names are likewise cosmetic; all one-to-one mappings between the
    active candidate and target slots are tried. The result is conservative:
    equivalence is reported only when ``sympy.simplify(candidate - target)``
    reduces exactly to zero for one mapping.
    """

    if not isinstance(candidate, NativeExpressionIR):
        raise TypeError("candidate must be a NativeExpressionIR")
    if not isinstance(target, NativeExpressionIR):
        raise TypeError("target must be a NativeExpressionIR")

    import sympy as sp

    variable_count = max(candidate.variable_count, target.variable_count)
    variable_symbols = tuple(
        sp.Dummy(f"arraypull_x{index}") for index in range(variable_count)
    )
    candidate_symbols = tuple(
        sp.Dummy(f"candidate_p{index}")
        for index in range(candidate.parameter_count)
    )
    target_symbols = tuple(
        sp.Dummy(f"target_p{index}") for index in range(target.parameter_count)
    )
    candidate_expression = _sympy_expression(
        candidate,
        variables=variable_symbols[: candidate.variable_count],
        parameters=candidate_symbols,
    )
    target_expression = _sympy_expression(
        target,
        variables=variable_symbols[: target.variable_count],
        parameters=target_symbols,
    )
    active_candidate = _active_parameters(candidate)
    active_target = _active_parameters(target)

    common = {
        "candidate_expression": str(candidate_expression),
        "target_expression": str(target_expression),
        "active_candidate_parameters": active_candidate,
        "active_target_parameters": active_target,
    }
    if candidate.variable_count != target.variable_count:
        return SymbolicEquivalenceResult(
            equivalent=False,
            mapped_candidate_expression=None,
            simplified_difference=None,
            parameter_mapping={},
            parameter_name_mapping={},
            permutations_tested=0,
            reason="variable_count_mismatch",
            **common,
        )
    if len(active_candidate) != len(active_target):
        return SymbolicEquivalenceResult(
            equivalent=False,
            mapped_candidate_expression=None,
            simplified_difference=None,
            parameter_mapping={},
            parameter_name_mapping={},
            permutations_tested=0,
            reason="active_parameter_count_mismatch",
            **common,
        )

    first_mapped: str | None = None
    first_difference: str | None = None
    tested = 0
    for permutation in itertools.permutations(
        active_target, len(active_candidate)
    ):
        tested += 1
        mapping = dict(zip(active_candidate, permutation, strict=True))
        substitutions = {
            candidate_symbols[candidate_index]: target_symbols[target_index]
            for candidate_index, target_index in mapping.items()
        }
        mapped_expression = candidate_expression.xreplace(substitutions)
        difference = sp.simplify(mapped_expression - target_expression)
        if first_mapped is None:
            first_mapped = str(mapped_expression)
            first_difference = str(difference)
        if difference == 0:
            name_mapping = {
                candidate.parameter_names[candidate_index]:
                target.parameter_names[target_index]
                for candidate_index, target_index in mapping.items()
            }
            return SymbolicEquivalenceResult(
                equivalent=True,
                mapped_candidate_expression=str(mapped_expression),
                simplified_difference="0",
                parameter_mapping=mapping,
                parameter_name_mapping=name_mapping,
                permutations_tested=tested,
                reason=None,
                **common,
            )

    return SymbolicEquivalenceResult(
        equivalent=False,
        mapped_candidate_expression=first_mapped,
        simplified_difference=first_difference,
        parameter_mapping={},
        parameter_name_mapping={},
        permutations_tested=tested,
        reason="sympy_did_not_reduce_difference_to_zero",
        **common,
    )


def _plain_values(values: Any) -> Any:
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "tolist"):
        return values.tolist()
    return values


def _mp_number(value: Any, *, context: str, mp):
    if isinstance(value, complex):
        raise RecoveryEvaluationError(f"{context} must be real, got {value!r}")
    try:
        result = mp.mpf(str(value))
    except (TypeError, ValueError) as exc:
        raise RecoveryEvaluationError(
            f"{context} is not a real number: {value!r}"
        ) from exc
    if not mp.isfinite(result):
        raise RecoveryEvaluationError(
            f"{context} is nonfinite: {value!r}"
        )
    return result


def _parameter_vector(
    values: Any,
    *,
    count: int,
    label: str,
    mp,
) -> tuple[Any, ...]:
    plain = _plain_values(values)
    if not isinstance(plain, (list, tuple)):
        try:
            plain = list(plain)
        except TypeError as exc:
            raise ValueError(f"{label} must be a one-dimensional sequence") from exc
    if any(isinstance(value, (list, tuple)) for value in plain):
        raise ValueError(f"{label} must be a one-dimensional sequence")
    if len(plain) != count:
        raise ValueError(
            f"{label} must contain {count} values, got {len(plain)}"
        )
    return tuple(
        _mp_number(value, context=f"{label}[{index}]", mp=mp)
        for index, value in enumerate(plain)
    )


def _input_rows(
    values: Any,
    *,
    columns: int,
    label: str,
    mp,
) -> tuple[tuple[Any, ...], ...]:
    plain = _plain_values(values)
    if not isinstance(plain, (list, tuple)):
        try:
            plain = list(plain)
        except TypeError as exc:
            raise ValueError(f"{label} must be a two-dimensional sequence") from exc
    if not plain:
        raise ValueError(f"{label} must contain at least one input row")
    rows: list[tuple[Any, ...]] = []
    for row_index, row in enumerate(plain):
        if not isinstance(row, (list, tuple)):
            raise ValueError(f"{label} must be a two-dimensional sequence")
        if len(row) != columns:
            raise ValueError(
                f"{label} row {row_index} must contain {columns} values, "
                f"got {len(row)}"
            )
        rows.append(
            tuple(
                _mp_number(
                    value,
                    context=f"{label}[{row_index}, {column_index}]",
                    mp=mp,
                )
                for column_index, value in enumerate(row)
            )
        )
    return tuple(rows)


def _evaluate_ir(
    ir: NativeExpressionIR,
    row: Sequence[Any],
    parameters: Sequence[Any],
    *,
    context: str,
    mp,
):
    values: list[Any] = []
    for node_index, node in enumerate(ir.nodes):
        try:
            if node.opcode == Opcode.VARIABLE:
                value = row[node.index]
            elif node.opcode == Opcode.PARAMETER:
                value = parameters[node.index]
            elif node.opcode == Opcode.CONSTANT:
                value = mp.mpf(str(float(node.value)))
            elif node.opcode == Opcode.NEG:
                value = -values[node.lhs]
            elif node.opcode == Opcode.SQUARE:
                value = values[node.lhs] ** 2
            elif node.opcode == Opcode.EXP:
                value = mp.exp(values[node.lhs])
            elif node.opcode == Opcode.LOG:
                source = values[node.lhs]
                if source <= 0:
                    raise RecoveryEvaluationError(
                        f"{context} node {node_index} has a strict log domain "
                        f"violation ({source})"
                    )
                value = mp.log(source)
            elif node.opcode == Opcode.SIN:
                value = mp.sin(values[node.lhs])
            elif node.opcode == Opcode.COS:
                value = mp.cos(values[node.lhs])
            elif node.opcode == Opcode.ADD:
                value = values[node.lhs] + values[node.rhs]
            elif node.opcode == Opcode.SUB:
                value = values[node.lhs] - values[node.rhs]
            elif node.opcode == Opcode.MUL:
                value = values[node.lhs] * values[node.rhs]
            elif node.opcode == Opcode.DIV:
                denominator = values[node.rhs]
                if denominator == 0:
                    raise RecoveryEvaluationError(
                        f"{context} node {node_index} has a strict division-by-zero "
                        "domain violation"
                    )
                value = values[node.lhs] / denominator
            else:  # pragma: no cover - NativeExpressionIR validates opcodes.
                raise AssertionError(node.opcode)
        except RecoveryEvaluationError:
            raise
        except (ArithmeticError, ValueError) as exc:
            raise RecoveryEvaluationError(
                f"{context} node {node_index} ({node.opcode.value}) failed: {exc}"
            ) from exc
        if not mp.isfinite(value):
            raise RecoveryEvaluationError(
                f"{context} node {node_index} ({node.opcode.value}) produced "
                f"a nonfinite value: {value}"
            )
        values.append(value)
    return values[ir.root]


def _error_metrics(
    *,
    candidate: NativeExpressionIR,
    target: NativeExpressionIR,
    candidate_parameters: Sequence[Any],
    target_parameters: Sequence[Any],
    rows: Sequence[Sequence[Any]],
    label: str,
    absolute_tolerance,
    relative_tolerance,
    relative_error_floor,
    mp,
) -> tuple[float, float, bool]:
    absolute_errors: list[Any] = []
    relative_errors: list[Any] = []
    within_tolerance = True
    for row_index, row in enumerate(rows):
        candidate_value = _evaluate_ir(
            candidate,
            row,
            candidate_parameters,
            context=f"{label} candidate row {row_index}",
            mp=mp,
        )
        target_value = _evaluate_ir(
            target,
            row,
            target_parameters,
            context=f"{label} target row {row_index}",
            mp=mp,
        )
        absolute_error = abs(candidate_value - target_value)
        relative_error = absolute_error / max(
            abs(target_value), relative_error_floor
        )
        allowed_error = absolute_tolerance + relative_tolerance * abs(
            target_value
        )
        absolute_errors.append(absolute_error)
        relative_errors.append(relative_error)
        within_tolerance = within_tolerance and absolute_error <= allowed_error
    return (
        float(max(absolute_errors)),
        float(max(relative_errors)),
        bool(within_tolerance),
    )


def verify_exact_recovery(
    candidate: NativeExpressionIR,
    target: NativeExpressionIR,
    *,
    candidate_parameters: Any,
    target_parameters: Any,
    heldout_inputs: Any,
    extrapolation_inputs: Any,
    absolute_tolerance: float,
    relative_tolerance: float,
    precision_digits: int = 80,
    relative_error_floor: float = 1e-30,
) -> RecoveryAuditResult:
    """Audit a fitted candidate using symbolic and independent numeric checks.

    Numerical acceptance uses the standard combined criterion
    ``abs(candidate - target) <= atol + rtol * abs(target)`` at every supplied
    point. The reported relative error uses ``relative_error_floor`` only to
    make values near a zero target finite and interpretable.
    """

    if candidate.variable_count != target.variable_count:
        raise ValueError(
            "candidate and target must have the same number of input slots"
        )
    if int(precision_digits) < 30:
        raise ValueError("precision_digits must be at least 30")

    import mpmath as mp

    with mp.workdps(int(precision_digits)):
        atol = _mp_number(
            absolute_tolerance, context="absolute_tolerance", mp=mp
        )
        rtol = _mp_number(
            relative_tolerance, context="relative_tolerance", mp=mp
        )
        relative_floor = _mp_number(
            relative_error_floor, context="relative_error_floor", mp=mp
        )
        if atol < 0:
            raise ValueError("absolute_tolerance must be nonnegative")
        if rtol < 0:
            raise ValueError("relative_tolerance must be nonnegative")
        if relative_floor <= 0:
            raise ValueError("relative_error_floor must be positive")

        candidate_values = _parameter_vector(
            candidate_parameters,
            count=candidate.parameter_count,
            label="candidate_parameters",
            mp=mp,
        )
        target_values = _parameter_vector(
            target_parameters,
            count=target.parameter_count,
            label="target_parameters",
            mp=mp,
        )
        heldout_rows = _input_rows(
            heldout_inputs,
            columns=candidate.variable_count,
            label="heldout_inputs",
            mp=mp,
        )
        extrapolation_rows = _input_rows(
            extrapolation_inputs,
            columns=candidate.variable_count,
            label="extrapolation_inputs",
            mp=mp,
        )
        heldout_absolute, heldout_relative, heldout_passed = _error_metrics(
            candidate=candidate,
            target=target,
            candidate_parameters=candidate_values,
            target_parameters=target_values,
            rows=heldout_rows,
            label="heldout",
            absolute_tolerance=atol,
            relative_tolerance=rtol,
            relative_error_floor=relative_floor,
            mp=mp,
        )
        (
            extrapolation_absolute,
            extrapolation_relative,
            extrapolation_passed,
        ) = _error_metrics(
            candidate=candidate,
            target=target,
            candidate_parameters=candidate_values,
            target_parameters=target_values,
            rows=extrapolation_rows,
            label="extrapolation",
            absolute_tolerance=atol,
            relative_tolerance=rtol,
            relative_error_floor=relative_floor,
            mp=mp,
        )

    symbolic = parameterized_symbolic_equivalence(candidate, target)
    exact_recovery = bool(
        symbolic.equivalent and heldout_passed and extrapolation_passed
    )
    return RecoveryAuditResult(
        exact_recovery=exact_recovery,
        symbolic_evidence=symbolic,
        parameter_mapping=dict(symbolic.parameter_mapping),
        heldout_samples=len(heldout_rows),
        extrapolation_samples=len(extrapolation_rows),
        heldout_max_absolute_error=heldout_absolute,
        heldout_max_relative_error=heldout_relative,
        extrapolation_max_absolute_error=extrapolation_absolute,
        extrapolation_max_relative_error=extrapolation_relative,
        heldout_within_tolerance=heldout_passed,
        extrapolation_within_tolerance=extrapolation_passed,
        absolute_tolerance=float(absolute_tolerance),
        relative_tolerance=float(relative_tolerance),
        relative_error_floor=float(relative_error_floor),
        precision_digits=int(precision_digits),
    )
