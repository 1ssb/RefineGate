from __future__ import annotations

import numpy as np
import pytest

from refinegate.expression_refinement import (
    evaluate_parameterized,
    expression_multistart_refine,
    expression_one_step_proxy,
    parameterize_expression,
    parameterized_jacobian,
)


def test_parameterizer_preserves_constant_occurrences_and_structure() -> None:
    candidate = parameterize_expression(
        "(1.7 * x0) + (1.7 / (x0 + 2.0))",
        variable_names=("x0",),
    )

    assert candidate.structure.parameter_count == 3
    assert candidate.structure.multiply_count == 1
    assert candidate.structure.divide_count == 1
    assert candidate.initial_parameters.tolist() == [1.7, 1.7, 2.0]


def test_parameterized_jacobian_matches_finite_differences() -> None:
    candidate = parameterize_expression(
        "1.2 * sin(0.7 * x0) + -0.2",
        variable_names=("x0",),
    )
    X = np.linspace(-1.0, 1.0, 31)[:, None]
    parameters = candidate.initial_parameters
    analytical = parameterized_jacobian(candidate, X, parameters)
    assert analytical is not None
    numerical = np.empty_like(analytical)
    step = 1e-6
    for index in range(len(parameters)):
        plus = parameters.copy()
        minus = parameters.copy()
        plus[index] += step
        minus[index] -= step
        plus_value = evaluate_parameterized(candidate, X, plus)
        minus_value = evaluate_parameterized(candidate, X, minus)
        assert plus_value is not None and minus_value is not None
        numerical[:, index] = (plus_value - minus_value) / (2.0 * step)
    np.testing.assert_allclose(analytical, numerical, rtol=2e-5, atol=2e-6)


def test_proxy_and_multistart_refinement_improve_captured_form() -> None:
    candidate = parameterize_expression(
        "(0.2 * x0) + 2.5",
        variable_names=("x0",),
    )
    x_fit = np.linspace(-2.0, 2.0, 64)
    x_select = np.linspace(-2.0, 2.0, 67)
    X_fit = x_fit[:, None]
    X_select = x_select[:, None]
    y_fit = 1.7 * x_fit - 0.4
    y_select = 1.7 * x_select - 0.4

    proxy = expression_one_step_proxy(
        candidate,
        X_fit,
        y_fit,
        X_select,
        y_select,
    )
    refined = expression_multistart_refine(
        candidate,
        X_fit,
        y_fit,
        X_select,
        y_select,
        restarts=2,
    )

    assert proxy.proxy_score < proxy.raw_score
    assert refined.succeeded
    assert refined.score <= proxy.proxy_score + 1e-10


def test_parameterizer_rejects_arbitrary_python_calls() -> None:
    with pytest.raises(ValueError, match="unsupported symbolic function"):
        parameterize_expression("__import__('os')", variable_names=("x0",))