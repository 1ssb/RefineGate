from __future__ import annotations

import numpy as np
import pytest

from refinegate.expression_refinement import (
    evaluate_parameterized,
    expression_one_step_proxy,
    parameterize_expression,
    parameterized_jacobian,
)
from refinegate.fused_population import (
    UnsupportedExpressionError,
    compile_population,
    evaluate_population,
    population_levenberg_marquardt,
    population_one_step_scores,
    population_statistics,
)

VARIABLES = ("x0",)

SOURCES = (
    "1.5 * x0 + 0.25",
    "0.5 * x0 * x0 - 1.2 * x0 + 0.7",
    "2.0 * sin(1.3 * x0 + 0.4)",
    "0.8 * exp(0.5 * x0)",
    "1.0 / (1.0 + 2.0 * x0 * x0)",
    "0.9 * log(2.0 + x0 * x0)",
)


def make_population(sources=SOURCES):
    return [
        parameterize_expression(source, variable_names=VARIABLES)
        for source in sources
    ]


def make_data(count: int = 64, seed: int = 7):
    generator = np.random.default_rng(seed)
    X = generator.uniform(0.5, 2.5, size=(count, 1))
    y = 0.7 * X[:, 0] ** 2 - 0.3 * X[:, 0] + 0.1
    return X, y


def test_fused_values_match_per_expression_evaluation() -> None:
    candidates = make_population()
    batch, rejected = compile_population(candidates)
    assert rejected == []
    X, _ = make_data()

    values, _ = evaluate_population(batch, X)

    for row, candidate in enumerate(candidates):
        expected = evaluate_parameterized(candidate, X, candidate.initial_parameters)
        assert expected is not None
        np.testing.assert_allclose(values[row], expected, rtol=1e-10, atol=1e-12)


def test_fused_derivatives_match_analytical_jacobian() -> None:
    candidates = make_population()
    batch, _ = compile_population(candidates)
    X, _ = make_data()

    _, derivatives = evaluate_population(batch, X)

    for row, candidate in enumerate(candidates):
        expected = parameterized_jacobian(candidate, X, candidate.initial_parameters)
        assert expected is not None
        count = len(candidate.parameters)
        produced = derivatives[row, :count, :].T
        np.testing.assert_allclose(produced, expected, rtol=1e-9, atol=1e-11)


def test_fused_statistics_match_direct_normal_equations() -> None:
    candidates = make_population()
    batch, _ = compile_population(candidates)
    X, y = make_data()

    statistics = population_statistics(batch, X, y)

    for row, candidate in enumerate(candidates):
        prediction = evaluate_parameterized(candidate, X, candidate.initial_parameters)
        jacobian = parameterized_jacobian(candidate, X, candidate.initial_parameters)
        assert prediction is not None and jacobian is not None
        count = len(candidate.parameters)
        residual = prediction - y
        expected_gradient = jacobian.T @ residual / len(y)
        expected_normal = jacobian.T @ jacobian / len(y)
        np.testing.assert_allclose(
            statistics.gradient[row, :count], expected_gradient, rtol=1e-9, atol=1e-11
        )
        np.testing.assert_allclose(
            statistics.normal_matrix[row, :count, :count],
            expected_normal,
            rtol=1e-9,
            atol=1e-11,
        )
        np.testing.assert_allclose(
            statistics.loss[row], float(np.mean(residual**2)), rtol=1e-10
        )


def test_fused_one_step_scores_match_reference_proxy() -> None:
    candidates = make_population()
    batch, _ = compile_population(candidates)
    X_fit, y_fit = make_data(seed=11)
    X_select, y_select = make_data(seed=12)

    fused = population_one_step_scores(batch, X_fit, y_fit, X_select, y_select)

    for row, candidate in enumerate(candidates):
        reference = expression_one_step_proxy(
            candidate, X_fit, y_fit, X_select, y_select
        )
        np.testing.assert_allclose(
            fused["raw_score"][row], reference.raw_score, rtol=1e-8, atol=1e-12
        )
        np.testing.assert_allclose(
            fused["proxy_score"][row], reference.proxy_score, rtol=1e-6, atol=1e-10
        )


def test_unsupported_expression_is_rejected_not_approximated() -> None:
    supported = parameterize_expression("1.5 * x0", variable_names=VARIABLES)
    unsupported = parameterize_expression("2.0 ** x0", variable_names=VARIABLES)

    batch, rejected = compile_population([supported, unsupported])

    assert batch.program_count == 1
    assert rejected == [unsupported.source]


def test_all_unsupported_population_raises() -> None:
    unsupported = parameterize_expression("2.0 ** x0", variable_names=VARIABLES)
    with pytest.raises(UnsupportedExpressionError):
        compile_population([unsupported])


def test_invalid_domain_is_isolated_per_candidate() -> None:
    candidates = make_population(("1.5 * x0", "0.9 * log(x0 - 5.0)"))
    batch, _ = compile_population(candidates)
    X, y = make_data()

    statistics = population_statistics(batch, X, y)

    assert bool(statistics.valid[0])
    assert not bool(statistics.valid[1])
    assert np.isfinite(statistics.loss[0])
    assert not np.isfinite(statistics.loss[1])


def test_batched_lm_never_increases_loss() -> None:
    candidates = make_population()
    batch, _ = compile_population(candidates)
    X, y = make_data(seed=21)

    initial = population_statistics(batch, X, y)
    fitted = population_levenberg_marquardt(batch, X, y, steps=8)

    finite = np.isfinite(initial.loss)
    assert np.all(fitted["loss"][finite] <= initial.loss[finite] + 1e-12)


def test_batched_lm_recovers_linear_in_parameter_optimum() -> None:
    # y is exactly representable, so a correct LM must drive the loss to zero.
    candidates = make_population(("1.0 * x0 * x0 + 1.0 * x0 + 1.0",))
    batch, _ = compile_population(candidates)
    generator = np.random.default_rng(3)
    X = generator.uniform(-2.0, 2.0, size=(96, 1))
    y = 0.7 * X[:, 0] ** 2 - 0.3 * X[:, 0] + 0.1

    fitted = population_levenberg_marquardt(batch, X, y, steps=40)

    assert fitted["loss"][0] < 1e-16


def test_batched_lm_isolates_invalid_candidates() -> None:
    candidates = make_population(("1.0 * x0 + 1.0", "0.9 * log(x0 - 50.0)"))
    batch, _ = compile_population(candidates)
    X, y = make_data(seed=31)

    fitted = population_levenberg_marquardt(batch, X, y, steps=6)

    assert np.isfinite(fitted["loss"][0])
    assert not np.isfinite(fitted["loss"][1])
