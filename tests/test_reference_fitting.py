from __future__ import annotations

import numpy as np

from refinegate.reference_fitting import (
    MODEL_DEFINITIONS,
    ReferenceCandidate,
    draw_parameters,
    evaluate_model,
    make_reference_task,
    model_jacobian,
    multistart_refine,
    one_step_proxy,
)


def test_analytical_jacobians_match_central_finite_differences() -> None:
    rng = np.random.default_rng(20260726)
    x = np.linspace(0.2, 1.8, 17)
    step = 1e-6
    for definition in MODEL_DEFINITIONS:
        parameters = draw_parameters(definition.name, rng)
        analytical = model_jacobian(definition.name, x, parameters)
        numerical = np.empty_like(analytical)
        for index in range(definition.parameter_count):
            plus = parameters.copy()
            minus = parameters.copy()
            plus[index] += step
            minus[index] -= step
            numerical[:, index] = (
                evaluate_model(definition.name, x, plus)
                - evaluate_model(definition.name, x, minus)
            ) / (2.0 * step)
        np.testing.assert_allclose(analytical, numerical, rtol=2e-5, atol=2e-6)


def test_proxy_and_multistart_refinement_improve_poor_initialization() -> None:
    task = make_reference_task("quadratic", seed=7)
    candidate = ReferenceCandidate(
        candidate_key="quadratic-poor-start",
        model_name="quadratic",
        initial_parameters=np.asarray((-2.5, 2.5, -2.5)),
    )

    proxy = one_step_proxy(task, candidate)
    refined = multistart_refine(task, candidate, restarts=2, max_nfev=50)

    assert proxy.proxy_score < proxy.raw_score
    assert refined.score <= proxy.proxy_score + 1e-12


def test_reference_generation_is_deterministic() -> None:
    first = make_reference_task("eml", seed=11)
    second = make_reference_task("eml", seed=11)

    np.testing.assert_array_equal(first.x_fit, second.x_fit)
    np.testing.assert_array_equal(first.y_fit, second.y_fit)
    np.testing.assert_array_equal(first.true_parameters, second.true_parameters)