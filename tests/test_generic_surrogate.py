from __future__ import annotations

import numpy as np
import pytest

from refinegate.expression_refinement import parameterize_expression
from refinegate.generic_surrogate import (
    GenericPostRefinementSurrogate,
    GenericSurrogateExample,
    fit_generic_surrogate,
    generic_surrogate_features,
)


def example(task_id: str, index: int) -> GenericSurrogateExample:
    proxy = 0.2 + index * 0.05
    candidate = parameterize_expression(
        f"({1.0 + index * 0.1} * x0) + 0.5",
        variable_names=("x0",),
    )
    return GenericSurrogateExample(
        candidate_key=f"{task_id}-{index}",
        task_id=task_id,
        structure=candidate.structure,
        initial_parameters=tuple(candidate.initial_parameters),
        proxy_parameters=tuple(candidate.initial_parameters + 0.1),
        raw_score=proxy * 2.0,
        proxy_score=proxy,
        refined_score=proxy * 0.5,
        gradient_norm=1.0,
        condition_number=10.0,
        step_norm=0.2,
    )


def test_generic_features_ignore_template_identity() -> None:
    first = generic_surrogate_features(example("a", 1))
    second_example = example("b", 1)
    second = generic_surrogate_features(second_example)

    np.testing.assert_array_equal(first, second)
    assert len(first) == 26


def test_generic_surrogate_learns_post_refinement_scale() -> None:
    examples = [example("training", index) for index in range(12)]
    model = fit_generic_surrogate(examples, ridge=0.01)
    held_out = example("test", 5)

    assert model.predict_score(held_out) == pytest.approx(
        held_out.refined_score,
        rel=0.08,
    )


def test_generic_surrogate_saturates_extreme_extrapolation() -> None:
    features = generic_surrogate_features(example("test", 1))
    model = GenericPostRefinementSurrogate(
        coefficients=np.asarray([1e6] + [0.0] * (len(features) - 1)),
        feature_mean=np.zeros(len(features) - 1),
        feature_scale=np.ones(len(features) - 1),
        ridge=1.0,
        epsilon=1e-12,
    )

    prediction = model.predict_score(example("test", 1))

    assert np.isfinite(prediction)
    assert prediction == np.finfo(np.float64).max