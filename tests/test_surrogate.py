from __future__ import annotations

import math

import pytest

from refinegate.surrogate import (
    MAX_PARAMETER_COUNT,
    MODEL_NAMES,
    SurrogateExample,
    fit_post_refinement_surrogate,
    leave_task_out_residual_scales,
    structural_abstention_uses_proxy,
    surrogate_features,
)


def example(task: str, index: int, *, model_name: str = "affine") -> SurrogateExample:
    proxy = 0.1 + 0.05 * index
    return SurrogateExample(
        candidate_key=f"{task}-{index}",
        task_id=task,
        model_name=model_name,
        initial_parameters=(0.2, -0.1),
        proxy_parameters=(0.3, -0.05),
        raw_score=proxy * 2.0,
        proxy_score=proxy,
        refined_score=proxy * 0.25,
    )


def test_feature_contract_is_fixed_and_finite() -> None:
    features = surrogate_features(example("task", 1))

    assert len(features) == 5 + len(MODEL_NAMES) + 2 * MAX_PARAMETER_COUNT
    assert all(math.isfinite(value) for value in features)


def test_ridge_surrogate_learns_simple_post_refinement_mapping() -> None:
    examples = [example("task-a", index) for index in range(10)]
    model = fit_post_refinement_surrogate(examples)

    prediction = model.predict_score(example("new-task", 4))

    assert prediction == pytest.approx(example("new-task", 4).refined_score, rel=0.05)


def test_residual_surrogate_is_anchored_to_proxy_when_correction_is_shrunk() -> None:
    examples = [example("task-a", index) for index in range(10)]
    model = fit_post_refinement_surrogate(
        examples,
        ridge=1e12,
        target_mode="residual",
    )
    held_out = example("new-task", 4)

    prediction = model.predict_score(held_out)

    assert prediction == pytest.approx(held_out.proxy_score, rel=1e-6)


def test_leave_task_out_scales_cover_every_model() -> None:
    examples = []
    for task in ("task-a", "task-b"):
        for index, model_name in enumerate(MODEL_NAMES):
            parameters = (0.2,) * (1 if model_name == "constant" else 2)
            examples.append(
                SurrogateExample(
                    candidate_key=f"{task}-{model_name}",
                    task_id=task,
                    model_name=model_name,
                    initial_parameters=parameters,
                    proxy_parameters=parameters,
                    raw_score=1.0 + index,
                    proxy_score=0.5 + index,
                    refined_score=0.25 + index,
                )
            )

    scales = leave_task_out_residual_scales(examples)

    assert set(scales) == set(MODEL_NAMES)
    assert all(value >= 0.25 for value in scales.values())


def test_structural_abstention_uses_visible_best_proxy_model() -> None:
    affine = example("task", 1, model_name="affine")
    sinusoid = example("task", 2, model_name="sinusoid")

    assert structural_abstention_uses_proxy(
        {affine.candidate_key: affine, sinusoid.candidate_key: sinusoid}
    )
    assert not structural_abstention_uses_proxy(
        {sinusoid.candidate_key: sinusoid}
    )