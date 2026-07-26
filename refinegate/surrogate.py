"""Leakage-safe surrogate for post-refinement candidate quality."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from refinegate.decision_study import CandidateEvidence, TaskEvidence
from refinegate.reference_fitting import MODEL_DEFINITIONS

MODEL_NAMES = tuple(definition.name for definition in MODEL_DEFINITIONS)
MODEL_INDEX = {name: index for index, name in enumerate(MODEL_NAMES)}
LOW_ORDER_LINEAR_MODELS = frozenset({"affine", "quadratic"})
MAX_PARAMETER_COUNT = max(
    definition.parameter_count for definition in MODEL_DEFINITIONS
)


@dataclass(frozen=True, slots=True)
class SurrogateExample:
    candidate_key: str
    task_id: str
    model_name: str
    initial_parameters: tuple[float, ...]
    proxy_parameters: tuple[float, ...]
    raw_score: float
    proxy_score: float
    refined_score: float

    def __post_init__(self) -> None:
        if self.model_name not in MODEL_INDEX:
            raise ValueError(f"unknown model_name: {self.model_name}")
        if not self.candidate_key.strip() or not self.task_id.strip():
            raise ValueError("candidate_key and task_id must not be empty")
        if not all(
            math.isfinite(value) and value >= 0.0
            for value in (self.raw_score, self.proxy_score, self.refined_score)
        ):
            raise ValueError("surrogate scores must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class PostRefinementSurrogate:
    coefficients: np.ndarray
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    ridge: float
    epsilon: float
    target_mode: str = "absolute"

    def __post_init__(self) -> None:
        if self.target_mode not in {"absolute", "residual"}:
            raise ValueError("target_mode must be 'absolute' or 'residual'")

    def predict_log(self, example: SurrogateExample) -> float:
        features = surrogate_features(example, epsilon=self.epsilon)
        normalized = features.copy()
        normalized[1:] = (
            normalized[1:] - self.feature_mean
        ) / self.feature_scale
        prediction = float(normalized @ self.coefficients)
        if self.target_mode == "residual":
            prediction += math.log(example.proxy_score + self.epsilon)
        return prediction

    def predict_score(self, example: SurrogateExample) -> float:
        return max(0.0, math.exp(self.predict_log(example)) - self.epsilon)


def example_from_evidence(
    task_id: str, evidence: CandidateEvidence
) -> SurrogateExample:
    return SurrogateExample(
        candidate_key=evidence.candidate.candidate_key,
        task_id=task_id,
        model_name=evidence.candidate.model_name,
        initial_parameters=tuple(
            float(value) for value in evidence.candidate.initial_parameters
        ),
        proxy_parameters=tuple(
            float(value) for value in evidence.proxy.proxy_parameters
        ),
        raw_score=evidence.proxy.raw_score,
        proxy_score=evidence.proxy.proxy_score,
        refined_score=evidence.refined.score,
    )


def examples_from_tasks(
    tasks: tuple[TaskEvidence, ...] | list[TaskEvidence],
) -> tuple[SurrogateExample, ...]:
    return tuple(
        example_from_evidence(task.task.task_id, evidence)
        for task in tasks
        for evidence in task.candidates
    )


def structural_abstention_uses_proxy(
    examples: dict[str, SurrogateExample],
) -> bool:
    """Trust one-step scoring when its best candidate is low-order linear."""

    if not examples:
        raise ValueError("structural abstention requires candidate examples")
    best = min(
        examples.values(),
        key=lambda example: (example.proxy_score, example.candidate_key),
    )
    return best.model_name in LOW_ORDER_LINEAR_MODELS


def _padded(values: tuple[float, ...]) -> list[float]:
    return list(values) + [0.0] * (MAX_PARAMETER_COUNT - len(values))


def surrogate_features(
    example: SurrogateExample,
    *,
    epsilon: float = 1e-12,
) -> np.ndarray:
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be finite and positive")
    raw = example.raw_score + epsilon
    proxy = example.proxy_score + epsilon
    features = [
        1.0,
        math.log(raw),
        math.log(proxy),
        math.log(raw / proxy),
        float(len(example.initial_parameters)),
    ]
    features.extend(
        float(index == MODEL_INDEX[example.model_name])
        for index in range(len(MODEL_NAMES))
    )
    features.extend(_padded(example.initial_parameters))
    features.extend(_padded(example.proxy_parameters))
    return np.asarray(features, dtype=np.float64)


def fit_post_refinement_surrogate(
    examples: tuple[SurrogateExample, ...] | list[SurrogateExample],
    *,
    ridge: float = 1e-2,
    epsilon: float = 1e-12,
    target_mode: str = "absolute",
) -> PostRefinementSurrogate:
    if not examples:
        raise ValueError("surrogate fitting requires examples")
    if not math.isfinite(ridge) or ridge <= 0.0:
        raise ValueError("ridge must be finite and positive")
    if target_mode not in {"absolute", "residual"}:
        raise ValueError("target_mode must be 'absolute' or 'residual'")
    matrix = np.asarray(
        [surrogate_features(example, epsilon=epsilon) for example in examples]
    )
    target = np.log(
        np.asarray([example.refined_score for example in examples]) + epsilon
    )
    if target_mode == "residual":
        target -= np.log(
            np.asarray([example.proxy_score for example in examples]) + epsilon
        )
    feature_mean = matrix[:, 1:].mean(axis=0)
    feature_scale = matrix[:, 1:].std(axis=0)
    feature_scale[feature_scale < 1e-8] = 1.0
    normalized = matrix.copy()
    normalized[:, 1:] = (
        normalized[:, 1:] - feature_mean
    ) / feature_scale
    coefficients = np.linalg.solve(
        normalized.T @ normalized + ridge * np.eye(normalized.shape[1]),
        normalized.T @ target,
    )
    return PostRefinementSurrogate(
        coefficients=coefficients,
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        ridge=ridge,
        epsilon=epsilon,
        target_mode=target_mode,
    )


def leave_task_out_residual_scales(
    examples: tuple[SurrogateExample, ...] | list[SurrogateExample],
    *,
    ridge: float = 1e-2,
    quantile: float = 0.8,
    minimum_scale: float = 0.25,
    epsilon: float = 1e-12,
    target_mode: str = "absolute",
) -> dict[str, float]:
    """Estimate model-specific uncertainty without in-task target leakage."""

    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be in (0, 1)")
    if not math.isfinite(minimum_scale) or minimum_scale <= 0.0:
        raise ValueError("minimum_scale must be finite and positive")
    task_ids = sorted({example.task_id for example in examples})
    if len(task_ids) < 2:
        raise ValueError("leave-task-out scales require at least two tasks")
    residuals: dict[str, list[float]] = {name: [] for name in MODEL_NAMES}
    for task_id in task_ids:
        training = [example for example in examples if example.task_id != task_id]
        held_out = [example for example in examples if example.task_id == task_id]
        model = fit_post_refinement_surrogate(
            training,
            ridge=ridge,
            epsilon=epsilon,
            target_mode=target_mode,
        )
        for example in held_out:
            residuals[example.model_name].append(
                abs(
                    math.log(example.refined_score + epsilon)
                    - model.predict_log(example)
                )
            )
    result = {}
    for model_name, values in residuals.items():
        if not values:
            raise ValueError(f"no cross-fitted residuals for {model_name}")
        result[model_name] = max(
            float(np.quantile(values, quantile, method="higher")),
            minimum_scale,
        )
    return result