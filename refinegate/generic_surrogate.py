"""Template-agnostic prediction of post-refinement symbolic loss."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from refinegate.expression_refinement import ExpressionStructure


@dataclass(frozen=True, slots=True)
class GenericSurrogateExample:
    candidate_key: str
    task_id: str
    structure: ExpressionStructure
    initial_parameters: tuple[float, ...]
    proxy_parameters: tuple[float, ...]
    raw_score: float
    proxy_score: float
    refined_score: float
    gradient_norm: float = 0.0
    condition_number: float = 1.0
    step_norm: float = 0.0

    def __post_init__(self) -> None:
        if not self.candidate_key.strip() or not self.task_id.strip():
            raise ValueError("candidate_key and task_id must not be empty")
        if not all(
            math.isfinite(value) and value >= 0.0
            for value in (self.raw_score, self.proxy_score, self.refined_score)
        ):
            raise ValueError("generic surrogate scores must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class GenericPostRefinementSurrogate:
    coefficients: np.ndarray
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    ridge: float
    epsilon: float

    def predict_log(self, example: GenericSurrogateExample) -> float:
        features = generic_surrogate_features(example, epsilon=self.epsilon)
        normalized = features.copy()
        normalized[1:] = (
            normalized[1:] - self.feature_mean
        ) / self.feature_scale
        return float(normalized @ self.coefficients)

    def predict_score(self, example: GenericSurrogateExample) -> float:
        prediction = self.predict_log(example)
        maximum = np.finfo(np.float64).max
        if prediction >= math.log(maximum):
            return float(maximum)
        return max(0.0, math.exp(prediction) - self.epsilon)


def _summary(values: tuple[float, ...]) -> tuple[float, float, float]:
    if not values:
        return (0.0, 0.0, 0.0)
    array = np.asarray(values, dtype=np.float64)
    return (
        float(np.mean(array)),
        float(np.std(array)),
        float(np.max(np.abs(array))),
    )


def _bounded_log1p(value: float) -> float:
    if not math.isfinite(value):
        value = 1e12
    return math.log1p(min(max(value, 0.0), 1e12))


def generic_surrogate_features(
    example: GenericSurrogateExample,
    *,
    epsilon: float = 1e-12,
) -> np.ndarray:
    structure = example.structure
    raw = example.raw_score + epsilon
    proxy = example.proxy_score + epsilon
    initial_mean, initial_std, initial_max = _summary(example.initial_parameters)
    proxy_mean, proxy_std, proxy_max = _summary(example.proxy_parameters)
    return np.asarray(
        [
            1.0,
            math.log(raw),
            math.log(proxy),
            math.log(raw / proxy),
            float(structure.node_count),
            float(structure.depth),
            float(structure.parameter_count),
            float(structure.conditionally_linear),
            float(structure.add_count),
            float(structure.subtract_count),
            float(structure.multiply_count),
            float(structure.divide_count),
            float(structure.power_count),
            float(structure.sin_count),
            float(structure.cos_count),
            float(structure.exp_count),
            float(structure.log_count),
            initial_mean,
            initial_std,
            initial_max,
            proxy_mean,
            proxy_std,
            proxy_max,
            _bounded_log1p(example.gradient_norm),
            _bounded_log1p(example.condition_number),
            _bounded_log1p(example.step_norm),
        ],
        dtype=np.float64,
    )


def fit_generic_surrogate(
    examples: list[GenericSurrogateExample] | tuple[GenericSurrogateExample, ...],
    *,
    ridge: float = 10.0,
    epsilon: float = 1e-12,
) -> GenericPostRefinementSurrogate:
    if not examples:
        raise ValueError("generic surrogate fitting requires examples")
    if not math.isfinite(ridge) or ridge <= 0.0:
        raise ValueError("ridge must be finite and positive")
    matrix = np.asarray(
        [generic_surrogate_features(example, epsilon=epsilon) for example in examples]
    )
    target = np.log(
        np.asarray([example.refined_score for example in examples]) + epsilon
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
    return GenericPostRefinementSurrogate(
        coefficients=coefficients,
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        ridge=ridge,
        epsilon=epsilon,
    )