"""Deterministic CPU reference models for decision-aware research studies."""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class ModelDefinition:
    name: str
    lower: tuple[float, ...]
    upper: tuple[float, ...]

    @property
    def parameter_count(self) -> int:
        return len(self.lower)


MODEL_DEFINITIONS = (
    ModelDefinition("constant", (-3.0,), (3.0,)),
    ModelDefinition("affine", (-3.0, -3.0), (3.0, 3.0)),
    ModelDefinition("quadratic", (-3.0, -3.0, -3.0), (3.0, 3.0, 3.0)),
    ModelDefinition("cubic", (-3.0,) * 4, (3.0,) * 4),
    ModelDefinition("exponential", (-3.0, -2.0, -3.0), (3.0, 2.0, 3.0)),
    ModelDefinition("exp_linear", (-3.0, -2.0, -3.0, -3.0), (3.0, 2.0, 3.0, 3.0)),
    ModelDefinition("rational", (-3.0, 0.05, -3.0), (3.0, 4.0, 3.0)),
    ModelDefinition("saturation", (-3.0, 0.05, -3.0), (3.0, 4.0, 3.0)),
    ModelDefinition("sinusoid", (-3.0, 0.2, -math.pi, -3.0), (3.0, 5.0, math.pi, 3.0)),
    ModelDefinition(
        "sin_linear",
        (-3.0, 0.2, -math.pi, -3.0, -3.0),
        (3.0, 5.0, math.pi, 3.0, 3.0),
    ),
    ModelDefinition("gaussian", (-3.0, 0.05, 0.1, -3.0), (3.0, 4.0, 2.5, 3.0)),
    ModelDefinition("logarithmic", (-3.0, 0.05, -3.0), (3.0, 3.0, 3.0)),
    ModelDefinition("log_linear", (-3.0, 0.05, -3.0, -3.0), (3.0, 3.0, 3.0, 3.0)),
    ModelDefinition("eml", (-2.0, -2.0, 0.05, 0.2), (2.0, 2.0, 2.0, 3.0)),
)

MODEL_BY_NAME = {definition.name: definition for definition in MODEL_DEFINITIONS}


@dataclass(frozen=True, slots=True)
class ReferenceTask:
    task_id: str
    family: str
    x_fit: np.ndarray
    y_fit: np.ndarray
    x_select: np.ndarray
    y_select: np.ndarray
    true_parameters: np.ndarray


@dataclass(frozen=True, slots=True)
class ReferenceCandidate:
    candidate_key: str
    model_name: str
    initial_parameters: np.ndarray


@dataclass(frozen=True, slots=True)
class ProxyScore:
    candidate_key: str
    raw_score: float
    proxy_score: float
    proxy_parameters: np.ndarray


@dataclass(frozen=True, slots=True)
class HighFidelityScore:
    candidate_key: str
    score: float
    fitted_parameters: np.ndarray
    fit_loss: float
    cost_seconds: float


def _checked_parameters(model_name: str, parameters: np.ndarray) -> np.ndarray:
    try:
        definition = MODEL_BY_NAME[model_name]
    except KeyError as error:
        raise ValueError(f"unknown model: {model_name}") from error
    array = np.asarray(parameters, dtype=np.float64)
    if array.shape != (definition.parameter_count,):
        raise ValueError(
            f"{model_name} expects {definition.parameter_count} parameters"
        )
    return array


def evaluate_model(
    model_name: str, x: np.ndarray, parameters: np.ndarray
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    p = _checked_parameters(model_name, parameters)
    if model_name == "constant":
        return np.full_like(x, p[0])
    if model_name == "affine":
        return p[0] * x + p[1]
    if model_name == "quadratic":
        return p[0] * x**2 + p[1] * x + p[2]
    if model_name == "cubic":
        return p[0] * x**3 + p[1] * x**2 + p[2] * x + p[3]
    if model_name in {"exponential", "exp_linear"}:
        exponential = np.exp(np.clip(p[1] * x, -20.0, 20.0))
        value = p[0] * exponential
        if model_name == "exponential":
            return value + p[2]
        return value + p[2] * x + p[3]
    if model_name == "rational":
        return p[0] / (1.0 + p[1] * x**2) + p[2]
    if model_name == "saturation":
        return p[0] * x / (p[1] + x) + p[2]
    if model_name in {"sinusoid", "sin_linear"}:
        phase = p[1] * x + p[2]
        value = p[0] * np.sin(phase)
        if model_name == "sinusoid":
            return value + p[3]
        return value + p[3] * x + p[4]
    if model_name == "gaussian":
        centered = x - p[2]
        return p[0] * np.exp(-p[1] * centered**2) + p[3]
    if model_name in {"logarithmic", "log_linear"}:
        value = p[0] * np.log(x + p[1])
        if model_name == "logarithmic":
            return value + p[2]
        return value + p[2] * x + p[3]
    if model_name == "eml":
        left = np.exp(np.clip(p[0] * x + p[1], -20.0, 20.0))
        return left - np.log(p[2] * x + p[3])
    raise AssertionError(f"unhandled model: {model_name}")


def model_jacobian(
    model_name: str, x: np.ndarray, parameters: np.ndarray
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    p = _checked_parameters(model_name, parameters)
    ones = np.ones_like(x)
    if model_name == "constant":
        return ones[:, None]
    if model_name == "affine":
        return np.column_stack((x, ones))
    if model_name == "quadratic":
        return np.column_stack((x**2, x, ones))
    if model_name == "cubic":
        return np.column_stack((x**3, x**2, x, ones))
    if model_name in {"exponential", "exp_linear"}:
        exponential = np.exp(np.clip(p[1] * x, -20.0, 20.0))
        columns = [exponential, p[0] * x * exponential]
        columns.extend((ones,) if model_name == "exponential" else (x, ones))
        return np.column_stack(columns)
    if model_name == "rational":
        denominator = 1.0 + p[1] * x**2
        return np.column_stack(
            (1.0 / denominator, -p[0] * x**2 / denominator**2, ones)
        )
    if model_name == "saturation":
        denominator = p[1] + x
        return np.column_stack(
            (x / denominator, -p[0] * x / denominator**2, ones)
        )
    if model_name in {"sinusoid", "sin_linear"}:
        phase = p[1] * x + p[2]
        cosine = np.cos(phase)
        columns = [np.sin(phase), p[0] * x * cosine, p[0] * cosine]
        columns.extend((ones,) if model_name == "sinusoid" else (x, ones))
        return np.column_stack(columns)
    if model_name == "gaussian":
        centered = x - p[2]
        exponential = np.exp(-p[1] * centered**2)
        return np.column_stack(
            (
                exponential,
                -p[0] * centered**2 * exponential,
                2.0 * p[0] * p[1] * centered * exponential,
                ones,
            )
        )
    if model_name in {"logarithmic", "log_linear"}:
        shifted = x + p[1]
        columns = [np.log(shifted), p[0] / shifted]
        columns.extend((ones,) if model_name == "logarithmic" else (x, ones))
        return np.column_stack(columns)
    if model_name == "eml":
        left = np.exp(np.clip(p[0] * x + p[1], -20.0, 20.0))
        right = p[2] * x + p[3]
        return np.column_stack((x * left, left, -x / right, -1.0 / right))
    raise AssertionError(f"unhandled model: {model_name}")


def mean_squared_error(prediction: np.ndarray, target: np.ndarray) -> float:
    residual = np.asarray(prediction) - np.asarray(target)
    return float(np.mean(residual**2))


def draw_parameters(model_name: str, rng: np.random.Generator) -> np.ndarray:
    definition = MODEL_BY_NAME[model_name]
    lower = np.asarray(definition.lower)
    upper = np.asarray(definition.upper)
    return rng.uniform(lower, upper)


def reference_model_source(
    model_name: str,
    parameters: np.ndarray,
    *,
    variable_name: str = "x0",
) -> str:
    """Render one reference candidate as a parser-safe expression string."""

    p = _checked_parameters(model_name, parameters)
    values = [repr(float(value)) for value in p]
    x = variable_name
    if model_name == "constant":
        return values[0]
    if model_name == "affine":
        return f"({values[0]} * {x}) + {values[1]}"
    if model_name == "quadratic":
        return f"({values[0]} * {x}**2) + ({values[1]} * {x}) + {values[2]}"
    if model_name == "cubic":
        return (
            f"({values[0]} * {x}**3) + ({values[1]} * {x}**2) + "
            f"({values[2]} * {x}) + {values[3]}"
        )
    if model_name == "exponential":
        return f"({values[0]} * exp({values[1]} * {x})) + {values[2]}"
    if model_name == "exp_linear":
        return (
            f"({values[0]} * exp({values[1]} * {x})) + "
            f"({values[2]} * {x}) + {values[3]}"
        )
    if model_name == "rational":
        return f"({values[0]} / (1 + {values[1]} * {x}**2)) + {values[2]}"
    if model_name == "saturation":
        return f"({values[0]} * {x} / ({values[1]} + {x})) + {values[2]}"
    if model_name == "sinusoid":
        return (
            f"({values[0]} * sin({values[1]} * {x} + {values[2]})) + "
            f"{values[3]}"
        )
    if model_name == "sin_linear":
        return (
            f"({values[0]} * sin({values[1]} * {x} + {values[2]})) + "
            f"({values[3]} * {x}) + {values[4]}"
        )
    if model_name == "gaussian":
        return (
            f"({values[0]} * exp(-{values[1]} * ({x} - {values[2]})**2)) + "
            f"{values[3]}"
        )
    if model_name == "logarithmic":
        return f"({values[0]} * log({x} + {values[1]})) + {values[2]}"
    if model_name == "log_linear":
        return (
            f"({values[0]} * log({x} + {values[1]})) + "
            f"({values[2]} * {x}) + {values[3]}"
        )
    if model_name == "eml":
        return (
            f"exp({values[0]} * {x} + {values[1]}) - "
            f"log({values[2]} * {x} + {values[3]})"
        )
    raise AssertionError(f"unhandled model: {model_name}")


def make_reference_task(
    family: str,
    *,
    seed: int,
    fit_samples: int = 96,
    selection_samples: int = 96,
    noise_fraction: float = 0.0,
) -> ReferenceTask:
    if family not in MODEL_BY_NAME or family == "constant":
        raise ValueError(f"unsupported target family: {family}")
    if fit_samples < 8 or selection_samples < 8:
        raise ValueError("reference tasks require at least eight samples per split")
    if not 0.0 <= noise_fraction <= 0.25:
        raise ValueError("noise_fraction must be in [0, 0.25]")
    rng = np.random.default_rng(seed)
    parameters = draw_parameters(family, rng)
    x_fit = np.sort(rng.uniform(0.15, 2.0, fit_samples))
    x_select = np.sort(rng.uniform(0.15, 2.0, selection_samples))
    clean_fit = evaluate_model(family, x_fit, parameters)
    scale = max(float(np.std(clean_fit)), 1e-6)
    y_fit = clean_fit + rng.normal(0.0, noise_fraction * scale, fit_samples)
    y_select = evaluate_model(family, x_select, parameters)
    return ReferenceTask(
        task_id=f"{family}-{seed}",
        family=family,
        x_fit=x_fit,
        y_fit=y_fit,
        x_select=x_select,
        y_select=y_select,
        true_parameters=parameters,
    )


def make_candidate_population(
    task: ReferenceTask,
    *,
    population_size: int,
    seed: int,
) -> tuple[ReferenceCandidate, ...]:
    if population_size < len(MODEL_DEFINITIONS):
        raise ValueError(
            f"population_size must be at least {len(MODEL_DEFINITIONS)}"
        )
    rng = np.random.default_rng(seed)
    names = [definition.name for definition in MODEL_DEFINITIONS]
    while len(names) < population_size:
        names.append(MODEL_DEFINITIONS[int(rng.integers(len(MODEL_DEFINITIONS)))].name)
    rng.shuffle(names)
    return tuple(
        ReferenceCandidate(
            candidate_key=f"{task.task_id}:candidate-{index:04d}",
            model_name=name,
            initial_parameters=draw_parameters(name, rng),
        )
        for index, name in enumerate(names[:population_size])
    )


def one_step_proxy(
    task: ReferenceTask,
    candidate: ReferenceCandidate,
    *,
    damping: float = 1e-2,
) -> ProxyScore:
    if not math.isfinite(damping) or damping <= 0.0:
        raise ValueError("damping must be finite and positive")
    initial = candidate.initial_parameters
    fit_prediction = evaluate_model(candidate.model_name, task.x_fit, initial)
    residual = fit_prediction - task.y_fit
    jacobian = model_jacobian(candidate.model_name, task.x_fit, initial)
    normal = jacobian.T @ jacobian / len(task.x_fit)
    gradient = jacobian.T @ residual / len(task.x_fit)
    diagonal = np.diag(np.diag(normal))
    system = normal + damping * diagonal + 1e-8 * np.eye(len(initial))
    try:
        step = -np.linalg.solve(system, gradient)
    except np.linalg.LinAlgError:
        step = -np.linalg.pinv(system) @ gradient
    definition = MODEL_BY_NAME[candidate.model_name]
    trial = np.clip(
        initial + step,
        np.asarray(definition.lower),
        np.asarray(definition.upper),
    )
    if mean_squared_error(
        evaluate_model(candidate.model_name, task.x_fit, trial), task.y_fit
    ) > mean_squared_error(fit_prediction, task.y_fit):
        trial = initial.copy()
    return ProxyScore(
        candidate_key=candidate.candidate_key,
        raw_score=mean_squared_error(
            evaluate_model(candidate.model_name, task.x_select, initial),
            task.y_select,
        ),
        proxy_score=mean_squared_error(
            evaluate_model(candidate.model_name, task.x_select, trial),
            task.y_select,
        ),
        proxy_parameters=trial,
    )


def _candidate_seed(candidate_key: str) -> int:
    digest = hashlib.sha256(candidate_key.encode()).digest()
    return int.from_bytes(digest[:8], "big")


def multistart_refine(
    task: ReferenceTask,
    candidate: ReferenceCandidate,
    *,
    restarts: int = 4,
    max_nfev: int = 100,
) -> HighFidelityScore:
    """Fit one candidate with bounded analytical-Jacobian least squares."""

    if restarts < 1 or max_nfev < 1:
        raise ValueError("restarts and max_nfev must be positive")
    from scipy.optimize import least_squares

    definition = MODEL_BY_NAME[candidate.model_name]
    lower = np.asarray(definition.lower)
    upper = np.asarray(definition.upper)
    rng = np.random.default_rng(_candidate_seed(candidate.candidate_key))
    starts = [np.clip(candidate.initial_parameters, lower, upper)]
    starts.extend(rng.uniform(lower, upper) for _ in range(restarts - 1))

    started = time.perf_counter()
    best_parameters = starts[0]
    best_fit_loss = float("inf")
    for start in starts:
        result = least_squares(
            lambda parameters: evaluate_model(
                candidate.model_name, task.x_fit, parameters
            )
            - task.y_fit,
            start,
            jac=lambda parameters: model_jacobian(
                candidate.model_name, task.x_fit, parameters
            ),
            bounds=(lower, upper),
            max_nfev=max_nfev,
            method="trf",
        )
        fit_loss = mean_squared_error(
            evaluate_model(candidate.model_name, task.x_fit, result.x),
            task.y_fit,
        )
        if fit_loss < best_fit_loss:
            best_fit_loss = fit_loss
            best_parameters = result.x
    cost_seconds = time.perf_counter() - started
    return HighFidelityScore(
        candidate_key=candidate.candidate_key,
        score=mean_squared_error(
            evaluate_model(candidate.model_name, task.x_select, best_parameters),
            task.y_select,
        ),
        fitted_parameters=np.asarray(best_parameters),
        fit_loss=best_fit_loss,
        cost_seconds=cost_seconds,
    )