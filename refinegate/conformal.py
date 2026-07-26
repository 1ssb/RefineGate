"""Event-wise conformal intervals for decision-aware candidate selection."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from refinegate.decision_aware import ProxyEstimate


@dataclass(frozen=True, slots=True)
class CalibrationPair:
    candidate_key: str
    proxy_score: float
    refined_score: float

    def __post_init__(self) -> None:
        if not self.candidate_key.strip():
            raise ValueError("candidate_key must not be empty")
        if not all(
            math.isfinite(value) and value >= 0.0
            for value in (self.proxy_score, self.refined_score)
        ):
            raise ValueError("calibration scores must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class EventwiseLogCalibrator:
    """Simultaneous split-conformal intervals on a log-loss scale.

    Each calibration score is the largest candidate residual in one native
    selection event. Under exchangeability of events, the resulting interval
    covers every candidate in a future event with probability at least
    ``1 - alpha``.
    """

    alpha: float
    log_radius: float
    calibration_event_count: int
    epsilon: float = 1e-12

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if not math.isfinite(self.log_radius) or self.log_radius < 0.0:
            raise ValueError("log_radius must be finite and non-negative")
        if self.calibration_event_count < 1:
            raise ValueError("calibration_event_count must be positive")
        if not math.isfinite(self.epsilon) or self.epsilon <= 0.0:
            raise ValueError("epsilon must be finite and positive")

    def estimate(self, candidate_key: str, proxy_score: float) -> ProxyEstimate:
        if not math.isfinite(proxy_score) or proxy_score < 0.0:
            raise ValueError("proxy_score must be finite and non-negative")
        log_point = math.log(proxy_score + self.epsilon)
        lower = max(0.0, math.exp(log_point - self.log_radius) - self.epsilon)
        upper = math.exp(log_point + self.log_radius) - self.epsilon
        return ProxyEstimate(
            candidate_key=candidate_key,
            point=proxy_score,
            lower=lower,
            upper=upper,
        )

    def estimates(
        self, proxy_scores: Mapping[str, float]
    ) -> dict[str, ProxyEstimate]:
        return {
            key: self.estimate(key, score)
            for key, score in sorted(proxy_scores.items())
        }


def fit_eventwise_log_calibrator(
    events: Sequence[Sequence[CalibrationPair]],
    *,
    alpha: float,
    epsilon: float = 1e-12,
) -> EventwiseLogCalibrator:
    """Fit a finite-sample event-level split-conformal radius."""

    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be finite and positive")
    if not events:
        raise ValueError("at least one calibration event is required")

    event_scores: list[float] = []
    for event in events:
        if not event:
            raise ValueError("calibration events must not be empty")
        keys = [pair.candidate_key for pair in event]
        if len(set(keys)) != len(keys):
            raise ValueError("a calibration event contains duplicate candidates")
        event_scores.append(
            max(
                abs(
                    math.log(pair.refined_score + epsilon)
                    - math.log(pair.proxy_score + epsilon)
                )
                for pair in event
            )
        )

    ordered = sorted(event_scores)
    rank = math.ceil((len(ordered) + 1) * (1.0 - alpha))
    if rank > len(ordered):
        raise ValueError(
            "insufficient calibration events for a finite conformal radius at "
            f"alpha={alpha}; need at least {math.ceil(1.0 / alpha) - 1}"
        )
    return EventwiseLogCalibrator(
        alpha=alpha,
        log_radius=ordered[rank - 1],
        calibration_event_count=len(ordered),
        epsilon=epsilon,
    )