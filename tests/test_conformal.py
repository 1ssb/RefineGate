from __future__ import annotations

import math

import pytest

from refinegate.conformal import (
    CalibrationPair,
    fit_eventwise_log_calibrator,
)


def pair(key: str, proxy: float, refined: float) -> CalibrationPair:
    return CalibrationPair(key, proxy, refined)


def test_eventwise_quantile_uses_maximum_residual_per_event() -> None:
    events = [
        (pair(f"a-{index}", 1.0, math.exp(radius)),)
        for index, radius in enumerate((0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9))
    ]

    calibrator = fit_eventwise_log_calibrator(events, alpha=0.2)

    assert calibrator.log_radius == pytest.approx(0.8)


def test_estimate_contains_scores_within_calibrated_log_radius() -> None:
    events = [
        (pair(f"c-{index}", 2.0, 2.0 * math.exp(0.2)),)
        for index in range(9)
    ]
    calibrator = fit_eventwise_log_calibrator(events, alpha=0.2)

    estimate = calibrator.estimate("test", 3.0)

    assert estimate.lower == pytest.approx(3.0 * math.exp(-0.2))
    assert estimate.upper == pytest.approx(3.0 * math.exp(0.2))


def test_too_few_events_for_requested_alpha_fails_closed() -> None:
    events = [(pair(f"c-{index}", 1.0, 1.0),) for index in range(4)]

    with pytest.raises(ValueError, match="insufficient calibration events"):
        fit_eventwise_log_calibrator(events, alpha=0.1)


def test_calibration_event_rejects_duplicate_candidates() -> None:
    with pytest.raises(ValueError, match="duplicate candidates"):
        fit_eventwise_log_calibrator(
            [(pair("same", 1.0, 1.0), pair("same", 2.0, 2.0))] * 9,
            alpha=0.2,
        )