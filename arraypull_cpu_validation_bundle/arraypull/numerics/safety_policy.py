"""Predeclared thresholds and outcomes for numerical containment."""

from __future__ import annotations

import dataclasses
import enum
import math


class SafetyDecision(str, enum.Enum):
    """The only permitted precision-routing decisions."""

    SAFE_FP32 = "SAFE_FP32"
    PROMOTE_TO_FP64 = "PROMOTE_TO_FP64"
    REJECT_WITH_REASON = "REJECT_WITH_REASON"


class SafetyReason(str, enum.Enum):
    """Machine-readable reasons emitted by the deterministic detector."""

    NONFINITE_INPUT = "nonfinite_input"
    NONFINITE_STATISTICS = "nonfinite_statistics"
    DOMAIN_VIOLATION = "domain_violation"
    OVERFLOW = "overflow"
    EXTREME_DYNAMIC_RANGE = "extreme_dynamic_range"
    SMALL_DIVISOR = "small_divisor"
    DANGEROUS_LOG_ARGUMENT = "dangerous_log_argument"
    EXPONENTIAL_OVERFLOW_RISK = "exponential_overflow_risk"
    ILL_CONDITIONED_NORMAL_MATRIX = "ill_conditioned_normal_matrix"
    RANK_DEFICIENT_NORMAL_MATRIX = "rank_deficient_normal_matrix"
    NON_PSD_NORMAL_MATRIX = "non_psd_normal_matrix"
    LARGE_VALUE_CANCELLATION = "large_value_cancellation"
    LARGE_DERIVATIVE_CANCELLATION = "large_derivative_cancellation"
    PARAMETER_PERTURBATION_SENSITIVITY = "parameter_perturbation_sensitivity"
    LINEAR_SOLVE_FAILED = "linear_solve_failed"
    FP64_FALLBACK_FAILED = "fp64_fallback_failed"


@dataclasses.dataclass(frozen=True)
class SafetyPolicy:
    """Numerical thresholds used before a score can enter a ranking.

    Defaults are deliberately conservative for FP32 scientific scoring.  They
    are fixed values rather than data-dependent quantiles so the same
    candidate receives the same decision regardless of its population peers.
    """

    dynamic_range_limit: float = 1.0e12
    minimum_absolute_divisor: float = 1.0e-7
    minimum_relative_divisor: float = 1.0e-7
    minimum_log_argument: float = 1.0e-7
    # J^T J squares exponential derivatives, so its practical FP32 boundary
    # is roughly half log(max_float32), not the forward exp boundary.
    maximum_fp32_exp_argument: float = 40.0
    normal_condition_limit: float = 1.0e7
    rank_relative_tolerance: float = 1.0e-6
    normal_psd_relative_tolerance: float = 2.0e-5
    value_cancellation_limit: float = 1.0e5
    derivative_cancellation_limit: float = 1.0e5
    perturbation_relative_step: float = 1.0e-4
    perturbation_sensitivity_limit: float = 1.0e5
    signal_floor: float = 1.0e-30

    def __post_init__(self) -> None:
        positive = {
            "dynamic_range_limit": self.dynamic_range_limit,
            "minimum_absolute_divisor": self.minimum_absolute_divisor,
            "minimum_relative_divisor": self.minimum_relative_divisor,
            "minimum_log_argument": self.minimum_log_argument,
            "normal_condition_limit": self.normal_condition_limit,
            "rank_relative_tolerance": self.rank_relative_tolerance,
            "normal_psd_relative_tolerance": self.normal_psd_relative_tolerance,
            "value_cancellation_limit": self.value_cancellation_limit,
            "derivative_cancellation_limit": self.derivative_cancellation_limit,
            "perturbation_relative_step": self.perturbation_relative_step,
            "perturbation_sensitivity_limit": self.perturbation_sensitivity_limit,
            "signal_floor": self.signal_floor,
        }
        for name, value in positive.items():
            if not math.isfinite(float(value)) or float(value) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(float(self.maximum_fp32_exp_argument)):
            raise ValueError("maximum_fp32_exp_argument must be finite")
        if self.maximum_fp32_exp_argument <= 0:
            raise ValueError("maximum_fp32_exp_argument must be positive")
        if self.minimum_relative_divisor >= 1:
            raise ValueError("minimum_relative_divisor must be smaller than one")
        if self.rank_relative_tolerance >= 1:
            raise ValueError("rank_relative_tolerance must be smaller than one")
        if self.normal_psd_relative_tolerance >= 1:
            raise ValueError("normal_psd_relative_tolerance must be smaller than one")
        if self.perturbation_relative_step >= 1:
            raise ValueError("perturbation_relative_step must be smaller than one")
