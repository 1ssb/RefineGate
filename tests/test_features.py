from __future__ import annotations

import pytest

from refinegate.features import ProbeObservation, validate_probe_observations


def test_result_bearing_probe_requires_fp64():
    with pytest.raises(ValueError, match="FP64"):
        ProbeObservation(
            candidate_id="candidate",
            probe_id="probe",
            probe_config_sha256="e" * 64,
            precision_bits=32,
            lookahead_loss=0.1,
            predicted_reduction=0.1,
            actual_reduction=0.1,
            gain_ratio=1.0,
            gradient_norm=1.0,
            condition_number=2.0,
            domain_valid=True,
            numerical_uncertainty=0.0,
            wall_time_seconds=0.01,
        )


def test_probe_table_requires_one_configuration():
    first = ProbeObservation(
        candidate_id="a",
        probe_id="probe",
        probe_config_sha256="e" * 64,
        precision_bits=64,
        lookahead_loss=0.1,
        predicted_reduction=0.1,
        actual_reduction=0.1,
        gain_ratio=1.0,
        gradient_norm=1.0,
        condition_number=2.0,
        domain_valid=True,
        numerical_uncertainty=0.0,
        wall_time_seconds=0.01,
    )
    second = ProbeObservation(
        candidate_id="b",
        probe_id="other",
        probe_config_sha256="f" * 64,
        precision_bits=64,
        lookahead_loss=0.2,
        predicted_reduction=0.0,
        actual_reduction=0.0,
        gain_ratio=0.0,
        gradient_norm=0.0,
        condition_number=1.0,
        domain_valid=True,
        numerical_uncertainty=0.0,
        wall_time_seconds=0.01,
    )

    with pytest.raises(ValueError, match="one FP64 probe"):
        validate_probe_observations({"a": first, "b": second})
