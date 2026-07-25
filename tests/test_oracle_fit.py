from __future__ import annotations

import pytest

from refinegate.oracle_fit import (
    OracleFitResult,
    build_oracle,
    validate_oracle_coverage,
)


def test_external_oracle_is_applied_uniformly(candidate_factory):
    candidates = [candidate_factory(0), candidate_factory(1)]

    def provider(candidate):
        return {
            "fitted_loss": candidate.raw_loss / 2,
            "fitted_constants": [2.0],
        }

    results = build_oracle(
        candidates,
        provider,
        fitter_id="strong-fit-v1",
        fitter_config_sha256="b" * 64,
    )

    assert [result.status for result in results] == ["succeeded", "succeeded"]
    assert {result.fitter_id for result in results} == {"strong-fit-v1"}
    assert {result.fitter_config_sha256 for result in results} == {"b" * 64}


def test_oracle_provider_failure_is_recorded(candidate_factory):
    candidates = [candidate_factory(0)]

    def provider(candidate):
        raise RuntimeError(candidate.candidate_id)

    result = build_oracle(
        candidates,
        provider,
        fitter_id="strong-fit-v1",
        fitter_config_sha256="b" * 64,
    )[0]

    assert result.status == "failed"
    assert result.fitted_loss is None
    assert "RuntimeError" in result.failure_reason


def test_oracle_coverage_rejects_missing_candidate(candidate_factory):
    candidates = [candidate_factory(0), candidate_factory(1)]
    result = OracleFitResult(
        candidate_id="c00",
        status="succeeded",
        fitted_loss=0.1,
        fitted_constants=(1.0,),
        wall_time_seconds=0.1,
        fitter_id="fit",
        fitter_config_sha256="c" * 64,
    )
    with pytest.raises(ValueError, match="coverage mismatch"):
        validate_oracle_coverage(candidates, [result])
