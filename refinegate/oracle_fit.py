"""Uniform high-budget reference fitting through an external provider.

RefineGate allocates an expensive fitter; it does not implement one. The
provider boundary below makes the oracle identity and configuration auditable
and records failures instead of silently dropping difficult candidates.
"""

from __future__ import annotations

import importlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from refinegate.trajectory import (
    CandidateRecord,
    _atomic_write_text,
    sha256_file,
)


class OracleProvider(Protocol):
    def __call__(self, candidate: CandidateRecord) -> object: ...


@dataclass(frozen=True, slots=True)
class OracleFitResult:
    candidate_id: str
    status: str
    fitted_loss: float | None
    fitted_constants: tuple[float, ...]
    wall_time_seconds: float
    fitter_id: str
    fitter_config_sha256: str
    failure_reason: str | None = None
    metadata: Mapping[str, object] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        if not self.candidate_id.strip():
            raise ValueError("candidate_id must not be empty")
        if self.status not in {"succeeded", "failed"}:
            raise ValueError("oracle status must be 'succeeded' or 'failed'")
        if not self.fitter_id.strip():
            raise ValueError("fitter_id must not be empty")
        if len(self.fitter_config_sha256) != 64:
            raise ValueError("fitter_config_sha256 must be a SHA-256 hex digest")
        try:
            int(self.fitter_config_sha256, 16)
        except ValueError as error:
            raise ValueError(
                "fitter_config_sha256 must be a SHA-256 hex digest"
            ) from error
        if not math.isfinite(self.wall_time_seconds) or self.wall_time_seconds < 0:
            raise ValueError("wall_time_seconds must be finite and non-negative")
        if self.status == "succeeded":
            if self.fitted_loss is None or not math.isfinite(self.fitted_loss):
                raise ValueError("successful oracle fits require a finite loss")
            if self.failure_reason is not None:
                raise ValueError("successful oracle fits cannot have a failure reason")
        else:
            if self.fitted_loss is not None:
                raise ValueError("failed oracle fits cannot report a fitted loss")
            if not self.failure_reason:
                raise ValueError("failed oracle fits require a reason")
        if any(not math.isfinite(value) for value in self.fitted_constants):
            raise ValueError("fitted_constants must be finite")
        try:
            json.dumps(self.metadata, allow_nan=False, sort_keys=True)
        except (TypeError, ValueError) as error:
            raise ValueError("metadata must be strict-JSON serializable") from error

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "status": self.status,
            "fitted_loss": self.fitted_loss,
            "fitted_constants": list(self.fitted_constants),
            "wall_time_seconds": self.wall_time_seconds,
            "fitter_id": self.fitter_id,
            "fitter_config_sha256": self.fitter_config_sha256,
            "failure_reason": self.failure_reason,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> OracleFitResult:
        constants = raw.get("fitted_constants", ())
        metadata = raw.get("metadata", {})
        if isinstance(constants, str | bytes) or not isinstance(constants, Sequence):
            raise ValueError("fitted_constants must be a sequence")
        if not isinstance(metadata, Mapping):
            raise ValueError("metadata must be a mapping")
        loss = raw.get("fitted_loss")
        return cls(
            candidate_id=str(raw.get("candidate_id", "")),
            status=str(raw.get("status", "")),
            fitted_loss=None if loss is None else float(loss),
            fitted_constants=tuple(float(value) for value in constants),
            wall_time_seconds=float(raw.get("wall_time_seconds", 0.0)),
            fitter_id=str(raw.get("fitter_id", "")),
            fitter_config_sha256=str(raw.get("fitter_config_sha256", "")),
            failure_reason=(
                None
                if raw.get("failure_reason") is None
                else str(raw.get("failure_reason"))
            ),
            metadata=dict(metadata),
        )


def load_provider(specification: str) -> OracleProvider:
    """Load a ``module:function`` oracle provider."""

    module_name, separator, attribute_name = specification.partition(":")
    if not separator or not module_name or not attribute_name:
        raise ValueError("provider must use module:function syntax")
    provider = getattr(importlib.import_module(module_name), attribute_name)
    if not callable(provider):
        raise TypeError(f"provider is not callable: {specification}")
    return provider


def _coerce_provider_result(
    candidate: CandidateRecord,
    raw: object,
    *,
    fitter_id: str,
    fitter_config_sha256: str,
    elapsed: float,
) -> OracleFitResult:
    if isinstance(raw, OracleFitResult):
        if raw.candidate_id != candidate.candidate_id:
            raise ValueError("provider returned a result for another candidate")
        if raw.fitter_id != fitter_id:
            raise ValueError("provider returned an unexpected fitter_id")
        if raw.fitter_config_sha256 != fitter_config_sha256:
            raise ValueError("provider returned an unexpected fitter config hash")
        return raw
    if not isinstance(raw, Mapping):
        raise TypeError("provider must return OracleFitResult or a mapping")
    status = str(raw.get("status", "succeeded"))
    constants = raw.get("fitted_constants", ())
    if isinstance(constants, str | bytes) or not isinstance(constants, Sequence):
        raise ValueError("provider fitted_constants must be a sequence")
    metadata = raw.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise ValueError("provider metadata must be a mapping")
    loss = raw.get("fitted_loss")
    return OracleFitResult(
        candidate_id=candidate.candidate_id,
        status=status,
        fitted_loss=None if loss is None else float(loss),
        fitted_constants=tuple(float(value) for value in constants),
        wall_time_seconds=float(raw.get("wall_time_seconds", elapsed)),
        fitter_id=fitter_id,
        fitter_config_sha256=fitter_config_sha256,
        failure_reason=(
            None if raw.get("failure_reason") is None else str(raw["failure_reason"])
        ),
        metadata=dict(metadata),
    )


def build_oracle(
    candidates: Sequence[CandidateRecord],
    provider: OracleProvider,
    *,
    fitter_id: str,
    fitter_config_sha256: str,
) -> list[OracleFitResult]:
    """Apply the same external high-budget fitter to every candidate."""

    results: list[OracleFitResult] = []
    for candidate in candidates:
        started = time.perf_counter()
        try:
            raw = provider(candidate)
            elapsed = time.perf_counter() - started
            result = _coerce_provider_result(
                candidate,
                raw,
                fitter_id=fitter_id,
                fitter_config_sha256=fitter_config_sha256,
                elapsed=elapsed,
            )
        except Exception as error:  # noqa: BLE001 - failures are evidence
            elapsed = time.perf_counter() - started
            result = OracleFitResult(
                candidate_id=candidate.candidate_id,
                status="failed",
                fitted_loss=None,
                fitted_constants=(),
                wall_time_seconds=elapsed,
                fitter_id=fitter_id,
                fitter_config_sha256=fitter_config_sha256,
                failure_reason=f"provider_exception:{type(error).__name__}:{error}",
            )
        results.append(result)
    validate_oracle_coverage(candidates, results)
    return results


def validate_oracle_coverage(
    candidates: Sequence[CandidateRecord], results: Sequence[OracleFitResult]
) -> None:
    expected = {candidate.candidate_id for candidate in candidates}
    actual = [result.candidate_id for result in results]
    if len(actual) != len(set(actual)):
        raise ValueError("oracle results contain duplicate candidate IDs")
    missing = expected - set(actual)
    extra = set(actual) - expected
    if missing or extra:
        raise ValueError(
            "oracle coverage mismatch; "
            f"missing={sorted(missing)}, extra={sorted(extra)}"
        )
    fitter_ids = {result.fitter_id for result in results}
    config_hashes = {result.fitter_config_sha256 for result in results}
    if len(fitter_ids) > 1 or len(config_hashes) > 1:
        raise ValueError("all oracle candidates must use one fitter and configuration")


def read_oracle_jsonl(path: str | Path) -> dict[str, OracleFitResult]:
    results: dict[str, OracleFitResult] = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                if not isinstance(raw, Mapping):
                    raise ValueError("record must be a JSON object")
                result = OracleFitResult.from_mapping(raw)
            except (json.JSONDecodeError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            if result.candidate_id in results:
                raise ValueError(
                    f"duplicate oracle candidate_id: {result.candidate_id}"
                )
            results[result.candidate_id] = result
    return results


def write_oracle_jsonl(path: str | Path, results: Sequence[OracleFitResult]) -> None:
    lines = [
        json.dumps(result.to_dict(), allow_nan=False, sort_keys=True)
        for result in results
    ]
    _atomic_write_text(Path(path), "\n".join(lines) + ("\n" if lines else ""))


def fitter_config_sha256(path: str | Path) -> str:
    return sha256_file(path)
