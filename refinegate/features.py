"""Leakage-safe features for budget allocation policies."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from refinegate.trajectory import CandidateRecord, _atomic_write_text


def _finite_or_none(value: object, field_name: str) -> float | None:
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be finite or null")
    return number


@dataclass(frozen=True, slots=True)
class ProbeObservation:
    """One safe, cheap curvature-probe observation.

    Values come from the probe implementation. This schema performs no fitting
    itself and contains no oracle score.
    """

    candidate_id: str
    probe_id: str
    probe_config_sha256: str
    precision_bits: int
    lookahead_loss: float | None
    predicted_reduction: float | None
    actual_reduction: float | None
    gain_ratio: float | None
    gradient_norm: float | None
    condition_number: float | None
    domain_valid: bool
    numerical_uncertainty: float
    wall_time_seconds: float
    structural_promise: float | None = None

    def __post_init__(self) -> None:
        if not self.candidate_id.strip():
            raise ValueError("candidate_id must not be empty")
        if not self.probe_id.strip():
            raise ValueError("probe_id must not be empty")
        if len(self.probe_config_sha256) != 64:
            raise ValueError("probe_config_sha256 must be a SHA-256 hex digest")
        try:
            int(self.probe_config_sha256, 16)
        except ValueError as error:
            raise ValueError(
                "probe_config_sha256 must be a SHA-256 hex digest"
            ) from error
        if self.precision_bits != 64:
            raise ValueError("result-bearing curvature probes must use FP64")
        for name in (
            "lookahead_loss",
            "predicted_reduction",
            "actual_reduction",
            "gain_ratio",
            "gradient_norm",
            "condition_number",
            "structural_promise",
        ):
            _finite_or_none(getattr(self, name), name)
        if not math.isfinite(self.numerical_uncertainty):
            raise ValueError("numerical_uncertainty must be finite")
        if not 0.0 <= self.numerical_uncertainty <= 1.0:
            raise ValueError("numerical_uncertainty must be in [0, 1]")
        if not math.isfinite(self.wall_time_seconds) or self.wall_time_seconds < 0:
            raise ValueError("wall_time_seconds must be finite and non-negative")

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "probe_id": self.probe_id,
            "probe_config_sha256": self.probe_config_sha256,
            "precision_bits": self.precision_bits,
            "lookahead_loss": self.lookahead_loss,
            "predicted_reduction": self.predicted_reduction,
            "actual_reduction": self.actual_reduction,
            "gain_ratio": self.gain_ratio,
            "gradient_norm": self.gradient_norm,
            "condition_number": self.condition_number,
            "domain_valid": self.domain_valid,
            "numerical_uncertainty": self.numerical_uncertainty,
            "wall_time_seconds": self.wall_time_seconds,
            "structural_promise": self.structural_promise,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> ProbeObservation:
        return cls(
            candidate_id=str(raw.get("candidate_id", "")),
            probe_id=str(raw.get("probe_id", "")),
            probe_config_sha256=str(raw.get("probe_config_sha256", "")),
            precision_bits=int(raw.get("precision_bits", 0)),
            lookahead_loss=_finite_or_none(raw.get("lookahead_loss"), "lookahead_loss"),
            predicted_reduction=_finite_or_none(
                raw.get("predicted_reduction"), "predicted_reduction"
            ),
            actual_reduction=_finite_or_none(
                raw.get("actual_reduction"), "actual_reduction"
            ),
            gain_ratio=_finite_or_none(raw.get("gain_ratio"), "gain_ratio"),
            gradient_norm=_finite_or_none(raw.get("gradient_norm"), "gradient_norm"),
            condition_number=_finite_or_none(
                raw.get("condition_number"), "condition_number"
            ),
            domain_valid=bool(raw.get("domain_valid", False)),
            numerical_uncertainty=float(raw.get("numerical_uncertainty", 0.0)),
            wall_time_seconds=float(raw.get("wall_time_seconds", 0.0)),
            structural_promise=_finite_or_none(
                raw.get("structural_promise"), "structural_promise"
            ),
        )


@dataclass(frozen=True, slots=True)
class CandidateFeatures:
    candidate_id: str
    raw_loss: float | None
    cutoff_loss: float
    raw_distance_to_cutoff: float | None
    lookahead_loss: float | None
    lookahead_distance_to_cutoff: float | None
    relative_lookahead_improvement: float | None
    predicted_reduction: float | None
    actual_reduction: float | None
    gain_ratio: float | None
    gradient_norm: float | None
    condition_number: float | None
    domain_valid: bool
    numerical_uncertainty: float
    structural_promise: float | None
    parameter_count: int
    probe_wall_time_seconds: float

    def __post_init__(self) -> None:
        if not self.candidate_id.strip():
            raise ValueError("candidate_id must not be empty")
        for name in (
            "raw_loss",
            "raw_distance_to_cutoff",
            "lookahead_loss",
            "lookahead_distance_to_cutoff",
            "relative_lookahead_improvement",
            "predicted_reduction",
            "actual_reduction",
            "gain_ratio",
            "gradient_norm",
            "condition_number",
            "structural_promise",
        ):
            _finite_or_none(getattr(self, name), name)
        if not math.isfinite(self.cutoff_loss):
            raise ValueError("cutoff_loss must be finite")
        if not 0.0 <= self.numerical_uncertainty <= 1.0:
            raise ValueError("numerical_uncertainty must be in [0, 1]")
        if self.parameter_count < 0:
            raise ValueError("parameter_count must be non-negative")
        if (
            not math.isfinite(self.probe_wall_time_seconds)
            or self.probe_wall_time_seconds < 0
        ):
            raise ValueError("probe_wall_time_seconds must be finite and non-negative")

    def to_dict(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> CandidateFeatures:
        return cls(
            candidate_id=str(raw.get("candidate_id", "")),
            raw_loss=_finite_or_none(raw.get("raw_loss"), "raw_loss"),
            cutoff_loss=float(raw["cutoff_loss"]),
            raw_distance_to_cutoff=_finite_or_none(
                raw.get("raw_distance_to_cutoff"), "raw_distance_to_cutoff"
            ),
            lookahead_loss=_finite_or_none(raw.get("lookahead_loss"), "lookahead_loss"),
            lookahead_distance_to_cutoff=_finite_or_none(
                raw.get("lookahead_distance_to_cutoff"),
                "lookahead_distance_to_cutoff",
            ),
            relative_lookahead_improvement=_finite_or_none(
                raw.get("relative_lookahead_improvement"),
                "relative_lookahead_improvement",
            ),
            predicted_reduction=_finite_or_none(
                raw.get("predicted_reduction"), "predicted_reduction"
            ),
            actual_reduction=_finite_or_none(
                raw.get("actual_reduction"), "actual_reduction"
            ),
            gain_ratio=_finite_or_none(raw.get("gain_ratio"), "gain_ratio"),
            gradient_norm=_finite_or_none(raw.get("gradient_norm"), "gradient_norm"),
            condition_number=_finite_or_none(
                raw.get("condition_number"), "condition_number"
            ),
            domain_valid=bool(raw.get("domain_valid", False)),
            numerical_uncertainty=float(raw.get("numerical_uncertainty", 0.0)),
            structural_promise=_finite_or_none(
                raw.get("structural_promise"), "structural_promise"
            ),
            parameter_count=int(raw.get("parameter_count", 0)),
            probe_wall_time_seconds=float(raw.get("probe_wall_time_seconds", 0.0)),
        )


def selection_cutoff(
    records: Sequence[CandidateRecord], selection_fraction: float
) -> float:
    if not 0.0 < selection_fraction <= 1.0:
        raise ValueError("selection_fraction must be in (0, 1]")
    finite_losses = sorted(
        record.raw_loss for record in records if record.raw_loss is not None
    )
    if not finite_losses:
        raise ValueError("a decision pool must contain at least one finite raw loss")
    keep = max(1, math.ceil(len(records) * selection_fraction))
    index = min(keep, len(finite_losses)) - 1
    return finite_losses[index]


def build_pool_features(
    records: Sequence[CandidateRecord],
    probes: Mapping[str, ProbeObservation],
    *,
    selection_fraction: float,
) -> dict[str, CandidateFeatures]:
    """Derive policy features using only information available before oracle fit."""

    cutoff = selection_cutoff(records, selection_fraction)
    scale = max(abs(cutoff), 1e-12)
    result: dict[str, CandidateFeatures] = {}
    for record in records:
        try:
            probe = probes[record.candidate_id]
        except KeyError as error:
            raise ValueError(
                f"missing probe observation for {record.candidate_id}"
            ) from error
        raw_distance = (
            None if record.raw_loss is None else (record.raw_loss - cutoff) / scale
        )
        lookahead_distance = (
            None
            if probe.lookahead_loss is None
            else (probe.lookahead_loss - cutoff) / scale
        )
        relative_improvement = (
            None
            if record.raw_loss is None or probe.lookahead_loss is None
            else (record.raw_loss - probe.lookahead_loss)
            / max(abs(record.raw_loss), abs(cutoff), 1e-12)
        )
        result[record.candidate_id] = CandidateFeatures(
            candidate_id=record.candidate_id,
            raw_loss=record.raw_loss,
            cutoff_loss=cutoff,
            raw_distance_to_cutoff=raw_distance,
            lookahead_loss=probe.lookahead_loss,
            lookahead_distance_to_cutoff=lookahead_distance,
            relative_lookahead_improvement=relative_improvement,
            predicted_reduction=probe.predicted_reduction,
            actual_reduction=probe.actual_reduction,
            gain_ratio=probe.gain_ratio,
            gradient_norm=probe.gradient_norm,
            condition_number=probe.condition_number,
            domain_valid=probe.domain_valid,
            numerical_uncertainty=probe.numerical_uncertainty,
            structural_promise=probe.structural_promise,
            parameter_count=record.parameter_count,
            probe_wall_time_seconds=probe.wall_time_seconds,
        )
    return result


def read_probe_jsonl(path: str | Path) -> dict[str, ProbeObservation]:
    observations: dict[str, ProbeObservation] = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                if not isinstance(raw, Mapping):
                    raise ValueError("record must be a JSON object")
                observation = ProbeObservation.from_mapping(raw)
            except (json.JSONDecodeError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            if observation.candidate_id in observations:
                raise ValueError(
                    f"duplicate probe candidate_id: {observation.candidate_id}"
                )
            observations[observation.candidate_id] = observation
    validate_probe_observations(observations)
    return observations


def write_probe_jsonl(
    path: str | Path, observations: Mapping[str, ProbeObservation]
) -> None:
    validate_probe_observations(observations)
    lines = [
        json.dumps(observation.to_dict(), allow_nan=False, sort_keys=True)
        for _, observation in sorted(observations.items())
    ]
    _atomic_write_text(Path(path), "\n".join(lines) + "\n")


def validate_probe_observations(
    observations: Mapping[str, ProbeObservation],
) -> None:
    if not observations:
        raise ValueError("probe table contains no observations")
    probe_ids = {observation.probe_id for observation in observations.values()}
    config_hashes = {
        observation.probe_config_sha256 for observation in observations.values()
    }
    precisions = {observation.precision_bits for observation in observations.values()}
    if len(probe_ids) != 1 or len(config_hashes) != 1 or precisions != {64}:
        raise ValueError(
            "all probe observations must use one FP64 probe and configuration"
        )


def probe_identity(
    observations: Mapping[str, ProbeObservation],
) -> dict[str, object]:
    validate_probe_observations(observations)
    first = next(iter(observations.values()))
    return {
        "probe_id": first.probe_id,
        "probe_config_sha256": first.probe_config_sha256,
        "precision_bits": first.precision_bits,
    }


def write_feature_jsonl(
    path: str | Path, features: Mapping[str, CandidateFeatures]
) -> None:
    lines = [
        json.dumps(feature.to_dict(), allow_nan=False, sort_keys=True)
        for _, feature in sorted(features.items())
    ]
    _atomic_write_text(Path(path), "\n".join(lines) + ("\n" if lines else ""))
