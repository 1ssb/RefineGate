"""Passive normalization of PySR/SymbolicRegression candidate event exports.

This module does not patch or steer PySR. A result-bearing trajectory requires
an external event sink that declares complete ``all_generated`` coverage.
Hall-of-fame or population snapshots remain useful for qualification, but are
explicitly ineligible for the offline continuation gate.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from refinegate.trajectory import (
    CandidateRecord,
    _atomic_write_text,
    group_by_pool,
    sha256_file,
    write_jsonl,
)

CAPTURE_MODES = {"all_generated", "population_snapshots", "hall_of_fame"}


@dataclass(frozen=True, slots=True)
class CaptureProvenance:
    capture_id: str
    task_id: str
    run_id: str
    seed: int
    capture_mode: str
    source_kind: str
    tasks_config_sha256: str
    behavior_modified: bool = False

    def __post_init__(self) -> None:
        for name in ("capture_id", "task_id", "run_id", "source_kind"):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"{name} must not be empty")
        if self.capture_mode not in CAPTURE_MODES:
            raise ValueError(f"capture_mode must be one of {sorted(CAPTURE_MODES)}")
        if len(self.tasks_config_sha256) != 64:
            raise ValueError("tasks_config_sha256 must be a SHA-256 hex digest")
        try:
            int(self.tasks_config_sha256, 16)
        except ValueError as error:
            raise ValueError(
                "tasks_config_sha256 must be a SHA-256 hex digest"
            ) from error


@dataclass(frozen=True, slots=True)
class CaptureManifest:
    provenance: CaptureProvenance
    created_utc: str
    source_sha256: str
    trajectory_sha256: str
    record_count: int
    decision_pool_count: int
    survived_count: int
    result_bearing_eligible: bool
    eligibility_reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "capture_id": self.provenance.capture_id,
            "task_id": self.provenance.task_id,
            "run_id": self.provenance.run_id,
            "seed": self.provenance.seed,
            "capture_mode": self.provenance.capture_mode,
            "source_kind": self.provenance.source_kind,
            "tasks_config_sha256": self.provenance.tasks_config_sha256,
            "behavior_modified": self.provenance.behavior_modified,
            "created_utc": self.created_utc,
            "source_sha256": self.source_sha256,
            "trajectory_sha256": self.trajectory_sha256,
            "record_count": self.record_count,
            "decision_pool_count": self.decision_pool_count,
            "survived_count": self.survived_count,
            "result_bearing_eligible": self.result_bearing_eligible,
            "eligibility_reason": self.eligibility_reason,
        }


def _derived_candidate_id(
    provenance: CaptureProvenance,
    raw: Mapping[str, object],
    ordinal: int,
) -> str:
    identity = {
        "capture_id": provenance.capture_id,
        "task_id": provenance.task_id,
        "run_id": provenance.run_id,
        "seed": provenance.seed,
        "generation": raw.get("generation"),
        "selection_event_id": raw.get("selection_event_id"),
        "expression": raw.get("expression"),
        "initial_constants": raw.get("initial_constants"),
        "ordinal": ordinal,
    }
    encoded = json.dumps(identity, allow_nan=False, sort_keys=True).encode()
    return f"pysr-{hashlib.sha256(encoded).hexdigest()[:24]}"


def _normalise_event(
    raw: Mapping[str, object],
    provenance: CaptureProvenance,
    ordinal: int,
) -> CandidateRecord:
    required = {
        "generation",
        "selection_event_id",
        "expression",
        "structure_key",
        "initial_constants",
        "raw_loss",
        "survived",
        "complexity",
        "parent_ids",
    }
    missing = sorted(required - set(raw))
    if missing:
        raise ValueError(f"candidate event is missing fields: {missing}")
    normalized = dict(raw)
    normalized.update(
        {
            "candidate_id": raw.get("candidate_id")
            or _derived_candidate_id(provenance, raw, ordinal),
            "task_id": provenance.task_id,
            "run_id": provenance.run_id,
            "seed": provenance.seed,
        }
    )
    metadata = raw.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise ValueError("candidate event metadata must be a mapping")
    normalized["metadata"] = {
        **metadata,
        "capture_id": provenance.capture_id,
        "capture_mode": provenance.capture_mode,
        "source_kind": provenance.source_kind,
    }
    return CandidateRecord.from_mapping(normalized)


def read_event_export(
    path: str | Path, provenance: CaptureProvenance
) -> list[CandidateRecord]:
    records: list[CandidateRecord] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                if not isinstance(raw, Mapping):
                    raise ValueError("event must be a JSON object")
                records.append(_normalise_event(raw, provenance, len(records)))
            except (json.JSONDecodeError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    if not records:
        raise ValueError("capture export contains no candidate events")
    group_by_pool(records)
    return records


def _eligibility(
    provenance: CaptureProvenance, records: list[CandidateRecord]
) -> tuple[bool, str]:
    if provenance.behavior_modified:
        return False, "capture changed host-search behavior"
    if provenance.capture_mode != "all_generated":
        return False, "capture does not contain every generated candidate"
    if not records:
        return False, "capture contains no candidates"
    return True, "passive all-generated event capture declared complete"


def collect_export(
    source_path: str | Path,
    trajectory_path: str | Path,
    manifest_path: str | Path,
    provenance: CaptureProvenance,
    *,
    created_utc: str | None = None,
) -> CaptureManifest:
    """Normalize an immutable candidate-event export and bind its checksums."""

    source = Path(source_path)
    trajectory = Path(trajectory_path)
    records = read_event_export(source, provenance)
    write_jsonl(trajectory, records)
    eligible, reason = _eligibility(provenance, records)
    timestamp = created_utc or datetime.now(timezone.utc).isoformat()
    manifest = CaptureManifest(
        provenance=provenance,
        created_utc=timestamp,
        source_sha256=sha256_file(source),
        trajectory_sha256=sha256_file(trajectory),
        record_count=len(records),
        decision_pool_count=len(group_by_pool(records)),
        survived_count=sum(record.survived for record in records),
        result_bearing_eligible=eligible,
        eligibility_reason=reason,
    )
    _atomic_write_text(
        Path(manifest_path),
        json.dumps(manifest.to_dict(), allow_nan=False, indent=2, sort_keys=True)
        + "\n",
    )
    return manifest
