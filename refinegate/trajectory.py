"""Validated, replayable candidate-trajectory records.

The offline study operates on decision pools: all candidates competing at one
selection event. Records deliberately retain the host's raw score and lineage;
they do not contain oracle information.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA_VERSION = 1


def _optional_finite(value: object, field_name: str) -> float | None:
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be finite or null")
    return number


def _nonempty(value: object, field_name: str) -> str:
    if value is None:
        raise ValueError(f"{field_name} must not be empty")
    text = str(value).strip()
    if not text:
        raise ValueError(f"{field_name} must not be empty")
    return text


@dataclass(frozen=True, order=True, slots=True)
class PoolKey:
    """Identity of one candidate-selection decision."""

    task_id: str
    run_id: str
    seed: int
    selection_event_id: str

    def as_text(self) -> str:
        return f"{self.task_id}/{self.run_id}/{self.seed}/{self.selection_event_id}"


@dataclass(frozen=True, slots=True)
class CandidateRecord:
    """One candidate exactly as observed by the host search."""

    candidate_id: str
    task_id: str
    run_id: str
    seed: int
    generation: int
    selection_event_id: str
    expression: str
    structure_key: str
    initial_constants: tuple[float, ...]
    raw_loss: float | None
    survived: bool
    complexity: float
    parent_ids: tuple[str, ...] = ()
    parameter_count: int = 0
    metadata: Mapping[str, object] = field(default_factory=dict, compare=False)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"unsupported candidate schema_version={self.schema_version}"
            )
        for name in (
            "candidate_id",
            "task_id",
            "run_id",
            "selection_event_id",
            "expression",
            "structure_key",
        ):
            _nonempty(getattr(self, name), name)
        if self.generation < 0:
            raise ValueError("generation must be non-negative")
        if self.parameter_count < 0:
            raise ValueError("parameter_count must be non-negative")
        if not math.isfinite(self.complexity) or self.complexity < 0:
            raise ValueError("complexity must be finite and non-negative")
        _optional_finite(self.raw_loss, "raw_loss")
        for constant in self.initial_constants:
            if not math.isfinite(constant):
                raise ValueError("initial_constants must be finite")
        if any(not parent.strip() for parent in self.parent_ids):
            raise ValueError("parent_ids must not contain empty identifiers")
        try:
            json.dumps(self.metadata, allow_nan=False, sort_keys=True)
        except (TypeError, ValueError) as error:
            raise ValueError("metadata must be strict-JSON serializable") from error

    @property
    def pool_key(self) -> PoolKey:
        return PoolKey(
            task_id=self.task_id,
            run_id=self.run_id,
            seed=self.seed,
            selection_event_id=self.selection_event_id,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "candidate_id": self.candidate_id,
            "task_id": self.task_id,
            "run_id": self.run_id,
            "seed": self.seed,
            "generation": self.generation,
            "selection_event_id": self.selection_event_id,
            "expression": self.expression,
            "structure_key": self.structure_key,
            "initial_constants": list(self.initial_constants),
            "raw_loss": self.raw_loss,
            "survived": self.survived,
            "complexity": self.complexity,
            "parent_ids": list(self.parent_ids),
            "parameter_count": self.parameter_count,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> CandidateRecord:
        constants = raw.get("initial_constants", ())
        parents = raw.get("parent_ids", raw.get("lineage", ()))
        metadata = raw.get("metadata", {})
        if isinstance(constants, str | bytes) or not isinstance(constants, Sequence):
            raise ValueError("initial_constants must be a sequence")
        if isinstance(parents, str | bytes) or not isinstance(parents, Sequence):
            raise ValueError("parent_ids must be a sequence")
        if not isinstance(metadata, Mapping):
            raise ValueError("metadata must be a mapping")
        return cls(
            schema_version=int(raw.get("schema_version", SCHEMA_VERSION)),
            candidate_id=_nonempty(raw.get("candidate_id"), "candidate_id"),
            task_id=_nonempty(raw.get("task_id"), "task_id"),
            run_id=_nonempty(raw.get("run_id"), "run_id"),
            seed=int(raw.get("seed", 0)),
            generation=int(raw.get("generation", 0)),
            selection_event_id=_nonempty(
                raw.get("selection_event_id"), "selection_event_id"
            ),
            expression=_nonempty(raw.get("expression"), "expression"),
            structure_key=_nonempty(raw.get("structure_key"), "structure_key"),
            initial_constants=tuple(float(value) for value in constants),
            raw_loss=_optional_finite(raw.get("raw_loss"), "raw_loss"),
            survived=bool(raw.get("survived", False)),
            complexity=float(raw.get("complexity", 0.0)),
            parent_ids=tuple(str(parent) for parent in parents),
            parameter_count=int(raw.get("parameter_count", len(constants))),
            metadata=dict(metadata),
        )


def validate_records(records: Sequence[CandidateRecord]) -> None:
    """Reject ambiguous identities and malformed selection pools."""

    seen: set[str] = set()
    generation_by_pool: dict[PoolKey, int] = {}
    for record in records:
        if record.candidate_id in seen:
            raise ValueError(f"duplicate candidate_id: {record.candidate_id}")
        seen.add(record.candidate_id)
        expected = generation_by_pool.setdefault(record.pool_key, record.generation)
        if record.generation != expected:
            raise ValueError(
                f"pool {record.pool_key.as_text()} spans multiple generations"
            )


def group_by_pool(
    records: Sequence[CandidateRecord],
) -> dict[PoolKey, tuple[CandidateRecord, ...]]:
    validate_records(records)
    grouped: dict[PoolKey, list[CandidateRecord]] = defaultdict(list)
    for record in records:
        grouped[record.pool_key].append(record)
    return {
        key: tuple(sorted(pool, key=lambda candidate: candidate.candidate_id))
        for key, pool in sorted(grouped.items())
    }


def read_jsonl(path: str | Path) -> list[CandidateRecord]:
    source = Path(path)
    records: list[CandidateRecord] = []
    with source.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                if not isinstance(raw, Mapping):
                    raise ValueError("record must be a JSON object")
                records.append(CandidateRecord.from_mapping(raw))
            except (json.JSONDecodeError, TypeError, ValueError) as error:
                raise ValueError(f"{source}:{line_number}: {error}") from error
    validate_records(records)
    return records


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def write_jsonl(path: str | Path, records: Iterable[CandidateRecord]) -> None:
    materialized = list(records)
    validate_records(materialized)
    lines = [
        json.dumps(record.to_dict(), allow_nan=False, sort_keys=True)
        for record in materialized
    ]
    content = "\n".join(lines) + ("\n" if lines else "")
    _atomic_write_text(Path(path), content)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
