from __future__ import annotations

import json

import pytest

from refinegate.pysr_snapshots import (
    LOGGER_JULIA_SOURCE,
    PopulationSnapshotLoggerSpec,
    read_population_snapshots,
)


def snapshot(ref: str, step: int) -> dict[str, object]:
    return {
        "schema_version": 1,
        "snapshot_step": step,
        "num_evals": 10.0 * step,
        "output_index": 1,
        "population_index": 1,
        "member_index": 1,
        "ref": ref,
        "parent": "-1",
        "birth": step,
        "loss": 0.5,
        "cost": 0.6,
        "complexity": 3,
        "expression": "x0 + 1.0",
    }


def test_snapshot_parser_preserves_repeated_host_identity(tmp_path) -> None:
    path = tmp_path / "snapshots.jsonl"
    path.write_text(
        "\n".join(json.dumps(snapshot("shared", step)) for step in (1, 2))
        + "\n",
        encoding="utf-8",
    )

    snapshots = read_population_snapshots(path)

    assert [item.candidate_key for item in snapshots] == ["shared", "shared"]
    assert [item.snapshot_step for item in snapshots] == [1, 2]


def test_snapshot_parser_preserves_invalid_candidate_with_null_score(
    tmp_path,
) -> None:
    path = tmp_path / "snapshots.jsonl"
    payload = snapshot("invalid", 1)
    payload["loss"] = None
    payload["cost"] = None
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    item = read_population_snapshots(path)[0]

    assert item.loss is None
    assert item.cost is None


def test_snapshot_logger_rejects_implicit_overwrite(tmp_path) -> None:
    path = tmp_path / "snapshots.jsonl"
    path.write_text("existing", encoding="utf-8")
    spec = PopulationSnapshotLoggerSpec(path)

    with pytest.raises(FileExistsError):
        spec.create_logger()


def test_logger_source_reads_state_without_mutating_population() -> None:
    assert "state.last_pops" in LOGGER_JULIA_SOURCE
    assert "member.ref" in LOGGER_JULIA_SOURCE
    assert "pop.members" in LOGGER_JULIA_SOURCE
    assert "setproperty!" not in LOGGER_JULIA_SOURCE