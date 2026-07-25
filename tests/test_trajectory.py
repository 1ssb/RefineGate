from __future__ import annotations

import json

import pytest

from refinegate.trajectory import (
    CandidateRecord,
    group_by_pool,
    read_jsonl,
    write_jsonl,
)


def test_candidate_jsonl_round_trip(tmp_path, candidate_factory):
    records = [candidate_factory(0), candidate_factory(1)]
    path = tmp_path / "trajectory.jsonl"
    write_jsonl(path, records)

    assert read_jsonl(path) == records
    assert len(group_by_pool(records)) == 1
    for line in path.read_text(encoding="utf-8").splitlines():
        json.loads(line, parse_constant=lambda value: pytest.fail(value))


def test_duplicate_candidate_ids_are_rejected(candidate_factory):
    record = candidate_factory(0)
    with pytest.raises(ValueError, match="duplicate candidate_id"):
        group_by_pool([record, record])


def test_pool_cannot_span_generations(candidate_factory):
    first = candidate_factory(0)
    raw = first.to_dict()
    raw["candidate_id"] = "other"
    raw["generation"] = 1
    second = CandidateRecord.from_mapping(raw)
    with pytest.raises(ValueError, match="multiple generations"):
        group_by_pool([first, second])


def test_missing_required_identity_is_rejected(candidate_factory):
    raw = candidate_factory(0).to_dict()
    raw.pop("candidate_id")
    with pytest.raises(ValueError, match="candidate_id"):
        CandidateRecord.from_mapping(raw)


def test_non_finite_raw_loss_is_rejected(candidate_factory):
    raw = candidate_factory(0).to_dict()
    raw["raw_loss"] = float("inf")
    with pytest.raises(ValueError, match="raw_loss"):
        CandidateRecord.from_mapping(raw)
