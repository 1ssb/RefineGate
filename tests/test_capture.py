from __future__ import annotations

import json

from refinegate.pysr_capture import CaptureProvenance, collect_export
from refinegate.trajectory import read_jsonl


def _write_event(path):
    event = {
        "generation": 0,
        "selection_event_id": "generation-0",
        "expression": "p0*x0 + 1",
        "structure_key": "p0*x0 + C",
        "initial_constants": [1.0],
        "raw_loss": 0.5,
        "survived": True,
        "complexity": 4,
        "parent_ids": [],
        "parameter_count": 1,
    }
    path.write_text(json.dumps(event) + "\n", encoding="utf-8")


def test_all_generated_passive_capture_is_result_bearing_eligible(tmp_path):
    source = tmp_path / "events.jsonl"
    _write_event(source)
    trajectory = tmp_path / "trajectory.jsonl"
    manifest_path = tmp_path / "manifest.json"
    provenance = CaptureProvenance(
        capture_id="capture",
        task_id="task",
        run_id="run",
        seed=1,
        capture_mode="all_generated",
        source_kind="symbolic_regression_event_sink",
        tasks_config_sha256="a" * 64,
    )

    manifest = collect_export(
        source,
        trajectory,
        manifest_path,
        provenance,
        created_utc="2026-07-26T00:00:00+00:00",
    )

    assert manifest.result_bearing_eligible
    assert manifest.record_count == 1
    assert read_jsonl(trajectory)[0].candidate_id.startswith("pysr-")


def test_hall_of_fame_capture_is_qualification_only(tmp_path):
    source = tmp_path / "events.jsonl"
    _write_event(source)
    manifest = collect_export(
        source,
        tmp_path / "trajectory.jsonl",
        tmp_path / "manifest.json",
        CaptureProvenance(
            capture_id="capture",
            task_id="task",
            run_id="run",
            seed=1,
            capture_mode="hall_of_fame",
            source_kind="pysr_equations",
            tasks_config_sha256="a" * 64,
        ),
    )

    assert not manifest.result_bearing_eligible
    assert "every generated candidate" in manifest.eligibility_reason
