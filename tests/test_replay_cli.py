from __future__ import annotations

import json

from experiments import replay_budget_policies
from refinegate.features import write_probe_jsonl
from refinegate.oracle_fit import write_oracle_jsonl
from refinegate.trajectory import sha256_file, write_jsonl


def test_replay_entry_point_writes_full_policy_matrix(
    tmp_path, monkeypatch, replay_fixture
):
    records, probes, _, oracle = replay_fixture
    trajectory = tmp_path / "trajectory.jsonl"
    manifest = tmp_path / "capture_manifest.json"
    oracle_path = tmp_path / "oracle.jsonl"
    probes_path = tmp_path / "probes.jsonl"
    output = tmp_path / "replay.json"
    write_jsonl(trajectory, records)
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "capture_id": "synthetic-test",
                "capture_mode": "all_generated",
                "behavior_modified": False,
                "tasks_config_sha256": sha256_file(
                    replay_budget_policies.ROOT
                    / "configs"
                    / "refinegate_v1"
                    / "tasks.yaml"
                ),
                "trajectory_sha256": sha256_file(trajectory),
                "record_count": len(records),
                "result_bearing_eligible": True,
            }
        ),
        encoding="utf-8",
    )
    write_oracle_jsonl(oracle_path, list(oracle.values()))
    write_probe_jsonl(probes_path, probes)
    monkeypatch.setattr(
        "sys.argv",
        [
            "replay_budget_policies.py",
            "--trajectory",
            str(trajectory),
            "--capture-manifest",
            str(manifest),
            "--oracle",
            str(oracle_path),
            "--probes",
            str(probes_path),
            "--output",
            str(output),
        ],
    )

    assert replay_budget_policies.main() == 0

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["result_bearing"]
    assert payload["gate"]["gate_passed"]
    assert len(payload["reports"]) == 29
    full = [
        report for report in payload["reports"] if report["policy"] == "full_refinement"
    ]
    assert len(full) == 1
    assert full[0]["expensive_fit_count"] == len(records)
