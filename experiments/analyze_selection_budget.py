#!/usr/bin/env python3
"""Produce a compact policy-by-budget analysis from a replay artifact."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from refinegate.evaluation import write_replay_report  # noqa: E402
from refinegate.trajectory import sha256_file  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize the RefineGate selection-quality/budget curve."
    )
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _recompute_gate(report: dict[str, object]) -> dict[str, object]:
    recall = float(report["recall_at_k"])
    reduction_raw = report["false_discard_reduction"]
    work_raw = report["full_refinement_work_reduction"]
    reduction = None if reduction_raw is None else float(reduction_raw)
    work = None if work_raw is None else float(work_raw)
    recall_passed = recall >= 0.95
    reduction_passed = reduction is not None and reduction >= 0.50
    work_passed = int(report["expensive_fit_count"]) == 0 or (
        work is not None and work >= 3.0
    )
    passed = (recall_passed or reduction_passed) and work_passed
    return {
        "decision": "GO_LIVE_INTEGRATION" if passed else "STOP_OFFLINE",
        "gate_passed": passed,
        "recall_criterion_passed": recall_passed,
        "false_discard_criterion_passed": reduction_passed,
        "work_criterion_passed": work_passed,
    }


def main() -> int:
    args = parse_args()
    replay = json.loads(args.replay.read_text(encoding="utf-8"))
    if not replay.get("result_bearing"):
        raise ValueError("analysis refuses a non-result-bearing replay")
    reports = replay.get("reports")
    if not isinstance(reports, list):
        raise ValueError("replay reports must be a list")
    primary = [
        report
        for report in reports
        if isinstance(report, dict)
        and report.get("policy") == "refinegate"
        and math.isclose(float(report.get("budget_fraction", -1)), 0.20)
        and math.isclose(float(report.get("top_fraction", -1)), 0.10)
    ]
    if len(primary) != 1:
        raise ValueError("replay must contain one RefineGate 20% Recall@10% row")
    recomputed_gate = _recompute_gate(primary[0])
    recorded_gate = replay.get("gate", {})
    if not isinstance(recorded_gate, dict):
        raise ValueError("recorded gate must be an object")
    if recorded_gate.get("gate_passed") != recomputed_gate["gate_passed"]:
        raise ValueError("recorded gate does not match replay metrics")

    curves: dict[str, list[dict[str, object]]] = {}
    for report in reports:
        if not isinstance(report, dict):
            raise ValueError("each replay report must be an object")
        row = {
            "budget_fraction": report["budget_fraction"],
            "recall_at_k": report["recall_at_k"],
            "false_discard_rate": report["false_discard_rate"],
            "false_discard_reduction": report["false_discard_reduction"],
            "selection_regret": report["selection_regret"],
            "oracle_structure_recall": report["oracle_structure_recall"],
            "expensive_fit_count": report["expensive_fit_count"],
            "probe_count": report["probe_count"],
            "total_selective_evaluation_seconds": report[
                "total_selective_evaluation_seconds"
            ],
        }
        curves.setdefault(str(report["policy"]), []).append(row)
    for rows in curves.values():
        rows.sort(key=lambda row: float(row["budget_fraction"]))

    payload = {
        "schema_version": 1,
        "study_id": replay.get("study_id"),
        "result_bearing": True,
        "replay_sha256": sha256_file(args.replay),
        "gate": recomputed_gate,
        "primary_refinegate_20_percent": {
            key: value for key, value in primary[0].items() if key not in {"pools"}
        },
        "policy_budget_curves": curves,
    }
    write_replay_report(args.output, payload)
    print(json.dumps(recomputed_gate, allow_nan=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
