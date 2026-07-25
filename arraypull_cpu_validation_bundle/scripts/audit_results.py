#!/usr/bin/env python3
"""Independently recompute the headline claim gates from results.json."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def interval(row: dict[str, Any], candidate: str) -> tuple[float, float, float]:
    value = row["timing"]["speedups"][candidate]
    return (
        float(value["summary"]["median"]),
        float(value["bootstrap_median_95pct"]["low"]),
        float(value["bootstrap_median_95pct"]["high"]),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("results_json", type=Path)
    args = parser.parse_args()
    data = json.loads(args.results_json.read_text(encoding="utf-8"))

    checks = data["checks"]
    fused = data["numpy"]["performance"]["fused_eml_grid"]
    reuse = data["numpy"]["performance"]["reusable_vjp_grid"]
    tree = [row for row in data["torch"]["performance"]["rows"] if int(row["depth"]) >= 5]
    inductor = data["torch"]["performance"]["inductor_rows"]

    fused_wins = sum(interval(row, "fused")[1] > 1.0 for row in fused)
    reuse_wins = sum(interval(row, "reuse")[1] > 1.0 for row in reuse)
    tree_wins = sum(interval(row, "one_line_backend")[1] > 1.0 for row in tree)
    inductor_ratios = []
    for row in inductor:
        times = row["steady_state"]["timings_seconds"]
        inductor_ratios.append(
            float(times["nodewise_inductor"]["median"]) /
            float(times["levelwise_inductor"]["median"])
        )

    expected = data["claims"]["claims"]
    audit = {
        "run_id": data["run_id"],
        "all_checks_pass": checks["passed"] == checks["total"] and not checks["failures"],
        "checks": {"passed": checks["passed"], "total": checks["total"], "failures": len(checks["failures"])},
        "fused_rows_ci_low_above_1": {"observed": fused_wins, "total": len(fused)},
        "reusable_vjp_rows_ci_low_above_1": {"observed": reuse_wins, "total": len(reuse)},
        "one_line_backend_depth_ge_5_rows_ci_low_above_1": {"observed": tree_wins, "total": len(tree)},
        "inductor_ratios": inductor_ratios,
        "inductor_rows_over_1_05": sum(value > 1.05 for value in inductor_ratios),
        "cuda_available": bool(data["environment"]["packages"].get("torch_cuda_available", False)),
        "claim_statuses": {key: value["status"] for key, value in expected.items()},
    }

    mismatches = []
    comparisons = [
        ("C2 fused count", fused_wins, expected["C2_fused_EML_CPU_gain"]["evidence"]["winning_rows_95pct_CI_above_1"]),
        ("C3 reuse count", reuse_wins, expected["C3_reusable_pullback_CPU_gain"]["evidence"]["winning_rows_95pct_CI_above_1"]),
        ("C4 backend count", tree_wins, expected["C4_one_line_ArrayPull_backend_CPU_gain"]["evidence"]["winning_depth_ge_5_rows_95pct_CI_above_1"]),
        ("C5 Inductor count", audit["inductor_rows_over_1_05"], expected["C5_advantage_over_TorchInductor_CPU"]["evidence"]["rows_over_1_05x"]),
    ]
    for name, observed, claimed in comparisons:
        if observed != claimed:
            mismatches.append({"name": name, "observed": observed, "claimed": claimed})
    audit["ledger_mismatches"] = mismatches
    audit["audit_pass"] = audit["all_checks_pass"] and not mismatches
    print(json.dumps(audit, indent=2, sort_keys=True))
    return 0 if audit["audit_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
