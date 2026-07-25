#!/usr/bin/env python3
"""Replay all predeclared allocation policies against a fitted oracle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from refinegate.budget import Budget, load_frozen_protocol  # noqa: E402
from refinegate.evaluation import (  # noqa: E402
    apply_offline_gate,
    evaluate_replay,
    write_replay_report,
)
from refinegate.features import (  # noqa: E402
    build_pool_features,
    probe_identity,
    read_probe_jsonl,
)
from refinegate.oracle_fit import read_oracle_jsonl  # noqa: E402
from refinegate.policies import (  # noqa: E402
    RefineGatePolicy,
    default_policies,
    full_refinement_reference,
)
from refinegate.trajectory import (  # noqa: E402
    group_by_pool,
    read_jsonl,
    sha256_file,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the frozen offline selection-budget replay."
    )
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--capture-manifest", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--budgets-config",
        type=Path,
        default=ROOT / "configs" / "refinegate_v1" / "budgets.yaml",
    )
    parser.add_argument(
        "--metrics-config",
        type=Path,
        default=ROOT / "configs" / "refinegate_v1" / "metrics.yaml",
    )
    parser.add_argument(
        "--tasks-config",
        type=Path,
        default=ROOT / "configs" / "refinegate_v1" / "tasks.yaml",
    )
    return parser.parse_args()


def _verify_capture(manifest_path: Path, trajectory_path: Path) -> dict[str, object]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported capture manifest schema")
    if manifest.get("trajectory_sha256") != sha256_file(trajectory_path):
        raise ValueError("capture manifest does not match the trajectory file")
    if (
        manifest.get("capture_mode") != "all_generated"
        or manifest.get("behavior_modified") is not False
    ):
        raise ValueError("capture provenance is not passive and all-generated")
    if len(str(manifest.get("tasks_config_sha256", ""))) != 64:
        raise ValueError("capture manifest lacks a tasks configuration hash")
    if not manifest.get("result_bearing_eligible"):
        raise ValueError(
            "offline gate requires passive all-generated trajectory capture"
        )
    return manifest


def main() -> int:
    args = parse_args()
    capture = _verify_capture(args.capture_manifest, args.trajectory)
    budget_protocol = load_frozen_protocol(args.budgets_config)
    metrics_protocol = load_frozen_protocol(args.metrics_config)
    load_frozen_protocol(args.tasks_config)
    if capture["tasks_config_sha256"] != sha256_file(args.tasks_config):
        raise ValueError("capture was not produced from the supplied task protocol")
    allocation_protocol = budget_protocol.get("allocation", {})
    gate_protocol = budget_protocol.get("offline_continuation_gate", {})
    refinegate_protocol = budget_protocol.get("refinegate", {})
    if not all(
        isinstance(item, dict)
        for item in (allocation_protocol, gate_protocol, refinegate_protocol)
    ):
        raise ValueError("budget protocol sections must be mappings")
    budgets = tuple(float(value) for value in allocation_protocol["fractions"])
    selection_fraction = float(allocation_protocol["selection_fraction"])
    base_seed = int(allocation_protocol["deterministic_base_seed"])
    if not any(abs(value - 0.20) <= 1e-12 for value in budgets):
        raise ValueError("the replay matrix must include the frozen 20% gate budget")
    if (
        float(gate_protocol.get("budget_fraction", -1)) != 0.20
        or float(gate_protocol.get("recall_at_fraction", -1)) != 0.10
        or float(gate_protocol.get("minimum_recall", -1)) != 0.95
        or float(gate_protocol.get("alternative_minimum_false_discard_reduction", -1))
        != 0.50
        or float(gate_protocol.get("minimum_full_refinement_work_reduction", -1)) != 3.0
    ):
        raise ValueError("budget protocol does not match the v1 hard gate")
    selection_protocol = metrics_protocol.get("selection", {})
    if not isinstance(selection_protocol, dict):
        raise ValueError("metric selection protocol must be a mapping")
    if selection_fraction != float(selection_protocol.get("top_fraction", -1)):
        raise ValueError("budget and metric selection fractions disagree")
    refinegate_policy = RefineGatePolicy(
        raw_boundary_width=float(refinegate_protocol["raw_boundary_relative_width"]),
        probe_boundary_width=float(
            refinegate_protocol["probe_boundary_relative_width"]
        ),
        minimum_relative_improvement=float(
            refinegate_protocol["minimum_relative_lookahead_improvement"]
        ),
        uncertainty_threshold=float(
            refinegate_protocol["numerical_uncertainty_threshold"]
        ),
        structural_promise_threshold=float(
            refinegate_protocol["structural_promise_threshold"]
        ),
    )
    declared_policy_names = budget_protocol.get("policies")
    policies = default_policies(refinegate_policy)
    if declared_policy_names != [policy.name for policy in policies]:
        raise ValueError("budget protocol policy order does not match implementation")
    records = read_jsonl(args.trajectory)
    if capture.get("record_count") != len(records):
        raise ValueError("capture manifest record_count does not match trajectory")
    oracle = read_oracle_jsonl(args.oracle)
    probes = read_probe_jsonl(args.probes)
    features = {}
    for pool in group_by_pool(records).values():
        features.update(
            build_pool_features(
                pool,
                probes,
                selection_fraction=selection_fraction,
            )
        )

    reports = []
    gate_report = None
    for policy in policies:
        for fraction in budgets:
            report = evaluate_replay(
                records,
                oracle,
                features,
                policy,
                Budget(fraction),
                top_fraction=selection_fraction,
                base_seed=base_seed,
            )
            reports.append(report)
            if policy.name == "refinegate" and abs(fraction - 0.20) <= 1e-12:
                gate_report = report
    reports.append(
        evaluate_replay(
            records,
            oracle,
            features,
            full_refinement_reference(),
            Budget(1.0),
            top_fraction=selection_fraction,
            base_seed=base_seed,
        )
    )
    if gate_report is None:
        raise AssertionError("frozen RefineGate gate report was not generated")
    gate = apply_offline_gate(gate_report)
    payload = {
        "schema_version": 1,
        "study_id": "refinegate_offline_replay_v1",
        "result_bearing": True,
        "capture_id": capture["capture_id"],
        "inputs": {
            "trajectory_sha256": sha256_file(args.trajectory),
            "capture_manifest_sha256": sha256_file(args.capture_manifest),
            "oracle_sha256": sha256_file(args.oracle),
            "probes_sha256": sha256_file(args.probes),
            "budgets_config_sha256": sha256_file(args.budgets_config),
            "metrics_config_sha256": sha256_file(args.metrics_config),
            "tasks_config_sha256": sha256_file(args.tasks_config),
        },
        "oracle_identity": {
            "fitter_id": next(iter(oracle.values())).fitter_id,
            "fitter_config_sha256": next(iter(oracle.values())).fitter_config_sha256,
        },
        "probe_identity": probe_identity(probes),
        "budgets": list(budgets),
        "selection_fraction": selection_fraction,
        "base_seed": base_seed,
        "gate": gate.to_dict(),
        "reports": [report.to_dict() for report in reports],
    }
    write_replay_report(args.output, payload)
    print(json.dumps(gate.to_dict(), allow_nan=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
