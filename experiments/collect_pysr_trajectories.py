#!/usr/bin/env python3
"""Normalize a passive PySR candidate-event export."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from refinegate.budget import load_frozen_protocol  # noqa: E402
from refinegate.pysr_capture import (  # noqa: E402
    CAPTURE_MODES,
    CaptureProvenance,
    collect_export,
)
from refinegate.trajectory import sha256_file  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate and normalize a passive PySR/SymbolicRegression candidate "
            "event export. This command does not modify or launch PySR."
        )
    )
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument(
        "--tasks-config",
        type=Path,
        default=ROOT / "configs" / "refinegate_v1" / "tasks.yaml",
    )
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--capture-id", required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--capture-mode",
        choices=sorted(CAPTURE_MODES),
        required=True,
    )
    parser.add_argument("--source-kind", required=True)
    parser.add_argument(
        "--behavior-modified",
        action="store_true",
        help="Declare that instrumentation changed host-search behavior.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    task_protocol = load_frozen_protocol(args.tasks_config)
    task_ids = {
        task["id"]
        for task in task_protocol.get("tasks", [])
        if isinstance(task, dict) and "id" in task
    }
    if args.task_id not in task_ids:
        raise ValueError(f"task is not predeclared: {args.task_id}")
    sampling = task_protocol.get("sampling", {})
    if not isinstance(sampling, dict):
        raise ValueError("task sampling protocol must be a mapping")
    allowed_seeds = set(sampling.get("paired_seeds", []))
    if args.seed not in allowed_seeds:
        raise ValueError(f"seed is not predeclared: {args.seed}")
    provenance = CaptureProvenance(
        capture_id=args.capture_id,
        task_id=args.task_id,
        run_id=args.run_id,
        seed=args.seed,
        capture_mode=args.capture_mode,
        source_kind=args.source_kind,
        tasks_config_sha256=sha256_file(args.tasks_config),
        behavior_modified=args.behavior_modified,
    )
    trajectory_path = args.output_directory / "trajectory.jsonl"
    manifest_path = args.output_directory / "capture_manifest.json"
    manifest = collect_export(
        args.events,
        trajectory_path,
        manifest_path,
        provenance,
    )
    print(json.dumps(manifest.to_dict(), allow_nan=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
