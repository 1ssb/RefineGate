#!/usr/bin/env python3
"""Apply one audited high-budget fitter to every captured candidate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from refinegate.budget import load_frozen_protocol  # noqa: E402
from refinegate.oracle_fit import (  # noqa: E402
    build_oracle,
    fitter_config_sha256,
    load_provider,
    write_oracle_jsonl,
)
from refinegate.trajectory import read_jsonl, sha256_file  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the empirical reference with an external module:function "
            "provider. RefineGate does not implement the high-budget fitter."
        )
    )
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--capture-manifest", type=Path, required=True)
    parser.add_argument("--provider", required=True)
    parser.add_argument("--fitter-id", required=True)
    parser.add_argument("--fitter-config", type=Path, required=True)
    parser.add_argument(
        "--tasks-config",
        type=Path,
        default=ROOT / "configs" / "refinegate_v1" / "tasks.yaml",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--qualification-only",
        action="store_true",
        help=(
            "Permit an incomplete capture, while marking the output non-result-bearing."
        ),
    )
    return parser.parse_args()


def _verified_capture(
    manifest_path: Path, trajectory_path: Path, qualification_only: bool
) -> dict[str, object]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported capture manifest schema")
    if manifest.get("trajectory_sha256") != sha256_file(trajectory_path):
        raise ValueError("capture manifest does not match the trajectory file")
    declared_complete = (
        manifest.get("capture_mode") == "all_generated"
        and manifest.get("behavior_modified") is False
    )
    tasks_hash = str(manifest.get("tasks_config_sha256", ""))
    if len(tasks_hash) != 64:
        raise ValueError("capture manifest lacks a tasks configuration hash")
    if manifest.get("result_bearing_eligible") and not declared_complete:
        raise ValueError("capture eligibility contradicts its provenance")
    if not manifest.get("result_bearing_eligible") and not qualification_only:
        raise ValueError(
            "capture is not result-bearing eligible; use --qualification-only "
            "only for plumbing tests"
        )
    return manifest


def main() -> int:
    args = parse_args()
    capture = _verified_capture(
        args.capture_manifest, args.trajectory, args.qualification_only
    )
    load_frozen_protocol(args.tasks_config)
    if capture["tasks_config_sha256"] != sha256_file(args.tasks_config):
        raise ValueError("capture was not produced from the supplied task protocol")
    candidates = read_jsonl(args.trajectory)
    if capture.get("record_count") != len(candidates):
        raise ValueError("capture manifest record_count does not match trajectory")
    provider = load_provider(args.provider)
    config_hash = fitter_config_sha256(args.fitter_config)
    results = build_oracle(
        candidates,
        provider,
        fitter_id=args.fitter_id,
        fitter_config_sha256=config_hash,
    )
    write_oracle_jsonl(args.output, results)
    failed = sum(result.status == "failed" for result in results)
    summary = {
        "schema_version": 1,
        "result_bearing": bool(capture.get("result_bearing_eligible")) and failed == 0,
        "candidate_count": len(candidates),
        "successful_fit_count": len(candidates) - failed,
        "failed_fit_count": failed,
        "fitter_id": args.fitter_id,
        "fitter_config_sha256": config_hash,
        "trajectory_sha256": sha256_file(args.trajectory),
        "oracle_sha256": sha256_file(args.output),
    }
    print(json.dumps(summary, allow_nan=False, indent=2, sort_keys=True))
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
