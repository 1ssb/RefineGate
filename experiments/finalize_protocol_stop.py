#!/usr/bin/env python3
"""Create integrity artifacts for a qualification-stage protocol stop."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        handle.write(text)
        temporary = Path(handle.name)
    temporary.replace(path)


def _strict_json(path: Path) -> dict[str, Any]:
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON constant {value} in {path}")

    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle, parse_constant=reject_constant)
    if not isinstance(payload, dict):
        raise TypeError(f"{path} is not a JSON object")
    return payload


def finalize(repository: Path, study: Path) -> None:
    final_decision = _strict_json(repository / "REFINEGATE_FINAL_DECISION.json")
    qualification = _strict_json(repository / "QUALIFICATION_DECISION.json")
    if final_decision["decision"] != "STOP_OFFLINE":
        raise RuntimeError("stop finalizer requires STOP_OFFLINE")
    if qualification["decision"] != "STOP_PROTOCOL_HOST_MISMATCH":
        raise RuntimeError("unexpected qualification decision")

    selected = [
        repository / "QUALIFICATION_DECISION.json",
        repository / "QUALIFICATION_REPORT.md",
        repository / "REFINEGATE_FINAL_DECISION.json",
        repository / "REFINEGATE_FINAL_DECISION.md",
        study / "preflight" / "git_status.txt",
        study / "preflight" / "git_head.txt",
        study / "preflight" / "frozen_config_sha256.txt",
        study / "preflight" / "pytest.txt",
        study / "preflight" / "ruff.txt",
        study / "preflight" / "compileall.txt",
        study / "environment" / "environment.json",
        study / "qualification" / "passivity.json",
        study / "qualification" / "selection_semantics.json",
        study / "qualification" / "reconstruction.json",
    ]
    missing = [str(path) for path in selected if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"required performed-stage artifacts missing: {missing}"
        )

    artifact_hashes = {
        str(path.relative_to(repository)): _sha256(path) for path in selected
    }
    manifest = {
        "schema_version": 1,
        "study_id": "refinegate_offline_replay_v1",
        "state": "hard_stopped",
        "stop_stage": "selection_semantics_qualification",
        "stop_code": "STOP_PROTOCOL_HOST_MISMATCH",
        "final_decision": "STOP_OFFLINE",
        "qualification_passed": False,
        "result_bearing_capture_authorized": False,
        "capture_count": 0,
        "expected_capture_count": 160,
        "candidate_count": 0,
        "decision_pool_count": 0,
        "later_stages_executed": [],
        "artifact_sha256": artifact_hashes,
    }
    manifest_path = study / "STUDY_MANIFEST.json"
    _write(
        manifest_path,
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )

    reproduce = """# Reproduce the RefineGate v1 protocol stop

```bash
cd /home/rudra/projects/question_me_hard
conda env create -f environments/refinegate-v1.yml
conda run -n refinegate-v1 bash experiments/run_refinegate_v1.sh --resume
conda run -n refinegate-v1 python experiments/verify_refinegate_v1.py \\
  --study-directory results/refinegate/v1 \\
  --decision REFINEGATE_FINAL_DECISION.json
sha256sum -c results/refinegate/v1/SHA256SUMS
```

The runner stops after the native-selection semantics failure. It does not
materialize datasets or run captures, oracle fitting, probes, replay, or
analysis.
"""
    reproduce_path = study / "REPRODUCE.md"
    _write(reproduce_path, reproduce)

    checksum_targets = selected + [manifest_path, reproduce_path]
    checksum_lines = [
        f"{_sha256(path)}  {path.relative_to(repository)}" for path in checksum_targets
    ]
    _write(study / "SHA256SUMS", "\n".join(checksum_lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", type=Path, default=ROOT)
    parser.add_argument(
        "--study-directory",
        type=Path,
        default=ROOT / "results" / "refinegate" / "v1",
    )
    args = parser.parse_args()
    finalize(args.repository.resolve(), args.study_directory.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
