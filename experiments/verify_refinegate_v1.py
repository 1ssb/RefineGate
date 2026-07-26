#!/usr/bin/env python3
"""Independently verify the RefineGate v1 qualification-stage hard stop."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any


def _strict_json(path: Path) -> dict[str, Any]:
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON constant {value} in {path}")

    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle, parse_constant=reject_constant)
    if not isinstance(payload, dict):
        raise TypeError(f"{path} is not a JSON object")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        handle.write(rendered)
        temporary = Path(handle.name)
    temporary.replace(path)


def verify(repository: Path, study: Path, decision_path: Path) -> dict[str, Any]:
    decision = _strict_json(decision_path)
    qualification = _strict_json(repository / "QUALIFICATION_DECISION.json")
    semantics_path = study / "qualification" / "selection_semantics.json"
    semantics = _strict_json(semantics_path)
    environment = _strict_json(study / "environment" / "environment.json")
    manifest = _strict_json(study / "STUDY_MANIFEST.json")

    checks = {
        "final_decision_is_stop_offline": decision["decision"] == "STOP_OFFLINE",
        "gate_not_passed": decision["gate_passed"] is False,
        "qualification_not_passed": decision["qualification_passed"] is False,
        "blocking_failure_matches": decision["blocking_failures"]
        == ["STOP_PROTOCOL_HOST_MISMATCH"],
        "qualification_decision_matches": qualification["decision"]
        == "STOP_PROTOCOL_HOST_MISMATCH",
        "selection_semantics_failed": semantics["decision"]
        == "STOP_PROTOCOL_HOST_MISMATCH",
        "selection_evidence_hash_matches": qualification["selection_semantics_sha256"]
        == _sha256(semantics_path),
        "duplicate_identity_proven": semantics["proof"][
            "pigeonhole_duplicate_within_iteration"
        ]
        is True,
        "membership_pigeonhole_is_strict": semantics["proof"][
            "minimum_memberships_per_iteration"
        ]
        > semantics["proof"]["maximum_distinct_host_identities_per_iteration"],
        "pinned_pysr": environment["pysr_version"] == "1.5.10",
        "pinned_backend": environment["symbolic_regression_git_commit"]
        == "c3a974d8dfebf3ead2413fc670d9b86ef4a1c414",
        "deterministic_threads": environment["thread_environment_matches_protocol"]
        is True,
        "zero_result_bearing_outputs": (
            decision["capture_count"],
            decision["candidate_count"],
            decision["decision_pool_count"],
        )
        == (0, 0, 0),
        "manifest_records_stop": manifest["stop_code"] == "STOP_PROTOCOL_HOST_MISMATCH",
    }

    forbidden_stage_directories = (
        "datasets",
        "captures",
        "study",
        "oracle",
        "probes",
        "replay",
        "analysis",
    )
    checks["later_stage_directories_absent"] = not any(
        (study / name).exists() for name in forbidden_stage_directories
    )

    checksum_failures: list[str] = []
    for line in (study / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        candidate = (repository / relative).resolve()
        if repository not in candidate.parents:
            checksum_failures.append(f"unsafe checksum path: {relative}")
        elif not candidate.is_file():
            checksum_failures.append(f"missing: {relative}")
        elif _sha256(candidate) != expected:
            checksum_failures.append(f"mismatch: {relative}")
    checks["checksums_match"] = not checksum_failures

    failures = [name for name, passed in checks.items() if not passed]
    result = {
        "schema_version": 1,
        "study_id": "refinegate_offline_replay_v1",
        "verified": not failures,
        "checks": checks,
        "checksum_failures": checksum_failures,
        "failures": failures,
    }
    _write_json(study / "verification.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", type=Path, default=Path.cwd())
    parser.add_argument("--study-directory", type=Path, required=True)
    parser.add_argument("--decision", type=Path, required=True)
    args = parser.parse_args()
    result = verify(
        args.repository.resolve(),
        args.study_directory.resolve(),
        args.decision.resolve(),
    )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0 if result["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
