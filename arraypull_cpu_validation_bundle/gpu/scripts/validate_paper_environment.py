#!/usr/bin/env python
"""Validate direct packages against the canonical paper environment spec."""

from __future__ import annotations

import argparse
import hashlib
import site
import subprocess
import sys
from importlib.metadata import distributions
from pathlib import Path

import yaml
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gpu.common import write_json  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _declared_versions(path: Path) -> dict[str, str]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    dependencies = raw.get("dependencies", [])
    pip_requirements: list[str] = []
    for dependency in dependencies:
        if isinstance(dependency, dict) and "pip" in dependency:
            pip_requirements.extend(dependency["pip"])

    declared: dict[str, str] = {}
    for line in pip_requirements:
        if line.startswith("--"):
            continue
        requirement = Requirement(line)
        specifiers = list(requirement.specifier)
        if len(specifiers) != 1 or specifiers[0].operator != "==":
            raise ValueError(f"requirement is not exactly pinned: {line}")
        declared[canonicalize_name(requirement.name)] = specifiers[0].version
    return declared


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--environment-spec",
        type=Path,
        default=ROOT / "gpu/environment-paper-py311-cu128.yml",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "gpu/results/paper/environment_validation.json",
    )
    args = parser.parse_args()

    environment_spec = args.environment_spec.resolve()
    declared = _declared_versions(environment_spec)
    installed = {
        canonicalize_name(distribution.metadata["Name"]): distribution.version
        for distribution in distributions()
        if distribution.metadata.get("Name")
    }
    declared_not_installed = sorted(set(declared) - set(installed))
    installed_not_declared = sorted(set(installed) - set(declared))
    version_mismatches = sorted(
        (
            {
                "package": name,
                "declared": declared[name],
                "installed": installed[name],
            }
            for name in declared.keys() & installed.keys()
            if declared[name] != installed[name]
        ),
        key=lambda item: item["package"],
    )
    pip_check = subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    user_site = site.getusersitepackages()
    payload = {
        "passed": not (
            declared_not_installed
            or version_mismatches
            or pip_check.returncode
            or site.ENABLE_USER_SITE
            or user_site in sys.path
        ),
        "python": sys.version,
        "executable": sys.executable,
        "environment_spec": str(environment_spec.relative_to(ROOT)),
        "environment_spec_sha256": _sha256(environment_spec),
        "declared_distribution_count": len(declared),
        "installed_distribution_count": len(installed),
        "declared_not_installed": declared_not_installed,
        "installed_not_declared": installed_not_declared,
        "version_mismatches": version_mismatches,
        "pip_check_returncode": pip_check.returncode,
        "pip_check_output": pip_check.stdout.strip(),
        "python_import_isolation": {
            "enable_user_site": bool(site.ENABLE_USER_SITE),
            "user_site": user_site,
            "user_site_on_sys_path": user_site in sys.path,
        },
    }
    output = args.output if args.output.is_absolute() else ROOT / args.output
    write_json(output, payload)
    print(output)
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
