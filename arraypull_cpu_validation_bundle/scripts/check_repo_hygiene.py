#!/usr/bin/env python3
"""Fail when generated artifacts or oversized files are tracked by Git."""

from __future__ import annotations

import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
PROJECT_PREFIX = f"{ROOT.name}/"
ALLOWED_PLACEHOLDERS = {
    f"{PROJECT_PREFIX}results/.gitkeep",
    f"{PROJECT_PREFIX}results/numerical_containment/.gitkeep",
    f"{PROJECT_PREFIX}results/literal_live_search/.gitkeep",
    f"{PROJECT_PREFIX}results/pysr_transfer/.gitkeep",
    f"{PROJECT_PREFIX}gpu/results/.gitkeep",
}
FORBIDDEN_PREFIXES = (
    "results/",
    ".refinegate-cache/",
    "dist/",
    "build/",
    f"{PROJECT_PREFIX}archive/",
    f"{PROJECT_PREFIX}reference_results/",
    f"{PROJECT_PREFIX}results/",
    f"{PROJECT_PREFIX}gpu/results/",
    f"{PROJECT_PREFIX}subject/paper/rendered/",
)
FORBIDDEN_EXACT = {
    f"{PROJECT_PREFIX}MANIFEST.sha256",
    f"{PROJECT_PREFIX}subject/paper/paper.pdf",
    f"{PROJECT_PREFIX}subject/paper/results.json",
    f"{PROJECT_PREFIX}subject/paper/results_recheck.json",
    f"{PROJECT_PREFIX}subject/paper/results.tex",
}
FORBIDDEN_SUFFIXES = (
    ".zip",
    ".tar",
    ".tar.gz",
    ".whl",
    ".pyc",
    ".so",
    ".dylib",
    ".dll",
    ".pt",
    ".pth",
    ".npy",
    ".npz",
    ".parquet",
    ".arrow",
    ".nsys-rep",
    ".sqlite",
)
MAX_TRACKED_BYTES = 5 * 1024 * 1024


def tracked_paths() -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=REPO,
        check=True,
        stdout=subprocess.PIPE,
    )
    return [raw.decode("utf-8") for raw in result.stdout.split(b"\0") if raw]


def violations(paths: list[str]) -> list[str]:
    problems: list[str] = []
    for relative in paths:
        if relative in ALLOWED_PLACEHOLDERS:
            continue
        path = REPO / relative
        if relative in FORBIDDEN_EXACT:
            problems.append(f"generated artifact is tracked: {relative}")
        elif relative.startswith(FORBIDDEN_PREFIXES):
            problems.append(f"generated artifact tree is tracked: {relative}")
        elif relative.endswith(FORBIDDEN_SUFFIXES):
            problems.append(f"binary artifact is tracked: {relative}")
        elif "requirements-lock" in Path(relative).name:
            problems.append(f"ambient dependency snapshot is tracked: {relative}")
        elif path.is_file() and path.stat().st_size > MAX_TRACKED_BYTES:
            problems.append(
                f"tracked file exceeds {MAX_TRACKED_BYTES} bytes: {relative}"
            )
    return problems


def main() -> int:
    problems = violations(tracked_paths())
    if problems:
        print("\n".join(problems))
        return 1
    print("repository hygiene check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
