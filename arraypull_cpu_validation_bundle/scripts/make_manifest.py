#!/usr/bin/env python3
"""Create MANIFEST.sha256 for the shipped bundle contents."""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "MANIFEST.sha256"
EXCLUDED_NAMES = {"MANIFEST.sha256"}
EXCLUDED_RELATIVE = {Path("results/LATEST")}
EXCLUDED_SUFFIXES = {".log", ".nsys-rep", ".pyc", ".pyo", ".sqlite"}
EXCLUDED_DIRS = {
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
}


def included(path: Path) -> bool:
    relative = path.relative_to(ROOT)
    if any(part in EXCLUDED_DIRS for part in relative.parts):
        return False
    if relative in EXCLUDED_RELATIVE:
        return False
    if path.name in EXCLUDED_NAMES or path.suffix in EXCLUDED_SUFFIXES:
        return False
    return path.is_file()


def main() -> int:
    rows = []
    for path in sorted(ROOT.rglob("*")):
        if not included(path):
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append(f"{digest}  {path.relative_to(ROOT).as_posix()}")
    MANIFEST.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"wrote {MANIFEST} with {len(rows)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
