#!/usr/bin/env python3
"""Verify immutable bundle files against MANIFEST.sha256."""
from __future__ import annotations

import hashlib
from pathlib import Path

root = Path(__file__).resolve().parents[1]
manifest = root / "MANIFEST.sha256"
failed = []
checked = 0
for line in manifest.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    digest, relative = line.split("  ", 1)
    path = root / relative
    if not path.is_file():
        failed.append(f"missing: {relative}")
        continue
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    checked += 1
    if actual != digest:
        failed.append(f"changed: {relative}")
print(f"checked {checked} files")
if failed:
    for item in failed:
        print(item)
    raise SystemExit(1)
print("bundle manifest verified")
