#!/usr/bin/env python3
"""Create a deterministic ZIP archive from the verified bundle manifest."""
from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX = ROOT.name
FIXED_TIME = (2026, 7, 24, 0, 0, 0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT.parent / "dist" / "ArrayPull_EML_CPU_Validation_Bundle.zip",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    manifest = ROOT / "MANIFEST.sha256"
    if not manifest.is_file():
        raise SystemExit("MANIFEST.sha256 is missing; run scripts/make_manifest.py first")

    files = ["MANIFEST.sha256"]
    if (ROOT / "results/LATEST").is_file():
        files.append("results/LATEST")
    mismatches = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split("  ", 1)
        path = ROOT / relative
        if not path.is_file():
            mismatches.append(f"missing: {relative}")
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            mismatches.append(f"changed: {relative}")
        files.append(relative)
    if mismatches:
        raise SystemExit("manifest verification failed before packaging:\n" + "\n".join(mismatches))

    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for relative in sorted(set(files)):
            path = ROOT / relative
            info = zipfile.ZipInfo(f"{PREFIX}/{relative}", date_time=FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (path.stat().st_mode & 0xFFFF) << 16
            archive.writestr(info, path.read_bytes())
    print(f"wrote {output} ({output.stat().st_size} bytes, {len(set(files))} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
