#!/usr/bin/env python
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gpu.common import RESULTS, write_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("profiles", nargs="*", default=None)
    args = parser.parse_args()
    profile_dir = RESULTS / "profiles"
    files = [Path(p) for p in args.profiles] if args.profiles else sorted(profile_dir.glob("*"))
    rows = []
    for path in files:
        row = {"path": str(path), "suffix": path.suffix}
        if path.suffix == ".nsys-rep":
            stats = subprocess.run(
                ["nsys", "stats", "--report", "cuda_gpu_kern_sum", str(path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            row["nsys_stats_returncode"] = stats.returncode
            row["nsys_stats_output"] = stats.stdout.splitlines()[:200]
        elif path.suffix == ".ncu-rep":
            stats = subprocess.run(
                ["ncu", "--import", str(path), "--page", "raw", "--csv"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            row["ncu_import_returncode"] = stats.returncode
            row["ncu_import_output"] = stats.stdout.splitlines()[:200]
        rows.append(row)
    out = RESULTS / "tables" / "profile_index.json"
    write_json(out, {"profiles": rows})
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
