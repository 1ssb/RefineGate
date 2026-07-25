#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gpu.common import RESULTS, environment_snapshot, write_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS / "environment.json",
        help="Destination JSON path; relative paths are resolved from the repository root.",
    )
    args = parser.parse_args()
    env = environment_snapshot()
    path = args.output
    if not path.is_absolute():
        path = ROOT / path
    write_json(path, env)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
