#!/usr/bin/env python
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gpu.common import RESULTS, environment_snapshot, write_json


def main() -> int:
    env = environment_snapshot()
    path = RESULTS / "environment.json"
    write_json(path, env)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
