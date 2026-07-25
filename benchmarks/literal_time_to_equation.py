#!/usr/bin/env python
"""Compatibility entrypoint for the literal time-to-equation harness."""

from __future__ import annotations

import sys
from pathlib import Path

_BUNDLE = Path(__file__).resolve().parents[1] / "arraypull_cpu_validation_bundle"
if str(_BUNDLE) not in sys.path:
    sys.path.insert(0, str(_BUNDLE))

from gpu.benchmarks.literal_time_to_equation import *  # noqa: E402,F403
from gpu.benchmarks.literal_time_to_equation import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
