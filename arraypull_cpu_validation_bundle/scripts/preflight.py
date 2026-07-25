#!/usr/bin/env python3
"""CPU-only dependency and artifact preflight for the validation bundle."""
from __future__ import annotations

import importlib
import json
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILES = [
    "run_validation.py",
    "configs/smoke.json",
    "configs/standard.json",
    "validation/common.py",
    "validation/numpy_suite.py",
    "validation/torch_suite.py",
    "validation/arraypull_backend.py",
    "validation/optimization_suite.py",
    "validation/stress_suite.py",
    "subject/eml_autograd/engine.py",
    "subject/pullback/torch.py",
]
PACKAGES = ("numpy", "scipy", "torch")


def version(name: str) -> str | None:
    try:
        module = importlib.import_module(name)
    except Exception:
        return None
    return str(getattr(module, "__version__", "unknown"))


def main() -> int:
    missing_files = [name for name in REQUIRED_FILES if not (ROOT / name).is_file()]
    versions = {name: version(name) for name in PACKAGES}
    missing_packages = [name for name, value in versions.items() if value is None]
    cuda = False
    if versions["torch"] is not None:
        import torch
        cuda = bool(torch.cuda.is_available())

    configs = {}
    config_errors = []
    required_sections = {"name", "seeds", "legacy", "numpy", "torch", "optimization", "stress"}
    for path in sorted((ROOT / "configs").glob("*.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            absent = sorted(required_sections - set(value))
            if absent:
                config_errors.append(f"{path.name}: missing {absent}")
            configs[path.stem] = value.get("name")
        except Exception as exc:
            config_errors.append(f"{path.name}: {type(exc).__name__}: {exc}")

    report = {
        "root": str(ROOT),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": versions,
        "cuda_visible": cuda,
        "thread_environment": {
            key: os.environ.get(key)
            for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        },
        "configs": configs,
        "missing_files": missing_files,
        "missing_packages": missing_packages,
        "config_errors": config_errors,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if cuda:
        print("NOTE: a CUDA runtime is visible; the canonical campaign remains CPU-only.")
    return 1 if missing_files or missing_packages or config_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
