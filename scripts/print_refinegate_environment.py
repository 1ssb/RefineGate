#!/usr/bin/env python3
"""Write a strict JSON record for the pinned RefineGate v1 environment."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


DIRECT_DISTRIBUTIONS = (
    "pysr",
    "numpy",
    "scipy",
    "sympy",
    "jax",
    "jaxlib",
    "PyYAML",
    "pytest",
    "ruff",
)
THREAD_VARIABLES = (
    "PYTHONHASHSEED",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "JAX_ENABLE_X64",
)
REQUIRED_THREAD_ENVIRONMENT = {
    "PYTHONHASHSEED": "0",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "JAX_ENABLE_X64": "True",
}


def _run(*args: str, cwd: Path | None = None) -> str:
    return subprocess.run(
        args,
        cwd=cwd,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ).stdout.strip()


def _cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def _julia_executable() -> Path:
    on_path = shutil.which("julia")
    if on_path:
        return Path(on_path)
    candidate = (
        Path(sys.prefix) / "julia_env" / "pyjuliapkg" / "install" / "bin" / "julia"
    )
    if candidate.is_file():
        return candidate
    raise RuntimeError("unable to locate PySR's Julia executable")


def build_record(repository: Path) -> dict[str, Any]:
    checkout = repository / ".external" / "SymbolicRegression.jl"
    if not (checkout / ".git").is_dir():
        raise RuntimeError("run scripts/prepare_symbolicregression_backend.sh first")

    versions = {name: importlib.metadata.version(name) for name in DIRECT_DISTRIBUTIONS}
    julia = _julia_executable()
    julia_project = Path(sys.prefix) / "julia_env"
    julia_env = dict(os.environ)
    julia_env["JULIA_PROJECT"] = str(julia_project)
    julia_version = subprocess.run(
        (str(julia), "--startup-file=no", "-e", "print(VERSION)"),
        check=True,
        env=julia_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ).stdout
    backend_version = subprocess.run(
        (
            str(julia),
            "--startup-file=no",
            "-e",
            "using SymbolicRegression; print(Base.pkgversion(SymbolicRegression))",
        ),
        check=True,
        env=julia_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ).stdout

    thread_environment = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    return {
        "schema_version": 1,
        "study_id": "refinegate_offline_replay_v1",
        "python_version": platform.python_version(),
        "direct_dependency_versions": versions,
        "pysr_version": versions["pysr"],
        "symbolic_regression_version": backend_version.strip(),
        "symbolic_regression_git_commit": _run(
            "git", "rev-parse", "HEAD", cwd=checkout
        ),
        "julia_version": julia_version.strip(),
        "scipy_version": versions["scipy"],
        "jax_version": versions["jax"],
        "jaxlib_version": versions["jaxlib"],
        "operating_system": platform.platform(),
        "cpu_model": _cpu_model(),
        "logical_cpu_count": os.cpu_count(),
        "thread_environment": thread_environment,
        "thread_environment_matches_protocol": (
            thread_environment == REQUIRED_THREAD_ENVIRONMENT
        ),
        "repository_commit": _run("git", "rev-parse", "HEAD", cwd=repository),
        "dirty_worktree": bool(
            _run("git", "status", "--short", "--untracked-files=all", cwd=repository)
        ),
    }


def _write_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        handle.write(text)
        temporary = Path(handle.name)
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/refinegate/v1/environment/environment.json"),
    )
    args = parser.parse_args()
    record = build_record(args.repository.resolve())
    _write_atomic(args.output, record)
    print(json.dumps(record, indent=2, sort_keys=True, allow_nan=False))
    return 0 if record["thread_environment_matches_protocol"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
