"""Replay every test and benchmark shipped with the subject implementation."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from .common import Ledger, run_command


THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "PYTHONHASHSEED": "0",
}


def _json_from_output(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        start = stripped.find("{")
        if start >= 0:
            try:
                return json.loads(stripped[start:])
            except json.JSONDecodeError:
                return None
        return None


def run(subject: Path, config: dict[str, Any], ledger: Ledger) -> dict[str, Any]:
    legacy = config["legacy"]
    commands: list[tuple[str, list[str]]] = [
        ("engine_gradient_checks", [sys.executable, "-m", "tests.test_engine"]),
        ("forward_transform_checks", [sys.executable, "-m", "tests.test_forward"]),
        ("numpy_interop_checks", [sys.executable, "-m", "tests.test_interop"]),
        ("robustness_benchmark", [sys.executable, "-m", "tests.robustness_benchmark"]),
        ("fundamental_benchmark", [sys.executable, "-m", "tests.fundamental_benchmark", "--json"]),
        ("optimization_benchmark", [sys.executable, "-m", "tests.optimization_benchmark", "--json"]),
    ]
    commands.append(
        (
            "problem_bank",
            [
                sys.executable,
                "-m",
                "problems.problem_bank",
                *([] if legacy.get("run_full_problem_bank", False) else ["--fast"]),
            ],
        )
    )
    if legacy.get("run_paper_benchmark", False):
        commands.append(
            (
                "paper_benchmark",
                [
                    sys.executable,
                    "-m",
                    "tests.paper_benchmark",
                    "--repeats",
                    str(int(legacy.get("paper_repeats", 3))),
                ],
            )
        )

    rows: dict[str, Any] = {}
    for name, command in commands:
        result = run_command(command, cwd=subject, env=THREAD_ENV, timeout=1800)
        parsed = _json_from_output(result["output"])
        result["parsed_json"] = parsed
        rows[name] = result
        ledger.add(
            "legacy_replay",
            name,
            result["returncode"] == 0,
            metric=result["returncode"],
            threshold=0,
            elapsed_seconds=result["elapsed_seconds"],
        )
    return rows
