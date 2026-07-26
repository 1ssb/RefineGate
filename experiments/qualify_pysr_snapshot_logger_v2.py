#!/usr/bin/env python3
"""Qualify passive PySR population snapshots under deterministic paired runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from pysr import PySRRegressor
from pysr import __version__ as pysr_version
from pysr.julia_import import jl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from refinegate.pysr_snapshots import (  # noqa: E402
    PopulationSnapshotLoggerSpec,
    read_population_snapshots,
)

SEEDS = (1729, 2718)
POPULATION_SIZE = 32
NITERATIONS = 4
NCYCLES_PER_ITERATION = 1

STATE_SUMMARY_SOURCE = r'''
using Base64

function refinegate_state_summary(state, options)
    pops = state[1]
    records = String[]
    for (output_index, output_pops) in enumerate(pops)
        for (population_index, pop) in enumerate(output_pops)
            for (member_index, member) in enumerate(pop.members)
                expression = SymbolicRegression.string_tree(
                    member.tree,
                    options;
                    pretty=false,
                )
                expression_b64 = base64encode(codeunits(expression))
                complexity = SymbolicRegression.compute_complexity(member, options)
                push!(
                    records,
                    "{\"output_index\":" * string(output_index) * "," *
                    "\"population_index\":" * string(population_index) * "," *
                    "\"member_index\":" * string(member_index) * "," *
                    "\"ref\":\"" * string(member.ref) * "\"," *
                    "\"parent\":\"" * string(member.parent) * "\"," *
                    "\"birth\":" * string(member.birth) * "," *
                    "\"loss\":" *
                    (isfinite(member.loss) ? string(member.loss) : "null") * "," *
                    "\"cost\":" *
                    (isfinite(member.cost) ? string(member.cost) : "null") * "," *
                    "\"complexity\":" * string(complexity) * "," *
                    "\"expression_b64\":\"" * expression_b64 * "\"}",
                )
            end
        end
    end
    return join(records, "\n")
end
'''


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker-arm", choices=("off", "on"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--worker-result", type=Path)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def estimator_arguments(
    output_directory: Path,
    *,
    seed: int,
    logger_spec: PopulationSnapshotLoggerSpec | None,
    run_id: str,
) -> dict[str, Any]:
    return {
        "niterations": NITERATIONS,
        "populations": 1,
        "population_size": POPULATION_SIZE,
        "ncycles_per_iteration": NCYCLES_PER_ITERATION,
        "tournament_selection_n": 15,
        "binary_operators": ["+", "-", "*", "/"],
        "unary_operators": ["sin", "exp"],
        "maxsize": 10,
        "precision": 64,
        "random_state": seed,
        "deterministic": True,
        "parallelism": "serial",
        "progress": False,
        "verbosity": 0,
        "output_directory": str(output_directory),
        "run_id": run_id,
        "temp_equation_file": False,
        "delete_tempfiles": False,
        "logger_spec": logger_spec,
    }


def normalized_hall_of_fame(estimator: PySRRegressor) -> list[dict[str, object]]:
    rows = []
    for _, row in estimator.equations_.iterrows():
        rows.append(
            {
                "complexity": int(row["complexity"]),
                "loss": float(row["loss"]),
                "equation": str(row["equation"]),
            }
        )
    return sorted(rows, key=lambda row: (row["complexity"], row["equation"]))


def normalized_final_state(estimator: PySRRegressor) -> list[dict[str, object]]:
    from base64 import b64decode

    jl.seval(STATE_SUMMARY_SOURCE)
    summarize = jl.seval("refinegate_state_summary")
    payload = summarize(estimator.julia_state_, estimator.julia_options_)
    records = []
    for line in str(payload).splitlines():
        record = json.loads(line)
        record["expression"] = b64decode(
            record.pop("expression_b64"),
            validate=True,
        ).decode("utf-8")
        records.append(record)
    if not records:
        raise ValueError("unexpected empty PySR final state summary")
    return sorted(
        records,
        key=lambda row: (
            row["output_index"],
            row["population_index"],
            row["member_index"],
        ),
    )


def run_worker(
    output: Path,
    *,
    seed: int,
    arm: str,
    result_path: Path,
) -> None:
    x = np.linspace(-2.0, 2.0, 96, dtype=np.float64)
    X = x[:, None]
    y = 1.7 * x - 0.4
    snapshot_path = output / f"snapshots-seed-{seed}.jsonl"
    logger = (
        PopulationSnapshotLoggerSpec(snapshot_path, overwrite=True)
        if arm == "on"
        else None
    )
    estimator = PySRRegressor(
        **estimator_arguments(
            output / "pysr",
            seed=seed,
            logger_spec=logger,
            run_id=f"snapshot-{arm}-seed-{seed}",
        )
    )
    estimator.fit(X, y, variable_names=["x0"])
    payload = {
        "arm": arm,
        "seed": seed,
        "hall_of_fame": normalized_hall_of_fame(estimator),
        "final_population": normalized_final_state(estimator),
        "snapshot_path": snapshot_path.name if arm == "on" else None,
    }
    result_path.write_text(
        json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _run_fresh_worker(output: Path, seed: int, arm: str) -> dict[str, object]:
    result_path = output / f"worker-{arm}-seed-{seed}.json"
    command = (
        sys.executable,
        str(Path(__file__).resolve()),
        "--output",
        str(output),
        "--worker-arm",
        arm,
        "--seed",
        str(seed),
        "--worker-result",
        str(result_path),
    )
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"PySR {arm} worker failed for seed {seed}:\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    return json.loads(result_path.read_text(encoding="utf-8"))


def run_pair(output: Path, seed: int) -> dict[str, object]:
    off = _run_fresh_worker(output, seed, "off")
    on = _run_fresh_worker(output, seed, "on")

    off_hof = off["hall_of_fame"]
    on_hof = on["hall_of_fame"]
    off_state = off["final_population"]
    on_state = on["final_population"]
    snapshot_path = output / str(on["snapshot_path"])
    snapshots = read_population_snapshots(snapshot_path)
    counts = Counter(
        (item.snapshot_step, item.output_index, item.population_index)
        for item in snapshots
    )
    steps_by_ref: dict[str, set[int]] = {}
    for item in snapshots:
        steps_by_ref.setdefault(item.member_ref, set()).add(item.snapshot_step)
    repeated_refs = sorted(
        member_ref for member_ref, steps in steps_by_ref.items() if len(steps) > 1
    )
    steps_by_expression: dict[str, set[int]] = {}
    for item in snapshots:
        steps_by_expression.setdefault(item.expression, set()).add(item.snapshot_step)
    repeated_expressions = sorted(
        expression
        for expression, steps in steps_by_expression.items()
        if len(steps) > 1
    )
    checks = {
        "hall_of_fame_exact_match": off_hof == on_hof,
        "final_population_exact_match": off_state == on_state,
        "snapshot_population_sizes": bool(counts)
        and set(counts.values()) == {POPULATION_SIZE},
        "multiple_snapshot_steps_observed": len(counts) > 1,
        "repeated_semantic_identities_observed": bool(repeated_expressions),
    }
    return {
        "seed": seed,
        "checks": checks,
        "passed": all(checks.values()),
        "hall_of_fame": on_hof,
        "snapshot_path": snapshot_path.name,
        "snapshot_sha256": sha256_file(snapshot_path),
        "snapshot_record_count": len(snapshots),
        "snapshot_steps": sorted({item.snapshot_step for item in snapshots}),
        "repeated_ref_count": len(repeated_refs),
        "repeated_expression_count": len(repeated_expressions),
        "unique_ref_count": len(steps_by_ref),
        "unique_expression_count": len(steps_by_expression),
        "final_population": on_state,
    }


def main() -> int:
    args = parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.worker_arm is not None:
        if args.seed is None or args.worker_result is None:
            raise ValueError("worker mode requires --seed and --worker-result")
        run_worker(
            output,
            seed=args.seed,
            arm=args.worker_arm,
            result_path=args.worker_result.resolve(),
        )
        return 0
    pairs = [run_pair(output, seed) for seed in SEEDS]
    passed = all(bool(pair["passed"]) for pair in pairs)
    decision = {
        "schema_version": 1,
        "study_id": "refinegate_pysr_snapshot_qualification_v2",
        "decision": "PASSIVE_SNAPSHOT_QUALIFIED" if passed else "STOP_SNAPSHOT",
        "qualification_passed": passed,
        "result_bearing": False,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "pysr": pysr_version,
            "julia": str(jl.seval("string(VERSION)")),
            "symbolicregression": str(
                jl.seval("string(pkgversion(SymbolicRegression))")
            ),
        },
        "configuration": {
            "seeds": list(SEEDS),
            "niterations": NITERATIONS,
            "populations": 1,
            "population_size": POPULATION_SIZE,
            "ncycles_per_iteration": NCYCLES_PER_ITERATION,
            "tournament_selection_n": 15,
            "deterministic": True,
            "parallelism": "serial",
        },
        "pairs": pairs,
    }
    decision_path = output / "decision.json"
    decision_path.write_text(
        json.dumps(decision, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    artifact_names = ["decision.json"] + [
        str(pair["snapshot_path"]) for pair in pairs
    ]
    with (output / "SHA256SUMS").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(
            "".join(
                f"{sha256_file(output / name)}  {name}\n" for name in artifact_names
            )
        )
    print(json.dumps(decision, allow_nan=False, indent=2, sort_keys=True))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())