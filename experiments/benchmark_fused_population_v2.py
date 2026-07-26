#!/usr/bin/env python3
"""Benchmark fused population scoring against per-expression scoring.

Why this measurement exists
---------------------------
The budget-scaling study showed that the in-search Gauss-Newton objective loses
an equal-wall-clock comparison against native PySR. The cost probe explains why:
with Julia startup amortized, PySR's raw candidate scoring costs about
``0.010`` ms per evaluation while the Gauss-Newton objective costs about
``2.2`` ms, a per-candidate ratio near two orders of magnitude. The baseline can
therefore afford vastly more cheap evaluations than the treatment can afford
informed ones.

That converts the systems question into a precise target: curvature-aware
scoring must become roughly 100x cheaper per candidate before its per-evaluation
advantage can survive end-to-end accounting.

This benchmark measures whether population-level fusion supplies that factor. It
scores **real captured PySR expressions**, comparing a per-expression loop
against one fused pass that computes loss, ``J^T r``, and ``J^T J`` for the whole
population without materializing per-program Jacobians.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from refinegate.expression_refinement import (  # noqa: E402
    expression_one_step_proxy,
    parameterize_expression,
)
from refinegate.fused_population import (  # noqa: E402
    compile_population,
    population_one_step_scores,
)
from refinegate.pysr_snapshots import read_population_snapshots  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capture",
        type=Path,
        default=ROOT
        / "results"
        / "refinegate"
        / "v2"
        / "pysr-transfer-capture-20260726-r1",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument(
        "--population-sizes",
        type=int,
        nargs="+",
        default=[8, 32, 128, 256],
    )
    parser.add_argument("--repeats", type=int, default=3)
    return parser.parse_args()


def load_distinct_expressions(capture: Path) -> list[str]:
    seen: dict[str, None] = {}
    for path in sorted(capture.glob("snapshots-*.jsonl")):
        for snapshot in read_population_snapshots(path):
            seen.setdefault(snapshot.expression, None)
    return list(seen)


def make_data(samples: int, seed: int = 20260726):
    generator = np.random.default_rng(seed)
    X_fit = generator.uniform(0.5, 2.5, size=(samples, 1))
    X_select = generator.uniform(0.5, 2.5, size=(samples, 1))
    y_fit = 0.7 * X_fit[:, 0] ** 2 - 0.3 * X_fit[:, 0] + 0.1
    y_select = 0.7 * X_select[:, 0] ** 2 - 0.3 * X_select[:, 0] + 0.1
    return X_fit, y_fit, X_select, y_select


def main() -> int:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    sources = load_distinct_expressions(args.capture)
    candidates = []
    for source in sources:
        try:
            candidates.append(
                parameterize_expression(source, variable_names=("x0",))
            )
        except (SyntaxError, TypeError, ValueError, NotImplementedError):
            continue

    supported = []
    for candidate in candidates:
        try:
            compile_population([candidate])
        except Exception:  # noqa: BLE001 - unsupported grammar is expected
            continue
        supported.append(candidate)

    print(
        f"captured expressions: {len(sources)}  "
        f"parsed: {len(candidates)}  fusable: {len(supported)}"
    )
    if not supported:
        raise SystemExit("no captured expression compiled into the fused batch")

    X_fit, y_fit, X_select, y_select = make_data(args.samples)
    rows: list[dict[str, object]] = []

    for size in args.population_sizes:
        population = [supported[index % len(supported)] for index in range(size)]
        batch, rejected = compile_population(population)
        if rejected:
            raise SystemExit(f"unexpected rejects in benchmark batch: {rejected}")

        loop_times: list[float] = []
        fused_times: list[float] = []
        loop_scores: np.ndarray | None = None
        fused_scores: np.ndarray | None = None

        for _ in range(args.repeats):
            started = time.perf_counter()
            produced = [
                expression_one_step_proxy(
                    candidate, X_fit, y_fit, X_select, y_select
                ).proxy_score
                for candidate in population
            ]
            loop_times.append(time.perf_counter() - started)
            loop_scores = np.asarray(produced, dtype=np.float64)

            started = time.perf_counter()
            result = population_one_step_scores(
                batch, X_fit, y_fit, X_select, y_select
            )
            fused_times.append(time.perf_counter() - started)
            fused_scores = result["proxy_score"]

        loop_seconds = float(np.median(loop_times))
        fused_seconds = float(np.median(fused_times))
        assert loop_scores is not None and fused_scores is not None

        finite = np.isfinite(loop_scores) & np.isfinite(fused_scores)
        max_relative_difference = (
            float(
                np.max(
                    np.abs(loop_scores[finite] - fused_scores[finite])
                    / np.maximum(np.abs(loop_scores[finite]), 1e-12)
                )
            )
            if np.any(finite)
            else 0.0
        )

        row = {
            "population_size": int(size),
            "loop_seconds": loop_seconds,
            "fused_seconds": fused_seconds,
            "loop_ms_per_candidate": loop_seconds / size * 1000.0,
            "fused_ms_per_candidate": fused_seconds / size * 1000.0,
            "speedup": loop_seconds / max(fused_seconds, 1e-12),
            "max_relative_score_difference": max_relative_difference,
            "agreeing_candidates": int(np.sum(finite)),
        }
        rows.append(row)
        print(
            f"P={size:>4}  loop={row['loop_ms_per_candidate']:8.3f} ms/cand  "
            f"fused={row['fused_ms_per_candidate']:7.4f} ms/cand  "
            f"speedup={row['speedup']:7.1f}x  "
            f"max_rel_diff={max_relative_difference:.2e}",
            flush=True,
        )

    payload = {
        "schema_version": 1,
        "study_id": "refinegate_fused_population_benchmark_v2",
        "result_bearing": True,
        "capture": str(args.capture),
        "samples": args.samples,
        "distinct_captured_expressions": len(sources),
        "parsed_expressions": len(candidates),
        "fusable_expressions": len(supported),
        "pysr_raw_ms_per_evaluation": 0.010,
        "pysr_gauss_newton_ms_per_evaluation": 2.2,
        "rows": rows,
    }
    report = args.output / "fused_population_benchmark.json"
    report.write_text(
        json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"\nwrote {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
