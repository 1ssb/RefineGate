#!/usr/bin/env python3
"""Benchmark batched population constant fitting against per-expression fitting.

Why this measurement exists
---------------------------
The budget-scaling study produced a consistent ordering at every budget:

    native PySR (full constant optimization) > one-step Gauss-Newton > raw

More constant optimization helps; substituting a cheap curvature proxy for real
fitting does not. That makes the throughput of *constant optimization itself* the
quantity worth improving, which is also a documented gap in GPU-accelerated tree
genetic programming, where population evaluation is batched but constant
optimization is not.

This benchmark compares two ways to fit constants for the same population of real
captured PySR expressions from the same initial values:

* per-expression: SciPy ``least_squares`` with analytical Jacobians, one call per
  candidate;
* batched: one fused Levenberg-Marquardt loop over the whole population.

Both are reported on fit quality and on wall-clock per candidate, so a throughput
gain cannot hide a loss in fitting quality.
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
    expression_multistart_refine,
    parameterize_expression,
)
from refinegate.fused_population import (  # noqa: E402
    compile_population,
    population_levenberg_marquardt,
    population_statistics,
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
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument(
        "--population-sizes", type=int, nargs="+", default=[64, 128, 256]
    )
    return parser.parse_args()


def load_supported(capture: Path):
    seen: dict[str, None] = {}
    for path in sorted(capture.glob("snapshots-*.jsonl")):
        for snapshot in read_population_snapshots(path):
            seen.setdefault(snapshot.expression, None)

    supported = []
    for source in seen:
        try:
            candidate = parameterize_expression(source, variable_names=("x0",))
            compile_population([candidate])
        except Exception:  # noqa: BLE001 - unsupported grammar is expected
            continue
        if candidate.parameters:
            supported.append(candidate)
    return supported


def main() -> int:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    supported = load_supported(args.capture)
    if not supported:
        raise SystemExit("no fusable captured expression with free parameters")
    print(f"fusable captured expressions with parameters: {len(supported)}")

    generator = np.random.default_rng(20260726)
    X = generator.uniform(0.5, 2.5, size=(args.samples, 1))
    y = 0.7 * X[:, 0] ** 2 - 0.3 * X[:, 0] + 0.1

    rows: list[dict[str, object]] = []
    for size in args.population_sizes:
        population = [supported[index % len(supported)] for index in range(size)]
        batch, rejected = compile_population(population)
        if rejected:
            raise SystemExit(f"unexpected rejects: {rejected}")

        started = time.perf_counter()
        per_expression = [
            expression_multistart_refine(
                candidate, X, y, X, y, restarts=1, max_nfev=args.steps
            ).fit_loss
            for candidate in population
        ]
        loop_seconds = time.perf_counter() - started
        loop_loss = np.asarray(per_expression, dtype=np.float64)

        started = time.perf_counter()
        fitted = population_levenberg_marquardt(batch, X, y, steps=args.steps)
        fused_seconds = time.perf_counter() - started
        fused_loss = np.asarray(fitted["loss"], dtype=np.float64)

        initial = population_statistics(batch, X, y).loss
        both = np.isfinite(loop_loss) & np.isfinite(fused_loss)

        # The median is saturated by candidates that cannot express the target,
        # so quality is also reported on discriminating statistics.
        def _log(values: np.ndarray, mask: np.ndarray = both) -> np.ndarray:
            return np.log10(np.maximum(values[mask], 1e-300))

        loop_log = _log(loop_loss)
        fused_log = _log(fused_loss)
        fused_better = int(np.sum(fused_loss[both] < loop_loss[both]))

        row = {
            "population_size": int(size),
            "samples": int(args.samples),
            "steps": int(args.steps),
            "loop_seconds": loop_seconds,
            "fused_seconds": fused_seconds,
            "loop_ms_per_candidate": loop_seconds / size * 1000.0,
            "fused_ms_per_candidate": fused_seconds / size * 1000.0,
            "throughput_speedup": loop_seconds / max(fused_seconds, 1e-12),
            "median_initial_loss": float(np.median(initial[np.isfinite(initial)])),
            "median_loop_loss": float(np.median(loop_loss[both])),
            "median_fused_loss": float(np.median(fused_loss[both])),
            "p10_loop_loss": float(np.percentile(loop_loss[both], 10)),
            "p10_fused_loss": float(np.percentile(fused_loss[both], 10)),
            "mean_log10_loop_loss": float(np.mean(loop_log)),
            "mean_log10_fused_loss": float(np.mean(fused_log)),
            "mean_log10_gap_fused_minus_loop": float(np.mean(fused_log - loop_log)),
            "loop_solved_below_1e6": int(np.sum(loop_loss[both] < 1e-6)),
            "fused_solved_below_1e6": int(np.sum(fused_loss[both] < 1e-6)),
            "fused_better_count": fused_better,
            "compared_candidates": int(np.sum(both)),
            "lm_steps_performed": int(fitted["steps_performed"]),
        }
        rows.append(row)
        print(
            f"P={size:>4} steps={args.steps:>4}  "
            f"loop={row['loop_ms_per_candidate']:8.3f} "
            f"fused={row['fused_ms_per_candidate']:7.4f} ms/cand  "
            f"speedup={row['throughput_speedup']:6.1f}x  "
            f"meanlog10 loop={row['mean_log10_loop_loss']:+.3f} "
            f"fused={row['mean_log10_fused_loss']:+.3f}  "
            f"solved<1e-6 loop={row['loop_solved_below_1e6']} "
            f"fused={row['fused_solved_below_1e6']}  "
            f"lm_iters={row['lm_steps_performed']}",
            flush=True,
        )

    payload = {
        "schema_version": 1,
        "study_id": "refinegate_batched_constant_fitting_v2",
        "result_bearing": True,
        "capture": str(args.capture),
        "expression_count": len(supported),
        "rows": rows,
    }
    report = args.output / "batched_constant_fitting.json"
    report.write_text(
        json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"\nwrote {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
