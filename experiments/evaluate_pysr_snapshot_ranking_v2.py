#!/usr/bin/env python3
"""Evaluate generic post-refinement ranking on passive PySR snapshots."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from refinegate.expression_refinement import (  # noqa: E402
    expression_multistart_refine,
    expression_one_step_proxy,
    parameterize_expression,
)
from refinegate.generic_surrogate import (  # noqa: E402
    GenericSurrogateExample,
    fit_generic_surrogate,
)
from refinegate.pysr_snapshots import read_population_snapshots  # noqa: E402
from refinegate.reference_fitting import reference_model_source  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-evidence", type=Path, required=True)
    parser.add_argument("--snapshot-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def training_examples(path: Path) -> list[GenericSurrogateExample]:
    examples = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            raw = json.loads(line)
            if raw["split"] != "training":
                continue
            initial = np.asarray(raw["initial_parameters"], dtype=np.float64)
            source = reference_model_source(raw["model_name"], initial)
            parameterized = parameterize_expression(source, variable_names=("x0",))
            proxy_parameters = tuple(float(value) for value in raw["proxy_parameters"])
            examples.append(
                GenericSurrogateExample(
                    candidate_key=raw["candidate_key"],
                    task_id=raw["task_id"],
                    structure=parameterized.structure,
                    initial_parameters=tuple(float(value) for value in initial),
                    proxy_parameters=proxy_parameters,
                    raw_score=float(raw["raw_score"]),
                    proxy_score=float(raw["proxy_score"]),
                    refined_score=float(raw["refined_score"]),
                    step_norm=float(
                        np.linalg.norm(np.asarray(proxy_parameters) - initial)
                    ),
                )
            )
    if not examples:
        raise ValueError("training evidence contains no training examples")
    return examples


def _rank(expressions: list[str], scores: dict[str, float], count: int) -> list[str]:
    return sorted(expressions, key=lambda expression: (scores[expression], expression))[
        :count
    ]


def main() -> int:
    args = parse_args()
    training_path = args.training_evidence.resolve()
    snapshot_directory = args.snapshot_directory.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    generic_training = training_examples(training_path)
    surrogate = fit_generic_surrogate(generic_training, ridge=10.0)

    snapshot_files = sorted(snapshot_directory.glob("snapshots-seed-*.jsonl"))
    if not snapshot_files:
        raise ValueError("snapshot directory contains no qualified snapshots")
    snapshots_by_file = {
        path.name: read_population_snapshots(path) for path in snapshot_files
    }
    expressions = sorted(
        {
            snapshot.expression
            for snapshots in snapshots_by_file.values()
            for snapshot in snapshots
        }
    )

    x_fit = np.linspace(-2.0, 2.0, 96, dtype=np.float64)
    x_select = np.linspace(-2.25, 2.25, 127, dtype=np.float64)
    X_fit = x_fit[:, None]
    X_select = x_select[:, None]
    y_fit = 1.7 * x_fit - 0.4
    y_select = 1.7 * x_select - 0.4

    candidate_rows = []
    examples_by_expression: dict[str, GenericSurrogateExample] = {}
    failures = []
    for index, expression in enumerate(expressions):
        try:
            candidate = parameterize_expression(
                expression,
                variable_names=("x0",),
            )
            proxy = expression_one_step_proxy(
                candidate,
                X_fit,
                y_fit,
                X_select,
                y_select,
            )
            refined = expression_multistart_refine(
                candidate,
                X_fit,
                y_fit,
                X_select,
                y_select,
                restarts=4,
                max_nfev=100,
            )
            if not refined.succeeded or not all(
                math.isfinite(value)
                for value in (proxy.raw_score, proxy.proxy_score, refined.score)
            ):
                raise ValueError("candidate fitting did not produce finite scores")
            example = GenericSurrogateExample(
                candidate_key=f"pysr-expression-{index:04d}",
                task_id="pysr-affine-transfer",
                structure=candidate.structure,
                initial_parameters=tuple(candidate.initial_parameters),
                proxy_parameters=tuple(proxy.proxy_parameters),
                raw_score=proxy.raw_score,
                proxy_score=proxy.proxy_score,
                refined_score=refined.score,
                gradient_norm=proxy.gradient_norm,
                condition_number=proxy.condition_number,
                step_norm=proxy.step_norm,
            )
            examples_by_expression[expression] = example
            candidate_rows.append(
                {
                    "schema_version": 1,
                    "expression": expression,
                    "structure": {
                        name: getattr(candidate.structure, name)
                        for name in candidate.structure.__dataclass_fields__
                    },
                    "initial_parameters": candidate.initial_parameters.tolist(),
                    "proxy_parameters": proxy.proxy_parameters.tolist(),
                    "raw_score": proxy.raw_score,
                    "proxy_score": proxy.proxy_score,
                    "refined_score": refined.score,
                    "fit_loss": refined.fit_loss,
                    "refinement_seconds": refined.cost_seconds,
                    "surrogate_score": surrogate.predict_score(example),
                }
            )
        except (SyntaxError, TypeError, ValueError) as error:
            failures.append({"expression": expression, "error": repr(error)})

    if not candidate_rows:
        raise ValueError("no captured expressions could be evaluated")
    rows_by_expression = {row["expression"]: row for row in candidate_rows}
    scores = {
        name: {
            expression: float(row[f"{name}_score"])
            for expression, row in rows_by_expression.items()
        }
        for name in ("raw", "proxy", "refined", "surrogate")
    }
    event_rows = []
    event_metrics: dict[str, list[float]] = defaultdict(list)
    for filename, snapshots in snapshots_by_file.items():
        by_step: dict[int, set[str]] = defaultdict(set)
        for snapshot in snapshots:
            if snapshot.expression in rows_by_expression:
                by_step[snapshot.snapshot_step].add(snapshot.expression)
        for step, expression_set in sorted(by_step.items()):
            event_expressions = sorted(expression_set)
            keep = max(1, math.ceil(0.2 * len(event_expressions)))
            oracle_top = _rank(event_expressions, scores["refined"], keep)
            row = {
                "snapshot_file": filename,
                "snapshot_step": step,
                "candidate_count": len(event_expressions),
                "keep_count": keep,
                "oracle_top": oracle_top,
            }
            for method in ("raw", "proxy", "surrogate"):
                selected = _rank(event_expressions, scores[method], keep)
                recall = len(set(selected) & set(oracle_top)) / keep
                event_metrics[method].append(recall)
                row[f"{method}_top"] = selected
                row[f"{method}_recall"] = recall
            event_rows.append(row)

    report = {
        "schema_version": 1,
        "study_id": "refinegate_pysr_snapshot_ranking_v2_pilot",
        "result_bearing": False,
        "scope": "two-seed affine PySR population-snapshot transfer pilot",
        "training_example_count": len(generic_training),
        "captured_expression_count": len(expressions),
        "evaluated_expression_count": len(candidate_rows),
        "failed_expression_count": len(failures),
        "evaluation_coverage": len(candidate_rows) / len(expressions),
        "event_count": len(event_rows),
        "mean_top_k_recall": {
            method: float(np.mean(values))
            for method, values in sorted(event_metrics.items())
        },
        "events": event_rows,
        "failures": failures,
        "inputs": {
            "training_evidence_sha256": sha256_file(training_path),
            "snapshot_sha256": {
                path.name: sha256_file(path) for path in snapshot_files
            },
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "claims": [],
    }
    with (output / "candidates.jsonl").open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as handle:
        handle.write(
            "".join(
                json.dumps(row, allow_nan=False, sort_keys=True) + "\n"
                for row in candidate_rows
            )
        )
    (output / "report.json").write_text(
        json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    artifact_names = ("candidates.jsonl", "report.json")
    with (output / "SHA256SUMS").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(
            "".join(
                f"{sha256_file(output / name)}  {name}\n" for name in artifact_names
            )
        )
    print(json.dumps(report, allow_nan=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())