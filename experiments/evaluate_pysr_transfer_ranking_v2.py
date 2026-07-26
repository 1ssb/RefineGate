#!/usr/bin/env python3
"""Evaluate zero-shot ranking transfer on frozen multi-task PySR snapshots."""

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
import sympy as sp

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
    parser.add_argument("--capture-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_training_examples(path: Path) -> list[GenericSurrogateExample]:
    examples = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            raw = json.loads(line)
            if raw["split"] != "training":
                continue
            initial = np.asarray(raw["initial_parameters"], dtype=np.float64)
            source = reference_model_source(raw["model_name"], initial)
            candidate = parameterize_expression(source, variable_names=("x0",))
            proxy_parameters = np.asarray(
                raw["proxy_parameters"],
                dtype=np.float64,
            )
            examples.append(
                GenericSurrogateExample(
                    candidate_key=raw["candidate_key"],
                    task_id=raw["task_id"],
                    structure=candidate.structure,
                    initial_parameters=tuple(initial),
                    proxy_parameters=tuple(proxy_parameters),
                    raw_score=float(raw["raw_score"]),
                    proxy_score=float(raw["proxy_score"]),
                    refined_score=float(raw["refined_score"]),
                    step_norm=float(np.linalg.norm(proxy_parameters - initial)),
                )
            )
    if not examples:
        raise ValueError("training evidence contains no training examples")
    return examples


def make_splits(
    task: dict[str, object],
    *,
    seed: int,
    fit_samples: int,
    selection_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fit_rng = np.random.default_rng(seed)
    selection_rng = np.random.default_rng(seed + 1_000_000)
    fit_low, fit_high = (float(value) for value in task["fit_range"])
    select_low, select_high = (float(value) for value in task["selection_range"])
    x_fit = np.sort(fit_rng.uniform(fit_low, fit_high, fit_samples))
    x_select = np.sort(
        selection_rng.uniform(select_low, select_high, selection_samples)
    )
    symbol = sp.Symbol("x0")
    expression = sp.sympify(
        task["target"],
        locals={"x0": symbol, "sin": sp.sin, "exp": sp.exp, "log": sp.log},
    )
    function = sp.lambdify((symbol,), expression, "numpy")
    y_fit = np.reshape(np.asarray(function(x_fit), dtype=np.float64), x_fit.shape)
    y_select = np.reshape(
        np.asarray(function(x_select), dtype=np.float64),
        x_select.shape,
    )
    return x_fit[:, None], y_fit, x_select[:, None], y_select


def _rank(expressions: list[str], scores: dict[str, float], count: int) -> list[str]:
    return sorted(expressions, key=lambda expression: (scores[expression], expression))[
        :count
    ]


def _clustered_comparison(
    run_rows: list[dict[str, object]],
    *,
    treatment: str,
    baseline: str,
    resamples: int = 10_000,
    seed: int = 20260726,
) -> dict[str, object]:
    differences = np.asarray(
        [
            float(row[f"{treatment}_recall"])
            - float(row[f"{baseline}_recall"])
            for row in run_rows
        ]
    )
    by_task: dict[str, list[float]] = defaultdict(list)
    for row, difference in zip(run_rows, differences, strict=True):
        by_task[str(row["task_id"])].append(float(difference))
    task_differences = np.asarray(
        [float(np.mean(values)) for _, values in sorted(by_task.items())]
    )
    rng = np.random.default_rng(seed)
    run_indices = rng.integers(
        0,
        len(differences),
        size=(resamples, len(differences)),
    )
    task_indices = rng.integers(
        0,
        len(task_differences),
        size=(resamples, len(task_differences)),
    )
    return {
        "treatment": treatment,
        "baseline": baseline,
        "run_count": len(differences),
        "task_count": len(task_differences),
        "mean_recall_difference": float(np.mean(differences)),
        "run_clustered_95_ci": np.quantile(
            differences[run_indices].mean(axis=1),
            (0.025, 0.975),
        ).tolist(),
        "task_clustered_95_ci": np.quantile(
            task_differences[task_indices].mean(axis=1),
            (0.025, 0.975),
        ).tolist(),
    }


def main() -> int:
    args = parse_args()
    training_path = args.training_evidence.resolve()
    capture_directory = args.capture_directory.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    manifest_path = capture_directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = json.loads(
        (ROOT / "configs" / "refinegate_v2" / "pysr_transfer_pilot.json").read_text(
            encoding="utf-8"
        )
    )
    if manifest["config_sha256"] != sha256_file(
        ROOT / "configs" / "refinegate_v2" / "pysr_transfer_pilot.json"
    ):
        raise ValueError("capture manifest does not match the frozen config")

    training = load_training_examples(training_path)
    surrogate = fit_generic_surrogate(training, ridge=10.0)
    candidate_rows = []
    event_rows = []
    run_rows = []
    failures = []
    total_observations = 0
    evaluated_observations = 0

    for run in manifest["runs"]:
        task = dict(run["task"])
        seed = int(run["seed"])
        snapshot_path = capture_directory / str(run["snapshot_path"])
        snapshots = read_population_snapshots(snapshot_path)
        total_observations += len(snapshots)
        X_fit, y_fit, X_select, y_select = make_splits(
            task,
            seed=seed,
            fit_samples=int(config["fit_samples"]),
            selection_samples=int(config["selection_samples"]),
        )
        expressions = sorted({snapshot.expression for snapshot in snapshots})
        by_expression: dict[str, dict[str, object]] = {}
        for expression_index, expression in enumerate(expressions):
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
                    raise ValueError("non-finite candidate scores")
                example = GenericSurrogateExample(
                    candidate_key=(
                        f"{task['id']}-seed-{seed}-expression-{expression_index}"
                    ),
                    task_id=str(task["id"]),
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
                row = {
                    "schema_version": 1,
                    "task_id": task["id"],
                    "family": task["family"],
                    "seed": seed,
                    "expression": expression,
                    "raw_score": proxy.raw_score,
                    "proxy_score": proxy.proxy_score,
                    "surrogate_score": surrogate.predict_score(example),
                    "refined_score": refined.score,
                    "fit_loss": refined.fit_loss,
                    "refinement_seconds": refined.cost_seconds,
                    "conditionally_linear": candidate.structure.conditionally_linear,
                    "parameter_count": candidate.structure.parameter_count,
                    "node_count": candidate.structure.node_count,
                    "depth": candidate.structure.depth,
                }
                by_expression[expression] = row
                candidate_rows.append(row)
            except (
                ArithmeticError,
                KeyError,
                NotImplementedError,
                SyntaxError,
                TypeError,
                ValueError,
            ) as error:
                failures.append(
                    {
                        "task_id": task["id"],
                        "family": task["family"],
                        "seed": seed,
                        "expression": expression,
                        "error": repr(error),
                    }
                )
                continue

        evaluated_observations += sum(
            snapshot.expression in by_expression for snapshot in snapshots
        )
        scores = {
            method: {
                expression: float(row[f"{method}_score"])
                for expression, row in by_expression.items()
            }
            for method in ("raw", "proxy", "surrogate", "refined")
        }
        best_proxy = min(
            by_expression,
            key=lambda expression: (scores["proxy"][expression], expression),
        )
        use_proxy = bool(by_expression[best_proxy]["conditionally_linear"])
        structural_scores = scores["proxy"] if use_proxy else scores["surrogate"]
        by_step: dict[int, set[str]] = defaultdict(set)
        for snapshot in snapshots:
            if snapshot.expression in by_expression:
                by_step[snapshot.snapshot_step].add(snapshot.expression)
        per_run: dict[str, list[float]] = defaultdict(list)
        for step, expression_set in sorted(by_step.items()):
            event_expressions = sorted(expression_set)
            keep = max(1, math.ceil(0.2 * len(event_expressions)))
            oracle_top = _rank(event_expressions, scores["refined"], keep)
            event = {
                "task_id": task["id"],
                "family": task["family"],
                "seed": seed,
                "snapshot_step": step,
                "candidate_count": len(event_expressions),
                "keep_count": keep,
                "structural_abstention_used_proxy": use_proxy,
            }
            for method, method_scores in (
                ("raw", scores["raw"]),
                ("proxy", scores["proxy"]),
                ("surrogate", scores["surrogate"]),
                ("structural_abstention", structural_scores),
            ):
                selected = _rank(event_expressions, method_scores, keep)
                recall = len(set(selected) & set(oracle_top)) / keep
                event[f"{method}_recall"] = recall
                per_run[method].append(recall)
            event_rows.append(event)
        run_rows.append(
            {
                "task_id": task["id"],
                "family": task["family"],
                "seed": seed,
                "evaluated_expression_count": len(by_expression),
                "captured_expression_count": len(expressions),
                "structural_abstention_used_proxy": use_proxy,
                **{
                    f"{method}_recall": float(np.mean(values))
                    for method, values in sorted(per_run.items())
                },
            }
        )

    comparisons = [
        _clustered_comparison(
            run_rows,
            treatment=treatment,
            baseline="proxy",
            seed=20260726 + index,
        )
        for index, treatment in enumerate(
            ("surrogate", "structural_abstention")
        )
    ]
    family_rows = []
    for family in sorted({str(row["family"]) for row in run_rows}):
        rows = [row for row in run_rows if row["family"] == family]
        family_rows.append(
            {
                "family": family,
                "run_count": len(rows),
                **{
                    f"mean_{method}_recall": float(
                        np.mean([row[f"{method}_recall"] for row in rows])
                    )
                    for method in (
                        "raw",
                        "proxy",
                        "surrogate",
                        "structural_abstention",
                    )
                },
            }
        )
    report = {
        "schema_version": 1,
        "study_id": "refinegate_pysr_transfer_ranking_v2_pilot",
        "result_bearing": False,
        "run_count": len(run_rows),
        "task_count": len({row["task_id"] for row in run_rows}),
        "event_count": len(event_rows),
        "captured_observation_count": total_observations,
        "evaluated_observation_count": evaluated_observations,
        "observation_coverage": evaluated_observations / total_observations,
        "failed_candidate_count": len(failures),
        "controlled_training_example_count": len(training),
        "mean_top_k_recall": {
            method: float(np.mean([row[f"{method}_recall"] for row in run_rows]))
            for method in (
                "raw",
                "proxy",
                "surrogate",
                "structural_abstention",
            )
        },
        "comparisons": comparisons,
        "family_results": family_rows,
        "run_results": run_rows,
        "failures": failures,
        "inputs": {
            "training_evidence_sha256": sha256_file(training_path),
            "capture_manifest_sha256": sha256_file(manifest_path),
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