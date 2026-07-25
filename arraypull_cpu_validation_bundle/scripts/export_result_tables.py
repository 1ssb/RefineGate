#!/usr/bin/env python3
"""Export compact CSV evidence tables from a canonical results.json file."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable


def write_rows(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def speed(timing: dict[str, Any], candidate: str) -> tuple[float, float, float]:
    entry = timing["speedups"][candidate]
    return (
        float(entry["summary"]["median"]),
        float(entry["bootstrap_median_95pct"]["low"]),
        float(entry["bootstrap_median_95pct"]["high"]),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("results_json", type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    source = args.results_json.resolve()
    output = (args.output_dir or source.parent / "tables").resolve()
    data = json.loads(source.read_text(encoding="utf-8"))

    fused_rows = []
    for row in data["numpy"]["performance"]["fused_eml_grid"]:
        median, low, high = speed(row["timing"], "fused")
        fused_rows.append({
            "width": row["width"],
            "depth": row["depth"],
            "speedup_median": median,
            "speedup_ci95_low": low,
            "speedup_ci95_high": high,
            "decomposed_graph_nodes": row["decomposed_graph_nodes"],
            "fused_graph_nodes": row["fused_graph_nodes"],
            "node_reduction_fraction": row["node_reduction_fraction"],
        })
    write_rows(output / "numpy_fused_eml.csv", fused_rows, list(fused_rows[0]))

    reuse_rows = []
    for row in data["numpy"]["performance"]["reusable_vjp_grid"]:
        median, low, high = speed(row["timing"], "reuse")
        reuse_rows.append({
            "width": row["width"],
            "cotangents": row["cotangents"],
            "speedup_median": median,
            "speedup_ci95_low": low,
            "speedup_ci95_high": high,
        })
    write_rows(output / "numpy_reusable_vjp.csv", reuse_rows, list(reuse_rows[0]))

    tree_rows = []
    for row in data["torch"]["performance"]["rows"]:
        entry: dict[str, Any] = {
            "threads": row["threads"],
            "dtype": row["dtype"],
            "batch": row["batch"],
            "depth": row["depth"],
            "leaves": row["leaves"],
            "iterations_per_sample": row["iterations_per_sample"],
            "max_value_error": row["max_value_error"],
            "max_gradient_error": row["max_gradient_error"],
            "matcher_accepted": row["backend_record"]["matched"],
            "call_nodes_before": row["backend_record"]["call_nodes_before"],
            "conceptual_call_nodes_after": row["backend_record"]["conceptual_call_nodes_after"],
        }
        for candidate in ("levelwise", "custom_pullback", "one_line_backend"):
            if candidate in row["timing"]["speedups"]:
                median, low, high = speed(row["timing"], candidate)
                entry[f"{candidate}_speedup_median"] = median
                entry[f"{candidate}_ci95_low"] = low
                entry[f"{candidate}_ci95_high"] = high
        tree_rows.append(entry)
    tree_fields = sorted({key for row in tree_rows for key in row})
    write_rows(output / "torch_tree_cpu.csv", tree_rows, tree_fields)

    inductor_rows = []
    for row in data["torch"]["performance"]["inductor_rows"]:
        steady = row["steady_state"]
        node = steady["timings_seconds"]["nodewise_inductor"]["median"]
        level = steady["timings_seconds"]["levelwise_inductor"]["median"]
        inductor_rows.append({
            "batch": row["batch"],
            "depth": row["depth"],
            "nodewise_compile_seconds": row["backends"]["nodewise_inductor"]["compile_and_first_run_seconds"],
            "levelwise_compile_seconds": row["backends"]["levelwise_inductor"]["compile_and_first_run_seconds"],
            "nodewise_steady_seconds": node,
            "levelwise_steady_seconds": level,
            "levelwise_over_nodewise_speedup": node / level,
        })
    if inductor_rows:
        write_rows(output / "torch_inductor_crossover.csv", inductor_rows, list(inductor_rows[0]))

    scipy_rows = []
    for row in data["optimization"]["scipy_lbfgsb"]["rows"]:
        scipy_rows.append({
            "dimension": row["dimension"],
            "median_speedup_exact_ad_vs_two_point": row["median_speedup"],
            "function_evaluation_reduction_factor": row["function_evaluation_reduction_factor"],
            "objective_gap": row["objective_gap"],
            "solution_max_gap": row["solution_max_gap"],
            "exact_ad_objective_evaluations": row["exact_ad"]["function_evaluations"],
            "finite_difference_objective_evaluations": row["two_point_finite_difference"]["function_evaluations"],
        })
    write_rows(output / "scipy_exact_ad.csv", scipy_rows, list(scipy_rows[0]))

    matrix_rows = []
    for row in data["optimization"]["matrix_free_gauss_newton"]["rows"]:
        median, low, high = speed(row["timing"], "matrix_free")
        matrix_rows.append({
            "n_parameters": row["n_parameters"],
            "n_residuals": row["n_residuals"],
            "max_error": row["max_error"],
            "dense_jacobian_elements": row["dense_jacobian_elements"],
            "matrix_free_largest_vector_elements": row["matrix_free_largest_vector_elements"],
            "speedup_median": median,
            "speedup_ci95_low": low,
            "speedup_ci95_high": high,
        })
    write_rows(output / "matrix_free_gauss_newton.csv", matrix_rows, list(matrix_rows[0]))

    suite_rows = [
        {"suite": name, "passed": item["passed"], "total": item["total"]}
        for name, item in sorted(data["checks"]["suites"].items())
    ]
    write_rows(output / "validation_suites.csv", suite_rows, ["suite", "passed", "total"])

    digest = {
        "source": str(Path("..") / source.name),
        "run_id": data["run_id"],
        "profile": data["config"]["name"],
        "checks_passed": data["checks"]["passed"],
        "checks_total": data["checks"]["total"],
        "tables": sorted(path.name for path in output.glob("*.csv")),
    }
    (output / "table_index.json").write_text(json.dumps(digest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"exported {len(digest['tables'])} CSV tables to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
