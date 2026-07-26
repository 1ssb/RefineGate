#!/usr/bin/env python3
"""Cross-language qualification of the in-search Gauss-Newton objective."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from pysr.julia_extensions import load_package
from pysr.julia_import import jl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from refinegate.expression_refinement import (  # noqa: E402
    expression_one_step_proxy,
    parameterize_expression,
)

OBJECTIVE = ROOT / "refinegate" / "julia" / "gauss_newton_loss.jl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    load_package("Zygote", "e88e6eb3-aa80-5325-afca-941959d7151f")
    jl.seval(OBJECTIVE.read_text(encoding="utf-8"))
    qualification = jl.seval(
        r'''
        let
            options = SymbolicRegression.Options(
                binary_operators=[+, *],
                unary_operators=[log],
            )
            x = collect(range(-2.0, 2.0; length=64))
            X = reshape(x, 1, :)
            y = @. 1.7 * x - 0.4
            dataset = SymbolicRegression.Dataset(X, y)
            variable = Node{Float64}(; feature=1)
            slope = Node{Float64}(; val=0.2)
            offset = Node{Float64}(; val=2.5)
            product = Node{Float64}(2, slope, variable)
            tree = Node{Float64}(1, product, offset)
            before = copy(SymbolicRegression.get_scalar_constants(tree)[1])
            score = refinegate_gauss_newton_loss(tree, dataset, options)
            after = SymbolicRegression.get_scalar_constants(tree)[1]

            no_constant_tree = Node{Float64}(; feature=1)
            no_constant_score = refinegate_gauss_newton_loss(
                no_constant_tree,
                dataset,
                options,
            )
            invalid_tree = Node{Float64}(1, Node{Float64}(; feature=1))
            invalid_score = refinegate_gauss_newton_loss(
                invalid_tree,
                dataset,
                options,
            )
            (
                score=score,
                before=before,
                after=after,
                no_constant_score=no_constant_score,
                invalid_score=invalid_score,
            )
        end
        '''
    )

    x = np.linspace(-2.0, 2.0, 64)
    X = x[:, None]
    y = 1.7 * x - 0.4
    candidate = parameterize_expression(
        "(0.2 * x0) + 2.5",
        variable_names=("x0",),
    )
    cpu = expression_one_step_proxy(candidate, X, y, X, y)
    julia_score = float(qualification.score)
    checks = {
        "cpu_julia_score_close": math.isclose(
            cpu.proxy_score,
            julia_score,
            rel_tol=1e-10,
            abs_tol=1e-12,
        ),
        "objective_does_not_mutate_tree": list(qualification.before)
        == list(qualification.after),
        "constant_free_tree_finite": math.isfinite(
            float(qualification.no_constant_score)
        ),
        "invalid_domain_returns_infinity": math.isinf(
            float(qualification.invalid_score)
        ),
    }
    passed = all(checks.values())
    decision = {
        "schema_version": 1,
        "study_id": "refinegate_gauss_newton_objective_qualification_v2",
        "decision": "OBJECTIVE_QUALIFIED" if passed else "STOP_OBJECTIVE",
        "qualification_passed": passed,
        "objective_sha256": sha256_file(OBJECTIVE),
        "cpu_proxy_score": cpu.proxy_score,
        "julia_proxy_score": julia_score,
        "checks": checks,
        "versions": {
            "julia": str(jl.seval("string(VERSION)")),
            "symbolicregression": str(
                jl.seval("string(pkgversion(SymbolicRegression))")
            ),
            "zygote": str(jl.seval("string(pkgversion(Zygote))")),
        },
    }
    decision_path = output / "decision.json"
    decision_path.write_text(
        json.dumps(decision, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with (output / "SHA256SUMS").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"{sha256_file(decision_path)}  decision.json\n")
    print(json.dumps(decision, allow_nan=False, indent=2, sort_keys=True))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())