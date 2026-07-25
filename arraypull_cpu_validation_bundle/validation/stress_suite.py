"""Randomized adversarial CPU checks for protocol programs and tree rewrites."""

from __future__ import annotations

import dataclasses
import hashlib
import math
from typing import Any

import numpy as np

from .arraypull_backend import (
    custom_levelwise_eml_tree,
    levelwise_eml_tree,
    match_balanced_eml_tree,
    nodewise_eml_tree,
)
from .common import Ledger


@dataclasses.dataclass(frozen=True)
class Expression:
    operation: str
    children: tuple[Any, ...] = ()

    def text(self) -> str:
        if self.operation == "x":
            return "x"
        if self.operation == "constant":
            return f"{self.children[0]:.8g}"
        return f"{self.operation}({','.join(c.text() if isinstance(c, Expression) else repr(c) for c in self.children)})"


UNARY = (
    "sin",
    "cos",
    "tanh",
    "small_exp",
    "log_square",
    "sqrt_square",
    "softplus",
    "small_expm1",
    "small_sinh",
)
BINARY = ("add", "subtract", "multiply", "safe_divide")


def _expression(rng: np.random.Generator, depth: int) -> Expression:
    if depth <= 0 or rng.random() < 0.15:
        if rng.random() < 0.82:
            return Expression("x")
        return Expression("constant", (float(rng.uniform(-1.0, 1.0)),))
    if rng.random() < 0.6:
        return Expression(str(rng.choice(UNARY)), (_expression(rng, depth - 1),))
    return Expression(
        str(rng.choice(BINARY)),
        (_expression(rng, depth - 1), _expression(rng, depth - 1)),
    )


def _evaluate(expression: Expression, x):
    op = expression.operation
    if op == "x":
        return x
    if op == "constant":
        return expression.children[0]
    values = [
        _evaluate(child, x) if isinstance(child, Expression) else child
        for child in expression.children
    ]
    if op == "add":
        return values[0] + values[1]
    if op == "subtract":
        return values[0] - values[1]
    if op == "multiply":
        return 0.3 * values[0] * values[1]
    if op == "safe_divide":
        return values[0] / (1.0 + values[1] * values[1])
    if op == "sin":
        return np.sin(values[0])
    if op == "cos":
        return np.cos(values[0])
    if op == "tanh":
        return np.tanh(values[0])
    if op == "small_exp":
        return np.exp(0.12 * values[0])
    if op == "log_square":
        return np.log1p(values[0] * values[0])
    if op == "sqrt_square":
        return np.sqrt(0.4 + values[0] * values[0])
    if op == "softplus":
        return np.logaddexp(0.0, values[0])
    if op == "small_expm1":
        return np.expm1(0.08 * values[0])
    if op == "small_sinh":
        return np.sinh(0.08 * values[0])
    raise ValueError(op)


def _protocol_seed(seed: int, cases: int) -> dict[str, Any]:
    from pullback import grad, jvp

    rng = np.random.default_rng(seed)
    passed = 0
    maximum_reverse_numeric = 0.0
    maximum_forward_numeric = 0.0
    maximum_mode_disagreement = 0.0
    failures: list[dict[str, Any]] = []
    signatures: list[str] = []
    for index in range(cases):
        dimension = int(rng.integers(1, 25))
        expression = _expression(rng, int(rng.integers(2, 7)))
        x = rng.normal(scale=0.75, size=dimension)
        direction = rng.normal(size=dimension)
        direction /= max(float(np.linalg.norm(direction)), 1e-30)

        def objective(z):
            return np.mean(_evaluate(expression, z))

        try:
            reverse = np.asarray(grad(objective)(x), dtype=np.float64)
            _, forward = jvp(objective, x, direction)
            forward = float(np.asarray(forward))
            eps = 2e-6 * max(1.0, float(np.linalg.norm(x)) / math.sqrt(dimension))
            numeric = float(
                (objective(x + eps * direction) - objective(x - eps * direction))
                / (2.0 * eps)
            )
            reverse_direction = float(np.vdot(reverse, direction))
            reverse_error = abs(reverse_direction - numeric)
            forward_error = abs(forward - numeric)
            disagreement = abs(reverse_direction - forward)
            scale = max(1.0, abs(numeric), abs(reverse_direction), abs(forward))
            ok = (
                np.all(np.isfinite(reverse))
                and math.isfinite(forward)
                and math.isfinite(numeric)
                and reverse_error <= 2e-5 * scale
                and forward_error <= 2e-5 * scale
                and disagreement <= 8e-10 * scale
            )
        except Exception as exc:
            reverse_error = forward_error = disagreement = math.inf
            ok = False
            if len(failures) < 25:
                failures.append(
                    {"index": index, "expression": expression.text(), "exception": repr(exc)}
                )
        if not ok and len(failures) < 25 and not any(f.get("index") == index for f in failures):
            failures.append(
                {
                    "index": index,
                    "expression": expression.text(),
                    "reverse_numeric_error": reverse_error,
                    "forward_numeric_error": forward_error,
                    "reverse_forward_error": disagreement,
                }
            )
        passed += int(ok)
        maximum_reverse_numeric = max(maximum_reverse_numeric, reverse_error)
        maximum_forward_numeric = max(maximum_forward_numeric, forward_error)
        maximum_mode_disagreement = max(maximum_mode_disagreement, disagreement)
        signatures.append(
            f"{expression.text()}|{reverse_error:.17e}|{forward_error:.17e}|{disagreement:.17e}|{int(ok)}"
        )
    digest = hashlib.sha256("\n".join(signatures).encode("utf-8")).hexdigest()
    return {
        "seed": seed,
        "passed": passed,
        "total": cases,
        "maximum_reverse_numeric_error": maximum_reverse_numeric,
        "maximum_forward_numeric_error": maximum_forward_numeric,
        "maximum_reverse_forward_error": maximum_mode_disagreement,
        "failures": failures,
        "deterministic_digest": digest,
    }


def run_protocol_stress(config: dict[str, Any], ledger: Ledger) -> dict[str, Any]:
    cases = int(config["stress"]["random_protocol_cases"])
    rows = []
    for seed in config["seeds"]:
        row = _protocol_seed(int(seed), cases)
        rows.append(row)
        ledger.add(
            "random_protocol_programs",
            f"seed={seed}",
            row["passed"] == row["total"],
            metric=row["passed"],
            threshold=row["total"],
            maximum_error=max(
                row["maximum_reverse_numeric_error"],
                row["maximum_forward_numeric_error"],
                row["maximum_reverse_forward_error"],
            ),
        )

    # Replay a bounded subset exactly to detect accidental nondeterminism without
    # doubling a soak profile's total cost.
    replay_cases = min(64, cases)
    replay = []
    for seed in config["seeds"][: min(3, len(config["seeds"]))]:
        first = _protocol_seed(int(seed), replay_cases)
        second = _protocol_seed(int(seed), replay_cases)
        identical = first["deterministic_digest"] == second["deterministic_digest"]
        ledger.add(
            "reproducibility",
            f"random_protocol_seed={seed}",
            identical,
            metric=first["deterministic_digest"],
            threshold=second["deterministic_digest"],
        )
        replay.append(
            {
                "seed": int(seed),
                "cases": replay_cases,
                "first_digest": first["deterministic_digest"],
                "second_digest": second["deterministic_digest"],
                "identical": identical,
            }
        )
    return {"rows": rows, "replays": replay}


def _tree_value_grad(function, leaves):
    x = leaves.detach().clone().requires_grad_(True)
    value = function(x)
    value.sum().backward()
    return value.detach(), x.grad.detach()


def _trace_workload(depth: int, alpha: float, mutation: str):
    import torch

    leaf_count = 1 << depth

    def function(leaves):
        values = [leaves[index] for index in range(leaf_count)]
        for level in range(depth):
            current_alpha = alpha
            if mutation == "heterogeneous" and level == depth // 2:
                current_alpha = alpha * 1.5
            values = [
                torch.exp(current_alpha * values[index]) - torch.log(values[index + 1])
                for index in range(0, len(values), 2)
            ]
        result = values[0]
        if mutation == "extra":
            result = result + 0.0
        if mutation == "affine":
            result = 0.7 * result + 0.3 * leaves[0]
        return result

    return function


def run_tree_stress(config: dict[str, Any], ledger: Ledger) -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        ledger.add("random_tree_stress", "pytorch_available", False, metric="missing", threshold="installed")
        return {"available": False}

    total_cases = int(config["stress"]["random_tree_cases"])
    maximum_depth = min(10, max(int(d) for d in config["torch"]["correctness_depths"]))
    # Spread the requested total across seeds while retaining every case.
    seed_count = max(1, len(config["seeds"]))
    base = total_cases // seed_count
    remainder = total_cases % seed_count
    rows: list[dict[str, Any]] = []
    for seed_index, seed in enumerate(config["seeds"]):
        cases = base + int(seed_index < remainder)
        rng = np.random.default_rng(200_000 + int(seed))
        passed = 0
        max_value_error = 0.0
        max_gradient_error = 0.0
        matcher_positive_passed = 0
        matcher_positive_total = 0
        matcher_negative_passed = 0
        matcher_negative_total = 0
        failures: list[dict[str, Any]] = []
        for index in range(cases):
            depth = int(rng.integers(1, maximum_depth + 1))
            batch = int(rng.integers(1, 17))
            alpha = float(rng.uniform(0.003, 0.018))
            generator = torch.Generator(device="cpu")
            generator.manual_seed(300_000 + int(seed) * 1000 + index)
            leaves = (
                1.7
                + 0.004
                * torch.randn(1 << depth, batch, dtype=torch.float64, generator=generator)
            ).requires_grad_()
            reference = lambda z, d=depth, a=alpha: nodewise_eml_tree(z, d, a)
            levelwise = lambda z, d=depth, a=alpha: levelwise_eml_tree(z, d, a)
            custom = lambda z, d=depth, a=alpha: custom_levelwise_eml_tree(z, d, a)
            try:
                rv, rg = _tree_value_grad(reference, leaves)
                lv, lg = _tree_value_grad(levelwise, leaves)
                cv, cg = _tree_value_grad(custom, leaves)
                value_error = max(float((rv - lv).abs().max()), float((rv - cv).abs().max()))
                gradient_error = max(float((rg - lg).abs().max()), float((rg - cg).abs().max()))
                ok = value_error < 4e-11 and gradient_error < 4e-11
            except Exception as exc:
                value_error = gradient_error = math.inf
                ok = False
                if len(failures) < 25:
                    failures.append(
                        {"index": index, "depth": depth, "batch": batch, "alpha": alpha, "exception": repr(exc)}
                    )
            passed += int(ok)
            max_value_error = max(max_value_error, value_error)
            max_gradient_error = max(max_gradient_error, gradient_error)

            # FX matcher fuzzing is sampled because tracing every deep case would
            # dominate the arithmetic being validated.
            if index % 8 == 0:
                try:
                    positive_graph = torch.fx.symbolic_trace(_trace_workload(depth, alpha, "none"))
                    positive = match_balanced_eml_tree(positive_graph)
                    positive_ok = positive.matched and positive.depth == depth
                except Exception:
                    positive_ok = False
                matcher_positive_total += 1
                matcher_positive_passed += int(positive_ok)

                mutation = ("heterogeneous", "extra", "affine")[(index // 8) % 3]
                # A depth-one tree has only one interior node, so changing the
                # single alpha is still homogeneous rather than a negative case.
                if mutation == "heterogeneous" and depth == 1:
                    mutation = "extra"
                try:
                    negative_graph = torch.fx.symbolic_trace(_trace_workload(depth, alpha, mutation))
                    negative = match_balanced_eml_tree(negative_graph)
                    negative_ok = not negative.matched
                except Exception:
                    negative_ok = False
                matcher_negative_total += 1
                matcher_negative_passed += int(negative_ok)

        seed_ok = (
            passed == cases
            and matcher_positive_passed == matcher_positive_total
            and matcher_negative_passed == matcher_negative_total
        )
        ledger.add(
            "random_tree_stress",
            f"seed={seed}",
            seed_ok,
            metric=passed + matcher_positive_passed + matcher_negative_passed,
            threshold=cases + matcher_positive_total + matcher_negative_total,
        )
        rows.append(
            {
                "seed": int(seed),
                "passed": passed,
                "total": cases,
                "maximum_value_error": max_value_error,
                "maximum_gradient_error": max_gradient_error,
                "matcher_positive_passed": matcher_positive_passed,
                "matcher_positive_total": matcher_positive_total,
                "matcher_negative_passed": matcher_negative_passed,
                "matcher_negative_total": matcher_negative_total,
                "failures": failures,
            }
        )
    return {"available": True, "rows": rows}


def run(config: dict[str, Any], ledger: Ledger) -> dict[str, Any]:
    return {
        "random_protocol_programs": run_protocol_stress(config, ledger),
        "random_balanced_trees": run_tree_stress(config, ledger),
    }
