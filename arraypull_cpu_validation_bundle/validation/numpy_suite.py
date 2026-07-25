"""Independent NumPy/Pullback correctness, structure, and timing experiments."""

from __future__ import annotations

import math
import time
from typing import Any, Callable

import numpy as np

from .common import (
    Ledger,
    finite_difference_directional,
    maximum_absolute_error,
    paired_benchmark,
)


def _imports():
    from pullback import Tensor, checkpoint, grad, jacfwd, jacrev, jvp, vjp
    from pullback import eml as E

    return Tensor, checkpoint, grad, jacfwd, jacrev, jvp, vjp, E


def _scalar_family(a: np.ndarray, b: np.ndarray) -> Callable[[Any], Any]:
    def objective(z):
        u = a @ z
        v = b @ z
        smooth = np.sin(u) * np.exp(-0.15 * u * u)
        stable = np.logaddexp(0.0, u) + np.log1p(v * v)
        return np.mean(smooth + stable)

    return objective


def _shape_family(offsets: np.ndarray) -> Callable[[Any], Any]:
    def objective(z):
        matrix = np.reshape(z, (2, 3)).T
        joined = np.concatenate((matrix, -0.7 * matrix), axis=1)
        expanded = np.expand_dims(joined, -1)
        mixed = np.logaddexp(expanded, offsets.reshape(1, 1, -1))
        bounded = np.clip(mixed, -4.0, 5.0)
        return np.mean(bounded) + 0.01 * np.linalg.norm(joined)

    return objective


def _vector_family(a: np.ndarray, b: np.ndarray) -> Callable[[Any], Any]:
    def function(z):
        u, v = a @ z, b @ z
        return np.sin(u) + 0.1 * v * v + np.logaddexp(0.0, u)

    return function


def run_correctness(config: dict[str, Any], ledger: Ledger) -> dict[str, Any]:
    Tensor, checkpoint, grad, jacfwd, jacrev, jvp, vjp, E = _imports()
    cases = int(config["numpy"]["directional_cases_per_seed"])
    threshold = 3e-6
    max_directional = 0.0
    max_transpose = 0.0
    max_jacobian = 0.0
    max_eml = 0.0
    total_directional = 0

    for seed in config["seeds"]:
        rng = np.random.default_rng(seed)
        for case_index in range(cases):
            n = 6 if case_index % 2 else 8
            m = 5 + case_index % 4
            a = rng.normal(size=(m, n)) / math.sqrt(n)
            b = rng.normal(size=(m, n)) / math.sqrt(n)
            x = rng.normal(size=n)
            direction = rng.normal(size=n)
            direction /= np.linalg.norm(direction)
            objective = _scalar_family(a, b)
            automatic = float(np.vdot(grad(objective)(x), direction))
            numeric = float(finite_difference_directional(objective, x, direction))
            error = abs(automatic - numeric)
            max_directional = max(max_directional, error)
            total_directional += 1
            ledger.add(
                "numpy_independent_directional",
                f"seed={seed}:smooth:{case_index}",
                error < threshold,
                metric=error,
                threshold=threshold,
            )

            if n == 6:
                shaped = _shape_family(np.linspace(-0.8, 0.9, 5))
                automatic = float(np.vdot(grad(shaped)(x), direction))
                numeric = float(finite_difference_directional(shaped, x, direction))
                error = abs(automatic - numeric)
                max_directional = max(max_directional, error)
                total_directional += 1
                ledger.add(
                    "numpy_independent_directional",
                    f"seed={seed}:shape:{case_index}",
                    error < 5e-6,
                    metric=error,
                    threshold=5e-6,
                )

        # Independent adjoint identity and Jacobian agreement for every seed.
        n, m = 7, 11
        a = rng.normal(size=(m, n)) / math.sqrt(n)
        b = rng.normal(size=(m, n)) / math.sqrt(n)
        x = rng.normal(size=n)
        tangent = rng.normal(size=n)
        cotangent = rng.normal(size=m)
        function = _vector_family(a, b)
        _, jv = jvp(function, x, tangent)
        _, pullback = vjp(function, x)
        jtw = pullback(cotangent)
        transpose_error = abs(
            float(np.vdot(cotangent, jv)) - float(np.vdot(tangent, jtw))
        )
        max_transpose = max(max_transpose, transpose_error)
        ledger.add(
            "numpy_jvp_vjp_adjoint",
            f"seed={seed}",
            transpose_error < 5e-10,
            metric=transpose_error,
            threshold=5e-10,
        )

        jr = jacrev(function)(x)
        jf = jacfwd(function)(x)
        jac_error = maximum_absolute_error(jr, jf)
        max_jacobian = max(max_jacobian, jac_error)
        ledger.add(
            "numpy_jacobian_modes",
            f"seed={seed}",
            jac_error < 5e-11,
            metric=jac_error,
            threshold=5e-11,
        )

        # Fused/decomposed EML forward and VJP equivalence with broadcasting.
        x0 = rng.normal(size=(4, 1))
        y0 = np.exp(rng.normal(size=(1, 5))) + 0.25
        x1, y1 = Tensor(x0.copy()), Tensor(y0.copy())
        out1 = E.eml(x1, y1)
        out1.sum().backward()
        x2, y2 = Tensor(x0.copy()), Tensor(y0.copy())
        out2 = E.eml_decomposed(x2, y2)
        out2.sum().backward()
        eml_error = max(
            maximum_absolute_error(out1.data, out2.data),
            maximum_absolute_error(x1.grad, x2.grad),
            maximum_absolute_error(y1.grad, y2.grad),
        )
        max_eml = max(max_eml, eml_error)
        ledger.add(
            "numpy_fused_eml_equivalence",
            f"seed={seed}",
            eml_error < 5e-12,
            metric=eml_error,
            threshold=5e-12,
        )

    # Checkpointing must preserve derivatives and dramatically reduce retained nodes.
    def block(z):
        for _ in range(25):
            z = np.tanh(0.97 * z + 0.03)
        return z

    rematerialized = checkpoint(block)
    rng = np.random.default_rng(991)
    x0 = rng.normal(size=64)
    direct_x = Tensor(x0.copy())
    direct_y = direct_x
    for _ in range(20):
        direct_y = block(direct_y)
    direct_y.sum().backward()

    checkpoint_x = Tensor(x0.copy())
    checkpoint_y = checkpoint_x
    for _ in range(20):
        checkpoint_y = rematerialized(checkpoint_y)
    checkpoint_y.sum().backward()
    checkpoint_error = maximum_absolute_error(direct_x.grad, checkpoint_x.grad)
    direct_nodes = direct_y.graph_size()
    checkpoint_nodes = checkpoint_y.graph_size()
    node_reduction = 1.0 - checkpoint_nodes / direct_nodes
    ledger.add(
        "numpy_checkpoint",
        "gradient_equivalence",
        checkpoint_error < 5e-12,
        metric=checkpoint_error,
        threshold=5e-12,
    )
    ledger.add(
        "numpy_checkpoint",
        "retained_node_reduction",
        node_reduction > 0.95,
        metric=node_reduction,
        threshold=0.95,
    )

    # Deep iterative traversal must not hit Python recursion limits.
    deep_x = Tensor(np.array(0.25))
    deep_y = deep_x
    depth = 25_000
    for _ in range(depth):
        deep_y = deep_y * 1.0000001 + 0.00001
    deep_y.backward()
    expected = 1.0000001**depth
    deep_error = abs(float(deep_x.grad) - expected)
    ledger.add(
        "numpy_deep_tape",
        f"depth={depth}",
        deep_error < 2e-9,
        metric=deep_error,
        threshold=2e-9,
        graph_nodes=deep_y.graph_size(),
    )

    return {
        "directional_cases": total_directional,
        "maximum_directional_error": max_directional,
        "maximum_jvp_vjp_adjoint_error": max_transpose,
        "maximum_jacrev_jacfwd_error": max_jacobian,
        "maximum_fused_eml_error": max_eml,
        "checkpoint": {
            "direct_nodes": direct_nodes,
            "checkpoint_nodes": checkpoint_nodes,
            "node_reduction_fraction": node_reduction,
            "gradient_error": checkpoint_error,
        },
        "deep_tape": {
            "depth": depth,
            "graph_nodes": deep_y.graph_size(),
            "gradient_error": deep_error,
        },
    }


def _build_eml_chain(width: int, depth: int, fused: bool):
    Tensor, _, _, _, _, _, _, E = _imports()
    x = Tensor(np.full(width, 0.15))
    denominator = Tensor(np.full(width, 1.7))
    value = x
    operation = E.eml if fused else E.eml_decomposed
    for _ in range(depth):
        value = operation(value * 0.01, denominator)
    loss = value.sum()
    loss.backward()
    return loss


def _vjp_reuse_case(width: int, cotangents: int, seed: int, reuse: bool):
    _, _, _, _, _, _, vjp, _ = _imports()
    rng = np.random.default_rng(seed)
    x = rng.normal(size=width)
    seeds = rng.normal(size=(cotangents, width))

    def function(z):
        return np.sin(z) * np.exp(0.2 * z) + np.log1p(z * z)

    if reuse:
        _, pullback = vjp(function, x)
        for seed_vector in seeds:
            pullback(seed_vector)
    else:
        for seed_vector in seeds:
            _, pullback = vjp(function, x)
            pullback(seed_vector)


def run_performance(config: dict[str, Any]) -> dict[str, Any]:
    settings = config["numpy"]
    repeats = int(settings["timing_repeats"])
    warmups = int(settings["timing_warmups"])
    fusion_rows: list[dict[str, Any]] = []
    for width in settings["eml_widths"]:
        for depth in settings["eml_depths"]:
            work = max(1, int(width) * int(depth))
            iterations = max(1, min(200, 150_000 // work))
            result = paired_benchmark(
                {
                    "decomposed": lambda w=width, d=depth: _build_eml_chain(w, d, False),
                    "fused": lambda w=width, d=depth: _build_eml_chain(w, d, True),
                },
                baseline="decomposed",
                warmups=warmups,
                repeats=repeats,
                iterations=iterations,
                seed=2026 + int(width) + int(depth),
            )
            fused_loss = _build_eml_chain(width, depth, True)
            decomposed_loss = _build_eml_chain(width, depth, False)
            fusion_rows.append(
                {
                    "width": int(width),
                    "depth": int(depth),
                    "fused_graph_nodes": fused_loss.graph_size(),
                    "decomposed_graph_nodes": decomposed_loss.graph_size(),
                    "node_reduction_fraction": 1.0
                    - fused_loss.graph_size() / decomposed_loss.graph_size(),
                    "timing": result,
                }
            )

    reuse_rows: list[dict[str, Any]] = []
    for width in settings["vjp_reuse_widths"]:
        for cotangents in settings["vjp_cotangents"]:
            result = paired_benchmark(
                {
                    "retrace": lambda w=width, c=cotangents: _vjp_reuse_case(
                        w, c, 404, False
                    ),
                    "reuse": lambda w=width, c=cotangents: _vjp_reuse_case(
                        w, c, 404, True
                    ),
                },
                baseline="retrace",
                warmups=max(1, warmups // 2),
                repeats=repeats,
                iterations=1,
                seed=3030 + int(width) + int(cotangents),
            )
            reuse_rows.append(
                {
                    "width": int(width),
                    "cotangents": int(cotangents),
                    "timing": result,
                }
            )

    return {"fused_eml_grid": fusion_rows, "reusable_vjp_grid": reuse_rows}
