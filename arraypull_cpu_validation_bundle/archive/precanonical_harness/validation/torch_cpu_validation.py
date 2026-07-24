"""CPU validation of the PyTorch integration and balanced-tree pull-through idea.

This module separates four questions that are often conflated:

1. Is the EML custom operator correct under autograd and torch.func?
2. Does levelwise evaluation preserve values and derivatives?
3. Does a one-line ``torch.compile(..., backend=arraypull_backend)`` proof-of-
   concept recognize a balanced EML tree and replace scalar-style dispatch with
   levelwise tensor work?
4. Does it still win against TorchInductor rather than only eager PyTorch?

The backend matcher is intentionally narrow and auditable.  A successful result
is evidence for the transformation, not a claim that arbitrary Python programs
are already optimized.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import operator
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .common import (
    PROJECT_ROOT,
    bootstrap_interval,
    configure_threads,
    environment_snapshot,
    paired_ratio_report,
    paired_timings,
    robust_summary,
)

sys.path.insert(0, str(PROJECT_ROOT))

try:
    import torch
    from torch import Tensor
except ImportError:  # pragma: no cover - reported by main
    torch = None
    Tensor = Any


SCALE = 0.01


def nodewise_tree(leaves: Tensor, depth: int, scale: float = SCALE) -> Tensor:
    values = list(torch.unbind(leaves, dim=0))
    if len(values) != 2**depth:
        raise ValueError(f"depth {depth} expects {2**depth} leaves, got {len(values)}")
    for _ in range(depth):
        values = [
            torch.exp(scale * values[index]) - torch.log(values[index + 1])
            for index in range(0, len(values), 2)
        ]
    return values[0]


def levelwise_tree(leaves: Tensor, depth: int, scale: float = SCALE) -> Tensor:
    values = leaves
    if values.shape[0] != 2**depth:
        raise ValueError(f"depth {depth} expects {2**depth} leaves, got {values.shape[0]}")
    for _ in range(depth):
        values = torch.exp(scale * values[0::2]) - torch.log(values[1::2])
    return values[0]


class _LevelwiseTreeFunction(torch.autograd.Function):
    """One differentiation node with a direct levelwise reverse sweep."""

    @staticmethod
    def forward(leaves: Tensor, depth: int, scale: float) -> Tensor:
        values = leaves
        for _ in range(int(depth)):
            values = torch.exp(float(scale) * values[0::2]) - torch.log(values[1::2])
        return values[0]

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        leaves, depth, scale = inputs
        # Save only the original leaves.  The backward pass rematerializes the
        # level inputs, reducing retained tensors and preserving double backward.
        ctx.save_for_backward(leaves)
        ctx.depth = int(depth)
        ctx.scale = float(scale)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        (leaves,) = ctx.saved_tensors
        values = leaves
        levels: list[Tensor] = []
        for _ in range(ctx.depth):
            levels.append(values)
            values = torch.exp(ctx.scale * values[0::2]) - torch.log(values[1::2])
        grad = grad_output.unsqueeze(0)
        for values in reversed(levels):
            left = values[0::2]
            right = values[1::2]
            grad_left = grad * ctx.scale * torch.exp(ctx.scale * left)
            grad_right = -grad / right
            grad = torch.stack((grad_left, grad_right), dim=1).reshape_as(values)
        return grad, None, None


def operator_tree(leaves: Tensor, depth: int, scale: float = SCALE) -> Tensor:
    return _LevelwiseTreeFunction.apply(leaves, depth, scale)


def affine_nodewise_tree(leaves: Tensor, depth: int) -> Tensor:
    values = list(torch.unbind(leaves, dim=0))
    for _ in range(depth):
        values = [0.37 * values[index] + 0.63 * values[index + 1] for index in range(0, len(values), 2)]
    return values[0]


def affine_levelwise_tree(leaves: Tensor, depth: int) -> Tensor:
    values = leaves
    for _ in range(depth):
        values = 0.37 * values[0::2] + 0.63 * values[1::2]
    return values[0]


@dataclass
class Match:
    depth: int
    scale: float
    leaf_count: int
    call_nodes_before: int
    root: Any


class BalancedEMLTreeBackend:
    """Auditable proof-of-concept Dynamo backend for one balanced-tree pattern."""

    def __init__(self):
        self.matches: list[dict[str, Any]] = []
        self.rejections: list[str] = []

    @staticmethod
    def _single_output(graph_module):
        output = next(node for node in graph_module.graph.nodes if node.op == "output")
        value = output.args[0]
        if isinstance(value, (tuple, list)):
            if len(value) != 1:
                raise ValueError("backend expects one output")
            value = value[0]
        return value

    @staticmethod
    def _constant_and_node(args):
        if len(args) != 2:
            raise ValueError("multiplication must have two arguments")
        if isinstance(args[0], (float, int)):
            return float(args[0]), args[1]
        if isinstance(args[1], (float, int)):
            return float(args[1]), args[0]
        raise ValueError("tree scale must be a scalar constant")

    def _match(self, gm) -> Match:
        root_sum = self._single_output(gm)
        if root_sum.op != "call_method" or root_sum.target != "sum":
            raise ValueError("output must be root.sum()")
        root = root_sum.args[0]
        scales: list[float] = []

        def walk(node):
            if node.op == "call_function" and node.target is operator.getitem:
                source, index = node.args
                if source.op != "call_function" or source.target is not torch.unbind:
                    raise ValueError("leaf is not an item from torch.unbind")
                if not isinstance(index, int):
                    raise ValueError("leaf index must be static")
                return [index], 0
            if node.op != "call_function" or node.target is not operator.sub:
                raise ValueError(f"unexpected tree node {node.op}:{node.target}")
            exp_node, log_node = node.args
            if exp_node.op != "call_function" or exp_node.target is not torch.exp:
                raise ValueError("left branch must be exp(scale * child)")
            if log_node.op != "call_function" or log_node.target is not torch.log:
                raise ValueError("right branch must be log(child)")
            mul_node = exp_node.args[0]
            if mul_node.op != "call_function" or mul_node.target is not operator.mul:
                raise ValueError("exp input must be scalar multiplication")
            scale, left_child = self._constant_and_node(mul_node.args)
            scales.append(scale)
            right_child = log_node.args[0]
            left_indices, left_depth = walk(left_child)
            right_indices, right_depth = walk(right_child)
            if left_depth != right_depth:
                raise ValueError("tree is not balanced")
            if left_indices and right_indices and right_indices[0] != left_indices[-1] + 1:
                raise ValueError("tree leaves are not contiguous and ordered")
            return left_indices + right_indices, left_depth + 1

        indices, depth = walk(root)
        if indices != list(range(len(indices))):
            raise ValueError("tree does not consume every leaf exactly once in order")
        if len(indices) != 2**depth:
            raise ValueError("leaf count is not a complete balanced tree")
        if not scales or max(scales) - min(scales) > 1e-15:
            raise ValueError("tree does not use one common scale")
        call_nodes = sum(node.op in {"call_function", "call_method", "call_module"} for node in gm.graph.nodes)
        return Match(depth, scales[0], len(indices), int(call_nodes), root)

    def __call__(self, gm, example_inputs):
        try:
            match = self._match(gm)
        except Exception as exc:
            self.rejections.append(repr(exc))
            return gm.forward
        self.matches.append(
            {
                "depth": match.depth,
                "scale": match.scale,
                "leaf_count": match.leaf_count,
                "call_nodes_before": match.call_nodes_before,
                # Each level is expressed by slicing + exp + log + subtraction;
                # the Python loop is static.  This is a structural count, not an
                # Inductor kernel count.
                "conceptual_levelwise_call_nodes": 6 * match.depth + 2,
            }
        )

        depth = match.depth
        scale = match.scale

        def optimized(*args):
            leaves = args[0]
            result = levelwise_tree(leaves, depth, scale).sum()
            return (result,)

        return optimized


def make_leaves(depth: int, batch: int, dtype, seed: int) -> Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    leaves = 1.7 + 0.01 * torch.randn(2**depth, batch, generator=generator, dtype=dtype)
    return leaves.requires_grad_()


def _value_and_grad(fn: Callable[[Tensor], Tensor], leaves: Tensor):
    x = leaves.detach().clone().requires_grad_(True)
    value = fn(x)
    value.backward()
    return value.detach(), x.grad.detach()


def _call_for_timing(fn: Callable[[Tensor], Tensor], leaves: Tensor) -> Callable[[], None]:
    def call():
        leaves.grad = None
        loss = fn(leaves)
        loss.backward()
    return call


def _calibrated_inner_loops(functions: dict[str, Callable[[], None]], configured: int) -> int:
    if configured > 1:
        return configured
    once: list[float] = []
    for fn in functions.values():
        start = time.perf_counter()
        fn()
        once.append(time.perf_counter() - start)
    fastest = max(min(once), 1e-6)
    # Aim for roughly 5 ms for the fastest candidate, while preventing a large
    # eager baseline from making each sample excessively long.
    loops = int(math.ceil(0.005 / fastest))
    return max(1, min(100, loops))


def _autograd_graph_nodes(loss: Tensor) -> int:
    root = loss.grad_fn
    if root is None:
        return 0
    seen: set[int] = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        for child, _ in node.next_functions:
            if child is not None:
                stack.append(child)
    return len(seen)


def _saved_tensor_profile(fn: Callable[[Tensor], Tensor], leaves: Tensor) -> dict[str, int]:
    saved: list[tuple[int, int]] = []

    def pack(tensor):
        saved.append((int(tensor.numel()), int(tensor.element_size())))
        return tensor

    def unpack(tensor):
        return tensor

    x = leaves.detach().clone().requires_grad_(True)
    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        loss = fn(x)
        graph_nodes = _autograd_graph_nodes(loss)
        loss.backward()
    return {
        "saved_tensor_count": len(saved),
        "saved_elements": int(sum(n for n, _ in saved)),
        "saved_bytes": int(sum(n * size for n, size in saved)),
        "autograd_graph_nodes": int(graph_nodes),
    }


def operator_contract_cases(random_cases: int, seed: int, run_compile: bool, run_inductor: bool) -> dict[str, Any]:
    from pullback import torch as pt

    rng = np.random.default_rng(seed)
    categories: dict[str, dict[str, Any]] = {}

    # Dispatcher/fake/autograd/AOT contract.
    try:
        checks = pt.opcheck(device="cpu")
        opcheck_pass = all(value == "SUCCESS" for value in checks.values())
        categories["opcheck"] = {"passed": int(opcheck_pass), "total": 1, "details": checks}
    except Exception as exc:
        categories["opcheck"] = {"passed": 0, "total": 1, "error": repr(exc)}

    grad_pass = gradgrad_pass = transform_pass = vmap_pass = 0
    max_value_error = 0.0
    max_grad_error = 0.0
    failures: list[dict[str, Any]] = []
    for index in range(random_cases):
        rank = int(rng.integers(0, 4))
        shape = tuple(int(rng.integers(1, 5)) for _ in range(rank))
        y_shape = shape
        if rank >= 1 and index % 3 == 0:
            y_shape = (shape[-1],)
        x = torch.randn(shape or (), dtype=torch.float64, requires_grad=True)
        y = (torch.rand(y_shape or (), dtype=torch.float64) + 0.5).requires_grad_()
        try:
            # Analytic parity and broadcast gradients.
            got = pt.eml(x, y)
            ref = pt.eml_reference(x, y)
            weights = torch.randn_like(got)
            gx, gy = torch.autograd.grad(got, (x, y), weights, create_graph=True)
            rx, ry = torch.autograd.grad(ref, (x, y), weights, create_graph=True)
            value_error = float((got - ref).abs().max()) if got.numel() else 0.0
            grad_error = max(float((gx - rx).abs().max()), float((gy - ry).abs().max()))
            max_value_error = max(max_value_error, value_error)
            max_grad_error = max(max_grad_error, grad_error)

            if index < min(16, random_cases):
                grad_ok = torch.autograd.gradcheck(pt.eml, (x, y), eps=1e-6, atol=2e-5, rtol=2e-4)
                gradgrad_ok = torch.autograd.gradgradcheck(pt.eml, (x, y), eps=1e-6, atol=4e-5, rtol=4e-4)
                grad_pass += int(grad_ok)
                gradgrad_pass += int(gradgrad_ok)

            tx = torch.randn_like(x)
            ty = torch.randn_like(y)
            primal, tangent = torch.func.jvp(pt.eml, (x.detach(), y.detach()), (tx, ty))
            expected_tangent = tx * torch.exp(x.detach()) - ty / y.detach()
            expected_tangent = torch.broadcast_tensors(expected_tangent, primal)[0]
            _, pullback = torch.func.vjp(pt.eml, x.detach(), y.detach())
            pbx, pby = pullback(weights.detach())
            expected_pbx, expected_pby = torch.autograd.grad(
                pt.eml_reference(x, y), (x, y), weights, retain_graph=False
            )
            transform_ok = (
                torch.allclose(primal, ref.detach(), atol=1e-12, rtol=1e-12)
                and torch.allclose(tangent, expected_tangent, atol=2e-12, rtol=2e-12)
                and torch.allclose(pbx, expected_pbx, atol=2e-12, rtol=2e-12)
                and torch.allclose(pby, expected_pby, atol=2e-12, rtol=2e-12)
            )
            transform_pass += int(transform_ok)

            xb = torch.randn(3, *(shape or ()), dtype=torch.float64)
            yb = torch.rand(3, *(y_shape or ()), dtype=torch.float64) + 0.5
            vmapped = torch.vmap(pt.eml)(xb, yb)
            looped = torch.stack([pt.eml(xb[j], yb[j]) for j in range(3)])
            vmap_pass += int(torch.allclose(vmapped, looped, atol=1e-12, rtol=1e-12))
        except Exception as exc:
            if len(failures) < 20:
                failures.append({"index": index, "shape": shape, "y_shape": y_shape, "error": repr(exc)})

    grad_total = min(16, random_cases)
    categories["gradcheck"] = {"passed": grad_pass, "total": grad_total}
    categories["gradgradcheck"] = {"passed": gradgrad_pass, "total": grad_total}
    categories["torch_func"] = {"passed": transform_pass, "total": random_cases}
    categories["vmap"] = {"passed": vmap_pass, "total": random_cases}

    compile_details: dict[str, Any] = {"skipped": not run_compile}
    compile_pass = 0
    if run_compile:
        x = torch.randn(17, dtype=torch.float64, requires_grad=True)
        y = (torch.rand(17, dtype=torch.float64) + 0.5).requires_grad_()

        def workload(a, b):
            return (pt.eml(a, b) * torch.sin(a) + torch.log1p(b)).sum()

        backends = ["eager"] + (["inductor"] if run_inductor else [])
        compile_details = {"backends": {}}
        for backend in backends:
            try:
                torch._dynamo.reset()
                started = time.perf_counter()
                compiled = torch.compile(workload, backend=backend, fullgraph=True)
                cx = x.detach().clone().requires_grad_(True)
                cy = y.detach().clone().requires_grad_(True)
                value = compiled(cx, cy)
                value.backward()
                compile_seconds = time.perf_counter() - started
                rx = x.detach().clone().requires_grad_(True)
                ry = y.detach().clone().requires_grad_(True)
                reference = workload(rx, ry)
                reference.backward()
                ok = (
                    torch.allclose(value, reference, atol=1e-11, rtol=1e-11)
                    and torch.allclose(cx.grad, rx.grad, atol=1e-10, rtol=1e-10)
                    and torch.allclose(cy.grad, ry.grad, atol=1e-10, rtol=1e-10)
                )
                compile_pass += int(ok)
                compile_details["backends"][backend] = {"passed": bool(ok), "compile_and_first_run_seconds": compile_seconds}
            except Exception as exc:
                compile_details["backends"][backend] = {"passed": False, "error": repr(exc)}
        categories["torch_compile"] = {"passed": compile_pass, "total": len(backends), "details": compile_details}

    passed = sum(row["passed"] for row in categories.values())
    total = sum(row["total"] for row in categories.values())
    return {
        "categories": categories,
        "passed": passed,
        "total": total,
        "max_value_error": max_value_error,
        "max_gradient_error": max_grad_error,
        "failures": failures,
    }


def tree_correctness_cases(random_cases: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    passed = 0
    max_value_error = 0.0
    max_gradient_error = 0.0
    max_custom_gradient_error = 0.0
    failures: list[dict[str, Any]] = []
    for index in range(random_cases):
        depth = int(rng.integers(1, 9))
        batch = int(rng.integers(1, 33))
        dtype = torch.float64
        leaves = make_leaves(depth, batch, dtype, seed + index)
        try:
            reference_value, reference_grad = _value_and_grad(
                lambda z: nodewise_tree(z, depth).sum(), leaves
            )
            level_value, level_grad = _value_and_grad(
                lambda z: levelwise_tree(z, depth).sum(), leaves
            )
            custom_value, custom_grad = _value_and_grad(
                lambda z: operator_tree(z, depth).sum(), leaves
            )
            value_error = max(
                float((reference_value - level_value).abs()),
                float((reference_value - custom_value).abs()),
            )
            grad_error = float((reference_grad - level_grad).abs().max())
            custom_grad_error = float((reference_grad - custom_grad).abs().max())
            ok = value_error < 2e-11 and grad_error < 2e-11 and custom_grad_error < 2e-11
        except Exception as exc:
            value_error = grad_error = custom_grad_error = math.inf
            ok = False
            if len(failures) < 20:
                failures.append({"index": index, "depth": depth, "batch": batch, "error": repr(exc)})
        passed += int(ok)
        max_value_error = max(max_value_error, value_error)
        max_gradient_error = max(max_gradient_error, grad_error)
        max_custom_gradient_error = max(max_custom_gradient_error, custom_grad_error)

    # A small direct gradcheck of the entire custom tree.
    gradcheck_rows = []
    for depth in (1, 2, 3):
        leaves = make_leaves(depth, 2, torch.float64, seed + 1000 + depth)
        try:
            gc_ok = torch.autograd.gradcheck(
                lambda z: operator_tree(z, depth),
                (leaves,),
                eps=1e-6,
                atol=3e-5,
                rtol=3e-4,
            )
            ggc_ok = torch.autograd.gradgradcheck(
                lambda z: operator_tree(z, depth),
                (leaves,),
                eps=1e-6,
                atol=8e-5,
                rtol=8e-4,
            )
        except Exception as exc:
            gc_ok = ggc_ok = False
            failures.append({"gradcheck_depth": depth, "error": repr(exc)})
        gradcheck_rows.append({"depth": depth, "gradcheck": bool(gc_ok), "gradgradcheck": bool(ggc_ok)})
        passed += int(gc_ok) + int(ggc_ok)
    total = random_cases + 2 * len(gradcheck_rows)
    return {
        "passed": passed,
        "total": total,
        "max_value_error": max_value_error,
        "max_levelwise_gradient_error": max_gradient_error,
        "max_custom_gradient_error": max_custom_gradient_error,
        "custom_tree_gradchecks": gradcheck_rows,
        "failures": failures,
    }


def benchmark_tree_matrix(
    *,
    depths: list[int],
    batches: list[int],
    dtype_names: list[str],
    warmups: int,
    repeats: int,
    configured_inner_loops: int,
    seed: int,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for dtype_name in dtype_names:
        dtype = getattr(torch, dtype_name)
        atol = 3e-5 if dtype == torch.float32 else 2e-11
        rtol = 3e-5 if dtype == torch.float32 else 2e-11
        for batch in batches:
            for depth in depths:
                leaves = make_leaves(depth, batch, dtype, seed + depth * 10000 + batch)
                functions = {
                    "nodewise": _call_for_timing(lambda z, d=depth: nodewise_tree(z, d).sum(), leaves),
                    "levelwise": _call_for_timing(lambda z, d=depth: levelwise_tree(z, d).sum(), leaves),
                    "custom_operator": _call_for_timing(lambda z, d=depth: operator_tree(z, d).sum(), leaves),
                }
                inner_loops = _calibrated_inner_loops(functions, configured_inner_loops)
                timing = paired_timings(
                    functions,
                    warmups=warmups,
                    repeats=repeats,
                    inner_loops=inner_loops,
                    seed=seed + depth + batch,
                )
                node_samples = timing["samples_seconds"]["nodewise"]
                level_samples = timing["samples_seconds"]["levelwise"]
                op_samples = timing["samples_seconds"]["custom_operator"]

                ref_value, ref_grad = _value_and_grad(lambda z, d=depth: nodewise_tree(z, d).sum(), leaves)
                level_value, level_grad = _value_and_grad(lambda z, d=depth: levelwise_tree(z, d).sum(), leaves)
                op_value, op_grad = _value_and_grad(lambda z, d=depth: operator_tree(z, d).sum(), leaves)
                max_value_error = max(float((ref_value - level_value).abs()), float((ref_value - op_value).abs()))
                max_grad_error = max(float((ref_grad - level_grad).abs().max()), float((ref_grad - op_grad).abs().max()))

                # Structural control: the same batching transformation for a
                # simple affine tree, showing whether benefits are EML-specific.
                control_leaves = leaves.detach().clone().requires_grad_(True)
                control_functions = {
                    "nodewise": _call_for_timing(lambda z, d=depth: affine_nodewise_tree(z, d).sum(), control_leaves),
                    "levelwise": _call_for_timing(lambda z, d=depth: affine_levelwise_tree(z, d).sum(), control_leaves),
                }
                control_timing = paired_timings(
                    control_functions,
                    warmups=max(1, warmups // 2),
                    repeats=repeats,
                    inner_loops=inner_loops,
                    seed=seed + 300000 + depth + batch,
                )
                control_ratio = paired_ratio_report(
                    control_timing["samples_seconds"]["nodewise"],
                    control_timing["samples_seconds"]["levelwise"],
                    seed=seed + 400000 + depth,
                )

                rows.append(
                    {
                        "depth": depth,
                        "leaves": 2**depth,
                        "batch": batch,
                        "dtype": dtype_name,
                        "inner_loops": inner_loops,
                        "timing": timing,
                        "levelwise_speedup": paired_ratio_report(node_samples, level_samples, seed=seed + depth),
                        "custom_operator_speedup": paired_ratio_report(node_samples, op_samples, seed=seed + 1000 + depth),
                        "control_affine_speedup": control_ratio,
                        "max_value_error": max_value_error,
                        "max_gradient_error": max_grad_error,
                        "correct": bool(max_value_error <= atol + rtol * abs(float(ref_value)) and max_grad_error <= 10 * atol),
                    }
                )
                gc.collect()
    return {"rows": rows, "row_count": len(rows)}


def compile_tree_cases(
    *,
    depths: list[int],
    batches: list[int],
    warmups: int,
    repeats: int,
    seed: int,
    run_inductor: bool,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for batch in batches:
        for depth in depths:
            leaves = make_leaves(depth, batch, torch.float64, seed + depth * 100 + batch)

            def workload(z, d=depth):
                return nodewise_tree(z, d).sum()

            reference_value, reference_grad = _value_and_grad(workload, leaves)
            row: dict[str, Any] = {"depth": depth, "leaves": 2**depth, "batch": batch, "backends": {}}

            candidates: list[tuple[str, Any]] = []
            matcher = BalancedEMLTreeBackend()
            candidates.append(("arraypull_matcher", matcher))
            candidates.append(("dynamo_eager", "eager"))
            if run_inductor:
                candidates.append(("inductor", "inductor"))

            compiled_functions: dict[str, Callable[[Tensor], Tensor]] = {}
            for name, backend in candidates:
                try:
                    torch._dynamo.reset()
                    started = time.perf_counter()
                    compiled = torch.compile(workload, backend=backend, fullgraph=True)
                    x = leaves.detach().clone().requires_grad_(True)
                    value = compiled(x)
                    value.backward()
                    first_run_seconds = time.perf_counter() - started
                    value_error = float((value.detach() - reference_value).abs())
                    grad_error = float((x.grad - reference_grad).abs().max())
                    correct = value_error < 2e-11 and grad_error < 2e-11
                    row["backends"][name] = {
                        "available": True,
                        "correct": correct,
                        "compile_and_first_run_seconds": first_run_seconds,
                        "max_value_error": value_error,
                        "max_gradient_error": grad_error,
                    }
                    if name == "arraypull_matcher":
                        row["backends"][name]["matches"] = matcher.matches
                        row["backends"][name]["rejections"] = matcher.rejections
                    if correct:
                        compiled_functions[name] = compiled
                except Exception as exc:
                    row["backends"][name] = {"available": False, "correct": False, "error": repr(exc)}

            eager_call = _call_for_timing(workload, leaves)
            functions = {"eager_nodewise": eager_call}
            for name, fn in compiled_functions.items():
                functions[name] = _call_for_timing(fn, leaves)
            inner_loops = _calibrated_inner_loops(functions, 1)
            timing = paired_timings(
                functions,
                warmups=warmups,
                repeats=repeats,
                inner_loops=inner_loops,
                seed=seed + depth + batch,
            )
            row["steady_state_timing"] = timing
            row["inner_loops"] = inner_loops
            eager_samples = timing["samples_seconds"]["eager_nodewise"]
            for name in compiled_functions:
                row["backends"][name]["speedup_vs_eager"] = paired_ratio_report(
                    eager_samples,
                    timing["samples_seconds"][name],
                    seed=seed + 9000 + depth,
                )
            if "inductor" in compiled_functions and "arraypull_matcher" in compiled_functions:
                row["arraypull_vs_inductor"] = paired_ratio_report(
                    timing["samples_seconds"]["inductor"],
                    timing["samples_seconds"]["arraypull_matcher"],
                    seed=seed + 10000 + depth,
                )
            rows.append(row)
            gc.collect()
    return {"rows": rows, "row_count": len(rows)}


def memory_profile(depth: int, batch: int, seed: int) -> dict[str, Any]:
    leaves = make_leaves(depth, batch, torch.float64, seed)
    profiles = {
        "nodewise": _saved_tensor_profile(lambda z: nodewise_tree(z, depth).sum(), leaves),
        "levelwise": _saved_tensor_profile(lambda z: levelwise_tree(z, depth).sum(), leaves),
        "custom_operator": _saved_tensor_profile(lambda z: operator_tree(z, depth).sum(), leaves),
    }
    node = profiles["nodewise"]
    for name in ("levelwise", "custom_operator"):
        profiles[name]["saved_byte_reduction_vs_nodewise"] = (
            1.0 - profiles[name]["saved_bytes"] / node["saved_bytes"] if node["saved_bytes"] else 0.0
        )
        profiles[name]["graph_node_reduction_vs_nodewise"] = (
            1.0 - profiles[name]["autograd_graph_nodes"] / node["autograd_graph_nodes"]
            if node["autograd_graph_nodes"]
            else 0.0
        )
    return {"depth": depth, "leaves": 2**depth, "batch": batch, "profiles": profiles}


def run(config: dict[str, Any]) -> dict[str, Any]:
    if torch is None:
        return {"available": False, "error": "PyTorch is not installed", "passed": 0, "total": 0}
    configure_threads(int(config.get("threads", 1)))
    seed = int(config.get("seed", 2026))
    torch.manual_seed(seed)
    started = time.perf_counter()

    contracts = operator_contract_cases(
        int(config.get("torch_random_cases", 256)),
        seed,
        bool(config.get("run_torch_compile", True)),
        bool(config.get("run_inductor", True)),
    )
    tree_correctness = tree_correctness_cases(
        int(config.get("torch_random_cases", 256)), seed + 100
    )
    matrix = benchmark_tree_matrix(
        depths=[int(v) for v in config.get("torch_tree_depths", [3, 5, 7, 9])],
        batches=[int(v) for v in config.get("torch_tree_batches", [1, 64])],
        dtype_names=[str(v) for v in config.get("torch_dtypes", ["float64"])],
        warmups=int(config.get("benchmark_warmups", 3)),
        repeats=int(config.get("benchmark_repeats", 9)),
        configured_inner_loops=int(config.get("benchmark_inner_loops", 1)),
        seed=seed + 200,
    )
    compile_cases = {"skipped": True, "rows": [], "row_count": 0}
    if bool(config.get("run_torch_compile", True)):
        compile_cases = compile_tree_cases(
            depths=[int(v) for v in config.get("compile_depths", [5, 8])],
            batches=[int(v) for v in config.get("compile_batches", [64])],
            warmups=int(config.get("benchmark_warmups", 3)),
            repeats=int(config.get("benchmark_repeats", 9)),
            seed=seed + 300,
            run_inductor=bool(config.get("run_inductor", True)),
        )
    profile_depth = max(int(v) for v in config.get("torch_tree_depths", [8]))
    profile_depth = min(profile_depth, 10)
    memory = memory_profile(profile_depth, 64, seed + 400)

    benchmark_correct = sum(int(row["correct"]) for row in matrix["rows"])
    benchmark_total = len(matrix["rows"])
    compile_correct = 0
    compile_total = 0
    for row in compile_cases.get("rows", []):
        for backend in row["backends"].values():
            if backend.get("available"):
                compile_total += 1
                compile_correct += int(backend.get("correct", False))

    passed = contracts["passed"] + tree_correctness["passed"] + benchmark_correct + compile_correct
    total = contracts["total"] + tree_correctness["total"] + benchmark_total + compile_total
    return {
        "available": True,
        "environment": environment_snapshot(),
        "seed": seed,
        "operator_contracts": contracts,
        "tree_correctness": tree_correctness,
        "tree_benchmark_matrix": matrix,
        "compile_tree_cases": compile_cases,
        "memory_profile": memory,
        "passed": passed,
        "total": total,
        "elapsed_seconds": time.perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    result = run(config)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(0 if result.get("available") and result["passed"] == result["total"] else 1)


if __name__ == "__main__":
    main()
