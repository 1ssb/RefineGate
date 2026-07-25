"""Independent CPU validation for the PyTorch integration and ArrayPull rewrite.

The suite deliberately reports eager, levelwise, custom-pullback, one-line
Dynamo-backend, and TorchInductor results separately.  This prevents a large
speedup against eager dispatch from being misreported as a compiler SOTA gain.
"""

from __future__ import annotations

import contextlib
import gc
import math
import os
import statistics
import time
from typing import Any, Callable

import numpy as np

from .arraypull_backend import (
    ArrayPullBackend,
    custom_levelwise_eml_tree,
    levelwise_eml_tree,
    match_balanced_eml_tree,
    nodewise_eml_tree,
)
from .common import Ledger, paired_benchmark, robust_summary


def _torch():
    import torch

    return torch


def _pt():
    from pullback import torch as pt

    return pt


def _set_threads(count: int) -> None:
    torch = _torch()
    count = max(1, int(count))
    torch.set_num_threads(count)
    with contextlib.suppress(RuntimeError):
        torch.set_num_interop_threads(count)


def _make_leaves(depth: int, batch: int, dtype: Any, seed: int):
    torch = _torch()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    # A narrow positive distribution keeps all intermediate logarithm inputs
    # positive through deep alternating EML levels without clamping semantics.
    value = 1.7 + 0.008 * torch.randn(
        1 << int(depth), int(batch), generator=generator, dtype=dtype
    )
    return value.requires_grad_()


def _value_grad(function: Callable, leaves):
    x = leaves.detach().clone().requires_grad_(True)
    value = function(x)
    value.sum().backward()
    return value.detach(), x.grad.detach()


def _timed_call(function: Callable, leaves):
    def call():
        leaves.grad = None
        output = function(leaves)
        output.sum().backward()

    return call


def _calibrate_iterations(functions: dict[str, Callable[[], None]], work: int) -> int:
    # Structural cap first; one iteration for very large trees.
    cap = max(1, min(100, 120_000 // max(1, int(work))))
    durations = []
    for fn in functions.values():
        start = time.perf_counter()
        fn()
        durations.append(time.perf_counter() - start)
    fastest = max(min(durations), 1e-6)
    target = max(1, int(math.ceil(0.004 / fastest)))
    return max(1, min(cap, target))


def _graph_nodes(output) -> int:
    root = output.grad_fn
    if root is None:
        return 0
    # Keep the Function objects themselves alive.  Counting only ``id(node)``
    # can undercount because Python wrappers for C++ autograd nodes may be
    # reclaimed and their addresses reused during traversal.
    seen: set[Any] = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        for child, _ in node.next_functions:
            if child is not None:
                stack.append(child)
    return len(seen)


def _saved_profile(function: Callable, leaves) -> dict[str, int]:
    torch = _torch()
    packed: list[tuple[int, int]] = []

    def pack(tensor):
        packed.append((int(tensor.numel()), int(tensor.element_size())))
        return tensor

    def unpack(tensor):
        return tensor

    x = leaves.detach().clone().requires_grad_(True)
    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        output = function(x)
        graph_nodes = _graph_nodes(output.sum())
        output.sum().backward()
    return {
        "saved_tensor_count": len(packed),
        "saved_elements": sum(n for n, _ in packed),
        "saved_bytes": sum(n * size for n, size in packed),
        "autograd_graph_nodes": graph_nodes,
    }


def run_operator_contracts(config: dict[str, Any], ledger: Ledger) -> dict[str, Any]:
    torch = _torch()
    pt = _pt()
    rows: dict[str, Any] = {}

    try:
        details = pt.opcheck(device="cpu")
        success = all(value == "SUCCESS" for value in details.values())
    except Exception as exc:
        details = {"error": repr(exc)}
        success = False
    ledger.add("torch_operator", "torch.library.opcheck", success, metric=str(details), threshold="all SUCCESS")
    rows["opcheck"] = details

    max_value_error = 0.0
    max_gradient_error = 0.0
    transform_passed = 0
    transform_total = 0
    for seed in config["seeds"]:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(40_000 + int(seed))
        for case in range(8):
            m = 1 + case % 4
            n = 2 + (case * 3) % 7
            x = torch.randn(m, 1, dtype=torch.float64, generator=generator, requires_grad=True)
            y = (torch.rand(1, n, dtype=torch.float64, generator=generator) + 0.4).requires_grad_()
            weights = torch.randn(m, n, dtype=torch.float64, generator=generator)
            got = pt.eml(x, y)
            reference = pt.eml_reference(x, y)
            gx, gy = torch.autograd.grad(got, (x, y), weights, create_graph=True)
            rx, ry = torch.autograd.grad(reference, (x, y), weights, create_graph=True)
            value_error = float((got - reference).abs().max().detach())
            gradient_error = max(
                float((gx - rx).abs().max().detach()),
                float((gy - ry).abs().max().detach()),
            )
            max_value_error = max(max_value_error, value_error)
            max_gradient_error = max(max_gradient_error, gradient_error)

            tx, ty = torch.randn_like(x), torch.randn_like(y)
            primal, tangent = torch.func.jvp(pt.eml, (x.detach(), y.detach()), (tx, ty))
            expected_tangent = tx * torch.exp(x.detach()) - ty / y.detach()
            expected_tangent = torch.broadcast_to(expected_tangent, primal.shape)
            _, pullback = torch.func.vjp(pt.eml, x.detach(), y.detach())
            pbx, pby = pullback(weights)
            transform_ok = (
                torch.allclose(primal, reference.detach(), atol=2e-12, rtol=2e-12)
                and torch.allclose(tangent, expected_tangent, atol=3e-12, rtol=3e-12)
                and torch.allclose(pbx, rx.detach(), atol=3e-12, rtol=3e-12)
                and torch.allclose(pby, ry.detach(), atol=3e-12, rtol=3e-12)
            )
            transform_passed += int(transform_ok)
            transform_total += 1
            ledger.add(
                "torch_operator",
                f"seed={seed}:case={case}:value_gradient",
                value_error < 2e-12 and gradient_error < 3e-12,
                metric=max(value_error, gradient_error),
                threshold=3e-12,
            )
            ledger.add(
                "torch_transforms",
                f"seed={seed}:case={case}:jvp_vjp",
                transform_ok,
                metric=int(transform_ok),
                threshold=1,
            )

    gradchecks: list[dict[str, Any]] = []
    for shape_x, shape_y in (((2, 1), (1, 3)), ((3,), (3,)), ((), ())):
        x = torch.randn(shape_x, dtype=torch.float64, requires_grad=True)
        y = (torch.rand(shape_y, dtype=torch.float64) + 0.5).requires_grad_()
        try:
            first = bool(torch.autograd.gradcheck(pt.eml, (x, y), eps=1e-6, atol=2e-5, rtol=2e-4))
            second = bool(torch.autograd.gradgradcheck(pt.eml, (x, y), eps=1e-6, atol=5e-5, rtol=5e-4))
        except Exception as exc:
            first = second = False
            error = repr(exc)
        else:
            error = None
        gradchecks.append({"x_shape": shape_x, "y_shape": shape_y, "gradcheck": first, "gradgradcheck": second, "error": error})
        ledger.add("torch_operator", f"gradcheck:{shape_x}:{shape_y}", first, metric=int(first), threshold=1)
        ledger.add("torch_operator", f"gradgradcheck:{shape_x}:{shape_y}", second, metric=int(second), threshold=1)

    # vmap is tested independently because batching-rule failures can hide behind
    # successful pointwise gradients.
    xb = torch.randn(7, 5, dtype=torch.float64)
    yb = torch.rand(7, 5, dtype=torch.float64) + 0.5
    vmapped = torch.vmap(pt.eml)(xb, yb)
    looped = torch.stack([pt.eml(xb[i], yb[i]) for i in range(xb.shape[0])])
    vmap_error = float((vmapped - looped).abs().max())
    ledger.add("torch_transforms", "vmap", vmap_error < 2e-12, metric=vmap_error, threshold=2e-12)

    return {
        "max_value_error": max_value_error,
        "max_gradient_error": max_gradient_error,
        "transform_passed": transform_passed,
        "transform_total": transform_total,
        "gradchecks": gradchecks,
        "vmap_max_error": vmap_error,
        "opcheck": rows["opcheck"],
    }


def run_tree_correctness(config: dict[str, Any], ledger: Ledger) -> dict[str, Any]:
    torch = _torch()
    settings = config["torch"]
    max_value = 0.0
    max_gradient = 0.0
    rows: list[dict[str, Any]] = []
    for seed in config["seeds"]:
        for dtype_name in settings["dtypes"]:
            dtype = getattr(torch, dtype_name)
            tolerance = 8e-5 if dtype == torch.float32 else 3e-11
            for depth in settings["correctness_depths"]:
                batch = 3 + int(depth) % 5
                leaves = _make_leaves(int(depth), batch, dtype, 50_000 + int(seed) * 100 + int(depth))
                reference_value, reference_grad = _value_grad(
                    lambda z, d=int(depth): nodewise_eml_tree(z, d), leaves
                )
                level_value, level_grad = _value_grad(
                    lambda z, d=int(depth): levelwise_eml_tree(z, d), leaves
                )
                custom_value, custom_grad = _value_grad(
                    lambda z, d=int(depth): custom_levelwise_eml_tree(z, d), leaves
                )
                value_error = max(
                    float((reference_value - level_value).abs().max()),
                    float((reference_value - custom_value).abs().max()),
                )
                gradient_error = max(
                    float((reference_grad - level_grad).abs().max()),
                    float((reference_grad - custom_grad).abs().max()),
                )
                max_value = max(max_value, value_error)
                max_gradient = max(max_gradient, gradient_error)
                passed = value_error <= tolerance and gradient_error <= 10 * tolerance
                ledger.add(
                    "torch_tree_correctness",
                    f"seed={seed}:dtype={dtype_name}:depth={depth}",
                    passed,
                    metric=max(value_error, gradient_error),
                    threshold=10 * tolerance,
                )
                rows.append(
                    {
                        "seed": int(seed),
                        "dtype": dtype_name,
                        "depth": int(depth),
                        "batch": batch,
                        "max_value_error": value_error,
                        "max_gradient_error": gradient_error,
                    }
                )

    # Whole-tree first- and second-order checks for the rematerializing pullback.
    higher_order: list[dict[str, Any]] = []
    for depth in (1, 2, 3):
        leaves = _make_leaves(depth, 2, torch.float64, 60_000 + depth)
        try:
            first = bool(
                torch.autograd.gradcheck(
                    lambda z, d=depth: custom_levelwise_eml_tree(z, d),
                    (leaves,), eps=1e-6, atol=4e-5, rtol=4e-4
                )
            )
            second = bool(
                torch.autograd.gradgradcheck(
                    lambda z, d=depth: custom_levelwise_eml_tree(z, d),
                    (leaves,), eps=1e-6, atol=1e-4, rtol=1e-3
                )
            )
        except Exception as exc:
            first = second = False
            error = repr(exc)
        else:
            error = None
        higher_order.append({"depth": depth, "gradcheck": first, "gradgradcheck": second, "error": error})
        ledger.add("torch_tree_correctness", f"custom_gradcheck:depth={depth}", first, metric=int(first), threshold=1)
        ledger.add("torch_tree_correctness", f"custom_gradgradcheck:depth={depth}", second, metric=int(second), threshold=1)

    return {
        "rows": rows,
        "maximum_value_error": max_value,
        "maximum_gradient_error": max_gradient,
        "higher_order": higher_order,
    }


def _negative_workloads(torch):
    def affine(leaves):
        values = [leaves[i] for i in range(8)]
        for _ in range(3):
            values = [0.4 * values[i] + 0.6 * values[i + 1] for i in range(0, len(values), 2)]
        return values[0]

    def heterogeneous(leaves):
        values = [leaves[i] for i in range(8)]
        for level in range(3):
            alpha = 0.01 if level != 1 else 0.02
            values = [torch.exp(alpha * values[i]) - torch.log(values[i + 1]) for i in range(0, len(values), 2)]
        return values[0]

    def extra_operation(leaves):
        return nodewise_eml_tree(leaves, 3) + 0.0

    def unbalanced(leaves):
        left = torch.exp(0.01 * leaves[0]) - torch.log(leaves[1])
        right_a = torch.exp(0.01 * leaves[2]) - torch.log(leaves[3])
        right_b = torch.exp(0.01 * right_a) - torch.log(leaves[4])
        return torch.exp(0.01 * left) - torch.log(right_b)

    def shared(leaves):
        shared_node = torch.exp(0.01 * leaves[0]) - torch.log(leaves[1])
        return torch.exp(0.01 * shared_node) - torch.log(shared_node)

    return {
        "affine_non_eml": (affine, 8),
        "heterogeneous_alpha": (heterogeneous, 8),
        "extra_operation": (extra_operation, 8),
        "unbalanced": (unbalanced, 5),
        "shared_subgraph": (shared, 2),
    }


def run_backend_contract(config: dict[str, Any], ledger: Ledger) -> dict[str, Any]:
    torch = _torch()
    settings = config["torch"]
    rows: list[dict[str, Any]] = []
    positive_depths = sorted(set(int(d) for d in settings["correctness_depths"]))
    for depth in positive_depths:
        leaves = _make_leaves(depth, 7, torch.float64, 70_000 + depth)

        def workload(z, d=depth):
            return nodewise_eml_tree(z, d)

        backend = ArrayPullBackend()
        try:
            torch._dynamo.reset()
            compiled = torch.compile(workload, backend=backend, fullgraph=True)
            reference_value, reference_grad = _value_grad(workload, leaves)
            compiled_value, compiled_grad = _value_grad(compiled, leaves)
            value_error = float((reference_value - compiled_value).abs().max())
            grad_error = float((reference_grad - compiled_grad).abs().max())
            matched = bool(backend.records and backend.records[-1].matched)
            passed = matched and value_error < 3e-11 and grad_error < 3e-11
            record = backend.records[-1] if backend.records else None
        except Exception as exc:
            passed = matched = False
            value_error = grad_error = math.inf
            record = None
            error = repr(exc)
        else:
            error = None
        ledger.add(
            "arraypull_backend",
            f"positive_depth={depth}",
            passed,
            metric=max(value_error, grad_error),
            threshold=3e-11,
            matched=matched,
        )
        rows.append(
            {
                "kind": "positive",
                "depth": depth,
                "matched": matched,
                "max_value_error": value_error,
                "max_gradient_error": grad_error,
                "record": None if record is None else record.__dict__,
                "error": error,
            }
        )

    if settings.get("negative_controls", True):
        for name, (workload, leaves_count) in _negative_workloads(torch).items():
            leaves = (1.7 + 0.005 * torch.randn(leaves_count, 7, dtype=torch.float64)).requires_grad_()
            backend = ArrayPullBackend()
            try:
                torch._dynamo.reset()
                compiled = torch.compile(workload, backend=backend, fullgraph=True)
                reference_value, reference_grad = _value_grad(workload, leaves)
                compiled_value, compiled_grad = _value_grad(compiled, leaves)
                matched = bool(backend.records and backend.records[-1].matched)
                error_value = float((reference_value - compiled_value).abs().max())
                error_grad = float((reference_grad - compiled_grad).abs().max())
                passed = (not matched) and error_value < 3e-11 and error_grad < 3e-11
                reason = backend.records[-1].reason if backend.records else "no record"
                error = None
            except Exception as exc:
                passed = False
                matched = False
                error_value = error_grad = math.inf
                reason = "exception"
                error = repr(exc)
            ledger.add(
                "arraypull_backend_negative",
                name,
                passed,
                metric=int(matched),
                threshold=0,
                reason=reason,
            )
            rows.append(
                {
                    "kind": "negative",
                    "name": name,
                    "matched": matched,
                    "reason": reason,
                    "max_value_error": error_value,
                    "max_gradient_error": error_grad,
                    "error": error,
                }
            )
    return {"rows": rows}


def run_performance(config: dict[str, Any], ledger: Ledger) -> dict[str, Any]:
    torch = _torch()
    settings = config["torch"]
    repeats = int(settings["timing_repeats"])
    warmups = int(settings["timing_warmups"])
    rows: list[dict[str, Any]] = []

    original_threads = torch.get_num_threads()
    for threads in settings["threads"]:
        _set_threads(int(threads))
        for dtype_name in settings["dtypes"]:
            dtype = getattr(torch, dtype_name)
            tolerance = 8e-5 if dtype == torch.float32 else 3e-11
            for batch in settings["batches"]:
                for depth in settings["benchmark_depths"]:
                    depth, batch = int(depth), int(batch)
                    leaves = _make_leaves(depth, batch, dtype, 80_000 + depth * 1000 + batch + int(threads))
                    node_fn = lambda z, d=depth: nodewise_eml_tree(z, d)
                    level_fn = lambda z, d=depth: levelwise_eml_tree(z, d)
                    custom_fn = lambda z, d=depth: custom_levelwise_eml_tree(z, d)

                    backend = ArrayPullBackend()
                    try:
                        torch._dynamo.reset()
                        pullthrough_fn = torch.compile(node_fn, backend=backend, fullgraph=True)
                        # Force trace before timing.
                        pv, pg = _value_grad(pullthrough_fn, leaves)
                        rv, rg = _value_grad(node_fn, leaves)
                        pullthrough_correct = (
                            float((pv - rv).abs().max()) <= tolerance
                            and float((pg - rg).abs().max()) <= 10 * tolerance
                            and bool(backend.records and backend.records[-1].matched)
                        )
                    except Exception as exc:
                        pullthrough_fn = None
                        pullthrough_correct = False
                        pullthrough_error = repr(exc)
                    else:
                        pullthrough_error = None

                    functions = {
                        "nodewise": _timed_call(node_fn, leaves),
                        "levelwise": _timed_call(level_fn, leaves),
                        "custom_pullback": _timed_call(custom_fn, leaves),
                    }
                    if pullthrough_fn is not None:
                        functions["one_line_backend"] = _timed_call(pullthrough_fn, leaves)
                    iterations = _calibrate_iterations(functions, (1 << depth) * batch)
                    timing = paired_benchmark(
                        functions,
                        baseline="nodewise",
                        warmups=warmups,
                        repeats=repeats,
                        iterations=iterations,
                        seed=90_000 + depth * 100 + batch + int(threads),
                    )

                    reference_value, reference_grad = _value_grad(node_fn, leaves)
                    level_value, level_grad = _value_grad(level_fn, leaves)
                    custom_value, custom_grad = _value_grad(custom_fn, leaves)
                    value_error = max(
                        float((reference_value - level_value).abs().max()),
                        float((reference_value - custom_value).abs().max()),
                    )
                    grad_error = max(
                        float((reference_grad - level_grad).abs().max()),
                        float((reference_grad - custom_grad).abs().max()),
                    )
                    correctness = value_error <= tolerance and grad_error <= 10 * tolerance and pullthrough_correct
                    ledger.add(
                        "torch_performance_correctness",
                        f"threads={threads}:dtype={dtype_name}:batch={batch}:depth={depth}",
                        correctness,
                        metric=max(value_error, grad_error),
                        threshold=10 * tolerance,
                    )
                    rows.append(
                        {
                            "threads": int(threads),
                            "dtype": dtype_name,
                            "batch": batch,
                            "depth": depth,
                            "leaves": 1 << depth,
                            "iterations_per_sample": iterations,
                            "max_value_error": value_error,
                            "max_gradient_error": grad_error,
                            "pullthrough_correct": pullthrough_correct,
                            "pullthrough_error": pullthrough_error,
                            "backend_record": backend.records[-1].__dict__ if backend.records else None,
                            "timing": timing,
                        }
                    )
                    gc.collect()
    _set_threads(original_threads)

    # Inductor is expensive to compile, so use a focused crossover grid rather
    # than quietly excluding it or multiplying compile costs across every row.
    inductor_rows: list[dict[str, Any]] = []
    if settings.get("run_inductor", False):
        _set_threads(int(settings["threads"][0]))
        candidate_depths = [
            int(d) for d in settings["benchmark_depths"]
            if int(d) <= int(settings.get("inductor_max_depth", max(settings["benchmark_depths"])))
        ]
        batches = sorted(int(b) for b in settings["batches"])
        selected_batch = batches[len(batches) // 2]
        for depth in candidate_depths:
            leaves = _make_leaves(depth, selected_batch, torch.float64, 100_000 + depth)
            node_fn = lambda z, d=depth: nodewise_eml_tree(z, d)
            level_fn = lambda z, d=depth: levelwise_eml_tree(z, d)
            entry: dict[str, Any] = {"depth": depth, "batch": selected_batch, "backends": {}}
            compiled: dict[str, Callable] = {}
            for name, function in (("nodewise_inductor", node_fn), ("levelwise_inductor", level_fn)):
                try:
                    torch._dynamo.reset()
                    start = time.perf_counter()
                    candidate = torch.compile(function, backend="inductor", fullgraph=True)
                    value, gradient = _value_grad(candidate, leaves)
                    compile_first = time.perf_counter() - start
                    ref_value, ref_gradient = _value_grad(function, leaves)
                    error = max(
                        float((value - ref_value).abs().max()),
                        float((gradient - ref_gradient).abs().max()),
                    )
                    correct = error < 3e-10
                    if correct:
                        compiled[name] = candidate
                    entry["backends"][name] = {
                        "available": True,
                        "correct": correct,
                        "max_error": error,
                        "compile_and_first_run_seconds": compile_first,
                    }
                except Exception as exc:
                    entry["backends"][name] = {"available": False, "correct": False, "error": repr(exc)}
            if compiled:
                functions = {"eager_nodewise": _timed_call(node_fn, leaves)}
                functions.update({name: _timed_call(fn, leaves) for name, fn in compiled.items()})
                iterations = _calibrate_iterations(functions, (1 << depth) * selected_batch)
                entry["steady_state"] = paired_benchmark(
                    functions,
                    baseline="eager_nodewise",
                    warmups=warmups,
                    repeats=repeats,
                    iterations=iterations,
                    seed=110_000 + depth,
                )
            all_available_correct = all(
                value.get("correct", False) for value in entry["backends"].values()
            )
            ledger.add(
                "torch_inductor",
                f"depth={depth}:batch={selected_batch}",
                all_available_correct,
                metric=int(all_available_correct),
                threshold=1,
            )
            inductor_rows.append(entry)
        _set_threads(original_threads)

    max_depth = min(10, max(int(d) for d in settings["benchmark_depths"]))
    memory_leaves = _make_leaves(max_depth, 64, torch.float64, 120_000)
    profiles = {
        "nodewise": _saved_profile(lambda z: nodewise_eml_tree(z, max_depth), memory_leaves),
        "levelwise": _saved_profile(lambda z: levelwise_eml_tree(z, max_depth), memory_leaves),
        "custom_pullback": _saved_profile(lambda z: custom_levelwise_eml_tree(z, max_depth), memory_leaves),
    }
    baseline = profiles["nodewise"]
    for name in ("levelwise", "custom_pullback"):
        profiles[name]["saved_byte_reduction_vs_nodewise"] = 1.0 - profiles[name]["saved_bytes"] / max(1, baseline["saved_bytes"])
        profiles[name]["autograd_node_reduction_vs_nodewise"] = 1.0 - profiles[name]["autograd_graph_nodes"] / max(1, baseline["autograd_graph_nodes"])

    return {
        "rows": rows,
        "inductor_rows": inductor_rows,
        "memory_profile": {"depth": max_depth, "batch": 64, "profiles": profiles},
    }


def run(config: dict[str, Any], ledger: Ledger) -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        ledger.add("torch", "pytorch_available", False, metric="unavailable", threshold="installed")
        return {"available": False}
    started = time.perf_counter()
    result = {
        "available": True,
        "torch_version": torch.__version__,
        "cpu_threads_initial": torch.get_num_threads(),
        "operator_contracts": run_operator_contracts(config, ledger),
        "tree_correctness": run_tree_correctness(config, ledger),
        "backend_contract": run_backend_contract(config, ledger),
        "performance": run_performance(config, ledger),
    }
    result["elapsed_seconds"] = time.perf_counter() - started
    return result
