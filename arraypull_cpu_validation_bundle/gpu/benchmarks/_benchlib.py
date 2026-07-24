"""Benchmark utilities for GPU ArrayPull scripts."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "subject") not in sys.path:
    sys.path.insert(0, str(ROOT / "subject"))

import torch

from gpu.backend.compiler import ArrayPullGPUBackend
from gpu.common import environment_snapshot, randomized_cuda_benchmark, utc_stamp, write_json
from gpu.kernels.eml_backward import triton_eml_tree
from gpu.kernels.generic_binary_backward import triton_generic_tree
from validation.arraypull_backend import custom_levelwise_eml_tree, levelwise_eml_tree, nodewise_eml_tree

OperatorName = str


def require_cuda() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for GPU benchmarks")


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--quick", action="store_true", help="Run a minimal local smoke grid")
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)


def make_leaves(
    depth: int,
    batch: int,
    dtype: torch.dtype,
    *,
    seed: int,
    noncontiguous: bool = False,
    operator_name: OperatorName = "eml",
) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    width = batch * 2 if noncontiguous else batch
    if operator_name == "eml":
        values = 1.7 + 0.008 * torch.randn(1 << depth, width, generator=generator, dtype=dtype)
    elif operator_name == "mul":
        values = 0.99 + 0.002 * torch.randn(1 << depth, width, generator=generator, dtype=dtype)
    else:
        values = 0.01 * torch.randn(1 << depth, width, generator=generator, dtype=dtype)
    values = values.to("cuda")
    if noncontiguous:
        values = values[:, ::2]
    return values.requires_grad_(True)


def nodewise_generic_tree(
    leaves: torch.Tensor,
    depth: int,
    *,
    operator_name: OperatorName,
    alpha: float = 0.01,
    beta: float = 1.0,
) -> torch.Tensor:
    if operator_name == "eml":
        return nodewise_eml_tree(leaves, depth, alpha=alpha)
    values = [leaves[i] for i in range(1 << int(depth))]
    for _ in range(int(depth)):
        next_values = []
        for i in range(0, len(values), 2):
            left, right = values[i], values[i + 1]
            if operator_name == "add":
                next_values.append(left + right)
            elif operator_name == "mul":
                next_values.append(left * right)
            elif operator_name == "logaddexp":
                next_values.append(torch.logaddexp(left, right))
            elif operator_name == "affine_sigmoid":
                next_values.append(alpha * left + beta * right + torch.sigmoid(left))
            else:
                raise ValueError(f"unsupported operator {operator_name!r}")
        values = next_values
    return values[0]


def levelwise_generic_tree(
    leaves: torch.Tensor,
    depth: int,
    *,
    operator_name: OperatorName,
    alpha: float = 0.01,
    beta: float = 1.0,
) -> torch.Tensor:
    if operator_name == "eml":
        return levelwise_eml_tree(leaves, depth, alpha=alpha)
    values = leaves
    for _ in range(int(depth)):
        left, right = values[0::2], values[1::2]
        if operator_name == "add":
            values = left + right
        elif operator_name == "mul":
            values = left * right
        elif operator_name == "logaddexp":
            values = torch.logaddexp(left, right)
        elif operator_name == "affine_sigmoid":
            values = alpha * left + beta * right + torch.sigmoid(left)
        else:
            raise ValueError(f"unsupported operator {operator_name!r}")
    return values[0]


def step(function: Callable[[torch.Tensor], torch.Tensor], leaves: torch.Tensor) -> None:
    x = leaves.detach().clone().requires_grad_(True)
    output = function(x)
    output.sum().backward()


def value_grad(function: Callable[[torch.Tensor], torch.Tensor], leaves: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = leaves.detach().clone().requires_grad_(True)
    output = function(x)
    output.sum().backward()
    torch.cuda.synchronize()
    return output.detach(), x.grad.detach()


def compile_with_timing(function: Callable, *, backend, sample: torch.Tensor) -> tuple[Callable | None, dict]:
    try:
        torch._dynamo.reset()
        started = time.perf_counter()
        compiled = torch.compile(function, backend=backend, fullgraph=True)
        value_grad(compiled, sample)
        elapsed = time.perf_counter() - started
        record = {
            "available": True,
            "compile_and_first_run_seconds": elapsed,
        }
        if isinstance(backend, ArrayPullGPUBackend) and backend.records:
            record["arraypull_record"] = backend.records[-1]
        return compiled, record
    except Exception as exc:
        return None, {"available": False, "error": repr(exc)}


def write_result(kind: str, payload: dict) -> Path:
    run_id = payload.setdefault("run_id", utc_stamp(kind))
    path = ROOT / "gpu" / "results" / "raw" / f"{kind}_{run_id}.json"
    write_json(path, payload)
    return path


def benchmark_function_set(
    functions: dict[str, Callable[[torch.Tensor], torch.Tensor]],
    leaves: torch.Tensor,
    *,
    baseline: str,
    warmups: int,
    repeats: int,
    seed: int,
) -> dict:
    wrapped = {name: (lambda fn=fn: step(fn, leaves)) for name, fn in functions.items()}
    return randomized_cuda_benchmark(wrapped, baseline=baseline, warmups=warmups, repeats=repeats, seed=seed)


def base_payload(kind: str, args) -> dict:
    return {
        "run_id": utc_stamp(kind),
        "arguments": vars(args),
        "environment": environment_snapshot(),
    }
