#!/usr/bin/env python
"""Benchmark compact ExpressionForest scoring and parameter gradients."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "subject") not in sys.path:
    sys.path.insert(0, str(ROOT / "subject"))

import torch

import arraypull as ap
from arraypull.kernels.fused_loss_grad import fused_eml_forest_mse_and_grad
from gpu.common import bootstrap_median_ci, randomized_cuda_benchmark

from _benchlib import add_common_args, base_payload, require_cuda, write_result


def _make_compact_forest(
    *,
    programs: int,
    depth: int,
    variables: int,
    parameter_slots: int,
    seed: int,
) -> ap.ExpressionForest:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    leaves = 1 << depth
    leaf_types = torch.empty((programs, leaves), dtype=torch.int8)
    leaf_indices = torch.zeros((programs, leaves), dtype=torch.int16)
    for leaf in range(leaves):
        if leaf % 2:
            leaf_types[:, leaf] = ap.LEAF_ONE
        else:
            choice = torch.randint(0, 2, (programs,), generator=gen)
            leaf_types[:, leaf] = torch.where(choice == 0, ap.LEAF_VARIABLE, ap.LEAF_PARAMETER).to(torch.int8)
        for program_index in range(programs):
            if int(leaf_types[program_index, leaf]) == ap.LEAF_VARIABLE:
                leaf_indices[program_index, leaf] = int(torch.randint(0, variables, (), generator=gen))
            elif int(leaf_types[program_index, leaf]) == ap.LEAF_PARAMETER:
                leaf_indices[program_index, leaf] = int(torch.randint(0, parameter_slots, (), generator=gen))
    params = 1.2 + 0.2 * torch.rand((programs, parameter_slots), generator=gen, dtype=torch.float32)
    return ap.ExpressionForest.from_eml(
        depth=depth,
        leaf_types=leaf_types.to("cuda"),
        leaf_indices=leaf_indices.to("cuda"),
        parameters=params.to("cuda"),
        variable_names=tuple(f"x{i}" for i in range(variables)),
    )


def _ratio(timing: dict, base: str, candidate: str) -> dict:
    base_samples = timing["timings_ms"][base]["samples"]
    cand_samples = timing["timings_ms"][candidate]["samples"]
    ratios = [b / c for b, c in zip(base_samples, cand_samples) if c > 0]
    return {
        "median": timing["timings_ms"][base]["median"] / timing["timings_ms"][candidate]["median"],
        "bootstrap_median_95pct": bootstrap_median_ci(ratios),
        "samples": ratios,
    }


def _throughput(median_ms: float, programs: int, samples: int, parameter_slots: int) -> dict[str, float]:
    seconds = median_ms / 1000.0
    return {
        "expressions_per_second": programs / seconds,
        "expression_sample_pairs_per_second": programs * samples / seconds,
        "parameter_gradients_per_second": programs * parameter_slots / seconds,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    parser.add_argument("--programs", type=int, default=512)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--variables", type=int, default=3)
    parser.add_argument("--parameters", type=int, default=4)
    parser.add_argument("--depth", type=int, default=5)
    args = parser.parse_args()
    require_cuda()

    forest = _make_compact_forest(
        programs=args.programs,
        depth=args.depth,
        variables=args.variables,
        parameter_slots=args.parameters,
        seed=args.seed,
    )
    gen = torch.Generator(device="cpu")
    gen.manual_seed(args.seed + 19)
    X = (1.25 + 0.25 * torch.rand((args.samples, args.variables), generator=gen, dtype=torch.float32)).to("cuda")
    y = torch.sin(X[:, 0]) + 0.1 * X[:, 1]
    materialized = forest._instantiate_leaves(X, forest.parameters)  # benchmark-only comparison
    materialized_forest = ap.ExpressionForest.balanced_eml(programs=args.programs, depth=args.depth, memory_policy="save_all")

    def raw_kernel():
        assert forest.leaf_types is not None and forest.leaf_indices is not None and forest.parameters is not None
        return fused_eml_forest_mse_and_grad(
            X,
            y,
            forest.leaf_types,
            forest.leaf_indices,
            forest.parameters,
            depth=args.depth,
            alpha=forest.ir.alpha,
        )[:2]

    functions = {
        "raw_fused_score_and_grad": raw_kernel,
        "expression_forest_mse_and_grad": lambda: forest.mse_and_grad(X, y),
        "materialized_leaf_direct_path": lambda: materialized_forest.mse_and_grad(materialized, y),
    }
    timing = randomized_cuda_benchmark(
        functions,
        baseline="raw_fused_score_and_grad",
        warmups=args.warmups,
        repeats=args.repeats,
        seed=args.seed,
    )
    torch.cuda.reset_peak_memory_stats()
    losses, gradients = forest.mse_and_grad(X, y)
    torch.cuda.synchronize()
    peak_allocated = int(torch.cuda.max_memory_allocated())
    payload = base_payload("expression_forest_scoring", args)
    payload.update(
        {
            "forest_metadata": forest.to_metadata(),
            "timing": timing,
            "public_over_raw": _ratio(timing, "raw_fused_score_and_grad", "expression_forest_mse_and_grad"),
            "raw_over_materialized": _ratio(timing, "materialized_leaf_direct_path", "raw_fused_score_and_grad"),
            "throughput": {
                name: _throughput(stats["median"], args.programs, args.samples, args.parameters)
                for name, stats in timing["timings_ms"].items()
            },
            "peak_allocated_bytes": peak_allocated,
            "result_check": {
                "finite_losses": int(torch.isfinite(losses).sum().detach().cpu()),
                "gradient_shape": list(gradients.shape),
                "best_loss": float(torch.min(losses).detach().cpu()),
            },
            "diagnostics": None if forest.last_diagnostics is None else forest.last_diagnostics.to_metadata(),
        }
    )
    path = write_result("expression_forest_scoring", payload)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

