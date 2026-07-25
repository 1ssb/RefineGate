#!/usr/bin/env python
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
from gpu.common import bootstrap_median_ci, randomized_cuda_benchmark
from gpu.kernels.eml_chunked import eml_chunk_backward, eml_tree_forward_chunked

from _benchlib import add_common_args, base_payload, make_leaves, require_cuda, write_result


def _raw_direct_value_and_grad(leaves: torch.Tensor, depth: int) -> tuple[torch.Tensor, torch.Tensor]:
    output, boundaries, plan = eml_tree_forward_chunked(
        leaves,
        depth,
        levels_per_kernel=min(depth, 5),
        save_boundaries=True,
    )
    cotangent = torch.ones_like(output).reshape(1, -1).contiguous()
    grad = cotangent
    for boundary, levels in zip(reversed(boundaries), reversed(plan)):
        grad = eml_chunk_backward(boundary, grad, int(levels))
    return output, grad


def _ratio(timing: dict, base: str, candidate: str) -> dict:
    base_samples = timing["timings_ms"][base]["samples"]
    cand_samples = timing["timings_ms"][candidate]["samples"]
    ratios = [b / c for b, c in zip(base_samples, cand_samples) if c > 0]
    return {
        "median": timing["timings_ms"][base]["median"] / timing["timings_ms"][candidate]["median"],
        "bootstrap_median_95pct": bootstrap_median_ci(ratios),
        "samples": ratios,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--forest-programs", type=int, default=64)
    parser.add_argument("--forest-samples", type=int, default=128)
    args = parser.parse_args()
    require_cuda()

    payload = base_payload("expression_program_overhead", args)
    leaves = make_leaves(args.depth, args.batch, torch.float32, seed=args.seed + 11, operator_name="eml")
    program = ap.ExpressionProgram.balanced_eml(args.depth, memory_policy="save_all")

    functions = {
        "raw_direct_value_and_grad": lambda: _raw_direct_value_and_grad(leaves, args.depth),
        "expression_program_value_and_grad": lambda: program.value_and_grad(leaves),
    }
    timing = randomized_cuda_benchmark(
        functions,
        baseline="raw_direct_value_and_grad",
        warmups=args.warmups,
        repeats=args.repeats,
        seed=args.seed,
    )

    gen = torch.Generator(device="cpu")
    gen.manual_seed(args.seed + 12)
    forest_leaves = (
        1.7
        + 0.008
        * torch.randn(
            args.forest_programs,
            1 << args.depth,
            args.forest_samples,
            generator=gen,
            dtype=torch.float32,
        )
    ).to("cuda")
    target = torch.sin(torch.linspace(0.0, 3.14, args.forest_samples, device="cuda"))
    forest = ap.ExpressionForest.balanced_eml(
        programs=args.forest_programs,
        depth=args.depth,
        memory_policy="save_all",
    )
    forest_timing = randomized_cuda_benchmark(
        {"expression_forest_mse_and_grad": lambda: forest.mse_and_grad(forest_leaves, target)},
        baseline="expression_forest_mse_and_grad",
        warmups=args.warmups,
        repeats=args.repeats,
        seed=args.seed + 1,
    )

    payload.update(
        {
            "program": {
                "depth": args.depth,
                "batch": args.batch,
                "timing": timing,
                "expression_program_over_raw_direct": _ratio(
                    timing, "raw_direct_value_and_grad", "expression_program_value_and_grad"
                ),
                "program_metadata": program.to_metadata(),
            },
            "forest": {
                "programs": args.forest_programs,
                "samples": args.forest_samples,
                "depth": args.depth,
                "timing": forest_timing,
                "forest_metadata": forest.to_metadata(),
            },
        }
    )
    path = write_result("expression_program_overhead", payload)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
