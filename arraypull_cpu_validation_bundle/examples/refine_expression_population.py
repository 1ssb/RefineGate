#!/usr/bin/env python
"""Refine constants for a compact EML expression population."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

import arraypull as ap


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    alpha = 0.1
    programs = 2048 if device == "cuda" else 64
    X = torch.linspace(1.2, 2.1, 512, device=device).reshape(-1, 1)
    true_theta = torch.tensor(2.25, device=device)
    y = torch.exp(alpha * true_theta) - torch.log(X[:, 0])

    leaf_types = torch.tensor([[ap.LEAF_PARAMETER, ap.LEAF_VARIABLE]], dtype=torch.int8).repeat(programs, 1)
    leaf_indices = torch.zeros((programs, 2), dtype=torch.int16)
    parameters = 0.2 + 1.6 * torch.rand((programs, 4), generator=torch.Generator().manual_seed(0))
    forest = ap.ExpressionForest.from_eml(
        depth=1,
        leaf_types=leaf_types.to(device),
        leaf_indices=leaf_indices.to(device),
        parameters=parameters.to(device),
        alpha=alpha,
        variable_names=("x",),
    )

    refiner = ap.ConstantRefiner(method="auto", max_steps=16, optimizer_options={"adam_fallback_steps": 4})
    result = refiner.fit(expressions=forest, X=X, y=y)

    print("best_expression:", result.best_expression)
    print("best_loss:", result.best_loss)
    print("best_parameters:", result.best_parameters.detach().cpu().tolist())
    print("converged:", int(torch.sum(result.converged).detach().cpu()), "of", programs)
    print("invalid:", int(torch.sum(result.invalid).detach().cpu()), "of", programs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
