#!/usr/bin/env python
"""Fit constants for a compact EML expression forest."""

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
    dtype = torch.float32
    X = torch.linspace(1.2, 2.0, 256, device=device, dtype=dtype).reshape(-1, 1)
    alpha = 0.1
    true_theta = torch.tensor(2.25, device=device, dtype=dtype)
    y = torch.exp(alpha * true_theta) - torch.log(X[:, 0])

    forest = ap.ExpressionForest.from_eml(
        depth=1,
        leaf_types=torch.tensor([[ap.LEAF_PARAMETER, ap.LEAF_VARIABLE]], device=device, dtype=torch.int8),
        leaf_indices=torch.tensor([[0, 0]], device=device, dtype=torch.int16),
        parameters=torch.tensor([[0.5]], device=device, dtype=dtype),
        alpha=alpha,
        variable_names=("x",),
    )
    result = forest.search(X, y, constant_steps=100, lr=0.2)
    print("best_expression:", result.best_expression)
    print("best_loss:", result.best_loss)
    print("best_parameters:", result.best_parameters.detach().cpu().tolist())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

