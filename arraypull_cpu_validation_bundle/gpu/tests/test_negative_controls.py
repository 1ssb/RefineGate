from __future__ import annotations

import pytest
import torch

from gpu.backend.matcher import find_eml_regions


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def test_matcher_rejects_heterogeneous_alpha() -> None:
    def fn(leaves):
        left = torch.exp(0.01 * leaves[0]) - torch.log(leaves[1])
        right = torch.exp(0.02 * leaves[2]) - torch.log(leaves[3])
        return torch.exp(0.01 * left) - torch.log(right)

    gm = torch.fx.symbolic_trace(fn)
    assert find_eml_regions(gm) == []


def test_matcher_accepts_region_inside_larger_graph() -> None:
    def fn(leaves):
        values = [leaves[i] for i in range(8)]
        for _ in range(3):
            values = [
                torch.exp(0.01 * values[i]) - torch.log(values[i + 1])
                for i in range(0, len(values), 2)
            ]
        return values[0] + leaves[0] * 0.0

    gm = torch.fx.symbolic_trace(fn)
    regions = find_eml_regions(gm)
    assert len(regions) == 1
    assert regions[0].depth == 3
