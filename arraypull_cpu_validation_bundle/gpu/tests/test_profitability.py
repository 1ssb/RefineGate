from __future__ import annotations

import pytest
import torch

from gpu.backend.compiler import ArrayPullGPUBackend
from validation.arraypull_backend import nodewise_eml_tree


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _leaves(depth: int, batch: int) -> torch.Tensor:
    return (1.7 + 0.008 * torch.randn(1 << depth, batch, device="cuda")).requires_grad_(True)


def test_auto_profitability_rejects_tiny_batch() -> None:
    backend = ArrayPullGPUBackend(strategy="auto")

    def fn(z):
        return nodewise_eml_tree(z, 4)

    compiled = torch.compile(fn, backend=backend, fullgraph=True)
    compiled(_leaves(4, 11)).sum().backward()
    torch.cuda.synchronize()
    record = backend.records[-1]
    assert record["matched_regions"] == 1
    assert record["rewritten_regions"] == 0
    assert "auto rewrite disabled" in record["regions"][0]["decision"]["reason"]


def test_auto_profitability_rejects_until_calibration_enables_rewrite() -> None:
    backend = ArrayPullGPUBackend(strategy="auto")

    def fn(z):
        return nodewise_eml_tree(z, 5)

    compiled = torch.compile(fn, backend=backend, fullgraph=True)
    compiled(_leaves(5, 128)).sum().backward()
    torch.cuda.synchronize()
    decision = backend.records[-1]["regions"][0]["decision"]
    assert backend.records[-1]["rewritten_regions"] == 0
    assert decision["strategy"] == "none"
    assert "auto rewrite disabled" in decision["reason"]


def test_forced_none_leaves_matched_region_unrewritten() -> None:
    backend = ArrayPullGPUBackend(strategy="none")

    def fn(z):
        return nodewise_eml_tree(z, 5)

    compiled = torch.compile(fn, backend=backend, fullgraph=True)
    compiled(_leaves(5, 128))
    torch.cuda.synchronize()
    assert backend.records[-1]["matched_regions"] == 1
    assert backend.records[-1]["rewritten_regions"] == 0
