from __future__ import annotations

import pytest
import torch

from gpu.backend.compiler import ArrayPullGPUBackend, register_arraypull_backend
from validation.arraypull_backend import nodewise_eml_tree


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _leaves() -> torch.Tensor:
    return (1.7 + 0.008 * torch.randn(16, 11, dtype=torch.float32)).to("cuda").requires_grad_(True)


def test_backend_instance_rewrites_matched_region() -> None:
    backend = ArrayPullGPUBackend(strategy="per_level")
    leaves = _leaves()

    def fn(z):
        return nodewise_eml_tree(z, 4)

    compiled = torch.compile(fn, backend=backend, fullgraph=True)
    expected = fn(leaves)
    actual = compiled(leaves)
    torch.cuda.synchronize()
    assert backend.records
    assert backend.records[-1]["rewritten_regions"] == 1
    assert torch.max(torch.abs(actual - expected)).item() <= 2e-5


def test_named_backend_is_registerable() -> None:
    assert register_arraypull_backend()


def test_backend_falls_back_for_unmatched_graph() -> None:
    backend = ArrayPullGPUBackend()
    leaves = _leaves()

    def fn(z):
        return torch.sin(z[0]) + torch.cos(z[1])

    compiled = torch.compile(fn, backend=backend, fullgraph=True)
    expected = fn(leaves)
    actual = compiled(leaves)
    torch.cuda.synchronize()
    assert backend.records
    assert backend.records[-1]["rewritten_regions"] == 0
    assert torch.max(torch.abs(actual - expected)).item() <= 1e-6
