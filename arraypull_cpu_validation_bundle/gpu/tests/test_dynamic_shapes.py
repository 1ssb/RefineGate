from __future__ import annotations

import pytest
import torch

from gpu.kernels.eml_backward import triton_eml_tree
from validation.arraypull_backend import levelwise_eml_tree


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def test_odd_batch_size_forward_backward() -> None:
    leaves = (1.7 + 0.008 * torch.randn(32, 37, dtype=torch.float32)).to("cuda").requires_grad_(True)
    ref = levelwise_eml_tree(leaves, 5).sum()
    opt = triton_eml_tree(leaves, 5).sum()
    ref_grad = torch.autograd.grad(ref, leaves, retain_graph=True)[0]
    opt_grad = torch.autograd.grad(opt, leaves)[0]
    torch.cuda.synchronize()
    assert torch.max(torch.abs(ref_grad - opt_grad)).item() <= 1e-4


def test_zero_batch_dimension_returns_empty_output() -> None:
    leaves = torch.empty((8, 0), device="cuda", dtype=torch.float32, requires_grad=True)
    actual = triton_eml_tree(leaves, 3)
    assert tuple(actual.shape) == (0,)
