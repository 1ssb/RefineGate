from __future__ import annotations

import pytest
import torch

from gpu.kernels.eml_backward import triton_eml_tree
from validation.arraypull_backend import levelwise_eml_tree


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _value_grad(function, leaves: torch.Tensor):
    x = leaves.detach().clone().requires_grad_(True)
    y = function(x)
    y.sum().backward()
    torch.cuda.synchronize()
    return y.detach(), x.grad.detach()


def _leaves(depth: int, batch: int, dtype: torch.dtype) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(3000 + depth * 31 + batch)
    return (1.7 + 0.008 * torch.randn(1 << depth, batch, generator=gen, dtype=dtype)).to("cuda")


@pytest.mark.parametrize("save_mode", ["recompute", "saved"])
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-4), (torch.float64, 5e-9)])
@pytest.mark.parametrize("depth,batch", [(2, 5), (5, 64), (8, 129)])
def test_triton_eml_backward_matches_levelwise(save_mode: str, dtype: torch.dtype, tol: float, depth: int, batch: int) -> None:
    leaves = _leaves(depth, batch, dtype)
    ref = lambda z: levelwise_eml_tree(z, depth)
    opt = lambda z: triton_eml_tree(z, depth, save_mode=save_mode)
    _, ref_grad = _value_grad(ref, leaves)
    _, opt_grad = _value_grad(opt, leaves)
    assert torch.max(torch.abs(ref_grad - opt_grad)).item() <= tol


def test_triton_eml_dynamic_batch_sizes() -> None:
    for batch in [1, 2, 31, 256]:
        leaves = _leaves(4, batch, torch.float32)
        _, ref_grad = _value_grad(lambda z: levelwise_eml_tree(z, 4), leaves)
        _, opt_grad = _value_grad(lambda z: triton_eml_tree(z, 4), leaves)
        assert torch.max(torch.abs(ref_grad - opt_grad)).item() <= 1e-4
