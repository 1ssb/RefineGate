from __future__ import annotations

import pytest
import torch

from gpu.kernels.eml_backward import triton_eml_tree
from validation.arraypull_backend import levelwise_eml_tree


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _leaves(depth: int, batch: int, dtype: torch.dtype, *, noncontiguous: bool = False) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(1000 + depth * 17 + batch)
    width = batch * 2 if noncontiguous else batch
    values = 1.7 + 0.008 * torch.randn(1 << depth, width, generator=gen, dtype=dtype)
    values = values.to("cuda")
    if noncontiguous:
        values = values[:, ::2]
    return values


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 2e-5), (torch.float64, 1e-10)])
@pytest.mark.parametrize("depth,batch", [(1, 3), (4, 17), (7, 64)])
def test_triton_eml_forward_matches_levelwise(dtype: torch.dtype, tol: float, depth: int, batch: int) -> None:
    leaves = _leaves(depth, batch, dtype)
    actual = triton_eml_tree(leaves, depth)
    expected = levelwise_eml_tree(leaves, depth)
    torch.cuda.synchronize()
    assert torch.max(torch.abs(actual - expected)).item() <= tol


def test_triton_eml_forward_accepts_selected_noncontiguous_layout() -> None:
    leaves = _leaves(5, 19, torch.float32, noncontiguous=True)
    assert not leaves.is_contiguous()
    actual = triton_eml_tree(leaves, 5)
    expected = levelwise_eml_tree(leaves, 5)
    torch.cuda.synchronize()
    assert torch.max(torch.abs(actual - expected)).item() <= 2e-5


def test_triton_eml_domain_raise_rejects_invalid_log_operand() -> None:
    leaves = _leaves(2, 8, torch.float32)
    leaves[1] = -1.0
    with pytest.raises(ValueError, match="log-domain"):
        triton_eml_tree(leaves, 2, domain="raise")
