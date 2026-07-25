from __future__ import annotations

import pytest
import torch

from gpu.backend.registration import ensure_registered_ops
from gpu.kernels.eml_backward import triton_eml_tree
from validation.arraypull_backend import levelwise_eml_tree


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


@pytest.mark.xfail(reason="TritonEMLTree does not yet implement autograd.Function vmap plumbing")
def test_triton_eml_vmap_contract_pending() -> None:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(4201)
    leaves = (1.7 + 0.008 * torch.randn(3, 8, 5, generator=gen, dtype=torch.float32)).to("cuda")
    actual = torch.vmap(lambda z: triton_eml_tree(z, 3))(leaves)
    expected = torch.stack([levelwise_eml_tree(leaves[i], 3) for i in range(leaves.shape[0])])
    torch.cuda.synchronize()
    assert torch.max(torch.abs(actual - expected)).item() <= 2e-5


def test_registered_chunked_op_vmap_rule_matches_reference() -> None:
    op = ensure_registered_ops()
    assert op is not None
    gen = torch.Generator(device="cpu")
    gen.manual_seed(4202)
    leaves = (1.7 + 0.008 * torch.randn(3, 32, 5, generator=gen, dtype=torch.float32)).to("cuda")
    actual = torch.vmap(lambda z: op(z, 5, 5, 0.01, 1, 1, 0))(leaves)
    expected = torch.stack([levelwise_eml_tree(leaves[i], 5) for i in range(leaves.shape[0])])
    torch.cuda.synchronize()
    assert torch.max(torch.abs(actual - expected)).item() <= 2e-5
