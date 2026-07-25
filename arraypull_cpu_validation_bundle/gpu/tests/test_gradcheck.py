from __future__ import annotations

import pytest
import torch

from gpu.kernels.eml_backward import triton_eml_tree


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def test_triton_eml_gradcheck_small_fp64() -> None:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(4001)
    leaves = (1.7 + 0.008 * torch.randn(4, 3, generator=gen, dtype=torch.float64)).to("cuda")
    leaves.requires_grad_(True)
    assert torch.autograd.gradcheck(lambda z: triton_eml_tree(z, 2), (leaves,), eps=1e-6, atol=5e-5, rtol=5e-4)
