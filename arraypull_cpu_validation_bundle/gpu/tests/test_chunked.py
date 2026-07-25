from __future__ import annotations

import pytest
import torch

from gpu.kernels.eml_chunked import expected_chunk_kernel_launches, triton_eml_tree_chunked
from validation.arraypull_backend import levelwise_eml_tree


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _leaves(depth: int, batch: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(6200 + depth * 23 + batch)
    return (1.7 + 0.008 * torch.randn(1 << depth, batch, generator=gen, dtype=dtype)).to("cuda")


def _value_grad(function, leaves: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = leaves.detach().clone().requires_grad_(True)
    y = function(x)
    y.sum().backward()
    torch.cuda.synchronize()
    return y.detach(), x.grad.detach()


@pytest.mark.parametrize("levels_per_kernel,memory_policy", [(2, "save_all"), (3, "recompute_all"), (4, "checkpointed")])
@pytest.mark.parametrize("depth,batch", [(5, 17), (8, 64)])
def test_chunked_tree_matches_levelwise_values_and_gradients(
    levels_per_kernel: int,
    memory_policy: str,
    depth: int,
    batch: int,
) -> None:
    leaves = _leaves(depth, batch)
    ref_y, ref_g = _value_grad(lambda z: levelwise_eml_tree(z, depth), leaves)
    opt_y, opt_g = _value_grad(
        lambda z: triton_eml_tree_chunked(
            z,
            depth,
            levels_per_kernel=levels_per_kernel,
            memory_policy=memory_policy,
        ),
        leaves,
    )
    assert torch.max(torch.abs(opt_y - ref_y)).item() <= 2e-5
    assert torch.max(torch.abs(opt_g - ref_g)).item() <= 3e-4


def test_chunked_expected_launch_accounting() -> None:
    assert expected_chunk_kernel_launches(5, 2, "recompute_all") == {
        "forward": 3,
        "backward": 3,
        "recompute_forward_in_backward": 3,
        "total_first_order_forward_plus_backward": 9,
    }
    assert expected_chunk_kernel_launches(8, 4, "save_all")["total_first_order_forward_plus_backward"] == 4


def test_chunked_rejects_unsupported_shared_leaf_shape() -> None:
    leaves = _leaves(5, 8)[:31]
    with pytest.raises(ValueError, match="expected leaves"):
        triton_eml_tree_chunked(leaves, 5, levels_per_kernel=2)
