from __future__ import annotations

import pytest
import torch

from gpu.backend.compiler import ArrayPullGPUBackend
from gpu.kernels.eml_chunked import triton_eml_tree_whole
from validation.arraypull_backend import levelwise_eml_tree, nodewise_eml_tree


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _leaves(depth: int, batch: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(5100 + depth * 19 + batch)
    return (1.7 + 0.008 * torch.randn(1 << depth, batch, generator=gen, dtype=dtype)).to("cuda")


def _value_grad(function, leaves: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = leaves.detach().clone().requires_grad_(True)
    y = function(x)
    y.sum().backward()
    torch.cuda.synchronize()
    return y.detach(), x.grad.detach()


@pytest.mark.parametrize("memory_policy", ["save_all", "recompute_all", "checkpointed"])
@pytest.mark.parametrize("depth,batch", [(2, 5), (5, 64)])
def test_whole_tree_matches_levelwise_values_and_gradients(memory_policy: str, depth: int, batch: int) -> None:
    leaves = _leaves(depth, batch)
    ref_y, ref_g = _value_grad(lambda z: levelwise_eml_tree(z, depth), leaves)
    opt_y, opt_g = _value_grad(lambda z: triton_eml_tree_whole(z, depth, memory_policy=memory_policy), leaves)
    assert torch.max(torch.abs(opt_y - ref_y)).item() <= 2e-5
    assert torch.max(torch.abs(opt_g - ref_g)).item() <= 2e-4


def test_whole_tree_rejects_depth_above_static_limit() -> None:
    leaves = _leaves(6, 8)
    with pytest.raises(ValueError, match="depth <= 5"):
        triton_eml_tree_whole(leaves, 6)


def test_backend_can_force_whole_tree_strategy() -> None:
    leaves = _leaves(5, 64).requires_grad_(True)
    backend = ArrayPullGPUBackend(strategy="whole_tree", memory_policy="save_all")

    def fn(z):
        return nodewise_eml_tree(z, 5)

    compiled = torch.compile(fn, backend=backend, fullgraph=True)
    actual = compiled(leaves)
    expected = fn(leaves)
    torch.cuda.synchronize()
    record = backend.records[-1]
    assert record["rewritten_regions"] == 1
    assert record["regions"][0]["decision"]["strategy"] == "whole_tree"
    assert record["regions"][0]["decision"]["expected_launches"]["total_first_order_forward_plus_backward"] == 2
    assert torch.max(torch.abs(actual - expected)).item() <= 2e-5


def test_whole_tree_launches_one_forward_and_one_backward_kernel_after_warmup() -> None:
    if not hasattr(torch, "profiler"):
        pytest.skip("torch.profiler unavailable")
    leaves = _leaves(5, 33)
    _value_grad(lambda z: triton_eml_tree_whole(z, 5, memory_policy="save_all"), leaves)

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        _value_grad(lambda z: triton_eml_tree_whole(z, 5, memory_policy="save_all"), leaves)

    counts = {item.key: item.count for item in prof.key_averages()}
    assert counts.get("_eml_chunk_forward_kernel", 0) == 1
    assert counts.get("_eml_chunk_backward_kernel", 0) == 1
