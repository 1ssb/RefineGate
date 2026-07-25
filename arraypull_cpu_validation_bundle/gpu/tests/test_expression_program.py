from __future__ import annotations

import pytest
import torch

import arraypull as ap
from validation.arraypull_backend import levelwise_eml_tree


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _leaves(depth: int, batch: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(9100 + depth * 37 + batch)
    return (1.7 + 0.008 * torch.randn(1 << depth, batch, generator=gen, dtype=torch.float32)).to("cuda")


def test_expression_program_evaluate_and_vjp_match_reference() -> None:
    depth, batch = 5, 64
    leaves = _leaves(depth, batch)
    cotangent = torch.linspace(0.25, 1.25, batch, device="cuda")
    program = ap.ExpressionProgram.balanced_eml(depth, memory_policy="save_all")

    value, pullback = program.vjp(leaves)
    grad, params = pullback(cotangent)

    ref_leaves = leaves.detach().clone().requires_grad_(True)
    ref = levelwise_eml_tree(ref_leaves, depth)
    (ref_grad,) = torch.autograd.grad(ref, ref_leaves, grad_outputs=cotangent)
    torch.cuda.synchronize()

    assert params == ()
    assert value.grad_fn is None
    assert grad.grad_fn is None
    assert torch.max(torch.abs(value - ref.detach())).item() <= 2e-5
    assert torch.max(torch.abs(grad - ref_grad)).item() <= 2e-4


def test_compile_expression_balanced_eml_string() -> None:
    leaves = _leaves(4, 17)
    program = ap.compile_expression("balanced_eml:4", device="cuda", memory_policy="save_all")
    value, grad = program.value_and_grad(leaves)
    ref_leaves = leaves.detach().clone().requires_grad_(True)
    ref = levelwise_eml_tree(ref_leaves, 4)
    ref.sum().backward()
    torch.cuda.synchronize()
    assert torch.max(torch.abs(value - ref.detach())).item() <= 2e-5
    assert torch.max(torch.abs(grad - ref_leaves.grad)).item() <= 2e-4


def test_expression_forest_mse_and_grad_matches_reference() -> None:
    programs, depth, samples = 3, 5, 29
    gen = torch.Generator(device="cpu")
    gen.manual_seed(9200)
    leaves = (1.7 + 0.008 * torch.randn(programs, 1 << depth, samples, generator=gen, dtype=torch.float32)).to("cuda")
    target = torch.linspace(-0.5, 0.5, samples, device="cuda")
    forest = ap.ExpressionForest.balanced_eml(programs=programs, depth=depth, memory_policy="save_all")

    losses, grad = forest.mse_and_grad(leaves, target)

    refs = []
    ref_grads = []
    for program_index in range(programs):
        x = leaves[program_index].detach().clone().requires_grad_(True)
        pred = levelwise_eml_tree(x, depth)
        loss = ((pred - target) ** 2).mean()
        loss.backward()
        refs.append(loss.detach())
        ref_grads.append(x.grad.detach())
    expected_losses = torch.stack(refs)
    expected_grad = torch.stack(ref_grads)
    torch.cuda.synchronize()

    assert torch.max(torch.abs(losses - expected_losses)).item() <= 2e-5
    assert torch.max(torch.abs(grad - expected_grad)).item() <= 3e-4
