from __future__ import annotations

import pytest
import torch

import arraypull as ap
from validation.arraypull_backend import levelwise_eml_tree


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _reference_losses_and_parameter_grads(
    *,
    depth: int,
    leaf_types: torch.Tensor,
    leaf_indices: torch.Tensor,
    X: torch.Tensor,
    target: torch.Tensor,
    parameters: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    params = parameters.detach().clone().requires_grad_(True)
    losses = []
    grads = []
    for program_index in range(int(leaf_types.shape[0])):
        leaves = []
        for leaf in range(int(leaf_types.shape[1])):
            kind = int(leaf_types[program_index, leaf])
            index = int(leaf_indices[program_index, leaf])
            if kind == ap.LEAF_VARIABLE:
                leaves.append(X[:, index])
            elif kind == ap.LEAF_ONE:
                leaves.append(torch.ones_like(target))
            elif kind == ap.LEAF_PARAMETER:
                leaves.append(params[program_index, index].expand_as(target))
            else:
                raise AssertionError(f"unknown leaf type {kind}")
        prediction = levelwise_eml_tree(torch.stack(leaves, dim=0), depth, alpha=alpha)
        loss = ((prediction - target) ** 2).mean()
        grad = torch.autograd.grad(loss, params, retain_graph=True)[0]
        losses.append(loss.detach())
        grads.append(grad[program_index].detach())
    return torch.stack(losses), torch.stack(grads)


def test_compact_eml_forest_score_and_grad_matches_autograd() -> None:
    depth = 3
    leaf_types = torch.tensor(
        [
            [ap.LEAF_PARAMETER, ap.LEAF_ONE, ap.LEAF_VARIABLE, ap.LEAF_PARAMETER, ap.LEAF_ONE, ap.LEAF_ONE, ap.LEAF_PARAMETER, ap.LEAF_ONE],
            [ap.LEAF_VARIABLE, ap.LEAF_ONE, ap.LEAF_PARAMETER, ap.LEAF_ONE, ap.LEAF_VARIABLE, ap.LEAF_PARAMETER, ap.LEAF_ONE, ap.LEAF_ONE],
            [ap.LEAF_PARAMETER, ap.LEAF_ONE, ap.LEAF_PARAMETER, ap.LEAF_ONE, ap.LEAF_VARIABLE, ap.LEAF_ONE, ap.LEAF_PARAMETER, ap.LEAF_ONE],
        ],
        dtype=torch.int8,
        device="cuda",
    )
    leaf_indices = torch.tensor(
        [
            [0, 0, 0, 1, 0, 0, 2, 0],
            [1, 0, 0, 0, 0, 2, 0, 0],
            [1, 0, 2, 0, 1, 0, 0, 0],
        ],
        dtype=torch.int16,
        device="cuda",
    )
    X = torch.stack(
        (
            torch.linspace(1.1, 1.9, 41, device="cuda"),
            torch.linspace(1.4, 2.0, 41, device="cuda"),
        ),
        dim=1,
    )
    target = torch.linspace(-0.4, 0.2, 41, device="cuda")
    parameters = torch.tensor(
        [[1.2, 1.4, 1.6], [1.1, 1.3, 1.5], [1.7, 1.6, 1.5]],
        dtype=torch.float32,
        device="cuda",
    )
    forest = ap.ExpressionForest.from_eml(
        depth=depth,
        leaf_types=leaf_types,
        leaf_indices=leaf_indices,
        parameters=parameters,
        variable_names=("x0", "x1"),
    )

    losses, gradients = ap.score_and_grad(forest, X, target)
    expected_losses, expected_gradients = _reference_losses_and_parameter_grads(
        depth=depth,
        leaf_types=leaf_types,
        leaf_indices=leaf_indices,
        X=X,
        target=target,
        parameters=parameters,
        alpha=0.01,
    )
    torch.cuda.synchronize()

    assert torch.max(torch.abs(losses - expected_losses)).item() <= 2e-5
    assert torch.max(torch.abs(gradients - expected_gradients)).item() <= 3e-4
    assert forest.last_diagnostics is not None
    assert torch.max(forest.last_diagnostics.invalid_fraction).item() == 0.0


def test_compact_eml_forest_rejects_invalid_log_domain() -> None:
    forest = ap.ExpressionForest.from_eml(
        depth=1,
        leaf_types=torch.tensor([[ap.LEAF_PARAMETER, ap.LEAF_VARIABLE]], device="cuda", dtype=torch.int8),
        leaf_indices=torch.tensor([[0, 0]], device="cuda", dtype=torch.int16),
        parameters=torch.tensor([[1.0]], device="cuda"),
    )
    intervals = forest.static_interval_analysis(torch.tensor([[-1.0, -0.5]], device="cuda"))
    assert bool(intervals["domain_violation"][0].detach().cpu())

    X = -torch.ones((17, 1), device="cuda")
    y = torch.zeros((17,), device="cuda")

    losses, gradients = forest.mse_and_grad(X, y)
    torch.cuda.synchronize()

    assert torch.isinf(losses[0])
    assert torch.all(gradients == 0)
    assert forest.last_diagnostics is not None
    assert forest.last_diagnostics.domain_violation_fraction[0].item() == 1.0


def test_compact_eml_forest_fit_improves_trainable_constant() -> None:
    depth = 1
    alpha = 0.1
    X = torch.linspace(1.2, 2.0, 64, device="cuda").reshape(-1, 1)
    true_theta = torch.tensor(2.25, device="cuda")
    y = torch.exp(alpha * true_theta) - torch.log(X[:, 0])
    forest = ap.ExpressionForest.from_eml(
        depth=depth,
        leaf_types=torch.tensor([[ap.LEAF_PARAMETER, ap.LEAF_VARIABLE]], device="cuda", dtype=torch.int8),
        leaf_indices=torch.tensor([[0, 0]], device="cuda", dtype=torch.int16),
        parameters=torch.tensor([[0.5]], device="cuda"),
        alpha=alpha,
        variable_names=("x",),
    )
    initial_loss = forest.score(X, y).item()

    result = forest.fit(X, y, steps=80, lr=0.2)
    final_loss = float(result.best_loss)

    assert final_loss < initial_loss * 0.05
    assert abs(float(result.best_parameters[0].detach().cpu()) - float(true_theta.detach().cpu())) < 0.25
    assert "exp" in result.best_expression
    assert "log" in result.best_expression
