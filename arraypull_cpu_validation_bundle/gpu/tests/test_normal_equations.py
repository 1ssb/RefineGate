from __future__ import annotations

import torch
import pytest

import arraypull as ap
from validation.arraypull_backend import levelwise_eml_tree


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _autograd_normal_equations(
    *,
    depth: int,
    leaf_types: torch.Tensor,
    leaf_indices: torch.Tensor,
    X: torch.Tensor,
    y: torch.Tensor,
    parameters: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    params = parameters.detach().clone().requires_grad_(True)
    losses = []
    gradients = []
    normals = []
    for program_index in range(int(leaf_types.shape[0])):
        leaves = []
        for leaf in range(int(leaf_types.shape[1])):
            kind = int(leaf_types[program_index, leaf])
            index = int(leaf_indices[program_index, leaf])
            if kind == ap.LEAF_VARIABLE:
                leaves.append(X[:, index])
            elif kind == ap.LEAF_ONE:
                leaves.append(torch.ones_like(y))
            elif kind == ap.LEAF_PARAMETER:
                leaves.append(params[program_index, index].expand_as(y))
            else:
                raise AssertionError(f"unknown leaf kind {kind}")
        prediction = levelwise_eml_tree(torch.stack(leaves, dim=0), depth, alpha=alpha)
        residual = prediction - y
        loss = 0.5 * (residual * residual).mean()
        jacobian_cols = []
        for slot in range(int(params.shape[1])):
            grad_prediction = torch.autograd.grad(
                prediction,
                params,
                grad_outputs=torch.ones_like(prediction),
                retain_graph=True,
                create_graph=True,
                allow_unused=True,
            )[0]
            assert grad_prediction is not None
            # The expression parameter leaf is broadcast over samples; build
            # sample-wise Jacobian columns by differentiating each prediction.
            rows = []
            for sample in range(int(X.shape[0])):
                row_grad = torch.autograd.grad(
                    prediction[sample],
                    params,
                    retain_graph=True,
                    allow_unused=True,
                )[0]
                assert row_grad is not None
                rows.append(row_grad[program_index, slot])
            jacobian_cols.append(torch.stack(rows))
        jacobian = torch.stack(jacobian_cols, dim=1)
        gradients.append((jacobian * residual[:, None]).mean(dim=0).detach())
        normals.append(torch.einsum("ni,nj->ij", jacobian, jacobian).detach() / float(X.shape[0]))
        losses.append(loss.detach())
    return torch.stack(losses), torch.stack(gradients), torch.stack(normals)


def test_depth1_triton_normal_equations_match_explicit_jacobian() -> None:
    alpha = 0.1
    leaf_types = torch.tensor(
        [
            [ap.LEAF_PARAMETER, ap.LEAF_VARIABLE],
            [ap.LEAF_VARIABLE, ap.LEAF_PARAMETER],
            [ap.LEAF_PARAMETER, ap.LEAF_ONE],
        ],
        device="cuda",
        dtype=torch.int8,
    )
    leaf_indices = torch.tensor([[0, 0], [0, 1], [2, 0]], device="cuda", dtype=torch.int16)
    parameters = torch.tensor(
        [[1.3, 1.1, 1.4], [1.2, 1.5, 1.7], [1.8, 1.6, 1.4]],
        device="cuda",
        dtype=torch.float32,
    )
    X = torch.linspace(1.2, 2.1, 19, device="cuda").reshape(-1, 1)
    y = torch.exp(alpha * torch.tensor(1.7, device="cuda")) - torch.log(X[:, 0])
    forest = ap.ExpressionForest.from_eml(
        depth=1,
        leaf_types=leaf_types,
        leaf_indices=leaf_indices,
        parameters=parameters,
        alpha=alpha,
    )

    loss, gradient, normal, diagnostics = forest.normal_equations(X, y)
    expected_loss, expected_gradient, expected_normal = _autograd_normal_equations(
        depth=1,
        leaf_types=leaf_types,
        leaf_indices=leaf_indices,
        X=X,
        y=y,
        parameters=parameters,
        alpha=alpha,
    )
    torch.cuda.synchronize()

    assert torch.max(torch.abs(loss - expected_loss)).item() <= 2e-5
    assert torch.max(torch.abs(gradient - expected_gradient)).item() <= 2e-5
    assert torch.max(torch.abs(normal - expected_normal)).item() <= 2e-5
    assert torch.max(torch.abs(normal - normal.transpose(-1, -2))).item() <= 1e-6
    assert torch.min(torch.linalg.eigvalsh(normal)).item() >= -1e-5
    assert torch.max(diagnostics.invalid_fraction).item() == 0.0


def test_deeper_vectorized_normal_equations_match_explicit_jacobian() -> None:
    alpha = 0.04
    leaf_types = torch.tensor(
        [
            [ap.LEAF_PARAMETER, ap.LEAF_ONE, ap.LEAF_VARIABLE, ap.LEAF_PARAMETER],
            [ap.LEAF_VARIABLE, ap.LEAF_ONE, ap.LEAF_PARAMETER, ap.LEAF_ONE],
        ],
        device="cuda",
        dtype=torch.int8,
    )
    leaf_indices = torch.tensor([[0, 0, 0, 1], [0, 0, 1, 0]], device="cuda", dtype=torch.int16)
    parameters = torch.tensor([[1.2, 1.4], [1.1, 1.3]], device="cuda")
    X = torch.linspace(1.3, 1.8, 11, device="cuda").reshape(-1, 1)
    y = torch.sin(X[:, 0]) * 0.05
    forest = ap.ExpressionForest.from_eml(
        depth=2,
        leaf_types=leaf_types,
        leaf_indices=leaf_indices,
        parameters=parameters,
        alpha=alpha,
    )

    loss, gradient, normal, diagnostics = forest.normal_equations(X, y)
    expected_loss, expected_gradient, expected_normal = _autograd_normal_equations(
        depth=2,
        leaf_types=leaf_types,
        leaf_indices=leaf_indices,
        X=X,
        y=y,
        parameters=parameters,
        alpha=alpha,
    )
    torch.cuda.synchronize()

    assert torch.max(torch.abs(loss - expected_loss)).item() <= 2e-5
    assert torch.max(torch.abs(gradient - expected_gradient)).item() <= 2e-5
    assert torch.max(torch.abs(normal - expected_normal)).item() <= 2e-5
    assert torch.max(diagnostics.invalid_fraction).item() == 0.0


def test_normal_equations_reject_invalid_log_domain() -> None:
    forest = ap.ExpressionForest.from_eml(
        depth=1,
        leaf_types=torch.tensor([[ap.LEAF_PARAMETER, ap.LEAF_VARIABLE]], device="cuda", dtype=torch.int8),
        leaf_indices=torch.tensor([[0, 0]], device="cuda", dtype=torch.int16),
        parameters=torch.tensor([[1.0]], device="cuda"),
    )
    X = -torch.ones((13, 1), device="cuda")
    y = torch.zeros((13,), device="cuda")

    loss, gradient, normal, diagnostics = forest.normal_equations(X, y)
    torch.cuda.synchronize()

    assert torch.isinf(loss[0])
    assert torch.all(gradient == 0)
    assert torch.all(normal == 0)
    assert diagnostics.domain_violation_fraction[0].item() == 1.0


def test_same_problem_normal_equation_implementations_agree() -> None:
    alpha = 0.1
    programs = 9
    leaf_types = torch.tensor(
        [[ap.LEAF_PARAMETER, ap.LEAF_VARIABLE]],
        device="cuda",
        dtype=torch.int8,
    ).repeat(programs, 1)
    leaf_indices = torch.zeros((programs, 2), device="cuda", dtype=torch.int16)
    parameters = torch.linspace(0.5, 2.0, programs, device="cuda").reshape(-1, 1)
    X = torch.linspace(1.2, 2.1, 31, device="cuda").reshape(-1, 1)
    y = torch.exp(alpha * torch.tensor(1.6, device="cuda")) - torch.log(X[:, 0])
    forest = ap.ExpressionForest.from_eml(
        depth=1,
        leaf_types=leaf_types,
        leaf_indices=leaf_indices,
        parameters=parameters,
        alpha=alpha,
    )

    fused = forest.normal_equations(X, y, implementation="fused")
    materialized = forest.normal_equations(X, y, implementation="materialized")
    torch_func = forest.normal_equations(X, y, implementation="torch_func")
    torch.cuda.synchronize()

    for actual in (materialized, torch_func):
        assert torch.allclose(actual[0], fused[0], rtol=2e-5, atol=2e-6)
        assert torch.allclose(actual[1], fused[1], rtol=2e-5, atol=2e-6)
        assert torch.allclose(actual[2], fused[2], rtol=2e-5, atol=2e-6)


def test_fused_mode_rejects_depth_without_fused_normal_equation_kernel() -> None:
    forest = ap.ExpressionForest.from_eml(
        depth=2,
        leaf_types=torch.tensor(
            [[ap.LEAF_PARAMETER, ap.LEAF_ONE, ap.LEAF_VARIABLE, ap.LEAF_ONE]],
            device="cuda",
            dtype=torch.int8,
        ),
        leaf_indices=torch.tensor([[0, 0, 0, 0]], device="cuda", dtype=torch.int16),
        parameters=torch.tensor([[1.0]], device="cuda"),
    )
    X = torch.linspace(1.2, 1.8, 11, device="cuda").reshape(-1, 1)
    y = torch.zeros((11,), device="cuda")

    with pytest.raises(ValueError, match="depth=1"):
        forest.normal_equations(X, y, implementation="fused")
