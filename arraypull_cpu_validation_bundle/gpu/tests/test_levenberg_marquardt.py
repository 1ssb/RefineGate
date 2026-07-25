from __future__ import annotations

import torch
import pytest

import arraypull as ap


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _simple_depth1_population(programs: int, parameter_slots: int, *, alpha: float = 0.1) -> ap.ExpressionForest:
    leaf_types = torch.tensor([[ap.LEAF_PARAMETER, ap.LEAF_VARIABLE]], dtype=torch.int8).repeat(programs, 1)
    leaf_indices = torch.zeros((programs, 2), dtype=torch.int16)
    leaf_indices[:, 0] = 0
    initial = torch.full((programs, parameter_slots), 0.4, dtype=torch.float32)
    if parameter_slots > 1:
        initial[:, 1:] = 1.2
    return ap.ExpressionForest.from_eml(
        depth=1,
        leaf_types=leaf_types.to("cuda"),
        leaf_indices=leaf_indices.to("cuda"),
        parameters=initial.to("cuda"),
        alpha=alpha,
        variable_names=("x",),
    )


def test_levenberg_marquardt_refines_population_constants() -> None:
    alpha = 0.1
    X = torch.linspace(1.2, 2.1, 96, device="cuda").reshape(-1, 1)
    true_theta = torch.tensor(2.3, device="cuda")
    y = torch.exp(alpha * true_theta) - torch.log(X[:, 0])
    forest = _simple_depth1_population(programs=64, parameter_slots=4, alpha=alpha)
    initial_loss = forest.normal_equations(X, y)[0].clone()

    result = forest.fit(X, y, optimizer="levenberg_marquardt", steps=12, initial_damping=1e-3)
    torch.cuda.synchronize()

    assert result.method == "levenberg_marquardt"
    assert torch.median(result.losses).item() < torch.median(initial_loss).item() * 1e-4
    assert torch.max(torch.abs(result.parameters[:, 0] - true_theta)).item() < 0.05
    assert torch.all(result.accepted_steps > 0)
    assert not torch.any(result.invalid)
    assert result.best_expression is not None and "exp" in result.best_expression


def test_constant_refiner_auto_uses_lm_for_small_parameter_sets() -> None:
    alpha = 0.1
    X = torch.linspace(1.1, 2.0, 72, device="cuda").reshape(-1, 1)
    true_theta = torch.tensor(1.9, device="cuda")
    y = torch.exp(alpha * true_theta) - torch.log(X[:, 0])
    forest = _simple_depth1_population(programs=17, parameter_slots=2, alpha=alpha)

    refiner = ap.ConstantRefiner(method="auto", max_steps=10, optimizer_options={"adam_fallback_steps": 4})
    result = refiner.fit(expressions=forest, X=X, y=y)
    torch.cuda.synchronize()

    assert result.losses.shape == (17,)
    assert result.parameters.shape == (17, 2)
    assert result.converged.shape == (17,)
    assert result.invalid.shape == (17,)
    assert result.method.startswith("auto")
    assert torch.median(result.losses).item() < 1e-8


def test_auto_falls_back_to_adam_when_lm_parameter_limit_is_exceeded() -> None:
    alpha = 0.1
    X = torch.linspace(1.2, 2.0, 32, device="cuda").reshape(-1, 1)
    y = torch.exp(alpha * torch.tensor(1.5, device="cuda")) - torch.log(X[:, 0])
    forest = _simple_depth1_population(programs=5, parameter_slots=9, alpha=alpha)

    result = forest.fit(X, y, optimizer="auto", steps=4, lr=0.05)
    torch.cuda.synchronize()

    assert result.method == "adam"
    assert result.losses.shape == (5,)
    assert result.parameters.shape == (5, 9)


@pytest.mark.parametrize("implementation", ["fused", "materialized", "torch_func"])
def test_same_lm_algorithm_converges_with_each_normal_equation_provider(implementation: str) -> None:
    alpha = 0.1
    X = torch.linspace(1.2, 2.0, 47, device="cuda").reshape(-1, 1)
    true_theta = torch.tensor(2.1, device="cuda")
    y = torch.exp(alpha * true_theta) - torch.log(X[:, 0])
    forest = _simple_depth1_population(programs=23, parameter_slots=1, alpha=alpha)

    result = forest.fit(
        X,
        y,
        optimizer="levenberg_marquardt",
        steps=12,
        normal_equation_implementation=implementation,
    )

    assert torch.max(result.losses).item() < 1e-8
    assert result.normal_equation_implementation == implementation
    assert result.gain_ratio is not None
    assert result.effective_rank is not None
    assert torch.all(result.effective_rank == 1)
    assert result.solve_failures is not None
    assert torch.all(result.solve_failures == 0)


def test_rank_deficient_inactive_slots_are_diagnosed() -> None:
    alpha = 0.1
    X = torch.linspace(1.1, 2.0, 64, device="cuda").reshape(-1, 1)
    true_theta = torch.tensor(1.8, device="cuda")
    y = torch.exp(alpha * true_theta) - torch.log(X[:, 0])
    forest = _simple_depth1_population(programs=11, parameter_slots=4, alpha=alpha)
    inactive_initial = forest.parameters[:, 1:].clone()

    result = forest.fit(
        X,
        y,
        optimizer="levenberg_marquardt",
        steps=12,
        normal_equation_implementation="fused",
    )

    assert result.effective_rank is not None
    assert torch.all(result.effective_rank == 1)
    assert torch.allclose(result.parameters[:, 1:], inactive_initial)
    assert result.solve_failures is not None
    assert torch.all(result.solve_failures == 0)
    assert torch.max(result.losses).item() < 1e-8


def test_invalid_program_does_not_contaminate_valid_program() -> None:
    alpha = 0.1
    X = torch.linspace(0.3, 1.1, 79, device="cuda").reshape(-1, 1)
    true_theta = torch.tensor(1.6, device="cuda")
    y = torch.exp(alpha * X[:, 0]) - torch.log(true_theta)
    leaf_types = torch.tensor(
        [
            [ap.LEAF_VARIABLE, ap.LEAF_PARAMETER],
            [ap.LEAF_VARIABLE, ap.LEAF_PARAMETER],
        ],
        dtype=torch.int8,
        device="cuda",
    )
    leaf_indices = torch.zeros((2, 2), dtype=torch.int16, device="cuda")
    parameters = torch.tensor([[0.8], [-0.8]], dtype=torch.float32, device="cuda")
    forest = ap.ExpressionForest.from_eml(
        depth=1,
        leaf_types=leaf_types,
        leaf_indices=leaf_indices,
        parameters=parameters,
        alpha=alpha,
        variable_names=("x",),
    )

    result = forest.fit(
        X,
        y,
        optimizer="levenberg_marquardt",
        steps=12,
        normal_equation_implementation="fused",
    )

    assert not bool(result.invalid[0])
    assert bool(result.invalid[1])
    assert result.losses[0].item() < 1e-8
    assert torch.isinf(result.losses[1])
    assert torch.abs(result.parameters[0, 0] - true_theta).item() < 1e-3
    assert result.parameters[1, 0].item() == pytest.approx(-0.8)
