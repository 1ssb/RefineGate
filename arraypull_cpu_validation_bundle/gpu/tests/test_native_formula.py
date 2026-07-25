from __future__ import annotations

import numpy as np
import pytest
import sympy as sp
import torch

import arraypull as ap


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def test_postfix_native_ir_and_normal_equations_match_autograd() -> None:
    device = _device()
    ir = ap.NativeExpressionIR.from_postfix(
        ["a", "x", "mul", "b", "add", "exp", "c", "x", "square", "add", "log", "sub"],
        variables=("x",),
        parameters=("a", "b", "c"),
    )
    parameters = torch.tensor([[0.3, -0.2, 1.8], [0.4, -0.1, 2.0]], device=device, dtype=torch.float64)
    X = torch.linspace(0.2, 0.8, 17, device=device, dtype=torch.float64).reshape(-1, 1)
    target = torch.sin(X[:, 0])
    program = ap.compile_formula(ir, parameters=parameters)

    loss, gradient, normal, diagnostics = program.normal_equations(X, target)

    expected_losses = []
    expected_gradients = []
    expected_normals = []
    for row in parameters:
        theta = row.detach().clone().requires_grad_(True)

        def evaluate(candidate: torch.Tensor) -> torch.Tensor:
            return torch.exp(candidate[0] * X[:, 0] + candidate[1]) - torch.log(candidate[2] + X[:, 0] ** 2)

        prediction = evaluate(theta)
        jacobian = torch.autograd.functional.jacobian(evaluate, theta)
        residual = prediction - target
        expected_losses.append(0.5 * torch.mean(residual * residual))
        expected_gradients.append(torch.einsum("n,nk->k", residual, jacobian) / float(X.shape[0]))
        expected_normals.append(torch.einsum("ni,nj->ij", jacobian, jacobian) / float(X.shape[0]))

    assert torch.allclose(loss, torch.stack(expected_losses), rtol=1e-10, atol=1e-10)
    assert torch.allclose(gradient, torch.stack(expected_gradients), rtol=1e-10, atol=1e-10)
    assert torch.allclose(normal, torch.stack(expected_normals), rtol=1e-10, atol=1e-10)
    assert torch.max(diagnostics.invalid_fraction).item() == 0.0


@pytest.mark.parametrize(
    "expression",
    [
        "a*x+b",
        "a*x**2+b",
        "a*exp(b*x)+c",
        "a*sin(b*x)+c",
        "a*cos(b*x)+c",
        "a*x/(b+x)",
        "log(a*x+b)",
        "exp(a*x+b)",
        "a*x+b*y+c",
        "a*x*y+b",
        "a*(x+y)+b",
        "a*(x-y)+b",
        "a*sin(x)+b*cos(y)+c",
        "a*exp(x)+b",
        "a*log(x)+b",
        "a/(b+x**2)",
        "a*x**2+b*y**2+c",
        "sin(a*x+b)",
        "cos(a*x+b)",
        "exp(a*x)*cos(y)+b",
        "log(a+x**2)+b*y",
        "a*x*y+b*x+c",
        "(a+x)/(b+y)",
        "a*(x*y)**2+b",
        "exp(a*x+b*y)+c",
    ],
)
def test_sympy_frontend_covers_mixed_formula_ladder(expression: str) -> None:
    x, y, a, b, c = sp.symbols("x y a b c")
    sympy_expression = sp.sympify(expression)
    parameters = torch.tensor([[0.35, 1.4, 0.6], [0.55, 1.7, 0.8]], dtype=torch.float64)
    X = torch.stack(
        (
            torch.linspace(0.3, 0.9, 13, dtype=torch.float64),
            torch.linspace(0.4, 1.0, 13, dtype=torch.float64),
        ),
        dim=1,
    )
    program = ap.compile_sympy(
        sympy_expression,
        variables=(x, y),
        parameter_symbols=(a, b, c),
        parameters=parameters,
    )
    actual = program.evaluate(X)
    reference = sp.lambdify((x, y, a, b, c), sympy_expression, modules="numpy")
    expected_rows = []
    X_numpy = X.numpy()
    for row in parameters.numpy():
        values = reference(X_numpy[:, 0], X_numpy[:, 1], *row)
        expected_rows.append(np.broadcast_to(np.asarray(values, dtype=np.float64), (int(X.shape[0]),)))
    expected = torch.from_numpy(np.stack(expected_rows))

    assert torch.allclose(actual.cpu(), expected, rtol=1e-10, atol=1e-10)
    exported = program.to_sympy()
    assert sp.simplify(exported - sympy_expression) == 0


def test_strict_and_protected_domain_modes_are_explicit() -> None:
    x, a = sp.symbols("x a")
    X = torch.tensor([[-1.0], [0.0], [1.0]], dtype=torch.float64)
    parameters = torch.tensor([[0.0]], dtype=torch.float64)
    strict = ap.compile_sympy(
        sp.log(x + a),
        variables=(x,),
        parameter_symbols=(a,),
        parameters=parameters,
        domain_mode="strict",
    )
    protected = ap.compile_sympy(
        sp.log(x + a),
        variables=(x,),
        parameter_symbols=(a,),
        parameters=parameters,
        domain_mode="protected",
    )

    strict_loss = strict.normal_equations(X, torch.zeros(3, dtype=torch.float64))[0]
    protected_loss = protected.normal_equations(X, torch.zeros(3, dtype=torch.float64))[0]

    assert torch.isinf(strict_loss[0])
    assert torch.isfinite(protected_loss[0])
    assert strict.last_diagnostics is not None
    assert protected.last_diagnostics is not None
    assert strict.last_diagnostics.domain_violation_fraction[0].item() == pytest.approx(2.0 / 3.0)
    assert protected.last_diagnostics.domain_violation_fraction[0].item() == pytest.approx(2.0 / 3.0)


def test_native_formula_lm_recovers_affine_parameters() -> None:
    device = _device()
    x, a, b = sp.symbols("x a b")
    fits = 129
    X = torch.linspace(-1.0, 1.0, 96, device=device).reshape(-1, 1)
    target = 1.7 * X[:, 0] - 0.4
    generator = torch.Generator(device="cpu").manual_seed(7)
    initial = torch.randn((fits, 2), generator=generator).to(device)
    program = ap.compile_sympy(
        a * x + b,
        variables=(x,),
        parameter_symbols=(a, b),
        parameters=initial,
    )

    result = program.fit(X, target, steps=12, initial_damping=1e-3)

    assert torch.max(torch.abs(result.parameters[:, 0] - 1.7)).item() < 2e-4
    assert torch.max(torch.abs(result.parameters[:, 1] + 0.4)).item() < 2e-4
    assert torch.max(result.losses).item() < 1e-8
    assert result.effective_rank is not None
    assert torch.all(result.effective_rank == 2)
    assert result.solve_failures is not None
    assert torch.all(result.solve_failures == 0)


def test_huber_normal_equations_reduce_outlier_influence() -> None:
    x, a, b = sp.symbols("x a b")
    X = torch.linspace(-1.0, 1.0, 41, dtype=torch.float64).reshape(-1, 1)
    target = 2.0 * X[:, 0] + 0.5
    target[20] += 100.0
    initial = torch.tensor([[1.8, 0.4]], dtype=torch.float64)
    program = ap.compile_sympy(
        a * x + b,
        variables=(x,),
        parameter_symbols=(a, b),
        parameters=initial,
    )

    linear_gradient = program.normal_equations(X, target, loss="linear")[1]
    huber_gradient = program.normal_equations(X, target, loss="huber", f_scale=1.0)[1]

    assert torch.linalg.vector_norm(huber_gradient).item() < torch.linalg.vector_norm(linear_gradient).item()


def test_huber_fit_is_robust_to_one_large_outlier() -> None:
    device = _device()
    x, a, b = sp.symbols("x a b")
    X = torch.linspace(-1.0, 1.0, 81, device=device, dtype=torch.float64).reshape(-1, 1)
    target = 2.0 * X[:, 0] + 0.5
    target[40] += 100.0
    initial = torch.tensor([[0.0, 0.0]], device=device, dtype=torch.float64)

    linear = ap.compile_sympy(
        a * x + b,
        variables=(x,),
        parameter_symbols=(a, b),
        parameters=initial.clone(),
    ).fit(X, target, steps=20, loss="linear")
    robust = ap.compile_sympy(
        a * x + b,
        variables=(x,),
        parameter_symbols=(a, b),
        parameters=initial.clone(),
    ).fit(X, target, steps=20, loss="huber", f_scale=1.0)

    truth = torch.tensor([2.0, 0.5], device=device, dtype=torch.float64)
    linear_error = torch.linalg.vector_norm(linear.parameters[0] - truth)
    robust_error = torch.linalg.vector_norm(robust.parameters[0] - truth)
    assert robust_error.item() < 0.05
    assert robust_error.item() < 0.1 * linear_error.item()
