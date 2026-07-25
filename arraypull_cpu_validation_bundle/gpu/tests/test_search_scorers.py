from __future__ import annotations

import pytest
import torch

import arraypull as ap
from arraypull.kernels.heterogeneous_stats import (
    heterogeneous_loss_gradient_reference,
    heterogeneous_loss_reference,
    heterogeneous_normal_equations_reference,
)
from arraypull.runtime.formula import FormulaProgram


DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(),
            reason="CUDA is unavailable",
        ),
    ),
]


def _ir(tokens: list[str | float]) -> ap.NativeExpressionIR:
    return ap.NativeExpressionIR.from_postfix(
        tokens,
        variables=("x", "y"),
        parameters=("p0", "p1", "p2"),
    )


def _mixed_batch(
    device: str,
    *,
    dtype: torch.dtype = torch.float32,
) -> ap.ProgramBatch:
    irs = [
        _ir(["p0", "x", "mul", "p1", "add"]),
        _ir(["p0", "x", "mul", "exp", "p1", "sub"]),
        _ir(["p0", "x", "mul", "p1", "y", "mul", "add"]),
        _ir(["x", "p0", "add", "log", "p1", "mul"]),
        _ir(["p0", "x", "square", "mul", "neg", "exp", "p1", "add"]),
        _ir(["p0", "x", "mul", "sin", "p1", "y", "mul", "cos", "add"]),
        _ir(["p0", "x", "mul", "p1", "y", "add", "div"]),
    ]
    parameters = torch.tensor(
        [
            [1.2, 0.3, 0.0],
            [0.2, 0.4, 0.0],
            [1.1, -0.7, 0.0],
            [1.5, 0.8, 0.0],
            [0.4, 0.2, 0.0],
            [0.7, 0.6, 0.0],
            [1.3, 1.7, 0.0],
        ],
        device=device,
        dtype=dtype,
    )
    return ap.ProgramBatch.from_irs(
        irs,
        parameters,
        max_nodes=12,
        parameter_slots=3,
        dtype=dtype,
        device=device,
    )


def _data(
    device: str,
    *,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    X = torch.stack(
        (
            torch.linspace(0.3, 1.1, 67, device=device, dtype=dtype),
            torch.linspace(0.5, 1.3, 67, device=device, dtype=dtype),
        ),
        dim=1,
    )
    target = 0.8 * X[:, 0] - 0.2 * X[:, 1] + 0.4
    return X, target


@pytest.mark.parametrize("device", DEVICES)
def test_search_scorers_match_full_reference_without_building_jtj(
    device: str,
) -> None:
    batch = _mixed_batch(device)
    X, target = _data(device)
    parameters = batch.parameters + torch.tensor(
        [0.03, -0.02, 0.01],
        device=device,
        dtype=X.dtype,
    )

    raw_loss, raw_diagnostics = heterogeneous_loss_reference(
        batch,
        X,
        target,
        parameters,
    )
    loss, gradient, diagnostics = heterogeneous_loss_gradient_reference(
        batch,
        X,
        target,
        parameters,
    )
    reference = heterogeneous_normal_equations_reference(
        batch,
        X,
        target,
        parameters,
    )
    if device == "cuda":
        torch.cuda.synchronize()

    assert torch.allclose(raw_loss, reference[0], rtol=2e-6, atol=2e-7)
    assert torch.allclose(loss, reference[0], rtol=2e-6, atol=2e-7)
    assert torch.allclose(gradient, reference[1], rtol=3e-6, atol=3e-7)
    assert torch.equal(
        raw_diagnostics.invalid_fraction,
        reference[3].invalid_fraction,
    )
    assert torch.equal(
        diagnostics.domain_violation_fraction,
        reference[3].domain_violation_fraction,
    )
    assert torch.equal(
        diagnostics.overflow_fraction,
        reference[3].overflow_fraction,
    )


def test_search_scorers_do_not_use_per_program_formula_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch = _mixed_batch("cpu")
    X, target = _data("cpu")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("per-program FormulaProgram baseline was used")

    monkeypatch.setattr(FormulaProgram, "normal_equations", forbidden)
    raw_loss, _raw_diagnostics = heterogeneous_loss_reference(batch, X, target)
    loss, gradient, _diagnostics = heterogeneous_loss_gradient_reference(
        batch,
        X,
        target,
    )

    assert torch.all(torch.isfinite(raw_loss))
    assert torch.all(torch.isfinite(loss))
    assert torch.all(torch.isfinite(gradient))


@pytest.mark.parametrize("device", DEVICES)
def test_search_scorers_isolate_strict_domain_failures(device: str) -> None:
    irs = [
        _ir(["x", "p0", "sub", "log"]),
        _ir(["x", 0.0, "div"]),
        _ir(["p0", "x", "mul", "p1", "add"]),
    ]
    parameters = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.2, 0.0],
        ],
        device=device,
    )
    batch = ap.ProgramBatch.from_irs(
        irs,
        parameters,
        max_nodes=8,
        parameter_slots=3,
        device=device,
    )
    X = torch.stack(
        (
            torch.linspace(0.1, 0.9, 31, device=device),
            torch.ones(31, device=device),
        ),
        dim=1,
    )
    target = torch.zeros(31, device=device)

    raw_loss, raw_diagnostics = heterogeneous_loss_reference(batch, X, target)
    loss, gradient, diagnostics = heterogeneous_loss_gradient_reference(
        batch,
        X,
        target,
    )
    reference = heterogeneous_normal_equations_reference(batch, X, target)
    if device == "cuda":
        torch.cuda.synchronize()

    assert torch.isinf(raw_loss[:2]).all()
    assert torch.isinf(loss[:2]).all()
    assert torch.isfinite(raw_loss[2])
    assert torch.isfinite(loss[2])
    assert torch.all(gradient[:2] == 0)
    assert torch.all(torch.isfinite(gradient[2]))
    assert torch.all(raw_diagnostics.invalid_fraction[:2] > 0)
    assert torch.all(diagnostics.domain_violation_fraction[:2] > 0)
    assert diagnostics.invalid_fraction[2].item() == 0.0
    assert diagnostics.domain_violation_fraction[2].item() == 0.0
    assert torch.equal(torch.isinf(loss), torch.isinf(reference[0]))
    assert torch.equal(gradient, reference[1])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_search_scorers_support_cpu_floating_dtypes(dtype: torch.dtype) -> None:
    batch = _mixed_batch("cpu", dtype=dtype)
    X, target = _data("cpu", dtype=dtype)

    loss, gradient, diagnostics = heterogeneous_loss_gradient_reference(
        batch,
        X,
        target,
    )
    reference = heterogeneous_normal_equations_reference(batch, X, target)

    assert loss.dtype == dtype
    assert gradient.dtype == dtype
    assert torch.allclose(loss, reference[0], rtol=2e-6, atol=2e-7)
    assert torch.allclose(gradient, reference[1], rtol=3e-6, atol=3e-7)
    assert not torch.any(diagnostics.invalid_fraction > 0)
