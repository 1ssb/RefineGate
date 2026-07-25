from __future__ import annotations

import numpy as np
import pytest
import torch

import arraypull as ap
from arraypull.kernels.heterogeneous_stats import (
    heterogeneous_normal_equations,
    heterogeneous_normal_equations_reference,
)
from arraypull.search.lookahead import gauss_newton_lookahead
from arraypull.search.ranking import ranking_metrics


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required"
)


def _ir(tokens: list[str | float]) -> ap.NativeExpressionIR:
    return ap.NativeExpressionIR.from_postfix(
        tokens,
        variables=("x", "y"),
        parameters=("p0", "p1", "p2"),
    )


def _mixed_batch() -> ap.ProgramBatch:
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
        dtype=torch.float32,
    )
    return ap.ProgramBatch.from_irs(
        irs,
        parameters,
        max_nodes=12,
        parameter_slots=3,
        device="cuda",
    )


def test_program_batch_tracks_structural_reuse() -> None:
    ir = _ir(["p0", "x", "mul", "p1", "add"])
    batch = ap.ProgramBatch.from_irs(
        [ir, ir, _ir(["p0", "x", "mul", "p1", "sub"])],
        torch.zeros((3, 3)),
        max_nodes=8,
        parameter_slots=3,
    )

    assert batch.programs == 3
    assert batch.unique_signatures == 2
    assert batch.reuse_ratio == pytest.approx(1.5)
    assert batch.max_stack == 2
    assert torch.equal(
        batch.active_parameter_mask,
        torch.tensor(
            [
                [True, True, False],
                [True, True, False],
                [True, True, False],
            ]
        ),
    )


def test_fused_heterogeneous_statistics_match_materialized_reference() -> None:
    batch = _mixed_batch()
    X = torch.stack(
        (
            torch.linspace(0.3, 1.1, 67, device="cuda"),
            torch.linspace(0.5, 1.3, 67, device="cuda"),
        ),
        dim=1,
    )
    target = 0.8 * X[:, 0] - 0.2 * X[:, 1] + 0.4

    actual = heterogeneous_normal_equations(batch, X, target)
    expected = heterogeneous_normal_equations_reference(batch, X, target)
    torch.cuda.synchronize()

    assert torch.allclose(actual[0], expected[0], rtol=2e-5, atol=2e-5)
    assert torch.allclose(actual[1], expected[1], rtol=5e-5, atol=5e-5)
    assert torch.allclose(actual[2], expected[2], rtol=8e-5, atol=8e-5)
    assert torch.max(actual[3].invalid_fraction).item() == 0.0
    assert torch.max(torch.abs(actual[2] - actual[2].transpose(-1, -2))).item() < 2e-5
    assert torch.min(torch.linalg.eigvalsh(actual[2])).item() >= -2e-4


def test_invalid_heterogeneous_programs_are_isolated() -> None:
    irs = [
        _ir(["x", "p0", "sub", "log"]),
        _ir(["x", 0.0, "div"]),
        _ir(["p0", "x", "mul", "p1", "add"]),
    ]
    batch = ap.ProgramBatch.from_irs(
        irs,
        torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.2, 0.0]]),
        max_nodes=8,
        parameter_slots=3,
        device="cuda",
    )
    X = torch.linspace(0.1, 0.9, 31, device="cuda").reshape(-1, 1)
    X = torch.cat((X, torch.ones_like(X)), dim=1)
    target = torch.zeros(31, device="cuda")

    loss, gradient, normal, diagnostics = heterogeneous_normal_equations(
        batch, X, target
    )
    torch.cuda.synchronize()

    assert torch.isinf(loss[:2]).all()
    assert torch.isfinite(loss[2])
    assert torch.all(gradient[:2] == 0)
    assert torch.all(normal[:2] == 0)
    assert torch.all(diagnostics.domain_violation_fraction[:2] > 0)
    assert diagnostics.invalid_fraction[2].item() == 0.0


def test_finite_values_with_overflowing_derivatives_are_rejected() -> None:
    ir = _ir(["p0", "x", "mul", "exp"])
    batch = ap.ProgramBatch.from_irs(
        [ir],
        torch.tensor([[8.0e-4, 0.0, 0.0]]),
        max_nodes=8,
        parameter_slots=3,
        device="cuda",
    )
    X = torch.tensor([[1.0e5, 1.0]], device="cuda")
    target = torch.zeros(1, device="cuda")

    loss, gradient, normal, diagnostics = heterogeneous_normal_equations(
        batch, X, target
    )
    reference = heterogeneous_normal_equations_reference(
        batch, X, target
    )
    torch.cuda.synchronize()

    assert torch.isinf(loss).all()
    assert torch.all(gradient == 0)
    assert torch.all(normal == 0)
    assert diagnostics.invalid_fraction.item() == 1.0
    assert diagnostics.overflow_fraction.item() == 1.0
    assert torch.equal(torch.isinf(loss), torch.isinf(reference[0]))
    assert torch.equal(gradient, reference[1])
    assert torch.equal(normal, reference[2])


def test_gauss_newton_lookahead_matches_reference_and_improves_affine_loss() -> None:
    irs = [_ir(["p0", "x", "mul", "p1", "add"])] * 17
    generator = torch.Generator().manual_seed(9)
    parameters = torch.randn((17, 3), generator=generator)
    batch = ap.ProgramBatch.from_irs(
        irs,
        parameters,
        max_nodes=8,
        parameter_slots=3,
        device="cuda",
    )
    X = torch.stack(
        (
            torch.linspace(-1.0, 1.0, 97, device="cuda"),
            torch.ones(97, device="cuda"),
        ),
        dim=1,
    )
    target = 1.7 * X[:, 0] - 0.35

    fused = gauss_newton_lookahead(batch, X, target, engine="triton")
    reference = gauss_newton_lookahead(batch, X, target, engine="reference")
    torch.cuda.synchronize()

    assert torch.allclose(fused.trial_loss, reference.trial_loss, rtol=1e-4, atol=1e-6)
    assert torch.all(fused.trial_loss < fused.initial_loss)
    assert torch.all(fused.actual_reduction > 0)
    assert torch.all(fused.solve_ok)


def test_ranking_metrics_report_false_discards_and_target_rank() -> None:
    reference = np.array([0.0, 0.1, 0.2, 0.3, 1.0, 2.0, np.inf, 4.0, 5.0, 6.0])
    approximate = np.array([0.0, 2.0, 0.1, 0.2, 1.0, 3.0, np.inf, 4.0, 5.0, 6.0])
    metrics = ranking_metrics(
        approximate,
        reference,
        top_fraction=0.2,
        target_mask=np.array([True] + [False] * 9),
    )

    assert metrics.top_recall == pytest.approx(0.5)
    assert metrics.false_discard_rate == pytest.approx(0.5)
    assert metrics.target_best_rank == 1
    assert metrics.kendall_tau > 0.5
