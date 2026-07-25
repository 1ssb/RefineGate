#!/usr/bin/env python
"""Benchmark batched constant refinement for compact EML expression forests."""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "subject") not in sys.path:
    sys.path.insert(0, str(ROOT / "subject"))

import numpy as np
import torch

import arraypull as ap
from gpu.common import bootstrap_median_ci, environment_snapshot, robust_summary, utc_stamp, write_json

from _benchlib import require_cuda


def _make_depth1_refinement_forest(
    *,
    programs: int,
    parameter_slots: int,
    seed: int,
    alpha: float,
    device: str,
) -> tuple[ap.ExpressionForest, torch.Tensor]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    leaf_types = torch.tensor([[ap.LEAF_PARAMETER, ap.LEAF_VARIABLE]], dtype=torch.int8).repeat(programs, 1)
    leaf_indices = torch.zeros((programs, 2), dtype=torch.int16)
    leaf_indices[:, 0] = 0
    initial = 0.2 + 1.6 * torch.rand((programs, parameter_slots), generator=generator, dtype=torch.float32)
    if parameter_slots > 1:
        initial[:, 1:] = 1.0 + 0.4 * torch.rand((programs, parameter_slots - 1), generator=generator, dtype=torch.float32)
    forest = ap.ExpressionForest.from_eml(
        depth=1,
        leaf_types=leaf_types.to(device),
        leaf_indices=leaf_indices.to(device),
        parameters=initial.to(device),
        alpha=alpha,
        variable_names=("x",),
    )
    return forest, initial.to(device)


def _cuda_wall_seconds(function) -> tuple[float, Any, int]:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result = function()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    return elapsed, result, int(torch.cuda.max_memory_allocated())


def _summarize_tensor(value: torch.Tensor) -> dict[str, float]:
    finite = value.detach().float().cpu()
    finite = finite[torch.isfinite(finite)]
    if finite.numel() == 0:
        return {"count": 0, "median": math.nan, "mean": math.nan, "minimum": math.nan, "maximum": math.nan}
    return {
        "count": int(finite.numel()),
        "median": float(torch.median(finite)),
        "mean": float(torch.mean(finite)),
        "minimum": float(torch.min(finite)),
        "maximum": float(torch.max(finite)),
    }


def _result_record(
    *,
    method: str,
    elapsed: float,
    losses: torch.Tensor,
    parameters: torch.Tensor,
    peak_allocated: int,
    true_theta: float,
    target_loss: float,
    diagnostics: Any,
    condition_number: torch.Tensor | None = None,
) -> dict[str, Any]:
    finite = torch.isfinite(losses)
    success = finite & (losses <= float(target_loss))
    parameter_error = torch.abs(parameters[:, 0] - float(true_theta)) if int(parameters.shape[1]) else torch.empty_like(losses)
    return {
        "method": method,
        "time_seconds": float(elapsed),
        "expressions_refined_per_second": float(int(losses.numel()) / elapsed) if elapsed > 0 else math.inf,
        "final_loss": _summarize_tensor(losses),
        "success_rate": float(torch.mean(success.to(torch.float32)).detach().cpu()),
        "finite_rate": float(torch.mean(finite.to(torch.float32)).detach().cpu()),
        "parameter_error": _summarize_tensor(parameter_error),
        "peak_allocated_bytes": int(peak_allocated),
        "invalid_fraction": (
            _summarize_tensor(diagnostics.invalid_fraction)
            if diagnostics is not None and getattr(diagnostics, "invalid_fraction", None) is not None
            else None
        ),
        "condition_number": _summarize_tensor(condition_number) if condition_number is not None else None,
    }


def _run_arraypull_method(
    *,
    method: str,
    X: torch.Tensor,
    y: torch.Tensor,
    initial: torch.Tensor,
    programs: int,
    parameter_slots: int,
    seed: int,
    alpha: float,
    steps: int,
    lr: float,
    target_loss: float,
    true_theta: float,
) -> dict[str, Any]:
    forest, _ = _make_depth1_refinement_forest(
        programs=programs,
        parameter_slots=parameter_slots,
        seed=seed,
        alpha=alpha,
        device="cuda",
    )

    def run():
        if method == "none":
            loss, _gradient, _normal, diagnostics = forest.normal_equations(X, y, initial)
            return loss, initial, diagnostics, None
        if method == "adam":
            result = forest.fit(X, y, optimizer="adam", steps=steps, lr=lr, parameters=initial)
            loss, _gradient, _normal, diagnostics = forest.normal_equations(X, y, result.parameters)
            return loss, result.parameters, diagnostics, None
        if method == "levenberg_marquardt":
            result = forest.fit(
                X,
                y,
                optimizer=method,
                steps=steps,
                parameters=initial,
                initial_damping=1e-3,
            )
            return result.losses, result.parameters, result.diagnostics, result.condition_number
        result = forest.fit(
            X,
            y,
            optimizer=method,
            steps=steps,
            lr=lr,
            parameters=initial,
            initial_damping=1e-3,
            adam_fallback_steps=max(4, min(steps, 8)),
        )
        return result.losses, result.parameters, result.diagnostics, result.condition_number

    elapsed, result_tuple, peak = _cuda_wall_seconds(run)
    losses, parameters, diagnostics, condition_number = result_tuple
    return _result_record(
        method=method,
        elapsed=elapsed,
        losses=losses,
        parameters=parameters,
        peak_allocated=peak,
        true_theta=true_theta,
        target_loss=target_loss,
        diagnostics=diagnostics,
        condition_number=condition_number,
    )


def _run_pytorch_adam_method(
    *,
    X: torch.Tensor,
    y: torch.Tensor,
    initial: torch.Tensor,
    alpha: float,
    steps: int,
    lr: float,
    target_loss: float,
    true_theta: float,
) -> dict[str, Any]:
    def run():
        params = initial.detach().clone().requires_grad_(True)
        optimizer = torch.optim.Adam([params], lr=float(lr))
        for _ in range(int(steps)):
            optimizer.zero_grad(set_to_none=True)
            prediction = torch.exp(float(alpha) * params[:, 0:1]) - torch.log(X[:, 0]).unsqueeze(0)
            losses = 0.5 * torch.mean((prediction - y.unsqueeze(0)) ** 2, dim=1)
            torch.sum(losses).backward()
            optimizer.step()
        with torch.no_grad():
            prediction = torch.exp(float(alpha) * params[:, 0:1]) - torch.log(X[:, 0]).unsqueeze(0)
            losses = 0.5 * torch.mean((prediction - y.unsqueeze(0)) ** 2, dim=1)
        return losses.detach(), params.detach()

    elapsed, result_tuple, peak = _cuda_wall_seconds(run)
    losses, parameters = result_tuple
    return _result_record(
        method="pytorch_adam",
        elapsed=elapsed,
        losses=losses,
        parameters=parameters,
        peak_allocated=peak,
        true_theta=true_theta,
        target_loss=target_loss,
        diagnostics=None,
        condition_number=None,
    )


def _scipy_baseline(
    *,
    method: str,
    X: np.ndarray,
    y: np.ndarray,
    initial: np.ndarray,
    alpha: float,
    target_loss: float,
    max_steps: int,
) -> dict[str, Any]:
    try:
        import scipy.optimize as opt
    except Exception as exc:
        return {"method": method, "available": False, "error": repr(exc)}

    losses: list[float] = []
    successes = 0
    started = time.perf_counter()
    for theta0 in initial:
        def residual(theta):
            return np.exp(alpha * theta[0]) - np.log(X[:, 0]) - y

        def loss_and_grad(theta):
            r = residual(theta)
            loss = 0.5 * float(np.mean(r * r))
            grad = np.zeros_like(theta)
            grad[0] = float(np.mean(r * alpha * np.exp(alpha * theta[0])))
            return loss, grad

        if method == "scipy_l_bfgs_b":
            result = opt.minimize(loss_and_grad, theta0, jac=True, method="L-BFGS-B", options={"maxiter": int(max_steps)})
            loss = float(result.fun)
        else:
            result = opt.least_squares(residual, theta0, max_nfev=int(max_steps))
            loss = 0.5 * float(np.mean(result.fun * result.fun))
        losses.append(loss)
        successes += int(math.isfinite(loss) and loss <= target_loss)
    elapsed = time.perf_counter() - started
    return {
        "method": method,
        "available": True,
        "time_seconds": elapsed,
        "expressions_refined_per_second": float(len(initial) / elapsed) if elapsed > 0 else math.inf,
        "final_loss": {
            "count": len(losses),
            "median": float(statistics.median(losses)) if losses else math.nan,
            "mean": float(statistics.fmean(losses)) if losses else math.nan,
            "minimum": float(min(losses)) if losses else math.nan,
            "maximum": float(max(losses)) if losses else math.nan,
        },
        "success_rate": float(successes / max(1, len(initial))),
    }


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_method: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_method.setdefault(str(record["method"]), []).append(record)
    out: dict[str, Any] = {}
    for method, rows in by_method.items():
        times = [float(row["time_seconds"]) for row in rows if "time_seconds" in row]
        throughput = [float(row["expressions_refined_per_second"]) for row in rows if "expressions_refined_per_second" in row]
        success = [float(row["success_rate"]) for row in rows if "success_rate" in row]
        median_losses = [float(row["final_loss"]["median"]) for row in rows if isinstance(row.get("final_loss"), dict)]
        out[method] = {
            "time_seconds": robust_summary(times),
            "expressions_refined_per_second": robust_summary(throughput),
            "success_rate": robust_summary(success),
            "median_final_loss": robust_summary(median_losses),
            "time_ci": bootstrap_median_ci(times),
            "throughput_ci": bootstrap_median_ci(throughput),
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--programs", type=int, default=2048)
    parser.add_argument("--samples", type=int, nargs="+", default=[128, 512, 2048])
    parser.add_argument("--parameters", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.01])
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.08)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--target-loss", type=float, default=1e-8)
    parser.add_argument("--include-scipy", action="store_true")
    parser.add_argument("--scipy-expressions", type=int, default=16)
    args = parser.parse_args()
    require_cuda()
    if args.quick:
        args.samples = args.samples[:2]
        args.parameters = [value for value in args.parameters if value in (1, 4, 8)]
        args.noise = args.noise[:1]
        args.seeds = min(args.seeds, 3)

    payload: dict[str, Any] = {
        "run_id": utc_stamp("constant_refinement"),
        "arguments": vars(args),
        "environment": environment_snapshot(),
        "experiment_scope": {
            "implemented": "depth-1 compact EML constant refinement with fused Triton normal equations",
            "not_implemented": [
                "heterogeneous mixed-operator IR",
                "fused Triton normal equations for depths greater than 1",
                "full symbolic structural search",
                "SRBench or PySR/EvoGP end-to-end comparison",
            ],
        },
        "rows": [],
    }

    true_theta = 2.25
    for sample_count in args.samples:
        for parameter_slots in args.parameters:
            for noise in args.noise:
                records: list[dict[str, Any]] = []
                for seed in range(int(args.seeds)):
                    generator = torch.Generator(device="cpu")
                    generator.manual_seed(10_000 + seed + int(sample_count) * 13 + int(parameter_slots) * 101)
                    X = 1.2 + 0.9 * torch.rand((int(sample_count), 1), generator=generator, dtype=torch.float32)
                    clean = torch.exp(torch.tensor(args.alpha * true_theta, dtype=torch.float32)) - torch.log(X[:, 0])
                    if float(noise) > 0:
                        clean = clean + float(noise) * torch.randn(clean.shape, generator=generator, dtype=torch.float32)
                    X_cuda = X.to("cuda")
                    y_cuda = clean.to("cuda")
                    forest, initial = _make_depth1_refinement_forest(
                        programs=int(args.programs),
                        parameter_slots=int(parameter_slots),
                        seed=20_000 + seed,
                        alpha=float(args.alpha),
                        device="cuda",
                    )
                    del forest
                    for method in ("none", "adam", "levenberg_marquardt", "auto"):
                        records.append(
                            _run_arraypull_method(
                                method=method,
                                X=X_cuda,
                                y=y_cuda,
                                initial=initial,
                                programs=int(args.programs),
                                parameter_slots=int(parameter_slots),
                                seed=20_000 + seed,
                                alpha=float(args.alpha),
                                steps=int(args.steps),
                                lr=float(args.lr),
                                target_loss=float(args.target_loss if noise == 0 else max(args.target_loss, noise * noise)),
                                true_theta=true_theta,
                            )
                        )
                    records.append(
                        _run_pytorch_adam_method(
                            X=X_cuda,
                            y=y_cuda,
                            initial=initial,
                            alpha=float(args.alpha),
                            steps=int(args.steps),
                            lr=float(args.lr),
                            target_loss=float(args.target_loss if noise == 0 else max(args.target_loss, noise * noise)),
                            true_theta=true_theta,
                        )
                    )
                    if args.include_scipy:
                        initial_np = initial[: int(args.scipy_expressions)].detach().cpu().numpy()
                        X_np = X.numpy()
                        y_np = clean.numpy()
                        for method in ("scipy_l_bfgs_b", "scipy_least_squares"):
                            records.append(
                                _scipy_baseline(
                                    method=method,
                                    X=X_np,
                                    y=y_np,
                                    initial=initial_np,
                                    alpha=float(args.alpha),
                                    target_loss=float(args.target_loss if noise == 0 else max(args.target_loss, noise * noise)),
                                    max_steps=int(args.steps),
                                )
                            )
                row = {
                    "programs": int(args.programs),
                    "samples": int(sample_count),
                    "parameter_slots": int(parameter_slots),
                    "noise": float(noise),
                    "seeds": int(args.seeds),
                    "records": records,
                    "summary_by_method": _aggregate(records),
                }
                payload["rows"].append(row)

    raw_path = ROOT / "gpu" / "results" / "raw" / f"constant_refinement_{payload['run_id']}.json"
    summary_path = ROOT / "results" / "constant_refinement" / "summary.json"
    write_json(raw_path, payload)
    write_json(summary_path, payload)
    print(raw_path)
    print(summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
