#!/usr/bin/env python
"""Population-scale correctness audit for heterogeneous sufficient statistics."""

from __future__ import annotations

import dataclasses
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

import arraypull as ap
from arraypull.kernels.heterogeneous_stats import (
    heterogeneous_normal_equations,
    heterogeneous_normal_equations_reference,
)
from gpu.benchmarks.candidate_bank import build_candidate_bank
from gpu.benchmarks.high_budget_reference import build_jax_runtime, jax_inputs
from gpu.common import environment_snapshot, utc_stamp, write_json


def _mapping(config: DictConfig) -> dict[str, Any]:
    value = OmegaConf.to_container(config, resolve=True)
    assert isinstance(value, dict)
    return value


def _comparison(
    observed: np.ndarray,
    reference: np.ndarray,
    *,
    atol: float,
    rtol: float,
) -> dict[str, Any]:
    finite = np.isfinite(observed) & np.isfinite(reference)
    equal_nonfinite = (
        (np.isnan(observed) & np.isnan(reference))
        | (np.isposinf(observed) & np.isposinf(reference))
        | (np.isneginf(observed) & np.isneginf(reference))
    )
    relative = np.full(observed.shape, np.nan, dtype=np.float64)
    close = np.zeros(observed.shape, dtype=bool)
    difference = np.abs(observed[finite] - reference[finite])
    scale = np.maximum(
        np.maximum(
            np.abs(observed[finite]),
            np.abs(reference[finite]),
        ),
        1.0,
    )
    relative[finite] = difference / scale
    close[finite] = (
        difference <= atol + rtol * np.abs(reference[finite])
    )
    total = observed.size
    if total == 0:
        return {
            "elements": 0,
            "finite_pairs": 0,
            "nonfinite_pairs": 0,
            "close_fraction": math.nan,
            "median_relative_difference": math.nan,
            "p99_relative_difference": math.nan,
            "maximum_relative_difference": math.nan,
            "atol": atol,
            "rtol": rtol,
        }
    return {
        "elements": int(total),
        "finite_pairs": int(np.sum(finite)),
        "nonfinite_pairs": int(np.sum(equal_nonfinite)),
        "close_fraction": float(
            np.sum((close & finite) | equal_nonfinite) / total
        ),
        "median_relative_difference": (
            float(np.median(relative[finite])) if np.any(finite) else math.nan
        ),
        "p99_relative_difference": (
            float(np.quantile(relative[finite], 0.99))
            if np.any(finite)
            else math.nan
        ),
        "maximum_relative_difference": (
            float(np.max(relative[finite])) if np.any(finite) else math.nan
        ),
        "atol": atol,
        "rtol": rtol,
    }


def _program_close_mask(
    observed: np.ndarray,
    reference: np.ndarray,
    *,
    atol: float,
    rtol: float,
) -> np.ndarray:
    """Return one all-elements agreement flag per population member."""

    if observed.shape != reference.shape or observed.ndim < 1:
        raise ValueError("program comparisons require equal, non-scalar arrays")
    finite = np.isfinite(observed) & np.isfinite(reference)
    equal_nonfinite = (
        (np.isnan(observed) & np.isnan(reference))
        | (np.isposinf(observed) & np.isposinf(reference))
        | (np.isneginf(observed) & np.isneginf(reference))
    )
    close = np.zeros(observed.shape, dtype=bool)
    close[finite] = np.abs(observed[finite] - reference[finite]) <= (
        atol + rtol * np.abs(reference[finite])
    )
    elementwise = close | equal_nonfinite
    if elementwise.ndim == 1:
        return elementwise
    return np.all(elementwise, axis=tuple(range(1, elementwise.ndim)))


def _stable_reference_mask(
    fp32: tuple[np.ndarray, np.ndarray, np.ndarray],
    fp64: tuple[np.ndarray, np.ndarray, np.ndarray],
    fp32_invalid: np.ndarray,
    fp64_invalid: np.ndarray,
    tolerances: dict[str, Any],
) -> np.ndarray:
    stable = fp32_invalid == fp64_invalid
    for name, observed, reference in zip(
        ("loss", "gradient", "normal"),
        fp32,
        fp64,
        strict=True,
    ):
        stable &= _program_close_mask(
            observed,
            reference,
            atol=float(tolerances[f"{name}_atol"]),
            rtol=float(tolerances[f"{name}_rtol"]),
        )
    return stable


def _subset_batch(
    batch: ap.ProgramBatch,
    indices: np.ndarray,
) -> ap.ProgramBatch:
    irs = [batch.irs[int(index)] for index in indices]
    return ap.ProgramBatch.from_irs(
        irs,
        batch.parameters.detach().cpu()[
            torch.as_tensor(indices, dtype=torch.long)
        ],
        max_nodes=batch.max_nodes,
        max_stack=batch.max_stack,
        parameter_slots=batch.parameter_slots,
    )


def _program_discrepancy(
    observed: tuple[np.ndarray, np.ndarray, np.ndarray],
    reference: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    per_program = np.zeros(observed[0].shape[0], dtype=np.float64)
    for actual, expected in zip(observed, reference, strict=True):
        finite = np.isfinite(actual) & np.isfinite(expected)
        difference = np.zeros(actual.shape, dtype=np.float64)
        difference[finite] = (
            np.abs(actual[finite] - expected[finite])
            / np.maximum(
                np.maximum(
                    np.abs(actual[finite]),
                    np.abs(expected[finite]),
                ),
                1.0,
            )
        )
        difference[np.isfinite(actual) != np.isfinite(expected)] = np.inf
        if difference.ndim > 1:
            difference = np.amax(
                difference,
                axis=tuple(range(1, difference.ndim)),
            )
        per_program = np.maximum(per_program, difference)
    return per_program


def _reference_indices(
    invalid: np.ndarray,
    discrepancy: np.ndarray,
    count: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    valid_indices = np.flatnonzero(~invalid)
    invalid_indices = np.flatnonzero(invalid)
    worst_count = min(count // 2, valid_indices.size)
    worst = valid_indices[
        np.argsort(discrepancy[valid_indices], kind="stable")[::-1][
            :worst_count
        ]
    ]
    invalid_count = min(count // 4, invalid_indices.size)
    excluded = np.concatenate((worst, invalid_indices))
    remaining_valid = np.setdiff1d(
        valid_indices,
        excluded,
        assume_unique=False,
    )
    random_count = min(
        count - worst_count - invalid_count,
        remaining_valid.size,
    )
    selected = np.concatenate(
        (
            worst,
            rng.choice(
                remaining_valid,
                size=random_count,
                replace=False,
            ),
            rng.choice(
                invalid_indices,
                size=invalid_count,
                replace=False,
            ),
        )
    )
    if selected.size < count:
        remaining = np.setdiff1d(
            np.arange(invalid.size),
            selected,
            assume_unique=False,
        )
        selected = np.concatenate(
            (
                selected,
                rng.choice(
                    remaining,
                    size=count - selected.size,
                    replace=False,
                ),
            )
        )
    rng.shuffle(selected)
    return selected


@hydra.main(
    version_base=None,
    config_path="config",
    config_name="heterogeneous_correctness",
)
def main(cfg: DictConfig) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    experiment = _mapping(cfg.experiment)
    equation = _mapping(cfg.equation)
    lookahead = _mapping(cfg.lookahead)
    reference_cfg = _mapping(cfg.reference)
    tolerances = _mapping(cfg.tolerances)
    run_id = utc_stamp("heterogeneous_correctness")
    output = ROOT / str(cfg.output.directory) / run_id
    output.mkdir(parents=True, exist_ok=True)
    (output / "resolved_config.yaml").write_text(
        OmegaConf.to_yaml(cfg, resolve=True),
        encoding="utf-8",
    )

    first_bank = build_candidate_bank(
        equation,
        experiment,
        seed=int(experiment["seed"]) + int(experiment["bank_seeds"][0]),
    )
    first_jax = jax_inputs(first_bank)
    runtime = build_jax_runtime(
        first_jax,
        max_stack=int(experiment["max_stack"]),
        parameter_slots=int(experiment["parameter_slots"]),
        full_steps=int(reference_cfg["full_steps"]),
        damping=float(lookahead["damping"]),
        diagonal_scaling=bool(lookahead["diagonal_scaling"]),
        scale_floor=float(lookahead["scale_floor"]),
        max_step_norm=float(lookahead["max_step_norm"]),
        max_abs_parameter=float(lookahead["max_abs_parameter"]),
        acceptance_threshold=float(reference_cfg["acceptance_threshold"]),
    )

    rows = []
    for seed_index, bank_seed in enumerate(experiment["bank_seeds"]):
        seed = int(experiment["seed"]) + int(bank_seed)
        bank = (
            first_bank
            if seed_index == 0
            else build_candidate_bank(equation, experiment, seed=seed)
        )
        cuda_bank = bank.to("cuda")
        torch.cuda.synchronize()
        started = time.perf_counter()
        ap_loss, ap_gradient, ap_normal, ap_diagnostics = (
            heterogeneous_normal_equations(
                cuda_bank.batch,
                cuda_bank.X_train,
                cuda_bank.y_train,
            )
        )
        torch.cuda.synchronize()
        arraypull_seconds = time.perf_counter() - started
        jax_bank = jax_inputs(bank)
        jax_output = runtime.one_step(*jax_bank.one_step_arguments())
        jax_output[3].block_until_ready()

        ap_arrays = (
            ap_loss.detach().cpu().numpy(),
            ap_gradient.detach().cpu().numpy(),
            ap_normal.detach().cpu().numpy(),
        )
        jax_arrays = tuple(np.asarray(jax_output[index]) for index in range(3))
        ap_invalid = (
            ap_diagnostics.invalid_fraction.detach().cpu().numpy() > 0
        )
        jax_invalid = np.asarray(jax_output[9][0]) > 0
        valid = ~(ap_invalid | jax_invalid)
        comparisons = {
            "loss": _comparison(
                ap_arrays[0],
                jax_arrays[0],
                atol=float(tolerances["loss_atol"]),
                rtol=float(tolerances["loss_rtol"]),
            ),
            "gradient": _comparison(
                ap_arrays[1][valid],
                jax_arrays[1][valid],
                atol=float(tolerances["gradient_atol"]),
                rtol=float(tolerances["gradient_rtol"]),
            ),
            "normal": _comparison(
                ap_arrays[2][valid],
                jax_arrays[2][valid],
                atol=float(tolerances["normal_atol"]),
                rtol=float(tolerances["normal_rtol"]),
            ),
        }

        discrepancy = _program_discrepancy(ap_arrays, jax_arrays)
        subset_indices = _reference_indices(
            ap_invalid,
            discrepancy,
            int(experiment["reference_subset"]),
            seed ^ 0xA391,
        )
        subset = _subset_batch(bank.batch, subset_indices)
        subset_cuda = subset.to("cuda")
        subset_ap = heterogeneous_normal_equations(
            subset_cuda,
            cuda_bank.X_train,
            cuda_bank.y_train,
        )
        torch.cuda.synchronize()
        subset_reference = heterogeneous_normal_equations_reference(
            subset,
            bank.X_train,
            bank.y_train,
        )
        subset_reference64 = heterogeneous_normal_equations_reference(
            subset,
            bank.X_train.to(torch.float64),
            bank.y_train.to(torch.float64),
            parameters=subset.parameters.to(torch.float64),
        )
        subset_reference_arrays = tuple(
            tensor.detach().cpu().numpy()
            for tensor in subset_reference[:3]
        )
        subset_reference64_arrays = tuple(
            tensor.detach().cpu().numpy()
            for tensor in subset_reference64[:3]
        )
        subset_ap_arrays = tuple(
            tensor.detach().cpu().numpy() for tensor in subset_ap[:3]
        )
        subset_jax_arrays = tuple(
            array[subset_indices] for array in jax_arrays
        )
        subset_reference_invalid = (
            subset_reference[3].invalid_fraction.detach().cpu().numpy() > 0
        )
        subset_reference64_invalid = (
            subset_reference64[3].invalid_fraction.detach().cpu().numpy() > 0
        )
        reference_stable = _stable_reference_mask(
            subset_reference_arrays,
            subset_reference64_arrays,
            subset_reference_invalid,
            subset_reference64_invalid,
            tolerances,
        )
        analytical_comparisons = {
            "loss": _comparison(
                subset_ap[0].detach().cpu().numpy(),
                subset_reference[0].detach().cpu().numpy(),
                atol=float(tolerances["loss_atol"]),
                rtol=float(tolerances["loss_rtol"]),
            ),
            "gradient": _comparison(
                subset_ap[1].detach().cpu().numpy(),
                subset_reference[1].detach().cpu().numpy(),
                atol=float(tolerances["gradient_atol"]),
                rtol=float(tolerances["gradient_rtol"]),
            ),
            "normal": _comparison(
                subset_ap[2].detach().cpu().numpy(),
                subset_reference[2].detach().cpu().numpy(),
                atol=float(tolerances["normal_atol"]),
                rtol=float(tolerances["normal_rtol"]),
            ),
        }
        high_precision_comparisons = {
            "loss": _comparison(
                subset_ap_arrays[0],
                subset_reference64_arrays[0],
                atol=float(tolerances["loss_atol"]),
                rtol=float(tolerances["loss_rtol"]),
            ),
            "gradient": _comparison(
                subset_ap_arrays[1],
                subset_reference64_arrays[1],
                atol=float(tolerances["gradient_atol"]),
                rtol=float(tolerances["gradient_rtol"]),
            ),
            "normal": _comparison(
                subset_ap_arrays[2],
                subset_reference64_arrays[2],
                atol=float(tolerances["normal_atol"]),
                rtol=float(tolerances["normal_rtol"]),
            ),
        }
        stable_high_precision_comparisons = {
            "loss": _comparison(
                subset_ap_arrays[0][reference_stable],
                subset_reference64_arrays[0][reference_stable],
                atol=float(tolerances["loss_atol"]),
                rtol=float(tolerances["loss_rtol"]),
            ),
            "gradient": _comparison(
                subset_ap_arrays[1][reference_stable],
                subset_reference64_arrays[1][reference_stable],
                atol=float(tolerances["gradient_atol"]),
                rtol=float(tolerances["gradient_rtol"]),
            ),
            "normal": _comparison(
                subset_ap_arrays[2][reference_stable],
                subset_reference64_arrays[2][reference_stable],
                atol=float(tolerances["normal_atol"]),
                rtol=float(tolerances["normal_rtol"]),
            ),
        }
        fp32_reference_stability = {
            "loss": _comparison(
                subset_reference_arrays[0],
                subset_reference64_arrays[0],
                atol=float(tolerances["loss_atol"]),
                rtol=float(tolerances["loss_rtol"]),
            ),
            "gradient": _comparison(
                subset_reference_arrays[1],
                subset_reference64_arrays[1],
                atol=float(tolerances["gradient_atol"]),
                rtol=float(tolerances["gradient_rtol"]),
            ),
            "normal": _comparison(
                subset_reference_arrays[2],
                subset_reference64_arrays[2],
                atol=float(tolerances["normal_atol"]),
                rtol=float(tolerances["normal_rtol"]),
            ),
        }
        jax_analytical_comparisons = {
            "loss": _comparison(
                jax_arrays[0][subset_indices],
                subset_reference[0].detach().cpu().numpy(),
                atol=float(tolerances["loss_atol"]),
                rtol=float(tolerances["loss_rtol"]),
            ),
            "gradient": _comparison(
                jax_arrays[1][subset_indices],
                subset_reference[1].detach().cpu().numpy(),
                atol=float(tolerances["gradient_atol"]),
                rtol=float(tolerances["gradient_rtol"]),
            ),
            "normal": _comparison(
                jax_arrays[2][subset_indices],
                subset_reference[2].detach().cpu().numpy(),
                atol=float(tolerances["normal_atol"]),
                rtol=float(tolerances["normal_rtol"]),
            ),
        }
        ap_reference_discrepancy = _program_discrepancy(
            subset_ap_arrays,
            subset_reference_arrays,
        )
        jax_reference_discrepancy = _program_discrepancy(
            subset_jax_arrays,
            subset_reference_arrays,
        )
        ap_high_precision_discrepancy = _program_discrepancy(
            subset_ap_arrays,
            subset_reference64_arrays,
        )
        fp32_high_precision_discrepancy = _program_discrepancy(
            subset_reference_arrays,
            subset_reference64_arrays,
        )
        worst_local = np.argsort(
            np.maximum(
                ap_reference_discrepancy,
                jax_reference_discrepancy,
            ),
            kind="stable",
        )[::-1][:5]
        worst_cases = []
        for local_index in worst_local:
            global_index = int(subset_indices[int(local_index)])
            worst_cases.append(
                {
                    "program_index": global_index,
                    "category": bank.categories[global_index],
                    "expression": bank.batch.irs[global_index].render(
                        bank.batch.parameters[global_index].tolist()
                    ),
                    "parameters": bank.batch.parameters[
                        global_index
                    ].tolist(),
                    "arraypull_reference_discrepancy": float(
                        ap_reference_discrepancy[local_index]
                    ),
                    "xla_reference_discrepancy": float(
                        jax_reference_discrepancy[local_index]
                    ),
                    "arraypull_high_precision_discrepancy": float(
                        ap_high_precision_discrepancy[local_index]
                    ),
                    "fp32_reference_high_precision_discrepancy": float(
                        fp32_high_precision_discrepancy[local_index]
                    ),
                    "fp32_reference_stable": bool(
                        reference_stable[local_index]
                    ),
                    "arraypull": {
                        "loss": float(subset_ap_arrays[0][local_index]),
                        "gradient": subset_ap_arrays[1][
                            local_index
                        ].tolist(),
                        "normal": subset_ap_arrays[2][local_index].tolist(),
                    },
                    "xla": {
                        "loss": float(subset_jax_arrays[0][local_index]),
                        "gradient": subset_jax_arrays[1][
                            local_index
                        ].tolist(),
                        "normal": subset_jax_arrays[2][local_index].tolist(),
                    },
                    "analytical": {
                        "loss": float(
                            subset_reference_arrays[0][local_index]
                        ),
                        "gradient": subset_reference_arrays[1][
                            local_index
                        ].tolist(),
                        "normal": subset_reference_arrays[2][
                            local_index
                        ].tolist(),
                    },
                    "analytical_fp64": {
                        "loss": float(
                            subset_reference64_arrays[0][local_index]
                        ),
                        "gradient": subset_reference64_arrays[1][
                            local_index
                        ].tolist(),
                        "normal": subset_reference64_arrays[2][
                            local_index
                        ].tolist(),
                    },
                }
            )

        valid_normal = ap_normal[torch.as_tensor(valid, device="cuda")]
        diagonal_scale = torch.clamp(
            torch.amax(
                torch.abs(torch.diagonal(valid_normal, dim1=-2, dim2=-1)),
                dim=1,
            ),
            min=1.0,
        )
        scaled_normal = valid_normal / diagonal_scale[:, None, None]
        eigenvalues = torch.linalg.eigvalsh(
            0.5 * (scaled_normal + scaled_normal.transpose(-1, -2))
        )
        psd_fail = torch.amin(eigenvalues, dim=1) < (
            -float(tolerances["psd_relative_tolerance"])
        )
        rows.append(
            {
                "seed": int(bank_seed),
                "programs": bank.batch.programs,
                "samples": int(bank.X_train.shape[0]),
                "valid_programs": int(np.sum(valid)),
                "invalid_programs": int(np.sum(ap_invalid)),
                "invalid_mask_agreement": float(
                    np.mean(ap_invalid == jax_invalid)
                ),
                "arraypull_first_measured_seconds": arraypull_seconds,
                "arraypull_xla": comparisons,
                "arraypull_materialized_subset": analytical_comparisons,
                "arraypull_high_precision_subset": high_precision_comparisons,
                "arraypull_high_precision_stable_subset": (
                    stable_high_precision_comparisons
                ),
                "fp32_reference_high_precision": fp32_reference_stability,
                "xla_materialized_subset": jax_analytical_comparisons,
                "reference_subset": int(subset_indices.size),
                "reference_stable_programs": int(np.sum(reference_stable)),
                "reference_unstable_programs": int(
                    np.sum(~reference_stable)
                ),
                "reference_stable_fraction": float(
                    np.mean(reference_stable)
                ),
                "reference_subset_max_cross_framework_discrepancy": float(
                    np.max(discrepancy[subset_indices])
                ),
                "reference_subset_categories": sorted(
                    {
                        bank.categories[int(index)]
                        for index in subset_indices
                    }
                ),
                "worst_analytical_cases": worst_cases,
                "normal_symmetry_max_abs": float(
                    torch.max(
                        torch.abs(
                            valid_normal
                            - valid_normal.transpose(-1, -2)
                        )
                    )
                ),
                "normal_psd_failure_fraction": float(
                    torch.mean(psd_fail.to(torch.float32))
                ),
                "minimum_scaled_normal_eigenvalue": float(
                    torch.min(torch.amin(eigenvalues, dim=1))
                ),
            }
        )
        print(
            f"seed={bank_seed}: valid={int(np.sum(valid))}, "
            f"g-close={comparisons['gradient']['close_fraction']:.6f}, "
            f"H-close={comparisons['normal']['close_fraction']:.6f}"
        )

    required = float(tolerances["required_close_fraction"])
    common_passed = all(
        row["invalid_mask_agreement"] == 1.0
        and row["normal_psd_failure_fraction"] == 0.0
        and all(
            comparison["close_fraction"] >= required
            for comparison in row["arraypull_xla"].values()
        )
        for row in rows
    )
    unconditional_passed = common_passed and all(
        all(
            comparison["close_fraction"] >= required
            for comparison in row[
                "arraypull_materialized_subset"
            ].values()
        )
        for row in rows
    )
    bounded_passed = common_passed and all(
        row["reference_stable_fraction"]
        >= float(reference_cfg["minimum_stable_fraction"])
        and all(
            comparison["close_fraction"] >= required
            for comparison in row[
                "arraypull_high_precision_stable_subset"
            ].values()
        )
        for row in rows
    )
    decision = {
        "heterogeneous_correctness_passed": unconditional_passed,
        "bounded_fp32_kernel_correctness_passed": bounded_passed,
        "unconditional_fp32_scientific_correctness_passed": (
            unconditional_passed
        ),
        "seeds_tested": len(rows),
        "programs_per_seed": int(experiment["population"]),
        "samples_per_seed": int(experiment["train_samples"]),
        "required_close_fraction": required,
        "minimum_reference_stable_fraction": float(
            reference_cfg["minimum_stable_fraction"]
        ),
        "minimum_observed_reference_stable_fraction": min(
            row["reference_stable_fraction"] for row in rows
        ),
        "blocking_failures": (
            []
            if unconditional_passed
            else [
                "Unconditional FP32 agreement fails for finite but numerically unstable expressions, including algebraically cancelling reused parameters."
            ]
        ),
    }
    payload = {
        "run_id": run_id,
        "environment": environment_snapshot(),
        "experiment": experiment,
        "tolerances": tolerances,
        "jax_compile_seconds": {
            "one_step": runtime.one_step_compile_seconds,
            "full": runtime.full_refine_compile_seconds,
        },
        "rows": rows,
        "decision": decision,
    }
    write_json(output / "raw.json", payload)
    write_json(output / "decision.json", decision)
    write_json(ROOT / str(cfg.output.decision), decision)
    print(output / "raw.json")
    print(ROOT / str(cfg.output.decision))


if __name__ == "__main__":
    main()
