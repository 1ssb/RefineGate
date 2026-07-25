#!/usr/bin/env python
"""Reproducible five-bank numerical-containment qualification.

This benchmark reconstructs the central candidate banks declared in
``heterogeneous_correctness.yaml``.  For each bank it compares:

* the uncontained fused FP32 Gauss--Newton scorer;
* the precision-contained scorer; and
* an analytical, all-FP64 Gauss--Newton reference.

The timed fused FP32 baseline also supplies the sufficient statistics used to
label retained instability.  The corpus therefore audits the scorer being
contained, rather than numerical differences in a separate FP32
implementation.

Generated results belong under ``results/numerical_containment`` and are
ignored by Git.  This module deliberately does not update the repository's
human-reviewed decision JSON.
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import random
import statistics
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from omegaconf import OmegaConf

from arraypull.expression.mixed_ir import ProgramBatch
from arraypull.numerics.safety_policy import SafetyPolicy
from arraypull.runtime.diagnostics import ScoreDiagnostics
from arraypull.runtime.precision_router import (
    ContainedLookaheadResult,
    contained_gauss_newton_lookahead,
)
from arraypull.search.lookahead import LookaheadResult, gauss_newton_lookahead
from arraypull.search.ranking import ranking_metrics
from gpu.benchmarks.candidate_bank import CandidateBank, build_candidate_bank
from gpu.common import environment_snapshot, robust_summary, utc_stamp, write_json


DEFAULT_CONFIG = (
    ROOT / "gpu" / "benchmarks" / "config" / "heterogeneous_correctness.yaml"
)
DEFAULT_RESULTS = ROOT / "results" / "numerical_containment"

MINIMUM_WARMUPS_PER_ARM = 3
MINIMUM_BASELINE_REPEATS = 11
MINIMUM_CONTAINED_REPEATS = 3
MINIMUM_CENTRAL_BANKS = 5


@dataclasses.dataclass(frozen=True, slots=True)
class ContainmentGate:
    """Predeclared continuation thresholds."""

    maximum_retained_unstable_misses: int = 0
    maximum_stable_rejection_fraction: float = 0.05
    minimum_accepted_plus_fallback_agreement: float = 0.999
    minimum_top_decile_overlap: float = 0.99
    minimum_kendall_tau: float = 0.99
    maximum_fp64_fallback_fraction: float = 0.10
    maximum_scorer_overhead_fraction: float = 0.20


@dataclasses.dataclass(frozen=True, slots=True)
class TimingProtocol:
    warmups_per_arm: int = MINIMUM_WARMUPS_PER_ARM
    baseline_repeats: int = MINIMUM_BASELINE_REPEATS
    contained_repeats: int = MINIMUM_CONTAINED_REPEATS
    randomization_seed: int = 0xC0A71A

    def __post_init__(self) -> None:
        for name in (
            "warmups_per_arm",
            "baseline_repeats",
            "contained_repeats",
        ):
            value = int(getattr(self, name))
            if value < 0:
                raise ValueError(f"{name} cannot be negative")
            object.__setattr__(self, name, value)
        if self.baseline_repeats == 0 or self.contained_repeats == 0:
            raise ValueError("each timing arm requires at least one repeat")
        object.__setattr__(self, "randomization_seed", int(self.randomization_seed))

    @property
    def result_bearing(self) -> bool:
        return bool(
            self.warmups_per_arm >= MINIMUM_WARMUPS_PER_ARM
            and self.baseline_repeats >= MINIMUM_BASELINE_REPEATS
            and self.contained_repeats >= MINIMUM_CONTAINED_REPEATS
        )


Statistics = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    ScoreDiagnostics,
]
NumpyStatistics = tuple[np.ndarray, np.ndarray, np.ndarray]


def deterministic_call_order(
    counts: Mapping[str, int],
    *,
    seed: int,
) -> tuple[str, ...]:
    """Return a replayable shuffle of an explicitly counted call multiset."""

    if not counts:
        raise ValueError("at least one timing arm is required")
    calls: list[str] = []
    for name, count in counts.items():
        normalized_name = str(name)
        normalized_count = int(count)
        if not normalized_name:
            raise ValueError("timing arm names cannot be empty")
        if normalized_count < 0:
            raise ValueError("timing arm counts cannot be negative")
        calls.extend([normalized_name] * normalized_count)
    if not calls:
        raise ValueError("the timing schedule cannot be empty")
    random.Random(int(seed)).shuffle(calls)
    return tuple(calls)


def _program_close_mask(
    observed: np.ndarray,
    reference: np.ndarray,
    *,
    atol: float,
    rtol: float,
) -> np.ndarray:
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
        float(atol) + float(rtol) * np.abs(reference[finite])
    )
    elementwise = close | equal_nonfinite
    if elementwise.ndim == 1:
        return elementwise
    return np.all(elementwise, axis=tuple(range(1, elementwise.ndim)))


def statistics_agreement_mask(
    observed: NumpyStatistics,
    reference: NumpyStatistics,
    observed_invalid: np.ndarray,
    reference_invalid: np.ndarray,
    tolerances: Mapping[str, Any],
) -> np.ndarray:
    """Return one tolerance-aware sufficient-statistics agreement bit per row."""

    if len(observed) != 3 or len(reference) != 3:
        raise ValueError("statistics must contain loss, gradient, and normal matrix")
    observed_invalid = np.asarray(observed_invalid, dtype=bool)
    reference_invalid = np.asarray(reference_invalid, dtype=bool)
    if observed_invalid.ndim != 1 or reference_invalid.shape != observed_invalid.shape:
        raise ValueError("invalid masks must be same-shaped vectors")
    agreement = observed_invalid == reference_invalid
    for name, actual, expected in zip(
        ("loss", "gradient", "normal"),
        observed,
        reference,
        strict=True,
    ):
        if actual.shape[0] != observed_invalid.size:
            raise ValueError(f"{name} rows do not match the invalid masks")
        agreement &= _program_close_mask(
            actual,
            expected,
            atol=float(tolerances[f"{name}_atol"]),
            rtol=float(tolerances[f"{name}_rtol"]),
        )
    return agreement


def reference_valid_mask(
    statistics_arrays: NumpyStatistics,
    diagnostics: ScoreDiagnostics,
) -> np.ndarray:
    """Identify rows with finite statistics and no analytical domain failure."""

    programs = int(statistics_arrays[0].shape[0])
    valid = np.ones(programs, dtype=bool)
    for array in statistics_arrays:
        if array.shape[0] != programs:
            raise ValueError("reference statistics disagree on program count")
        finite = np.isfinite(array)
        if finite.ndim > 1:
            finite = np.all(finite, axis=tuple(range(1, finite.ndim)))
        valid &= finite
    for tensor in (
        diagnostics.invalid_fraction,
        diagnostics.domain_violation_fraction,
        diagnostics.overflow_fraction,
    ):
        values = tensor.detach().cpu().numpy()
        if values.shape != (programs,):
            raise ValueError("reference diagnostics must be per-program vectors")
        valid &= np.isfinite(values) & (values == 0)
    return valid


def summarize_containment_masks(
    *,
    reference_valid: np.ndarray,
    fp32_reference_agreement: np.ndarray,
    contained_reference_agreement: np.ndarray,
    accepted: np.ndarray,
    rejected: np.ndarray,
    initial_fp64_attempted: np.ndarray,
    any_fp64_attempted: np.ndarray,
) -> dict[str, Any]:
    """Summarize safety routing independently of tensor execution.

    An unstable row enters the retained corpus only when the contained scorer
    keeps it in the final ranking.  Such a row is a miss unless its *initial*
    sufficient statistics were recomputed in FP64.  This prevents a later
    trial-only promotion from hiding an unsafe FP32 Gauss--Newton solve.
    """

    masks = {
        "reference_valid": reference_valid,
        "fp32_reference_agreement": fp32_reference_agreement,
        "contained_reference_agreement": contained_reference_agreement,
        "accepted": accepted,
        "rejected": rejected,
        "initial_fp64_attempted": initial_fp64_attempted,
        "any_fp64_attempted": any_fp64_attempted,
    }
    normalized = {name: np.asarray(mask, dtype=bool) for name, mask in masks.items()}
    shapes = {mask.shape for mask in normalized.values()}
    if len(shapes) != 1 or next(iter(shapes), ()) == ():
        raise ValueError("containment masks must be same-shaped vectors")
    if np.any(normalized["accepted"] & normalized["rejected"]):
        raise ValueError("accepted and rejected masks must be disjoint")
    if np.any(~(normalized["accepted"] | normalized["rejected"])):
        raise ValueError("every row must be accepted or rejected")
    if np.any(normalized["initial_fp64_attempted"] & ~normalized["any_fp64_attempted"]):
        raise ValueError("initial FP64 attempt must be included in any FP64 attempt")

    stable_reference = (
        normalized["reference_valid"] & normalized["fp32_reference_agreement"]
    )
    unstable_reference = (
        normalized["reference_valid"] & ~normalized["fp32_reference_agreement"]
    )
    retained_unstable = unstable_reference & normalized["accepted"]
    retained_unstable_misses = retained_unstable & ~normalized["initial_fp64_attempted"]
    stable_rejections = stable_reference & normalized["rejected"]
    agreement_success = (
        normalized["accepted"]
        & normalized["reference_valid"]
        & normalized["contained_reference_agreement"]
    )

    stable_count = int(np.sum(stable_reference))
    accepted_count = int(np.sum(normalized["accepted"]))
    programs = int(normalized["accepted"].size)
    return {
        "programs": programs,
        "reference_valid_candidates": int(np.sum(normalized["reference_valid"])),
        "reference_stable_fp32_candidates": stable_count,
        "reference_unstable_fp32_candidates": int(np.sum(unstable_reference)),
        "accepted_candidates": accepted_count,
        "rejected_candidates": int(np.sum(normalized["rejected"])),
        "stable_rejections": int(np.sum(stable_rejections)),
        "stable_rejection_fraction": (
            float(np.sum(stable_rejections) / stable_count)
            if stable_count
            else math.nan
        ),
        "retained_unstable_cases": int(np.sum(retained_unstable)),
        "retained_unstable_misses": int(np.sum(retained_unstable_misses)),
        "accepted_plus_fallback_agreements": int(np.sum(agreement_success)),
        "accepted_plus_fallback_agreement": (
            float(np.sum(agreement_success) / accepted_count)
            if accepted_count
            else math.nan
        ),
        "false_reference_invalid_acceptances": int(
            np.sum(normalized["accepted"] & ~normalized["reference_valid"])
        ),
        "initial_fp64_attempted_candidates": int(
            np.sum(normalized["initial_fp64_attempted"])
        ),
        "any_fp64_attempted_candidates": int(np.sum(normalized["any_fp64_attempted"])),
        "fp64_fallback_fraction": float(np.mean(normalized["any_fp64_attempted"])),
        "stable_reference_mask": stable_reference,
        "unstable_reference_mask": unstable_reference,
        "retained_unstable_mask": retained_unstable,
        "retained_unstable_miss_mask": retained_unstable_misses,
    }


def _numpy_statistics(statistics: Statistics) -> NumpyStatistics:
    return tuple(tensor.detach().cpu().numpy() for tensor in statistics[:3])  # type: ignore[return-value]


def _lookahead_statistics(result: LookaheadResult) -> Statistics:
    return (
        result.initial_loss,
        result.gradient,
        result.normal_matrix,
        result.diagnostics,
    )


def _routed_statistics(result: ContainedLookaheadResult) -> Statistics:
    routed = result.initial_routing
    return (
        routed.losses,
        routed.gradient,
        routed.normal_matrix,
        routed.diagnostics,
    )


def _invalid_mask(diagnostics: ScoreDiagnostics) -> np.ndarray:
    arrays = [
        tensor.detach().cpu().numpy()
        for tensor in (
            diagnostics.invalid_fraction,
            diagnostics.domain_violation_fraction,
            diagnostics.overflow_fraction,
        )
    ]
    invalid = np.zeros(arrays[0].shape, dtype=bool)
    for values in arrays:
        invalid |= ~np.isfinite(values) | (values > 0)
    return invalid


def _float64_batch(batch: ProgramBatch) -> ProgramBatch:
    return dataclasses.replace(
        batch,
        constants=batch.constants.to(dtype=torch.float64),
        parameters=batch.parameters.to(dtype=torch.float64),
        complexities=batch.complexities.to(dtype=torch.float64),
    )


def _lookahead_kwargs(lookahead: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "damping": float(lookahead["damping"]),
        "diagonal_scaling": bool(lookahead["diagonal_scaling"]),
        "scale_floor": float(lookahead["scale_floor"]),
        "max_step_norm": float(lookahead["max_step_norm"]),
        "max_abs_parameter": float(lookahead["max_abs_parameter"]),
        "complexity_weight": float(lookahead.get("complexity_weight", 0.0)),
    }


def _run_timing(
    functions: Mapping[str, Any],
    *,
    protocol: TimingProtocol,
    bank_offset: int,
) -> tuple[dict[str, list[float]], dict[str, Any], dict[str, Any]]:
    names = tuple(functions)
    if set(names) != {"baseline_fp32", "contained"}:
        raise ValueError("timing requires baseline_fp32 and contained arms")
    seed = int(protocol.randomization_seed) ^ int(bank_offset)
    warmup_order = (
        deterministic_call_order(
            {name: protocol.warmups_per_arm for name in names},
            seed=seed ^ 0x51A7,
        )
        if protocol.warmups_per_arm
        else ()
    )
    timed_order = deterministic_call_order(
        {
            "baseline_fp32": protocol.baseline_repeats,
            "contained": protocol.contained_repeats,
        },
        seed=seed ^ 0x91D3,
    )
    latest: dict[str, Any] = {}
    for name in warmup_order:
        latest[name] = functions[name]()
        torch.cuda.synchronize()

    samples = {name: [] for name in names}
    for name in timed_order:
        torch.cuda.synchronize()
        started = time.perf_counter()
        latest[name] = functions[name]()
        torch.cuda.synchronize()
        samples[name].append(time.perf_counter() - started)
    return (
        samples,
        latest,
        {
            "randomization_seed": seed,
            "warmup_call_order": list(warmup_order),
            "timed_call_order": list(timed_order),
        },
    )


def _finite_gate(value: float, predicate: Any) -> bool:
    return bool(math.isfinite(float(value)) and predicate(float(value)))


def evaluate_gate(
    rows: Sequence[Mapping[str, Any]],
    *,
    gate: ContainmentGate,
    result_bearing_protocol: bool,
) -> dict[str, Any]:
    if not rows:
        raise ValueError("at least one central-bank row is required")
    misses = int(sum(int(row["retained_unstable_misses"]) for row in rows))
    maximum_stable_rejection = max(
        float(row["stable_rejection_fraction"]) for row in rows
    )
    minimum_agreement = min(
        float(row["accepted_plus_fallback_agreement"]) for row in rows
    )
    minimum_top = min(float(row["top_decile_overlap"]) for row in rows)
    minimum_kendall = min(float(row["kendall_tau"]) for row in rows)
    maximum_fallback = max(float(row["fp64_fallback_fraction"]) for row in rows)
    maximum_overhead = max(float(row["scorer_overhead_fraction"]) for row in rows)
    checks = {
        "retained_unstable_cases": {
            "threshold": gate.maximum_retained_unstable_misses,
            "comparison": "missed_cases_at_most",
            "observed": misses,
            "passed": misses <= gate.maximum_retained_unstable_misses,
        },
        "stable_rejection_fraction": {
            "threshold": gate.maximum_stable_rejection_fraction,
            "comparison": "at_most_on_every_central_bank",
            "observed_maximum": maximum_stable_rejection,
            "passed": _finite_gate(
                maximum_stable_rejection,
                lambda value: value <= gate.maximum_stable_rejection_fraction,
            ),
        },
        "accepted_plus_fallback_agreement": {
            "threshold": gate.minimum_accepted_plus_fallback_agreement,
            "comparison": "at_least_on_every_central_bank",
            "observed_minimum": minimum_agreement,
            "passed": _finite_gate(
                minimum_agreement,
                lambda value: value >= gate.minimum_accepted_plus_fallback_agreement,
            ),
        },
        "top_decile_overlap": {
            "threshold": gate.minimum_top_decile_overlap,
            "comparison": "at_least_on_every_central_bank",
            "observed_minimum": minimum_top,
            "passed": _finite_gate(
                minimum_top,
                lambda value: value >= gate.minimum_top_decile_overlap,
            ),
        },
        "kendall_tau": {
            "threshold": gate.minimum_kendall_tau,
            "comparison": "at_least_on_every_central_bank",
            "observed_minimum": minimum_kendall,
            "passed": _finite_gate(
                minimum_kendall,
                lambda value: value >= gate.minimum_kendall_tau,
            ),
        },
        "fp64_fallback_fraction": {
            "threshold": gate.maximum_fp64_fallback_fraction,
            "comparison": "at_most_on_every_central_bank",
            "observed_maximum": maximum_fallback,
            "passed": _finite_gate(
                maximum_fallback,
                lambda value: value <= gate.maximum_fp64_fallback_fraction,
            ),
        },
        "scorer_overhead_fraction": {
            "threshold": gate.maximum_scorer_overhead_fraction,
            "comparison": "at_most_on_every_central_bank",
            "observed_maximum": maximum_overhead,
            "passed": _finite_gate(
                maximum_overhead,
                lambda value: value <= gate.maximum_scorer_overhead_fraction,
            ),
        },
    }
    scientific_gate_passed = all(bool(check["passed"]) for check in checks.values())
    return {
        "result_bearing_protocol": bool(result_bearing_protocol),
        "scientific_gate_passed": scientific_gate_passed,
        "gate_passed": bool(result_bearing_protocol and scientific_gate_passed),
        "checks": checks,
    }


def _retained_unstable_records(
    bank: CandidateBank,
    contained: ContainedLookaheadResult,
    retained_mask: np.ndarray,
    miss_mask: np.ndarray,
    *,
    bank_offset: int,
    effective_seed: int,
) -> list[dict[str, Any]]:
    records = []
    for index in np.flatnonzero(retained_mask):
        assessment = contained.initial_routing.assessments[int(index)]
        records.append(
            {
                "bank_offset": int(bank_offset),
                "effective_seed": int(effective_seed),
                "program_index": int(index),
                "category": bank.categories[int(index)],
                "expression": bank.batch.irs[int(index)].render(
                    bank.batch.parameters[int(index)].detach().cpu().tolist()
                ),
                "decision": assessment.decision.value,
                "reasons": [reason.value for reason in assessment.reasons],
                "successful_initial_fp64_fallback": bool(
                    contained.initial_fp64_fallback_mask[int(index)]
                ),
                "missed": bool(miss_mask[int(index)]),
            }
        )
    return records


def _run_bank(
    *,
    equation: Mapping[str, Any],
    experiment: Mapping[str, Any],
    lookahead: Mapping[str, Any],
    tolerances: Mapping[str, Any],
    bank_offset: int,
    effective_seed: int,
    protocol: TimingProtocol,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    construction_started = time.perf_counter()
    host_bank = build_candidate_bank(equation, experiment, seed=effective_seed)
    construction_seconds = time.perf_counter() - construction_started
    staging_started = time.perf_counter()
    bank = host_bank.to("cuda")
    torch.cuda.synchronize()
    staging_seconds = time.perf_counter() - staging_started
    kwargs = _lookahead_kwargs(lookahead)

    def baseline_call() -> LookaheadResult:
        return gauss_newton_lookahead(
            bank.batch,
            bank.X_train,
            bank.y_train,
            engine="triton",
            **kwargs,
        )

    def contained_call() -> ContainedLookaheadResult:
        return contained_gauss_newton_lookahead(
            bank.batch,
            bank.X_train,
            bank.y_train,
            **kwargs,
        )

    samples, latest, schedule = _run_timing(
        {
            "baseline_fp32": baseline_call,
            "contained": contained_call,
        },
        protocol=protocol,
        bank_offset=bank_offset,
    )
    print(
        f"[numerical-containment] bank offset={bank_offset} timed arms complete",
        file=sys.stderr,
        flush=True,
    )
    baseline = latest["baseline_fp32"]
    contained = latest["contained"]
    if not isinstance(baseline, LookaheadResult):
        raise TypeError("baseline arm returned an unexpected result")
    if not isinstance(contained, ContainedLookaheadResult):
        raise TypeError("contained arm returned an unexpected result")

    batch64 = _float64_batch(bank.batch)
    reference_started = time.perf_counter()
    reference = gauss_newton_lookahead(
        batch64,
        bank.X_train.to(dtype=torch.float64),
        bank.y_train.to(dtype=torch.float64),
        engine="reference",
        **kwargs,
    )
    torch.cuda.synchronize()
    reference_seconds = time.perf_counter() - reference_started
    print(
        f"[numerical-containment] bank offset={bank_offset} "
        "analytical FP64 reference complete",
        file=sys.stderr,
        flush=True,
    )
    reference_statistics = _lookahead_statistics(reference)
    reference_arrays = _numpy_statistics(reference_statistics)
    baseline_arrays = _numpy_statistics(_lookahead_statistics(baseline))
    contained_statistics = _routed_statistics(contained)
    contained_arrays = _numpy_statistics(contained_statistics)
    reference_valid = reference_valid_mask(
        reference_arrays,
        reference.diagnostics,
    )
    fp32_reference_agreement = statistics_agreement_mask(
        baseline_arrays,
        reference_arrays,
        _invalid_mask(baseline.diagnostics),
        _invalid_mask(reference.diagnostics),
        tolerances,
    )
    contained_reference_agreement = statistics_agreement_mask(
        contained_arrays,
        reference_arrays,
        _invalid_mask(contained.initial_routing.diagnostics),
        _invalid_mask(reference.diagnostics),
        tolerances,
    )
    final_rejected = contained.rejected_mask.detach().cpu().numpy()
    accepted = ~final_rejected
    mask_summary = summarize_containment_masks(
        reference_valid=reference_valid,
        fp32_reference_agreement=fp32_reference_agreement,
        contained_reference_agreement=contained_reference_agreement,
        accepted=accepted,
        rejected=final_rejected,
        initial_fp64_attempted=(
            contained.initial_fp64_attempted_mask.detach().cpu().numpy()
        ),
        any_fp64_attempted=contained.fp64_attempted_mask.detach().cpu().numpy(),
    )

    ranking = ranking_metrics(
        contained.scores.detach().cpu().numpy(),
        reference.scores.detach().cpu().numpy(),
        top_fraction=0.10,
    )
    baseline_summary = robust_summary(samples["baseline_fp32"])
    contained_summary = robust_summary(samples["contained"])
    baseline_median = float(statistics.median(samples["baseline_fp32"]))
    contained_median = float(statistics.median(samples["contained"]))
    overhead = contained_median / baseline_median - 1.0
    initial_decisions = Counter(
        assessment.decision.value
        for assessment in contained.initial_routing.assessments
    )
    initial_reasons = Counter(
        reason.value
        for assessment in contained.initial_routing.assessments
        for reason in assessment.reasons
    )
    row = {
        "bank_offset": int(bank_offset),
        "effective_seed": int(effective_seed),
        "programs": bank.batch.programs,
        "samples": int(bank.X_train.shape[0]),
        "construction_seconds": construction_seconds,
        "cuda_staging_seconds": staging_seconds,
        "analytical_fp64_lookahead_seconds": reference_seconds,
        "timing": {
            "schedule": schedule,
            "baseline_fp32": baseline_summary,
            "contained": contained_summary,
        },
        "baseline_gn_median_seconds": baseline_median,
        "contained_gn_median_seconds": contained_median,
        "scorer_overhead_fraction": overhead,
        **{
            key: value
            for key, value in mask_summary.items()
            if not key.endswith("_mask")
        },
        "initial_decisions": dict(sorted(initial_decisions.items())),
        "initial_reasons": dict(sorted(initial_reasons.items())),
        "final_rejected_candidates": int(np.sum(final_rejected)),
        "top_decile_overlap": float(ranking.top_recall),
        "kendall_tau": float(ranking.kendall_tau),
        "spearman_rho": float(ranking.spearman_rho),
        "ranking_reference_valid": int(ranking.reference_valid),
        "ranking_contained_valid": int(ranking.approximate_valid),
    }
    retained_records = _retained_unstable_records(
        host_bank,
        contained,
        mask_summary["retained_unstable_mask"],
        mask_summary["retained_unstable_miss_mask"],
        bank_offset=bank_offset,
        effective_seed=effective_seed,
    )
    return row, retained_records


def _git_snapshot() -> dict[str, Any]:
    def run(arguments: list[str]) -> str:
        completed = subprocess.run(
            arguments,
            cwd=ROOT,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        return completed.stdout.strip()

    status = run(["git", "status", "--porcelain=v1"])
    return {
        "commit": run(["git", "rev-parse", "HEAD"]),
        "dirty": bool(status),
        "status_porcelain": status.splitlines(),
    }


def _mapping(value: Any) -> dict[str, Any]:
    converted = OmegaConf.to_container(value, resolve=True)
    if not isinstance(converted, dict):
        raise TypeError("expected a configuration mapping")
    return converted


def run_benchmark(
    config_path: str | Path,
    *,
    bank_offsets: Sequence[int] | None = None,
    protocol: TimingProtocol | None = None,
    quick: bool = False,
) -> dict[str, Any]:
    """Execute the containment qualification and return a JSON-ready payload."""

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the numerical-containment benchmark")
    resolved_path = Path(config_path).resolve()
    cfg = OmegaConf.load(resolved_path)
    equation = _mapping(cfg.equation)
    experiment = _mapping(cfg.experiment)
    lookahead = _mapping(cfg.lookahead)
    tolerances = _mapping(cfg.tolerances)
    configured_offsets = tuple(int(value) for value in experiment["bank_seeds"])
    offsets = (
        configured_offsets
        if bank_offsets is None
        else tuple(int(value) for value in bank_offsets)
    )
    if not offsets or len(set(offsets)) != len(offsets):
        raise ValueError("bank offsets must be nonempty and unique")
    active_protocol = TimingProtocol() if protocol is None else protocol
    full_experiment = dict(experiment)
    if quick:
        experiment["population"] = min(int(experiment["population"]), 64)
        experiment["train_samples"] = min(int(experiment["train_samples"]), 33)
        experiment["validation_samples"] = min(
            int(experiment["validation_samples"]), 33
        )
        offsets = offsets[:1]

    base_seed = int(experiment["seed"])
    rows: list[dict[str, Any]] = []
    retained_unstable: list[dict[str, Any]] = []
    for index, offset in enumerate(offsets, start=1):
        effective_seed = base_seed + int(offset)
        print(
            f"[numerical-containment] bank {index}/{len(offsets)} "
            f"offset={offset} effective_seed={effective_seed}",
            file=sys.stderr,
            flush=True,
        )
        row, records = _run_bank(
            equation=equation,
            experiment=experiment,
            lookahead=lookahead,
            tolerances=tolerances,
            bank_offset=offset,
            effective_seed=effective_seed,
            protocol=active_protocol,
        )
        rows.append(row)
        retained_unstable.extend(records)

    complete_bank_protocol = bool(
        not quick
        and tuple(offsets) == configured_offsets
        and len(configured_offsets) >= MINIMUM_CENTRAL_BANKS
        and experiment == full_experiment
    )
    result_bearing = bool(complete_bank_protocol and active_protocol.result_bearing)
    gate = evaluate_gate(
        rows,
        gate=ContainmentGate(),
        result_bearing_protocol=result_bearing,
    )
    return {
        "schema_version": 1,
        "kind": "curvsift_numerical_containment",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "result_bearing": result_bearing,
        "decision": (
            "PASS"
            if gate["gate_passed"]
            else ("STOP" if result_bearing else "NOT_RESULT_BEARING")
        ),
        "scope": {
            "config": str(resolved_path.relative_to(ROOT)),
            "config_sha256": hashlib.sha256(resolved_path.read_bytes()).hexdigest(),
            "bank_offsets": list(offsets),
            "effective_seeds": [base_seed + offset for offset in offsets],
            "seed_rule": "experiment.seed + bank_seed_offset",
            "programs_per_bank": int(experiment["population"]),
            "samples_per_bank": int(experiment["train_samples"]),
            "baseline": "uncontained fused FP32 Gauss-Newton lookahead",
            "treatment": "precision-contained Gauss-Newton lookahead",
            "reference": "analytical all-FP64 Gauss-Newton lookahead",
            "stability_label": (
                "fused FP32 baseline vs analytical FP64 initial sufficient statistics"
            ),
            "timing": dataclasses.asdict(active_protocol),
        },
        "safety_policy": dataclasses.asdict(SafetyPolicy()),
        "tolerances": tolerances,
        "gate": gate,
        "central_bank_rows": rows,
        "retained_unstable_corpus": retained_unstable,
        "git": _git_snapshot(),
        "environment": environment_snapshot(),
    }


def _parse_bank_offsets(value: str) -> tuple[int, ...]:
    try:
        offsets = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "bank offsets must be comma-separated integers"
        ) from exc
    if not offsets:
        raise argparse.ArgumentTypeError("at least one bank offset is required")
    return offsets


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "JSON output path; defaults to a timestamped directory under "
            "results/numerical_containment"
        ),
    )
    parser.add_argument(
        "--bank-offsets",
        type=_parse_bank_offsets,
        help="comma-separated subset of experiment.bank_seeds (non-result-bearing)",
    )
    parser.add_argument(
        "--warmups",
        type=int,
        default=MINIMUM_WARMUPS_PER_ARM,
        help="warmup calls per arm and bank (minimum 3 for result-bearing output)",
    )
    parser.add_argument(
        "--baseline-repeats",
        type=int,
        default=MINIMUM_BASELINE_REPEATS,
        help="timed baseline calls per bank (minimum 11 for result-bearing output)",
    )
    parser.add_argument(
        "--contained-repeats",
        type=int,
        default=MINIMUM_CONTAINED_REPEATS,
        help="timed contained calls per bank (minimum 3 for result-bearing output)",
    )
    parser.add_argument("--randomization-seed", type=int, default=0xC0A71A)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="run one 64x33 smoke bank and mark the output non-result-bearing",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    protocol = TimingProtocol(
        warmups_per_arm=arguments.warmups,
        baseline_repeats=arguments.baseline_repeats,
        contained_repeats=arguments.contained_repeats,
        randomization_seed=arguments.randomization_seed,
    )
    payload = run_benchmark(
        arguments.config,
        bank_offsets=arguments.bank_offsets,
        protocol=protocol,
        quick=arguments.quick,
    )
    output = (
        arguments.output.resolve()
        if arguments.output is not None
        else DEFAULT_RESULTS
        / utc_stamp("numerical_containment")
        / "numerical_containment.json"
    )
    write_json(output, payload)
    summary = {
        "output": str(output),
        "result_bearing": payload["result_bearing"],
        "decision": payload["decision"],
        "gate_passed": payload["gate"]["gate_passed"],
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
