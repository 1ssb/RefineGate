"""Equal-work planning, validation, and metrics for controlled live search.

The four arms differ only in broad scoring and the declared elite fitter.
Every other search and refinement choice is held in one immutable
``EqualWorkContract``.  Plans are paired by problem and seed, and arm order is
independently randomized from a stable digest so runs are replayable.

The adapter returned by :func:`legacy_live_search_overrides` maps the contract
onto ``gpu.benchmarks.live_search`` without reviving its former six-fold
hybrid refinement imbalance.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import argparse
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from gpu.benchmarks.literal_time_to_equation import DeploymentMode


class EqualWorkArm(str, enum.Enum):
    RAW_BASELINE = "raw_baseline"
    XLA_CURVSIFT = "xla_curvsift"
    ARRAYPULL_CURVSIFT = "arraypull_curvsift"
    HYBRID = "hybrid"


@dataclasses.dataclass(frozen=True, slots=True)
class ArmDefinition:
    arm: EqualWorkArm
    broad_scoring: str
    elite_fitter: str


ARM_DEFINITIONS: Mapping[EqualWorkArm, ArmDefinition] = {
    EqualWorkArm.RAW_BASELINE: ArmDefinition(
        arm=EqualWorkArm.RAW_BASELINE,
        broad_scoring="initial_loss",
        elite_fitter="fixed_shared_elite_fitter",
    ),
    EqualWorkArm.XLA_CURVSIFT: ArmDefinition(
        arm=EqualWorkArm.XLA_CURVSIFT,
        broad_scoring="xla_gauss_newton_lookahead",
        elite_fitter="fixed_shared_elite_fitter",
    ),
    EqualWorkArm.ARRAYPULL_CURVSIFT: ArmDefinition(
        arm=EqualWorkArm.ARRAYPULL_CURVSIFT,
        broad_scoring="arraypull_gauss_newton_lookahead",
        elite_fitter="fixed_shared_elite_fitter",
    ),
    EqualWorkArm.HYBRID: ArmDefinition(
        arm=EqualWorkArm.HYBRID,
        broad_scoring="arraypull_gauss_newton_lookahead",
        elite_fitter="xla_elite_fitter",
    ),
}


@dataclasses.dataclass(frozen=True, slots=True)
class EqualWorkContract:
    """All quantities and policies fixed identically across arms."""

    generations: int
    candidates_per_generation: int
    selected_elites_per_generation: int
    full_refinements_per_generation: int
    optimizer_steps_per_refinement: int
    convergence_criteria_id: str
    operator_grammar_id: str
    initialization_id: str
    data_splits_id: str
    literal_wall_time_limit_seconds: float

    def __post_init__(self) -> None:
        integer_fields = (
            "generations",
            "candidates_per_generation",
            "selected_elites_per_generation",
            "full_refinements_per_generation",
            "optimizer_steps_per_refinement",
        )
        for name in integer_fields:
            value = int(getattr(self, name))
            if value <= 0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)
        if self.selected_elites_per_generation > self.candidates_per_generation:
            raise ValueError("selected elites exceed generated candidates")
        if self.full_refinements_per_generation > (self.candidates_per_generation):
            raise ValueError("full refinements exceed generated candidates")
        for name in (
            "convergence_criteria_id",
            "operator_grammar_id",
            "initialization_id",
            "data_splits_id",
        ):
            value = str(getattr(self, name))
            if not value:
                raise ValueError(f"{name} cannot be empty")
            object.__setattr__(self, name, value)
        wall_limit = float(self.literal_wall_time_limit_seconds)
        if not math.isfinite(wall_limit) or wall_limit <= 0.0:
            raise ValueError(
                "literal_wall_time_limit_seconds must be finite and positive"
            )
        object.__setattr__(self, "literal_wall_time_limit_seconds", wall_limit)

    @property
    def generated_candidates(self) -> int:
        return self.generations * self.candidates_per_generation

    @property
    def selected_elites(self) -> int:
        return self.generations * self.selected_elites_per_generation

    @property
    def full_refinements(self) -> int:
        return self.generations * self.full_refinements_per_generation

    @property
    def maximum_optimizer_steps(self) -> int:
        return self.full_refinements * self.optimizer_steps_per_refinement


@dataclasses.dataclass(frozen=True, slots=True)
class PlannedArmRun:
    pair_id: str
    problem: str
    seed: int
    arm: EqualWorkArm
    arm_order: tuple[EqualWorkArm, ...]
    order_index: int


@dataclasses.dataclass(frozen=True, slots=True)
class EqualWorkPlan:
    contract: EqualWorkContract
    deployment_mode: DeploymentMode
    randomization_seed: int
    runs: tuple[PlannedArmRun, ...]

    @property
    def pair_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(run.pair_id for run in self.runs))


def _stable_pair_seed(
    problem: str,
    seed: int,
    randomization_seed: int,
) -> int:
    digest = hashlib.sha256(
        f"{problem}\0{seed}\0{randomization_seed}".encode()
    ).digest()
    return int.from_bytes(digest[:8], "big")


def build_equal_work_plan(
    problems: Sequence[str],
    seeds: Sequence[int],
    contract: EqualWorkContract,
    *,
    deployment_mode: DeploymentMode | str,
    randomization_seed: int,
    minimum_paired_seeds: int = 10,
) -> EqualWorkPlan:
    """Create a deterministic, randomized four-arm paired run plan."""

    problem_names = tuple(map(str, problems))
    normalized_seeds = tuple(map(int, seeds))
    if not problem_names or any(not problem for problem in problem_names):
        raise ValueError("at least one nonempty problem is required")
    if len(set(problem_names)) != len(problem_names):
        raise ValueError("problems cannot contain duplicates")
    if len(set(normalized_seeds)) != len(normalized_seeds):
        raise ValueError("seeds cannot contain duplicates")
    if len(normalized_seeds) < int(minimum_paired_seeds):
        raise ValueError(
            f"at least {int(minimum_paired_seeds)} paired seeds are required"
        )
    mode = DeploymentMode(deployment_mode)

    runs: list[PlannedArmRun] = []
    all_arms = list(EqualWorkArm)
    for problem in problem_names:
        for seed in normalized_seeds:
            order = all_arms.copy()
            random.Random(
                _stable_pair_seed(problem, seed, int(randomization_seed))
            ).shuffle(order)
            pair_id = f"{problem}:seed={seed}"
            arm_order = tuple(order)
            runs.extend(
                PlannedArmRun(
                    pair_id=pair_id,
                    problem=problem,
                    seed=seed,
                    arm=arm,
                    arm_order=arm_order,
                    order_index=index,
                )
                for index, arm in enumerate(arm_order)
            )
    plan = EqualWorkPlan(
        contract=contract,
        deployment_mode=mode,
        randomization_seed=int(randomization_seed),
        runs=tuple(runs),
    )
    validate_equal_work_plan(plan, minimum_paired_seeds=int(minimum_paired_seeds))
    return plan


def validate_equal_work_plan(
    plan: EqualWorkPlan,
    *,
    minimum_paired_seeds: int = 10,
) -> None:
    """Reject missing arms, non-paired seeds, or unrecorded arm order."""

    if not isinstance(plan.contract, EqualWorkContract):
        raise TypeError("plan contract must be EqualWorkContract")
    if not isinstance(plan.deployment_mode, DeploymentMode):
        raise TypeError("plan deployment mode must be explicit")
    groups: dict[str, list[PlannedArmRun]] = defaultdict(list)
    for run in plan.runs:
        groups[run.pair_id].append(run)
    if not groups:
        raise ValueError("plan contains no runs")

    expected_arms = set(EqualWorkArm)
    problem_seeds: dict[str, set[int]] = defaultdict(set)
    for pair_id, group in groups.items():
        arms = {run.arm for run in group}
        if len(group) != len(EqualWorkArm) or arms != expected_arms:
            raise ValueError(f"{pair_id} does not contain exactly four arms")
        first = group[0]
        if any(run.problem != first.problem or run.seed != first.seed for run in group):
            raise ValueError(f"{pair_id} mixes problem/seed pairs")
        if set(first.arm_order) != expected_arms or (
            len(first.arm_order) != len(EqualWorkArm)
        ):
            raise ValueError(f"{pair_id} has an invalid arm order")
        for run in group:
            if run.arm_order != first.arm_order:
                raise ValueError(f"{pair_id} has inconsistent arm order")
            if first.arm_order[run.order_index] != run.arm:
                raise ValueError(f"{pair_id} has an invalid order index")
        problem_seeds[first.problem].add(first.seed)

    for problem, observed_seeds in problem_seeds.items():
        if len(observed_seeds) < int(minimum_paired_seeds):
            raise ValueError(f"{problem} has only {len(observed_seeds)} paired seeds")


def legacy_live_search_overrides(
    contract: EqualWorkContract,
) -> dict[str, Any]:
    """Map equal work onto the existing controlled-host configuration.

    ``audit_elite_size`` and ``hybrid_elite_size`` are intentionally identical
    here.  That is the central correction to the former controlled host.
    """

    return {
        "search": {
            "arms": [
                "raw_loss",
                "xla_gn",
                "arraypull_cached",
                "hybrid_arraypull_xla",
            ],
            "population": contract.candidates_per_generation,
            "maximum_generations": contract.generations,
            "candidate_budget_generations": contract.generations,
            "parent_pool_size": contract.selected_elites_per_generation,
            "audit_elite_size": contract.full_refinements_per_generation,
            "hybrid_elite_size": contract.full_refinements_per_generation,
            "wall_time_budget_seconds": (contract.literal_wall_time_limit_seconds),
        },
        "refinement": {
            "full_steps": contract.optimizer_steps_per_refinement,
        },
    }


class CompletionStatus(str, enum.Enum):
    WORK_COMPLETE = "work_complete"
    WALL_TIME_LIMIT = "wall_time_limit"
    ERROR = "error"


@dataclasses.dataclass(frozen=True, slots=True)
class ArmObservation:
    """Result-bearing metrics from one planned arm run."""

    pair_id: str
    arm: EqualWorkArm
    deployment_mode: DeploymentMode
    completion_status: CompletionStatus
    literal_wall_seconds: float
    recovered: bool
    time_to_candidate: float | None
    time_to_verified_equation: float | None
    candidates_generated: int
    selected_elites: int
    full_refinements: int
    optimizer_steps: int
    candidates_before_recovery: int | None
    full_refinements_before_recovery: int | None
    heldout_error: float | None
    extrapolation_error: float | None
    expression_complexity: float | None
    invalid_candidates: int
    fp64_fallback_candidates: int
    result_artifact: str | None


def _read_json_object(path: Path, *, description: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{description} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{description} must contain a JSON object")
    return payload


def _resolve_linked_artifact(path: str, *, result_artifact: Path) -> Path:
    linked = Path(path)
    if linked.is_absolute() or linked.is_file():
        return linked
    sibling = result_artifact.parent / linked.name
    if sibling.is_file():
        return sibling
    return result_artifact.parent / linked


def _validate_linked_artifact(
    reference: Any,
    *,
    role: str,
    candidate_id: str,
    result_artifact: Path,
) -> dict[str, Any]:
    if not isinstance(reference, dict):
        raise ValueError(f"recovery result lacks {role} artifact reference")
    try:
        linked = _resolve_linked_artifact(
            str(reference["path"]),
            result_artifact=result_artifact,
        )
        expected_size = int(reference["size_bytes"])
        expected_sha256 = str(reference["sha256"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid {role} artifact reference") from exc
    if not linked.is_file():
        raise ValueError(f"{role} artifact does not exist")
    observed = linked.read_bytes()
    if len(observed) != expected_size:
        raise ValueError(f"{role} artifact size does not match reference")
    if hashlib.sha256(observed).hexdigest() != expected_sha256:
        raise ValueError(f"{role} artifact checksum does not match reference")
    payload = _read_json_object(linked, description=f"{role} artifact")
    if payload.get("candidate_id") != candidate_id:
        raise ValueError(f"{role} artifact candidate ID does not match result")
    return payload


def _validate_recovery_result_artifact(path: str) -> None:
    result_artifact = Path(path)
    if not result_artifact.is_file():
        raise ValueError("recovery result artifact does not exist")
    payload = _read_json_object(
        result_artifact,
        description="recovery result artifact",
    )
    candidate_id = payload.get("candidate_id")
    if not isinstance(candidate_id, str) or not candidate_id:
        raise ValueError("recovery result artifact lacks candidate ID")
    if not isinstance(payload.get("expression"), str) or not payload["expression"]:
        raise ValueError("recovery result artifact lacks an expression")
    if not isinstance(payload.get("parameters"), list):
        raise ValueError("recovery result artifact lacks fitted parameters")
    if payload.get("verified") is not True:
        raise ValueError("recovery result artifact is not verified")
    _validate_linked_artifact(
        payload.get("lineage_artifact"),
        role="lineage",
        candidate_id=candidate_id,
        result_artifact=result_artifact,
    )
    _validate_linked_artifact(
        payload.get("recovery_binding_artifact"),
        role="recovery binding",
        candidate_id=candidate_id,
        result_artifact=result_artifact,
    )
    audit = _validate_linked_artifact(
        payload.get("recovery_audit_artifact"),
        role="recovery audit",
        candidate_id=candidate_id,
        result_artifact=result_artifact,
    )
    audit_payload = audit.get("audit")
    if not isinstance(audit_payload, dict) or (
        audit_payload.get("exact_recovery") is not True
    ):
        raise ValueError("recovery audit artifact does not prove exact recovery")


def _validate_observation_values(
    observation: ArmObservation,
    contract: EqualWorkContract,
) -> None:
    nonnegative_counts = (
        "candidates_generated",
        "selected_elites",
        "full_refinements",
        "optimizer_steps",
        "invalid_candidates",
        "fp64_fallback_candidates",
    )
    for name in nonnegative_counts:
        if int(getattr(observation, name)) < 0:
            raise ValueError(f"{observation.pair_id}/{observation.arm}: {name}")
    wall = float(observation.literal_wall_seconds)
    if not math.isfinite(wall) or wall < 0.0:
        raise ValueError("literal_wall_seconds must be finite and nonnegative")
    if wall > contract.literal_wall_time_limit_seconds:
        raise ValueError("literal wall time exceeds equal-work contract")
    if observation.invalid_candidates > observation.candidates_generated:
        raise ValueError("invalid candidates exceed generated candidates")
    if observation.fp64_fallback_candidates > observation.candidates_generated:
        raise ValueError("FP64 fallbacks exceed generated candidates")

    if observation.completion_status == CompletionStatus.WORK_COMPLETE:
        expected = {
            "candidates_generated": contract.generated_candidates,
            "selected_elites": contract.selected_elites,
            "full_refinements": contract.full_refinements,
        }
        for name, value in expected.items():
            if int(getattr(observation, name)) != value:
                raise ValueError(
                    f"work-complete {name} differs from equal-work contract"
                )
        if observation.optimizer_steps != contract.maximum_optimizer_steps:
            raise ValueError(
                "work-complete optimizer steps differ from equal-work contract"
            )
    else:
        upper_bounds = {
            "candidates_generated": contract.generated_candidates,
            "selected_elites": contract.selected_elites,
            "full_refinements": contract.full_refinements,
        }
        for name, upper in upper_bounds.items():
            if int(getattr(observation, name)) > upper:
                raise ValueError(f"{name} exceeds equal-work contract")
    if observation.optimizer_steps > contract.maximum_optimizer_steps:
        raise ValueError("optimizer steps exceed equal-work contract")

    if observation.recovered:
        required = {
            "time_to_candidate": observation.time_to_candidate,
            "time_to_verified_equation": (observation.time_to_verified_equation),
            "candidates_before_recovery": (observation.candidates_before_recovery),
            "full_refinements_before_recovery": (
                observation.full_refinements_before_recovery
            ),
            "heldout_error": observation.heldout_error,
            "extrapolation_error": observation.extrapolation_error,
            "expression_complexity": observation.expression_complexity,
            "result_artifact": observation.result_artifact,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise ValueError("recovered observation lacks " + ", ".join(missing))
        for name in (
            "heldout_error",
            "extrapolation_error",
            "expression_complexity",
        ):
            value = float(getattr(observation, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"recovered observation has invalid {name}")
        assert observation.time_to_candidate is not None
        assert observation.time_to_verified_equation is not None
        if not (
            0.0
            <= observation.time_to_candidate
            <= observation.time_to_verified_equation
            <= wall
        ):
            raise ValueError("recovery timestamps lie outside literal wall time")
        assert observation.candidates_before_recovery is not None
        assert observation.full_refinements_before_recovery is not None
        if not (
            0
            <= observation.candidates_before_recovery
            <= observation.candidates_generated
        ):
            raise ValueError("invalid candidates-before-recovery count")
        if not (
            0
            <= observation.full_refinements_before_recovery
            <= observation.full_refinements
        ):
            raise ValueError("invalid refinements-before-recovery count")
        assert observation.result_artifact is not None
        _validate_recovery_result_artifact(observation.result_artifact)
    elif any(
        value is not None
        for value in (
            observation.time_to_verified_equation,
            observation.candidates_before_recovery,
            observation.full_refinements_before_recovery,
            observation.result_artifact,
        )
    ):
        raise ValueError("non-recovery observation contains recovery evidence")


def validate_equal_work_observations(
    plan: EqualWorkPlan,
    observations: Sequence[ArmObservation],
    *,
    require_all_runs: bool = True,
    minimum_completion_rate: float = 0.95,
    minimum_paired_seeds: int = 10,
) -> None:
    """Validate pairing, equal work, deployment mode, and completion rate."""

    validate_equal_work_plan(
        plan,
        minimum_paired_seeds=int(minimum_paired_seeds),
    )
    planned = {(run.pair_id, run.arm): run for run in plan.runs}
    observed: dict[tuple[str, EqualWorkArm], ArmObservation] = {}
    for observation in observations:
        key = (observation.pair_id, observation.arm)
        if key not in planned:
            raise ValueError(f"unplanned observation: {key}")
        if key in observed:
            raise ValueError(f"duplicate observation: {key}")
        if observation.deployment_mode != plan.deployment_mode:
            raise ValueError("deployment modes cannot be mixed")
        _validate_observation_values(observation, plan.contract)
        observed[key] = observation
    missing = set(planned) - set(observed)
    if require_all_runs and missing:
        raise ValueError(f"missing {len(missing)} planned arm runs")
    if not observations:
        raise ValueError("no observations supplied")
    completed = sum(
        observation.completion_status != CompletionStatus.ERROR
        for observation in observations
    )
    completion_rate = completed / len(observations)
    if completion_rate < float(minimum_completion_rate):
        raise ValueError(
            f"completion rate {completion_rate:.3%} is below "
            f"{float(minimum_completion_rate):.3%}"
        )


@dataclasses.dataclass(frozen=True, slots=True)
class ArmMetrics:
    arm: EqualWorkArm
    runs: int
    completed_runs: int
    verified_recoveries: int
    recovery_probability_by_time: Mapping[float, float]
    median_literal_time_to_verified_equation: float | None
    exact_recovery_at_fixed_time: Mapping[float, float]
    median_candidates_before_recovery: float | None
    median_full_refinements_before_recovery: float | None
    median_heldout_error: float | None
    median_extrapolation_error: float | None
    median_expression_complexity: float | None
    invalid_candidate_rate: float
    fp64_fallback_rate: float


def _optional_median(values: Iterable[float | int | None]) -> float | None:
    finite = [
        float(value)
        for value in values
        if value is not None and math.isfinite(float(value))
    ]
    return statistics.median(finite) if finite else None


def summarize_equal_work(
    observations: Sequence[ArmObservation],
    *,
    fixed_times: Sequence[float],
) -> dict[EqualWorkArm, ArmMetrics]:
    """Compute the predeclared recovery and quality metrics by arm."""

    times = tuple(sorted({float(value) for value in fixed_times}))
    if not times or any(not math.isfinite(value) or value < 0.0 for value in times):
        raise ValueError("fixed_times must contain finite nonnegative values")
    by_arm: dict[EqualWorkArm, list[ArmObservation]] = defaultdict(list)
    for observation in observations:
        by_arm[observation.arm].append(observation)

    result: dict[EqualWorkArm, ArmMetrics] = {}
    for arm in EqualWorkArm:
        records = by_arm.get(arm, [])
        if not records:
            raise ValueError(f"no observations for {arm.value}")
        completed = [
            record
            for record in records
            if record.completion_status != CompletionStatus.ERROR
        ]
        if not completed:
            raise ValueError(f"no completed observations for {arm.value}")
        probability = {
            fixed_time: sum(
                record.recovered
                and record.time_to_verified_equation is not None
                and record.time_to_verified_equation <= fixed_time
                for record in completed
            )
            / len(completed)
            for fixed_time in times
        }
        # This is an all-run empirical median, not a survivors-only median.
        # If fewer than half recover, the median is right-censored.
        recovery_times = sorted(
            float(record.time_to_verified_equation)
            for record in completed
            if record.recovered and record.time_to_verified_equation is not None
        )
        median_time: float | None = None
        if len(recovery_times) * 2 >= len(completed):
            median_rank = math.ceil(len(completed) / 2) - 1
            median_time = recovery_times[median_rank]
        generated = sum(record.candidates_generated for record in completed)
        result[arm] = ArmMetrics(
            arm=arm,
            runs=len(records),
            completed_runs=len(completed),
            verified_recoveries=sum(record.recovered for record in completed),
            recovery_probability_by_time=probability,
            median_literal_time_to_verified_equation=median_time,
            exact_recovery_at_fixed_time=probability,
            median_candidates_before_recovery=_optional_median(
                record.candidates_before_recovery
                for record in completed
                if record.recovered
            ),
            median_full_refinements_before_recovery=_optional_median(
                record.full_refinements_before_recovery
                for record in completed
                if record.recovered
            ),
            median_heldout_error=_optional_median(
                record.heldout_error for record in completed
            ),
            median_extrapolation_error=_optional_median(
                record.extrapolation_error for record in completed
            ),
            median_expression_complexity=_optional_median(
                record.expression_complexity for record in completed
            ),
            invalid_candidate_rate=(
                sum(record.invalid_candidates for record in completed) / generated
                if generated
                else math.nan
            ),
            fp64_fallback_rate=(
                sum(record.fp64_fallback_candidates for record in completed) / generated
                if generated
                else math.nan
            ),
        )
    return result


@dataclasses.dataclass(frozen=True, slots=True)
class PairedDifference:
    treatment: EqualWorkArm
    baseline: EqualWorkArm
    metric: str
    pairs: int
    estimate: float
    confidence_level: float
    confidence_interval: tuple[float, float]


def _percentile(sorted_values: Sequence[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("cannot take a percentile of no values")
    position = probability * (len(sorted_values) - 1)
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return float(sorted_values[low])
    fraction = position - low
    return (
        float(sorted_values[low]) * (1.0 - fraction)
        + float(sorted_values[high]) * fraction
    )


def paired_recovery_difference(
    observations: Sequence[ArmObservation],
    *,
    treatment: EqualWorkArm | str,
    baseline: EqualWorkArm | str = EqualWorkArm.RAW_BASELINE,
    fixed_time: float,
    confidence_level: float = 0.95,
    bootstrap_resamples: int = 10_000,
    bootstrap_seed: int = 0,
) -> PairedDifference:
    """Bootstrap the paired difference in recovery probability by time."""

    treatment = EqualWorkArm(treatment)
    baseline = EqualWorkArm(baseline)
    fixed_time = float(fixed_time)
    confidence_level = float(confidence_level)
    if treatment == baseline:
        raise ValueError("treatment and baseline must differ")
    if not math.isfinite(fixed_time) or fixed_time < 0.0:
        raise ValueError("fixed_time must be finite and nonnegative")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie in (0, 1)")
    if int(bootstrap_resamples) <= 0:
        raise ValueError("bootstrap_resamples must be positive")

    grouped: dict[str, dict[EqualWorkArm, ArmObservation]] = defaultdict(dict)
    for observation in observations:
        if observation.completion_status != CompletionStatus.ERROR:
            grouped[observation.pair_id][observation.arm] = observation
    differences: list[float] = []
    for arms in grouped.values():
        if treatment not in arms or baseline not in arms:
            continue

        def recovered_by(record: ArmObservation) -> float:
            return float(
                record.recovered
                and record.time_to_verified_equation is not None
                and record.time_to_verified_equation <= fixed_time
            )

        differences.append(recovered_by(arms[treatment]) - recovered_by(arms[baseline]))
    if not differences:
        raise ValueError("no complete treatment/baseline pairs")

    estimate = statistics.fmean(differences)
    rng = random.Random(int(bootstrap_seed))
    samples = sorted(
        statistics.fmean(
            differences[rng.randrange(len(differences))]
            for _ in range(len(differences))
        )
        for _ in range(int(bootstrap_resamples))
    )
    alpha = 1.0 - confidence_level
    return PairedDifference(
        treatment=treatment,
        baseline=baseline,
        metric=f"verified_recovery_by_{fixed_time:g}_seconds",
        pairs=len(differences),
        estimate=estimate,
        confidence_level=confidence_level,
        confidence_interval=(
            _percentile(samples, alpha / 2.0),
            _percentile(samples, 1.0 - alpha / 2.0),
        ),
    )


def arm_order_counts(plan: EqualWorkPlan) -> Mapping[EqualWorkArm, Counter[int]]:
    """Expose randomized position counts for balance diagnostics."""

    result: dict[EqualWorkArm, Counter[int]] = {arm: Counter() for arm in EqualWorkArm}
    for run in plan.runs:
        result[run.arm][run.order_index] += 1
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """Describe the executable four-arm contract."""

    parser = argparse.ArgumentParser(
        description=(
            "Four-arm equal-work CurvSift controlled-host harness. Import "
            "build_equal_work_plan to create a frozen randomized run plan."
        )
    )
    parser.add_argument(
        "--describe-json",
        action="store_true",
        help="emit the exact four arm definitions as JSON",
    )
    arguments = parser.parse_args(argv)
    if arguments.describe_json:
        print(
            json.dumps(
                {
                    "arms": [
                        {
                            "name": arm.value,
                            "broad_scoring": (ARM_DEFINITIONS[arm].broad_scoring),
                            "elite_fitter": (ARM_DEFINITIONS[arm].elite_fitter),
                        }
                        for arm in EqualWorkArm
                    ],
                    "fixed_work_fields": [
                        field.name for field in dataclasses.fields(EqualWorkContract)
                    ],
                    "primary_metric": (
                        "P(verified correct equation by literal time t)"
                    ),
                },
                indent=2,
                sort_keys=True,
            )
        )
    else:
        parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
