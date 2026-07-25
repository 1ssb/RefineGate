#!/usr/bin/env python
"""Frozen three-arm PySR transfer-study planner and single-run worker.

This runner uses only documented PySR surfaces: ``PySRRegressor`` constructor
arguments, ``fit``, the public ``equations_`` table, and ``sympy(index=...)``.
PySR itself is imported lazily by :mod:`arraypull.integrations.pysr`.

The planner is usable in the base environment.  Result-bearing CurvSift runs
additionally require a backend-specific objective hook whose Julia source is
passed through PySR's documented ``loss_function`` interface.  The worker
never substitutes post-hoc reranking for an in-search scoring hook.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arraypull.integrations.pysr import (  # noqa: E402
    OBJECTIVE_PROTOCOL_VERSION,
    InvalidScoringHookError,
    PySRAdapter,
    ScoringContext,
    StaticJuliaObjectiveHook,
    TransferArm,
    pysr_version,
)


CONFIG_FILENAMES = (
    "tasks.yaml",
    "operators.yaml",
    "budgets.yaml",
    "precision.yaml",
    "recovery.yaml",
)
EXPECTED_STRATA = frozenset(
    {
        "polynomial",
        "rational",
        "transcendental",
        "noise_extrapolation_irrelevant",
    }
)
EXPECTED_ARMS = tuple(arm.value for arm in TransferArm)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _stable_integer(value: str) -> int:
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _json_ready(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return _json_ready(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
    except ImportError:
        pass
    if isinstance(value, float) and not math.isfinite(value):
        return (
            "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
        )
    return value


@dataclasses.dataclass(frozen=True)
class FrozenTransferStudy:
    config_dir: Path
    documents: Mapping[str, Mapping[str, Any]]
    configuration_sha256: str

    @property
    def study_id(self) -> str:
        return str(self.documents["tasks.yaml"]["study_id"])

    @property
    def tasks(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(self.documents["tasks.yaml"]["tasks"])

    @property
    def seeds(self) -> tuple[int, ...]:
        return tuple(
            int(seed) for seed in self.documents["budgets.yaml"]["paired_seeds"]
        )

    def task(self, task_id: str) -> Mapping[str, Any]:
        for task in self.tasks:
            if str(task["id"]) == task_id:
                return task
        raise KeyError(f"unknown transfer task {task_id!r}")


def _load_yaml(path: Path) -> Mapping[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "loading transfer configs requires PyYAML; PySR is not required"
        ) from exc
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return document


def _validate_ranges(task: Mapping[str, Any], key: str) -> None:
    ranges = task.get(key)
    variables = task.get("variables")
    if not isinstance(ranges, list) or len(ranges) != len(variables):
        raise ValueError(f"task {task.get('id')!r}: {key} must match variables")
    for bounds in ranges:
        if (
            not isinstance(bounds, list)
            or len(bounds) != 2
            or not float(bounds[0]) < float(bounds[1])
        ):
            raise ValueError(f"task {task.get('id')!r}: invalid bounds in {key}")


def _validate_study(documents: Mapping[str, Mapping[str, Any]]) -> None:
    study_ids = {str(doc.get("study_id")) for doc in documents.values()}
    if len(study_ids) != 1 or None in study_ids:
        raise ValueError("all transfer configs must share one study_id")
    for filename, document in documents.items():
        if document.get("schema_version") != 1:
            raise ValueError(f"{filename}: unsupported schema_version")
        if document.get("frozen") is not True:
            raise ValueError(f"{filename}: result-bearing config must be frozen")

    tasks = documents["tasks.yaml"].get("tasks")
    if not isinstance(tasks, list) or len(tasks) < 30:
        raise ValueError("transfer_v1 requires at least 30 frozen tasks")
    ids = [str(task.get("id")) for task in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError("task IDs must be unique")
    strata = Counter(str(task.get("stratum")) for task in tasks)
    if not EXPECTED_STRATA.issubset(strata):
        missing = sorted(EXPECTED_STRATA - set(strata))
        raise ValueError(f"missing required task strata: {missing}")
    for task in tasks:
        variables = task.get("variables")
        if (
            not isinstance(variables, list)
            or not variables
            or len(set(map(str, variables))) != len(variables)
        ):
            raise ValueError(f"task {task.get('id')!r}: variables must be unique")
        if not isinstance(task.get("target"), str):
            raise ValueError(f"task {task.get('id')!r}: target is required")
        for key in (
            "train_ranges",
            "validation_ranges",
            "extrapolation_ranges",
        ):
            _validate_ranges(task, key)
        noise = float(task.get("train_noise_relative_std", -1.0))
        if not 0.0 <= noise <= 1.0:
            raise ValueError(f"task {task.get('id')!r}: invalid training noise")

    budgets = documents["budgets.yaml"]
    seeds = [int(seed) for seed in budgets.get("paired_seeds", ())]
    if len(seeds) < 10 or len(set(seeds)) != len(seeds):
        raise ValueError("transfer_v1 requires at least 10 unique paired seeds")
    arms = tuple(str(item.get("id")) for item in budgets.get("arms", ()))
    if arms != EXPECTED_ARMS:
        raise ValueError(f"arms must be exactly {EXPECTED_ARMS}, received {arms}")
    if int(budgets["completion"]["paired_runs_required_per_task"]) < 10:
        raise ValueError("at least 10 paired runs are required per task")
    if float(budgets["completion"]["minimum_fraction"]) < 0.95:
        raise ValueError("the completion threshold cannot be below 95%")
    if budgets["primary_budget"]["deployment_mode"] != "cold_fresh_process":
        raise ValueError("transfer_v1 primary mode is cold_fresh_process")
    if not budgets["primary_budget"]["compilation_and_bridge_startup_included"]:
        raise ValueError("primary timing must include bridge startup")

    precision = documents["precision.yaml"]
    decisions = set(precision["search"]["accepted_decisions"])
    if decisions != {"SAFE_FP32", "PROMOTE_TO_FP64"}:
        raise ValueError("precision routing decisions have changed")
    if precision["search"]["rejected_decision"] != "REJECT_WITH_REASON":
        raise ValueError("precision rejection decision has changed")
    from arraypull.numerics.safety_policy import SafetyPolicy

    policy_defaults = {
        key: float(value) for key, value in dataclasses.asdict(SafetyPolicy()).items()
    }
    configured_detector = {
        str(key): float(value) for key, value in precision["detector"].items()
    }
    if configured_detector != policy_defaults:
        raise ValueError("precision.detector must exactly match SafetyPolicy defaults")


def load_study(config_dir: str | Path) -> FrozenTransferStudy:
    directory = Path(config_dir).resolve()
    documents = {
        filename: _load_yaml(directory / filename) for filename in CONFIG_FILENAMES
    }
    _validate_study(documents)
    canonical = json.dumps(
        _json_ready(documents),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return FrozenTransferStudy(
        config_dir=directory,
        documents=documents,
        configuration_sha256=hashlib.sha256(canonical).hexdigest(),
    )


def randomized_arm_order(
    study: FrozenTransferStudy,
    task_id: str,
    seed: int,
) -> tuple[str, ...]:
    configured = study.documents["budgets.yaml"]["arm_order"]
    random_seed = _stable_integer(f"{study.study_id}:{task_id}:{int(seed)}") ^ int(
        configured["seed_xor"]
    )
    arms = list(EXPECTED_ARMS)
    random.Random(random_seed).shuffle(arms)
    return tuple(arms)


def build_run_plan(study: FrozenTransferStudy) -> dict[str, Any]:
    jobs: list[dict[str, Any]] = []
    for task in study.tasks:
        task_id = str(task["id"])
        for seed in study.seeds:
            order = randomized_arm_order(study, task_id, seed)
            for order_index, arm in enumerate(order):
                jobs.append(
                    {
                        "task_id": task_id,
                        "stratum": str(task["stratum"]),
                        "paired_seed": int(seed),
                        "arm": arm,
                        "arm_order": list(order),
                        "arm_order_index": int(order_index),
                    }
                )
    return {
        "kind": "curvsift_pysr_transfer_plan",
        "result_bearing": False,
        "study_id": study.study_id,
        "configuration_sha256": study.configuration_sha256,
        "task_count": len(study.tasks),
        "strata": dict(
            sorted(Counter(str(task["stratum"]) for task in study.tasks).items())
        ),
        "paired_seed_count": len(study.seeds),
        "arms": list(EXPECTED_ARMS),
        "job_count": len(jobs),
        "jobs": jobs,
    }


@dataclasses.dataclass(frozen=True)
class DatasetSplits:
    X_train: Any
    y_train: Any
    X_validation: Any
    y_validation: Any
    X_extrapolation: Any
    y_extrapolation: Any


def _target_callable(task: Mapping[str, Any]) -> Any:
    import sympy as sp

    symbols = tuple(sp.Symbol(str(name)) for name in task["variables"])
    expression = sp.sympify(
        str(task["target"]),
        locals={
            **{str(symbol): symbol for symbol in symbols},
            "sin": sp.sin,
            "cos": sp.cos,
            "exp": sp.exp,
            "log": sp.log,
        },
    )
    undeclared = expression.free_symbols - set(symbols)
    if undeclared:
        raise ValueError(
            f"task {task['id']!r} has undeclared symbols: "
            f"{sorted(map(str, undeclared))}"
        )
    return expression, symbols, sp.lambdify(symbols, expression, "numpy")


def _sample_uniform(
    rng: Any,
    ranges: Sequence[Sequence[float]],
    count: int,
) -> Any:
    import numpy as np

    columns = [
        rng.uniform(float(low), float(high), size=int(count)) for low, high in ranges
    ]
    return np.stack(columns, axis=1).astype(np.float32)


def _evaluate_target(function: Any, X: Any) -> Any:
    import numpy as np

    values = np.asarray(
        function(*(X[:, index] for index in range(X.shape[1]))),
        dtype=np.float64,
    )
    if values.ndim == 0:
        values = np.full(X.shape[0], float(values), dtype=np.float64)
    values = np.reshape(values, (X.shape[0],))
    if not np.all(np.isfinite(values)):
        raise ValueError("configured target is non-finite on a data split")
    return values


def build_dataset(
    study: FrozenTransferStudy,
    task: Mapping[str, Any],
    seed: int,
) -> DatasetSplits:
    import numpy as np

    budgets = study.documents["budgets.yaml"]["data"]
    seed_sequence = np.random.SeedSequence(
        [int(seed), _stable_integer(str(task["id"]))]
    )
    train_seed, validation_seed, extrapolation_seed, noise_seed = seed_sequence.spawn(4)
    X_train = _sample_uniform(
        np.random.default_rng(train_seed),
        task["train_ranges"],
        int(budgets["train_samples"]),
    )
    X_validation = _sample_uniform(
        np.random.default_rng(validation_seed),
        task["validation_ranges"],
        int(budgets["validation_samples"]),
    )
    X_extrapolation = _sample_uniform(
        np.random.default_rng(extrapolation_seed),
        task["extrapolation_ranges"],
        int(budgets["extrapolation_samples"]),
    )
    _expression, _symbols, function = _target_callable(task)
    y_train = _evaluate_target(function, X_train)
    y_validation = _evaluate_target(function, X_validation)
    y_extrapolation = _evaluate_target(function, X_extrapolation)
    noise_fraction = float(task["train_noise_relative_std"])
    if noise_fraction:
        scale = max(float(np.std(y_train)), 1.0e-12)
        y_train = y_train + np.random.default_rng(noise_seed).normal(
            loc=0.0,
            scale=noise_fraction * scale,
            size=y_train.shape,
        )
    return DatasetSplits(
        X_train=X_train,
        y_train=y_train.astype(np.float32),
        X_validation=X_validation,
        y_validation=y_validation,
        X_extrapolation=X_extrapolation,
        y_extrapolation=y_extrapolation,
    )


def estimator_arguments(
    study: FrozenTransferStudy,
    *,
    seed: int,
    output_directory: Path,
    run_id: str,
) -> dict[str, Any]:
    budgets = study.documents["budgets.yaml"]
    operators = study.documents["operators.yaml"]
    arguments = dict(budgets["pysr"])
    arguments["random_state"] = int(seed)
    arguments["timeout_in_seconds"] = float(
        budgets["primary_budget"]["wall_clock_seconds"]
    )
    arguments["output_directory"] = str(output_directory)
    arguments["run_id"] = run_id
    arguments["temp_equation_file"] = False
    arguments["delete_tempfiles"] = False
    grammar = dict(operators["grammar"])
    constraints = dict(grammar.pop("constraints"))
    for name, value in tuple(constraints.items()):
        if isinstance(value, list):
            constraints[name] = tuple(int(item) for item in value)
    arguments.update(grammar)
    arguments["constraints"] = constraints
    arguments.update(operators["complexity"])
    arguments.pop("metric", None)
    return arguments


def _relative_rmse(prediction: Any, target: Any) -> float:
    import numpy as np

    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if prediction.ndim == 0:
        prediction = np.full(target.shape, float(prediction))
    prediction = np.reshape(prediction, target.shape)
    if not np.all(np.isfinite(prediction)):
        return math.inf
    denominator = max(float(np.sqrt(np.mean(target * target))), 1.0e-12)
    return float(np.sqrt(np.mean((prediction - target) ** 2)) / denominator)


def _candidate_prediction(
    expression: Any,
    variables: Sequence[Any],
    X: Any,
) -> Any:
    import sympy as sp

    function = sp.lambdify(tuple(variables), expression, "numpy")
    return function(*(X[:, index] for index in range(X.shape[1])))


def _high_precision_error(
    candidate: Any,
    target: Any,
    variables: Sequence[Any],
    splits: DatasetSplits,
    recovery: Mapping[str, Any],
) -> dict[str, float]:
    import mpmath
    import sympy as sp

    settings = recovery["auditor"]["high_precision"]
    mpmath.mp.dps = int(settings["decimal_digits"])
    candidate_function = sp.lambdify(tuple(variables), candidate, "mpmath")
    target_function = sp.lambdify(tuple(variables), target, "mpmath")
    count = int(settings["deterministic_points_per_split"])
    maximum_absolute = mpmath.mpf("0")
    maximum_relative = mpmath.mpf("0")
    for X in (splits.X_validation[:count], splits.X_extrapolation[:count]):
        for row in X:
            arguments = tuple(mpmath.mpf(str(float(value))) for value in row)
            observed = candidate_function(*arguments)
            expected = target_function(*arguments)
            absolute = abs(observed - expected)
            relative = absolute / max(abs(expected), mpmath.mpf("1e-40"))
            maximum_absolute = max(maximum_absolute, absolute)
            maximum_relative = max(maximum_relative, relative)
    return {
        "maximum_absolute_error": float(maximum_absolute),
        "maximum_relative_error": float(maximum_relative),
    }


def audit_equations(
    estimator: Any,
    *,
    task: Mapping[str, Any],
    splits: DatasetSplits,
    recovery: Mapping[str, Any],
) -> list[dict[str, Any]]:
    import numpy as np
    import sympy as sp

    target, variables, _function = _target_callable(task)
    canonicalization = recovery["auditor"]["coefficient_canonicalization"]
    tolerance = float(canonicalization["tolerance"])
    canonical_target = sp.nsimplify(
        target,
        tolerance=tolerance,
        full=bool(canonicalization["full"]),
    )
    validation_limit = float(recovery["auditor"]["validation"]["maximum_relative_rmse"])
    extrapolation_limit = float(
        recovery["auditor"]["extrapolation"]["maximum_relative_rmse"]
    )
    high_precision = recovery["auditor"]["high_precision"]
    records: list[dict[str, Any]] = []
    equations = estimator.equations_
    for index in range(len(equations)):
        try:
            expression = sp.sympify(estimator.sympy(index=index))
            canonical = sp.nsimplify(
                expression,
                tolerance=tolerance,
                full=bool(canonicalization["full"]),
            )
            difference = sp.simplify(sp.together(canonical - canonical_target))
            symbolic_exact = bool(difference == 0)
            # Canonicalization is used only to decide structural equivalence.
            # Numeric recovery evidence must evaluate the expression PySR
            # actually fitted. Otherwise ``nsimplify`` can snap an inaccurate
            # coefficient to the target and erase its held-out error.
            validation_prediction = _candidate_prediction(
                expression, variables, splits.X_validation
            )
            extrapolation_prediction = _candidate_prediction(
                expression, variables, splits.X_extrapolation
            )
            validation_error = _relative_rmse(
                validation_prediction, splits.y_validation
            )
            extrapolation_error = _relative_rmse(
                extrapolation_prediction, splits.y_extrapolation
            )
            precise = _high_precision_error(
                expression,
                canonical_target,
                variables,
                splits,
                recovery,
            )
            finite = bool(
                np.isfinite(validation_error)
                and np.isfinite(extrapolation_error)
                and all(np.isfinite(value) for value in precise.values())
            )
            exact = bool(
                finite
                and symbolic_exact
                and validation_error <= validation_limit
                and extrapolation_error <= extrapolation_limit
                and precise["maximum_absolute_error"]
                <= float(high_precision["maximum_absolute_error"])
                and precise["maximum_relative_error"]
                <= float(high_precision["maximum_relative_error"])
            )
            row = equations.iloc[index]
            records.append(
                {
                    "index": int(index),
                    "candidate_expression": str(expression),
                    "canonical_expression": str(canonical),
                    "complexity": int(row["complexity"]),
                    "expression_complexity": int(row["complexity"]),
                    "pysr_loss": float(row["loss"]),
                    "symbolic_exact": symbolic_exact,
                    "finite_predictions": finite,
                    "validation_relative_rmse": validation_error,
                    "extrapolation_relative_rmse": extrapolation_error,
                    "high_precision": precise,
                    "high_precision_maximum_error": max(precise.values()),
                    "verified_exact_recovery": exact,
                    "exact_recovery": exact,
                }
            )
        except Exception as exc:
            records.append(
                {
                    "index": int(index),
                    "verified_exact_recovery": False,
                    "exact_recovery": False,
                    "audit_error": repr(exc),
                }
            )
    return records


def _make_hook(
    *,
    arm: TransferArm,
    objective_source: Path | None,
    implementation_id: str | None,
) -> StaticJuliaObjectiveHook | None:
    if arm is TransferArm.NATIVE:
        if objective_source is not None or implementation_id is not None:
            raise InvalidScoringHookError(
                "the native arm cannot accept a CurvSift objective hook"
            )
        return None
    if objective_source is None or not implementation_id:
        raise InvalidScoringHookError(
            f"{arm.value} requires --objective-source and --implementation-id"
        )
    expected_prefix = "matched-xla-" if arm is TransferArm.MATCHED_XLA else "arraypull-"
    if not implementation_id.startswith(expected_prefix):
        raise InvalidScoringHookError(
            f"{arm.value} implementation_id must start with {expected_prefix!r}"
        )
    return StaticJuliaObjectiveHook.from_file(
        arm=arm,
        implementation_id=implementation_id,
        path=objective_source,
        metadata={"transport": "pysr_documented_loss_function"},
    )


def run_one(
    study: FrozenTransferStudy,
    *,
    task_id: str,
    seed: int,
    arm: TransferArm | str,
    output_directory: Path,
    objective_source: Path | None = None,
    implementation_id: str | None = None,
) -> tuple[dict[str, Any], Path]:
    worker_started = time.perf_counter()
    process_started_utc = _utc_now()
    task = study.task(task_id)
    if int(seed) not in study.seeds:
        raise ValueError(f"seed {seed} is not frozen in transfer_v1")
    selected_arm = TransferArm(arm)
    required_pysr_version = str(
        study.documents["budgets.yaml"]["software"]["pysr_python_version"]
    )
    installed_pysr_version = pysr_version()
    if (
        installed_pysr_version is not None
        and installed_pysr_version != required_pysr_version
    ):
        raise RuntimeError(
            "result-bearing transfer_v1 runs require "
            f"PySR {required_pysr_version}, found {installed_pysr_version}"
        )
    arm_order = randomized_arm_order(study, task_id, int(seed))
    run_id = f"{study.study_id}-{task_id}-seed{int(seed)}-{selected_arm.value}"
    run_directory = output_directory.resolve() / run_id
    run_directory.mkdir(parents=True, exist_ok=False)
    hook = _make_hook(
        arm=selected_arm,
        objective_source=objective_source,
        implementation_id=implementation_id,
    )
    context = ScoringContext(
        task_id=task_id,
        seed=int(seed),
        run_id=run_id,
        precision_bits=int(
            study.documents["precision.yaml"]["search"]["primary_precision_bits"]
        ),
    )
    adapter = PySRAdapter(
        arm=selected_arm,
        estimator_arguments=estimator_arguments(
            study,
            seed=int(seed),
            output_directory=run_directory / "pysr",
            run_id=run_id,
        ),
        scoring_hook=hook,
    )
    splits = build_dataset(study, task, int(seed))
    fit_started = time.perf_counter()
    estimator = adapter.fit(
        splits.X_train,
        splits.y_train,
        variable_names=tuple(map(str, task["variables"])),
        context=context,
    )
    fit_finished = time.perf_counter()
    audits = audit_equations(
        estimator,
        task=task,
        splits=splits,
        recovery=study.documents["recovery.yaml"],
    )
    audit_finished = time.perf_counter()
    recovered = [item for item in audits if item["verified_exact_recovery"]]
    adapter_provenance = adapter.provenance()
    result = {
        "kind": "curvsift_pysr_transfer_single_run",
        "schema_version": 1,
        "result_bearing": False,
        "result_bearing_reason": (
            "PySR's documented batch API does not expose candidate discovery "
            "timestamps or candidate/refinement counters. A literal external "
            "supervisor must attach those fields before aggregate claims."
        ),
        "study_id": study.study_id,
        "configuration_sha256": study.configuration_sha256,
        "run_id": run_id,
        "task_id": task_id,
        "stratum": str(task["stratum"]),
        "paired_seed": int(seed),
        "arm": selected_arm.value,
        "randomized_arm_order": list(arm_order),
        "deployment_mode": study.documents["budgets.yaml"]["primary_budget"][
            "deployment_mode"
        ],
        "objective_protocol_version": (
            OBJECTIVE_PROTOCOL_VERSION if selected_arm.uses_curvsift else None
        ),
        "objective_source_sha256": adapter_provenance["objective"][
            "objective_source_sha256"
        ],
        "adapter": adapter_provenance,
        "process_started_utc": process_started_utc,
        "process_finished_utc": _utc_now(),
        "timing": {
            "worker_total_before_serialization_seconds": (
                audit_finished - worker_started
            ),
            "fit_seconds": fit_finished - fit_started,
            "post_fit_audit_seconds": audit_finished - fit_finished,
            "time_to_candidate": None,
            "time_to_verified_equation": None,
        },
        "candidate_count_in_final_hall_of_fame": len(audits),
        "verified_exact_recovery_at_fit_return": bool(recovered),
        "audited_candidates": audits,
        "unsupported_primary_counters": {
            "candidates_generated_before_recovery": None,
            "full_refinements_before_recovery": None,
            "reason": "not exposed by the documented PySR Python API",
        },
        "claims": [],
    }
    result_path = run_directory / "result.json"
    _write_json(result_path, result)
    return result, result_path


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(_json_ready(payload), indent=2, sort_keys=True) + "\n"
    path.write_text(serialized, encoding="utf-8")
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    path.with_suffix(path.suffix + ".sha256").write_text(
        f"{digest}  {path.name}\n", encoding="utf-8"
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=ROOT / "configs" / "transfer_v1",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser(
        "plan", help="validate configs and emit the randomized paired run plan"
    )
    plan.add_argument("--output", type=Path)
    dry_run = commands.add_parser(
        "dry-run", help="validate one frozen run without importing PySR"
    )
    dry_run.add_argument("--task", required=True)
    dry_run.add_argument("--seed", required=True, type=int)
    dry_run.add_argument("--arm", required=True, choices=EXPECTED_ARMS)
    run = commands.add_parser("run", help="execute one frozen task/seed/arm")
    run.add_argument("--task", required=True)
    run.add_argument("--seed", required=True, type=int)
    run.add_argument("--arm", required=True, choices=EXPECTED_ARMS)
    run.add_argument(
        "--output-directory",
        type=Path,
        default=ROOT / "gpu" / "results" / "pysr_transfer",
    )
    run.add_argument(
        "--objective-source",
        type=Path,
        help="Julia objective source for either CurvSift arm",
    )
    run.add_argument(
        "--implementation-id",
        help="auditable bridge ID: matched-xla-* or arraypull-*",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    study = load_study(args.config_dir)
    if args.command == "plan":
        payload = build_run_plan(study)
        if args.output:
            _write_json(args.output.resolve(), payload)
        else:
            print(json.dumps(_json_ready(payload), indent=2, sort_keys=True))
        return 0
    if args.command == "dry-run":
        task = study.task(args.task)
        if int(args.seed) not in study.seeds:
            raise ValueError(f"seed {args.seed} is not frozen in transfer_v1")
        payload = {
            "kind": "curvsift_pysr_transfer_dry_run",
            "result_bearing": False,
            "claims": [],
            "study_id": study.study_id,
            "configuration_sha256": study.configuration_sha256,
            "task_id": str(task["id"]),
            "stratum": str(task["stratum"]),
            "paired_seed": int(args.seed),
            "arm": str(args.arm),
            "randomized_arm_order": list(
                randomized_arm_order(study, args.task, int(args.seed))
            ),
            "pysr_imported": "pysr" in sys.modules,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    _result, result_path = run_one(
        study,
        task_id=args.task,
        seed=int(args.seed),
        arm=args.arm,
        output_directory=args.output_directory,
        objective_source=args.objective_source,
        implementation_id=args.implementation_id,
    )
    print(result_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
