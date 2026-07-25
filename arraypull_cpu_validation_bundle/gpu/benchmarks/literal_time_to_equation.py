"""Literal, supervisor-timed recovery measurements.

This module is deliberately independent of a particular search engine.  A
worker records the named decision-critical phases while a supervisor owns the
result-bearing clock.  Starting the supervisor clock before invoking
``worker_request`` ensures that process launch, IPC, or service-request
overhead is included.  The supervisor stops only after the worker has emitted
and read back the verified equation artifact.

``time_to_candidate`` is the instant at which the eventually verified
candidate was first generated.  The worker records generation timestamps by
candidate ID, then associates the winning ID only after target-independent
search and expression conversion.  ``time_to_verified_equation`` includes
held-out, extrapolation, and high-precision audits, durable serialization, and
the response to the supervisor.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import enum
import hashlib
import json
import math
import os
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar

from arraypull.expression.native_ir import NativeExpressionIR, NativeNode, Opcode
from arraypull.integrations.sympy import native_ir_to_sympy
from arraypull.search import RecoveryAuditResult, verify_exact_recovery


class DeploymentMode(str, enum.Enum):
    """Compilation/cache state for one literal measurement."""

    COLD_FRESH_PROCESS = "cold_fresh_process"
    PERSISTENT_CACHE_HIT_NEW_PROCESS = "persistent_cache_hit_new_process"
    WARM_LONG_LIVED_SERVICE = "warm_long_lived_service"


class SearchPhase(str, enum.Enum):
    """Names for every decision-critical phase of a successful recovery."""

    CANDIDATE_GENERATION = "candidate_generation"
    CANDIDATE_SCORING = "candidate_scoring"
    CANDIDATE_SELECTION = "candidate_selection"
    CONSTANT_REFINEMENT = "constant_refinement"
    SEARCH_PROPAGATION = "search_propagation"
    EXPRESSION_CONVERSION = "expression_conversion"
    HELDOUT_CHECK = "heldout_check"
    EXTRAPOLATION_CHECK = "extrapolation_check"
    HIGH_PRECISION_VERIFICATION = "high_precision_verification"
    RESULT_SERIALIZATION = "result_serialization"


REQUIRED_RECOVERY_PHASES: tuple[SearchPhase, ...] = tuple(SearchPhase)


class SupervisorPhase(str, enum.Enum):
    """Named intervals surrounding worker execution."""

    PROCESS_OR_SERVICE_REQUEST = "process_or_service_request"
    WORKER_NAMED_EXECUTION = "worker_named_execution"
    VERIFIED_RESULT_RESPONSE = "verified_result_response"


@dataclasses.dataclass(frozen=True, slots=True)
class PhaseSpan:
    """One named, contiguous interval on the worker monotonic clock."""

    name: SearchPhase
    start_offset_ns: int
    end_offset_ns: int

    def __post_init__(self) -> None:
        if int(self.start_offset_ns) < 0:
            raise ValueError("phase start offset must be nonnegative")
        if int(self.end_offset_ns) < int(self.start_offset_ns):
            raise ValueError("phase end cannot precede its start")

    @property
    def duration_seconds(self) -> float:
        return (self.end_offset_ns - self.start_offset_ns) / 1.0e9

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name.value,
            "start_offset_seconds": self.start_offset_ns / 1.0e9,
            "end_offset_seconds": self.end_offset_ns / 1.0e9,
            "duration_seconds": self.duration_seconds,
        }


@dataclasses.dataclass(frozen=True, slots=True)
class SupervisorPhaseSpan:
    """One interval on the result-bearing supervisor clock."""

    name: SupervisorPhase
    start_offset_ns: int
    end_offset_ns: int

    def __post_init__(self) -> None:
        if int(self.start_offset_ns) < 0:
            raise ValueError("supervisor phase start must be nonnegative")
        if int(self.end_offset_ns) < int(self.start_offset_ns):
            raise ValueError("supervisor phase end cannot precede its start")

    @property
    def duration_seconds(self) -> float:
        return (self.end_offset_ns - self.start_offset_ns) / 1.0e9

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name.value,
            "start_offset_seconds": self.start_offset_ns / 1.0e9,
            "end_offset_seconds": self.end_offset_ns / 1.0e9,
            "duration_seconds": self.duration_seconds,
        }


@dataclasses.dataclass(frozen=True, slots=True)
class ArtifactReference:
    """A content-addressed reference to one emitted JSON artifact."""

    path: str
    sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        if not self.path:
            raise ValueError("artifact path cannot be empty")
        if len(self.sha256) != 64:
            raise ValueError("artifact sha256 must contain 64 hex characters")
        try:
            int(self.sha256, 16)
        except ValueError as exc:
            raise ValueError("artifact sha256 is not hexadecimal") from exc
        if int(self.size_bytes) <= 0:
            raise ValueError("artifact cannot be empty")


@dataclasses.dataclass(frozen=True, slots=True)
class SerializedEquation:
    """Durably emitted evidence for one verified recovery."""

    candidate_id: str
    expression: str
    lineage: ArtifactReference
    recovery_audit: ArtifactReference
    recovery_binding: ArtifactReference
    recovered_equation: ArtifactReference

    def __post_init__(self) -> None:
        if not self.candidate_id:
            raise ValueError("candidate_id cannot be empty")
        if not self.expression:
            raise ValueError("expression cannot be empty")


@dataclasses.dataclass(frozen=True, slots=True)
class WorkerTimingReport:
    """A completed worker-side critical path."""

    worker_started_monotonic_ns: int
    worker_finished_monotonic_ns: int
    candidate_identified_offset_ns: int
    phases: tuple[PhaseSpan, ...]
    result: SerializedEquation

    @property
    def worker_elapsed_seconds(self) -> float:
        return (
            self.worker_finished_monotonic_ns - self.worker_started_monotonic_ns
        ) / 1.0e9

    @property
    def worker_time_to_candidate_seconds(self) -> float:
        return self.candidate_identified_offset_ns / 1.0e9


@dataclasses.dataclass(frozen=True, slots=True)
class LiteralTimingResult:
    """The supervisor-owned literal timing record used for analysis."""

    deployment_mode: DeploymentMode
    supervisor_elapsed_seconds: float
    worker_elapsed_seconds: float
    time_to_candidate: float
    time_to_verified_equation: float
    supervisor_worker_discrepancy: float
    discrepancy_limit: float
    discrepancy_gate_passed: bool
    supervisor_phases: tuple[SupervisorPhaseSpan, ...]
    phases: tuple[PhaseSpan, ...]
    result: SerializedEquation

    def as_dict(self) -> dict[str, Any]:
        return {
            "deployment_mode": self.deployment_mode.value,
            "supervisor_elapsed_seconds": self.supervisor_elapsed_seconds,
            "worker_elapsed_seconds": self.worker_elapsed_seconds,
            "time_to_candidate": self.time_to_candidate,
            "time_to_verified_equation": self.time_to_verified_equation,
            "supervisor_worker_discrepancy": (self.supervisor_worker_discrepancy),
            "discrepancy_limit": self.discrepancy_limit,
            "discrepancy_gate_passed": self.discrepancy_gate_passed,
            "supervisor_phase_events": [
                phase.as_dict() for phase in self.supervisor_phases
            ],
            "phase_events": [phase.as_dict() for phase in self.phases],
            "result": dataclasses.asdict(self.result),
        }


T = TypeVar("T")


def _plain_values(values: Any) -> Any:
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "tolist"):
        return values.tolist()
    return values


def _finite_vector(
    values: Any,
    *,
    count: int,
    label: str,
) -> list[float]:
    plain = _plain_values(values)
    if not isinstance(plain, (list, tuple)):
        try:
            plain = list(plain)
        except TypeError as exc:
            raise ValueError(f"{label} must be a one-dimensional sequence") from exc
    if any(isinstance(value, (list, tuple)) for value in plain):
        raise ValueError(f"{label} must be a one-dimensional sequence")
    if len(plain) != int(count):
        raise ValueError(f"{label} must contain {int(count)} values, got {len(plain)}")
    numeric = [float(value) for value in plain]
    if any(not math.isfinite(value) for value in numeric):
        raise ValueError(f"{label} must contain only finite values")
    return numeric


def _finite_rows(
    values: Any,
    *,
    columns: int,
    label: str,
) -> list[list[float]]:
    plain = _plain_values(values)
    if not isinstance(plain, (list, tuple)):
        try:
            plain = list(plain)
        except TypeError as exc:
            raise ValueError(f"{label} must be a two-dimensional sequence") from exc
    if not plain:
        raise ValueError(f"{label} must contain at least one row")
    rows: list[list[float]] = []
    for row_index, row in enumerate(plain):
        row = _plain_values(row)
        if not isinstance(row, (list, tuple)) or len(row) != int(columns):
            raise ValueError(
                f"{label} row {row_index} must contain {int(columns)} values"
            )
        numeric = [float(value) for value in row]
        if any(not math.isfinite(value) for value in numeric):
            raise ValueError(f"{label} row {row_index} contains nonfinite values")
        rows.append(numeric)
    return rows


def _fitted_expression(
    candidate: NativeExpressionIR,
    candidate_parameters: Sequence[float],
) -> str:
    if not isinstance(candidate, NativeExpressionIR):
        raise TypeError("candidate must be a NativeExpressionIR")
    expression = str(
        native_ir_to_sympy(
            candidate,
            parameter_values=candidate_parameters,
        )
    )
    if not expression:
        raise ValueError("candidate conversion produced an empty expression")
    return expression


class WorkerTimeline:
    """Record a gap-free named timeline inside a search worker.

    The recorder assigns time between adjacent context-manager calls to the
    next named phase.  Consequently all worker time is charged and there is no
    unnamed excluded interval.  A phase name may repeat across generations;
    completion requires an ordered successful-recovery subsequence containing
    every member of :data:`REQUIRED_RECOVERY_PHASES`.
    """

    def __init__(
        self,
        *,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self._clock_ns = clock_ns
        self._started_ns = int(clock_ns())
        self._last_end_ns = self._started_ns
        self._spans: list[PhaseSpan] = []
        self._active: SearchPhase | None = None
        self._generated_candidates: dict[str, int] = {}
        self._candidate_id: str | None = None
        self._candidate_identified_ns: int | None = None
        self._candidate_topology_hash: str | None = None
        self._candidate_parameters: tuple[float, ...] | None = None
        self._candidate_expression: str | None = None
        self._finished = False

    @contextlib.contextmanager
    def phase(self, name: SearchPhase | str) -> Iterator[None]:
        """Measure one named phase, including preceding dispatch overhead."""

        if self._finished:
            raise RuntimeError("the worker timeline is already finished")
        if self._active is not None:
            raise RuntimeError("worker phases cannot overlap or nest")
        phase_name = SearchPhase(name)
        self._active = phase_name
        start_ns = self._last_end_ns
        try:
            yield
        finally:
            end_ns = int(self._clock_ns())
            if end_ns < start_ns:
                raise RuntimeError("worker monotonic clock moved backwards")
            self._spans.append(
                PhaseSpan(
                    name=phase_name,
                    start_offset_ns=start_ns - self._started_ns,
                    end_offset_ns=end_ns - self._started_ns,
                )
            )
            self._last_end_ns = end_ns
            self._active = None

    def measure(
        self,
        name: SearchPhase | str,
        function: Callable[..., T],
        /,
        *args: Any,
        **kwargs: Any,
    ) -> T:
        """Run ``function`` as one named phase and return its result."""

        with self.phase(name):
            return function(*args, **kwargs)

    def convert_candidate(
        self,
        candidate_id: str,
        candidate: NativeExpressionIR,
        candidate_parameters: Any,
    ) -> str:
        """Convert and bind the recovered candidate inside the named phase."""

        if self._active is not None:
            raise RuntimeError("convert_candidate must be called between phases")
        if self._candidate_identified_ns is not None:
            raise RuntimeError("the recovered candidate is already marked")
        candidate_id = str(candidate_id)
        if not candidate_id:
            raise ValueError("candidate_id cannot be empty")
        if candidate_id not in self._generated_candidates:
            raise ValueError(
                "the recovered candidate has no recorded generation timestamp"
            )
        if not isinstance(candidate, NativeExpressionIR):
            raise TypeError("candidate must be a NativeExpressionIR")
        numeric_parameters = _finite_vector(
            candidate_parameters,
            count=candidate.parameter_count,
            label="candidate_parameters",
        )
        with self.phase(SearchPhase.EXPRESSION_CONVERSION):
            expression = _fitted_expression(candidate, numeric_parameters)
        self._candidate_id = candidate_id
        self._candidate_identified_ns = self._generated_candidates[candidate_id]
        self._candidate_topology_hash = candidate.topology_hash
        self._candidate_parameters = tuple(numeric_parameters)
        self._candidate_expression = expression
        return expression

    def require_candidate_binding(
        self,
        *,
        candidate_id: str,
        candidate: NativeExpressionIR,
        candidate_parameters: Sequence[float],
        expression: str,
    ) -> None:
        """Require serialization to use the candidate converted on this timeline."""

        if self._candidate_id != candidate_id:
            raise ValueError("serialized candidate ID does not match conversion")
        if self._candidate_topology_hash != candidate.topology_hash:
            raise ValueError("serialized candidate IR does not match conversion")
        if self._candidate_parameters != tuple(candidate_parameters):
            raise ValueError("serialized fitted parameters do not match conversion")
        if self._candidate_expression != expression:
            raise ValueError(
                "serialized expression does not match candidate conversion"
            )

    def record_generated_candidate(self, candidate_id: str) -> None:
        """Record when one candidate first enters the generated population."""

        if self._active is not None:
            raise RuntimeError(
                "record_generated_candidate must be called between phases"
            )
        if not self._spans or (
            self._spans[-1].name != SearchPhase.CANDIDATE_GENERATION
        ):
            raise RuntimeError(
                "candidate IDs must be recorded immediately after generation"
            )
        candidate_id = str(candidate_id)
        if not candidate_id:
            raise ValueError("candidate_id cannot be empty")
        self._generated_candidates.setdefault(candidate_id, self._last_end_ns)

    def finish(self, result: SerializedEquation) -> WorkerTimingReport:
        """Validate and freeze the worker timeline."""

        if self._finished:
            raise RuntimeError("the worker timeline is already finished")
        if self._active is not None:
            raise RuntimeError("cannot finish during an active phase")
        if self._candidate_identified_ns is None:
            raise RuntimeError("no recovered candidate was marked")
        if result.candidate_id != self._candidate_id:
            raise ValueError("serialized result does not match marked candidate")
        if result.expression != self._candidate_expression:
            raise ValueError("serialized result does not match converted expression")
        if not self._spans or (
            self._spans[-1].name != SearchPhase.RESULT_SERIALIZATION
        ):
            raise RuntimeError("result_serialization must be the final phase")
        _validate_phase_subsequence(self._spans)
        self._finished = True
        return WorkerTimingReport(
            worker_started_monotonic_ns=self._started_ns,
            worker_finished_monotonic_ns=self._last_end_ns,
            candidate_identified_offset_ns=(
                self._candidate_identified_ns - self._started_ns
            ),
            phases=tuple(self._spans),
            result=result,
        )


def _validate_phase_subsequence(phases: Sequence[PhaseSpan]) -> None:
    required_index = 0
    for phase in phases:
        if phase.name == REQUIRED_RECOVERY_PHASES[required_index]:
            required_index += 1
            if required_index == len(REQUIRED_RECOVERY_PHASES):
                return
    missing = REQUIRED_RECOVERY_PHASES[required_index:]
    raise ValueError(
        "worker timeline has no complete ordered recovery path; missing "
        + ", ".join(phase.value for phase in missing)
    )


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def _write_verified_json(
    path: Path,
    payload: Mapping[str, Any],
) -> ArtifactReference:
    encoded = _canonical_json_bytes(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    observed = path.read_bytes()
    if observed != encoded:
        raise OSError(f"serialized artifact read-back mismatch: {path}")
    return ArtifactReference(
        path=str(path),
        sha256=hashlib.sha256(observed).hexdigest(),
        size_bytes=len(observed),
    )


def emit_verified_equation(
    timeline: WorkerTimeline,
    output_directory: str | Path,
    *,
    candidate_id: str,
    candidate: NativeExpressionIR,
    target: NativeExpressionIR,
    candidate_parameters: Any,
    target_parameters: Any,
    heldout_inputs: Any,
    extrapolation_inputs: Any,
    lineage: Mapping[str, Any],
    recovery_audit: RecoveryAuditResult,
) -> SerializedEquation:
    """Recompute, bind, and serialize one verified fitted equation."""

    if not isinstance(recovery_audit, RecoveryAuditResult):
        raise TypeError("recovery_audit must be a RecoveryAuditResult")
    if not isinstance(candidate, NativeExpressionIR):
        raise TypeError("candidate must be a NativeExpressionIR")
    if not isinstance(target, NativeExpressionIR):
        raise TypeError("target must be a NativeExpressionIR")
    if not lineage:
        raise ValueError("lineage evidence cannot be empty")
    candidate_id = str(candidate_id)
    if not candidate_id:
        raise ValueError("candidate_id cannot be empty")
    numeric_candidate_parameters = _finite_vector(
        candidate_parameters,
        count=candidate.parameter_count,
        label="candidate_parameters",
    )
    numeric_target_parameters = _finite_vector(
        target_parameters,
        count=target.parameter_count,
        label="target_parameters",
    )
    numeric_heldout_inputs = _finite_rows(
        heldout_inputs,
        columns=candidate.variable_count,
        label="heldout_inputs",
    )
    numeric_extrapolation_inputs = _finite_rows(
        extrapolation_inputs,
        columns=candidate.variable_count,
        label="extrapolation_inputs",
    )
    expression = _fitted_expression(candidate, numeric_candidate_parameters)
    timeline.require_candidate_binding(
        candidate_id=candidate_id,
        candidate=candidate,
        candidate_parameters=numeric_candidate_parameters,
        expression=expression,
    )

    with timeline.phase(SearchPhase.HIGH_PRECISION_VERIFICATION):
        recomputed_audit = verify_exact_recovery(
            candidate,
            target,
            candidate_parameters=numeric_candidate_parameters,
            target_parameters=numeric_target_parameters,
            heldout_inputs=numeric_heldout_inputs,
            extrapolation_inputs=numeric_extrapolation_inputs,
            absolute_tolerance=recovery_audit.absolute_tolerance,
            relative_tolerance=recovery_audit.relative_tolerance,
            precision_digits=recovery_audit.precision_digits,
            relative_error_floor=recovery_audit.relative_error_floor,
        )
        if recomputed_audit != recovery_audit:
            raise ValueError(
                "provided recovery audit does not match deterministic replay"
            )
        if not recomputed_audit.exact_recovery:
            raise ValueError("cannot serialize an unverified equation")

    output = Path(output_directory)
    with timeline.phase(SearchPhase.RESULT_SERIALIZATION):
        lineage_reference = _write_verified_json(
            output / "lineage.json",
            {
                "candidate_id": candidate_id,
                "lineage": dict(lineage),
            },
        )
        audit_reference = _write_verified_json(
            output / "recovery_audit.json",
            {
                "candidate_id": candidate_id,
                "audit": dataclasses.asdict(recovery_audit),
            },
        )
        binding_reference = _write_verified_json(
            output / "recovery_binding.json",
            {
                "schema_version": 1,
                "candidate_id": candidate_id,
                "derived_expression": expression,
                "candidate_ir": candidate.to_metadata(),
                "target_ir": target.to_metadata(),
                "candidate_parameters": numeric_candidate_parameters,
                "target_parameters": numeric_target_parameters,
                "heldout_inputs": numeric_heldout_inputs,
                "extrapolation_inputs": numeric_extrapolation_inputs,
                "audit_settings": {
                    "absolute_tolerance": recovery_audit.absolute_tolerance,
                    "relative_tolerance": recovery_audit.relative_tolerance,
                    "relative_error_floor": recovery_audit.relative_error_floor,
                    "precision_digits": recovery_audit.precision_digits,
                },
            },
        )
        result_reference = _write_verified_json(
            output / "recovered_equation.json",
            {
                "candidate_id": candidate_id,
                "expression": expression,
                "parameters": numeric_candidate_parameters,
                "lineage_artifact": dataclasses.asdict(lineage_reference),
                "recovery_audit_artifact": dataclasses.asdict(audit_reference),
                "recovery_binding_artifact": dataclasses.asdict(binding_reference),
                "verified": True,
            },
        )
    return SerializedEquation(
        candidate_id=candidate_id,
        expression=expression,
        lineage=lineage_reference,
        recovery_audit=audit_reference,
        recovery_binding=binding_reference,
        recovered_equation=result_reference,
    )


def _read_verified_artifact(reference: ArtifactReference) -> dict[str, Any]:
    path = Path(reference.path)
    observed = path.read_bytes()
    if len(observed) != reference.size_bytes:
        raise ValueError(f"artifact size changed after serialization: {path}")
    if hashlib.sha256(observed).hexdigest() != reference.sha256:
        raise ValueError(f"artifact checksum changed after serialization: {path}")
    try:
        payload = json.loads(observed)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"serialized artifact is not valid JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"serialized artifact must contain an object: {path}")
    return payload


def _ir_from_metadata(metadata: Any, *, label: str) -> NativeExpressionIR:
    if not isinstance(metadata, dict):
        raise ValueError(f"{label} metadata must be an object")
    try:
        raw_nodes = metadata["nodes"]
        nodes = tuple(
            NativeNode(
                opcode=Opcode(node["opcode"]),
                lhs=int(node["lhs"]),
                rhs=int(node["rhs"]),
                index=int(node["index"]),
                value=float(node["value"]),
            )
            for node in raw_nodes
        )
        ir = NativeExpressionIR(
            nodes=nodes,
            root=int(metadata["root"]),
            variable_names=tuple(map(str, metadata["variable_names"])),
            parameter_names=tuple(map(str, metadata["parameter_names"])),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{label} metadata cannot reconstruct an IR") from exc
    if metadata.get("topology_hash") != ir.topology_hash:
        raise ValueError(f"{label} topology hash does not match metadata")
    return ir


def _reference_payload(
    payload: Mapping[str, Any],
    key: str,
    reference: ArtifactReference,
) -> None:
    if payload.get(key) != dataclasses.asdict(reference):
        raise ValueError(f"recovered equation has a mismatched {key}")


def replay_serialized_equation(result: SerializedEquation) -> RecoveryAuditResult:
    """Replay exact recovery solely from the content-addressed artifacts."""

    lineage_payload = _read_verified_artifact(result.lineage)
    audit_payload = _read_verified_artifact(result.recovery_audit)
    binding_payload = _read_verified_artifact(result.recovery_binding)
    equation_payload = _read_verified_artifact(result.recovered_equation)
    for name, payload in (
        ("lineage", lineage_payload),
        ("recovery audit", audit_payload),
        ("recovery binding", binding_payload),
        ("recovered equation", equation_payload),
    ):
        if payload.get("candidate_id") != result.candidate_id:
            raise ValueError(f"{name} candidate ID changed")

    if equation_payload.get("verified") is not True:
        raise ValueError("recovered equation artifact is not marked verified")
    if equation_payload.get("expression") != result.expression:
        raise ValueError("recovered equation expression changed")
    _reference_payload(
        equation_payload,
        "lineage_artifact",
        result.lineage,
    )
    _reference_payload(
        equation_payload,
        "recovery_audit_artifact",
        result.recovery_audit,
    )
    _reference_payload(
        equation_payload,
        "recovery_binding_artifact",
        result.recovery_binding,
    )

    candidate = _ir_from_metadata(
        binding_payload.get("candidate_ir"),
        label="candidate IR",
    )
    target = _ir_from_metadata(
        binding_payload.get("target_ir"),
        label="target IR",
    )
    candidate_parameters = _finite_vector(
        binding_payload.get("candidate_parameters"),
        count=candidate.parameter_count,
        label="candidate_parameters",
    )
    target_parameters = _finite_vector(
        binding_payload.get("target_parameters"),
        count=target.parameter_count,
        label="target_parameters",
    )
    heldout_inputs = _finite_rows(
        binding_payload.get("heldout_inputs"),
        columns=candidate.variable_count,
        label="heldout_inputs",
    )
    extrapolation_inputs = _finite_rows(
        binding_payload.get("extrapolation_inputs"),
        columns=candidate.variable_count,
        label="extrapolation_inputs",
    )
    settings = binding_payload.get("audit_settings")
    if not isinstance(settings, dict):
        raise ValueError("recovery binding lacks audit settings")
    try:
        recomputed = verify_exact_recovery(
            candidate,
            target,
            candidate_parameters=candidate_parameters,
            target_parameters=target_parameters,
            heldout_inputs=heldout_inputs,
            extrapolation_inputs=extrapolation_inputs,
            absolute_tolerance=float(settings["absolute_tolerance"]),
            relative_tolerance=float(settings["relative_tolerance"]),
            precision_digits=int(settings["precision_digits"]),
            relative_error_floor=float(settings["relative_error_floor"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("recovery binding has invalid audit settings") from exc
    recorded_audit = audit_payload.get("audit")
    if not isinstance(recorded_audit, dict) or (
        _canonical_json_bytes(dataclasses.asdict(recomputed))
        != _canonical_json_bytes(recorded_audit)
    ):
        raise ValueError("replayed recovery audit differs from recorded audit")
    if not recomputed.exact_recovery:
        raise ValueError("replayed recovery is not exact")
    expression = _fitted_expression(candidate, candidate_parameters)
    if binding_payload.get("derived_expression") != expression:
        raise ValueError("recovery binding expression is not candidate-derived")
    if result.expression != expression:
        raise ValueError("serialized expression is not candidate-derived")
    if equation_payload.get("parameters") != candidate_parameters:
        raise ValueError("serialized parameters differ from recovery binding")
    return recomputed


def verify_serialized_equation(result: SerializedEquation) -> None:
    """Re-hash, cross-bind, and replay every emitted recovery artifact."""

    replay_serialized_equation(result)


def _coerce_deployment_mode(
    deployment_mode: DeploymentMode | str,
) -> DeploymentMode:
    try:
        return DeploymentMode(deployment_mode)
    except ValueError as exc:
        choices = ", ".join(mode.value for mode in DeploymentMode)
        raise ValueError(
            f"deployment_mode must be explicit; choose one of: {choices}"
        ) from exc


def run_literal_request(
    worker_request: Callable[[], WorkerTimingReport],
    *,
    deployment_mode: DeploymentMode | str,
    discrepancy_limit: float = 0.05,
    supervisor_clock_ns: Callable[[], int] = time.monotonic_ns,
    enforce_discrepancy_gate: bool = False,
) -> LiteralTimingResult:
    """Measure a process launch or service request on a supervisor clock."""

    mode = _coerce_deployment_mode(deployment_mode)
    discrepancy_limit = float(discrepancy_limit)
    if not 0.0 <= discrepancy_limit < 1.0:
        raise ValueError("discrepancy_limit must lie in [0, 1)")

    supervisor_started_ns = int(supervisor_clock_ns())
    worker = worker_request()
    if not isinstance(worker, WorkerTimingReport):
        raise TypeError("worker_request must return WorkerTimingReport")
    _validate_phase_subsequence(worker.phases)
    if worker.phases[-1].name != SearchPhase.RESULT_SERIALIZATION:
        raise ValueError("serialization is not the final worker phase")
    # Read and hash the worker's durable outputs before stopping the literal
    # clock. This makes verified serialization part of the measured response.
    verify_serialized_equation(worker.result)
    supervisor_finished_ns = int(supervisor_clock_ns())
    if supervisor_finished_ns <= supervisor_started_ns:
        raise RuntimeError("supervisor elapsed time must be positive")
    if worker.worker_started_monotonic_ns < supervisor_started_ns:
        raise ValueError("worker clock starts before the supervisor request")
    if worker.worker_finished_monotonic_ns > supervisor_finished_ns:
        raise ValueError("worker clock finishes after the supervisor response")

    supervisor_elapsed = (supervisor_finished_ns - supervisor_started_ns) / 1.0e9
    worker_elapsed = worker.worker_elapsed_seconds
    discrepancy = abs(supervisor_elapsed - worker_elapsed) / supervisor_elapsed
    gate_passed = discrepancy <= discrepancy_limit
    if enforce_discrepancy_gate and not gate_passed:
        raise RuntimeError(
            "supervisor/worker timing discrepancy "
            f"{discrepancy:.3%} exceeds {discrepancy_limit:.3%}"
        )

    candidate_ns = (
        worker.worker_started_monotonic_ns + worker.candidate_identified_offset_ns
    )
    time_to_candidate = (candidate_ns - supervisor_started_ns) / 1.0e9
    if not 0.0 <= time_to_candidate <= supervisor_elapsed:
        raise ValueError("candidate timestamp lies outside supervisor interval")

    worker_start_offset = worker.worker_started_monotonic_ns - supervisor_started_ns
    worker_finish_offset = worker.worker_finished_monotonic_ns - supervisor_started_ns
    supervisor_phases = (
        SupervisorPhaseSpan(
            name=SupervisorPhase.PROCESS_OR_SERVICE_REQUEST,
            start_offset_ns=0,
            end_offset_ns=worker_start_offset,
        ),
        SupervisorPhaseSpan(
            name=SupervisorPhase.WORKER_NAMED_EXECUTION,
            start_offset_ns=worker_start_offset,
            end_offset_ns=worker_finish_offset,
        ),
        SupervisorPhaseSpan(
            name=SupervisorPhase.VERIFIED_RESULT_RESPONSE,
            start_offset_ns=worker_finish_offset,
            end_offset_ns=supervisor_finished_ns - supervisor_started_ns,
        ),
    )
    return LiteralTimingResult(
        deployment_mode=mode,
        supervisor_elapsed_seconds=supervisor_elapsed,
        worker_elapsed_seconds=worker_elapsed,
        time_to_candidate=time_to_candidate,
        time_to_verified_equation=supervisor_elapsed,
        supervisor_worker_discrepancy=discrepancy,
        discrepancy_limit=discrepancy_limit,
        discrepancy_gate_passed=gate_passed,
        supervisor_phases=supervisor_phases,
        phases=worker.phases,
        result=worker.result,
    )


def validate_literal_timing(
    result: LiteralTimingResult,
    *,
    require_discrepancy_gate: bool = True,
) -> None:
    """Validate a stored result before calling it time-to-equation."""

    if not isinstance(result.deployment_mode, DeploymentMode):
        raise TypeError("deployment mode is not explicit")
    _validate_phase_subsequence(result.phases)
    if result.phases[-1].name != SearchPhase.RESULT_SERIALIZATION:
        raise ValueError("serialization is not the final worker phase")
    if result.time_to_candidate > result.time_to_verified_equation:
        raise ValueError("candidate timestamp follows verified-equation time")
    if tuple(phase.name for phase in result.supervisor_phases) != tuple(
        SupervisorPhase
    ):
        raise ValueError("supervisor phase events are missing or out of order")
    if not math.isclose(
        sum(phase.duration_seconds for phase in result.supervisor_phases),
        result.supervisor_elapsed_seconds,
        rel_tol=1.0e-12,
        abs_tol=1.0e-12,
    ):
        raise ValueError("supervisor phases do not cover the literal interval")
    verify_serialized_equation(result.result)
    if require_discrepancy_gate and not result.discrepancy_gate_passed:
        raise ValueError("supervisor/worker discrepancy gate failed")


def main(argv: Sequence[str] | None = None) -> int:
    """Describe the executable harness contract.

    Result-bearing runs call :func:`run_literal_request` around their process
    launch or service request.  Keeping the worker callable in the experiment
    driver avoids an unsafe shell-command protocol and preserves typed,
    content-addressed recovery evidence.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Literal supervisor/worker timing contract for CurvSift recovery "
            "studies. Import run_literal_request to execute a typed worker."
        )
    )
    parser.add_argument(
        "--describe-json",
        action="store_true",
        help="emit the deployment modes and required phase names as JSON",
    )
    arguments = parser.parse_args(argv)
    if arguments.describe_json:
        print(
            json.dumps(
                {
                    "deployment_modes": [mode.value for mode in DeploymentMode],
                    "required_phase_events": [
                        phase.value for phase in REQUIRED_RECOVERY_PHASES
                    ],
                    "supervisor_phase_events": [
                        phase.value for phase in SupervisorPhase
                    ],
                    "timestamps": [
                        "time_to_candidate",
                        "time_to_verified_equation",
                    ],
                    "maximum_supervisor_worker_discrepancy": 0.05,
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
