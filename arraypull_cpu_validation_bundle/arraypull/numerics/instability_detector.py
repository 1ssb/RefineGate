"""Deterministic per-candidate FP32 instability detection.

The detector deliberately operates outside the fused kernels.  It replays the
small native IR while retaining intermediate values and analytical derivative
bounds, then combines those observations with the scorer's sufficient
statistics.  No target expression or population-relative threshold is used.
"""

from __future__ import annotations

import dataclasses
import math
from collections import Counter
from collections.abc import Sequence

import torch

from arraypull.expression.mixed_ir import PackedOpcode, ProgramBatch
from arraypull.expression.native_ir import (
    BINARY_OPS,
    UNARY_OPS,
    NativeExpressionIR,
    Opcode,
)
from arraypull.runtime.diagnostics import ScoreDiagnostics

from .safety_policy import SafetyDecision, SafetyPolicy, SafetyReason


@dataclasses.dataclass(frozen=True)
class CandidateMetrics:
    """Scalar evidence used to classify one candidate."""

    dynamic_range: float
    minimum_absolute_divisor: float
    minimum_relative_divisor: float
    minimum_log_argument: float
    maximum_exp_argument: float
    normal_condition_number: float
    minimum_normal_eigenvalue: float
    normal_spectral_radius: float
    effective_rank: int
    active_parameters: int
    value_cancellation_ratio: float
    derivative_cancellation_ratio: float
    perturbation_sensitivity: float
    invalid_fraction: float
    domain_violation_fraction: float
    overflow_fraction: float
    input_finite: bool
    statistics_finite: bool
    trace_domain_valid: bool
    trace_finite: bool

    def to_metadata(self) -> dict[str, float | int | bool | None]:
        """Return strict-JSON-safe evidence without changing internal sentinels."""

        metadata = dataclasses.asdict(self)
        return {
            name: None
            if isinstance(value, float) and not math.isfinite(value)
            else value
            for name, value in metadata.items()
        }


@dataclasses.dataclass(frozen=True)
class CandidateAssessment:
    """Decision, ordered reasons, and evidence for one candidate."""

    decision: SafetyDecision
    reasons: tuple[SafetyReason, ...]
    metrics: CandidateMetrics

    @property
    def reason(self) -> str | None:
        """Return a stable comma-separated reason suitable for audit logs."""

        if not self.reasons:
            return None
        return ",".join(reason.value for reason in self.reasons)

    def to_metadata(self) -> dict[str, object]:
        return {
            "decision": self.decision.value,
            "reasons": [reason.value for reason in self.reasons],
            "metrics": self.metrics.to_metadata(),
        }


@dataclasses.dataclass(frozen=True)
class DetectionResult:
    """Batch of candidate assessments in original population order."""

    assessments: tuple[CandidateAssessment, ...]

    @property
    def decisions(self) -> tuple[SafetyDecision, ...]:
        return tuple(item.decision for item in self.assessments)

    @property
    def safe_fp32_mask(self) -> torch.Tensor:
        return torch.tensor(
            [item.decision is SafetyDecision.SAFE_FP32 for item in self.assessments],
            dtype=torch.bool,
        )

    @property
    def promote_to_fp64_mask(self) -> torch.Tensor:
        return torch.tensor(
            [
                item.decision is SafetyDecision.PROMOTE_TO_FP64
                for item in self.assessments
            ],
            dtype=torch.bool,
        )

    @property
    def rejected_mask(self) -> torch.Tensor:
        return torch.tensor(
            [
                item.decision is SafetyDecision.REJECT_WITH_REASON
                for item in self.assessments
            ],
            dtype=torch.bool,
        )

    def to_metadata(self) -> list[dict[str, object]]:
        return [item.to_metadata() for item in self.assessments]


@dataclasses.dataclass(frozen=True)
class _Trace:
    root: torch.Tensor
    jacobian: torch.Tensor
    derivative_bound: torch.Tensor
    dynamic_range: float
    minimum_absolute_divisor: float
    minimum_relative_divisor: float
    minimum_log_argument: float
    maximum_exp_argument: float
    domain_valid: bool
    finite: bool


@dataclasses.dataclass(frozen=True)
class _BatchValueTrace:
    dynamic_range: torch.Tensor
    minimum_absolute_divisor: torch.Tensor
    minimum_relative_divisor: torch.Tensor
    minimum_log_argument: torch.Tensor
    maximum_exp_argument: torch.Tensor
    value_cancellation_ratio: torch.Tensor
    domain_valid: torch.Tensor
    finite: torch.Tensor


def _finite_scalar(value: torch.Tensor, default: float) -> float:
    if value.numel() == 0:
        return default
    result = float(value.detach().to(device="cpu", dtype=torch.float64))
    return result if math.isfinite(result) else default


def _evaluate_batch_values(
    batch: ProgramBatch,
    X: torch.Tensor,
    parameters: torch.Tensor,
    *,
    signal_floor: float,
) -> _BatchValueTrace:
    """Replay all postfix programs together without materializing derivatives."""

    programs = batch.programs
    samples = int(X.shape[0])
    program_indices = torch.arange(programs)
    stack_values = torch.zeros(
        (programs, batch.max_stack, samples),
        dtype=X.dtype,
    )
    stack_pointer = torch.zeros(programs, dtype=torch.long)
    maximum_magnitude = torch.zeros(programs, dtype=torch.float64)
    minimum_magnitude = torch.full((programs,), float("inf"), dtype=torch.float64)
    minimum_divisor = torch.full((programs,), float("inf"), dtype=torch.float64)
    minimum_relative_divisor = torch.full(
        (programs,), float("inf"), dtype=torch.float64
    )
    minimum_log_argument = torch.full((programs,), float("inf"), dtype=torch.float64)
    maximum_exp_argument = torch.full((programs,), float("-inf"), dtype=torch.float64)
    value_cancellation_ratio = torch.ones(programs, dtype=torch.float64)
    domain_valid = torch.ones(programs, dtype=torch.bool)
    finite = torch.ones(programs, dtype=torch.bool)

    for node_index in range(batch.max_nodes):
        active = node_index < batch.lengths.to(torch.long)
        opcode = batch.opcodes[:, node_index].to(torch.long)
        operand = batch.operands[:, node_index].to(torch.long)
        constant = batch.constants[:, node_index]
        top_index = torch.clamp(stack_pointer - 1, 0, batch.max_stack - 1)
        left_index = torch.clamp(stack_pointer - 2, 0, batch.max_stack - 1)
        top = stack_values[program_indices, top_index]
        left = stack_values[program_indices, left_index]

        is_variable = opcode.eq(int(PackedOpcode.VARIABLE))
        is_parameter = opcode.eq(int(PackedOpcode.PARAMETER))
        is_constant = opcode.eq(int(PackedOpcode.CONSTANT))
        is_add = opcode.eq(int(PackedOpcode.ADD))
        is_sub = opcode.eq(int(PackedOpcode.SUB))
        is_mul = opcode.eq(int(PackedOpcode.MUL))
        is_div = opcode.eq(int(PackedOpcode.DIV))
        is_neg = opcode.eq(int(PackedOpcode.NEG))
        is_square = opcode.eq(int(PackedOpcode.SQUARE))
        is_exp = opcode.eq(int(PackedOpcode.EXP))
        is_log = opcode.eq(int(PackedOpcode.LOG))
        is_sin = opcode.eq(int(PackedOpcode.SIN))
        is_cos = opcode.eq(int(PackedOpcode.COS))
        is_leaf = is_variable | is_parameter | is_constant
        is_unary = is_neg | is_square | is_exp | is_log | is_sin | is_cos

        safe_variable = torch.clamp(operand, 0, max(0, batch.variable_count - 1))
        if batch.variable_count:
            variable_value = X[:, safe_variable].transpose(0, 1)
        else:
            variable_value = torch.zeros(
                (programs, samples),
                dtype=X.dtype,
                device=X.device,
            )
        safe_parameter = torch.clamp(operand, 0, batch.parameter_slots - 1)
        parameter_value = parameters.gather(1, safe_parameter[:, None]).expand(
            programs, samples
        )
        leaf_value = torch.where(
            is_variable[:, None],
            variable_value,
            torch.where(
                is_parameter[:, None],
                parameter_value,
                constant[:, None],
            ),
        )

        positive = top > 0
        nonzero = top != 0
        safe_log = torch.where(positive, top, torch.ones_like(top))
        safe_divisor = torch.where(nonzero, top, torch.ones_like(top))
        unary_value = torch.where(
            is_neg[:, None],
            -top,
            torch.where(
                is_square[:, None],
                top * top,
                torch.where(
                    is_exp[:, None],
                    torch.exp(top),
                    torch.where(
                        is_log[:, None],
                        torch.log(safe_log),
                        torch.where(
                            is_sin[:, None],
                            torch.sin(top),
                            torch.cos(top),
                        ),
                    ),
                ),
            ),
        )
        binary_value = torch.where(
            is_add[:, None],
            left + top,
            torch.where(
                is_sub[:, None],
                left - top,
                torch.where(
                    is_mul[:, None],
                    left * top,
                    left / safe_divisor,
                ),
            ),
        )
        value = torch.where(
            is_leaf[:, None],
            leaf_value,
            torch.where(is_unary[:, None], unary_value, binary_value),
        )

        # Dynamic-range checks over retained intermediates do not detect a
        # low-order term that FP32 already rounded away, for example
        # ``(p0 + 1e8) - 1e8``.  Measure local add/sub cancellation directly
        # from each operation's operands and rounded result.
        absolute_left = torch.abs(left).to(torch.float64)
        absolute_top = torch.abs(top).to(torch.float64)
        absolute_result = torch.abs(binary_value).to(torch.float64)
        largest_operand = torch.maximum(absolute_left, absolute_top)
        smallest_operand = torch.minimum(absolute_left, absolute_top)
        # The first term detects absorption of a low-order operand; the second
        # detects subtraction/addition of large opposing operands.  A unit
        # absolute floor avoids routing ordinary, well-scaled zero crossings.
        resolution_ratio = largest_operand / torch.clamp(
            smallest_operand,
            min=1.0,
        )
        cancellation_ratio = (absolute_left + absolute_top) / torch.clamp(
            absolute_result,
            min=1.0,
        )
        node_cancellation = torch.max(
            torch.maximum(resolution_ratio, cancellation_ratio),
            dim=1,
        ).values
        value_cancellation_ratio = torch.where(
            active & (is_add | is_sub),
            torch.maximum(value_cancellation_ratio, node_cancellation),
            value_cancellation_ratio,
        )

        current_domain_valid = ~(
            (is_log[:, None] & ~positive) | (is_div[:, None] & ~nonzero)
        )
        domain_valid &= torch.all(
            torch.where(active[:, None], current_domain_valid, True),
            dim=1,
        )
        current_finite = torch.all(torch.isfinite(value), dim=1)
        finite &= torch.where(active, current_finite, True)

        magnitude = torch.abs(value).to(torch.float64)
        finite_magnitude = torch.isfinite(magnitude)
        node_maximum = torch.max(
            torch.where(finite_magnitude, magnitude, 0.0),
            dim=1,
        ).values
        positive_magnitude = finite_magnitude & magnitude.gt(float(signal_floor))
        node_minimum = torch.min(
            torch.where(
                positive_magnitude,
                magnitude,
                torch.full_like(magnitude, float("inf")),
            ),
            dim=1,
        ).values
        maximum_magnitude = torch.where(
            active,
            torch.maximum(maximum_magnitude, node_maximum),
            maximum_magnitude,
        )
        minimum_magnitude = torch.where(
            active,
            torch.minimum(minimum_magnitude, node_minimum),
            minimum_magnitude,
        )

        absolute_divisor = torch.abs(top).to(torch.float64)
        relative_divisor = absolute_divisor / torch.maximum(
            torch.abs(left).to(torch.float64),
            torch.ones_like(absolute_divisor),
        )
        node_minimum_divisor = torch.min(absolute_divisor, dim=1).values
        node_minimum_relative = torch.min(relative_divisor, dim=1).values
        minimum_divisor = torch.where(
            active & is_div,
            torch.minimum(minimum_divisor, node_minimum_divisor),
            minimum_divisor,
        )
        minimum_relative_divisor = torch.where(
            active & is_div,
            torch.minimum(
                minimum_relative_divisor,
                node_minimum_relative,
            ),
            minimum_relative_divisor,
        )
        node_minimum_log = torch.min(top.to(torch.float64), dim=1).values
        minimum_log_argument = torch.where(
            active & is_log,
            torch.minimum(minimum_log_argument, node_minimum_log),
            minimum_log_argument,
        )
        node_maximum_exp = torch.max(top.to(torch.float64), dim=1).values
        maximum_exp_argument = torch.where(
            active & is_exp,
            torch.maximum(maximum_exp_argument, node_maximum_exp),
            maximum_exp_argument,
        )

        destination = torch.where(
            is_leaf,
            stack_pointer,
            torch.where(is_unary, stack_pointer - 1, stack_pointer - 2),
        )
        safe_destination = torch.clamp(destination, 0, batch.max_stack - 1)
        active_programs = program_indices[active]
        stack_values[
            active_programs,
            safe_destination[active],
        ] = value[active]
        pointer_delta = torch.where(
            is_leaf,
            torch.ones_like(stack_pointer),
            torch.where(is_unary, torch.zeros_like(stack_pointer), -1),
        )
        stack_pointer = torch.where(
            active,
            stack_pointer + pointer_delta,
            stack_pointer,
        )

    dynamic_range = torch.where(
        torch.isfinite(minimum_magnitude),
        maximum_magnitude / torch.clamp(minimum_magnitude, min=float(signal_floor)),
        torch.ones_like(maximum_magnitude),
    )
    return _BatchValueTrace(
        dynamic_range=dynamic_range,
        minimum_absolute_divisor=minimum_divisor,
        minimum_relative_divisor=minimum_relative_divisor,
        minimum_log_argument=minimum_log_argument,
        maximum_exp_argument=maximum_exp_argument,
        value_cancellation_ratio=value_cancellation_ratio,
        domain_valid=domain_valid,
        finite=finite,
    )


def _evaluate_trace(
    ir: NativeExpressionIR,
    X: torch.Tensor,
    parameters: torch.Tensor,
    *,
    signal_floor: float,
) -> _Trace:
    """Replay one topological IR and retain deterministic safety evidence."""

    samples = int(X.shape[0])
    parameter_slots = int(parameters.shape[0])
    values: list[torch.Tensor] = []
    derivatives: list[torch.Tensor] = []
    derivative_bounds: list[torch.Tensor] = []
    observed_magnitudes: list[torch.Tensor] = []
    divisors: list[torch.Tensor] = []
    relative_divisors: list[torch.Tensor] = []
    log_arguments: list[torch.Tensor] = []
    exp_arguments: list[torch.Tensor] = []
    domain_valid = True

    zero_derivative = torch.zeros(
        (samples, parameter_slots),
        dtype=X.dtype,
        device=X.device,
    )
    parameter_indices = torch.arange(parameter_slots, device=X.device)

    for node in ir.nodes:
        if node.opcode == Opcode.VARIABLE:
            value = X[:, node.index]
            derivative = zero_derivative
            derivative_bound = zero_derivative
        elif node.opcode == Opcode.PARAMETER:
            value = parameters[node.index].expand(samples)
            derivative = (
                parameter_indices.eq(node.index)
                .to(dtype=X.dtype)
                .expand(samples, parameter_slots)
            )
            derivative_bound = derivative
        elif node.opcode == Opcode.CONSTANT:
            value = torch.full(
                (samples,),
                float(node.value),
                dtype=X.dtype,
                device=X.device,
            )
            derivative = zero_derivative
            derivative_bound = zero_derivative
        elif node.opcode in UNARY_OPS:
            operand = values[node.lhs]
            operand_derivative = derivatives[node.lhs]
            operand_bound = derivative_bounds[node.lhs]
            if node.opcode == Opcode.NEG:
                value = -operand
                derivative = -operand_derivative
                derivative_bound = operand_bound
            elif node.opcode == Opcode.SQUARE:
                value = operand * operand
                factor = 2.0 * operand
                derivative = factor[:, None] * operand_derivative
                derivative_bound = torch.abs(factor)[:, None] * operand_bound
            elif node.opcode == Opcode.EXP:
                exp_arguments.append(operand)
                value = torch.exp(operand)
                derivative = value[:, None] * operand_derivative
                derivative_bound = torch.abs(value)[:, None] * operand_bound
            elif node.opcode == Opcode.LOG:
                log_arguments.append(operand)
                positive = operand > 0
                domain_valid = domain_valid and bool(torch.all(positive).detach().cpu())
                safe_operand = torch.where(positive, operand, torch.ones_like(operand))
                value = torch.log(safe_operand)
                derivative = operand_derivative / safe_operand[:, None]
                derivative_bound = operand_bound / torch.abs(safe_operand)[:, None]
            elif node.opcode == Opcode.SIN:
                value = torch.sin(operand)
                factor = torch.cos(operand)
                derivative = factor[:, None] * operand_derivative
                derivative_bound = torch.abs(factor)[:, None] * operand_bound
            else:
                value = torch.cos(operand)
                factor = -torch.sin(operand)
                derivative = factor[:, None] * operand_derivative
                derivative_bound = torch.abs(factor)[:, None] * operand_bound
        elif node.opcode in BINARY_OPS:
            left = values[node.lhs]
            right = values[node.rhs]
            left_derivative = derivatives[node.lhs]
            right_derivative = derivatives[node.rhs]
            left_bound = derivative_bounds[node.lhs]
            right_bound = derivative_bounds[node.rhs]
            if node.opcode == Opcode.ADD:
                value = left + right
                derivative = left_derivative + right_derivative
                derivative_bound = left_bound + right_bound
            elif node.opcode == Opcode.SUB:
                value = left - right
                derivative = left_derivative - right_derivative
                derivative_bound = left_bound + right_bound
            elif node.opcode == Opcode.MUL:
                value = left * right
                derivative = (
                    right[:, None] * left_derivative + left[:, None] * right_derivative
                )
                derivative_bound = (
                    torch.abs(right)[:, None] * left_bound
                    + torch.abs(left)[:, None] * right_bound
                )
            else:
                absolute_right = torch.abs(right)
                divisors.append(absolute_right)
                relative_divisors.append(
                    absolute_right
                    / torch.maximum(torch.abs(left), torch.ones_like(left))
                )
                nonzero = right != 0
                domain_valid = domain_valid and bool(torch.all(nonzero).detach().cpu())
                safe_right = torch.where(nonzero, right, torch.ones_like(right))
                value = left / safe_right
                denominator = (safe_right * safe_right)[:, None]
                derivative = (
                    safe_right[:, None] * left_derivative
                    - left[:, None] * right_derivative
                ) / denominator
                derivative_bound = (
                    torch.abs(safe_right)[:, None] * left_bound
                    + torch.abs(left)[:, None] * right_bound
                ) / torch.abs(denominator)
        else:  # pragma: no cover - NativeExpressionIR validates opcodes.
            raise ValueError(f"unsupported opcode {node.opcode}")

        values.append(value)
        derivatives.append(derivative)
        derivative_bounds.append(derivative_bound)
        finite_magnitude = torch.abs(value[torch.isfinite(value)])
        if finite_magnitude.numel():
            observed_magnitudes.append(finite_magnitude)

    if observed_magnitudes:
        all_magnitudes = torch.cat(observed_magnitudes)
        nonzero = all_magnitudes[all_magnitudes > float(signal_floor)]
        if nonzero.numel():
            maximum = _finite_scalar(torch.max(all_magnitudes), float("inf"))
            minimum = _finite_scalar(torch.min(nonzero), float(signal_floor))
            dynamic_range = maximum / max(minimum, float(signal_floor))
        else:
            dynamic_range = 1.0
    else:
        dynamic_range = float("inf")

    def minimum_or_default(items: Sequence[torch.Tensor], default: float) -> float:
        if not items:
            return default
        return _finite_scalar(torch.min(torch.cat(tuple(items))), default)

    def maximum_or_default(items: Sequence[torch.Tensor], default: float) -> float:
        if not items:
            return default
        return _finite_scalar(torch.max(torch.cat(tuple(items))), default)

    root = values[ir.root]
    jacobian = derivatives[ir.root]
    derivative_bound = derivative_bounds[ir.root]
    finite = bool(
        torch.all(torch.isfinite(root))
        and torch.all(torch.isfinite(jacobian))
        and torch.all(torch.isfinite(derivative_bound))
    )
    return _Trace(
        root=root,
        jacobian=jacobian,
        derivative_bound=derivative_bound,
        dynamic_range=dynamic_range,
        minimum_absolute_divisor=minimum_or_default(divisors, float("inf")),
        minimum_relative_divisor=minimum_or_default(relative_divisors, float("inf")),
        minimum_log_argument=minimum_or_default(log_arguments, float("inf")),
        maximum_exp_argument=maximum_or_default(exp_arguments, float("-inf")),
        domain_valid=domain_valid,
        finite=finite,
    )


def _normal_diagnostics(
    normal: torch.Tensor,
    active_mask: torch.Tensor,
    rank_tolerance: float,
) -> tuple[float, int, int, float, float]:
    active_indices = torch.nonzero(active_mask, as_tuple=False).reshape(-1)
    active_parameters = int(active_indices.numel())
    if active_parameters == 0:
        return 1.0, 0, 0, 0.0, 0.0
    active = normal.index_select(0, active_indices).index_select(1, active_indices)
    active = active.detach().to(device="cpu", dtype=torch.float64)
    symmetric = 0.5 * (active + active.transpose(0, 1))
    if not bool(torch.all(torch.isfinite(symmetric))):
        return float("inf"), -1, active_parameters, float("-inf"), float("inf")
    try:
        eigenvalues = torch.linalg.eigvalsh(symmetric)
    except RuntimeError:
        return float("inf"), -1, active_parameters, float("-inf"), float("inf")
    absolute_eigenvalues = torch.abs(eigenvalues)
    maximum = float(torch.max(absolute_eigenvalues))
    minimum_eigenvalue = float(torch.min(eigenvalues))
    if maximum == 0:
        return float("inf"), 0, active_parameters, minimum_eigenvalue, 0.0
    threshold = max(maximum * float(rank_tolerance), torch.finfo(torch.float64).eps)
    effective_rank = int(torch.sum(absolute_eigenvalues > threshold))
    minimum = float(torch.min(absolute_eigenvalues))
    condition = maximum / minimum if minimum > 0 else float("inf")
    return (
        condition,
        effective_rank,
        active_parameters,
        minimum_eigenvalue,
        maximum,
    )


def _cancellation_ratio(
    trace: _Trace,
    active_mask: torch.Tensor,
    signal_floor: float,
) -> float:
    if not bool(torch.any(active_mask)):
        return 1.0
    derivative = torch.abs(trace.jacobian[:, active_mask])
    bound = trace.derivative_bound[:, active_mask]
    relevant = bound > float(signal_floor)
    if not bool(torch.any(relevant)):
        return 1.0
    dtype_epsilon = torch.finfo(trace.jacobian.dtype).eps
    denominator = torch.maximum(
        derivative,
        torch.clamp(bound, min=1.0) * dtype_epsilon,
    )
    ratio = torch.where(relevant, bound / denominator, torch.ones_like(bound))
    return _finite_scalar(torch.max(ratio), float("inf"))


def _could_cancel_derivatives(ir: NativeExpressionIR) -> bool:
    """Return whether an expanded root path uses any parameter more than once.

    ``NativeExpressionIR`` is a DAG, so counting parameter nodes misses shared
    subexpressions reached through multiple parent paths.  Propagate saturated
    root-reference multiplicities in reverse topological order instead.  The
    saturation at two preserves the boolean result while keeping traversal
    linear even for exponentially expanding DAGs.
    """

    reference_multiplicity = [0] * len(ir.nodes)
    reference_multiplicity[ir.root] = 1
    occurrences: Counter[int] = Counter()
    for node_index in range(ir.root, -1, -1):
        multiplicity = reference_multiplicity[node_index]
        if multiplicity == 0:
            continue
        node = ir.nodes[node_index]
        if node.opcode == Opcode.PARAMETER:
            occurrences[node.index] = min(
                2,
                occurrences[node.index] + multiplicity,
            )
            if occurrences[node.index] > 1:
                return True
        elif node.opcode in UNARY_OPS:
            reference_multiplicity[node.lhs] = min(
                2,
                reference_multiplicity[node.lhs] + multiplicity,
            )
        elif node.opcode in BINARY_OPS:
            reference_multiplicity[node.lhs] = min(
                2,
                reference_multiplicity[node.lhs] + multiplicity,
            )
            reference_multiplicity[node.rhs] = min(
                2,
                reference_multiplicity[node.rhs] + multiplicity,
            )
    return False


def _perturbation_sensitivity(
    normal_matrix: torch.Tensor,
    parameters: torch.Tensor,
    active_mask: torch.Tensor,
    loss: torch.Tensor,
    target_rms: float,
    policy: SafetyPolicy,
) -> float:
    """Predict RMS response to the predeclared small parameter perturbation."""

    if not bool(torch.any(active_mask)) or not bool(torch.isfinite(loss)):
        return 1.0
    indices = torch.arange(parameters.numel(), device=parameters.device)
    signs = torch.where(
        indices.remainder(2).eq(0),
        torch.ones_like(parameters),
        -torch.ones_like(parameters),
    )
    scale = torch.maximum(torch.abs(parameters), torch.ones_like(parameters))
    delta = (
        float(policy.perturbation_relative_step)
        * scale
        * signs
        * active_mask.to(parameters.dtype)
    )
    quadratic = torch.dot(delta, normal_matrix @ delta)
    if not bool(torch.isfinite(quadratic)):
        return float("inf")
    predicted_rms_change = torch.sqrt(torch.clamp(quadratic, min=0.0))
    residual_rms = torch.sqrt(torch.clamp(2.0 * loss, min=0.0))
    output_scale = max(1.0, float(target_rms) + float(residual_rms))
    return float(predicted_rms_change) / (
        float(policy.perturbation_relative_step) * output_scale
    )


class InstabilityDetector:
    """Classify every FP32 candidate using one immutable safety policy."""

    def __init__(self, policy: SafetyPolicy | None = None) -> None:
        self.policy = SafetyPolicy() if policy is None else policy

    def detect(
        self,
        batch: ProgramBatch,
        X: torch.Tensor,
        target: torch.Tensor,
        parameters: torch.Tensor,
        losses: torch.Tensor,
        gradient: torch.Tensor,
        normal_matrix: torch.Tensor,
        diagnostics: ScoreDiagnostics,
    ) -> DetectionResult:
        """Return deterministic, population-independent safety decisions."""

        if X.dtype != torch.float32:
            raise TypeError("instability detection expects FP32 inputs")
        if target.dtype != torch.float32 or parameters.dtype != torch.float32:
            raise TypeError("target and parameters must use torch.float32")
        if X.ndim != 2 or int(X.shape[1]) != batch.variable_count:
            raise ValueError(
                f"X must be [samples, {batch.variable_count}], got {tuple(X.shape)}"
            )
        if X.device != target.device or X.device != parameters.device:
            raise ValueError("X, target, and parameters must share a device")
        expected = (batch.programs, batch.parameter_slots)
        if tuple(parameters.shape) != expected or tuple(gradient.shape) != expected:
            raise ValueError("parameters and gradient must match ProgramBatch shape")
        if tuple(normal_matrix.shape) != (*expected, batch.parameter_slots):
            raise ValueError("normal_matrix must be [programs, slots, slots]")
        if tuple(losses.shape) != (batch.programs,):
            raise ValueError("losses must be [programs]")
        if target.ndim != 1 or int(target.shape[0]) != int(X.shape[0]):
            raise ValueError("target must be [samples]")
        diagnostic_shape = (batch.programs,)
        diagnostic_tensors = (
            diagnostics.invalid_fraction,
            diagnostics.domain_violation_fraction,
            diagnostics.overflow_fraction,
        )
        if any(
            tuple(tensor.shape) != diagnostic_shape for tensor in diagnostic_tensors
        ):
            raise ValueError("diagnostic fractions must be [programs]")
        statistic_tensors = (
            losses,
            gradient,
            normal_matrix,
            *diagnostic_tensors,
        )
        if any(tensor.dtype != torch.float32 for tensor in statistic_tensors):
            raise TypeError("FP32 statistics and diagnostics must use torch.float32")
        if any(tensor.device != X.device for tensor in statistic_tensors):
            raise ValueError(
                "FP32 statistics, diagnostics, and inputs must share a device"
            )

        audit_X = X.detach().to(device="cpu")
        audit_target = target.detach().to(device="cpu")
        audit_parameters = parameters.detach().to(device="cpu")
        audit_losses = losses.detach().to(device="cpu")
        audit_gradient = gradient.detach().to(device="cpu")
        audit_normal = normal_matrix.detach().to(device="cpu")
        audit_diagnostics = ScoreDiagnostics(
            diagnostics.invalid_fraction.detach().to(device="cpu"),
            diagnostics.domain_violation_fraction.detach().to(device="cpu"),
            diagnostics.overflow_fraction.detach().to(device="cpu"),
        )
        audit_batch = dataclasses.replace(
            batch,
            opcodes=batch.opcodes.detach().to(device="cpu"),
            operands=batch.operands.detach().to(device="cpu"),
            constants=batch.constants.detach().to(device="cpu"),
            lengths=batch.lengths.detach().to(device="cpu"),
            parameters=audit_parameters,
            active_parameter_mask=batch.active_parameter_mask.detach().to(device="cpu"),
            complexities=batch.complexities.detach().to(device="cpu"),
        )
        value_trace = _evaluate_batch_values(
            audit_batch,
            audit_X,
            audit_parameters,
            signal_floor=self.policy.signal_floor,
        )
        common_inputs_finite = bool(
            torch.all(torch.isfinite(audit_X))
            and torch.all(torch.isfinite(audit_target))
        )
        target_rms = (
            float(torch.sqrt(torch.mean(audit_target.to(torch.float64) ** 2)))
            if common_inputs_finite
            else float("inf")
        )
        assessments: list[CandidateAssessment] = []
        for index, ir in enumerate(audit_batch.irs):
            params = audit_parameters[index]
            active_mask = audit_batch.active_parameter_mask[index]
            (
                condition,
                effective_rank,
                active_parameters,
                minimum_normal_eigenvalue,
                normal_spectral_radius,
            ) = _normal_diagnostics(
                audit_normal[index],
                active_mask,
                self.policy.rank_relative_tolerance,
            )
            candidate_statistics_finite = bool(
                torch.isfinite(audit_losses[index])
                and torch.all(torch.isfinite(audit_gradient[index]))
                and torch.all(torch.isfinite(audit_normal[index]))
                and torch.isfinite(audit_diagnostics.invalid_fraction[index])
                and torch.isfinite(audit_diagnostics.domain_violation_fraction[index])
                and torch.isfinite(audit_diagnostics.overflow_fraction[index])
            )
            if candidate_statistics_finite and _could_cancel_derivatives(ir):
                derivative_trace = _evaluate_trace(
                    ir,
                    audit_X,
                    params,
                    signal_floor=self.policy.signal_floor,
                )
                cancellation = _cancellation_ratio(
                    derivative_trace,
                    active_mask,
                    self.policy.signal_floor,
                )
            else:
                cancellation = 1.0
            sensitivity = _perturbation_sensitivity(
                audit_normal[index],
                params,
                active_mask,
                audit_losses[index],
                target_rms,
                self.policy,
            )
            input_finite = common_inputs_finite and bool(
                torch.all(torch.isfinite(params))
            )
            invalid_fraction = float(audit_diagnostics.invalid_fraction[index])
            domain_fraction = float(audit_diagnostics.domain_violation_fraction[index])
            overflow_fraction = float(audit_diagnostics.overflow_fraction[index])
            metrics = CandidateMetrics(
                dynamic_range=float(value_trace.dynamic_range[index]),
                minimum_absolute_divisor=float(
                    value_trace.minimum_absolute_divisor[index]
                ),
                minimum_relative_divisor=float(
                    value_trace.minimum_relative_divisor[index]
                ),
                minimum_log_argument=float(value_trace.minimum_log_argument[index]),
                maximum_exp_argument=float(value_trace.maximum_exp_argument[index]),
                normal_condition_number=condition,
                minimum_normal_eigenvalue=minimum_normal_eigenvalue,
                normal_spectral_radius=normal_spectral_radius,
                effective_rank=effective_rank,
                active_parameters=active_parameters,
                value_cancellation_ratio=float(
                    value_trace.value_cancellation_ratio[index]
                ),
                derivative_cancellation_ratio=cancellation,
                perturbation_sensitivity=sensitivity,
                invalid_fraction=invalid_fraction,
                domain_violation_fraction=domain_fraction,
                overflow_fraction=overflow_fraction,
                input_finite=input_finite,
                statistics_finite=candidate_statistics_finite,
                trace_domain_valid=bool(value_trace.domain_valid[index]),
                trace_finite=bool(value_trace.finite[index]),
            )
            assessments.append(self._classify(metrics))
        return DetectionResult(tuple(assessments))

    def _classify(self, metrics: CandidateMetrics) -> CandidateAssessment:
        hard: list[SafetyReason] = []
        promote: list[SafetyReason] = []
        if not metrics.input_finite:
            hard.append(SafetyReason.NONFINITE_INPUT)
        if metrics.domain_violation_fraction > 0 or not metrics.trace_domain_valid:
            hard.append(SafetyReason.DOMAIN_VIOLATION)
        if metrics.overflow_fraction > 0 or not metrics.trace_finite:
            hard.append(SafetyReason.OVERFLOW)
        if metrics.invalid_fraction > 0 or not metrics.statistics_finite:
            hard.append(SafetyReason.NONFINITE_STATISTICS)

        if metrics.dynamic_range > self.policy.dynamic_range_limit:
            promote.append(SafetyReason.EXTREME_DYNAMIC_RANGE)
        if (
            metrics.minimum_absolute_divisor < self.policy.minimum_absolute_divisor
            or metrics.minimum_relative_divisor < self.policy.minimum_relative_divisor
        ):
            promote.append(SafetyReason.SMALL_DIVISOR)
        if 0 < metrics.minimum_log_argument < self.policy.minimum_log_argument:
            promote.append(SafetyReason.DANGEROUS_LOG_ARGUMENT)
        if metrics.maximum_exp_argument > self.policy.maximum_fp32_exp_argument:
            promote.append(SafetyReason.EXPONENTIAL_OVERFLOW_RISK)
        if metrics.normal_condition_number > self.policy.normal_condition_limit:
            promote.append(SafetyReason.ILL_CONDITIONED_NORMAL_MATRIX)
        if (
            metrics.effective_rank >= 0
            and metrics.effective_rank < metrics.active_parameters
        ):
            promote.append(SafetyReason.RANK_DEFICIENT_NORMAL_MATRIX)
        psd_scale = max(metrics.normal_spectral_radius, self.policy.signal_floor)
        if (
            metrics.minimum_normal_eigenvalue
            < -self.policy.normal_psd_relative_tolerance * psd_scale
        ):
            promote.append(SafetyReason.NON_PSD_NORMAL_MATRIX)
        if metrics.value_cancellation_ratio > self.policy.value_cancellation_limit:
            promote.append(SafetyReason.LARGE_VALUE_CANCELLATION)
        if (
            metrics.derivative_cancellation_ratio
            > self.policy.derivative_cancellation_limit
        ):
            promote.append(SafetyReason.LARGE_DERIVATIVE_CANCELLATION)
        if (
            metrics.perturbation_sensitivity
            > self.policy.perturbation_sensitivity_limit
        ):
            promote.append(SafetyReason.PARAMETER_PERTURBATION_SENSITIVITY)

        reasons = tuple(dict.fromkeys((*hard, *promote)))
        if hard:
            decision = SafetyDecision.REJECT_WITH_REASON
        elif promote:
            decision = SafetyDecision.PROMOTE_TO_FP64
        else:
            decision = SafetyDecision.SAFE_FP32
        return CandidateAssessment(decision, reasons, metrics)


def detect_instability(
    batch: ProgramBatch,
    X: torch.Tensor,
    target: torch.Tensor,
    parameters: torch.Tensor,
    losses: torch.Tensor,
    gradient: torch.Tensor,
    normal_matrix: torch.Tensor,
    diagnostics: ScoreDiagnostics,
    *,
    policy: SafetyPolicy | None = None,
) -> DetectionResult:
    """Functional wrapper around :class:`InstabilityDetector`."""

    return InstabilityDetector(policy).detect(
        batch,
        X,
        target,
        parameters,
        losses,
        gradient,
        normal_matrix,
        diagnostics,
    )
