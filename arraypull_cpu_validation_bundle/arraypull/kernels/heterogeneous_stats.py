"""Fused sufficient statistics for heterogeneous postfix programs."""

from __future__ import annotations

import torch

from arraypull.expression.mixed_ir import PackedOpcode, ProgramBatch
from arraypull.runtime.diagnostics import ScoreDiagnostics
from arraypull.runtime.formula import FormulaProgram

try:  # pragma: no cover - exercised only in CUDA environments.
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - CPU-only environments.
    triton = None
    tl = None


MAX_PARAMETER_SLOTS = 4
MAX_PROGRAM_NODES = 24
MAX_STACK_DEPTH = 8
DEFAULT_BLOCK_N = 64


if triton is not None:
    OP_VARIABLE = tl.constexpr(1)
    OP_PARAMETER = tl.constexpr(2)
    OP_CONSTANT = tl.constexpr(3)
    OP_ADD = tl.constexpr(4)
    OP_SUB = tl.constexpr(5)
    OP_MUL = tl.constexpr(6)
    OP_DIV = tl.constexpr(7)
    OP_NEG = tl.constexpr(8)
    OP_SQUARE = tl.constexpr(9)
    OP_EXP = tl.constexpr(10)
    OP_LOG = tl.constexpr(11)
    OP_SIN = tl.constexpr(12)
    OP_COS = tl.constexpr(13)

    @triton.jit
    def _finite(value, max_abs: tl.constexpr):
        return (value == value) & (tl.abs(value) < max_abs)


    @triton.jit
    def _instruction_derivative(
        parameter: tl.constexpr,
        opcode,
        operand,
        result_valid,
        top_value,
        left_value,
        safe_top_log,
        safe_top_div,
        top_derivative,
        left_derivative,
    ):
        is_parameter = opcode == OP_PARAMETER
        is_leaf = (
            (opcode == OP_VARIABLE)
            | is_parameter
            | (opcode == OP_CONSTANT)
        )
        is_unary = (
            (opcode == OP_NEG)
            | (opcode == OP_SQUARE)
            | (opcode == OP_EXP)
            | (opcode == OP_LOG)
            | (opcode == OP_SIN)
            | (opcode == OP_COS)
        )
        parameter_leaf = tl.where(
            is_parameter & (operand == parameter),
            1.0,
            0.0,
        )
        unary_derivative = tl.where(
            opcode == OP_NEG,
            -top_derivative,
            tl.where(
                opcode == OP_SQUARE,
                2.0 * top_value * top_derivative,
                tl.where(
                    opcode == OP_EXP,
                    tl.exp(top_value) * top_derivative,
                    tl.where(
                        opcode == OP_LOG,
                        top_derivative / safe_top_log,
                        tl.where(
                            opcode == OP_SIN,
                            tl.cos(top_value) * top_derivative,
                            -tl.sin(top_value) * top_derivative,
                        ),
                    ),
                ),
            ),
        )
        binary_derivative = tl.where(
            opcode == OP_ADD,
            left_derivative + top_derivative,
            tl.where(
                opcode == OP_SUB,
                left_derivative - top_derivative,
                tl.where(
                    opcode == OP_MUL,
                    top_value * left_derivative + left_value * top_derivative,
                    (
                        safe_top_div * left_derivative
                        - left_value * top_derivative
                    )
                    / (safe_top_div * safe_top_div),
                ),
            ),
        )
        return tl.where(
            result_valid,
            tl.where(
                is_leaf,
                parameter_leaf,
                tl.where(is_unary, unary_derivative, binary_derivative),
            ),
            0.0,
        )


    @triton.jit
    def _heterogeneous_partials_kernel(
        X,
        target,
        opcodes,
        operands,
        constants,
        lengths,
        parameters,
        partial_loss,
        partial_grad,
        partial_normal,
        partial_invalid,
        partial_domain,
        partial_overflow,
        samples: tl.constexpr,
        variables: tl.constexpr,
        parameter_slots: tl.constexpr,
        max_nodes: tl.constexpr,
        max_stack: tl.constexpr,
        tiles: tl.constexpr,
        x_stride0: tl.constexpr,
        x_stride1: tl.constexpr,
        opcode_stride0: tl.constexpr,
        opcode_stride1: tl.constexpr,
        operand_stride0: tl.constexpr,
        operand_stride1: tl.constexpr,
        constant_stride0: tl.constexpr,
        constant_stride1: tl.constexpr,
        parameter_stride0: tl.constexpr,
        parameter_stride1: tl.constexpr,
        max_abs: tl.constexpr,
        block_n: tl.constexpr,
    ):
        program_id = tl.program_id(0)
        tile_id = tl.program_id(1)
        offsets = tile_id * block_n + tl.arange(0, block_n)
        sample_mask = offsets < samples
        zero = offsets * 0.0
        false_vector = offsets < 0

        stack_values = [zero for _ in [0, 1, 2, 3, 4, 5, 6, 7]]
        stack_valid = [
            false_vector for _ in [0, 1, 2, 3, 4, 5, 6, 7]
        ]
        stack_domain = [
            false_vector for _ in [0, 1, 2, 3, 4, 5, 6, 7]
        ]
        stack_overflow = [
            false_vector for _ in [0, 1, 2, 3, 4, 5, 6, 7]
        ]
        stack_derivatives = [
            [zero for _ in [0, 1, 2, 3]]
            for _ in [0, 1, 2, 3, 4, 5, 6, 7]
        ]
        stack_pointer = 0
        metadata_valid = True
        length = tl.load(lengths + program_id)

        for instruction in tl.static_range(0, max_nodes):
            active = instruction < length
            opcode = tl.load(
                opcodes + program_id * opcode_stride0 + instruction * opcode_stride1
            )
            operand = tl.load(
                operands + program_id * operand_stride0 + instruction * operand_stride1
            )
            constant = tl.load(
                constants + program_id * constant_stride0 + instruction * constant_stride1
            )

            top_value = zero
            left_value = zero
            top_valid = false_vector
            left_valid = false_vector
            top_domain = false_vector
            left_domain = false_vector
            top_overflow = false_vector
            left_overflow = false_vector
            top_derivatives = [zero for _ in [0, 1, 2, 3]]
            left_derivatives = [zero for _ in [0, 1, 2, 3]]
            for stack_index in tl.static_range(0, max_stack):
                is_top = stack_pointer - 1 == stack_index
                is_left = stack_pointer - 2 == stack_index
                top_value = tl.where(is_top, stack_values[stack_index], top_value)
                left_value = tl.where(is_left, stack_values[stack_index], left_value)
                top_valid = tl.where(is_top, stack_valid[stack_index], top_valid)
                left_valid = tl.where(is_left, stack_valid[stack_index], left_valid)
                top_domain = tl.where(is_top, stack_domain[stack_index], top_domain)
                left_domain = tl.where(is_left, stack_domain[stack_index], left_domain)
                top_overflow = tl.where(is_top, stack_overflow[stack_index], top_overflow)
                left_overflow = tl.where(is_left, stack_overflow[stack_index], left_overflow)
                top_derivatives = [
                    tl.where(
                        is_top,
                        stack_derivatives[stack_index][parameter],
                        top_derivatives[parameter],
                    )
                    for parameter in [0, 1, 2, 3]
                ]
                left_derivatives = [
                    tl.where(
                        is_left,
                        stack_derivatives[stack_index][parameter],
                        left_derivatives[parameter],
                    )
                    for parameter in [0, 1, 2, 3]
                ]

            is_variable = opcode == OP_VARIABLE
            is_parameter = opcode == OP_PARAMETER
            is_constant = opcode == OP_CONSTANT
            is_add = opcode == OP_ADD
            is_sub = opcode == OP_SUB
            is_mul = opcode == OP_MUL
            is_div = opcode == OP_DIV
            is_neg = opcode == OP_NEG
            is_square = opcode == OP_SQUARE
            is_exp = opcode == OP_EXP
            is_log = opcode == OP_LOG
            is_sin = opcode == OP_SIN
            is_cos = opcode == OP_COS
            is_leaf = is_variable | is_parameter | is_constant
            is_unary = is_neg | is_square | is_exp | is_log | is_sin | is_cos
            is_binary = is_add | is_sub | is_mul | is_div
            recognized = is_leaf | is_unary | is_binary

            variable_ok = (operand >= 0) & (operand < variables)
            parameter_ok = (operand >= 0) & (operand < parameter_slots)
            variable_value = tl.load(
                X + offsets * x_stride0 + operand * x_stride1,
                mask=sample_mask & active & is_variable & variable_ok,
                other=0.0,
            )
            parameter_value = tl.load(
                parameters
                + program_id * parameter_stride0
                + operand * parameter_stride1,
                mask=active & is_parameter & parameter_ok,
                other=0.0,
            )
            leaf_value = tl.where(
                is_variable,
                variable_value,
                tl.where(is_parameter, zero + parameter_value, zero + constant),
            )

            safe_top_log = tl.where(top_value > 0.0, top_value, 1.0)
            safe_top_div = tl.where(top_value != 0.0, top_value, 1.0)
            unary_value = tl.where(
                is_neg,
                -top_value,
                tl.where(
                    is_square,
                    top_value * top_value,
                    tl.where(
                        is_exp,
                        tl.exp(top_value),
                        tl.where(
                            is_log,
                            tl.log(safe_top_log),
                            tl.where(is_sin, tl.sin(top_value), tl.cos(top_value)),
                        ),
                    ),
                ),
            )
            binary_value = tl.where(
                is_add,
                left_value + top_value,
                tl.where(
                    is_sub,
                    left_value - top_value,
                    tl.where(
                        is_mul,
                        left_value * top_value,
                        left_value / safe_top_div,
                    ),
                ),
            )
            result_value = tl.where(
                is_leaf,
                leaf_value,
                tl.where(is_unary, unary_value, binary_value),
            )

            leaf_operand_ok = (
                (is_variable & variable_ok)
                | (is_parameter & parameter_ok)
                | is_constant
            )
            stack_ok = tl.where(
                is_leaf,
                stack_pointer < max_stack,
                tl.where(is_unary, stack_pointer >= 1, stack_pointer >= 2),
            )
            input_valid = tl.where(
                is_leaf,
                sample_mask & leaf_operand_ok,
                tl.where(is_unary, top_valid, left_valid & top_valid),
            )
            inherited_domain = tl.where(
                is_leaf,
                false_vector,
                tl.where(is_unary, top_domain, left_domain | top_domain),
            )
            current_domain = (is_log & (top_value <= 0.0)) | (
                is_div & (top_value == 0.0)
            )
            result_domain = inherited_domain | (input_valid & current_domain)
            inherited_overflow = tl.where(
                is_leaf,
                false_vector,
                tl.where(is_unary, top_overflow, left_overflow | top_overflow),
            )
            finite_result = _finite(result_value, max_abs)
            result_overflow = inherited_overflow | (input_valid & (~finite_result))
            result_valid = (
                input_valid
                & recognized
                & stack_ok
                & (~result_domain)
                & finite_result
            )
            result_value = tl.where(result_valid, result_value, 0.0)

            result_derivatives = [
                _instruction_derivative(
                    parameter,
                    opcode,
                    operand,
                    result_valid,
                    top_value,
                    left_value,
                    safe_top_log,
                    safe_top_div,
                    top_derivatives[parameter],
                    left_derivatives[parameter],
                )
                for parameter in [0, 1, 2, 3]
            ]
            derivatives_finite = (
                _finite(result_derivatives[0], max_abs)
                & _finite(result_derivatives[1], max_abs)
                & _finite(result_derivatives[2], max_abs)
                & _finite(result_derivatives[3], max_abs)
            )
            result_overflow = result_overflow | (
                result_valid & (~derivatives_finite)
            )
            result_valid = result_valid & derivatives_finite
            result_value = tl.where(result_valid, result_value, 0.0)
            result_derivatives = [
                tl.where(result_valid, derivative, 0.0)
                for derivative in result_derivatives
            ]

            destination = tl.where(
                is_leaf,
                stack_pointer,
                tl.where(is_unary, stack_pointer - 1, stack_pointer - 2),
            )
            stack_values = [
                tl.where(
                    active & (destination == stack_index),
                    result_value,
                    stack_values[stack_index],
                )
                for stack_index in [0, 1, 2, 3, 4, 5, 6, 7]
            ]
            stack_valid = [
                tl.where(
                    active & (destination == stack_index),
                    result_valid,
                    stack_valid[stack_index],
                )
                for stack_index in [0, 1, 2, 3, 4, 5, 6, 7]
            ]
            stack_domain = [
                tl.where(
                    active & (destination == stack_index),
                    result_domain,
                    stack_domain[stack_index],
                )
                for stack_index in [0, 1, 2, 3, 4, 5, 6, 7]
            ]
            stack_overflow = [
                tl.where(
                    active & (destination == stack_index),
                    result_overflow,
                    stack_overflow[stack_index],
                )
                for stack_index in [0, 1, 2, 3, 4, 5, 6, 7]
            ]
            stack_derivatives = [
                [
                    tl.where(
                        active & (destination == stack_index),
                        result_derivatives[parameter],
                        stack_derivatives[stack_index][parameter],
                    )
                    for parameter in [0, 1, 2, 3]
                ]
                for stack_index in [0, 1, 2, 3, 4, 5, 6, 7]
            ]
            stack_pointer = tl.where(
                active,
                tl.where(
                    is_leaf,
                    stack_pointer + 1,
                    tl.where(is_unary, stack_pointer, stack_pointer - 1),
                ),
                stack_pointer,
            )
            metadata_valid = metadata_valid & tl.where(
                active,
                recognized & stack_ok & ((~is_leaf) | leaf_operand_ok),
                True,
            )

        root_value = stack_values[0]
        root_valid = stack_valid[0] & metadata_valid & (stack_pointer == 1)
        root_domain = stack_domain[0]
        root_overflow = stack_overflow[0]
        target_value = tl.load(target + offsets, mask=sample_mask, other=0.0)
        target_valid = sample_mask & _finite(target_value, max_abs)
        row_valid = root_valid & target_valid
        residual = root_value - target_value
        partial_offset = program_id * tiles + tile_id
        tl.store(
            partial_loss + partial_offset,
            tl.sum(
                tl.where(row_valid, 0.5 * residual * residual, 0.0),
                axis=0,
            ),
        )
        tl.store(
            partial_invalid + partial_offset,
            tl.sum(tl.where(sample_mask & (~row_valid), 1, 0), axis=0),
        )
        tl.store(
            partial_domain + partial_offset,
            tl.sum(tl.where(sample_mask & root_domain, 1, 0), axis=0),
        )
        tl.store(
            partial_overflow + partial_offset,
            tl.sum(tl.where(sample_mask & root_overflow, 1, 0), axis=0),
        )
        for row in tl.static_range(0, parameter_slots):
            jacobian_row = tl.where(row_valid, stack_derivatives[0][row], 0.0)
            tl.store(
                partial_grad
                + (program_id * tiles + tile_id) * parameter_slots
                + row,
                tl.sum(jacobian_row * residual, axis=0),
            )
            for column in tl.static_range(0, parameter_slots):
                jacobian_column = tl.where(
                    row_valid, stack_derivatives[0][column], 0.0
                )
                tl.store(
                    partial_normal
                    + (
                        (program_id * tiles + tile_id) * parameter_slots + row
                    )
                    * parameter_slots
                    + column,
                    tl.sum(jacobian_row * jacobian_column, axis=0),
                )


    @triton.jit
    def _heterogeneous_reduce_kernel(
        partial_loss,
        partial_grad,
        partial_normal,
        partial_invalid,
        partial_domain,
        partial_overflow,
        losses,
        gradients,
        normal_matrix,
        invalid_fraction,
        domain_fraction,
        overflow_fraction,
        tiles: tl.constexpr,
        samples: tl.constexpr,
        parameter_slots: tl.constexpr,
        block_t: tl.constexpr,
        max_abs: tl.constexpr,
    ):
        program_id = tl.program_id(0)
        offsets = tl.arange(0, block_t)
        mask = offsets < tiles
        partial_base = program_id * tiles + offsets
        invalid = tl.sum(
            tl.load(partial_invalid + partial_base, mask=mask, other=0), axis=0
        )
        domain = tl.sum(
            tl.load(partial_domain + partial_base, mask=mask, other=0), axis=0
        )
        overflow = tl.sum(
            tl.load(partial_overflow + partial_base, mask=mask, other=0), axis=0
        )
        loss_sum = tl.sum(
            tl.load(partial_loss + partial_base, mask=mask, other=0.0), axis=0
        )
        statistics_finite = _finite(loss_sum, max_abs)
        for row in tl.static_range(0, parameter_slots):
            gradient = tl.sum(
                tl.load(
                    partial_grad
                    + (program_id * tiles + offsets) * parameter_slots
                    + row,
                    mask=mask,
                    other=0.0,
                ),
                axis=0,
            )
            statistics_finite = statistics_finite & _finite(
                gradient, max_abs
            )
            for column in tl.static_range(0, parameter_slots):
                normal = tl.sum(
                    tl.load(
                        partial_normal
                        + (
                            (program_id * tiles + offsets) * parameter_slots
                            + row
                        )
                        * parameter_slots
                        + column,
                        mask=mask,
                        other=0.0,
                    ),
                    axis=0,
                )
                statistics_finite = statistics_finite & _finite(
                    normal, max_abs
                )
        statistics_overflow = ~statistics_finite
        rejected = (invalid > 0) | statistics_overflow
        tl.store(losses + program_id, tl.where(rejected, float("inf"), loss_sum / samples))
        tl.store(
            invalid_fraction + program_id,
            tl.where(statistics_overflow, 1.0, invalid / samples),
        )
        tl.store(domain_fraction + program_id, domain / samples)
        tl.store(
            overflow_fraction + program_id,
            tl.where(statistics_overflow, 1.0, overflow / samples),
        )
        for row in tl.static_range(0, parameter_slots):
            gradient = tl.sum(
                tl.load(
                    partial_grad
                    + (program_id * tiles + offsets) * parameter_slots
                    + row,
                    mask=mask,
                    other=0.0,
                ),
                axis=0,
            )
            tl.store(
                gradients + program_id * parameter_slots + row,
                tl.where(rejected, 0.0, gradient / samples),
            )
            for column in tl.static_range(0, parameter_slots):
                normal = tl.sum(
                    tl.load(
                        partial_normal
                        + (
                            (program_id * tiles + offsets) * parameter_slots
                            + row
                        )
                        * parameter_slots
                        + column,
                        mask=mask,
                        other=0.0,
                    ),
                    axis=0,
                )
                tl.store(
                    normal_matrix
                    + (program_id * parameter_slots + row) * parameter_slots
                    + column,
                    tl.where(rejected, 0.0, normal / samples),
                )


def _validate(
    batch: ProgramBatch,
    X: torch.Tensor,
    target: torch.Tensor,
    parameters: torch.Tensor,
) -> None:
    if X.ndim != 2 or int(X.shape[1]) != batch.variable_count:
        raise ValueError(
            f"X must be [samples, {batch.variable_count}], got {tuple(X.shape)}"
        )
    if target.ndim != 1 or int(target.shape[0]) != int(X.shape[0]):
        raise ValueError("target must be [samples]")
    if tuple(parameters.shape) != tuple(batch.parameters.shape):
        raise ValueError("parameters must match the ProgramBatch parameter shape")
    if X.dtype != torch.float32:
        raise TypeError("the fused heterogeneous kernel currently supports FP32")
    if target.dtype != X.dtype or parameters.dtype != X.dtype:
        raise TypeError("X, target, and parameters must share dtype")
    if X.device != target.device or X.device != parameters.device:
        raise ValueError("X, target, and parameters must share a device")
    if batch.max_nodes > MAX_PROGRAM_NODES:
        raise ValueError(f"max_nodes exceeds the fused limit {MAX_PROGRAM_NODES}")
    if batch.max_stack > MAX_STACK_DEPTH:
        raise ValueError(f"max_stack exceeds the fused limit {MAX_STACK_DEPTH}")
    if batch.parameter_slots > MAX_PARAMETER_SLOTS:
        raise ValueError(
            f"parameter_slots exceeds the fused limit {MAX_PARAMETER_SLOTS}"
        )
    metadata = (
        batch.opcodes,
        batch.operands,
        batch.constants,
        batch.lengths,
    )
    if any(tensor.device != X.device for tensor in metadata):
        raise ValueError("program metadata must be on the same device as X")


def heterogeneous_normal_equations(
    batch: ProgramBatch,
    X: torch.Tensor,
    target: torch.Tensor,
    parameters: torch.Tensor | None = None,
    *,
    block_n: int = DEFAULT_BLOCK_N,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, ScoreDiagnostics]:
    """Compute strict-domain `F`, `J^T r`, and `J^T J` without a root Jacobian."""

    if triton is None:
        raise RuntimeError("Triton is required for fused heterogeneous execution")
    params = batch.parameters if parameters is None else parameters
    _validate(batch, X, target, params)
    if not X.is_cuda:
        raise ValueError("fused heterogeneous execution requires CUDA tensors")
    programs = batch.programs
    samples = int(X.shape[0])
    tiles = triton.cdiv(samples, int(block_n))
    parameter_slots = batch.parameter_slots
    if tiles > 65536:
        raise ValueError("sample count produces too many reduction tiles")

    X = X.contiguous()
    target = target.contiguous()
    opcodes = batch.opcodes.contiguous()
    operands = batch.operands.contiguous()
    constants = batch.constants.contiguous()
    lengths = batch.lengths.contiguous()
    params = params.contiguous()

    partial_loss = torch.empty((programs, tiles), device=X.device, dtype=X.dtype)
    partial_grad = torch.empty(
        (programs, tiles, parameter_slots), device=X.device, dtype=X.dtype
    )
    partial_normal = torch.empty(
        (programs, tiles, parameter_slots, parameter_slots),
        device=X.device,
        dtype=X.dtype,
    )
    partial_invalid = torch.empty(
        (programs, tiles), device=X.device, dtype=torch.int32
    )
    partial_domain = torch.empty_like(partial_invalid)
    partial_overflow = torch.empty_like(partial_invalid)
    losses = torch.empty((programs,), device=X.device, dtype=X.dtype)
    gradients = torch.empty(
        (programs, parameter_slots), device=X.device, dtype=X.dtype
    )
    normal = torch.empty(
        (programs, parameter_slots, parameter_slots),
        device=X.device,
        dtype=X.dtype,
    )
    invalid_fraction = torch.empty_like(losses)
    domain_fraction = torch.empty_like(losses)
    overflow_fraction = torch.empty_like(losses)

    _heterogeneous_partials_kernel[(programs, tiles)](
        X,
        target,
        opcodes,
        operands,
        constants,
        lengths,
        params,
        partial_loss,
        partial_grad,
        partial_normal,
        partial_invalid,
        partial_domain,
        partial_overflow,
        samples,
        batch.variable_count,
        parameter_slots,
        batch.max_nodes,
        batch.max_stack,
        tiles,
        X.stride(0),
        X.stride(1),
        opcodes.stride(0),
        opcodes.stride(1),
        operands.stride(0),
        operands.stride(1),
        constants.stride(0),
        constants.stride(1),
        params.stride(0),
        params.stride(1),
        float(torch.finfo(X.dtype).max),
        int(block_n),
        num_warps=2,
        num_stages=1,
    )
    block_t = triton.next_power_of_2(tiles)
    _heterogeneous_reduce_kernel[(programs,)](
        partial_loss,
        partial_grad,
        partial_normal,
        partial_invalid,
        partial_domain,
        partial_overflow,
        losses,
        gradients,
        normal,
        invalid_fraction,
        domain_fraction,
        overflow_fraction,
        tiles,
        samples,
        parameter_slots,
        block_t,
        float(torch.finfo(X.dtype).max),
        num_warps=1,
        num_stages=1,
    )
    return (
        losses,
        gradients,
        normal,
        ScoreDiagnostics(invalid_fraction, domain_fraction, overflow_fraction),
    )


def _validate_packed_reference(
    batch: ProgramBatch,
    X: torch.Tensor,
    target: torch.Tensor,
    parameters: torch.Tensor,
) -> None:
    if X.ndim != 2 or int(X.shape[1]) != batch.variable_count:
        raise ValueError(
            f"X must be [samples, {batch.variable_count}], got {tuple(X.shape)}"
        )
    if int(X.shape[0]) <= 0:
        raise ValueError("X must contain at least one sample")
    if target.ndim != 1 or int(target.shape[0]) != int(X.shape[0]):
        raise ValueError("target must be [samples]")
    if tuple(parameters.shape) != tuple(batch.parameters.shape):
        raise ValueError("parameters must match the ProgramBatch parameter shape")
    if not X.is_floating_point():
        raise TypeError("X must have a floating-point dtype")
    if target.dtype != X.dtype or parameters.dtype != X.dtype:
        raise TypeError("X, target, and parameters must share dtype")
    if X.device != target.device or X.device != parameters.device:
        raise ValueError("X, target, and parameters must share a device")
    metadata = (
        batch.opcodes,
        batch.operands,
        batch.constants,
        batch.lengths,
    )
    if any(tensor.device != X.device for tensor in metadata):
        raise ValueError("program metadata must be on the same device as X")
    if batch.constants.dtype != X.dtype:
        raise TypeError("program constants and X must share dtype")


def _packed_reference_values(
    batch: ProgramBatch,
    X: torch.Tensor,
    parameters: torch.Tensor,
    *,
    with_gradient: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, ScoreDiagnostics]:
    """Interpret a padded postfix population across all programs and samples."""

    programs = batch.programs
    samples = int(X.shape[0])
    parameter_slots = batch.parameter_slots
    device = X.device
    dtype = X.dtype
    max_abs = float(torch.finfo(dtype).max)

    stack_values = torch.zeros(
        (programs, batch.max_stack, samples),
        device=device,
        dtype=dtype,
    )
    stack_valid = torch.zeros_like(stack_values, dtype=torch.bool)
    stack_domain = torch.zeros_like(stack_values, dtype=torch.bool)
    stack_overflow = torch.zeros_like(stack_values, dtype=torch.bool)
    stack_derivatives = (
        torch.zeros(
            (programs, batch.max_stack, samples, parameter_slots),
            device=device,
            dtype=dtype,
        )
        if with_gradient
        else None
    )
    stack_pointer = torch.zeros(programs, device=device, dtype=torch.long)
    metadata_valid = torch.ones(programs, device=device, dtype=torch.bool)
    program_indices = torch.arange(programs, device=device)
    parameter_indices = torch.arange(parameter_slots, device=device)

    for instruction in range(batch.max_nodes):
        active = instruction < batch.lengths
        opcode = batch.opcodes[:, instruction].to(torch.long)
        operand = batch.operands[:, instruction].to(torch.long)
        constant = batch.constants[:, instruction]

        top_index = torch.clamp(
            stack_pointer - 1,
            min=0,
            max=batch.max_stack - 1,
        )
        left_index = torch.clamp(
            stack_pointer - 2,
            min=0,
            max=batch.max_stack - 1,
        )
        top_value = stack_values[program_indices, top_index]
        left_value = stack_values[program_indices, left_index]
        top_valid = stack_valid[program_indices, top_index]
        left_valid = stack_valid[program_indices, left_index]
        top_domain = stack_domain[program_indices, top_index]
        left_domain = stack_domain[program_indices, left_index]
        top_overflow = stack_overflow[program_indices, top_index]
        left_overflow = stack_overflow[program_indices, left_index]

        is_variable = opcode == int(PackedOpcode.VARIABLE)
        is_parameter = opcode == int(PackedOpcode.PARAMETER)
        is_constant = opcode == int(PackedOpcode.CONSTANT)
        is_add = opcode == int(PackedOpcode.ADD)
        is_sub = opcode == int(PackedOpcode.SUB)
        is_mul = opcode == int(PackedOpcode.MUL)
        is_div = opcode == int(PackedOpcode.DIV)
        is_neg = opcode == int(PackedOpcode.NEG)
        is_square = opcode == int(PackedOpcode.SQUARE)
        is_exp = opcode == int(PackedOpcode.EXP)
        is_log = opcode == int(PackedOpcode.LOG)
        is_sin = opcode == int(PackedOpcode.SIN)
        is_cos = opcode == int(PackedOpcode.COS)
        is_leaf = is_variable | is_parameter | is_constant
        is_unary = is_neg | is_square | is_exp | is_log | is_sin | is_cos
        is_binary = is_add | is_sub | is_mul | is_div
        recognized = is_leaf | is_unary | is_binary

        variable_ok = (operand >= 0) & (operand < batch.variable_count)
        if batch.variable_count:
            safe_variable = torch.clamp(
                operand,
                min=0,
                max=batch.variable_count - 1,
            )
            variable_value = X[:, safe_variable].transpose(0, 1)
        else:
            variable_value = torch.zeros(
                (programs, samples),
                device=device,
                dtype=dtype,
            )
        parameter_ok = (operand >= 0) & (operand < parameter_slots)
        safe_parameter = torch.clamp(
            operand,
            min=0,
            max=parameter_slots - 1,
        )
        parameter_value = parameters.gather(
            1,
            safe_parameter[:, None],
        ).expand(programs, samples)
        constant_value = constant[:, None].expand(programs, samples)
        leaf_value = torch.where(
            is_variable[:, None],
            variable_value,
            torch.where(
                is_parameter[:, None],
                parameter_value,
                constant_value,
            ),
        )

        safe_top_log = torch.where(
            top_value > 0,
            top_value,
            torch.ones_like(top_value),
        )
        safe_top_div = torch.where(
            top_value != 0,
            top_value,
            torch.ones_like(top_value),
        )
        unary_value = torch.where(
            is_neg[:, None],
            -top_value,
            torch.where(
                is_square[:, None],
                top_value * top_value,
                torch.where(
                    is_exp[:, None],
                    torch.exp(top_value),
                    torch.where(
                        is_log[:, None],
                        torch.log(safe_top_log),
                        torch.where(
                            is_sin[:, None],
                            torch.sin(top_value),
                            torch.cos(top_value),
                        ),
                    ),
                ),
            ),
        )
        binary_value = torch.where(
            is_add[:, None],
            left_value + top_value,
            torch.where(
                is_sub[:, None],
                left_value - top_value,
                torch.where(
                    is_mul[:, None],
                    left_value * top_value,
                    left_value / safe_top_div,
                ),
            ),
        )
        result_value = torch.where(
            is_leaf[:, None],
            leaf_value,
            torch.where(is_unary[:, None], unary_value, binary_value),
        )

        inherited_domain = torch.where(
            is_leaf[:, None],
            torch.zeros_like(top_domain),
            torch.where(
                is_unary[:, None],
                top_domain,
                left_domain | top_domain,
            ),
        )
        current_domain = (
            is_log[:, None] & (top_value <= 0)
        ) | (is_div[:, None] & (top_value == 0))
        result_domain = inherited_domain | current_domain
        inherited_overflow = torch.where(
            is_leaf[:, None],
            torch.zeros_like(top_overflow),
            torch.where(
                is_unary[:, None],
                top_overflow,
                left_overflow | top_overflow,
            ),
        )
        finite_value = torch.isfinite(result_value) & (
            torch.abs(result_value) < max_abs
        )

        result_derivative: torch.Tensor | None = None
        if with_gradient:
            assert stack_derivatives is not None
            top_derivative = stack_derivatives[program_indices, top_index]
            left_derivative = stack_derivatives[program_indices, left_index]
            parameter_leaf = (
                operand[:, None] == parameter_indices[None, :]
            ).to(dtype)
            parameter_leaf = parameter_leaf[:, None, :].expand(
                programs,
                samples,
                parameter_slots,
            )
            leaf_derivative = torch.where(
                is_parameter[:, None, None],
                parameter_leaf,
                torch.zeros_like(parameter_leaf),
            )
            unary_derivative = torch.where(
                is_neg[:, None, None],
                -top_derivative,
                torch.where(
                    is_square[:, None, None],
                    2.0 * top_value[..., None] * top_derivative,
                    torch.where(
                        is_exp[:, None, None],
                        torch.exp(top_value)[..., None] * top_derivative,
                        torch.where(
                            is_log[:, None, None],
                            top_derivative / safe_top_log[..., None],
                            torch.where(
                                is_sin[:, None, None],
                                torch.cos(top_value)[..., None]
                                * top_derivative,
                                -torch.sin(top_value)[..., None]
                                * top_derivative,
                            ),
                        ),
                    ),
                ),
            )
            binary_derivative = torch.where(
                is_add[:, None, None],
                left_derivative + top_derivative,
                torch.where(
                    is_sub[:, None, None],
                    left_derivative - top_derivative,
                    torch.where(
                        is_mul[:, None, None],
                        top_value[..., None] * left_derivative
                        + left_value[..., None] * top_derivative,
                        (
                            safe_top_div[..., None] * left_derivative
                            - left_value[..., None] * top_derivative
                        )
                        / (safe_top_div * safe_top_div)[..., None],
                    ),
                ),
            )
            result_derivative = torch.where(
                is_leaf[:, None, None],
                leaf_derivative,
                torch.where(
                    is_unary[:, None, None],
                    unary_derivative,
                    binary_derivative,
                ),
            )
            finite_derivative = torch.all(
                torch.isfinite(result_derivative)
                & (torch.abs(result_derivative) < max_abs),
                dim=-1,
            )
            finite = finite_value & finite_derivative
        else:
            finite = finite_value

        leaf_operand_ok = (
            (is_variable & variable_ok)
            | (is_parameter & parameter_ok)
            | is_constant
        )
        stack_ok = torch.where(
            is_leaf,
            stack_pointer < batch.max_stack,
            torch.where(
                is_unary,
                stack_pointer >= 1,
                stack_pointer >= 2,
            ),
        )
        inherited_valid = torch.where(
            is_leaf[:, None],
            torch.ones_like(top_valid),
            torch.where(
                is_unary[:, None],
                top_valid,
                left_valid & top_valid,
            ),
        )
        result_valid = (
            inherited_valid
            & recognized[:, None]
            & stack_ok[:, None]
            & torch.where(
                is_leaf[:, None],
                leaf_operand_ok[:, None],
                torch.ones_like(inherited_valid),
            )
            & (~result_domain)
            & finite
        )
        result_overflow = inherited_overflow | (~finite)
        result_value = torch.where(
            result_valid,
            result_value,
            torch.zeros_like(result_value),
        )
        if result_derivative is not None:
            result_derivative = torch.where(
                result_valid[..., None],
                result_derivative,
                torch.zeros_like(result_derivative),
            )

        destination = torch.where(
            is_leaf,
            stack_pointer,
            torch.where(
                is_unary,
                stack_pointer - 1,
                stack_pointer - 2,
            ),
        )
        safe_destination = torch.clamp(
            destination,
            min=0,
            max=batch.max_stack - 1,
        )
        active_programs = program_indices[active]
        active_destinations = safe_destination[active]
        stack_values[active_programs, active_destinations] = result_value[active]
        stack_valid[active_programs, active_destinations] = result_valid[active]
        stack_domain[active_programs, active_destinations] = result_domain[active]
        stack_overflow[active_programs, active_destinations] = result_overflow[
            active
        ]
        if stack_derivatives is not None and result_derivative is not None:
            stack_derivatives[
                active_programs,
                active_destinations,
            ] = result_derivative[active]

        pointer_delta = torch.where(
            is_leaf,
            torch.ones_like(stack_pointer),
            torch.where(
                is_unary,
                torch.zeros_like(stack_pointer),
                -torch.ones_like(stack_pointer),
            ),
        )
        stack_pointer = torch.where(
            active,
            stack_pointer + pointer_delta,
            stack_pointer,
        )
        metadata_valid = metadata_valid & torch.where(
            active,
            recognized
            & stack_ok
            & torch.where(
                is_leaf,
                leaf_operand_ok,
                torch.ones_like(leaf_operand_ok),
            ),
            torch.ones_like(metadata_valid),
        )

    root_valid = (
        stack_valid[:, 0]
        & metadata_valid[:, None]
        & (stack_pointer == 1)[:, None]
    )
    root_value = torch.where(
        root_valid,
        stack_values[:, 0],
        torch.zeros_like(stack_values[:, 0]),
    )
    invalid_fraction = torch.mean((~root_valid).to(dtype), dim=1)
    domain_fraction = torch.mean(stack_domain[:, 0].to(dtype), dim=1)
    overflow_fraction = torch.mean(stack_overflow[:, 0].to(dtype), dim=1)
    root_derivative = (
        torch.where(
            root_valid[..., None],
            stack_derivatives[:, 0],
            torch.zeros_like(stack_derivatives[:, 0]),
        )
        if stack_derivatives is not None
        else None
    )
    return (
        root_value,
        root_derivative,
        ScoreDiagnostics(
            invalid_fraction,
            domain_fraction,
            overflow_fraction,
        ),
    )


def _reference_objective(
    values: torch.Tensor,
    target: torch.Tensor,
    diagnostics: ScoreDiagnostics,
    *,
    jacobian: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None, ScoreDiagnostics]:
    programs, samples = map(int, values.shape)
    finite_target = torch.isfinite(target)
    candidate_valid = diagnostics.invalid_fraction == 0
    row_valid = candidate_valid[:, None] & finite_target[None, :]
    residual = torch.where(
        row_valid,
        values - target[None, :],
        torch.zeros_like(values),
    )
    losses = torch.mean(0.5 * residual * residual, dim=1)
    gradient = (
        torch.einsum("pn,pnk->pk", residual, jacobian) / float(samples)
        if jacobian is not None
        else None
    )

    invalid_target = torch.mean((~finite_target).to(values.dtype))
    invalid_fraction = torch.maximum(
        diagnostics.invalid_fraction,
        invalid_target.expand(programs),
    )
    statistics_finite = torch.isfinite(losses)
    if gradient is not None:
        statistics_finite = statistics_finite & torch.all(
            torch.isfinite(gradient),
            dim=1,
        )
    statistics_overflow = ~statistics_finite
    result_diagnostics = ScoreDiagnostics(
        torch.where(
            statistics_overflow,
            torch.ones_like(invalid_fraction),
            invalid_fraction,
        ),
        diagnostics.domain_violation_fraction,
        torch.where(
            statistics_overflow,
            torch.ones_like(diagnostics.overflow_fraction),
            diagnostics.overflow_fraction,
        ),
    )
    rejected = (result_diagnostics.invalid_fraction > 0) | statistics_overflow
    losses = torch.where(
        rejected,
        torch.full_like(losses, float("inf")),
        losses,
    )
    if gradient is not None:
        gradient = torch.where(
            rejected[:, None],
            torch.zeros_like(gradient),
            gradient,
        )
    return losses, gradient, result_diagnostics


def heterogeneous_loss_reference(
    batch: ProgramBatch,
    X: torch.Tensor,
    target: torch.Tensor,
    parameters: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ScoreDiagnostics]:
    """Vectorized strict-domain loss baseline for padded mixed programs.

    The PyTorch interpreter evaluates every program and sample together.  It
    does not materialize parameter derivatives and does not construct normal
    equations.
    """

    params = batch.parameters if parameters is None else parameters
    _validate_packed_reference(batch, X, target, params)
    values, _unused, diagnostics = _packed_reference_values(
        batch,
        X,
        params,
        with_gradient=False,
    )
    losses, _gradient, diagnostics = _reference_objective(
        values,
        target,
        diagnostics,
        jacobian=None,
    )
    return losses, diagnostics


def heterogeneous_loss_gradient_reference(
    batch: ProgramBatch,
    X: torch.Tensor,
    target: torch.Tensor,
    parameters: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, ScoreDiagnostics]:
    """Vectorized strict-domain loss and first-order gradient baseline.

    Analytical derivatives are propagated through the packed interpreter, but
    neither ``J^T J`` nor any other second-order statistic is constructed.
    """

    params = batch.parameters if parameters is None else parameters
    _validate_packed_reference(batch, X, target, params)
    values, jacobian, diagnostics = _packed_reference_values(
        batch,
        X,
        params,
        with_gradient=True,
    )
    assert jacobian is not None
    losses, gradient, diagnostics = _reference_objective(
        values,
        target,
        diagnostics,
        jacobian=jacobian,
    )
    assert gradient is not None
    return losses, gradient, diagnostics


def heterogeneous_normal_equations_reference(
    batch: ProgramBatch,
    X: torch.Tensor,
    target: torch.Tensor,
    parameters: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, ScoreDiagnostics]:
    """Slow per-program reference using the existing materialized formula tier."""

    params = batch.parameters if parameters is None else parameters
    if tuple(params.shape) != tuple(batch.parameters.shape):
        raise ValueError("parameters must match the ProgramBatch parameter shape")
    rows = []
    for program_index, ir in enumerate(batch.irs):
        program = FormulaProgram(
            ir=ir,
            parameters=params[program_index : program_index + 1, : ir.parameter_count],
            domain_mode="strict",
        )
        rows.append(program.normal_equations(X, target))
    losses = torch.cat([row[0] for row in rows])
    gradients = torch.zeros_like(params)
    normal = torch.zeros(
        (batch.programs, batch.parameter_slots, batch.parameter_slots),
        device=params.device,
        dtype=params.dtype,
    )
    invalid = torch.cat([row[3].invalid_fraction for row in rows])
    domain = torch.cat([row[3].domain_violation_fraction for row in rows])
    overflow = torch.cat([row[3].overflow_fraction for row in rows])
    for program_index, (ir, row) in enumerate(zip(batch.irs, rows, strict=True)):
        gradients[program_index, : ir.parameter_count] = row[1][0]
        normal[
            program_index,
            : ir.parameter_count,
            : ir.parameter_count,
        ] = row[2][0]
    return losses, gradients, normal, ScoreDiagnostics(invalid, domain, overflow)
