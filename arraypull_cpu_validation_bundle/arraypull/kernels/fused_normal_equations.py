"""Normal-equation kernels for compact EML expression forests.

The CUDA fast path fuses depth-1 EML evaluation, residual reduction, and
forward-mode parameter derivative accumulation into one Triton partial kernel
plus one reduction kernel.  Deeper trees use the same public API through a
batched PyTorch forward-mode implementation; that path is a correctness and
optimizer fallback, not the final whole-tree Triton implementation.
"""

from __future__ import annotations

import torch

from arraypull.runtime.diagnostics import ScoreDiagnostics

try:  # pragma: no cover - exercised only when Triton is installed.
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - CPU-only environments.
    triton = None
    tl = None


LEAF_VARIABLE = 0
LEAF_ONE = 1
LEAF_PARAMETER = 2
MAX_LM_PARAMETER_SLOTS = 8
DEFAULT_BLOCK_N = 128


def _finite_mask_torch(value: torch.Tensor, max_abs: float) -> torch.Tensor:
    return torch.isfinite(value) & (torch.abs(value) < max_abs)


if triton is not None:

    @triton.jit
    def _finite_mask(value, max_abs: tl.constexpr):
        return (value == value) & (tl.abs(value) < max_abs)


    @triton.jit
    def _load_leaf_value(
        X,
        leaf_types,
        leaf_indices,
        parameters,
        program_id,
        offsets,
        sample_mask,
        variables: tl.constexpr,
        parameter_slots: tl.constexpr,
        x_stride0: tl.constexpr,
        x_stride1: tl.constexpr,
        type_stride0: tl.constexpr,
        type_stride1: tl.constexpr,
        index_stride0: tl.constexpr,
        index_stride1: tl.constexpr,
        param_stride0: tl.constexpr,
        param_stride1: tl.constexpr,
        leaf: tl.constexpr,
        max_abs: tl.constexpr,
    ):
        zero = offsets * 0.0
        leaf_type = tl.load(leaf_types + program_id * type_stride0 + leaf * type_stride1)
        leaf_index = tl.load(leaf_indices + program_id * index_stride0 + leaf * index_stride1)
        variable_ok = (leaf_type != 0) | ((leaf_index >= 0) & (leaf_index < variables))
        parameter_ok = (leaf_type != 2) | ((leaf_index >= 0) & (leaf_index < parameter_slots))
        known_type = (leaf_type == 0) | (leaf_type == 1) | (leaf_type == 2)
        variable_value = tl.load(
            X + offsets * x_stride0 + leaf_index * x_stride1,
            mask=sample_mask & (leaf_type == 0) & variable_ok,
            other=0.0,
        )
        parameter_value = tl.load(
            parameters + program_id * param_stride0 + leaf_index * param_stride1,
            mask=(leaf_type == 2) & parameter_ok,
            other=0.0,
        )
        value = tl.where(leaf_type == 0, variable_value, tl.where(leaf_type == 1, zero + 1.0, parameter_value))
        finite = _finite_mask(value, max_abs)
        valid = sample_mask & known_type & variable_ok & parameter_ok & finite
        overflow = sample_mask & known_type & variable_ok & parameter_ok & (~finite)
        return tl.where(valid, value, 0.0), valid, overflow, leaf_type, leaf_index


    @triton.jit
    def _depth1_normal_partials_kernel(
        X,
        target,
        leaf_types,
        leaf_indices,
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
        tiles: tl.constexpr,
        x_stride0: tl.constexpr,
        x_stride1: tl.constexpr,
        type_stride0: tl.constexpr,
        type_stride1: tl.constexpr,
        index_stride0: tl.constexpr,
        index_stride1: tl.constexpr,
        param_stride0: tl.constexpr,
        param_stride1: tl.constexpr,
        alpha: tl.constexpr,
        max_abs: tl.constexpr,
        block_n: tl.constexpr,
    ):
        program_id = tl.program_id(0)
        tile_id = tl.program_id(1)
        offsets = tile_id * block_n + tl.arange(0, block_n)
        sample_mask = offsets < samples

        left = _load_leaf_value(
            X,
            leaf_types,
            leaf_indices,
            parameters,
            program_id,
            offsets,
            sample_mask,
            variables,
            parameter_slots,
            x_stride0,
            x_stride1,
            type_stride0,
            type_stride1,
            index_stride0,
            index_stride1,
            param_stride0,
            param_stride1,
            0,
            max_abs,
        )
        right = _load_leaf_value(
            X,
            leaf_types,
            leaf_indices,
            parameters,
            program_id,
            offsets,
            sample_mask,
            variables,
            parameter_slots,
            x_stride0,
            x_stride1,
            type_stride0,
            type_stride1,
            index_stride0,
            index_stride1,
            param_stride0,
            param_stride1,
            1,
            max_abs,
        )

        safe_right = tl.where(right[0] > 0.0, right[0], 1.0)
        exp_left = tl.exp(alpha * left[0])
        value = exp_left - tl.log(safe_right)
        finite_value = _finite_mask(value, max_abs)
        target_value = tl.load(target + offsets, mask=sample_mask, other=0.0)
        target_valid = sample_mask & _finite_mask(target_value, max_abs)
        domain_bad = left[1] & right[1] & (right[0] <= 0.0)
        overflow_bad = left[2] | right[2] | (left[1] & right[1] & (right[0] > 0.0) & (~finite_value))
        root_valid = left[1] & right[1] & (right[0] > 0.0) & finite_value & target_valid
        residual = value - target_value

        partial_offset = program_id * tiles + tile_id
        tl.store(partial_loss + partial_offset, tl.sum(tl.where(root_valid, 0.5 * residual * residual, 0.0), axis=0))
        tl.store(partial_invalid + partial_offset, tl.sum(tl.where(sample_mask & (~root_valid), 1, 0), axis=0))
        tl.store(partial_domain + partial_offset, tl.sum(tl.where(sample_mask & domain_bad, 1, 0), axis=0))
        tl.store(partial_overflow + partial_offset, tl.sum(tl.where(sample_mask & overflow_bad, 1, 0), axis=0))

        for row in tl.static_range(0, 8):
            if row < parameter_slots:
                dleft_row = tl.where((left[3] == 2) & (left[4] == row), 1.0, 0.0)
                dright_row = tl.where((right[3] == 2) & (right[4] == row), 1.0, 0.0)
                jac_row = tl.where(root_valid, alpha * exp_left * dleft_row - dright_row / safe_right, 0.0)
                tl.store(
                    partial_grad + (program_id * tiles + tile_id) * parameter_slots + row,
                    tl.sum(jac_row * residual, axis=0),
                )
                for col in tl.static_range(0, 8):
                    if col < parameter_slots:
                        dleft_col = tl.where((left[3] == 2) & (left[4] == col), 1.0, 0.0)
                        dright_col = tl.where((right[3] == 2) & (right[4] == col), 1.0, 0.0)
                        jac_col = tl.where(root_valid, alpha * exp_left * dleft_col - dright_col / safe_right, 0.0)
                        tl.store(
                            partial_normal + ((program_id * tiles + tile_id) * parameter_slots + row) * parameter_slots + col,
                            tl.sum(jac_row * jac_col, axis=0),
                        )


    @triton.jit
    def _normal_reduce_kernel(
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
        domain_violation_fraction,
        overflow_fraction,
        tiles: tl.constexpr,
        samples: tl.constexpr,
        parameter_slots: tl.constexpr,
        block_t: tl.constexpr,
    ):
        program_id = tl.program_id(0)
        offsets = tl.arange(0, block_t)
        mask = offsets < tiles
        partial_base = program_id * tiles + offsets

        loss_sum = tl.sum(tl.load(partial_loss + partial_base, mask=mask, other=0.0), axis=0)
        invalid = tl.sum(tl.load(partial_invalid + partial_base, mask=mask, other=0), axis=0)
        domain = tl.sum(tl.load(partial_domain + partial_base, mask=mask, other=0), axis=0)
        overflow = tl.sum(tl.load(partial_overflow + partial_base, mask=mask, other=0), axis=0)
        rejected = invalid > 0
        tl.store(losses + program_id, tl.where(rejected, float("inf"), loss_sum / samples))
        tl.store(invalid_fraction + program_id, invalid / samples)
        tl.store(domain_violation_fraction + program_id, domain / samples)
        tl.store(overflow_fraction + program_id, overflow / samples)

        for row in tl.static_range(0, 8):
            if row < parameter_slots:
                grad_vals = tl.load(
                    partial_grad + (program_id * tiles + offsets) * parameter_slots + row,
                    mask=mask,
                    other=0.0,
                )
                tl.store(
                    gradients + program_id * parameter_slots + row,
                    tl.where(rejected, 0.0, tl.sum(grad_vals, axis=0) / samples),
                )
                for col in tl.static_range(0, 8):
                    if col < parameter_slots:
                        normal_vals = tl.load(
                            partial_normal + ((program_id * tiles + offsets) * parameter_slots + row) * parameter_slots + col,
                            mask=mask,
                            other=0.0,
                        )
                        tl.store(
                            normal_matrix + (program_id * parameter_slots + row) * parameter_slots + col,
                            tl.where(rejected, 0.0, tl.sum(normal_vals, axis=0) / samples),
                        )


def _check_inputs(
    X: torch.Tensor,
    target: torch.Tensor,
    leaf_types: torch.Tensor,
    leaf_indices: torch.Tensor,
    parameters: torch.Tensor,
    depth: int,
) -> tuple[int, int, int, int, int]:
    if X.ndim != 2:
        raise ValueError(f"expected X shaped [samples, variables], got {tuple(X.shape)}")
    if target.ndim != 1 or int(target.shape[0]) != int(X.shape[0]):
        raise ValueError("target must be [samples]")
    if leaf_types.ndim != 2 or leaf_indices.ndim != 2 or tuple(leaf_types.shape) != tuple(leaf_indices.shape):
        raise ValueError("leaf_types and leaf_indices must be same-shaped [programs, leaves] tensors")
    if parameters.ndim != 2 or int(parameters.shape[0]) != int(leaf_types.shape[0]):
        raise ValueError("parameters must be [programs, parameter_slots]")
    programs, leaf_count = map(int, leaf_types.shape)
    samples, variables = map(int, X.shape)
    if samples <= 0:
        raise ValueError("normal equations require at least one sample")
    if depth < 1:
        raise ValueError("depth must be positive")
    expected_leaves = 1 << int(depth)
    if leaf_count != expected_leaves:
        raise ValueError(f"expected {expected_leaves} leaves for depth {depth}, got {leaf_count}")
    if X.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"expected float32 or float64 X, got {X.dtype}")
    if target.device != X.device or parameters.device != X.device:
        raise ValueError("X, target, and parameters must be on the same device")
    if target.dtype != X.dtype or parameters.dtype != X.dtype:
        raise TypeError("X, target, and parameters must share dtype")
    parameter_slots = int(parameters.shape[1])
    return programs, samples, variables, leaf_count, parameter_slots


def _depth1_triton_normal_equations(
    X: torch.Tensor,
    target: torch.Tensor,
    leaf_types: torch.Tensor,
    leaf_indices: torch.Tensor,
    parameters: torch.Tensor,
    *,
    alpha: float,
    block_n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, ScoreDiagnostics]:
    if triton is None:
        raise RuntimeError("Triton is not available")
    programs, samples, variables, _leaf_count, parameter_slots = _check_inputs(
        X,
        target,
        leaf_types,
        leaf_indices,
        parameters,
        depth=1,
    )
    if not X.is_cuda:
        raise ValueError("Triton normal equations require CUDA tensors")
    if leaf_types.device != X.device or leaf_indices.device != X.device:
        raise ValueError("leaf metadata must be on the same device as X")
    if parameter_slots > MAX_LM_PARAMETER_SLOTS:
        raise ValueError(f"Triton normal equations support at most {MAX_LM_PARAMETER_SLOTS} parameter slots")

    X = X.contiguous()
    target = target.contiguous()
    leaf_types = leaf_types.contiguous()
    leaf_indices = leaf_indices.contiguous()
    parameters = parameters.contiguous()
    tiles = triton.cdiv(samples, int(block_n))

    partial_loss = torch.empty((programs, tiles), device=X.device, dtype=X.dtype)
    partial_grad = torch.empty((programs, tiles, parameter_slots), device=X.device, dtype=X.dtype)
    partial_normal = torch.empty((programs, tiles, parameter_slots, parameter_slots), device=X.device, dtype=X.dtype)
    partial_invalid = torch.empty((programs, tiles), device=X.device, dtype=torch.int32)
    partial_domain = torch.empty((programs, tiles), device=X.device, dtype=torch.int32)
    partial_overflow = torch.empty((programs, tiles), device=X.device, dtype=torch.int32)

    _depth1_normal_partials_kernel[(programs, tiles)](
        X,
        target,
        leaf_types,
        leaf_indices,
        parameters,
        partial_loss,
        partial_grad,
        partial_normal,
        partial_invalid,
        partial_domain,
        partial_overflow,
        samples,
        variables,
        parameter_slots,
        tiles,
        X.stride(0),
        X.stride(1),
        leaf_types.stride(0),
        leaf_types.stride(1),
        leaf_indices.stride(0),
        leaf_indices.stride(1),
        parameters.stride(0),
        parameters.stride(1) if parameter_slots else 1,
        float(alpha),
        float(torch.finfo(X.dtype).max),
        block_n=int(block_n),
        num_warps=4,
        num_stages=3,
    )

    losses = torch.empty((programs,), device=X.device, dtype=X.dtype)
    gradients = torch.empty((programs, parameter_slots), device=X.device, dtype=X.dtype)
    normal_matrix = torch.empty((programs, parameter_slots, parameter_slots), device=X.device, dtype=X.dtype)
    invalid_fraction = torch.empty((programs,), device=X.device, dtype=X.dtype)
    domain_fraction = torch.empty((programs,), device=X.device, dtype=X.dtype)
    overflow_fraction = torch.empty((programs,), device=X.device, dtype=X.dtype)
    block_t = triton.next_power_of_2(tiles)
    if block_t > 4096:
        raise ValueError("too many sample tiles for the one-pass normal-equation reduction")

    _normal_reduce_kernel[(programs,)](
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
        tiles,
        samples,
        parameter_slots,
        block_t=int(block_t),
        num_warps=1,
        num_stages=3,
    )
    return losses, gradients, normal_matrix, ScoreDiagnostics(invalid_fraction, domain_fraction, overflow_fraction)


def _vectorized_normal_equations(
    X: torch.Tensor,
    target: torch.Tensor,
    leaf_types: torch.Tensor,
    leaf_indices: torch.Tensor,
    parameters: torch.Tensor,
    *,
    depth: int,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, ScoreDiagnostics]:
    programs, samples, variables, leaf_count, parameter_slots = _check_inputs(
        X,
        target,
        leaf_types,
        leaf_indices,
        parameters,
        depth,
    )
    if parameter_slots > MAX_LM_PARAMETER_SLOTS:
        raise ValueError(f"normal equations support at most {MAX_LM_PARAMETER_SLOTS} parameter slots")
    leaf_types = leaf_types.to(device=X.device).contiguous()
    leaf_indices = leaf_indices.to(device=X.device).contiguous()
    X = X.contiguous()
    target = target.contiguous()
    parameters = parameters.contiguous()
    max_abs = float(torch.finfo(X.dtype).max)

    values = torch.empty((programs, leaf_count, samples), device=X.device, dtype=X.dtype)
    derivatives = torch.zeros((programs, leaf_count, samples, parameter_slots), device=X.device, dtype=X.dtype)
    valid = torch.empty((programs, leaf_count, samples), device=X.device, dtype=torch.bool)
    domain = torch.zeros((programs, leaf_count, samples), device=X.device, dtype=torch.bool)
    overflow = torch.empty((programs, leaf_count, samples), device=X.device, dtype=torch.bool)

    program_ids = torch.arange(programs, device=X.device)
    slot_ids = torch.arange(parameter_slots, device=X.device)
    for leaf in range(leaf_count):
        kind = leaf_types[:, leaf].to(torch.long)
        index = leaf_indices[:, leaf].to(torch.long)
        variable_ok = (kind != LEAF_VARIABLE) | ((index >= 0) & (index < variables))
        parameter_ok = (kind != LEAF_PARAMETER) | ((index >= 0) & (index < parameter_slots))
        known_type = (kind == LEAF_VARIABLE) | (kind == LEAF_ONE) | (kind == LEAF_PARAMETER)
        safe_variable_index = torch.clamp(index, min=0, max=max(variables - 1, 0))
        if variables:
            variable_values = X[:, safe_variable_index].transpose(0, 1)
        else:
            variable_values = torch.zeros((programs, samples), device=X.device, dtype=X.dtype)
        if parameter_slots:
            safe_parameter_index = torch.clamp(index, min=0, max=max(parameter_slots - 1, 0))
            parameter_values = parameters[program_ids, safe_parameter_index].unsqueeze(1).expand(programs, samples)
        else:
            safe_parameter_index = torch.zeros_like(index)
            parameter_values = torch.zeros((programs, samples), device=X.device, dtype=X.dtype)
        one_values = torch.ones((programs, samples), device=X.device, dtype=X.dtype)
        leaf_value = torch.where(
            kind[:, None] == LEAF_VARIABLE,
            variable_values,
            torch.where(kind[:, None] == LEAF_ONE, one_values, parameter_values),
        )
        leaf_valid = known_type[:, None] & variable_ok[:, None] & parameter_ok[:, None] & _finite_mask_torch(leaf_value, max_abs)
        values[:, leaf] = torch.where(leaf_valid, leaf_value, torch.zeros_like(leaf_value))
        valid[:, leaf] = leaf_valid
        overflow[:, leaf] = known_type[:, None] & variable_ok[:, None] & parameter_ok[:, None] & (~_finite_mask_torch(leaf_value, max_abs))
        if parameter_slots:
            derivatives[:, leaf] = torch.where(
                ((kind == LEAF_PARAMETER) & parameter_ok)[:, None, None] & (slot_ids[None, None, :] == safe_parameter_index[:, None, None]),
                torch.ones((programs, samples, parameter_slots), device=X.device, dtype=X.dtype),
                torch.zeros((programs, samples, parameter_slots), device=X.device, dtype=X.dtype),
            )

    for _ in range(int(depth)):
        left = values[:, 0::2]
        right = values[:, 1::2]
        left_deriv = derivatives[:, 0::2]
        right_deriv = derivatives[:, 1::2]
        left_valid = valid[:, 0::2]
        right_valid = valid[:, 1::2]
        left_domain = domain[:, 0::2]
        right_domain = domain[:, 1::2]
        left_overflow = overflow[:, 0::2]
        right_overflow = overflow[:, 1::2]

        exp_left = torch.exp(float(alpha) * left)
        safe_right = torch.where(right > 0, right, torch.ones_like(right))
        raw = exp_left - torch.log(safe_right)
        finite_value = _finite_mask_torch(raw, max_abs)
        node_domain = left_domain | right_domain | (left_valid & right_valid & (right <= 0))
        node_overflow = left_overflow | right_overflow | (left_valid & right_valid & (right > 0) & (~finite_value))
        node_valid = left_valid & right_valid & (right > 0) & finite_value
        node_deriv = float(alpha) * exp_left.unsqueeze(-1) * left_deriv - right_deriv / safe_right.unsqueeze(-1)

        values = torch.where(node_valid, raw, torch.zeros_like(raw))
        derivatives = torch.where(node_valid.unsqueeze(-1), node_deriv, torch.zeros_like(node_deriv))
        valid = node_valid
        domain = node_domain
        overflow = node_overflow

    prediction = values[:, 0]
    jacobian = derivatives[:, 0]
    target_valid = _finite_mask_torch(target, max_abs).unsqueeze(0)
    root_valid = valid[:, 0] & target_valid
    residual = prediction - target.unsqueeze(0)
    safe_residual = torch.where(root_valid, residual, torch.zeros_like(residual))
    safe_jacobian = torch.where(root_valid.unsqueeze(-1), jacobian, torch.zeros_like(jacobian))

    loss = 0.5 * torch.sum(safe_residual * safe_residual, dim=1) / float(samples)
    if parameter_slots:
        gradient = torch.einsum("pn,pnk->pk", safe_residual, safe_jacobian) / float(samples)
        normal = torch.einsum("pni,pnj->pij", safe_jacobian, safe_jacobian) / float(samples)
    else:
        gradient = torch.empty((programs, 0), device=X.device, dtype=X.dtype)
        normal = torch.empty((programs, 0, 0), device=X.device, dtype=X.dtype)
    invalid_fraction = torch.mean((~root_valid).to(X.dtype), dim=1)
    domain_fraction = torch.mean(domain[:, 0].to(X.dtype), dim=1)
    overflow_fraction = torch.mean(overflow[:, 0].to(X.dtype), dim=1)
    rejected = invalid_fraction > 0
    loss = torch.where(rejected, torch.full_like(loss, float("inf")), loss)
    gradient = torch.where(rejected[:, None], torch.zeros_like(gradient), gradient)
    normal = torch.where(rejected[:, None, None], torch.zeros_like(normal), normal)
    return loss, gradient, normal, ScoreDiagnostics(invalid_fraction, domain_fraction, overflow_fraction)


def _torch_func_normal_equations(
    X: torch.Tensor,
    target: torch.Tensor,
    leaf_types: torch.Tensor,
    leaf_indices: torch.Tensor,
    parameters: torch.Tensor,
    *,
    depth: int,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, ScoreDiagnostics]:
    """Materialize a Jacobian using public ``torch.func`` transforms.

    This is intentionally a baseline, not an ArrayPull execution path.  It
    preserves the same residual definition and LM state machine while replacing
    generated derivative propagation with framework AD.
    """
    programs, samples, variables, leaf_count, parameter_slots = _check_inputs(
        X,
        target,
        leaf_types,
        leaf_indices,
        parameters,
        depth,
    )
    if parameter_slots > MAX_LM_PARAMETER_SLOTS:
        raise ValueError(f"torch.func normal equations support at most {MAX_LM_PARAMETER_SLOTS} parameter slots")
    if variables == 0:
        raise ValueError("torch.func baseline requires at least one input variable")

    X = X.contiguous()
    target = target.contiguous()
    leaf_types = leaf_types.to(device=X.device).contiguous()
    leaf_indices = leaf_indices.to(device=X.device).contiguous()
    parameters = parameters.contiguous()

    def evaluate_one(
        parameter_row: torch.Tensor,
        type_row: torch.Tensor,
        index_row: torch.Tensor,
    ) -> torch.Tensor:
        leaves: list[torch.Tensor] = []
        for leaf in range(leaf_count):
            kind = type_row[leaf].to(torch.long)
            index = index_row[leaf].to(torch.long)
            variable_index = torch.clamp(index, min=0, max=variables - 1)
            parameter_index = torch.clamp(index, min=0, max=max(parameter_slots - 1, 0))
            variable_selector = (
                torch.arange(variables, device=X.device) == variable_index
            ).to(X.dtype)
            variable_value = torch.sum(X.transpose(0, 1) * variable_selector.unsqueeze(1), dim=0)
            parameter_value = (
                torch.sum(
                    parameter_row
                    * (torch.arange(parameter_slots, device=X.device) == parameter_index).to(X.dtype)
                ).expand(samples)
                if parameter_slots
                else torch.zeros((samples,), device=X.device, dtype=X.dtype)
            )
            leaves.append(
                torch.where(
                    kind == LEAF_VARIABLE,
                    variable_value,
                    torch.where(kind == LEAF_ONE, torch.ones_like(variable_value), parameter_value),
                )
            )
        values = torch.stack(leaves, dim=0)
        for _ in range(int(depth)):
            values = torch.exp(float(alpha) * values[0::2]) - torch.log(values[1::2])
        return values[0]

    if parameter_slots:
        jacobian_function = torch.func.vmap(
            torch.func.jacfwd(evaluate_one, argnums=0),
            in_dims=(0, 0, 0),
        )
        prediction_function = torch.func.vmap(evaluate_one, in_dims=(0, 0, 0))
        prediction = prediction_function(parameters, leaf_types, leaf_indices)
        jacobian = jacobian_function(parameters, leaf_types, leaf_indices)
    else:
        prediction = torch.func.vmap(evaluate_one, in_dims=(0, 0, 0))(parameters, leaf_types, leaf_indices)
        jacobian = torch.empty((programs, samples, 0), device=X.device, dtype=X.dtype)

    residual = prediction - target.unsqueeze(0)
    finite = torch.isfinite(prediction) & torch.isfinite(target).unsqueeze(0)
    safe_residual = torch.where(finite, residual, torch.zeros_like(residual))
    safe_jacobian = torch.where(finite.unsqueeze(-1), jacobian, torch.zeros_like(jacobian))
    loss = 0.5 * torch.mean(safe_residual * safe_residual, dim=1)
    if parameter_slots:
        gradient = torch.einsum("pn,pnk->pk", safe_residual, safe_jacobian) / float(samples)
        normal = torch.einsum("pni,pnj->pij", safe_jacobian, safe_jacobian) / float(samples)
    else:
        gradient = torch.empty((programs, 0), device=X.device, dtype=X.dtype)
        normal = torch.empty((programs, 0, 0), device=X.device, dtype=X.dtype)
    invalid_fraction = torch.mean((~finite).to(X.dtype), dim=1)
    rejected = invalid_fraction > 0
    loss = torch.where(rejected, torch.full_like(loss, float("inf")), loss)
    gradient = torch.where(rejected[:, None], torch.zeros_like(gradient), gradient)
    normal = torch.where(rejected[:, None, None], torch.zeros_like(normal), normal)
    zeros = torch.zeros_like(invalid_fraction)
    return loss, gradient, normal, ScoreDiagnostics(invalid_fraction, invalid_fraction, zeros)


def eml_forest_normal_equations(
    X: torch.Tensor,
    target: torch.Tensor,
    leaf_types: torch.Tensor,
    leaf_indices: torch.Tensor,
    parameters: torch.Tensor,
    *,
    depth: int,
    alpha: float = 0.01,
    block_n: int = DEFAULT_BLOCK_N,
    implementation: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, ScoreDiagnostics]:
    """Return ``0.5*MSE``, ``J^T r``, and ``J^T J`` per expression.

    The equations are normalized by the sample count.  Strict domain semantics
    are used: any invalid sample marks the expression invalid, returns infinite
    loss, and zeroes derivative outputs for that expression.
    """
    implementation = str(implementation).lower()
    if implementation not in {"auto", "fused", "materialized", "torch_func"}:
        raise ValueError(
            "normal-equation implementation must be 'auto', 'fused', "
            "'materialized', or 'torch_func'"
        )
    fused_eligible = (
        int(depth) == 1
        and X.is_cuda
        and triton is not None
        and parameters.shape[1] <= MAX_LM_PARAMETER_SLOTS
        and X.dtype in (torch.float32, torch.float64)
    )
    if implementation == "fused" and not fused_eligible:
        raise ValueError(
            "the fused normal-equation kernel currently requires CUDA, "
            "depth=1, float32/float64, and at most 8 parameter slots"
        )
    if implementation in {"auto", "fused"} and fused_eligible:
        return _depth1_triton_normal_equations(
            X,
            target,
            leaf_types,
            leaf_indices,
            parameters,
            alpha=float(alpha),
            block_n=int(block_n),
        )
    if implementation == "torch_func":
        return _torch_func_normal_equations(
            X,
            target,
            leaf_types,
            leaf_indices,
            parameters,
            depth=int(depth),
            alpha=float(alpha),
        )
    return _vectorized_normal_equations(
        X,
        target,
        leaf_types,
        leaf_indices,
        parameters,
        depth=int(depth),
        alpha=float(alpha),
    )
