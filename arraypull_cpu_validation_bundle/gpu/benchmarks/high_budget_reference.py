"""Matched JAX/XLA heterogeneous lookahead and high-budget reference fits."""

from __future__ import annotations

import dataclasses
import os
import time
from typing import Any

import numpy as np

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")


@dataclasses.dataclass(frozen=True)
class JaxInputs:
    opcodes: Any
    operands: Any
    constants: Any
    lengths: Any
    X_train: Any
    y_train: Any
    X_validation: Any
    y_validation: Any
    parameters: Any

    def one_step_arguments(self) -> tuple[Any, ...]:
        return (
            self.opcodes,
            self.operands,
            self.constants,
            self.lengths,
            self.X_train,
            self.y_train,
            self.parameters,
        )

    def full_arguments(self) -> tuple[Any, ...]:
        return (
            self.opcodes,
            self.operands,
            self.constants,
            self.lengths,
            self.X_train,
            self.y_train,
            self.X_validation,
            self.y_validation,
            self.parameters,
        )


@dataclasses.dataclass(frozen=True)
class JaxHeterogeneousRuntime:
    one_step: Any
    full_refine: Any
    one_step_compile_seconds: float
    full_refine_compile_seconds: float
    one_step_memory_analysis: dict[str, int | None]
    full_refine_memory_analysis: dict[str, int | None]


def jax_inputs(bank) -> JaxInputs:
    import jax.numpy as jnp

    batch = bank.batch
    return JaxInputs(
        opcodes=jnp.asarray(batch.opcodes.detach().cpu().numpy()),
        operands=jnp.asarray(batch.operands.detach().cpu().numpy()),
        constants=jnp.asarray(batch.constants.detach().cpu().numpy()),
        lengths=jnp.asarray(batch.lengths.detach().cpu().numpy()),
        X_train=jnp.asarray(bank.X_train.detach().cpu().numpy()),
        y_train=jnp.asarray(bank.y_train.detach().cpu().numpy()),
        X_validation=jnp.asarray(bank.X_validation.detach().cpu().numpy()),
        y_validation=jnp.asarray(bank.y_validation.detach().cpu().numpy()),
        parameters=jnp.asarray(batch.parameters.detach().cpu().numpy()),
    )


def _memory_analysis(compiled) -> dict[str, int | None]:
    try:
        analysis = compiled.memory_analysis()
    except Exception:
        return {}
    fields = (
        "argument_size_in_bytes",
        "output_size_in_bytes",
        "alias_size_in_bytes",
        "temp_size_in_bytes",
        "host_argument_size_in_bytes",
        "host_output_size_in_bytes",
        "host_temp_size_in_bytes",
        "generated_code_size_in_bytes",
    )
    return {
        field: (
            int(getattr(analysis, field))
            if getattr(analysis, field, None) is not None
            else None
        )
        for field in fields
    }


def build_jax_runtime(
    example: JaxInputs,
    *,
    max_stack: int,
    parameter_slots: int,
    full_steps: int,
    damping: float,
    diagonal_scaling: bool,
    scale_floor: float,
    max_step_norm: float,
    max_abs_parameter: float,
    acceptance_threshold: float,
) -> JaxHeterogeneousRuntime:
    """Compile padded heterogeneous XLA programs with matched GN/LM semantics."""

    import jax
    import jax.numpy as jnp

    programs = int(example.opcodes.shape[0])
    max_nodes = int(example.opcodes.shape[1])
    samples = int(example.X_train.shape[0])
    row_indices = jnp.arange(programs)
    parameter_indices = jnp.arange(parameter_slots)

    def normal_equations(opcodes, operands, constants, lengths, X, target, parameters):
        sample_count = X.shape[0]
        stack_values = jnp.zeros(
            (programs, max_stack, sample_count), dtype=parameters.dtype
        )
        stack_derivatives = jnp.zeros(
            (programs, max_stack, sample_count, parameter_slots),
            dtype=parameters.dtype,
        )
        stack_valid = jnp.zeros(
            (programs, max_stack, sample_count), dtype=jnp.bool_
        )
        stack_domain = jnp.zeros_like(stack_valid)
        stack_overflow = jnp.zeros_like(stack_valid)
        stack_pointer = jnp.zeros((programs,), dtype=jnp.int32)
        metadata_valid = jnp.ones((programs,), dtype=jnp.bool_)

        for instruction in range(max_nodes):
            active = instruction < lengths
            opcode = opcodes[:, instruction]
            operand = operands[:, instruction].astype(jnp.int32)
            constant = constants[:, instruction]
            top_index = jnp.clip(stack_pointer - 1, 0, max_stack - 1)
            left_index = jnp.clip(stack_pointer - 2, 0, max_stack - 1)
            top = stack_values[row_indices, top_index]
            left = stack_values[row_indices, left_index]
            top_derivative = stack_derivatives[row_indices, top_index]
            left_derivative = stack_derivatives[row_indices, left_index]
            top_valid = stack_valid[row_indices, top_index]
            left_valid = stack_valid[row_indices, left_index]
            top_domain = stack_domain[row_indices, top_index]
            left_domain = stack_domain[row_indices, left_index]
            top_overflow = stack_overflow[row_indices, top_index]
            left_overflow = stack_overflow[row_indices, left_index]

            is_variable = opcode == 1
            is_parameter = opcode == 2
            is_constant = opcode == 3
            is_add = opcode == 4
            is_sub = opcode == 5
            is_mul = opcode == 6
            is_div = opcode == 7
            is_neg = opcode == 8
            is_square = opcode == 9
            is_exp = opcode == 10
            is_log = opcode == 11
            is_sin = opcode == 12
            is_cos = opcode == 13
            is_leaf = is_variable | is_parameter | is_constant
            is_unary = is_neg | is_square | is_exp | is_log | is_sin | is_cos
            is_binary = is_add | is_sub | is_mul | is_div
            recognized = is_leaf | is_unary | is_binary

            variable_ok = (operand >= 0) & (operand < X.shape[1])
            parameter_ok = (operand >= 0) & (operand < parameter_slots)
            safe_variable = jnp.clip(operand, 0, X.shape[1] - 1)
            safe_parameter = jnp.clip(operand, 0, parameter_slots - 1)
            variable_value = X[:, safe_variable].T
            parameter_value = parameters[row_indices, safe_parameter][:, None]
            leaf_value = jnp.where(
                is_variable[:, None],
                variable_value,
                jnp.where(
                    is_parameter[:, None],
                    parameter_value,
                    constant[:, None],
                ),
            )

            safe_log = jnp.where(top > 0, top, 1.0)
            safe_div = jnp.where(top != 0, top, 1.0)
            unary_value = jnp.where(
                is_neg[:, None],
                -top,
                jnp.where(
                    is_square[:, None],
                    top * top,
                    jnp.where(
                        is_exp[:, None],
                        jnp.exp(top),
                        jnp.where(
                            is_log[:, None],
                            jnp.log(safe_log),
                            jnp.where(
                                is_sin[:, None], jnp.sin(top), jnp.cos(top)
                            ),
                        ),
                    ),
                ),
            )
            binary_value = jnp.where(
                is_add[:, None],
                left + top,
                jnp.where(
                    is_sub[:, None],
                    left - top,
                    jnp.where(is_mul[:, None], left * top, left / safe_div),
                ),
            )
            value = jnp.where(
                is_leaf[:, None],
                leaf_value,
                jnp.where(is_unary[:, None], unary_value, binary_value),
            )

            leaf_operand_ok = (
                (is_variable & variable_ok)
                | (is_parameter & parameter_ok)
                | is_constant
            )
            stack_ok = jnp.where(
                is_leaf,
                stack_pointer < max_stack,
                jnp.where(is_unary, stack_pointer >= 1, stack_pointer >= 2),
            )
            input_valid = jnp.where(
                is_leaf[:, None],
                leaf_operand_ok[:, None],
                jnp.where(is_unary[:, None], top_valid, left_valid & top_valid),
            )
            inherited_domain = jnp.where(
                is_leaf[:, None],
                False,
                jnp.where(is_unary[:, None], top_domain, left_domain | top_domain),
            )
            current_domain = (is_log[:, None] & (top <= 0)) | (
                is_div[:, None] & (top == 0)
            )
            domain = inherited_domain | (input_valid & current_domain)
            inherited_overflow = jnp.where(
                is_leaf[:, None],
                False,
                jnp.where(
                    is_unary[:, None],
                    top_overflow,
                    left_overflow | top_overflow,
                ),
            )
            finite = jnp.isfinite(value)
            overflow = inherited_overflow | (input_valid & (~finite))
            valid = (
                input_valid
                & recognized[:, None]
                & stack_ok[:, None]
                & (~domain)
                & finite
            )
            value = jnp.where(valid, value, 0.0)

            parameter_leaf = (
                is_parameter[:, None, None]
                & parameter_ok[:, None, None]
                & (operand[:, None, None] == parameter_indices[None, None, :])
            ).astype(parameters.dtype)
            unary_derivative = jnp.where(
                is_neg[:, None, None],
                -top_derivative,
                jnp.where(
                    is_square[:, None, None],
                    2.0 * top[:, :, None] * top_derivative,
                    jnp.where(
                        is_exp[:, None, None],
                        jnp.exp(top)[:, :, None] * top_derivative,
                        jnp.where(
                            is_log[:, None, None],
                            top_derivative / safe_log[:, :, None],
                            jnp.where(
                                is_sin[:, None, None],
                                jnp.cos(top)[:, :, None] * top_derivative,
                                -jnp.sin(top)[:, :, None] * top_derivative,
                            ),
                        ),
                    ),
                ),
            )
            binary_derivative = jnp.where(
                is_add[:, None, None],
                left_derivative + top_derivative,
                jnp.where(
                    is_sub[:, None, None],
                    left_derivative - top_derivative,
                    jnp.where(
                        is_mul[:, None, None],
                        top[:, :, None] * left_derivative
                        + left[:, :, None] * top_derivative,
                        (
                            safe_div[:, :, None] * left_derivative
                            - left[:, :, None] * top_derivative
                        )
                        / (safe_div * safe_div)[:, :, None],
                    ),
                ),
            )
            derivative = jnp.where(
                valid[:, :, None],
                jnp.where(
                    is_leaf[:, None, None],
                    parameter_leaf,
                    jnp.where(
                        is_unary[:, None, None],
                        unary_derivative,
                        binary_derivative,
                    ),
                ),
                0.0,
            )
            derivative_finite = jnp.all(jnp.isfinite(derivative), axis=-1)
            overflow = overflow | (valid & (~derivative_finite))
            valid = valid & derivative_finite
            value = jnp.where(valid, value, 0.0)
            derivative = jnp.where(valid[:, :, None], derivative, 0.0)

            destination = jnp.where(
                is_leaf,
                stack_pointer,
                jnp.where(is_unary, stack_pointer - 1, stack_pointer - 2),
            )
            safe_destination = jnp.clip(destination, 0, max_stack - 1)
            update = active[:, None]
            stack_values = stack_values.at[row_indices, safe_destination].set(
                jnp.where(
                    update,
                    value,
                    stack_values[row_indices, safe_destination],
                )
            )
            stack_derivatives = stack_derivatives.at[
                row_indices, safe_destination
            ].set(
                jnp.where(
                    update[:, :, None],
                    derivative,
                    stack_derivatives[row_indices, safe_destination],
                )
            )
            stack_valid = stack_valid.at[row_indices, safe_destination].set(
                jnp.where(
                    update,
                    valid,
                    stack_valid[row_indices, safe_destination],
                )
            )
            stack_domain = stack_domain.at[row_indices, safe_destination].set(
                jnp.where(
                    update,
                    domain,
                    stack_domain[row_indices, safe_destination],
                )
            )
            stack_overflow = stack_overflow.at[row_indices, safe_destination].set(
                jnp.where(
                    update,
                    overflow,
                    stack_overflow[row_indices, safe_destination],
                )
            )
            stack_pointer = jnp.where(
                active,
                jnp.where(
                    is_leaf,
                    stack_pointer + 1,
                    jnp.where(is_unary, stack_pointer, stack_pointer - 1),
                ),
                stack_pointer,
            )
            metadata_valid = metadata_valid & jnp.where(
                active,
                recognized & stack_ok & ((~is_leaf) | leaf_operand_ok),
                True,
            )

        value = stack_values[:, 0]
        jacobian = stack_derivatives[:, 0]
        valid = stack_valid[:, 0] & metadata_valid[:, None] & (
            stack_pointer[:, None] == 1
        )
        finite_target = jnp.isfinite(target)[None, :]
        row_valid = valid & finite_target
        program_valid = jnp.all(row_valid, axis=1)
        residual = jnp.where(row_valid, value - target[None, :], 0.0)
        safe_jacobian = jnp.where(row_valid[:, :, None], jacobian, 0.0)
        losses = 0.5 * jnp.mean(residual * residual, axis=1)
        gradient = jnp.einsum("pn,pnk->pk", residual, safe_jacobian) / sample_count
        normal = (
            jnp.einsum("pni,pnj->pij", safe_jacobian, safe_jacobian)
            / sample_count
        )
        statistics_finite = (
            jnp.isfinite(losses)
            & jnp.all(jnp.isfinite(gradient), axis=1)
            & jnp.all(jnp.isfinite(normal), axis=(1, 2))
        )
        program_valid = program_valid & statistics_finite
        losses = jnp.where(program_valid, losses, jnp.inf)
        gradient = jnp.where(program_valid[:, None], gradient, 0.0)
        normal = jnp.where(program_valid[:, None, None], normal, 0.0)
        invalid_fraction = jnp.mean((~row_valid).astype(parameters.dtype), axis=1)
        domain_fraction = jnp.mean(
            stack_domain[:, 0].astype(parameters.dtype), axis=1
        )
        overflow_fraction = jnp.mean(
            stack_overflow[:, 0].astype(parameters.dtype), axis=1
        )
        statistics_overflow = ~statistics_finite
        invalid_fraction = jnp.where(
            statistics_overflow,
            1.0,
            invalid_fraction,
        )
        overflow_fraction = jnp.where(
            statistics_overflow,
            1.0,
            overflow_fraction,
        )
        return losses, gradient, normal, (
            invalid_fraction,
            domain_fraction,
            overflow_fraction,
        )

    def step_from_statistics(losses, gradient, normal, parameters):
        symmetric = 0.5 * (normal + jnp.swapaxes(normal, -1, -2))
        if diagonal_scaling:
            diagonal = jnp.maximum(
                jnp.abs(jnp.diagonal(symmetric, axis1=-2, axis2=-1)),
                scale_floor,
            )
        else:
            diagonal = jnp.ones_like(gradient)
        system = symmetric + damping * jax.vmap(jnp.diag)(diagonal)
        step = jnp.linalg.solve(system, -gradient[..., None])[..., 0]
        solve_ok = jnp.all(jnp.isfinite(step), axis=1)
        step = jnp.where(solve_ok[:, None], step, 0.0)
        norm = jnp.linalg.norm(step, axis=1)
        multiplier = jnp.minimum(
            1.0,
            max_step_norm / (norm + jnp.finfo(parameters.dtype).eps),
        )
        step = step * multiplier[:, None]
        trial = jnp.clip(
            parameters + step,
            -max_abs_parameter,
            max_abs_parameter,
        )
        predicted = -(
            jnp.sum(gradient * step, axis=1)
            + 0.5 * jnp.einsum("pi,pij,pj->p", step, symmetric, step)
        )
        return trial, step, predicted, solve_ok

    def one_step(opcodes, operands, constants, lengths, X, target, parameters):
        losses, gradient, normal, diagnostics = normal_equations(
            opcodes, operands, constants, lengths, X, target, parameters
        )
        trial, step, predicted, solve_ok = step_from_statistics(
            losses, gradient, normal, parameters
        )
        trial_loss, _trial_gradient, _trial_normal, trial_diagnostics = (
            normal_equations(
                opcodes, operands, constants, lengths, X, target, trial
            )
        )
        actual = losses - trial_loss
        gain = jnp.where(predicted > 0, actual / predicted, -jnp.inf)
        trial_loss = jnp.where(solve_ok, trial_loss, jnp.inf)
        return (
            losses,
            gradient,
            normal,
            trial_loss,
            trial,
            step,
            predicted,
            actual,
            gain,
            diagnostics,
            trial_diagnostics,
        )

    def full_refine(
        opcodes,
        operands,
        constants,
        lengths,
        X_train,
        y_train,
        X_validation,
        y_validation,
        parameters,
    ):
        losses, gradient, normal, diagnostics = normal_equations(
            opcodes,
            operands,
            constants,
            lengths,
            X_train,
            y_train,
            parameters,
        )
        state = (
            parameters,
            losses,
            gradient,
            normal,
            jnp.full((programs,), damping, dtype=parameters.dtype),
            jnp.full((programs,), 2.0, dtype=parameters.dtype),
        )

        def body(_iteration, state):
            parameters, losses, gradient, normal, damping_state, multiplier = state
            symmetric = 0.5 * (normal + jnp.swapaxes(normal, -1, -2))
            if diagonal_scaling:
                diagonal = jnp.maximum(
                    jnp.abs(jnp.diagonal(symmetric, axis1=-2, axis2=-1)),
                    scale_floor,
                )
            else:
                diagonal = jnp.ones_like(gradient)
            system = symmetric + damping_state[:, None, None] * jax.vmap(
                jnp.diag
            )(diagonal)
            step = jnp.linalg.solve(system, -gradient[..., None])[..., 0]
            solve_ok = jnp.all(jnp.isfinite(step), axis=1)
            step = jnp.where(solve_ok[:, None], step, 0.0)
            norm = jnp.linalg.norm(step, axis=1)
            step = step * jnp.minimum(
                1.0,
                max_step_norm / (norm + jnp.finfo(parameters.dtype).eps),
            )[:, None]
            trial_parameters = jnp.clip(
                parameters + step,
                -max_abs_parameter,
                max_abs_parameter,
            )
            trial_loss, trial_gradient, trial_normal, _trial_diagnostics = (
                normal_equations(
                    opcodes,
                    operands,
                    constants,
                    lengths,
                    X_train,
                    y_train,
                    trial_parameters,
                )
            )
            predicted = -(
                jnp.sum(gradient * step, axis=1)
                + 0.5
                * jnp.einsum("pi,pij,pj->p", step, symmetric, step)
            )
            actual = losses - trial_loss
            gain = jnp.where(predicted > 0, actual / predicted, -jnp.inf)
            accepted = (
                solve_ok
                & jnp.isfinite(trial_loss)
                & (actual > 0)
                & (gain > acceptance_threshold)
            )
            parameters = jnp.where(
                accepted[:, None], trial_parameters, parameters
            )
            losses = jnp.where(accepted, trial_loss, losses)
            gradient = jnp.where(
                accepted[:, None], trial_gradient, gradient
            )
            normal = jnp.where(
                accepted[:, None, None], trial_normal, normal
            )
            factor = jnp.clip(
                1.0 - (2.0 * gain - 1.0) ** 3,
                1.0 / 3.0,
                0.95,
            )
            damping_state = jnp.where(
                accepted,
                jnp.maximum(damping_state * factor, 1e-12),
                jnp.minimum(damping_state * multiplier, 1e12),
            )
            multiplier = jnp.where(
                accepted,
                2.0,
                jnp.minimum(multiplier * 2.0, 1e6),
            )
            return (
                parameters,
                losses,
                gradient,
                normal,
                damping_state,
                multiplier,
            )

        state = jax.lax.fori_loop(0, int(full_steps), body, state)
        fitted_parameters, train_loss = state[0], state[1]
        validation_loss, _gradient, _normal, validation_diagnostics = (
            normal_equations(
                opcodes,
                operands,
                constants,
                lengths,
                X_validation,
                y_validation,
                fitted_parameters,
            )
        )
        return (
            fitted_parameters,
            train_loss,
            validation_loss,
            diagnostics,
            validation_diagnostics,
        )

    one_step_jit = jax.jit(one_step)
    full_jit = jax.jit(full_refine)
    started = time.perf_counter()
    one_compiled = one_step_jit.lower(*example.one_step_arguments()).compile()
    one_compile_seconds = time.perf_counter() - started
    started = time.perf_counter()
    full_compiled = full_jit.lower(*example.full_arguments()).compile()
    full_compile_seconds = time.perf_counter() - started
    return JaxHeterogeneousRuntime(
        one_step=one_compiled,
        full_refine=full_compiled,
        one_step_compile_seconds=one_compile_seconds,
        full_refine_compile_seconds=full_compile_seconds,
        one_step_memory_analysis=_memory_analysis(one_compiled),
        full_refine_memory_analysis=_memory_analysis(full_compiled),
    )


def device_get_tuple(output) -> tuple[np.ndarray, ...]:
    import jax

    return tuple(np.asarray(jax.device_get(item)) for item in output)
