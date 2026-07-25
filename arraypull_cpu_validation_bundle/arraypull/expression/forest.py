"""Direct expression-forest runtime."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from typing import Any

import torch

from arraypull.expression.ir import ExpressionIR
from arraypull.runtime.diagnostics import FitResult, RefinementResult, ScoreDiagnostics, TopKResult
from arraypull.runtime.program import ExpressionProgram, _torch_eml_evaluate


LEAF_VARIABLE = 0
LEAF_ONE = 1
LEAF_PARAMETER = 2


def _as_device(device: str | torch.device | None, fallback: torch.device | None = None) -> torch.device | None:
    if device is not None:
        return torch.device(device)
    return fallback


def _normalize_depth(depth: int, leaf_count: int) -> int:
    depth = int(depth)
    if depth < 1:
        raise ValueError("depth must be positive")
    if leaf_count != (1 << depth):
        raise ValueError(f"expected {1 << depth} leaves for depth {depth}, got {leaf_count}")
    return depth


def _format_alpha(alpha: float) -> str:
    if float(alpha).is_integer():
        return str(int(alpha))
    return f"{float(alpha):.6g}"


@dataclasses.dataclass
class ExpressionForest:
    """Batch of same-signature expression programs.

    There are two supported layouts:

    - compact EML forests from :meth:`from_eml`, where callers pass ``X`` as
      ``[samples, variables]`` and parameters as ``[programs, slots]``;
    - the older direct leaves path from :meth:`balanced_eml`, where callers
      pass fully materialized leaves as ``[programs, leaves, samples]``.
    """

    ir: ExpressionIR
    programs: int
    program: ExpressionProgram
    leaf_types: torch.Tensor | None = None
    leaf_indices: torch.Tensor | None = None
    parameters: torch.Tensor | None = None
    variable_names: tuple[str, ...] = ()
    last_losses: torch.Tensor | None = None
    last_diagnostics: ScoreDiagnostics | None = None

    @classmethod
    def balanced_eml(
        cls,
        *,
        programs: int,
        depth: int,
        alpha: float = 0.01,
        device: str | torch.device | None = None,
        levels_per_kernel: int | None = None,
        memory_policy: str = "save_all",
    ) -> "ExpressionForest":
        ir = ExpressionIR.balanced_eml(depth, alpha=alpha)
        program = ExpressionProgram(
            ir,
            device=device,
            levels_per_kernel=levels_per_kernel,
            memory_policy=memory_policy,  # type: ignore[arg-type]
        )
        return cls(ir=ir, programs=int(programs), program=program)

    @classmethod
    def from_eml(
        cls,
        *,
        depth: int,
        leaf_types: torch.Tensor | Sequence[Sequence[int]],
        leaf_indices: torch.Tensor | Sequence[Sequence[int]],
        parameters: torch.Tensor | Sequence[Sequence[float]] | None = None,
        alpha: float = 0.01,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        variable_names: Sequence[str] | None = None,
    ) -> "ExpressionForest":
        """Build a compact homogeneous EML expression forest.

        ``leaf_types`` and ``leaf_indices`` are shaped ``[programs, 2**depth]``.
        Leaf type constants are exported as ``arraypull.LEAF_VARIABLE``,
        ``arraypull.LEAF_ONE``, and ``arraypull.LEAF_PARAMETER``.
        """
        leaf_types_t = torch.as_tensor(leaf_types, dtype=torch.int8)
        leaf_indices_t = torch.as_tensor(leaf_indices, dtype=torch.int16)
        if leaf_types_t.ndim != 2 or tuple(leaf_types_t.shape) != tuple(leaf_indices_t.shape):
            raise ValueError("leaf_types and leaf_indices must be same-shaped [programs, leaves] tensors")
        programs, leaf_count = map(int, leaf_types_t.shape)
        depth = _normalize_depth(depth, leaf_count)
        if parameters is None:
            parameter_mask = leaf_types_t == LEAF_PARAMETER
            slots = int(torch.max(torch.where(parameter_mask, leaf_indices_t, torch.zeros_like(leaf_indices_t))).item()) + 1 if bool(parameter_mask.any()) else 0
            parameters_t = torch.ones((programs, slots), dtype=dtype or torch.float32)
        else:
            parameters_t = torch.as_tensor(parameters, dtype=dtype)
            if parameters_t.ndim != 2 or int(parameters_t.shape[0]) != programs:
                raise ValueError("parameters must be [programs, parameter_slots]")
            if dtype is not None and parameters_t.dtype != dtype:
                parameters_t = parameters_t.to(dtype=dtype)
        target_device = _as_device(device, parameters_t.device)
        if target_device is not None:
            leaf_types_t = leaf_types_t.to(target_device)
            leaf_indices_t = leaf_indices_t.to(target_device)
            parameters_t = parameters_t.to(target_device)
        ir = ExpressionIR.balanced_eml(depth, alpha=alpha)
        program = ExpressionProgram(ir, device=target_device, levels_per_kernel=depth if depth <= 5 else 5)
        return cls(
            ir=ir,
            programs=programs,
            program=program,
            leaf_types=leaf_types_t.contiguous(),
            leaf_indices=leaf_indices_t.contiguous(),
            parameters=parameters_t.contiguous(),
            variable_names=tuple(variable_names or ()),
        )

    @property
    def compact(self) -> bool:
        return self.leaf_types is not None and self.leaf_indices is not None and self.parameters is not None

    @property
    def parameter_slots(self) -> int:
        return 0 if self.parameters is None else int(self.parameters.shape[1])

    def _flatten(self, leaves: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        if leaves.ndim != 3:
            raise ValueError(f"expected [programs, leaves, samples], got {tuple(leaves.shape)}")
        programs, leaf_count, samples = map(int, leaves.shape)
        if programs != self.programs:
            raise ValueError(f"expected {self.programs} programs, got {programs}")
        if leaf_count != self.ir.leaf_count:
            raise ValueError(f"expected {self.ir.leaf_count} leaves, got {leaf_count}")
        flattened = leaves.permute(1, 0, 2).contiguous().reshape(leaf_count, programs * samples)
        return flattened, (programs, samples)

    def _unflatten_grad(self, grad: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
        programs, samples = shape
        return grad.reshape(self.ir.leaf_count, programs, samples).permute(1, 0, 2).contiguous()

    def _parameters(self, parameters: torch.Tensor | None) -> torch.Tensor:
        if not self.compact:
            raise ValueError("this forest was constructed from materialized leaves and has no parameter slots")
        assert self.parameters is not None
        params = self.parameters if parameters is None else parameters
        if params.ndim != 2 or tuple(params.shape) != tuple(self.parameters.shape):
            raise ValueError(f"expected parameters shaped {tuple(self.parameters.shape)}, got {tuple(params.shape)}")
        return params

    def _instantiate_leaves(self, X: torch.Tensor, parameters: torch.Tensor) -> torch.Tensor:
        if not self.compact:
            raise ValueError("compact leaf metadata is required")
        assert self.leaf_types is not None and self.leaf_indices is not None
        if X.ndim != 2:
            raise ValueError(f"expected X shaped [samples, variables], got {tuple(X.shape)}")
        samples, variables = map(int, X.shape)
        leaves: list[torch.Tensor] = []
        for program_index in range(self.programs):
            row: list[torch.Tensor] = []
            for leaf in range(self.ir.leaf_count):
                leaf_type = int(self.leaf_types[program_index, leaf].detach().cpu())
                leaf_index = int(self.leaf_indices[program_index, leaf].detach().cpu())
                if leaf_type == LEAF_VARIABLE:
                    if leaf_index < 0 or leaf_index >= variables:
                        raise ValueError(f"variable leaf index {leaf_index} out of range for {variables} variables")
                    row.append(X[:, leaf_index])
                elif leaf_type == LEAF_ONE:
                    row.append(torch.ones((samples,), dtype=X.dtype, device=X.device))
                elif leaf_type == LEAF_PARAMETER:
                    if leaf_index < 0 or leaf_index >= int(parameters.shape[1]):
                        raise ValueError(f"parameter leaf index {leaf_index} out of range")
                    row.append(parameters[program_index, leaf_index].expand(samples))
                else:
                    raise ValueError(f"unknown leaf type {leaf_type}")
            leaves.append(torch.stack(row, dim=0))
        return torch.stack(leaves, dim=0)

    def _compact_evaluate_reference(self, X: torch.Tensor, parameters: torch.Tensor) -> torch.Tensor:
        leaves = self._instantiate_leaves(X, parameters)
        flattened, shape = self._flatten(leaves)
        return self.program.evaluate(flattened).reshape(shape)

    def _compact_mse_and_grad_reference(
        self,
        X: torch.Tensor,
        target: torch.Tensor,
        parameters: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, ScoreDiagnostics]:
        params = parameters.detach().clone().requires_grad_(True)
        leaves = self._instantiate_leaves(X, params)
        losses: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []
        invalid_fractions: list[torch.Tensor] = []
        zero = torch.zeros((), dtype=X.dtype, device=X.device)
        for program_index in range(self.programs):
            prediction = _torch_eml_evaluate(leaves[program_index], int(self.ir.depth or 0), float(self.ir.alpha))
            finite = torch.isfinite(prediction) & torch.isfinite(target)
            if bool(torch.all(finite).detach().cpu()):
                loss = ((prediction - target) ** 2).mean()
                grad = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)[0]
                losses.append(loss.detach())
                gradients.append(grad[program_index].detach() if grad is not None else torch.zeros_like(params[program_index]))
                invalid_fractions.append(zero)
            else:
                losses.append(torch.full((), float("inf"), dtype=X.dtype, device=X.device))
                gradients.append(torch.zeros_like(params[program_index]))
                invalid_fractions.append((~finite).to(X.dtype).mean())
        loss_tensor = torch.stack(losses)
        grad_tensor = torch.stack(gradients)
        invalid = torch.stack(invalid_fractions)
        diagnostics = ScoreDiagnostics(invalid, invalid.clone(), torch.zeros_like(invalid))
        return loss_tensor, grad_tensor, diagnostics

    def evaluate(self, inputs: torch.Tensor, parameters: torch.Tensor | None = None) -> torch.Tensor:
        if self.compact:
            params = self._parameters(parameters).to(device=inputs.device, dtype=inputs.dtype)
            return self._compact_evaluate_reference(inputs, params)
        flattened, shape = self._flatten(inputs)
        values = self.program.evaluate(flattened)
        return values.reshape(shape)

    def linearize(
        self,
        X: torch.Tensor,
        parameters: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]]:
        if not self.compact:
            flattened, shape = self._flatten(X)
            values, pullback = self.program.linearize(flattened)

            def materialized_pullback(cotangent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                grad, _ = pullback(cotangent.reshape(-1))
                return self._unflatten_grad(grad, shape), torch.empty((self.programs, 0), device=X.device, dtype=X.dtype)

            return values.reshape(shape), materialized_pullback

        params = self._parameters(parameters).to(device=X.device, dtype=X.dtype)
        values = self.evaluate(X, params)

        def compact_pullback(cotangent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            if cotangent.shape != values.shape:
                raise ValueError(f"expected cotangent shape {tuple(values.shape)}, got {tuple(cotangent.shape)}")
            leaves = self._instantiate_leaves(X, params)
            flat, shape = self._flatten(leaves)
            _, leaf_pullback = self.program.linearize(flat)
            leaf_grad, _ = leaf_pullback(cotangent.reshape(-1))
            leaf_grad = self._unflatten_grad(leaf_grad, shape)
            grad_X = torch.zeros_like(X)
            grad_params = torch.zeros_like(params)
            assert self.leaf_types is not None and self.leaf_indices is not None
            for p in range(self.programs):
                for leaf in range(self.ir.leaf_count):
                    leaf_type = int(self.leaf_types[p, leaf].detach().cpu())
                    leaf_index = int(self.leaf_indices[p, leaf].detach().cpu())
                    if leaf_type == LEAF_VARIABLE:
                        grad_X[:, leaf_index] += leaf_grad[p, leaf]
                    elif leaf_type == LEAF_PARAMETER:
                        grad_params[p, leaf_index] += leaf_grad[p, leaf].sum()
            return grad_X, grad_params

        return values, compact_pullback

    def mse_and_grad(
        self,
        inputs: torch.Tensor,
        target: torch.Tensor,
        parameters: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.compact:
            flattened, shape = self._flatten(inputs)
            programs, samples = shape
            values, pullback = self.program.linearize(flattened)
            predictions = values.reshape(programs, samples)
            if target.ndim == 1:
                target = target.unsqueeze(0)
            residual = predictions - target
            losses = (residual * residual).mean(dim=1)
            cotangent = (2.0 / float(samples)) * residual.reshape(-1)
            grad_flat, _ = pullback(cotangent)
            self.last_losses = losses.detach()
            self.last_diagnostics = None
            return losses, self._unflatten_grad(grad_flat, shape)

        params = self._parameters(parameters).to(device=inputs.device, dtype=inputs.dtype)
        if target.ndim != 1:
            raise ValueError(f"compact forest target must be [samples], got {tuple(target.shape)}")
        target = target.to(device=inputs.device, dtype=inputs.dtype)
        if inputs.is_cuda and inputs.dtype in (torch.float32, torch.float64) and int(self.ir.depth or 0) <= 5:
            from arraypull.kernels.fused_loss_grad import fused_eml_forest_mse_and_grad

            losses, gradients, invalid, domain, overflow = fused_eml_forest_mse_and_grad(
                inputs,
                target,
                self.leaf_types.to(inputs.device),  # type: ignore[union-attr]
                self.leaf_indices.to(inputs.device),  # type: ignore[union-attr]
                params,
                depth=int(self.ir.depth or 0),
                alpha=float(self.ir.alpha),
            )
            diagnostics = ScoreDiagnostics(invalid, domain, overflow)
        else:
            losses, gradients, diagnostics = self._compact_mse_and_grad_reference(inputs, target, params)
        self.last_losses = losses.detach()
        self.last_diagnostics = diagnostics
        return losses, gradients

    def normal_equations(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        parameters: torch.Tensor | None = None,
        *,
        implementation: str = "auto",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, ScoreDiagnostics]:
        """Return per-expression ``0.5*MSE``, ``J^T r``, and ``J^T J``.

        The derivative is with respect to compact EML parameter slots.  Strict
        domain semantics match the direct scorer: any invalid sample rejects
        the corresponding expression.
        """
        if not self.compact:
            raise NotImplementedError("normal equations are implemented for compact EML forests")
        params = self._parameters(parameters).to(device=X.device, dtype=X.dtype)
        if y.ndim != 1:
            raise ValueError(f"compact forest target must be [samples], got {tuple(y.shape)}")
        from arraypull.kernels.fused_normal_equations import eml_forest_normal_equations

        losses, gradient, normal_matrix, diagnostics = eml_forest_normal_equations(
            X,
            y.to(device=X.device, dtype=X.dtype),
            self.leaf_types.to(X.device),  # type: ignore[union-attr]
            self.leaf_indices.to(X.device),  # type: ignore[union-attr]
            params,
            depth=int(self.ir.depth or 0),
            alpha=float(self.ir.alpha),
            implementation=implementation,
        )
        self.last_losses = losses.detach()
        self.last_diagnostics = diagnostics
        return losses, gradient, normal_matrix, diagnostics

    def score(self, X: torch.Tensor, y: torch.Tensor, parameters: torch.Tensor | None = None) -> torch.Tensor:
        losses, _ = self.mse_and_grad(X, y, parameters)
        return losses

    def fit(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        *,
        steps: int,
        optimizer: str = "adam",
        lr: float = 0.05,
        complexity_penalty: float = 0.0,
        parameters: torch.Tensor | None = None,
        **optimizer_options: Any,
    ) -> FitResult | RefinementResult:
        if not self.compact:
            raise NotImplementedError("fit is implemented for compact EML forests")
        optimizer_key = optimizer.lower()
        if optimizer_key in {"lm", "levenberg_marquardt"}:
            from arraypull.optim.levenberg_marquardt import fit_levenberg_marquardt

            return fit_levenberg_marquardt(
                self,
                X,
                y,
                steps=int(steps),
                parameters=parameters,
                complexity_penalty=complexity_penalty,
                **optimizer_options,
            )
        if optimizer_key == "auto":
            from arraypull.optim.auto import fit_auto

            return fit_auto(
                self,
                X,
                y,
                steps=int(steps),
                parameters=parameters,
                lr=lr,
                complexity_penalty=complexity_penalty,
                **optimizer_options,
            )
        if optimizer_key != "adam":
            raise NotImplementedError("supported compact EML optimizers are 'adam', 'levenberg_marquardt', and 'auto'")
        if optimizer_options:
            unknown = ", ".join(sorted(optimizer_options))
            raise TypeError(f"unsupported Adam optimizer options: {unknown}")
        params = self._parameters(parameters).to(device=X.device, dtype=X.dtype).clone()
        m = torch.zeros_like(params)
        v = torch.zeros_like(params)
        history: list[dict[str, float]] = []
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        losses = torch.full((self.programs,), float("inf"), dtype=X.dtype, device=X.device)
        for step in range(1, int(steps) + 1):
            losses, gradients = self.mse_and_grad(X, y, params)
            gradients = torch.where(torch.isfinite(gradients), gradients, torch.zeros_like(gradients))
            m = beta1 * m + (1.0 - beta1) * gradients
            v = beta2 * v + (1.0 - beta2) * gradients * gradients
            m_hat = m / (1.0 - beta1**step)
            v_hat = v / (1.0 - beta2**step)
            params = params - float(lr) * m_hat / (torch.sqrt(v_hat) + eps)
            if step == 1 or step == int(steps) or step % max(1, int(steps) // 10) == 0:
                penalized = losses + float(complexity_penalty) * self.complexity().to(losses.device, losses.dtype)
                history.append({"step": float(step), "best_loss": float(torch.min(penalized).detach().cpu())})
        losses, _ = self.mse_and_grad(X, y, params)
        penalized = losses + float(complexity_penalty) * self.complexity().to(losses.device, losses.dtype)
        best_index = int(torch.argmin(penalized).detach().cpu())
        self.parameters = params.detach()
        return FitResult(
            losses=losses.detach(),
            parameters=params.detach(),
            best_index=best_index,
            best_loss=float(losses[best_index].detach().cpu()),
            best_parameters=params[best_index].detach(),
            best_expression=self.render(best_index, parameters=params),
            history=history,
            diagnostics=self.last_diagnostics,
        )

    def search(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        *,
        generations: int = 1,
        constant_steps: int = 20,
        validation_data: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> FitResult:
        del generations
        result = self.fit(X, y, steps=constant_steps, **kwargs)
        if validation_data is not None:
            X_valid, y_valid = validation_data
            losses, _ = self.mse_and_grad(X_valid, y_valid, result.parameters)
            best_index = int(torch.argmin(losses).detach().cpu())
            result = dataclasses.replace(
                result,
                losses=losses.detach(),
                best_index=best_index,
                best_loss=float(losses[best_index].detach().cpu()),
                best_parameters=result.parameters[best_index].detach(),
                best_expression=self.render(best_index, parameters=result.parameters),
                diagnostics=self.last_diagnostics,
            )
        return result

    def complexity(self) -> torch.Tensor:
        return torch.full((self.programs,), float((1 << int(self.ir.depth or 0)) - 1 + self.ir.leaf_count))

    def static_interval_analysis(
        self,
        variable_bounds: torch.Tensor | Sequence[Sequence[float]],
        parameters: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Conservative interval propagation for compact EML log domains.

        ``variable_bounds`` is shaped ``[variables, 2]`` with lower/upper
        columns. A program is marked as a domain violator when any EML right
        operand has an interval lower bound ``<= 0``.
        """
        if not self.compact:
            raise NotImplementedError("static interval analysis is implemented for compact EML forests")
        assert self.leaf_types is not None and self.leaf_indices is not None
        params = self._parameters(parameters)
        bounds = torch.as_tensor(variable_bounds, dtype=params.dtype, device=params.device)
        if bounds.ndim != 2 or int(bounds.shape[1]) != 2:
            raise ValueError("variable_bounds must be [variables, 2]")
        lowers: list[torch.Tensor] = []
        uppers: list[torch.Tensor] = []
        violations: list[torch.Tensor] = []
        for program_index in range(self.programs):
            row_low: list[torch.Tensor] = []
            row_high: list[torch.Tensor] = []
            for leaf in range(self.ir.leaf_count):
                leaf_type = int(self.leaf_types[program_index, leaf].detach().cpu())
                leaf_index = int(self.leaf_indices[program_index, leaf].detach().cpu())
                if leaf_type == LEAF_VARIABLE:
                    row_low.append(bounds[leaf_index, 0])
                    row_high.append(bounds[leaf_index, 1])
                elif leaf_type == LEAF_ONE:
                    row_low.append(torch.ones((), dtype=params.dtype, device=params.device))
                    row_high.append(torch.ones((), dtype=params.dtype, device=params.device))
                elif leaf_type == LEAF_PARAMETER:
                    value = params[program_index, leaf_index]
                    row_low.append(value)
                    row_high.append(value)
                else:
                    row_low.append(torch.full((), float("nan"), dtype=params.dtype, device=params.device))
                    row_high.append(torch.full((), float("nan"), dtype=params.dtype, device=params.device))
            low = torch.stack(row_low)
            high = torch.stack(row_high)
            violation = torch.zeros((), dtype=torch.bool, device=params.device)
            for _ in range(int(self.ir.depth or 0)):
                left_low, left_high = low[0::2], high[0::2]
                right_low, right_high = low[1::2], high[1::2]
                violation = violation | torch.any(right_low <= 0)
                scaled_low = torch.minimum(float(self.ir.alpha) * left_low, float(self.ir.alpha) * left_high)
                scaled_high = torch.maximum(float(self.ir.alpha) * left_low, float(self.ir.alpha) * left_high)
                exp_low = torch.exp(scaled_low)
                exp_high = torch.exp(scaled_high)
                safe_right_low = torch.where(right_low > 0, right_low, torch.ones_like(right_low))
                safe_right_high = torch.where(right_high > 0, right_high, torch.ones_like(right_high))
                next_low = exp_low - torch.log(safe_right_high)
                next_high = exp_high - torch.log(safe_right_low)
                low = torch.where(right_low > 0, next_low, torch.full_like(next_low, float("-inf")))
                high = torch.where(right_low > 0, next_high, torch.full_like(next_high, float("inf")))
            lowers.append(low[0])
            uppers.append(high[0])
            violations.append(violation)
        lower = torch.stack(lowers)
        upper = torch.stack(uppers)
        domain_violation = torch.stack(violations)
        return {
            "lower": lower,
            "upper": upper,
            "domain_violation": domain_violation,
            "finite": torch.isfinite(lower) & torch.isfinite(upper),
        }

    def topk(self, k: int, complexity_penalty: float = 0.0) -> TopKResult:
        if self.last_losses is None:
            raise ValueError("call score, mse_and_grad, fit, or search before topk")
        scores = self.last_losses + float(complexity_penalty) * self.complexity().to(self.last_losses.device, self.last_losses.dtype)
        values, indices = torch.topk(scores, k=min(int(k), self.programs), largest=False)
        return TopKResult(indices=indices.detach(), losses=values.detach(), expressions=[self.render(int(i)) for i in indices.detach().cpu()])

    def simplify(self) -> list[str]:
        return [self.render(program_index) for program_index in range(self.programs)]

    def render(self, program_index: int, parameters: torch.Tensor | None = None) -> str:
        if not self.compact:
            return f"balanced_eml(depth={self.ir.depth}, program={program_index})"
        assert self.leaf_types is not None and self.leaf_indices is not None
        params = self.parameters if parameters is None else parameters
        program_index = int(program_index)
        names = self.variable_names
        leaves: list[str] = []
        for leaf in range(self.ir.leaf_count):
            leaf_type = int(self.leaf_types[program_index, leaf].detach().cpu())
            leaf_index = int(self.leaf_indices[program_index, leaf].detach().cpu())
            if leaf_type == LEAF_VARIABLE:
                leaves.append(names[leaf_index] if leaf_index < len(names) else f"x{leaf_index}")
            elif leaf_type == LEAF_ONE:
                leaves.append("1")
            elif leaf_type == LEAF_PARAMETER:
                if params is None:
                    leaves.append(f"theta{leaf_index}")
                else:
                    leaves.append(f"{float(params[program_index, leaf_index].detach().cpu()):.6g}")
            else:
                leaves.append("?")
        alpha = _format_alpha(float(self.ir.alpha))
        row = leaves
        while len(row) > 1:
            row = [f"(exp({alpha}*({row[i]})) - log({row[i + 1]}))" for i in range(0, len(row), 2)]
        return row[0]

    def to_metadata(self) -> dict[str, Any]:
        return {
            "programs": self.programs,
            "signature": self.ir.to_metadata(),
            "input_layout": "[samples, variables]" if self.compact else "[programs, leaves, samples]",
            "leaf_representation": "compact_eml" if self.compact else "materialized_leaves",
            "parameter_slots": self.parameter_slots,
            "compiled_kernel_grouping": "same topology_hash/operator_family/depth/dtype/device",
            "implemented_loss": "direct fused compact EML mse_and_grad" if self.compact else "mse_and_grad over predictions",
        }


@dataclasses.dataclass
class ExpressionForestCollection:
    """Depth-bucketed expression forest population."""

    forests: list[ExpressionForest]

    @property
    def programs(self) -> int:
        return sum(forest.programs for forest in self.forests)

    def mse_and_grad(self, X: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        results = [forest.mse_and_grad(X, y) for forest in self.forests]
        losses = torch.cat([item[0] for item in results], dim=0)
        gradients = torch.cat([item[1] for item in results], dim=0)
        return losses, gradients

    def fit(self, X: torch.Tensor, y: torch.Tensor, *, steps: int, **kwargs: Any) -> FitResult:
        results = [forest.fit(X, y, steps=steps, **kwargs) for forest in self.forests]
        best_bucket = min(range(len(results)), key=lambda idx: results[idx].best_loss)
        return results[best_bucket]

    def search(self, X: torch.Tensor, y: torch.Tensor, *, constant_steps: int = 20, **kwargs: Any) -> FitResult:
        return self.fit(X, y, steps=constant_steps, **kwargs)

    def simplify(self) -> list[str]:
        formulas: list[str] = []
        for forest in self.forests:
            formulas.extend(forest.simplify())
        return formulas


def random_eml_forest(
    *,
    population: int,
    depths: Sequence[int] | int,
    variables: int,
    constants_per_program: int,
    seed: int = 0,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    alpha: float = 0.01,
) -> ExpressionForest | ExpressionForestCollection:
    """Create a simple domain-aware random compact EML forest.

    The initializer biases right leaves toward positive constants or ``1`` so
    the first scoring call does not immediately reject every candidate.
    """
    depth_values = (int(depths),) if isinstance(depths, int) else tuple(int(d) for d in depths)
    if not depth_values:
        raise ValueError("at least one depth is required")
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    buckets: list[ExpressionForest] = []
    remaining = int(population)
    for bucket_index, depth in enumerate(depth_values):
        bucket_population = remaining if bucket_index == len(depth_values) - 1 else max(1, int(population) // len(depth_values))
        remaining -= bucket_population
        leaves = 1 << depth
        leaf_types = torch.empty((bucket_population, leaves), dtype=torch.int8)
        leaf_indices = torch.zeros((bucket_population, leaves), dtype=torch.int16)
        for leaf in range(leaves):
            if leaf % 2 == 1:
                choose_param = constants_per_program > 0 and bool(torch.randint(0, 2, (), generator=gen).item())
                leaf_types[:, leaf] = LEAF_PARAMETER if choose_param else LEAF_ONE
            else:
                choices = torch.randint(0, 2 + int(constants_per_program > 0), (bucket_population,), generator=gen)
                leaf_types[:, leaf] = torch.where(choices == 0, LEAF_VARIABLE, torch.where(choices == 1, LEAF_ONE, LEAF_PARAMETER)).to(torch.int8)
            for program_index in range(bucket_population):
                kind = int(leaf_types[program_index, leaf])
                if kind == LEAF_VARIABLE:
                    leaf_indices[program_index, leaf] = int(torch.randint(0, int(variables), (), generator=gen))
                elif kind == LEAF_PARAMETER:
                    leaf_indices[program_index, leaf] = int(torch.randint(0, int(constants_per_program), (), generator=gen))
        parameters = 1.2 + 0.2 * torch.rand((bucket_population, int(constants_per_program)), generator=gen, dtype=dtype)
        buckets.append(
            ExpressionForest.from_eml(
                depth=depth,
                leaf_types=leaf_types,
                leaf_indices=leaf_indices,
                parameters=parameters,
                alpha=alpha,
                device=device,
                dtype=dtype,
            )
        )
    return buckets[0] if len(buckets) == 1 else ExpressionForestCollection(buckets)


def score_and_grad(
    expressions: ExpressionForest | ExpressionForestCollection,
    X: torch.Tensor,
    y: torch.Tensor,
    parameters: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(expressions, ExpressionForestCollection):
        if parameters is not None:
            raise NotImplementedError("collection-wide external parameters are not implemented")
        return expressions.mse_and_grad(X, y)
    return expressions.mse_and_grad(X, y, parameters)
