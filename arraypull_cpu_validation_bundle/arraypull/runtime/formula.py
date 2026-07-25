"""Batched runtime for one native formula topology and many parameter sets."""

from __future__ import annotations

import dataclasses
from typing import Literal

import torch

from arraypull.expression.native_ir import NativeExpressionIR, Opcode
from arraypull.optim.lm_core import fit_batched_lm
from arraypull.runtime.diagnostics import RefinementResult, ScoreDiagnostics


DomainMode = Literal["strict", "protected"]
RobustLoss = Literal["linear", "huber", "soft_l1"]


def _expand_target(target: torch.Tensor, fits: int, samples: int) -> torch.Tensor:
    if target.ndim == 1 and int(target.shape[0]) == samples:
        return target.unsqueeze(0).expand(fits, samples)
    if target.ndim == 2 and tuple(target.shape) == (fits, samples):
        return target
    raise ValueError(f"target must be [{samples}] or [{fits}, {samples}], got {tuple(target.shape)}")


def _loss_terms(
    residual: torch.Tensor,
    *,
    loss: RobustLoss,
    f_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if f_scale <= 0:
        raise ValueError("f_scale must be positive")
    if loss == "linear":
        return 0.5 * residual * residual, residual, torch.ones_like(residual)
    scale = torch.as_tensor(float(f_scale), device=residual.device, dtype=residual.dtype)
    absolute = torch.abs(residual)
    if loss == "huber":
        inside = absolute <= scale
        objective = torch.where(inside, 0.5 * residual * residual, scale * (absolute - 0.5 * scale))
        psi = torch.where(inside, residual, scale * torch.sign(residual))
        weight = torch.where(inside, torch.ones_like(residual), scale / torch.clamp(absolute, min=torch.finfo(residual.dtype).eps))
        return objective, psi, weight
    if loss == "soft_l1":
        scaled = residual / scale
        root = torch.sqrt(1.0 + scaled * scaled)
        objective = scale * scale * (root - 1.0)
        psi = residual / root
        return objective, psi, 1.0 / root
    raise ValueError("loss must be 'linear', 'huber', or 'soft_l1'")


@dataclasses.dataclass
class FormulaProgram:
    """A static native expression evaluated for a batch of parameter vectors.

    This implementation is the correctness and usability tier. It uses
    vectorized PyTorch forward-mode propagation and explicitly materializes the
    root Jacobian. It must not be reported as a fused ArrayPull kernel.
    """

    ir: NativeExpressionIR
    parameters: torch.Tensor
    domain_mode: DomainMode = "strict"
    protection_epsilon: float = 1e-8
    last_losses: torch.Tensor | None = None
    last_diagnostics: ScoreDiagnostics | None = None
    _compiled_provider_cache: dict[tuple[object, ...], object] = dataclasses.field(
        default_factory=dict,
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        if self.parameters.ndim != 2:
            raise ValueError("parameters must be [fits, parameter_count]")
        if int(self.parameters.shape[1]) != self.ir.parameter_count:
            raise ValueError(
                f"expected {self.ir.parameter_count} parameters per fit, got {int(self.parameters.shape[1])}"
            )
        if self.domain_mode not in {"strict", "protected"}:
            raise ValueError("domain_mode must be 'strict' or 'protected'")
        if self.protection_epsilon <= 0:
            raise ValueError("protection_epsilon must be positive")

    @property
    def fits(self) -> int:
        return int(self.parameters.shape[0])

    @property
    def parameter_count(self) -> int:
        return self.ir.parameter_count

    @property
    def execution_kind(self) -> str:
        return "materialized_forward_mode"

    def _parameters(self, parameters: torch.Tensor | None, X: torch.Tensor) -> torch.Tensor:
        candidate = self.parameters if parameters is None else parameters
        if tuple(candidate.shape) != tuple(self.parameters.shape):
            raise ValueError(f"expected parameters shaped {tuple(self.parameters.shape)}, got {tuple(candidate.shape)}")
        return candidate.to(device=X.device, dtype=X.dtype)

    def _evaluate_with_jacobian(
        self,
        X: torch.Tensor,
        parameters: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, ScoreDiagnostics]:
        if X.ndim != 2 or int(X.shape[1]) != self.ir.variable_count:
            raise ValueError(
                f"X must be [samples, {self.ir.variable_count}], got {tuple(X.shape)}"
            )
        fits = int(parameters.shape[0])
        samples = int(X.shape[0])
        parameter_count = int(parameters.shape[1])
        max_abs = float(torch.finfo(X.dtype).max)
        zeros_value = torch.zeros((fits, samples), device=X.device, dtype=X.dtype)
        zeros_derivative = torch.zeros((fits, samples, parameter_count), device=X.device, dtype=X.dtype)
        values: list[torch.Tensor] = []
        derivatives: list[torch.Tensor] = []
        validities: list[torch.Tensor] = []
        domains: list[torch.Tensor] = []
        overflows: list[torch.Tensor] = []

        for node in self.ir.nodes:
            if node.opcode == Opcode.VARIABLE:
                value = X[:, node.index].unsqueeze(0).expand(fits, samples)
                derivative = zeros_derivative
                domain = torch.zeros_like(value, dtype=torch.bool)
            elif node.opcode == Opcode.PARAMETER:
                value = parameters[:, node.index].unsqueeze(1).expand(fits, samples)
                if parameter_count:
                    slots = torch.arange(parameter_count, device=X.device)
                    derivative = (slots == node.index).to(X.dtype).reshape(1, 1, parameter_count).expand(fits, samples, -1)
                else:
                    derivative = zeros_derivative
                domain = torch.zeros_like(value, dtype=torch.bool)
            elif node.opcode == Opcode.CONSTANT:
                value = torch.full_like(zeros_value, float(node.value))
                derivative = zeros_derivative
                domain = torch.zeros_like(value, dtype=torch.bool)
            elif node.opcode == Opcode.NEG:
                value = -values[node.lhs]
                derivative = -derivatives[node.lhs]
                domain = domains[node.lhs]
            elif node.opcode == Opcode.SQUARE:
                source = values[node.lhs]
                value = source * source
                derivative = 2.0 * source.unsqueeze(-1) * derivatives[node.lhs]
                domain = domains[node.lhs]
            elif node.opcode == Opcode.EXP:
                source = values[node.lhs]
                value = torch.exp(source)
                derivative = value.unsqueeze(-1) * derivatives[node.lhs]
                domain = domains[node.lhs]
            elif node.opcode == Opcode.LOG:
                source = values[node.lhs]
                violation = source <= 0
                if self.domain_mode == "protected":
                    safe_source = torch.abs(source) + float(self.protection_epsilon)
                else:
                    safe_source = torch.where(source > 0, source, torch.ones_like(source))
                value = torch.log(safe_source)
                derivative = derivatives[node.lhs] / safe_source.unsqueeze(-1)
                if self.domain_mode == "protected":
                    derivative = torch.sign(source).unsqueeze(-1) * derivative
                domain = domains[node.lhs] | violation
            elif node.opcode in {Opcode.SIN, Opcode.COS}:
                source = values[node.lhs]
                if node.opcode == Opcode.SIN:
                    value = torch.sin(source)
                    derivative = torch.cos(source).unsqueeze(-1) * derivatives[node.lhs]
                else:
                    value = torch.cos(source)
                    derivative = -torch.sin(source).unsqueeze(-1) * derivatives[node.lhs]
                domain = domains[node.lhs]
            else:
                left = values[node.lhs]
                right = values[node.rhs]
                left_derivative = derivatives[node.lhs]
                right_derivative = derivatives[node.rhs]
                domain = domains[node.lhs] | domains[node.rhs]
                if node.opcode == Opcode.ADD:
                    value = left + right
                    derivative = left_derivative + right_derivative
                elif node.opcode == Opcode.SUB:
                    value = left - right
                    derivative = left_derivative - right_derivative
                elif node.opcode == Opcode.MUL:
                    value = left * right
                    derivative = right.unsqueeze(-1) * left_derivative + left.unsqueeze(-1) * right_derivative
                elif node.opcode == Opcode.DIV:
                    violation = right == 0
                    if self.domain_mode == "protected":
                        sign = torch.where(right < 0, -torch.ones_like(right), torch.ones_like(right))
                        safe_right = sign * torch.clamp(torch.abs(right), min=float(self.protection_epsilon))
                    else:
                        safe_right = torch.where(right != 0, right, torch.ones_like(right))
                    value = left / safe_right
                    derivative = (
                        safe_right.unsqueeze(-1) * left_derivative
                        - left.unsqueeze(-1) * right_derivative
                    ) / (safe_right * safe_right).unsqueeze(-1)
                    domain = domain | violation
                else:  # pragma: no cover - IR validation prevents this branch.
                    raise AssertionError(f"unsupported opcode {node.opcode}")

            finite_value = torch.isfinite(value) & (torch.abs(value) < max_abs)
            finite_derivative = torch.all(
                torch.isfinite(derivative)
                & (torch.abs(derivative) < max_abs),
                dim=-1,
            )
            finite = finite_value & finite_derivative
            inherited_valid = (
                torch.ones_like(finite)
                if node.opcode in {Opcode.VARIABLE, Opcode.PARAMETER, Opcode.CONSTANT}
                else validities[node.lhs]
            )
            if node.opcode in {Opcode.ADD, Opcode.SUB, Opcode.MUL, Opcode.DIV}:
                inherited_valid = inherited_valid & validities[node.rhs]
            strict_domain_valid = (~domain) if self.domain_mode == "strict" else torch.ones_like(domain)
            valid = inherited_valid & strict_domain_valid & finite
            overflow = (~finite)
            if node.opcode not in {Opcode.VARIABLE, Opcode.PARAMETER, Opcode.CONSTANT}:
                overflow = overflow | overflows[node.lhs]
            if node.opcode in {Opcode.ADD, Opcode.SUB, Opcode.MUL, Opcode.DIV}:
                overflow = overflow | overflows[node.rhs]
            values.append(torch.where(valid, value, torch.zeros_like(value)))
            derivatives.append(torch.where(valid.unsqueeze(-1), derivative, torch.zeros_like(derivative)))
            validities.append(valid)
            domains.append(domain)
            overflows.append(overflow)

        root = self.ir.root
        invalid_fraction = torch.mean((~validities[root]).to(X.dtype), dim=1)
        domain_fraction = torch.mean(domains[root].to(X.dtype), dim=1)
        overflow_fraction = torch.mean(overflows[root].to(X.dtype), dim=1)
        diagnostics = ScoreDiagnostics(invalid_fraction, domain_fraction, overflow_fraction)
        return values[root], derivatives[root], diagnostics

    def evaluate(
        self,
        X: torch.Tensor,
        parameters: torch.Tensor | None = None,
    ) -> torch.Tensor:
        params = self._parameters(parameters, X)
        values, _jacobian, diagnostics = self._evaluate_with_jacobian(X, params)
        self.last_diagnostics = diagnostics
        return values

    def _normal_equations_pure(
        self,
        X: torch.Tensor,
        target: torch.Tensor,
        parameters: torch.Tensor | None = None,
        *,
        loss: RobustLoss = "linear",
        f_scale: float = 1.0,
        accumulation_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, ScoreDiagnostics]:
        params = self._parameters(parameters, X)
        values, jacobian, diagnostics = self._evaluate_with_jacobian(X, params)
        fits, samples = map(int, values.shape)
        target_rows = _expand_target(target.to(device=X.device, dtype=X.dtype), fits, samples)
        finite_target = torch.isfinite(target_rows)
        valid = finite_target & (diagnostics.invalid_fraction[:, None] == 0)
        residual = torch.where(valid, values - target_rows, torch.zeros_like(values))
        objective, psi, weight = _loss_terms(residual, loss=loss, f_scale=float(f_scale))
        reduction_dtype = accumulation_dtype or X.dtype
        jacobian_reduce = jacobian.to(reduction_dtype)
        psi_reduce = psi.to(reduction_dtype)
        weight_reduce = weight.to(reduction_dtype)
        objective_reduce = objective.to(reduction_dtype)
        losses = torch.mean(objective_reduce, dim=1)
        gradient = torch.einsum("pn,pnk->pk", psi_reduce, jacobian_reduce) / float(samples)
        normal = torch.einsum(
            "pn,pni,pnj->pij",
            weight_reduce,
            jacobian_reduce,
            jacobian_reduce,
        ) / float(samples)
        if reduction_dtype != X.dtype:
            losses = losses.to(X.dtype)
            gradient = gradient.to(X.dtype)
            normal = normal.to(X.dtype)
        invalid_target = torch.mean((~finite_target).to(X.dtype), dim=1)
        invalid_fraction = torch.maximum(diagnostics.invalid_fraction, invalid_target)
        diagnostics = ScoreDiagnostics(
            invalid_fraction,
            diagnostics.domain_violation_fraction,
            diagnostics.overflow_fraction,
        )
        statistics_finite = (
            torch.isfinite(losses)
            & torch.all(torch.isfinite(gradient), dim=1)
            & torch.all(torch.isfinite(normal), dim=(1, 2))
        )
        statistics_overflow = ~statistics_finite
        diagnostics = ScoreDiagnostics(
            torch.where(
                statistics_overflow,
                torch.ones_like(diagnostics.invalid_fraction),
                diagnostics.invalid_fraction,
            ),
            diagnostics.domain_violation_fraction,
            torch.where(
                statistics_overflow,
                torch.ones_like(diagnostics.overflow_fraction),
                diagnostics.overflow_fraction,
            ),
        )
        rejected = (diagnostics.invalid_fraction > 0) | statistics_overflow
        losses = torch.where(rejected, torch.full_like(losses, float("inf")), losses)
        gradient = torch.where(rejected[:, None], torch.zeros_like(gradient), gradient)
        normal = torch.where(rejected[:, None, None], torch.zeros_like(normal), normal)
        return losses, gradient, normal, diagnostics

    def normal_equations(
        self,
        X: torch.Tensor,
        target: torch.Tensor,
        parameters: torch.Tensor | None = None,
        *,
        loss: RobustLoss = "linear",
        f_scale: float = 1.0,
        accumulation_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, ScoreDiagnostics]:
        params = self._parameters(parameters, X)
        result = self._normal_equations_pure(
            X,
            target,
            params,
            loss=loss,
            f_scale=float(f_scale),
            accumulation_dtype=accumulation_dtype,
        )
        self.last_losses = result[0].detach()
        self.last_diagnostics = result[3]
        return result

    def fit(
        self,
        X: torch.Tensor,
        target: torch.Tensor,
        *,
        steps: int = 32,
        parameters: torch.Tensor | None = None,
        loss: RobustLoss = "linear",
        f_scale: float = 1.0,
        accumulation_dtype: torch.dtype | None = None,
        implementation: Literal["eager", "torch_compile"] = "eager",
        **lm_options,
    ) -> RefinementResult:
        params = self._parameters(parameters, X)
        if implementation == "eager":
            provider = lambda candidate: self._normal_equations_pure(
                X,
                target,
                candidate,
                loss=loss,
                f_scale=float(f_scale),
                accumulation_dtype=accumulation_dtype,
            )
        elif implementation == "torch_compile":
            cache_key = (
                int(X.data_ptr()),
                int(target.data_ptr()),
                tuple(X.shape),
                tuple(target.shape),
                str(X.dtype),
                loss,
                float(f_scale),
                str(accumulation_dtype),
            )
            compiled_provider = self._compiled_provider_cache.get(cache_key)
            if compiled_provider is None:
                def tensor_provider(candidate: torch.Tensor):
                    result = self._normal_equations_pure(
                        X,
                        target,
                        candidate,
                        loss=loss,
                        f_scale=float(f_scale),
                        accumulation_dtype=accumulation_dtype,
                    )
                    return (
                        result[0],
                        result[1],
                        result[2],
                        result[3].invalid_fraction,
                        result[3].domain_violation_fraction,
                        result[3].overflow_fraction,
                    )

                compiled_provider = torch.compile(tensor_provider, fullgraph=True)
                self._compiled_provider_cache[cache_key] = compiled_provider

            def provider(candidate: torch.Tensor):
                assert callable(compiled_provider)
                tensors = compiled_provider(candidate)
                return tensors[0], tensors[1], tensors[2], ScoreDiagnostics(tensors[3], tensors[4], tensors[5])
        else:
            raise ValueError("implementation must be 'eager' or 'torch_compile'")
        core = fit_batched_lm(
            params,
            provider,
            steps=int(steps),
            **lm_options,
        )
        self.parameters = core.parameters
        self.last_losses = core.losses
        self.last_diagnostics = core.diagnostics
        finite_losses = torch.where(
            torch.isfinite(core.losses),
            core.losses,
            torch.full_like(core.losses, float("inf")),
        )
        best_index = int(torch.argmin(finite_losses).detach().cpu())
        best_values = core.parameters[best_index].detach().cpu().tolist()
        return RefinementResult(
            losses=core.losses,
            parameters=core.parameters,
            converged=core.converged,
            invalid=core.invalid,
            damping=core.damping,
            accepted_steps=core.accepted_steps,
            rejected_steps=core.rejected_steps,
            gradient_norm=core.gradient_norm,
            step_norm=core.step_norm,
            method="levenberg_marquardt",
            history=core.history,
            diagnostics=core.diagnostics,
            condition_number=core.condition_number,
            effective_rank=core.effective_rank,
            gain_ratio=core.gain_ratio,
            solve_failures=core.solve_failures,
            normal_equation_implementation=(
                self.execution_kind
                if implementation == "eager"
                else "torch_compile_materialized_forward_mode"
            ),
            best_index=best_index,
            best_loss=float(core.losses[best_index].detach().cpu()),
            best_parameters=core.parameters[best_index],
            best_expression=self.ir.render(best_values),
        )

    def to_sympy(self, parameters: torch.Tensor | None = None, fit_index: int | None = None):
        from arraypull.integrations.sympy import native_ir_to_sympy

        values = None
        if fit_index is not None:
            candidate = self.parameters if parameters is None else parameters
            values = candidate[int(fit_index)].detach().cpu().tolist()
        return native_ir_to_sympy(self.ir, parameter_values=values)

    def to_metadata(self) -> dict[str, object]:
        return {
            "ir": self.ir.to_metadata(),
            "fits": self.fits,
            "dtype": str(self.parameters.dtype),
            "device": str(self.parameters.device),
            "domain_mode": self.domain_mode,
            "execution_kind": self.execution_kind,
            "fused": False,
        }


def compile_formula(
    expression: NativeExpressionIR,
    *,
    parameters: torch.Tensor,
    domain_mode: DomainMode = "strict",
    protection_epsilon: float = 1e-8,
) -> FormulaProgram:
    """Create a batched native formula program from validated IR."""
    if not isinstance(expression, NativeExpressionIR):
        raise TypeError("compile_formula expects a NativeExpressionIR")
    return FormulaProgram(
        ir=expression,
        parameters=parameters,
        domain_mode=domain_mode,
        protection_epsilon=float(protection_epsilon),
    )


def compile_sympy(
    expression,
    *,
    variables,
    parameter_symbols,
    parameters: torch.Tensor,
    domain_mode: DomainMode = "strict",
    protection_epsilon: float = 1e-8,
) -> FormulaProgram:
    """Compile a supported SymPy expression to the native formula runtime."""
    from arraypull.integrations.sympy import native_ir_from_sympy

    ir = native_ir_from_sympy(
        expression,
        variables=variables,
        parameters=parameter_symbols,
    )
    return compile_formula(
        ir,
        parameters=parameters,
        domain_mode=domain_mode,
        protection_epsilon=float(protection_epsilon),
    )
