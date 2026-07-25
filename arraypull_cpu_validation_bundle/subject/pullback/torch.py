"""PyTorch pull-through backend for Pullback.

The module is optional: importing :mod:`pullback` itself remains NumPy-only.
Importing ``pullback.torch`` activates a PyTorch-native path with three execution
modes for the EML primitive ``exp(x) - log(y)``:

* eager autograd uses one transformable ``autograd.Function`` node;
* ``torch.func`` uses explicit JVP, VJP, and generated vmap rules;
* ``torch.compile`` sees a transparent ATen decomposition, allowing Inductor to
  fuse EML with surrounding work instead of preserving an opaque graph break.

The same module exposes reusable bidirectional linearizations and a matrix-free
Levenberg-Marquardt solver.  No dense Jacobian is formed: conjugate gradients
consume ``J @ v`` and ``J.T @ w`` products.  A VJP-probed Hutchinson estimator
can construct a positive diagonal preconditioner without materializing ``J``.
"""

from __future__ import annotations

import functools
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

try:
    import torch
    from torch import Tensor
except ImportError as exc:  # pragma: no cover - exercised only without extra
    raise ImportError(
        "pullback.torch requires PyTorch. Install with `pip install -e .[torch]`."
    ) from exc


# ---------------------------------------------------------------------------
# EML operator: dispatcher contract + transform-compatible public wrapper
# ---------------------------------------------------------------------------

def _coerce_pair(x: Any, y: Any) -> tuple[Tensor, Tensor]:
    if not isinstance(x, Tensor) and not isinstance(y, Tensor):
        x = torch.as_tensor(x, dtype=torch.get_default_dtype())
        y = torch.as_tensor(y, dtype=x.dtype, device=x.device)
    elif isinstance(x, Tensor) and not isinstance(y, Tensor):
        y = torch.as_tensor(y, device=x.device, dtype=x.dtype)
    elif isinstance(y, Tensor) and not isinstance(x, Tensor):
        x = torch.as_tensor(x, device=y.device, dtype=y.dtype)

    assert isinstance(x, Tensor) and isinstance(y, Tensor)
    if x.device != y.device:
        raise ValueError(f"EML inputs must share a device; got {x.device} and {y.device}")

    dtype = torch.promote_types(x.dtype, y.dtype)
    if not dtype.is_floating_point:
        dtype = torch.get_default_dtype()
    if x.dtype != dtype:
        x = x.to(dtype=dtype)
    if y.dtype != dtype:
        y = y.to(dtype=dtype)
    return x, y


def eml_reference(x: Any, y: Any) -> Tensor:
    """Transparent ATen definition used as the compiler decomposition."""
    x, y = _coerce_pair(x, y)
    return torch.exp(x) - torch.log(y)


def _validate_eml_inputs(x: Tensor, y: Tensor) -> None:
    if x.device != y.device:
        raise RuntimeError("EML inputs must be on the same device")
    if x.dtype != y.dtype:
        raise RuntimeError("EML dispatcher inputs must have the same dtype")
    if not x.dtype.is_floating_point:
        raise RuntimeError("EML supports floating-point tensors")


@torch.library.custom_op("pullback::eml_raw", mutates_args=())
def _eml_raw(x: Tensor, y: Tensor) -> Tensor:
    """Forward-only dispatcher kernel used inside the transform shim."""
    _validate_eml_inputs(x, y)
    return torch.exp(x) - torch.log(y)


@_eml_raw.register_fake
def _eml_raw_fake(x: Tensor, y: Tensor) -> Tensor:
    torch._check(x.device == y.device)
    torch._check(x.dtype == y.dtype)
    shape = torch.broadcast_shapes(x.shape, y.shape)
    return torch.empty(shape, device=x.device, dtype=x.dtype)


@_eml_raw.register_vmap
def _eml_raw_vmap(info, in_dims, x: Tensor, y: Tensor):
    x_bdim, y_bdim = in_dims
    x = x.movedim(x_bdim, 0) if x_bdim is not None else x.unsqueeze(0)
    y = y.movedim(y_bdim, 0) if y_bdim is not None else y.unsqueeze(0)
    return _eml_raw(x, y), 0


@torch.library.custom_op("pullback::eml", mutates_args=())
def _eml_dispatch(x: Tensor, y: Tensor) -> Tensor:
    """Fully registered operator for export and direct ``torch.ops`` use."""
    _validate_eml_inputs(x, y)
    return torch.exp(x) - torch.log(y)


@_eml_dispatch.register_fake
def _eml_dispatch_fake(x: Tensor, y: Tensor) -> Tensor:
    torch._check(x.device == y.device)
    torch._check(x.dtype == y.dtype)
    shape = torch.broadcast_shapes(x.shape, y.shape)
    return torch.empty(shape, device=x.device, dtype=x.dtype)


def _eml_setup_context(ctx, inputs, output) -> None:
    x, y = inputs
    ctx.x_shape = x.shape
    ctx.y_shape = y.shape
    # torch.library's generated autograd Function carries one metadata argument
    # after the user-visible arguments on current PyTorch releases.
    ctx.need_x, ctx.need_y = ctx.needs_input_grad[:2]
    saved: list[Tensor] = []
    if ctx.need_x:
        saved.append(x)
    if ctx.need_y:
        saved.append(y)
    ctx.save_for_backward(*saved)


def _eml_dispatch_backward(ctx, grad_output: Tensor):
    saved = iter(ctx.saved_tensors)
    x = next(saved) if ctx.need_x else None
    y = next(saved) if ctx.need_y else None
    grad_x = None
    grad_y = None
    if x is not None:
        grad_x = (grad_output * torch.exp(x)).sum_to_size(ctx.x_shape)
    if y is not None:
        grad_y = (-grad_output / y).sum_to_size(ctx.y_shape)
    return grad_x, grad_y


_eml_dispatch.register_autograd(
    _eml_dispatch_backward, setup_context=_eml_setup_context
)


@_eml_dispatch.register_vmap
def _eml_dispatch_vmap(info, in_dims, x: Tensor, y: Tensor):
    x_bdim, y_bdim = in_dims
    x = x.movedim(x_bdim, 0) if x_bdim is not None else x.unsqueeze(0)
    y = y.movedim(y_bdim, 0) if y_bdim is not None else y.unsqueeze(0)
    return _eml_dispatch(x, y), 0


class _EMLTransform(torch.autograd.Function):
    """Function-transform shim for forward AD, reverse AD, and vmap."""

    generate_vmap_rule = True

    @staticmethod
    def forward(x: Tensor, y: Tensor) -> Tensor:
        return _eml_raw(x, y)

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        x, y = inputs
        ctx.x_shape = x.shape
        ctx.y_shape = y.shape
        # Backward and JVP have separate saved-tensor stores.
        ctx.save_for_backward(x, y)
        ctx.save_for_forward(x, y)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        x, y = ctx.saved_tensors
        grad_x = (grad_output * torch.exp(x)).sum_to_size(ctx.x_shape)
        grad_y = (-grad_output / y).sum_to_size(ctx.y_shape)
        return grad_x, grad_y

    @staticmethod
    def jvp(ctx, tangent_x: Tensor | None, tangent_y: Tensor | None):
        x, y = ctx.saved_tensors
        tangent = None
        if tangent_x is not None:
            tangent = tangent_x * torch.exp(x)
        if tangent_y is not None:
            term = -tangent_y / y
            tangent = term if tangent is None else tangent + term
        if tangent is None:  # defensive; torch.func normally supplies tensors
            shape = torch.broadcast_shapes(x.shape, y.shape)
            tangent = torch.zeros(shape, dtype=x.dtype, device=x.device)
        return tangent


def eml(x: Any, y: Any) -> Tensor:
    """Compute ``exp(x) - log(y)`` with context-sensitive lowering.

    Eager execution uses one custom differentiation node.  During
    ``torch.compile`` tracing, the function intentionally exposes its ATen
    decomposition so TorchInductor can fuse it globally with neighboring work.
    """
    x, y = _coerce_pair(x, y)
    if torch.compiler.is_compiling():
        return torch.exp(x) - torch.log(y)
    return _EMLTransform.apply(x, y)


def eml_op(x: Any, y: Any) -> Tensor:
    """Call the fully registered dispatcher operator directly.

    Prefer :func:`eml` in ordinary user code because it also supplies an
    explicit forward-mode rule on PyTorch releases where custom-operator JVP
    registration is not yet public.
    """
    x, y = _coerce_pair(x, y)
    return _eml_dispatch(x, y)


def opcheck(*, device: str | torch.device = "cpu") -> dict[str, str]:
    """Run PyTorch's dispatcher/fake/autograd/AOT contract checker."""
    x = torch.randn(3, 4, dtype=torch.float64, device=device, requires_grad=True)
    y = (
        torch.rand(4, dtype=torch.float64, device=device) + 1.0
    ).requires_grad_()
    return torch.library.opcheck(_eml_dispatch, (x, y))


# ---------------------------------------------------------------------------
# One-line compiler facade
# ---------------------------------------------------------------------------

def compile(
    fn: Callable | None = None,
    *,
    backend: str | Callable = "inductor",
    fullgraph: bool = False,
    dynamic: bool | None = None,
    mode: str | None = None,
    options: dict[str, Any] | None = None,
):
    """A small, explicit facade over :func:`torch.compile`.

    ``compiled = pullback.torch.compile(fn)`` is the intended one-line upgrade.
    EML calls become transparent ATen expressions while tracing, so the default
    Inductor backend remains free to fuse them with the rest of the program.
    """
    if fn is None:
        return functools.partial(
            compile,
            backend=backend,
            fullgraph=fullgraph,
            dynamic=dynamic,
            mode=mode,
            options=options,
        )
    kwargs: dict[str, Any] = {
        "backend": backend,
        "fullgraph": fullgraph,
        "dynamic": dynamic,
    }
    if mode is not None:
        kwargs["mode"] = mode
    if options is not None:
        kwargs["options"] = options
    return torch.compile(fn, **kwargs)


def backend_info() -> dict[str, Any]:
    """Return runtime capabilities without initializing a CUDA context."""
    info: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "torch_compile": hasattr(torch, "compile"),
        "custom_op": hasattr(torch.library, "custom_op"),
        "device": "cpu",
    }
    if torch.cuda.is_available():
        info["device"] = torch.cuda.get_device_name(0)
        info["cuda_version"] = torch.version.cuda
    return info


# ---------------------------------------------------------------------------
# Reusable bidirectional linearization
# ---------------------------------------------------------------------------

@dataclass
class Linearization:
    """A retained JVP and VJP at one parameter point."""

    x: Tensor
    residual: Tensor
    _jvp_fn: Callable[[Tensor], Tensor]
    _vjp_fn: Callable[[Tensor], tuple[Tensor, ...]]
    residual_evaluations: int = 3

    def jvp(self, vector: Tensor) -> Tensor:
        return self._jvp_fn(vector)

    def vjp(self, cotangent: Tensor) -> Tensor:
        return self._vjp_fn(cotangent)[0]

    def normal(self, vector: Tensor, damping: float | Tensor = 0.0) -> Tensor:
        """Apply ``(J.T @ J + damping I)`` without constructing ``J``."""
        result = self.vjp(self.jvp(vector))
        if isinstance(damping, Tensor) or float(damping) != 0.0:
            result = result + damping * vector
        return result

    def vjp_diagonal(
        self,
        probes: int = 4,
        *,
        seed: int = 0,
        floor: float | None = None,
    ) -> Tensor:
        r"""Estimate ``diag(J.T J)`` using residual-space Rademacher probes.

        For independent Rademacher vectors :math:`\omega`,

        ``E[(J.T @ omega)**2] = diag(J.T @ J)``.

        Every sample therefore needs one reusable pullback and produces a
        non-negative estimate.  This is a Hutchinson-style stochastic Jacobi
        preconditioner expressed entirely through VJPs.
        """
        if probes < 1:
            raise ValueError("probes must be at least 1")
        generator = torch.Generator(device=self.residual.device)
        generator.manual_seed(int(seed))
        diagonal = torch.zeros_like(self.x)
        for _ in range(probes):
            omega = torch.empty_like(self.residual)
            omega.bernoulli_(0.5, generator=generator).mul_(2.0).sub_(1.0)
            jt_omega = self.vjp(omega)
            diagonal = diagonal + jt_omega.square()
        diagonal = diagonal / float(probes)
        if floor is None:
            finfo = torch.finfo(diagonal.dtype)
            scale = torch.clamp(diagonal.detach().amax(), min=1.0)
            floor = float(finfo.eps * scale)
        return torch.clamp(diagonal, min=float(floor))


def linearize(residual_fn: Callable[[Tensor], Tensor], x: Tensor) -> Linearization:
    """Retain both derivative directions of ``residual_fn`` at ``x``.

    PyTorch's :func:`torch.func.linearize` prepares a reusable JVP, while
    :func:`torch.func.vjp` prepares a reusable pullback.  The current PyTorch
    implementation evaluates the function twice for ``linearize`` and once for
    ``vjp``; this setup cost is amortized across Krylov iterations.
    """
    if not isinstance(x, Tensor):
        x = torch.as_tensor(x, dtype=torch.get_default_dtype())
    point = x.detach()
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Attempted to insert a get_attr Node with no underlying reference.*",
            category=UserWarning,
        )
        residual_jvp, jvp_fn = torch.func.linearize(residual_fn, point)
    residual_vjp, vjp_fn = torch.func.vjp(residual_fn, point)
    if not isinstance(residual_vjp, Tensor) or not isinstance(residual_jvp, Tensor):
        raise TypeError("residual_fn must return one torch.Tensor")
    if residual_vjp.shape != residual_jvp.shape:
        raise RuntimeError("JVP and VJP traces produced inconsistent residual shapes")
    return Linearization(point, residual_vjp, jvp_fn, vjp_fn)


def gauss_newton_product(
    residual_fn: Callable[[Tensor], Tensor],
    x: Tensor,
    vector: Tensor,
    *,
    prepared: Linearization | None = None,
) -> Tensor:
    """Compute ``J.T @ J @ vector`` without a dense Jacobian."""
    lin = prepared if prepared is not None else linearize(residual_fn, x)
    return lin.normal(vector)


# ---------------------------------------------------------------------------
# Preconditioned conjugate gradients and matrix-free LM
# ---------------------------------------------------------------------------

def _dot(x: Tensor, y: Tensor) -> Tensor:
    return torch.sum(x.reshape(-1).conj() * y.reshape(-1)).real


@dataclass
class ConjugateGradientResult:
    x: Tensor
    iterations: int
    residual_norm: float
    converged: bool
    negative_curvature: bool = False
    history: list[float] = field(default_factory=list)


def conjugate_gradient(
    matvec: Callable[[Tensor], Tensor],
    rhs: Tensor,
    *,
    inverse_preconditioner: Tensor | Callable[[Tensor], Tensor] | None = None,
    tol: float = 1e-6,
    max_iter: int | None = None,
) -> ConjugateGradientResult:
    """Solve an SPD system using matrix products and optional left PCG."""
    if not isinstance(rhs, Tensor):
        rhs = torch.as_tensor(rhs, dtype=torch.get_default_dtype())
    if max_iter is None:
        max_iter = max(10, min(10 * rhs.numel(), 2000))

    def apply_preconditioner(value: Tensor) -> Tensor:
        if inverse_preconditioner is None:
            return value
        if callable(inverse_preconditioner):
            return inverse_preconditioner(value)
        return inverse_preconditioner * value

    solution = torch.zeros_like(rhs)
    residual = rhs.clone()
    z = apply_preconditioner(residual)
    direction = z.clone()
    rz = _dot(residual, z)
    rhs_scale = max(1.0, float(torch.linalg.vector_norm(rhs).detach()))
    residual_norm = float(torch.linalg.vector_norm(residual).detach())
    history = [residual_norm]
    if residual_norm <= tol * rhs_scale:
        return ConjugateGradientResult(solution, 0, residual_norm, True, history=history)

    negative_curvature = False
    for iteration in range(1, max_iter + 1):
        image = matvec(direction)
        curvature = _dot(direction, image)
        curvature_value = float(curvature.detach())
        if not math.isfinite(curvature_value) or curvature_value <= 0.0:
            negative_curvature = True
            break
        alpha = rz / curvature
        solution = solution + alpha * direction
        residual = residual - alpha * image
        residual_norm = float(torch.linalg.vector_norm(residual).detach())
        history.append(residual_norm)
        if residual_norm <= tol * rhs_scale:
            return ConjugateGradientResult(
                solution,
                iteration,
                residual_norm,
                True,
                negative_curvature=False,
                history=history,
            )
        z = apply_preconditioner(residual)
        rz_new = _dot(residual, z)
        beta = rz_new / rz
        direction = z + beta * direction
        rz = rz_new
    return ConjugateGradientResult(
        solution,
        iteration,
        residual_norm,
        False,
        negative_curvature=negative_curvature,
        history=history,
    )


@dataclass
class LeastSquaresResult:
    x: Tensor
    cost: float
    fun: Tensor
    grad: Tensor
    optimality: float
    nit: int
    nfev: int
    njvp: int
    nvjp: int
    ncg: int
    damping: float
    success: bool
    status: int
    message: str
    preconditioner: str
    history: list[dict[str, float]] = field(default_factory=list)


def least_squares(
    residual_fn: Callable[[Tensor], Tensor],
    x0: Tensor,
    *,
    max_iter: int = 50,
    damping: float = 1e-3,
    min_damping: float = 1e-12,
    max_damping: float = 1e12,
    gtol: float = 1e-8,
    xtol: float = 1e-10,
    ftol: float = 1e-12,
    cg_tol: float = 1e-7,
    cg_max_iter: int | None = None,
    preconditioner: str | None = "vjp_diag",
    preconditioner_probes: int = 4,
    seed: int = 0,
    callback: Callable[[dict[str, float]], None] | None = None,
) -> LeastSquaresResult:
    """Matrix-free damped Gauss-Newton / Levenberg-Marquardt for PyTorch.

    Parameters stay on their original device.  The method never forms ``J`` or
    ``J.T @ J``.  ``preconditioner='vjp_diag'`` estimates the normal matrix's
    diagonal from a handful of residual-space cotangent probes.

    The iteration itself is intentionally not differentiated; this is a solver
    boundary rather than an implicit-differentiation layer.
    """
    if not isinstance(x0, Tensor):
        x0 = torch.as_tensor(x0, dtype=torch.get_default_dtype())
    if not x0.dtype.is_floating_point:
        x0 = x0.to(dtype=torch.get_default_dtype())
    x = x0.detach().clone()
    lam = float(damping)
    if lam <= 0.0:
        raise ValueError("damping must be positive")
    if preconditioner not in {None, "none", "vjp_diag"}:
        raise ValueError("preconditioner must be None, 'none', or 'vjp_diag'")

    nfev = njvp = nvjp = ncg = 0
    history: list[dict[str, float]] = []
    success = False
    status = 0
    message = "maximum iterations reached"

    for iteration in range(max_iter + 1):
        lin = linearize(residual_fn, x)
        nfev += lin.residual_evaluations
        residual = lin.residual
        cost_tensor = 0.5 * _dot(residual, residual)
        cost = float(cost_tensor.detach())
        gradient = lin.vjp(residual)
        nvjp += 1
        optimality = float(gradient.detach().abs().amax())

        row: dict[str, float] = {
            "iteration": float(iteration),
            "cost": cost,
            "optimality": optimality,
            "damping": lam,
            "accepted": 1.0,
        }
        history.append(row)
        if callback is not None:
            callback(dict(row))

        if not math.isfinite(cost) or not bool(torch.isfinite(gradient).all()):
            status = -1
            message = "non-finite residual or gradient"
            break
        if optimality <= gtol:
            status = 1
            message = "gradient infinity norm reached gtol"
            success = True
            break
        if iteration == max_iter:
            break

        inverse_preconditioner = None
        if preconditioner == "vjp_diag":
            diagonal = lin.vjp_diagonal(
                preconditioner_probes,
                seed=seed + iteration,
            )
            nvjp += preconditioner_probes
            inverse_preconditioner = torch.reciprocal(diagonal + lam)

        matvec_calls = 0

        def normal_operator(vector: Tensor) -> Tensor:
            nonlocal matvec_calls, njvp, nvjp
            matvec_calls += 1
            njvp += 1
            nvjp += 1
            return lin.normal(vector, lam)

        cg_result = conjugate_gradient(
            normal_operator,
            -gradient,
            inverse_preconditioner=inverse_preconditioner,
            tol=cg_tol,
            max_iter=cg_max_iter,
        )
        step = cg_result.x
        ncg += cg_result.iterations
        step_norm = float(torch.linalg.vector_norm(step).detach())
        if step_norm <= xtol * (xtol + float(torch.linalg.vector_norm(x).detach())):
            status = 2
            message = "step norm reached xtol"
            success = True
            break

        a_step = normal_operator(step)
        predicted = -float(_dot(gradient, step).detach()) - 0.5 * float(
            _dot(step, a_step).detach()
        )
        trial_x = x + step
        with torch.no_grad():
            trial_residual = residual_fn(trial_x)
        nfev += 1
        trial_cost = 0.5 * float(_dot(trial_residual, trial_residual).detach())
        actual = cost - trial_cost
        ratio = actual / predicted if predicted > 0.0 else -math.inf
        accepted = math.isfinite(trial_cost) and ratio > 1e-4

        history[-1].update(
            {
                "step_norm": step_norm,
                "predicted_reduction": predicted,
                "actual_reduction": actual,
                "ratio": float(ratio),
                "cg_iterations": float(cg_result.iterations),
                "cg_residual": float(cg_result.residual_norm),
                "accepted": float(accepted),
            }
        )

        if accepted:
            x = trial_x.detach()
            if ratio > 0.75:
                lam = max(min_damping, lam / 3.0)
            elif ratio < 0.25:
                lam = min(max_damping, lam * 2.0)
            if abs(actual) <= ftol * max(1.0, cost):
                status = 3
                message = "cost reduction reached ftol"
                success = True
                break
        else:
            lam = min(max_damping, lam * 4.0)
            if lam >= max_damping:
                status = -2
                message = "damping reached max_damping"
                break

    residual, pullback = torch.func.vjp(residual_fn, x)
    nfev += 1
    gradient = pullback(residual)[0]
    nvjp += 1
    cost = 0.5 * float(_dot(residual, residual).detach())
    optimality = float(gradient.detach().abs().amax())
    return LeastSquaresResult(
        x=x,
        cost=cost,
        fun=residual,
        grad=gradient,
        optimality=optimality,
        nit=min(iteration, max_iter),
        nfev=nfev,
        njvp=njvp,
        nvjp=nvjp,
        ncg=ncg,
        damping=lam,
        success=success,
        status=status,
        message=message,
        preconditioner="none" if preconditioner in {None, "none"} else preconditioner,
        history=history,
    )


__all__ = [
    "Tensor",
    "eml",
    "eml_op",
    "eml_reference",
    "opcheck",
    "compile",
    "backend_info",
    "Linearization",
    "linearize",
    "gauss_newton_product",
    "ConjugateGradientResult",
    "conjugate_gradient",
    "LeastSquaresResult",
    "least_squares",
]
