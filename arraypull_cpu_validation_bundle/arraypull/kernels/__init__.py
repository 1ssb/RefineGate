"""Direct ArrayPull runtime kernels."""

from __future__ import annotations

__all__ = [
    "eml_forest_normal_equations",
    "fused_eml_forest_mse_and_grad",
    "heterogeneous_loss_gradient_reference",
    "heterogeneous_loss_reference",
    "heterogeneous_normal_equations",
    "heterogeneous_normal_equations_reference",
]


def __getattr__(name: str):
    if name == "eml_forest_normal_equations":
        from .fused_normal_equations import eml_forest_normal_equations

        return eml_forest_normal_equations
    if name == "fused_eml_forest_mse_and_grad":
        from .fused_loss_grad import fused_eml_forest_mse_and_grad

        return fused_eml_forest_mse_and_grad
    if name in {
        "heterogeneous_loss_gradient_reference",
        "heterogeneous_loss_reference",
        "heterogeneous_normal_equations",
        "heterogeneous_normal_equations_reference",
    }:
        from . import heterogeneous_stats

        return getattr(heterogeneous_stats, name)
    raise AttributeError(name)
