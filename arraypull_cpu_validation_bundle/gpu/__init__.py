"""GPU establishment harness for ArrayPull.

This package is intentionally separate from the CPU validation ledger.  It
contains experimental CUDA/Triton code and scripts that default to a negative
gate decision until the required correctness, workload, profiling, and
cross-architecture evidence exists.
"""

from .backend.compiler import ArrayPullGPUBackend, register_arraypull_backend
from .kernels.eml_backward import triton_eml_tree

__all__ = ["ArrayPullGPUBackend", "register_arraypull_backend", "triton_eml_tree"]
