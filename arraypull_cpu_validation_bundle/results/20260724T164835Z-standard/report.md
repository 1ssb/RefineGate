# ArrayPull / EML CPU Experimental Validation Report

**Run:** `20260724T164835Z-standard`  
**Profile:** `standard`  
**Result:** **722/722 checks passed**  

## Environment

- Python: `3.12.2 | packaged by conda-forge | (main, Feb 16 2024, 20:50:58) [GCC 12.3.0]`
- Platform: `Linux-6.11.0-24-generic-x86_64-with-glibc2.39`
- Processor: `12th Gen Intel(R) Core(TM) i9-12900KF`
- NumPy: `1.26.4`
- SciPy: `1.13.1`
- PyTorch: `2.10.0+cpu`
- Thread environment: `{'OMP_NUM_THREADS': '16', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1', 'VECLIB_MAXIMUM_THREADS': '1'}`

## Validation totals

| Suite | Passed | Total |
|---|---:|---:|
| `arraypull_backend` | 6 | 6 |
| `arraypull_backend_negative` | 5 | 5 |
| `legacy_replay` | 8 | 8 |
| `numpy_checkpoint` | 2 | 2 |
| `numpy_deep_tape` | 1 | 1 |
| `numpy_fused_eml_equivalence` | 5 | 5 |
| `numpy_independent_directional` | 480 | 480 |
| `numpy_jacobian_modes` | 5 | 5 |
| `numpy_jvp_vjp_adjoint` | 5 | 5 |
| `optimization_matrix_free` | 3 | 3 |
| `optimization_scipy` | 9 | 9 |
| `random_protocol_programs` | 5 | 5 |
| `random_tree_stress` | 5 | 5 |
| `reproducibility` | 3 | 3 |
| `torch_inductor` | 2 | 2 |
| `torch_operator` | 47 | 47 |
| `torch_performance_correctness` | 24 | 24 |
| `torch_transforms` | 41 | 41 |
| `torch_tree_correctness` | 66 | 66 |

## Key CPU observations

- Fused NumPy EML: best tested paired median **2.25×** (95% bootstrap interval 2.24–2.26×), width 16, depth 64.
- Reusable VJP: best tested paired median **2.58×**, width 4096, 64 cotangents.
- One-line ArrayPull backend: best tested paired median **81.93×** versus eager nodewise execution at depth 10, batch 512, float32.
- Focused Inductor crossover: best levelwise/nodewise steady-state ratio **1.32×** at depth 5, batch 64.
- Exact-AD SciPy bridge: best tested median **5.24×** with **65.0×** fewer objective evaluations at dimension 64.

## Claim ledger

| Claim | Status |
|---|---|
| `C1_correctness_and_AD_semantics` | **ESTABLISHED_CPU** |
| `C2_fused_EML_CPU_gain` | **ESTABLISHED_ON_TESTED_CPU_GRID** |
| `C3_reusable_pullback_CPU_gain` | **ESTABLISHED_ON_TESTED_CPU_GRID** |
| `C4_one_line_ArrayPull_backend_CPU_gain` | **ESTABLISHED_FOR_MATCHED_BALANCED_TREES** |
| `C5_advantage_over_TorchInductor_CPU` | **PRELIMINARY** |
| `C6_GPU_performance_or_scalability` | **NOT_TESTED** |
| `C7_PyTorch_upstream_readiness` | **RESEARCH_PROTOTYPE** |

## Runtime

| Component | Seconds |
|---|---:|
| `legacy` | 14.927 |
| `numpy_correctness` | 0.567 |
| `numpy_performance` | 33.779 |
| `optimization` | 0.406 |
| `torch` | 52.824 |
| `stress` | 1.416 |
| `total` | 103.918 |

## GPU conclusion

This CPU campaign can establish derivative correctness, numerical behavior, structural graph reductions, CPU crossover points, and one-line backend integration. It **cannot** establish CUDA kernel efficiency, accelerator memory behavior, mixed-precision stability, launch reduction, or GPU SOTA. Those claims require the separate GPU gate supplied with the bundle.

## Reproduction

```bash
python run_validation.py --profile standard
```
