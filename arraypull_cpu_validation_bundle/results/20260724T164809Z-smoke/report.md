# ArrayPull / EML CPU Experimental Validation Report

**Run:** `20260724T164809Z-smoke`  
**Profile:** `smoke`  
**Result:** **118/118 checks passed**  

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
| `arraypull_backend` | 3 | 3 |
| `arraypull_backend_negative` | 5 | 5 |
| `legacy_replay` | 7 | 7 |
| `numpy_checkpoint` | 2 | 2 |
| `numpy_deep_tape` | 1 | 1 |
| `numpy_fused_eml_equivalence` | 2 | 2 |
| `numpy_independent_directional` | 24 | 24 |
| `numpy_jacobian_modes` | 2 | 2 |
| `numpy_jvp_vjp_adjoint` | 2 | 2 |
| `optimization_matrix_free` | 2 | 2 |
| `optimization_scipy` | 6 | 6 |
| `random_protocol_programs` | 2 | 2 |
| `random_tree_stress` | 2 | 2 |
| `reproducibility` | 2 | 2 |
| `torch_operator` | 23 | 23 |
| `torch_performance_correctness` | 4 | 4 |
| `torch_transforms` | 17 | 17 |
| `torch_tree_correctness` | 12 | 12 |

## Key CPU observations

- Fused NumPy EML: best tested paired median **2.18×** (95% bootstrap interval 2.03–2.68×), width 1, depth 64.
- Reusable VJP: best tested paired median **2.08×**, width 32, 8 cotangents.
- One-line ArrayPull backend: best tested paired median **3.92×** versus eager nodewise execution at depth 5, batch 8, float64.
- Exact-AD SciPy bridge: best tested median **1.84×** with **21.0×** fewer objective evaluations at dimension 20.

## Claim ledger

| Claim | Status |
|---|---|
| `C1_correctness_and_AD_semantics` | **ESTABLISHED_CPU** |
| `C2_fused_EML_CPU_gain` | **ESTABLISHED_ON_TESTED_CPU_GRID** |
| `C3_reusable_pullback_CPU_gain` | **ESTABLISHED_ON_TESTED_CPU_GRID** |
| `C4_one_line_ArrayPull_backend_CPU_gain` | **ESTABLISHED_FOR_MATCHED_BALANCED_TREES** |
| `C5_advantage_over_TorchInductor_CPU` | **NOT_ESTABLISHED** |
| `C6_GPU_performance_or_scalability` | **NOT_TESTED** |
| `C7_PyTorch_upstream_readiness` | **RESEARCH_PROTOTYPE** |

## Runtime

| Component | Seconds |
|---|---:|
| `legacy` | 6.993 |
| `numpy_correctness` | 0.502 |
| `numpy_performance` | 3.781 |
| `optimization` | 0.260 |
| `torch` | 3.963 |
| `stress` | 0.030 |
| `total` | 15.530 |

## GPU conclusion

This CPU campaign can establish derivative correctness, numerical behavior, structural graph reductions, CPU crossover points, and one-line backend integration. It **cannot** establish CUDA kernel efficiency, accelerator memory behavior, mixed-precision stability, launch reduction, or GPU SOTA. Those claims require the separate GPU gate supplied with the bundle.

## Reproduction

```bash
python run_validation.py --profile smoke
```
