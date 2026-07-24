# ArrayPull / EML CPU Experimental Validation Report

**Run:** `20260724T103454Z-smoke`  
**Profile:** `smoke`  
**Result:** **117/118 checks passed**  

## Environment

- Python: `3.13.5 (main, May  5 2026, 21:05:52) [GCC 14.2.0]`
- Platform: `Linux-6.12.13-x86_64-with-glibc2.41`
- Processor: `AMD EPYC 9V74 80-Core Processor`
- NumPy: `2.3.5`
- SciPy: `1.17.0`
- PyTorch: `2.10.0+cpu`
- Thread environment: `{'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1', 'VECLIB_MAXIMUM_THREADS': '1'}`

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
| `random_tree_stress` | 1 | 2 |
| `reproducibility` | 2 | 2 |
| `torch_operator` | 23 | 23 |
| `torch_performance_correctness` | 4 | 4 |
| `torch_transforms` | 17 | 17 |
| `torch_tree_correctness` | 12 | 12 |

## Key CPU observations

- Fused NumPy EML: best tested paired median **2.11×** (95% bootstrap interval 2.02–2.71×), width 1, depth 64.
- Reusable VJP: best tested paired median **1.83×**, width 256, 8 cotangents.
- One-line ArrayPull backend: best tested paired median **3.21×** versus eager nodewise execution at depth 5, batch 8, float64.
- Exact-AD SciPy bridge: best tested median **1.97×** with **21.0×** fewer objective evaluations at dimension 20.

## Claim ledger

| Claim | Status |
|---|---|
| `C1_correctness_and_AD_semantics` | **FAILED** |
| `C2_fused_EML_CPU_gain` | **ESTABLISHED_ON_TESTED_CPU_GRID** |
| `C3_reusable_pullback_CPU_gain` | **ESTABLISHED_ON_TESTED_CPU_GRID** |
| `C4_one_line_ArrayPull_backend_CPU_gain` | **ESTABLISHED_FOR_MATCHED_BALANCED_TREES** |
| `C5_advantage_over_TorchInductor_CPU` | **NOT_ESTABLISHED** |
| `C6_GPU_performance_or_scalability` | **NOT_TESTED** |
| `C7_PyTorch_upstream_readiness` | **RESEARCH_PROTOTYPE** |

## Failures

- `random_tree_stress / seed=2026` — metric `9`, threshold `10`

## Runtime

| Component | Seconds |
|---|---:|
| `legacy` | 11.665 |
| `numpy_correctness` | 0.936 |
| `numpy_performance` | 6.120 |
| `optimization` | 0.330 |
| `torch` | 3.516 |
| `stress` | 0.043 |
| `total` | 22.609 |

## GPU conclusion

This CPU campaign can establish derivative correctness, numerical behavior, structural graph reductions, CPU crossover points, and one-line backend integration. It **cannot** establish CUDA kernel efficiency, accelerator memory behavior, mixed-precision stability, launch reduction, or GPU SOTA. Those claims require the separate GPU gate supplied with the bundle.

## Reproduction

```bash
python run_validation.py --profile smoke
```
