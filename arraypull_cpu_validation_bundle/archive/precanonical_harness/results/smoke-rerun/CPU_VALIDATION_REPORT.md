# ArrayPull / EML Independent CPU Validation Report

**Profile:** `smoke`  
**Generated:** `2026-07-24T10:36:15.846069+00:00`  
**Checks:** **118/118 passed**  
**CPU verdict:** **ESTABLISHED FOR THE TESTED CPU PROTOTYPE**

Reference JSON shipped with the bundle was not used as an acceptance oracle. Every number below was regenerated in this run.

## Decision gates

| Gate | Result | Evidence |
|---|---:|---|
| Shipped-suite replay | PASS | all subject tests/benchmarks returned zero |
| Independent mathematical correctness | PASS | 118/118 total checks passed |
| Conservative rewrite safety | PASS | all heterogeneous/extra/reordered controls rejected |
| CPU forward-plus-reverse gain | PASS | grid geomean=1.860x; scaled geomean=2.943x |
| Saved-tensor reduction | PASS | median reduction factor=1.938x |
| Optimization consequence | PASS | dimension >=20 exact-AD runs agree and beat finite differences |

## Environment

- CPU: AMD EPYC 9V74 80-Core Processor
- Python: 3.13.5
- numpy: 2.3.5
- scipy: 1.17.0
- torch: 2.10.0+cpu
- psutil: 7.2.2
- Thread controls: `{'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1', 'VECLIB_MAXIMUM_THREADS': '1'}`

## Independent correctness

| Quantity | Maximum observed error |
|---|---:|
| NumPy directional derivatives | 1.966e-10 |
| NumPy JVP/VJP adjoint identity | 8.882e-16 |
| NumPy jacrev vs. jacfwd | 2.220e-16 |
| ArrayPull value | 0 |
| ArrayPull first derivative | 1.776e-15 |
| ArrayPull Hessian-vector product | n/a |

## PyTorch CPU pull-through performance

Times include forward, scalar reduction, reverse pass, and gradient materialization. Speedups use order-randomized paired samples.

| Threads | Dtype | Depth | Leaves | Batch | ArrayPull speedup | Levelwise speedup | Error |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | float64 | 3 | 8 | 8 | 1.129× | 1.471× | 1.735e-18 |
| 1 | float64 | 5 | 32 | 8 | 3.201× | 3.833× | 1.735e-18 |
| 1 | float64 | 3 | 8 | 64 | 1.125× | 1.475× | 1.735e-18 |
| 1 | float64 | 5 | 32 | 64 | 2.943× | 3.615× | 3.469e-18 |

Geometric-mean ArrayPull speedup over the complete grid: **1.860×**.
At the memory-profile point, the custom pullback retained **1.938× fewer saved-tensor bytes** than nodewise autograd.

## NumPy AD ablations

### Fused EML versus decomposed tape

| Width | Depth | Speedup | Node reduction |
|---:|---:|---:|---:|
| 1 | 1 | 1.549× | 37.500% |
| 1 | 8 | 1.922× | 55.814% |
| 1 | 64 | 2.045× | 59.443% |
| 64 | 1 | 1.558× | 37.500% |
| 64 | 8 | 1.901× | 55.814% |
| 64 | 64 | 2.057× | 59.443% |
| 1024 | 1 | 1.520× | 37.500% |
| 1024 | 8 | 1.592× | 55.814% |
| 1024 | 64 | 1.941× | 59.443% |

### Reusing one retained pullback

| Width | Cotangents | Speedup over retracing |
|---:|---:|---:|
| 32 | 1 | 0.975× |
| 32 | 8 | 1.864× |
| 256 | 1 | 0.990× |
| 256 | 8 | 1.863× |

## Numerical optimization consequences

| Dimension | Exact-AD speedup | Function-evaluation reduction | Objective gap |
|---:|---:|---:|---:|
| 5 | 0.742× | 6.000× | 4.857e-17 |
| 20 | 2.110× | 21.000× | 4.996e-16 |

### Matrix-free Gauss–Newton products

| Residuals × parameters | Speedup | Max error |
|---|---:|---:|
| 16 × 8 | 4.585× | 4.441e-16 |
| 48 × 24 | 12.714× | 8.882e-16 |

## What this CPU campaign establishes

A passing run establishes mathematical correctness for the tested surface, safe rejection of non-matching graphs, CPU crossover behavior, graph/saved-tensor reductions, transform compatibility, and concrete benefits in numerical optimization. It is sufficient evidence for a CPU/compiler research result and for deciding whether accelerator work is justified.

## What it does not establish

This run does not establish CUDA/ROCm throughput, kernel-launch reduction, accelerator memory bandwidth behavior, mixed-precision stability, distributed training behavior, or superiority over TorchInductor on production GPU workloads. Those claims require direct accelerator measurements.

