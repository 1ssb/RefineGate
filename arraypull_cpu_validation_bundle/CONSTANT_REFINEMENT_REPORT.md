# ArrayPull Constant Refinement Report

Status: fused primitive established; strongest-baseline and scientific gates
failed.

## Canonical Environment

- Python 3.11.15
- PyTorch 2.11.0+cu128
- Triton 3.6.0
- JAX/JAXlib 0.6.2
- SciPy 1.15.3
- Hydra 1.3.2 / OmegaConf 2.3.0
- NVIDIA GeForce RTX 4090, compute capability 8.9
- CUDA runtime 12.8, driver 575.64.03
- exact requirements lock with `PYTHONNOUSERSITE=1`
- user-site imports disabled and `pip check` clean

Snapshot: `gpu/results/paper/environment_py311_torch2.11_cu128.json`.
Exact-lock audit: `gpu/results/paper/environment_validation.json`.

## Implementation

The refiner now has an injectable normal-equation provider and one shared
batched LM core. The LM policy includes:

- Nielsen gain-ratio acceptance;
- adaptive per-expression damping;
- diagonal parameter scaling;
- bounded jitter retries for failed solves;
- rank and condition diagnostics;
- independent convergence and invalid-program state;
- optional linear, Huber, and soft-L1 residual weighting in the native runtime.

Providers:

1. fused depth-1 EML Triton;
2. materialized analytical Jacobian;
3. `torch.func.jacfwd`/`vmap`;
4. native mixed-formula analytical Jacobian;
5. JAX/XLA matched benchmark implementations.

The mixed native provider is a correctness and baseline path. It is not fused.

## Correctness

```text
102 passed, 1 expected xfail, 33 warnings
```

The expected xfail is the legacy custom-autograd `vmap` path. The registered
operator path has its own passing vmap coverage.

Tests cover fused/materialized/`torch.func` agreement, normal-matrix symmetry
and PSD behavior, rank-deficient inactive slots, per-program invalid
isolation, provider-independent LM convergence, strict/protected native
behavior, robust-loss fitting, and 25 mixed SymPy formula round trips.

JUnit: `gpu/results/paper/tests/pytest-py311-torch2.11.xml`.

## Same-Algorithm Result

All methods use the same 12-step LM equations, initialization, precision,
acceptance rule, and success definition. Each row contains 10 seeds and 3
measured repeats, with randomized method order and 4,000 bootstrap resamples.

| Programs / samples | Fused median | vs materialized | vs `torch.func` | vs JAX/XLA |
| --- | ---: | ---: | ---: | ---: |
| 2,048 / 512 | 12.113 ms | 1.874x [1.846, 1.897] | 3.120x [3.069, 3.154] | 0.0574x [0.0500, 0.0606] |
| 8,192 / 512, 1% noise | 12.037 ms | 2.224x [2.194, 2.235] | 3.151x [3.115, 3.159] | 0.0527x [0.0518, 0.0584] |
| 2,048 / 2,048, right parameter | 12.308 ms | 2.240x [2.210, 2.247] | 3.136x [3.113, 3.158] | 0.0642x [0.0617, 0.0672] |

JAX/XLA is 15.6x-19.0x faster than the complete ArrayPull/PyTorch
loop at matched success. This falsifies an end-to-end performance claim while
preserving the narrower fused-construction result.

Principal raw artifacts:

- `gpu/results/paper/same_algorithm_lm/20260725T051844Z-same_algorithm_lm/raw.json`
- `gpu/results/paper/same_algorithm_lm/20260725T051851Z-same_algorithm_lm/raw.json`
- `gpu/results/paper/same_algorithm_lm/20260725T051859Z-same_algorithm_lm/raw.json`

## Memory

For 2,048 programs, 512 samples, and 12 steps, median PyTorch peak allocated
memory was:

| Provider | Peak allocated |
| --- | ---: |
| fused | 9,123,840 bytes |
| materialized analytical | 93,934,592 bytes |
| `torch.func` | 76,077,056 bytes |

The fused path reduces the PyTorch allocator peak by 90.3% and 88.0%
respectively. XLA's executable analysis reports 12,288 argument bytes, 67,656
output bytes, and 62,048 temporary bytes, but this is not directly comparable
to PyTorch allocator peaks. No cross-framework memory superiority claim is
made.

## Mixed Formula Result

The configured 10-seed central run uses 512 fits, 512 samples, 16 steps, and
three measured repeats:

| Family | ArrayPull eager | compiled PyTorch | JAX/XLA | SciPy subset |
| --- | ---: | ---: | ---: | ---: |
| affine | 18,727 fits/s | 28,700 fits/s | 462,910 fits/s | 7,793 fits/s |
| exponential | 16,563 fits/s | 28,534 fits/s | 445,101 fits/s | 3,318 fits/s |
| rational | 15,022 fits/s | 28,299 fits/s | 439,378 fits/s | 3,736 fits/s |

SciPy runs only 16 CPU fits per record and is not an equal-scale population
comparison. JAX and PyTorch operate on all 512 fits. Success is 100% for affine
and exponential. Rational success is 99.51% for ArrayPull, compiled PyTorch,
and JAX; the SciPy subset reaches 100%.

Raw artifact:
`gpu/results/paper/mixed_formula_refinement/20260725T051907Z-mixed_formula_refinement/raw.json`.

Observed cold-plus-first-call times were 1.069 s, 0.286 s, and 0.282 s for
compiled PyTorch and 0.546 s, 0.448 s, and 0.323 s for JAX on affine,
exponential, and rational respectively. These single process-order-sensitive
observations are retained but not treated as confidence-bounded central rows.
For exponential and rational, JAX's extra cold cost over compiled PyTorch
amortizes in roughly 11 and 3 population refinements. Affine JAX was already
faster on the observed cold call. A submission-quality compile study still
requires clean-process randomized repetitions.

## Profiling

For one steady-state measured 12-step EML fit, after an untraced warmup:

- ArrayPull/PyTorch: 2,476 kernel instances, 2.986 ms summed device time;
- JAX/XLA: 228 kernel instances, 0.260 ms summed device time;
- ArrayPull fused partials: 13 launches, 0.213 ms;
- ArrayPull reductions: 13 launches, 0.030 ms.

The remaining ArrayPull time is fragmented across masking, selection, norms,
and batched solve kernels. The next performance question is whole-optimizer
compilation or heterogeneous-population amortization, not more isolated tuning
of the already-small normal-equation kernels.

Summary:
`gpu/results/paper/profiles/constant_refinement_profile_summary.md`.

## Decision

The same-PyTorch-algorithm gate passes. The strongest-baseline gate and the
paper-readiness gate fail.

ArrayPull may claim efficient fused normal-equation construction for one
compact EML family. A later bounded continuation separately establishes fused
mixed-program sufficient statistics and improved fixed-bank ranking from one
Gauss-Newton trial; see `RANKING_FIDELITY_REPORT.md`. It may not claim the
fastest complete refiner, compile-inclusive superiority over XLA for a short
search, improved time to equation, cross-architecture reproduction, or ICLR
readiness.

See `RANKING_FIDELITY_REPORT.md`, `PAPER_READINESS_REPORT.md`,
`PAPER_CLAIM_LEDGER.md`, and
`gpu/results/paper/paper_readiness_decision.json`.
