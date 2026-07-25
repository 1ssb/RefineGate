# ArrayPull GPU Establishment Report

Status: not established.

The GPU implementation confirms CUDA execution and bounded correctness on the
tested graph classes and a bounded cached-host recovery result on two
constructed families. It does not establish unconditional FP32 scientific
correctness, cold-start accelerator superiority, cross-architecture
reproducibility, mature-baseline or literal end-to-end time-to-equation
performance outside the controlled accounted decision-path host-search clock,
or real-workload gains.

## Environment

The latest paper audit uses the canonical local environment captured at
`gpu/results/paper/environment_py311_torch2.11_cu128.json`:

- GPU: NVIDIA GeForce RTX 4090, Ada, compute capability 8.9, 25,241,190,400 bytes;
- Python: 3.11.15;
- PyTorch: 2.11.0+cu128;
- CUDA runtime reported by PyTorch: 12.8;
- Triton: 3.6.0;
- JAX/JAXlib: 0.6.2;
- SciPy: 1.15.3;
- Hydra: 1.3.2;
- OS: Linux 6.11.0-24-generic x86_64;
- NVIDIA driver: 575.64.03.

The environment satisfies the requested Python and PyTorch version floor.
Cross-architecture reproduction and real-workload validation remain missing.
Nsight Compute is installed, but counter collection fails locally with
`ERR_NVGPUCTRPERM`.

## Frozen Preliminary Run

The previous preliminary RTX 4090 / PyTorch 2.9.1 run was frozen at:

`gpu/results/runs/20260724-rtx4090-torch2.9.1-preliminary/`

The frozen directory contains copied preliminary environment, raw benchmark,
profile, decision, lock, and checksum artifacts plus `metadata.json` with:

```json
{
  "status": "preliminary_negative",
  "device_evidence": true,
  "performance_established": false,
  "canonical_environment": false,
  "cross_architecture": false,
  "real_workload_gate_passed": false
}
```

## Architectural Diagnosis

The old Triton implementation fused only one tree level at a time. For a
depth-5 first-order forward-plus-backward step in recompute mode, the profiler
observed:

- `_eml_level_forward_kernel`: 10 launches;
- `_eml_level_backward_kernel`: 5 launches.

That is one forward launch per level, plus one recompute-forward launch per
level inside backward, plus one backward launch per level. Intermediate values
are written to global memory at every level boundary. The current custom
autograd Function is not traceable by Inductor.

Audit artifacts:

- `gpu/results/tables/current_architecture_audit.json`
- `gpu/results/tables/current_architecture_audit.md`

Depth 2 can show isolated wins because it removes small ATen launches. By depth
5, the old per-level path remains launch-heavy and writes/read level boundaries;
TorchInductor already fuses the nodewise graph into a small number of kernels.

## Implementation Changes

Added in this redesign cycle:

- `arraypull/runtime/program.py`: explicit `ExpressionProgram` runtime for
  balanced EML trees using direct whole-tree/chunked kernels.
- `arraypull/expression/forest.py`: `ExpressionForest` runtime with both a
  materialized-leaf compatibility path and a compact EML path using
  `leaf_types`, `leaf_indices`, and per-expression trainable parameters.
- `arraypull/kernels/fused_loss_grad.py`: direct Triton compact-forest scorer
  that evaluates a homogeneous EML tree, computes MSE partials, propagates the
  pullback, and accumulates parameter-gradient partials per `(program,
  sample_tile)` without FX/AOTAutograd/backend dispatch.
- `arraypull/kernels/fused_normal_equations.py`: direct depth-1 Triton
  normal-equation path for compact EML forests plus a vectorized forward-mode
  fallback for deeper compact EML trees.
- `arraypull/optim/levenberg_marquardt.py`, `arraypull/optim/auto.py`, and
  `arraypull/runtime/constant_refiner.py`: batched constant refinement with
  per-expression LM damping, trial acceptance, and Adam fallback policy.
- `arraypull/optim/lm_core.py`: provider-independent LM core with gain-ratio
  acceptance, adaptive damping, diagonal scaling, solve jitter, and
  conditioning diagnostics.
- `arraypull/expression/native_ir.py`, `arraypull/runtime/formula.py`, and
  `arraypull/integrations/sympy.py`: mixed native formula IR, analytical
  forward-mode derivatives, strict/protected domains, robust losses, and SymPy
  import/export. This native path is materialized and is not a fused kernel.
- `arraypull/expression/mixed_ir.py` and
  `arraypull/kernels/heterogeneous_stats.py`: padded postfix populations and a
  separate fused Triton interpreter that carries values and four parameter
  derivatives through mixed programs and reduces loss, `J^T r`, and `J^T J`
  without a population Jacobian.
- `arraypull/search/lookahead.py` and `arraypull/search/ranking.py`: raw,
  first-order, and damped Gauss-Newton trial scores plus paired
  ranking-fidelity metrics.
- `arraypull/search/live_search.py`, `arraypull/search/recovery.py`, and
  `gpu/benchmarks/live_search.py`: target-agnostic generational variation,
  explicit lineage, symbolic/high-precision recovery audit, and a controlled
  six-arm host study.
- `ExpressionForest.static_interval_analysis(...)`: conservative interval
  propagation that marks programs whose EML right-hand log operands may become
  nonpositive on supplied variable bounds.
- `ExpressionForest.normal_equations(...)` and
  `arraypull.ConstantRefiner(...)`: direct public API for batched constant
  refinement.
- `examples/expression_forest_fit.py`: end-to-end constant-fitting example
  that returns a readable EML equation.
- `examples/refine_expression_population.py`: end-to-end constant-refinement
  example over 2,048 expressions.
- `gpu/kernels/eml_chunked.py`: statically unrolled chunked EML kernels for up
  to five levels per launch.
- Whole-tree mode for depths up to 5, using one forward and one backward launch
  for save-all first-order execution.
- Chunked mode with tunable `levels_per_kernel` and memory policies:
  `save_all`, `recompute_all`, and `checkpointed`.
- `gpu/backend/profitability.py`: conservative strategy selection.
- `gpu/backend/registration.py`: registered `arraypull::eml_tree_chunked`
  custom op with fake, autograd, and vmap registrations. This registered path
  recomputes chunk boundaries in backward because only the root tensor is
  returned from the custom op.
- Backend rewrite support for per-level, whole-tree, chunked, and no-rewrite
  decisions.
- New tests, benchmarks, profiling target, scripts, and local gate decision.

The registered custom op can be lowered by Inductor, but the measured
backend-integrated forced rewrite is slower than Inductor. One contributor is
that the registered op currently cannot retain the direct-wrapper save-all
boundary schedule without returning auxiliary tensors. Therefore the default
`backend="arraypull"` auto policy now falls back to Inductor unless an
experimental override is enabled.

## Product Boundary Update

The strongest path is now the explicit expression-program runtime:

```python
import arraypull as ap

program = ap.compile_expression("balanced_eml:5", device="cuda")
value, grad = program.value_and_grad(leaves)

forest = ap.ExpressionForest.balanced_eml(programs=64, depth=5)
losses, gradients = forest.mse_and_grad(forest_leaves, target)

compact = ap.ExpressionForest.from_eml(
    depth=5,
    leaf_types=leaf_types,
    leaf_indices=leaf_indices,
    parameters=initial_parameters,
)
losses, parameter_gradients = ap.score_and_grad(compact, X, y)
fit = compact.fit(X, y, steps=100)

refiner = ap.ConstantRefiner(method="auto", max_steps=16)
refined = refiner.fit(expressions=compact, X=X, y=y)
```

This avoids the `torch.compile(..., backend="arraypull")` hot path and calls the
direct whole-tree/chunked kernels. The backend remains useful as a conservative
analyzer and compatibility path, not as the primary performance product.

Roadmap:

`EXPRESSION_PROGRAM_ROADMAP.md`

## Correctness

Final CUDA correctness command:

```bash
python -m pytest gpu/tests -q
```

Result:

- 145 passed;
- 1 expected xfail.

The expected xfail is the legacy `TritonEMLTree` autograd Function vmap path.
The new registered chunked custom op has a positive vmap test and passes basic
`torch.library.opcheck` for schema, fake tensor, and autograd registration.
The normal-equation and LM tests check explicit Jacobians, `J^T J`
symmetry/PSD, invalid-domain rejection, provider-independent LM convergence,
and the `auto` refiner entry point. Native-expression tests cover strict and
protected domains, robust losses, and 25 mixed SymPy formula round trips.
The heterogeneous tests additionally compare fused mixed-program sufficient
statistics and one-step lookahead with the analytical reference and verify
invalid-candidate isolation.

Canonical JUnit:
`gpu/results/paper/tests/pytest-py311-torch2.11.xml`.

The population-scale FP64 audit used five seeds of 2,048 programs and
worst-case-enriched 64-program analytical subsets. ArrayPull matches the FP64
oracle on every configured FP32-reference-stable row; 93.75%-100% of each
selected subset is stable. Unconditional FP32 correctness remains false
because finite expressions with algebraically cancelling reused parameters
can produce unstable derivatives. No tolerance was widened to hide these
rows.

Audit:
`gpu/results/heterogeneous_correctness/20260725T070201Z-heterogeneous_correctness/raw.json`.

CPU bundle verification:

```bash
python scripts/verify_bundle.py
```

Result: `bundle manifest verified`.

## Whole-Tree and Chunked Results

Principal raw artifact:

`gpu/results/raw/architecture_comparison_20260724T180605Z-architecture_comparison.json`

Depth 5, batch 64, FP32, forward plus backward:

| Path | Speedup vs Inductor | 95% CI |
| --- | ---: | ---: |
| direct whole-tree save-all | 1.964x | [1.904, 2.080] |
| direct whole-tree recompute-all | 1.799x | [1.725, 1.849] |
| direct chunk4 checkpointed | 1.315x | [1.237, 1.383] |
| direct chunk2 save-all | 1.294x | [1.228, 1.321] |
| backend auto | 1.010x | [0.987, 1.024] |
| forced backend whole-tree | 0.810x | [0.795, 0.820] |
| forced backend chunk4 | 0.716x | [0.703, 0.727] |

Depth 5, batch 256, FP32, forward plus backward:

| Path | Speedup vs Inductor | 95% CI |
| --- | ---: | ---: |
| direct whole-tree save-all | 1.929x | [1.899, 2.014] |
| direct whole-tree recompute-all | 1.794x | [1.701, 1.844] |
| direct chunk2 save-all | 1.348x | [1.293, 1.386] |
| direct chunk4 checkpointed | 1.271x | [1.252, 1.394] |
| backend auto | 1.008x | [0.977, 1.043] |
| forced backend whole-tree | 0.816x | [0.789, 0.833] |
| forced backend chunk4 | 0.721x | [0.694, 0.745] |

The direct kernels validate the architectural hypothesis at the kernel-call
level: whole-tree fusion removes level-boundary launches and temporary global
materialization. The user-facing compiled backend does not yet preserve that
advantage.

## Backward Memory Policy

Memory artifact:

`gpu/results/raw/memory_benchmark_20260724T180704Z-memory_benchmark.json`

Depth 5, batch 64, FP32:

- Inductor peak allocated: 32,256 bytes.
- Direct whole-tree save-all peak allocated: 26,624 bytes, a 17.46% reduction.
- Direct chunk4 checkpointed peak allocated: 27,136 bytes, a 15.87% reduction.
- Backend auto peak allocated: 32,256 bytes, no reduction because it falls back.
- Peak reserved memory was 2,097,152 bytes for all rows.

The direct whole-tree memory reduction is real but below the 20% local memory
threshold and below the final 25% establishment threshold.

## Generic Operator Ablation

Ablation artifact:

`gpu/results/raw/generic_operator_ablation_20260724T180725Z-generic_operator_ablation.json`

Depth 5, batch 256, FP32:

- EML direct whole-tree Triton: 1.654x over nodewise Inductor.
- EML generic per-level Triton: 0.887x.
- EML specialized per-level Triton: 0.898x.
- Add generic per-level Triton: 0.777x.
- Multiply generic per-level Triton: 0.802x.
- Logaddexp generic per-level Triton: 1.134x.
- Affine-plus-sigmoid generic per-level Triton: 0.834x.

Generic per-level Triton fusion does not explain the EML whole-tree gain. The
gain comes from multi-level/whole-tree specialization. This does not yet prove
an EML-specific end-to-end contribution because the backend-integrated path
loses to Inductor.

## Inductor Comparison

Focused final artifact:

`gpu/results/raw/inductor_comparison_20260724T181351Z-inductor_comparison.json`

Depth 5, batch 64:

- Inductor median: 0.3138 ms.
- ArrayPull backend auto median: 0.3164 ms.
- ArrayPull/Inductor speedup: 0.992x.
- Backend matched one EML region but rewrote zero regions because calibrated
  auto fallback is enabled.

## Compile-Time and Graph-Size Analysis

Artifact:

`gpu/results/raw/compile_size_analysis_20260724T180856Z-compile_size_analysis.json`

Depth 5, batch 64:

- Original FX graph: 158 nodes, 156 call nodes, one matched EML region.
- Forced whole-tree rewrite: 3 nodes, 1 call node.
- Inductor compile plus first run: 1.4069 s.
- Forced whole-tree ArrayPull compile plus first run: 0.1027 s.
- Forced chunk4 ArrayPull compile plus first run: 0.0971 s.

This is a defensible compile-time and graph-size advantage for matched
synthetic EML regions, independent of steady-state GPU runtime. Generated
source/cache byte accounting was not available through a stable local PyTorch
2.9 API in this cycle.

## ExpressionProgram Direct API Overhead

Artifact:

`gpu/results/raw/expression_program_overhead_20260724T185047Z-expression_program_overhead.json`

Depth 5, batch 256:

- raw direct value-and-grad median: 0.0541 ms;
- `ExpressionProgram.value_and_grad` median: 0.0590 ms;
- raw/program ratio: 0.917x, equivalent to about 9.1% wrapper overhead.

This passes the proposed direct API preservation target for the narrow
balanced-EML MVP. It does not establish expression-forest usefulness.

## Compact ExpressionForest Scoring

Artifact:

`gpu/results/raw/expression_forest_scoring_20260724T192633Z-expression_forest_scoring.json`

Configuration:

- population: 512 expressions;
- samples: 512;
- variables: 3;
- trainable parameters per expression: 4;
- depth: 5;
- dtype: FP32;
- repeats: 60 measured, 20 warmups.

Median timings:

| Path | Median | Throughput |
| --- | ---: | ---: |
| raw fused score-and-grad helper | 0.0961 ms | 2.73e9 expression-sample pairs/s |
| public `ExpressionForest.mse_and_grad` | 0.1014 ms | 2.59e9 expression-sample pairs/s |
| materialized-leaf direct path | 0.1728 ms | 1.52e9 expression-sample pairs/s |

Derived ratios:

- public API over raw fused helper: 1.055x, about 5.5% wrapper overhead;
- raw fused helper over materialized-leaf direct path: 1.798x, bootstrap median
  95% interval [1.781, 1.837];
- peak allocated memory for the scored row: 33,712,128 bytes;
- all 512 scored expressions produced finite losses in this row.

Domain handling:

- static interval analysis reports candidate-level log-domain violations before
  evaluation;
- the fused runtime tracks invalid, domain-violation, and overflow fractions;
- any runtime-invalid expression receives `+inf` loss and zero parameter
  gradients, so invalid formulas cannot become competitive through NaN masking.

This is the first implemented version of the direct expression-forest product
boundary. It is still an EML-only, depth<=5, fixed-topology MVP; it is not yet
an SRBench-scale symbolic-regression result or a KeOps comparison.

## ConstantRefiner Milestone

Report:

`CONSTANT_REFINEMENT_REPORT.md`

The paper audit replaces the earlier LM-versus-Adam comparison with
same-algorithm LM baselines. At 12 steps and matched success, fused
normal-equation construction is:

- 1.874x [1.846, 1.897] to 2.240x [2.210, 2.247] faster than a materialized
  analytical Jacobian under the same PyTorch LM core;
- 3.120x [3.069, 3.154] to 3.151x [3.115, 3.159] faster than
  `torch.func.jacfwd`/`vmap` under the same LM core;
- 15.6x-19.0x slower end to end than matched JAX/XLA LM.

The strongest baseline therefore falsifies a complete-refiner performance
claim. Paired steady-state Nsight Systems profiles show 2,476
ArrayPull/PyTorch kernel instances versus 228 JAX/XLA instances for one fit.
Only 26 ArrayPull launches are the intended fused partial/reduction kernels;
the rest are
primarily PyTorch LM control and small-solve operations.

The canonical paper environment is isolated with `PYTHONNOUSERSITE=1`, the
recorded user-site directory is not on `sys.path`, the exact lock is installed,
and `pip check` reports no broken requirements.

Machine-readable evidence:

- `gpu/results/paper/central_results.json`;
- `gpu/results/paper/paper_readiness_decision.json`;
- `gpu/results/paper/profiles/constant_refinement_profile_summary.json`.

The 10-seed mixed-formula benchmark also favors JAX/XLA by roughly 15x over
compiled PyTorch on affine, exponential, and rational formulas. The native
ArrayPull formula runtime is a materialized correctness path, not a fused
mixed-expression result.

## Heterogeneous Ranking-Fidelity Milestone

Detailed report:

`RANKING_FIDELITY_REPORT.md`

Interpretive paper narrative:

`PAPER_STORY.md`

Principal evidence:

- `gpu/results/ranking_fidelity/20260725T070255Z-ranking_fidelity/raw.json`;
- `gpu/results/ranking_fidelity/20260725T070255Z-ranking_fidelity/paired_analysis.json`;
- `gpu/results/structural_amortization/20260725T071025Z-structural_amortization/raw.json`.

The configured study used 10 mixed-expression equation families, 4,096
candidates, 512 training and 512 held-out validation samples, five paired
seeds, and 0%/1% noise. A 32-step XLA LM validation score is the high-budget
local reference.

Across 100 paired banks, one damped ArrayPull Gauss-Newton trial improves:

- top-decile recall by 0.1756, bootstrap 95% interval [0.1537, 0.2707];
- Kendall tau by 0.3380, interval [0.3025, 0.4075];
- elite-25% reference recall by 0.2998, interval [0.2754, 0.3838].

The mixed ArrayPull and XLA implementations have minimum top-decile overlap
0.9927 and minimum Kendall tau 0.9948, so the ranking gain is algorithmic rather
than an implementation mismatch. The rational family is a negative control:
top-decile recall falls by 0.0415 [0.0268, 0.0585] even though global Kendall
correlation improves.

Warm systems timing favors ArrayPull:

- ArrayPull one-step median: 2.558 ms;
- matched padded XLA one-step median: 17.833 ms;
- median paired warm ratio: 6.985x.

Fresh compilation reverses the result:

- ArrayPull: 54.542 s;
- XLA: 9.447 s.

A 30-sample structural sweep over reuse ratios 1-256 places the median
compile-inclusive crossover at 2,925 population evaluations. ArrayPull wins
zero of seven rows at the configured 512-evaluation search horizon, where XLA
is approximately 2.96x-3.01x faster in total.

The scientific ranking gate passes, but the equal-time systems gate fails.
The original continuation protocol stopped before EvoGP/PySR integration. A
later controlled host study, summarized below, tests the bounded application
consequence without reopening the cold-start claim. Signature specialization
and adaptive scheduling remain unimplemented hypotheses.

## Controlled Live-Search Milestone

Detailed report:

`LIVE_SEARCH_REPORT.md`

Principal evidence:

- `gpu/results/live_search/20260725T121819Z-live_search/raw.json`;
- `gpu/results/live_search/20260725T121819Z-live_search/paired_analysis.json`;
- `gpu/results/live_search/20260725T121819Z-live_search/decision.json`.

The configured study used affine, quadratic, exponential, and rational
targets; ten paired seeds per family; six arms; 256-program populations; a
4,096-candidate budget; and a separate two-second accounted decision-path
host-search clock. Raw and one Adam recover zero equations under both budgets.

The matched-algorithm/configuration XLA arm improves candidate-budget exact
recovery over raw by 0.175 [0.075, 0.300]. This is bounded algorithmic
evidence, not score equivalence. Initial ArrayPull/XLA calibration has
top-decile overlap 1.0, Kendall tau 0.9862 across 237 finite pairs, and maximum
finite relative score difference 0.9727.

The live run measures each compile once and counterfactually charges it to the
warm search trajectories; it does not execute 40 independent cold launches:

- matched-algorithm/configuration XLA one-step population compile: 11.348 s;
- ArrayPull population compile: 54.612 s;
- accounted decision-path recovery for both compile-charged rows: 0.

Under the exact population shape/dtype cache contract, ArrayPull accounted
decision-path recovery is 0.30 [0.175, 0.450]. Cached ArrayPull broad selection
plus precompiled XLA elite fitting reaches 0.50 [0.350, 0.650]. Both gains
occur only on affine and quadratic; both arms recover zero exponential and
rational targets.

The clock excludes target-lineage and exact-recovery audits, whose durations
are retained in every trajectory. Cached ArrayPull preparation is excluded
only under the long-lived-process contract. The exact eight-elite audit fitter
is shared across all arms, while the 48-elite fitter is a hybrid-specific
cached exclusion. Excluded XLA preparation is retained in the raw artifact.
Each generation executes three scorer timing
repeats, while the clock charges their median as one modeled invocation. Mean
actual-worker/accounted-time ratios are 2.48x for raw, 2.65x for Adam, 3.04x
for cached ArrayPull, and 7.38x for the hybrid; one hybrid worker reaches
67.04 s. The ratios combine extra scorer repeats with excluded audits. This is
controlled accounted decision-path recovery, not literal end-to-end
wall-clock time to equation.

The hybrid also performs 768 full refinements under the candidate budget
versus 128 for each nonhybrid arm. It establishes recovery, not refinement
efficiency. The cached application gate passes; the cold systems and
main-track gates remain false.

## Workload Proxy Results

These remain `scientific_proxy` workloads, not validated real scientific
workloads.

Artifacts:

- `gpu/results/raw/workload_pde_20260724T181325Z-workload_pde.json`
- `gpu/results/raw/workload_likelihood_20260724T181329Z-workload_likelihood.json`
- `gpu/results/raw/workload_differentiable_optimization_20260724T181333Z-workload_differentiable_optimization.json`

End-to-end ArrayPull backend auto versus Inductor:

| Proxy | Speedup | Rewrite decision | Peak memory |
| --- | ---: | --- | --- |
| Burgers residual proxy | 1.005x | no rewrite | same as Inductor |
| Mixture likelihood proxy | 1.007x | no rewrite | same as Inductor |
| Nonlinear least-squares proxy | 0.985x | no rewrite | same as Inductor |

The backend correctly declines rewriting after local calibration. No proxy
passes the local speed or memory threshold.

## Profiler Explanation

Profiler summary:

`gpu/results/tables/profile_redesign_summary.json`

Raw Nsight captures:

Raw `.nsys-rep` and exported `.sqlite` profiler files are local-only artifacts
and are excluded from the published bundle because they can contain process and
environment metadata. The parsed profiler summaries are retained under
`gpu/results/tables/`, and fresh captures can be regenerated with
`gpu/scripts/run_profiling.sh`.

Profile highlights for depth 5, batch 64:

- Old per-level recompute path: 10 `_eml_level_forward_kernel` launches and 5
  `_eml_level_backward_kernel` launches.
- Direct whole-tree path: 1 `_eml_chunk_forward_kernel` launch and 1
  `_eml_chunk_backward_kernel` launch.
- Direct chunk4 checkpointed path: 4 total `_eml_chunk_forward_kernel` launches
  and 2 `_eml_chunk_backward_kernel` launches for forward plus backward.
- Inductor path: 3 Inductor-generated Triton kernels.
- Forced backend whole-tree path: 2 `_eml_chunk_forward_kernel` launches, 1
  `_eml_chunk_backward_kernel` launch, plus dispatcher-visible
  `arraypull::eml_tree_chunked` and `arraypull::eml_tree_chunked_backward`.

Mechanism:

1. Direct whole-tree gains are mainly launch-count and level-boundary memory
   reductions.
2. Chunked fusion reduces launches relative to per-level fusion but less than
   full whole-tree fusion.
3. Backend integration currently loses because the registered custom-op/AOT
   path adds enough overhead and recomputation to erase the direct kernel gain.
4. Inductor remains superior for the user-facing backend path in the tested
   rows.
5. Nsight Compute occupancy/register/local-memory metrics are unavailable
   because local counter access failed with `ERR_NVGPUCTRPERM`.

## Negative Controls

Observed or tested negative cases:

- Backend auto rejects shallow depth-2 regions.
- Backend auto rejects all tested EML rewrites after local calibration because
  forced registered rewrites lose to Inductor.
- Forced backend whole-tree and chunked rewrites lose to Inductor.
- Generic add, multiply, and affine-sigmoid per-level Triton paths do not beat
  Inductor.
- Workload proxies receive no rewrite and show no meaningful end-to-end gain.
- Legacy autograd Function vmap remains explicitly xfailed.

## Local Gate Decision

Machine-readable decision:

`gpu/results/local_gpu_gate_decision.json`

Result: local optimization gate failed.

Reasons:

- The deterministic first-order CUDA suite passes and the FP64-bounded stable
  subset passes; unconditional mixed-expression FP32 correctness does not.
- Direct whole-tree kernels produced multiple nontrivial synthetic wins.
- The user-facing backend-integrated forced rewrites did not beat Inductor.
- No workload proxy reached the required speed or memory threshold.
- Nsight Compute counter evidence is missing.

## Final GPU Establishment Decision

Machine-readable decision:

`gpu/results/gpu_gate_decision.json`

Result: final GPU establishment gate failed.

Blocking items:

- only one GPU architecture was tested;
- no real validated scientific workloads were tested;
- backend-integrated rewrites do not beat Inductor on measured rows;
- matched JAX/XLA LM is 15.6x-19.0x faster than the current complete
  ArrayPull/PyTorch refiner;
- fresh heterogeneous ArrayPull compilation does not amortize within the
  configured 512-population search horizon;
- signature-specialized and adaptive hot/cold execution are unimplemented;
- finite but ill-conditioned FP32 expressions are not yet detected,
  simplified, or safely rejected;
- controlled-host recovery improves only under declared cache contracts and
  only on affine and quadratic; cold recovery and refinement efficiency fail;
- no mature symbolic-regression baseline has been included;
- workload proxies do not show meaningful end-to-end improvement;
- Nsight Compute occupancy/register/memory-traffic evidence is unavailable;
- fused higher-order derivative kernels are not implemented.

## Reproduction Commands

```bash
conda activate arraypull-paper-repro
python -m pytest gpu/tests -q
python gpu/benchmarks/same_algorithm_lm.py --config-name same_algorithm_central_2048x512
python gpu/benchmarks/same_algorithm_lm.py --config-name same_algorithm_central_8192x512_noise
python gpu/benchmarks/same_algorithm_lm.py --config-name same_algorithm_central_2048x2048_right
python gpu/benchmarks/mixed_formula_refinement.py --config-name mixed_formula_central
python gpu/benchmarks/ranking_fidelity.py
python gpu/benchmarks/structural_amortization.py
python gpu/benchmarks/ranking_fidelity_analysis.py
python gpu/benchmarks/heterogeneous_correctness.py
python gpu/benchmarks/live_search.py
python gpu/benchmarks/live_search_analysis.py \
  input.raw=gpu/results/live_search/20260725T121819Z-live_search/raw.json \
  output.analysis=gpu/results/live_search/20260725T121819Z-live_search/paired_analysis.json \
  output.decision=gpu/results/live_search/20260725T121819Z-live_search/decision.json
nsys profile --trace=cuda,nvtx,osrt --sample=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite=true \
  --output=gpu/results/paper/profiles/fused_lm_clean_py311_torch2.11 \
  python gpu/profiling/profile_same_algorithm_lm.py \
  --config-name profile_same_algorithm_arraypull
nsys profile --trace=cuda,nvtx,osrt --sample=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite=true \
  --output=gpu/results/paper/profiles/jax_lm_clean_py311_jax0.6.2 \
  python gpu/profiling/profile_same_algorithm_lm.py \
  --config-name profile_same_algorithm_jax
python gpu/profiling/compare_lm_profiles.py \
  --arraypull gpu/results/paper/profiles/fused_lm_clean_py311_torch2.11.nsys-rep \
  --jax gpu/results/paper/profiles/jax_lm_clean_py311_jax0.6.2.nsys-rep
python gpu/scripts/validate_paper_environment.py
python gpu/scripts/build_paper_evidence.py
python gpu/scripts/checksum_paper_artifacts.py
```

The canonical matrices and profiler cases are Hydra/OmegaConf configurations
under `gpu/benchmarks/config/`. The older architecture-redesign commands and
artifacts remain preserved as preliminary historical evidence, but are not
inputs to the paper audit.

CPU manifest verification:

```bash
conda activate base
python scripts/verify_bundle.py
```

## Supported Claims

- ArrayPull now has direct whole-tree and chunked Triton EML kernels for tested
  balanced trees.
- A narrow explicit `ExpressionProgram` and same-signature `ExpressionForest`
  MVP exists for balanced EML trees.
- Direct whole-tree kernels substantially reduce launch count and improve
  synthetic EML kernel-level runtime on the local RTX 4090.
- The measured `ExpressionProgram.value_and_grad` wrapper overhead is within
  10% of the raw direct whole-tree value-and-grad helper for depth 5, batch 256.
- Compact EML `ExpressionForest.mse_and_grad` computes per-expression MSE
  losses and trainable-parameter gradients directly on CUDA for tested depth<=5
  cases, with about 5.5% public-wrapper overhead on the recorded quick row.
- Compact EML `ExpressionForest.normal_equations` and `ConstantRefiner` can
  refine depth-1 EML constants with batched LM for up to 8 parameter slots in
  the tested CUDA benchmark.
- The fused normal-equation provider improves the same PyTorch LM loop over
  materialized analytical and `torch.func` providers on three configured
  depth-1 EML rows.
- A mixed native formula IR and SymPy frontend pass the configured correctness
  tests; `FormulaProgram` remains the materialized reference path.
- A separate fused heterogeneous Triton interpreter computes population-level
  loss, `J^T r`, and `J^T J` for the tested mixed postfix programs and matches
  FP64 on the configured reference-stable subsets.
- One damped Gauss-Newton trial materially improves fixed-bank top-decile
  recall, Kendall correlation, and elite survival over raw initial-constant
  loss in the configured ten-family study.
- Matched-algorithm/configuration Gauss-Newton selection improves
  candidate-budget exact recovery by 0.175 [0.075, 0.300] over raw in the
  controlled four-family host.
- Cached ArrayPull and the cached ArrayPull/precompiled-XLA hybrid improve
  recovery on the controlled accounted decision-path host-search clock under
  their declared contracts, with aggregate gains 0.30 [0.175, 0.450] and 0.50
  [0.350, 0.650].
- The fused heterogeneous scorer is faster than matched padded XLA in warm
  steady state on the tested RTX 4090 shape.
- A registered custom op with fake/autograd/vmap hooks exists and can be
  lowered by Inductor.
- The default backend is conservative and falls back to Inductor after local
  calibration.
- Matched EML regions can be reduced from 156 FX call nodes to one custom op.

## Unsupported Claims

- ArrayPull is not GPU-established.
- ArrayPull does not yet provide user-facing `torch.compile(...,
  backend="arraypull")` runtime superiority over TorchInductor.
- ArrayPull does not yet provide per-signature mixed-operator specialization,
  adaptive hot/cold scheduling, a KeOps comparison, or SRBench-scale
  symbolic-regression evidence.
- ArrayPull does not beat matched JAX/XLA LM end to end.
- ArrayPull does not beat matched-algorithm/configuration XLA
  compile-inclusive for a fresh or short heterogeneous search.
- ArrayPull does not yet detect or safely reject all finite but numerically
  unstable FP32 mixed expressions.
- ArrayPull does not demonstrate universal, cold-start, mature-baseline, or
  literal end-to-end time-to-equation improvement outside the controlled
  accounted decision-path host-search clock.
- The hybrid does not reduce refinement work, and cached recovery does not
  extend to the tested exponential or rational targets.
- Fused Triton normal-equation kernels for deeper EML trees and
  signature-specialized heterogeneous programs are not implemented.
- No real scientific workload gain has been established.
- No cross-architecture reproducibility has been established.
- No multi-GPU scaling claim has been tested.
- Nsight Compute register/occupancy/memory-traffic evidence is incomplete.

## Scientific Conclusion

CPU dispatch compression, fused normal-equation construction, and fused
mixed-program sufficient statistics are effective local mechanisms. One
Gauss-Newton trial also improves candidate ranking and elite survival across
the tested mixed-expression banks. In the controlled live host, the
matched-algorithm/configuration XLA arm improves candidate-budget recovery,
while cached ArrayPull and the hybrid improve accounted decision-path recovery
only on affine and quadratic. The clock excludes lineage/recovery audits and declared
preparations and models one scorer invocation from the median of three worker
timing repeats; actual workers are materially longer for instrumentation and
audit reasons. The hybrid also spends about six times the refinements.

ArrayPull remains 6.985x faster than matched padded XLA in warm one-step
scoring, but adding the separately measured 54.612-second compile to each warm
trajectory produces zero accounted decision-path recovery. This
counterfactual cold charge, not a repeated-cold-launch distribution, blocks a
cold-start systems claim.
Finite, ill-conditioned FP32 programs remain an explicit correctness boundary,
and the live calibration shows numerical divergence rather than matched
scores. The current identity remains a fused sufficient-statistics evaluator
with credible ranking and bounded cached-host recovery, not an established
symbolic-search system or an ICLR-ready end-to-end result.
