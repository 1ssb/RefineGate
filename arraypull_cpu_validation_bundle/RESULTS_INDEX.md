# Validation evidence inventory

This is an inventory of generated evidence, not a statement that raw outputs
are tracked in Git. Restore a published artifact at the listed paths or
regenerate the runs before performing checksum-level audits. Source control
retains configurations, analysis code, and human-readable conclusions only.

For an evidence-backed project assessment and phased next-step plan, read
[`CURRENT_STATE_AND_FUTURE_WORK.md`](CURRENT_STATE_AND_FUTURE_WORK.md).

## Transfer-v1 decisions

The latest continuation stopped at its first predeclared gate. These compact
decision summaries are tracked source records; bulk run outputs remain
ignored:

- `NUMERICAL_CONTAINMENT_DECISION.json` — five of seven checks pass, but
  FP64 fallback and scorer overhead fail;
- `LITERAL_TIMING_DECISION.json` — the typed timing/replay core is ready, but
  no live executor or result-bearing timing run was authorized;
- `TRANSFER_DECISION.json` — the `32`-task, `960`-job PySR plan is frozen and
  the native runtime is qualified, but no comparative transfer run was
  launched.

Regenerate the ignored containment evidence from the repository root with:

```bash
PYTHONNOUSERSITE=1 python benchmarks/numerical_containment.py
```

## Canonical runs

| Run | Profile | Checks | Purpose | Evidence |
|---|---|---:|---|---|
| `20260724T104703Z-smoke` | smoke | 118/118 | Fast complete integrity and adversarial check using the repaired public runner | `results.json`, `claims.json`, `report.md` |
| `20260724T103714Z-standard` | standard replicate A | 722/722 | First five-seed CPU evidence matrix | `results.json`, `claims.json`, `report.md`, `tables/*.csv` |
| `20260724T104825Z-standard` | standard replicate B — canonical | 722/722 | Independent reproduction with the repaired public runner: full legacy replay, float32/float64 PyTorch contracts, performance grids, focused Inductor comparison, optimization, and random stress | `results.json`, `claims.json`, `report.md`, `tables/*.csv` |
| `20260725T050104Z-smoke` | smoke, earlier paper-audit integrity run | 118/118 | Post-paper-audit CPU regression check on the local Intel workstation | `results.json`, `claims.json`, `report.md` |
| `20260725T064438Z-smoke` | smoke, latest integrity run | 118/118 | Post-ranking-continuation CPU regression check on the local Intel workstation | `results.json`, `claims.json`, `report.md` |

`results/LATEST` points to the latest smoke integrity run. The canonical CPU
performance matrix remains `20260724T104825Z-standard`. The `full` and `soak`
profiles are supplied for external replication but were not executed in the
included environment.

## Canonical standard-run headline evidence

- Fused NumPy EML: best tested median 2.82×; 16/16 rows had a 95% bootstrap lower bound above 1.
- Reusable pullback: best tested median 2.43×; 9/12 rows had a 95% bootstrap lower bound above 1.
- One-line backend: best tested median 70.45× against eager nodewise PyTorch on an exact balanced EML tree; 18/18 depth≥5 rows were statistically separated.
- Focused Inductor crossover: best 1.11× steady state; only 1/2 rows exceeded 1.05×, so this remains preliminary.
- Exact-AD SciPy bridge: best 5.37× median speedup and 65× fewer objective evaluations.
- Matrix-free Gauss–Newton tables are included separately; they compare exact products with dense Jacobian construction and record accuracy, element counts, and paired timing intervals.

The earlier standard replicate independently passed the same 722 checks. Its timing medians differ modestly, as expected for wall-clock experiments, while every correctness and claim-count gate agrees.

## GPU redesign-cycle evidence

The focused RTX 4090 GPU redesign cycle is summarized in `gpu/GPU_REPORT.md`.
The local and final GPU gate decisions remain negative:

- `gpu/results/local_gpu_gate_decision.json`
- `gpu/results/gpu_gate_decision.json`

Principal artifacts:

- frozen preliminary run: `gpu/results/runs/20260724-rtx4090-torch2.9.1-preliminary/`
- architecture comparison: `gpu/results/raw/architecture_comparison_20260724T180605Z-architecture_comparison.json`
- memory benchmark: `gpu/results/raw/memory_benchmark_20260724T180704Z-memory_benchmark.json`
- generic ablation: `gpu/results/raw/generic_operator_ablation_20260724T180725Z-generic_operator_ablation.json`
- proxy workloads: `gpu/results/raw/workload_pde_20260724T181325Z-workload_pde.json`, `gpu/results/raw/workload_likelihood_20260724T181329Z-workload_likelihood.json`, `gpu/results/raw/workload_differentiable_optimization_20260724T181333Z-workload_differentiable_optimization.json`
- expression-program overhead: `gpu/results/raw/expression_program_overhead_20260724T185047Z-expression_program_overhead.json`
- compact expression-forest scoring: `gpu/results/raw/expression_forest_scoring_20260724T192633Z-expression_forest_scoring.json`
- constant refinement full grid: `gpu/results/raw/constant_refinement_20260724T200741Z-constant_refinement.json`
- constant refinement SciPy subset: `gpu/results/raw/constant_refinement_20260724T200716Z-constant_refinement.json`
- constant refinement summary: `results/constant_refinement/summary.json`
- profiler summary: `gpu/results/tables/profile_redesign_summary.json`
- raw Nsight captures: local-only artifacts, excluded from the published bundle
  because they can contain process and environment metadata. Regenerate with
  `gpu/scripts/run_profiling.sh` when needed.

The strongest result is a direct synthetic whole-tree Triton kernel speedup over
Inductor, and the explicit `ExpressionProgram.value_and_grad` wrapper is within
10% of the raw direct helper in the measured narrow MVP. The compact
`ExpressionForest.mse_and_grad` public API adds about 5.5% over its raw fused
helper and is 1.80x faster than the materialized-leaf direct path on the local
quick scoring row. The user-facing backend-integrated rewrite still loses to
Inductor and the default auto policy falls back. This is not a GPU
establishment result.

The canonical constant-refinement audit is documented in
`CONSTANT_REFINEMENT_REPORT.md` and `PAPER_READINESS_REPORT.md`. Fused
normal-equation construction beats materialized and `torch.func` providers
inside the same PyTorch LM loop, but matched JAX/XLA LM is approximately
15.6x-19.0x faster end to end. The paper-readiness gate therefore remains
negative.

Canonical paper artifacts:

- environment: `gpu/results/paper/environment_py311_torch2.11_cu128.json`
- central evidence: `gpu/results/paper/central_results.json`
- decision: `gpu/results/paper/paper_readiness_decision.json`
- checksums: `gpu/results/paper/SHA256SUMS`
- profile summary: `gpu/results/paper/profiles/constant_refinement_profile_summary.json`
- 10-seed mixed formulas: `gpu/results/paper/mixed_formula_refinement/20260725T051907Z-mixed_formula_refinement/raw.json`

## Heterogeneous ranking-fidelity evidence

The continuation study is documented in `RANKING_FIDELITY_REPORT.md`.
It uses a fused mixed-postfix Triton interpreter and a matched padded XLA
reference on 100 paired candidate banks:

- ranking raw data:
  `gpu/results/ranking_fidelity/20260725T070255Z-ranking_fidelity/raw.json`
- paired 10,000-resample analysis:
  `gpu/results/ranking_fidelity/20260725T070255Z-ranking_fidelity/paired_analysis.json`
- strict continuation decision:
  `gpu/results/ranking_fidelity/20260725T070255Z-ranking_fidelity/decision_strict.json`
- per-candidate score vectors:
  `gpu/results/ranking_fidelity/20260725T070255Z-ranking_fidelity/scores/`
- structural-amortization raw data:
  `gpu/results/structural_amortization/20260725T071025Z-structural_amortization/raw.json`
- FP64-bounded heterogeneous correctness:
  `gpu/results/heterogeneous_correctness/20260725T070201Z-heterogeneous_correctness/raw.json`
- research identity:
  `gpu/results/research_identity_decision.json`

One Gauss-Newton trial improves paired median top-decile recall by 0.1756
[0.1537, 0.2707], Kendall tau by 0.3380 [0.3025, 0.4075], and
elite-25% reference recall by 0.2998 [0.2754, 0.3838]. ArrayPull is 6.985x
faster than matched padded XLA in warm one-step scoring.

Fresh compilation is the decisive negative result. ArrayPull takes 54.542 s
versus 9.447 s for XLA and crosses over only after about 2,925 population
evaluations. It wins zero of seven structural-reuse rows at the configured
512-evaluation horizon. The scientific ranking gate passes and the equal-time
systems gate fails. The original continuation stopped at that point; the later
controlled-host study below tests the algorithmic consequence without
reopening the cold systems claim.

The FP64 audit passes every comparison on reference-stable subsets but retains
0-4 unstable programs per 64-program worst-case-enriched subset.
Unconditional FP32 scientific correctness is false.

## Controlled live-search evidence

The bounded generational follow-up is documented in
`LIVE_SEARCH_REPORT.md`. Canonical artifacts are:

- raw paired records and timing:
  `gpu/results/live_search/20260725T121819Z-live_search/raw.json`;
- paired 10,000-resample analysis:
  `gpu/results/live_search/20260725T121819Z-live_search/paired_analysis.json`;
- decision:
  `gpu/results/live_search/20260725T121819Z-live_search/decision.json`;
- resolved Hydra configuration:
  `gpu/results/live_search/20260725T121819Z-live_search/resolved_config.yaml`;
- per-arm generation trajectories:
  `gpu/results/live_search/20260725T121819Z-live_search/traces/`.

The study contains four families, ten paired seeds, and six arms. Raw and one
Adam have zero recovery under both candidate and accounted host-search
budgets. Matched-algorithm/configuration XLA lookahead improves
candidate-budget recovery by 0.175 [0.075, 0.300].

Under the declared exact-shape/dtype cache contract, ArrayPull recovery on the
two-second accounted decision-path host-search clock is 0.30
[0.175, 0.450], while the cached ArrayPull plus precompiled-XLA hybrid reaches
0.50 [0.350, 0.650]. Both recover only affine and quadratic and remain at zero
on exponential and rational. The hybrid performs 768 candidate-budget full
refinements versus 128 for each nonhybrid arm, so no refinement-efficiency
claim is supported.

The counterfactual compile-charged ArrayPull row adds one separately measured
54.612-second compile to each warm trajectory and has zero accounted
decision-path recoveries; it is not a repeated-cold-launch measurement.
Target-lineage and exact-recovery audit durations are excluded from the
decision-path clock. Cached ArrayPull preparation is excluded under its
declared contract; the eight-elite audit fitter is shared across arms, while
the 48-elite fitter is a hybrid-specific cached exclusion. Each generation executes three
scorer timing repeats, while the clock charges their median as one modeled
invocation. Actual workers are materially longer for instrumentation and audit
reasons. Initial ArrayPull versus
matched-algorithm/configuration XLA calibration has top-decile overlap 1.0 but
Kendall tau 0.9862 and maximum finite relative score difference 0.9727. These
are not matched scores. The cached application gate passes; the cold systems
and main-track gates remain false.

## Traceability

The machine-readable path is:

```text
claim -> results/<run>/claims.json
      -> results/<run>/results.json
      -> results/<run>/tables/*.csv
      -> configs/<profile>.json
      -> run_validation.py and validation/*.py
```

Externally restored reference measurements under `reference_results/` and
`subject/paper/results*.json` are never acceptance oracles.
