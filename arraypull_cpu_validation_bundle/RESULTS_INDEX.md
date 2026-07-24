# Included validation evidence

## Canonical runs

| Run | Profile | Checks | Purpose | Evidence |
|---|---|---:|---|---|
| `20260724T104703Z-smoke` | smoke | 118/118 | Fast complete integrity and adversarial check using the repaired public runner | `results.json`, `claims.json`, `report.md` |
| `20260724T103714Z-standard` | standard replicate A | 722/722 | First five-seed CPU evidence matrix | `results.json`, `claims.json`, `report.md`, `tables/*.csv` |
| `20260724T104825Z-standard` | standard replicate B — canonical | 722/722 | Independent reproduction with the repaired public runner: full legacy replay, float32/float64 PyTorch contracts, performance grids, focused Inductor comparison, optimization, and random stress | `results.json`, `claims.json`, `report.md`, `tables/*.csv` |

`results/LATEST` points to the canonical standard rerun. The `full` and `soak` profiles are supplied for external replication but were not executed in the included environment.

## Canonical standard-run headline evidence

- Fused NumPy EML: best tested median 2.82×; 16/16 rows had a 95% bootstrap lower bound above 1.
- Reusable pullback: best tested median 2.43×; 9/12 rows had a 95% bootstrap lower bound above 1.
- One-line backend: best tested median 70.45× against eager nodewise PyTorch on an exact balanced EML tree; 18/18 depth≥5 rows were statistically separated.
- Focused Inductor crossover: best 1.11× steady state; only 1/2 rows exceeded 1.05×, so this remains preliminary.
- Exact-AD SciPy bridge: best 5.37× median speedup and 65× fewer objective evaluations.
- Matrix-free Gauss–Newton tables are included separately; they compare exact products with dense Jacobian construction and record accuracy, element counts, and paired timing intervals.

The earlier standard replicate independently passed the same 722 checks. Its timing medians differ modestly, as expected for wall-clock experiments, while every correctness and claim-count gate agrees.

## Development evidence

`archive/development_runs/` preserves early harness runs, including the run that detected a malformed depth-one negative control. `archive/precanonical_harness/` preserves a superseded parallel runner and its output. These files are historical and are not used by the canonical claim ledger.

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
- profiler summary: `gpu/results/tables/profile_redesign_summary.json`
- raw Nsight captures: local-only artifacts, excluded from the published bundle
  because they can contain process and environment metadata. Regenerate with
  `gpu/scripts/run_profiling.sh` when needed.

The strongest result is a direct synthetic whole-tree Triton kernel speedup over
Inductor, and the explicit `ExpressionProgram.value_and_grad` wrapper is within
10% of the raw direct helper in the measured narrow MVP. The user-facing
backend-integrated rewrite still loses to Inductor and the default auto policy
falls back. This is not a GPU establishment result.

## Traceability

The machine-readable path is:

```text
claim -> results/<run>/claims.json
      -> results/<run>/results.json
      -> results/<run>/tables/*.csv
      -> configs/<profile>.json
      -> run_validation.py and validation/*.py
```

Reference measurements under `reference_results/` and `subject/paper/results*.json` are never acceptance oracles.
