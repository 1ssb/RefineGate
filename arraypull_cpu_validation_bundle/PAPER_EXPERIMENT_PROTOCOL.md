# ArrayPull Paper Experiment Protocol

## Research Question

Can population-wide Gauss-Newton lookahead rank symbolic structures by
post-refinement potential cheaply enough to improve equation recovery under a
fixed search budget, and can ArrayPull's fused sufficient-statistics engine
provide a useful implementation of that scorer?

The current evidence establishes improved offline ranking, a warm execution
advantage on one tested GPU shape, and a bounded controlled-host recovery gain.
The live gain is limited to a declared cache contract and two of four tested
families; it does not establish a cold-start ArrayPull systems advantage.

## Hypotheses

| ID | Hypothesis | Decisive comparison |
| --- | --- | --- |
| H1 | Fused `J^T r`/`J^T J` construction avoids Jacobian materialization. | Fused versus materialized analytical Jacobian under the same LM core |
| H2 | Generated derivatives beat framework AD for normal-equation construction. | Fused versus `torch.func.jacfwd`/`vmap` |
| H3 | The complete ArrayPull refiner beats the strongest compiled implementation. | ArrayPull versus matched JAX/XLA LM |
| H4 | ArrayPull is advantageous for heterogeneous transient populations. | Generic ArrayPull versus matched padded XLA with compilation charged; signature bucketing remains a future ablation |
| H5 | One-step Gauss-Newton lookahead predicts post-refinement ranking better than initial loss. | Paired fixed-bank ranking against high-budget XLA LM |
| H6 | Better lookahead ranking improves scientific discovery under a fixed budget. | Equal-budget live search with raw, matched-algorithm/configuration XLA, and ArrayPull scoring |

H1 and H2 pass on the current narrow family. H3 is falsified. H4 has a split
result: warm runtime is positive, but the compile-inclusive 512-evaluation gate
is negative. H5 passes on the configured ten-family fixed-bank study. H6
has bounded controlled-host support: matched-algorithm/configuration XLA
improves candidate-budget recovery, while cached ArrayPull and the cached
hybrid improve accounted decision-path recovery only on affine and quadratic.
Compile-charged ArrayPull fails. This does not relax the separate systems or
main-track scientific gates.

## Baselines

Central same-algorithm baselines:

1. ArrayPull fused normal equations plus shared PyTorch LM core.
2. Materialized analytical Jacobian plus the same LM core.
3. `torch.func.jacfwd`/`vmap` plus the same LM core.
4. JAX/XLA with matched LM equations and fixed-step control flow.

Mixed-formula baselines:

1. ArrayPull native analytical-Jacobian runtime.
2. `torch.compile` over the same native runtime.
3. JAX `jacfwd` with JIT-compiled LM.
4. SciPy `least_squares` with exact Jacobians on an explicitly labeled CPU
   subset.

Heterogeneous ranking baselines:

1. Raw loss at the initial constants.
2. Gradient norm.
3. One Adam trial.
4. One fused ArrayPull Gauss-Newton trial.
5. One matched padded XLA Gauss-Newton trial.
6. A 32-step XLA LM held-out validation score as the high-budget reference.
7. Raw or ArrayPull broad selection followed by XLA elite scores.

Application baselines required before submission:

- PySR under equal operators, data, seed count, and wall-clock budget.
- EvoGP or another GPU tree-population baseline.
- Gpufit for supported fixed model families.
- KeOps only for matched formula-reduction experiments.

JAXFit 0.0.5 was audited and found incompatible with the frozen JAX 0.6.2
module layout without a compatibility shim. It is excluded from the canonical
environment and is not silently reported as an executed baseline.

## Configuration

All experiment matrices live under `gpu/benchmarks/config/` and are resolved
into each run directory by Hydra/OmegaConf. Central configurations are:

- `same_algorithm_central_2048x512.yaml`
- `same_algorithm_central_8192x512_noise.yaml`
- `same_algorithm_central_2048x2048_right.yaml`
- `mixed_formula_central.yaml`
- `ranking_fidelity.yaml`
- `ranking_fidelity_analysis.yaml`
- `live_search.yaml`
- `live_search_analysis.yaml`
- `structural_amortization.yaml`
- `heterogeneous_correctness.yaml`
- `paper_evidence.yaml`

Do not add benchmark matrices as hard-coded Python lists or undocumented shell
loops. New sweeps require a named config checked into the repository.

## Measurement Rules

- Use synchronized wall-clock timing for cross-framework results.
- Record CUDA events for PyTorch device-time diagnostics.
- Separate compilation from warm execution.
- Randomize method order within each seed.
- Use at least 10 seeds and 3 measured repeats for central rows.
- Preserve all timing samples and resolved configuration.
- Report median, IQR, bootstrap 95% confidence interval, success rate, final
  loss, parameter error, and successful refinements per second.
- Report both wins and losses.
- Treat runs below approximately 1 ms cautiously and include larger population
  rows.
- For ranking, retain every candidate score vector and report paired
  top-fraction recall, false-discard, Kendall, Spearman, NDCG, and
  high-budget-elite survival.
- Sweep structural reuse as `rho=P/G`, report signature entropy, and keep
  generic, specialized, and projected costs explicitly separated.

## Correctness Rules

- Compare `J^T r` and `J^T J` with an explicitly formed Jacobian on small cases.
- Check symmetry and positive semidefiniteness within dtype-specific tolerance.
- Cover 1-8 parameters, reused parameters, invalid domains, odd shapes, noise,
  rank deficiency, and solve failure isolation.
- Enrich analytical subsets with the largest cross-framework disagreements,
  compare FP32 references and fused outputs against FP64, and report unstable
  programs separately. Reference instability may bound a claim but may not be
  hidden by wider tolerances.
- Strict mode must preserve mathematical semantics. Protected mode, if added,
  must record protection events and cannot establish exact recovery.
- Final symbolic candidates require SymPy simplification, high-precision
  numerical checks, held-out data, and extrapolation checks where appropriate.

## Statistical Decision Rules

The implementation gate requires all of:

1. At least 1.5x successful-fit throughput or at most 0.70x time to target
   versus the strongest same-algorithm baseline on at least three distinct
   formula families.
2. Success rate within five percentage points of the strongest baseline.
3. Bootstrap 95% confidence-interval lower bound above 1.05x for claimed speed
   wins.
4. No comparison based only on an unequal-scale CPU subset.

The scientific gate additionally requires:

1. Better time to exact recovery or target test error under equal wall-clock
   budgets on at least two benchmark groups.
2. At least 10 seeds per problem.
3. Held-out and extrapolation evaluation.
4. A mature symbolic-regression baseline.
5. Reproduction on two GPU architectures.

The bounded ranking continuation gate requires all of:

1. At least one configured ranking gain threshold across a majority of
   equation families: +0.10 top-decile recall, 25% relative false-discard
   reduction, or +0.15 Kendall tau.
2. Paired family intervals with a positive lower bound for the metric used to
   pass.
3. Cross-framework one-step agreement above 0.99 top-decile overlap and
   Kendall tau on every central bank.
4. A compile-inclusive ArrayPull advantage within the configured realistic
   search horizon.

Failure of item 4 forbids claiming an ArrayPull-specific equal-time systems
advantage. It does not forbid a controlled host-search experiment whose purpose
is to test the algorithmic consequence of improved ranking. Such an experiment
must include matched-algorithm/configuration XLA lookahead, charge ArrayPull
cold compilation, label cached execution separately, and avoid attributing
shared lookahead gains to ArrayPull alone.

The live-search application gate requires at least one of:

1. at least 10 percentage points higher exact recovery under an equal
   predeclared timing budget;
2. equal recovery with at least 30% fewer full candidate refinements;
3. materially fewer generated candidates to first exact recovery;
4. better held-out error or expression complexity under an equal predeclared
   timing budget.

A large end-to-end speedup is not mandatory if search quality or compute
allocation improves materially under a controlled equal-budget comparison.
For the canonical bounded study, this application gate uses the accounted
decision-path clock defined below; it is not the literal wall-clock scientific
gate above.

Canonical result status: the controlled four-family, ten-seed study passes this
bounded application gate for the explicitly cached ArrayPull and hybrid arms.
Matched-algorithm/configuration XLA also improves candidate-budget recovery by
`0.175` `[0.075, 0.300]`, despite bounded score divergence. The
counterfactual cold-charge ArrayPull row adds one separately measured
`54.612 s` compile to each warm trajectory and has zero accounted
decision-path recoveries; it is not a repeated-cold-launch measurement. Raw
and one Adam recover nothing; exponential and rational remain zero for every
arm.

The two-second result is an accounted decision-path host-search clock:
target-lineage and exact-recovery audit time is excluded and retained
separately. Each generation executes three scorer timing repeats, while the
clock charges their median as one modeled invocation. Exact-shape/dtype
ArrayPull preparation is excluded only for the declared cached arm. The
eight-elite audit fitter is shared across all arms; the 48-elite fitter is a
hybrid-specific cached exclusion.
Actual worker time is therefore materially larger than accounted time for
instrumentation and audit reasons. The mature-baseline, second-architecture,
and unconditional-correctness requirements above remain unsatisfied.

## Reproduction

```bash
bash gpu/scripts/create_paper_environment.sh arraypull-paper-repro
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

The maintained direct package set is declared in
`gpu/environment-paper-py311-cu128.yml`; full installed-environment snapshots
are generated evidence and are published outside Git. All benchmark matrices and
profile cases are resolved from Hydra/OmegaConf YAML files in
`gpu/benchmarks/config/`; command-line lists are not the source of truth.

## Primary Method References

- Constant-optimizer benchmarking:
  <https://arxiv.org/abs/2412.02126>
- SciPy exact-Jacobian least squares:
  <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html>
- PyTorch `jacfwd` baseline:
  <https://docs.pytorch.org/docs/2.9/generated/torch.func.jacfwd.html>
- Gpufit batched GPU LM:
  <https://pmc.ncbi.nlm.nih.gov/articles/PMC5691161/>
- JAXFit:
  <https://arxiv.org/abs/2208.12187>
- SRBench:
  <https://arxiv.org/abs/2107.14351>
- PySR:
  <https://github.com/MilesCranmer/PySR>
- EvoGP:
  <https://github.com/EMI-Group/evogp>
- SAGE-Fit:
  <https://arxiv.org/abs/2605.23272>
- JAXopt Levenberg-Marquardt:
  <https://jaxopt.github.io/stable/_autosummary/jaxopt.LevenbergMarquardt.html>
