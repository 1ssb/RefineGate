# ArrayPull Paper Claim Ledger

Status: evidence-backed research prototype; not submission ready.

This ledger separates measured claims from hypotheses. A claim may move into the
supported section only when its configured experiment, raw samples, confidence
intervals, environment, and failure cases are retained.

## Supported

| Claim | Scope | Evidence |
| --- | --- | --- |
| The depth-1 compact EML kernel constructs `0.5*MSE`, `J^T r`, and `J^T J` without materializing `[programs, samples, parameters]`. | FP32, `K <= 8`, RTX 4090 | `gpu/results/paper/central_results.json` |
| Fused normal equations improve the same PyTorch LM state machine over materialized analytical Jacobians. | Three configured rows, 30 timings per row | 1.874x, 2.224x, and 2.240x; all bootstrap 95% CI lower bounds exceed 1.84x |
| Fused normal equations improve the same PyTorch LM state machine over `torch.func.jacfwd`/`vmap`. | Same rows | 3.120x, 3.151x, and 3.136x |
| Fused construction substantially lowers PyTorch allocator peak memory. | 2,048 programs, 512 samples, 12 steps | 90.3% below materialized analytical Jacobians and 88.0% below `torch.func` |
| The hardened LM implementation uses gain-ratio acceptance, adaptive damping, diagonal scaling, solve jitter, and per-expression convergence state. | Tested API | `arraypull/optim/lm_core.py`, canonical tests |
| The native formula IR supports arithmetic, division, square, exp, log, sin, and cos with analytical forward-mode derivatives. | Correctness path, not fused | `arraypull/expression/native_ir.py`, `arraypull/runtime/formula.py` |
| Native formulas round-trip through SymPy and match the reference on 25 configured formulas. | Canonical CUDA test suite | `gpu/tests/test_native_formula.py` |
| A fused mixed-operator Triton interpreter constructs per-program loss, `J^T r`, and `J^T J` without materializing the population Jacobian. | FP32, 4 parameter slots, at most 16 tested postfix instructions, RTX 4090; bounded to FP32-reference-stable programs | `arraypull/kernels/heterogeneous_stats.py`; `gpu/results/heterogeneous_correctness/20260725T070201Z-heterogeneous_correctness/raw.json` |
| One damped Gauss-Newton trial improves fixed-bank ranking fidelity over raw initial-constant loss. | 10 equation families, 100 paired banks, 4,096 programs, 0% and 1% noise | Top-decile recall gain 0.1756 [0.1537, 0.2707]; Kendall gain 0.3380 [0.3025, 0.4075] |
| Lookahead improves survival of high-budget-reference elites. | Same fixed-bank study, 25% survival fraction | Paired elite-recall gain 0.2998 [0.2754, 0.3838] |
| Matched-algorithm/configuration Gauss-Newton lookahead improves exact recovery in a controlled generational search under an equal candidate budget. | Four constructed families, ten paired seeds each, 4,096 candidates, no target injection; scores have bounded numerical divergence | XLA recovery gain over raw 0.175 [0.075, 0.300]; raw and one Adam recover 0/40 |
| Cached ArrayPull lookahead improves accounted decision-path exact recovery under an explicit precompiled deployment contract. | Exact population shape/dtype cached in a long-lived process; two-second accounted decision-path clock on one RTX 4090; median of three scorer repeats charged as one modeled invocation; lineage/recovery audits excluded | Recovery 0.30; gain over raw 0.30 [0.175, 0.450] |
| Cached ArrayPull broad selection plus precompiled XLA elite fitting improves controlled accounted decision-path recovery. | Same four families and cache contract; 48 elites refined per generation; shared audit-fitter and hybrid-specific elite-compile exclusions declared | Recovery 0.50; gain over raw 0.50 [0.350, 0.650]; positive only on affine and quadratic |
| The generic ArrayPull lookahead scorer is faster than matched padded XLA in warm steady state. | RTX 4090, 4,096 programs, 512 samples | Median paired warm ratio 6.985x; cross-framework minimum top-decile overlap 0.9927 |
| Fresh compile cost removes the warm advantage for realistic short searches. | Reuse ratios 1-256, 30 timings per row | Median crossover 2,925 population evaluations; ArrayPull wins 0/7 rows by 512 evaluations |
| The canonical local unit suite passes on Python 3.11 and PyTorch 2.11. | RTX 4090, CUDA 12.8 | 145 passed, 1 intentional xfail |
| End-to-end PyTorch orchestration, not fused normal-equation construction, dominates current LM runtime. | One paired steady-state Nsight Systems case | 2,476 PyTorch-side kernel instances versus 228 for JAX/XLA for one profiled fit |

## Falsified

| Claim | Result |
| --- | --- |
| ArrayPull is the fastest tested fixed-topology batched LM implementation. | False. JAX/XLA is 15.6x-19.0x faster on the matched EML rows. |
| Fusing `J^T r` and `J^T J` is sufficient for end-to-end optimizer leadership. | False. The remaining PyTorch LM state machine emits thousands of small kernels. |
| The original `FormulaProgram` mixed-operator runtime is a fused expression compiler. | False. It remains a vectorized analytical-Jacobian correctness path; the new fused interpreter is a separate bounded runtime. |
| The prior LM-versus-Adam result establishes a systems contribution. | False. Different optimizers do not isolate the implementation contribution. |
| Warm heterogeneous speed implies a fresh or short-search advantage over XLA. | False. ArrayPull compiles in 54.542 s versus 9.447 s for XLA and crosses over only after roughly 2,925 population evaluations. |
| One-step lookahead uniformly improves top-decile selection. | False. The rational family loses 4.15 recall points [2.68, 5.85] despite improving global Kendall correlation. |
| Passing deterministic unit tests establishes unconditional FP32 scientific correctness for arbitrary finite mixed expressions. | False. Worst-case-enriched FP64 audits expose unstable derivatives in algebraically cancelling and otherwise ill-conditioned formulas. |
| Improved fixed-bank ranking alone establishes better equation discovery. | False. The fixed-bank median best-target rank improvement is zero; the later controlled live-search result is separate evidence. |
| The configured single-sample ArrayPull cold charge leaves search time inside the two-second accounted budget. | False. The live counterfactual row adds one separately measured 54.612-second compile to each warm trajectory, so it generates no accounted-budget candidates and recovers 0/40. |
| Cached lookahead improves exact recovery uniformly across the live families. | False. Cached ArrayPull and the hybrid recover affine and quadratic but recover 0/10 exponential and 0/10 rational targets. |
| The hybrid reduces full-refinement cost. | False. It performs 768 candidate-budget refinements versus 128 for each nonhybrid arm, exactly six times as many. |

## Unsupported

- ArrayPull provides universal, cold-start, mature-baseline, or literal
  end-to-end time-to-equation superiority outside the controlled accounted
  host-search clock.
- Repeated fresh-process cold-search latency or recovery distributions; the
  live cold row is counterfactual single-sample accounting.
- ArrayPull beats PySR, EvoGP, Gpufit, JAXFit, or an SRBench method.
- Signature-specialized evaluation and adaptive hot/cold scheduling are implemented or profitable.
- ArrayPull beats XLA compile-inclusive within a realistic single-search horizon.
- Numerically unstable finite programs are detected or safely rejected by the
  production scorer.
- The controlled live-search gain transfers beyond the tested affine and
  quadratic cases, zero-noise setting, or constructed grammar.
- Mixed native expressions have generated per-signature whole-formula or whole-optimizer kernels.
- Results reproduce on a second GPU architecture.
- FP64, noisy, ill-conditioned, and robust-loss performance is characterized broadly.
- The public formula API remains within 10% of a raw kernel in the canonical environment.
- ArrayPull is ready for an ICLR performance or symbolic-regression superiority claim.

## Admission Rules

1. Central performance comparisons must use the same optimizer equations,
   stopping policy, initialization, precision, step budget, and success
   definition.
2. Every reported central row must retain raw timings, a resolved Hydra config,
   at least 10 seeds, randomized method order, and a bootstrap 95% interval.
3. CPU per-expression subsets may demonstrate compatibility but cannot support
   population-throughput superiority claims.
4. Cross-framework memory claims require a common measurement method. PyTorch
   allocator peaks and XLA executable memory analysis are reported separately.
5. A literal end-to-end time-to-equation claim beyond the controlled accounted
   host clock requires held-out accuracy, symbolic equivalence, equal worker
   wall-clock budgets including recovery audits, and at least one mature search
   baseline.
6. Ranking-fidelity results must preserve candidate score vectors, paired
   family confidence intervals, strict-domain failures, and the strongest
   matched one-step XLA score.
7. Warm-runtime claims must be reported separately from fresh compilation.
   Failure of the compile-inclusive gate blocks an ArrayPull-specific
   equal-time systems claim, but not a controlled host experiment that tests
   the implementation-independent consequence of lookahead ranking against a
   matched-algorithm/configuration XLA arm.
8. Cached live-search claims must state the exact shape/dtype precompilation
   contract, report the cold arm beside them, and may not be generalized to a
   fresh process.
9. Live-search claims must expose family-level zeroes, full-refinement counts,
   the initial cross-engine calibration, all compile exclusions, and excluded
   lineage/recovery audit time rather than only aggregate recovery. They must
   also state that the worker executes three scorer timing repeats while the
   accounted clock charges the median as one modeled invocation.
