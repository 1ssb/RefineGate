# CurvSift Current State and Future Work

Updated: 2026-07-26

Archive note: this report records the final CurvSift/ArrayPull state before the
RefineGate pivot. ArrayPull is frozen; none of the future systems branches
below are active work.

Status: evidence-backed research prototype with a bounded ranking and cached
live-search result. The transfer-v1 continuation is stopped at numerical
containment; the project is not GPU-established or main-track ready.

The evidence paths below are restore locations for externally published or
locally regenerated artifacts. Raw runs are not committed to the source
repository.

## Executive Assessment

The narrow identity supported by the repository is:

> **CurvSift uses Gauss-Newton lookahead to rank symbolic programs by
> post-refinement potential.**

The ArrayPull backend directly constructs loss, `J^T r`, and `J^T J` for
populations of symbolic programs so that candidate structures can be ranked
after a local Gauss-Newton trial rather than only at their initial constants.
The evidence supports the mechanism, a strong fixed-bank ranking effect, and
exact recovery inside a controlled search under declared cache contracts. It
does not support the strongest systems or scientific claims.

The transfer foundation is now frozen, but the first numerical-containment
policy fails its continuation gate. The highest-value near-term objective is
therefore a bounded workshop report and an independently reviewable artifact,
not a large mature-system run. Whole-system compilation and specialized
caching remain out of scope.

## Transfer-v1 Stop Decision

The transfer cycle implemented the safety layer, a typed literal-timing and
semantic-replay core, an equal-work contract/analysis layer, and PySR
qualification surfaces, then applied the Phase-1 numerical gate before
launching a large search. A live deployment-mode executor and the two PySR
treatment bridges remain unimplemented.

The detector caught all twelve retained unstable expressions. Across five
central `2,048 x 257` banks, stable rejection remains below `0.42%`,
accepted-plus-fallback agreement is `1.0`, top-decile overlap is `1.0`, and
the minimum Kendall tau is `0.9985`. Those scientific checks pass.

The systems checks do not. The maximum FP64 fallback fraction is `17.58%`
against a `10%` limit. Median contained lookahead is `1.41`-`1.50 s` while
the warm fused scorer is about `1.38 ms`; maximum incremental overhead is
`1081.25x` against a `0.20x` limit. The frozen decision is therefore
`STOP`, not threshold tuning.

Consequences:

- no result-bearing equal-work controlled-host run was launched;
- no literal time-to-verified-equation claim is authorized;
- no result-bearing PySR transfer run was launched;
- the frozen PySR plan remains qualification infrastructure: `32` tasks,
  four equal strata, `10` paired seeds, three arms, and `960` jobs;
- a real native PySR `1.5.10` smoke run passed, but the XLA and ArrayPull
  in-search bridges do not yet exist and post-hoc reranking is prohibited.

See `NUMERICAL_CONTAINMENT_DECISION.json`,
`LITERAL_TIMING_DECISION.json`, and `TRANSFER_DECISION.json` for the
machine-readable boundary.

| Dimension | Current decision | Evidence |
| --- | --- | --- |
| Fused primitive | Established on the tested depth-1 EML rows; faster and smaller than materialized PyTorch alternatives under the same LM core | [E1] |
| Complete constant refiner | Negative against the strongest baseline; JAX/XLA is `15.6x`-`19.0x` faster end to end at matched success | [E1] |
| Ranking mechanism | Supported across `100` paired banks spanning `10` configured families | [E3] |
| Live application | Bounded gate passes for cached ArrayPull and the cached ArrayPull/XLA hybrid; compile-charged ArrayPull fails | [E6], [E7], [E8] |
| Numerical correctness | Bounded on FP32-reference-stable programs; unconditional correctness is false for some finite ill-conditioned expressions | [E5], [E9] |
| Generality | One Ada GPU, no mature symbolic-regression baseline, and no validated real workload | [E1], [E9] |
| Readiness | `paper_ready=false`; no literal end-to-end wall-clock time-to-equation result | [E9] |

The canonical CUDA JUnit contains `146` tests: `145` pass and one is an
intentional legacy `vmap` xfail. It records no failures or errors in `35.079 s`
on the canonical Python `3.11`, PyTorch `2.11`, CUDA `12.8`, RTX `4090`
environment. This is regression evidence, not proof of unconditional
scientific correctness. [E1], [E2]

## Technical Architecture

The implementation separates representations, execution, optimization, search,
and evidence. That separation is important because the algorithmic search gain
must not be attributed automatically to the ArrayPull engine.

| Layer | Implemented path | Present boundary |
| --- | --- | --- |
| Expression representations | [`ExpressionProgram`](arraypull/runtime/program.py) for balanced EML, compact [`ExpressionForest`](arraypull/expression/forest.py), materialized [`NativeExpressionIR`](arraypull/expression/native_ir.py) with SymPy import/export, and padded postfix [`ProgramBatch`](arraypull/expression/mixed_ir.py) | The native formula path is a correctness/reference path, not a fused mixed-formula compiler |
| CUDA execution | Whole-tree and chunked EML kernels, compact forest loss/gradient kernels, a fused depth-1 normal-equation kernel, and a separate fused heterogeneous postfix interpreter | The evidence-backed mixed claim is FP32 and limited to the tested operator, shape, and reference-stable regime |
| Constant optimization | Provider-independent batched LM with gain-ratio acceptance, adaptive damping, diagonal scaling, solve jitter, diagnostics, per-program state, and Adam fallback | PyTorch orchestration and small solves remain outside the fused kernel |
| Candidate scoring | Raw loss, one Adam trial, and one damped Gauss-Newton trial in [`lookahead.py`](arraypull/search/lookahead.py); paired ranking metrics in [`ranking.py`](arraypull/search/ranking.py) | Better scoring is an algorithmic claim shared by the XLA and ArrayPull implementations |
| Structural search | Target-agnostic initialization, mutation, crossover, immigrants, elites, and explicit provenance in [`live_search.py`](arraypull/search/live_search.py) | The current host is constructed and is not a mature symbolic-regression system |
| Recovery audit | Parameter-permutation-aware symbolic equivalence plus strict high-precision held-out and extrapolation checks in [`recovery.py`](arraypull/search/recovery.py) | Recovery auditing is deliberately outside search fitness and outside the modeled decision-path clock |
| Integration | Direct expression-program APIs are the primary product path; a registered custom op supplies fake/autograd/`vmap` hooks; the `torch.compile` backend falls back conservatively after calibration | Backend-integrated rewrites have not established superiority over TorchInductor |
| Evidence control | Hydra/OmegaConf configurations, raw JSON, paired analyses, decision JSON, JUnit, checksums, and a bundle manifest | Claim scope is controlled by machine-readable decisions, not by benchmark prose |

The architectural bottleneck is no longer construction of the local normal
equations alone. A paired profile records `2,476` ArrayPull/PyTorch kernel
instances against `228` for JAX/XLA in one complete fit; only `26` ArrayPull
launches are the intended fused partial/reduction kernels. [E1], [E4]

## Exact Claim Boundary

### Supported

| Claim that may be made | Exact scope and result | Evidence |
| --- | --- | --- |
| Fused normal-equation construction improves the same PyTorch LM state machine | Across the three canonical depth-1 EML rows, speedup over materialized analytical Jacobians is `1.874x`-`2.240x`; speedup over `torch.func.jacfwd`/`vmap` is `3.120x`-`3.151x` | [E1] |
| Fused construction lowers PyTorch allocator peak memory | On the `2,048`-program, `512`-sample, `12`-step row, the reduction is `90.3%` versus materialized analytical Jacobians and `88.0%` versus `torch.func`; no cross-framework memory claim follows | [E1] |
| The fused heterogeneous interpreter is correct on the retained stable regime | The audit covers `5` seeds of `2,048` programs and `257` samples, using worst-case-enriched subsets of `64`; the observed FP32-reference-stable fraction is `93.75%`-`100%`, and every stable comparison passes the FP64 oracle checks | [E5] |
| One Gauss-Newton trial improves fixed-bank ranking | Across `100` paired banks of `4,096` programs, top-decile recall gain is `0.1756` `[0.1537, 0.2707]`, Kendall gain is `0.3380` `[0.3025, 0.4075]`, and elite-25% recall gain is `0.2998` `[0.2754, 0.3838]` | [E3] |
| The generic ArrayPull lookahead scorer is faster warm than matched padded XLA | On the tested `4,096`-program, `512`-sample RTX `4090` shape, the paired median warm ratio is `6.985x` | [E3] |
| Gauss-Newton selection changes exact recovery in the controlled host | The matched-algorithm/configuration XLA arm improves candidate-budget recovery over raw by `0.175` `[0.075, 0.300]` across `40` paired problems | [E6], [E7] |
| Cached ArrayPull improves recovery under its explicit deployment contract | Exact population shape/dtype is precompiled in a long-lived process; recovery under the two-second accounted decision-path clock is `0.30`, a gain of `0.30` `[0.175, 0.450]` over raw | [E6], [E7] |
| The cached hybrid improves recovery under its explicit deployment contract | Cached ArrayPull broad scoring plus a hybrid-specific precompiled XLA elite fitter reaches `0.50`, a gain of `0.50` `[0.350, 0.650]`; the positive result is confined to affine and quadratic | [E6], [E7], [E9] |
| The tested APIs and search/recovery machinery are implemented | The current JUnit passes `145` tests with one intentional xfail; the direct APIs, six-arm search, and independent recovery audit have positive coverage | [E2] |

### Falsified by Current Evidence

| Claim | Why it is false in the measured scope | Evidence |
| --- | --- | --- |
| ArrayPull is the fastest tested complete batched LM implementation | JAX/XLA is `15.6x`-`19.0x` faster on the matched fixed-topology rows | [E1] |
| Warm heterogeneous speed implies a fresh or short-search win | ArrayPull compilation is `54.542 s` versus `9.447 s` for matched XLA in the ranking run; median amortization is about `2,925` population evaluations, and ArrayPull wins `0/7` reuse rows at the `512`-evaluation horizon | [E3], [E8] |
| One-step lookahead improves top-decile selection uniformly | The rational family loses `0.0415` top-decile recall, with interval `[-0.0585, -0.0268]`, while its Kendall ordering improves | [E3] |
| Fixed-bank ranking alone proves better target discovery | Median improvement in the best known-target rank is `0.0`, with interval `[0.0, 1.0]` | [E3] |
| Compile-charged ArrayPull enters a fresh two-second search | The live row applies a separately measured `54.612 s` compile charge, generates no candidates under the accounted checkpoint, and recovers `0/40` | [E6], [E9] |
| The hybrid is refinement-efficient | It performs `768` candidate-budget full refinements versus `128` for every nonhybrid arm, exactly `6x` as many | [E6], [E7] |

### Not Established

- Literal end-to-end wall-clock time to equation is not measured; only a
  modeled accounted decision path is measured. [E9]
- Repeated genuinely cold search trajectories are not measured; the cold row
  reuses one compile sample counterfactually. [E9]
- The ArrayPull and XLA live scorers are matched in algorithm and
  configuration, not in score values. [E6]
- Unconditional FP32 correctness for finite ill-conditioned mixed expressions
  is not established. [E5], [E9]
- Superiority over PySR, EvoGP, SAGE-Fit, SRBench methods, Gpufit, or JAXFit is
  not established. [E9], [E10]
- Transfer beyond the constructed host, recovery on the tested exponential or
  rational targets, cross-architecture reproduction, multi-GPU scaling, real
  scientific workload benefit, signature specialization, adaptive hot/cold
  scheduling, and an ICLR-ready result are not established. [E1], [E9], [E10]

## Canonical Live-Search Outcome

### Experimental Scope

The canonical run contains four families, ten paired seeds per family, six
arms, and `240` paired records. Each candidate-budget trajectory uses a
population of `256` for `16` generations, or `4,096` generated candidates.
The separate accounted decision-path budget is two seconds. Recovery requires
symbolic equivalence, `60`-digit numerical verification, held-out relative
RMSE at most `2e-4`, and extrapolation relative RMSE at most `5e-4`. [E6]

| Arm | Candidate-budget recovery | Gain over raw, 95% CI | Accounted decision-path recovery | Gain over raw, 95% CI |
| --- | ---: | ---: | ---: | ---: |
| Raw | `0.000` | `0.000 [0.000, 0.000]` | `0.000` | `0.000 [0.000, 0.000]` |
| One Adam | `0.000` | `0.000 [0.000, 0.000]` | `0.000` | `0.000 [0.000, 0.000]` |
| Matched-algorithm/configuration XLA GN | `0.175` | `0.175 [0.075, 0.300]` | `0.000` | `0.000 [0.000, 0.000]` |
| ArrayPull compile-charged | `0.125` | `0.125 [0.025, 0.225]` | `0.000` | `0.000 [0.000, 0.000]` |
| ArrayPull cached | `0.125` | `0.125 [0.025, 0.225]` | `0.300` | `0.300 [0.175, 0.450]` |
| Cached hybrid | `0.300` | `0.300 [0.175, 0.450]` | `0.500` | `0.500 [0.350, 0.650]` |

All rates and intervals in the table come from the paired analysis over the
same `40` family/seed problems. [E7]

The accounted-clock gain is family-limited:

| Family | ArrayPull cached | Cached hybrid |
| --- | ---: | ---: |
| Affine | `0.60` | `1.00` |
| Quadratic | `0.60` | `1.00` |
| Exponential | `0.00` | `0.00` |
| Rational | `0.00` | `0.00` |

Raw and one-Adam recovery are zero in every family under both budgets. [E7]

### Timing Semantics

| Item | Canonical interpretation | Evidence |
| --- | --- | --- |
| Clock | The two-second value is an **accounted decision-path host-search clock**, not literal worker wall time | [E6], [E9] |
| Included work | Charged compilation, initial population generation, batch construction, one modeled scorer invocation, selection, elite staging/fitting, and mutation | [E6] |
| Scorer measurement | The worker executes `3` scorer timing repeats per generation; the clock charges their median as `1` modeled invocation | [E6], [E9] |
| Excluded audit work | Lineage audit, held-out evaluation, extrapolation evaluation, and high-precision recovery audit are retained but excluded | [E9] |
| ArrayPull cache | Cached ArrayPull excludes the separately measured `54.612 s` exact-shape/dtype preparation under a long-lived-process contract | [E6], [E9] |
| XLA elite caches | The exact eight-elite audit fitter is shared; the hybrid-specific `48`-elite fitter excludes `14.813 s` one-step and `23.704 s` full-fit preparation | [E6], [E9] |
| Compile-charged rows | XLA charges one `11.348 s` sample and ArrayPull charges one `54.612 s` sample to each warm trajectory; these are not repeated cold-launch distributions | [E6], [E9] |
| Worker/accounted divergence | Mean ratios are `2.48x` raw, `2.65x` Adam, `3.04x` cached ArrayPull, and `7.38x` hybrid; one hybrid worker reaches `67.04 s` | [E6] |
| Calibration | Initial top-decile overlap is `1.0` across `237` finite pairs, but Kendall tau is `0.9862` and maximum finite relative score difference is `0.9727` | [E6] |

The cached and hybrid application gates therefore pass only under their
declared deployment and accounting contracts. The compile-charged ArrayPull
gate, equal-time systems gate, literal time-to-equation gate, and main-track
scientific gate remain false. [E8], [E9]

## Blocking Problems

| Blocker | Current evidence | Exit condition |
| --- | --- | --- |
| Numerical safety | The stable-subset audit passes, but finite ill-conditioned expressions remain unstable; live ArrayPull/XLA Kendall agreement is `0.9862`, below the repository's `>0.99` continuation threshold | Detect, simplify, reject, or evaluate every known unstable case safely, then clear the existing cross-engine agreement gate without widening tolerances [E5], [E6], [G] |
| Compile-inclusive systems cost | Fresh ranking-run compile is `54.542 s`; median crossover is about `2,925` evaluations; the configured horizon is `512` | Win compile-inclusive inside the configured horizon or retain a cache-only deployment claim [E3], [E8] |
| Whole-optimizer fragmentation | One complete ArrayPull fit emits `2,476` kernels versus `228` for JAX/XLA | Compile or fuse enough optimizer control to clear the repository implementation gate [E1], [E4], [G] |
| Search transfer | The live host has no mature symbolic-regression baseline; exponential and rational recovery are zero | Demonstrate better literal time to recovery or target error against a mature baseline on the required benchmark groups [E7], [E9], [G] |
| Compute attribution | Hybrid recovery uses `6x` the candidate-budget full refinements | Re-run under equalized refinement work or satisfy the existing refinement-reduction/application gate [E6], [G] |
| Breadth | Current central evidence has `1` fused formula family, `0` validated real workloads, and `1` GPU architecture; repository thresholds require `3`, `2`, and `2` respectively | Add the missing families, workloads, and architecture before a systems-generality claim [E1] |
| Timing validity | The current two-second result is modeled; repeated cold trajectories and literal audit-inclusive worker time are absent | Produce clean-process, audit-inclusive worker-clock evidence with compilation and caches reported separately [E9], [G] |
| Product integration | Direct APIs are the strongest path; calibrated backend rewrites do not beat Inductor | Either establish a user-facing win under the existing gate or keep the backend as a conservative compatibility layer [E10], [G] |

## Phased Roadmap

The horizons below are planning windows. Numeric gates are copied from the
repository's existing protocol and machine-readable thresholds rather than
invented after seeing future results, except where a row explicitly proposes a
stricter engineering gate for new instrumentation or containment work. [E1],
[G]

### Months 0–3: Make the Evidence Literal and Numerically Safe

| Workstream | Deliverable | Measurable gate | Stop/go criterion |
| --- | --- | --- | --- |
| Numerical containment | Detect finite instability from dynamic range, denominator/exp range, scaled-normal conditioning, rank, cancellation, and perturbation sensitivity; route suspicious elites to strict FP64 or reject with a reason | Zero missed cases on the retained unstable corpus; at most `5%` false rejection of stable programs; accepted-plus-fallback close fraction at least `0.999`; top-decile overlap and Kendall at least `0.99` on every central bank | **Go** if the known unstable set is contained without tolerance inflation and fallback is at most `10%` with at most `20%` scorer overhead. **Stop** the broad FP32 claim if safety depends on hiding or relabeling unstable rows. [E5], [G] |
| Literal timing harness | A supervisor/worker protocol whose clock starts before launch or service request, invokes the scorer once per generation, and emits monotonic events through candidate generation, scoring, selection, fitting, mutation, lineage, held-out/extrapolation audit, high-precision recovery, and serialization | Emit both worker time to candidate and harness time to validated recovery; supervisor/worker discrepancy at most `5%`; every recovery reproducible from emitted candidate/audit evidence; at least `10` paired seeds per problem with randomized arm order | **Go** if no modeled invocation or unnamed excluded phase remains in the literal clock. **Stop** time-to-equation language if any decision-critical phase remains unaccounted. [G] |
| Compile branch | Clean-process compile study plus either compilation reduction or an explicit long-lived-service contract | Compile-inclusive ArrayPull must win within the existing `512`-evaluation horizon for a fresh-search systems claim | **Go systems** only if the horizon gate passes. Otherwise freeze cold-start claims and continue solely with the cached algorithmic/application track. [E8], [G] |
| Cache telemetry | Record structural-template frequency, churn, entropy, cache tier, code size, grouping cost, and remaining search lifetime; keep literal constant values out of a structural cache key | Demonstrate that hot templates cover at least `50%` of scoring work long enough to amortize compile and grouping inside the `512`-evaluation horizon | **Go specialization** only if the telemetry predicts at least `1.2x` end-to-end gain. Otherwise retain only a bounded prewarmed-service mode. |
| Hybrid compute ablation | Equal-work comparisons of cached ArrayPull selection, XLA elite fitting, and the hybrid | Meet an existing application criterion: at least `10` percentage points higher recovery, equal recovery with at least `30%` fewer full refinements, fewer candidates to recovery, or better held-out quality under equal timing | **Go hybrid** only if a gain survives equalized work. Otherwise retain the current recovery result but stop the efficiency narrative. [G] |

Phase exit: proceed to external search integration only if numerical
containment and literal timing both pass. Compile performance is a separate
branch; its failure does not invalidate an engine-independent lookahead study.

### Months 3–6: Test Transfer Against a Mature Search System

| Workstream | Deliverable | Measurable gate | Stop/go criterion |
| --- | --- | --- | --- |
| Mature baseline | Integrate PySR first for scientific maturity, then a GPU tree system such as EvoGP if the systems comparison remains in scope; isolate each behind the same subprocess JSON/JSONL protocol | At least `95%` completed runs and `10` seeds per problem; identical splits, operator semantics, wall budgets, complexity accounting, and recovery auditor; retain native and matched-ablation settings separately | **Go** only if attribution remains separable between lookahead and engine. If the mature system wins, test lookahead inside it or narrow the result to the ranking mechanism instead of tuning away the loss. [G] |
| Benchmark transfer | Freeze before execution at least `30` supported tasks across at least `4` polynomial, rational, transcendental, noise, extrapolation, or irrelevant-variable strata; label unsupported operators rather than silently substituting them | Better literal time to exact recovery or target error on at least `2` benchmark groups; paired intervals must support the metric used to pass; report group regressions | **Go main-track science** if both benchmark-group and mature-baseline requirements pass. Stop any universal claim when a major predeclared group is materially negative; otherwise position the result as a controlled-host or workshop study. [G] |
| Search-quality gate | Exact recovery, candidate count, refinement work, held-out error, extrapolation error, and complexity reported together | Reuse the predeclared application thresholds of `10` percentage points recovery gain or `30%` refinement reduction, while enforcing literal audit-inclusive timing for scientific claims | **Go** if a positive effect survives matched compute and literal timing. **Stop** the recovery thesis if the effect disappears outside affine/quadratic or under a mature baseline. [E7], [G] |

Phase exit: a main-track continuation requires positive paired evidence on the
required benchmark groups. A negative transfer result should end expansion of
the symbolic-search claim, while preserving the fused primitive and ranking
study as narrower contributions.

### Months 6–12: Replicate, Optimize, and Decide Submission Scope

| Workstream | Deliverable | Measurable gate | Stop/go criterion |
| --- | --- | --- | --- |
| Cross-architecture replication | Reproduce central correctness, ranking, compile, and search results on a second GPU architecture | The scientific gate requires `2` GPU architectures; central claims must retain their direction and pass their predeclared intervals | **Go generality** only after replication. Otherwise scope every claim to Ada/RTX `4090`. [E1], [G] |
| Systems implementation | Whole-optimizer compilation and, only if the earlier telemetry gate passes, structural-template specialization and adaptive hot/cold scheduling | At least `1.5x` successful-fit throughput or at most `0.70x` time to target versus the strongest same-algorithm baseline on at least `3` formula families; success within `5` percentage points; bootstrap lower bound above `1.05x`, including provisioning and grouping | **Go systems paper** only if every implementation condition passes with bounded cache growth and no cold regression. Otherwise retain ArrayPull as a fused scorer, not a leading complete optimizer. [E1], [G] |
| Workload evidence | End-to-end validated scientific workloads with profiler evidence suitable for the claims made | Meet the repository threshold of `2` real workloads; obtain counter evidence before making occupancy, register, or traffic claims | **Go workload claim** only for workloads that pass end to end. Otherwise report kernels and proxies without scientific-performance generalization. [E1], [E10] |
| Submission decision | Regenerate decisions, checksums, manifest, paper story, and claim ledger from the final evidence | Main-track science requires a mature baseline, better literal time to recovery or target error on at least `2` benchmark groups, at least `10` seeds per problem, held-out/extrapolation checks, and `2` GPU architectures | **Go main track** only if all requirements pass. If science transfers but systems gates fail, submit an algorithmic lookahead paper without ArrayPull speed leadership. If transfer fails, stop the main-track claim and target a bounded workshop/internal report. [G] |

## External Alignment

These sources motivate comparator and infrastructure choices; they are not
evidence for an ArrayPull claim.

- [PySR](https://github.com/MilesCranmer/PySR) is the first recommended mature
  scientific-search baseline because it exposes a configurable
  SymbolicRegression.jl engine and a documented Python interface.
- [SRBench](https://github.com/cavalab/srbench) supplies a maintained benchmark
  and execution framework for broad symbolic-regression comparisons. Its
  original [benchmark paper](https://arxiv.org/abs/2107.14351) also makes exact
  recovery, noise behavior, and parameter estimation directly relevant to the
  present claim.
- [EvoGP](https://arxiv.org/abs/2501.17168) is a relevant second comparator if
  the GPU systems branch survives the scientific-transfer gate.
- [SAGE-Fit](https://arxiv.org/abs/2605.23272) is especially close to the
  present scientific question: whether structure-aware parameter fitting
  changes how candidate equations should be scored. It is a conceptual
  comparator, not yet a measured baseline here.
- JAX documents both
  [ahead-of-time compilation](https://docs.jax.dev/en/latest/aot.html) and a
  [persistent compilation cache](https://docs.jax.dev/en/latest/persistent_compilation_cache.html).
  Those mechanisms justify measuring cold, new-process cache-hit, and
  same-process hot tiers separately; they do not justify treating compilation
  as free.

## Evidence Map

- [E1]: `gpu/results/paper/central_results.json`
- [E2]: `gpu/results/paper/tests/pytest-py311-torch2.11.xml`
- [E3]: `gpu/results/ranking_fidelity/20260725T070255Z-ranking_fidelity/paired_analysis.json`
- [E4]: `gpu/results/paper/profiles/constant_refinement_profile_summary.json`
- [E5]: `gpu/results/heterogeneous_correctness/20260725T070201Z-heterogeneous_correctness/raw.json`
- [E6]: `gpu/results/live_search/20260725T121819Z-live_search/raw.json`
- [E7]: `gpu/results/live_search/20260725T121819Z-live_search/paired_analysis.json`
- [E8]: `gpu/results/live_search/20260725T121819Z-live_search/decision.json`
- [E9]: `gpu/results/paper/paper_readiness_decision.json`
- [E10]: `gpu/results/gpu_gate_decision.json`
- [G]: `PAPER_EXPERIMENT_PROTOCOL.md`

[E1]: gpu/results/paper/central_results.json
[E2]: gpu/results/paper/tests/pytest-py311-torch2.11.xml
[E3]: gpu/results/ranking_fidelity/20260725T070255Z-ranking_fidelity/paired_analysis.json
[E4]: gpu/results/paper/profiles/constant_refinement_profile_summary.json
[E5]: gpu/results/heterogeneous_correctness/20260725T070201Z-heterogeneous_correctness/raw.json
[E6]: gpu/results/live_search/20260725T121819Z-live_search/raw.json
[E7]: gpu/results/live_search/20260725T121819Z-live_search/paired_analysis.json
[E8]: gpu/results/live_search/20260725T121819Z-live_search/decision.json
[E9]: gpu/results/paper/paper_readiness_decision.json
[E10]: gpu/results/gpu_gate_decision.json
[G]: PAPER_EXPERIMENT_PROTOCOL.md
