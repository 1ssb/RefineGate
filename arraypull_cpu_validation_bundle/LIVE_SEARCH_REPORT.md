# ArrayPull Controlled Live-Search Report

Artifact note: raw records and traces named below are generated evidence and
must be restored from an immutable artifact or regenerated; they are not
tracked in the source repository.

Status: bounded live-search application gate passed under declared cache
contracts; cold-start and main-track gates failed.

## Question

Does one-step Gauss-Newton lookahead improve exact equation recovery when
candidate selection feeds a live generational structural search, and does the
ArrayPull implementation remain useful when compilation is accounted for
honestly?

The canonical experiment answers the first question positively only on a
small, constructed family set. It answers the cold-start systems question
negatively.

## Protocol

The configured study used:

- four equation families: affine, quadratic, exponential, and rational;
- ten paired problem seeds per family and zero training noise;
- six scoring arms, for 240 total paired records;
- populations of 256 programs;
- a candidate budget of 16 generations, or 4,096 generated candidates;
- a separate two-second accounted decision-path host-search budget with at
  most 192 generations;
- 256 training, selection, held-out, and extrapolation samples;
- a shared postfix grammar with arithmetic, division, negation, square, exp,
  log, sin, and cos;
- 10,000 paired bootstrap resamples.

No target structure was injected into the initial population. Exact recovery
required symbolic equivalence plus 60-digit numerical checks, held-out
relative RMSE at most `2e-4`, and extrapolation relative RMSE at most `5e-4`.

The six arms were:

| Arm | Population score | Compilation policy |
| --- | --- | --- |
| Raw | Initial loss | Noncompiled PyTorch reference |
| Adam | One Adam trial | Noncompiled PyTorch reference |
| XLA GN | One matched-algorithm/configuration Gauss-Newton trial | One separately measured 11.348-second XLA compile charged |
| ArrayPull cold | One ArrayPull Gauss-Newton trial | One separately measured 54.612-second Triton compile charged |
| ArrayPull cached | Same ArrayPull trial | Exact population shape and dtype precompiled in a long-lived process |
| Hybrid | Broad ArrayPull lookahead plus XLA elite fitting | ArrayPull cache declared; hybrid-specific 48-elite XLA fitter precompiled under its cached-infrastructure contract |

The compile-charged rows are counterfactual accounting rows: each adds one
separately measured compile charge to a warm search trajectory. They are not
40 independently observed cold launches. The cached ArrayPull preparation was
excluded only under the explicit long-lived-process contract and retained
separately. The eight-elite audit fitter was shared by every arm; the
48-elite fitter was hybrid-specific and excluded only under that arm's
cached-infrastructure contract. Cached and compile-charged results are
therefore different deployment claims, not interchangeable timing views.

## Accounting Boundary

The two-second result is an accounted decision-path host-search clock, not
literal worker wall time. The clock includes the arm-specific charged compile,
initial-population generation, batch construction, scoring, selection, elite
staging and fitting, and mutation. It excludes target-lineage symbolic audits
and final symbolic/high-precision recovery audits; those durations remain in
each trajectory as `lineage_audit_excluded` and `recovery_audit_excluded`.
For scorer timing, each generation executes three repeats and the accounted
clock charges their median as one modeled invocation; `actual_worker_seconds`
includes all three repeats.

Compilation exclusions are also explicit:

- the cached ArrayPull arm excludes the separately measured `54.612 s`
  exact-shape/dtype preparation under its long-lived-process contract;
- the exact eight-elite audit fitter is precompiled as shared infrastructure
  for all arms, while the exact 48-elite fitter is a hybrid-specific cache
  exclusion;
- excluded XLA preparation is retained as `18.820 s` for population full fit,
  `14.210 s`/`21.455 s` for audit-elite one-step/full fit, and
  `14.813 s`/`23.704 s` for hybrid-elite one-step/full fit.

The timing-model and audit exclusions are material. Mean
actual-worker/accounted-time ratios are `2.48x` for raw, `2.65x` for Adam,
`3.04x` for cached ArrayPull, and `7.38x` for the hybrid; one hybrid worker
reaches `67.04 s`. These ratios combine the extra scorer repeats with excluded
lineage/recovery audits; they are not estimates of audit overhead alone.
Consequently, the result may be described only as recovery under the
controlled accounted decision-path host-search clock, not as literal
end-to-end wall-clock time to equation.

## Aggregate Recovery

Rates and intervals are paired across the 40 family/seed problems.

| Arm | Candidate-budget recovery | Gain over raw, 95% CI | Two-second accounted decision-path recovery | Gain over raw, 95% CI |
| --- | ---: | ---: | ---: | ---: |
| Raw | 0.000 | 0.000 [0.000, 0.000] | 0.000 | 0.000 [0.000, 0.000] |
| One Adam | 0.000 | 0.000 [0.000, 0.000] | 0.000 | 0.000 [0.000, 0.000] |
| Matched-algorithm/configuration XLA GN | 0.175 | +0.175 [0.075, 0.300] | 0.000 | 0.000 [0.000, 0.000] |
| ArrayPull cold | 0.125 | +0.125 [0.025, 0.225] | 0.000 | 0.000 [0.000, 0.000] |
| ArrayPull cached | 0.125 | +0.125 [0.025, 0.225] | 0.300 | +0.300 [0.175, 0.450] |
| Hybrid | 0.300 | +0.300 [0.175, 0.450] | 0.500 | +0.500 [0.350, 0.650] |

The matched-algorithm/configuration XLA candidate-budget result is the cleanest
implementation-independent evidence: one-step Gauss-Newton selection improves
aggregate exact recovery over raw selection by 17.5 percentage points with a
positive paired interval. Raw scoring and one Adam trial recover no equations
under either budget.

Charging the single measured compile consumes the accounted host-search budget
before search begins. The counterfactual compile-charged XLA and ArrayPull rows
therefore generate zero accounted-budget candidates and recover zero
equations. ArrayPull's 54.612-second charge is decisive evidence against a
fresh two-second deployment claim, but it is not a repeated-observed-cold
latency distribution.

## Family Boundary

The aggregate gain is concentrated in the two polynomial families. Raw and
one-Adam recovery is zero in every family under both budgets.

| Family | Matched-algorithm/configuration XLA candidate / accounted | ArrayPull cold candidate / accounted | ArrayPull cached candidate / accounted | Hybrid candidate / accounted |
| --- | ---: | ---: | ---: | ---: |
| Affine | 0.60 / 0.00 | 0.40 / 0.00 | 0.40 / 0.60 | 1.00 / 1.00 |
| Quadratic | 0.10 / 0.00 | 0.10 / 0.00 | 0.10 / 0.60 | 0.20 / 1.00 |
| Exponential | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Rational | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |

Cached ArrayPull and the hybrid recover equations under the accounted
decision-path host-search budget only for affine and quadratic. Neither
recovers any exponential or rational target. This forbids a universal or
literal end-to-end time-to-equation claim outside the controlled accounted
clock.

## Refinement Cost

Under the 4,096-candidate budget, each nonhybrid arm performs 128 full elite
refinements. The hybrid performs 768, exactly six times as many. Under the
accounted host-search budget it averages 2,250 full refinements versus 378.2
for raw selection and 381.2 for cached ArrayPull, again about six times as
many.

The hybrid result is a recovery result, not a refinement-efficiency result. It
does not satisfy the configured 30% refinement-reduction gate and must not be
described as saving full fits.

## Cross-Engine Calibration and Numerical Boundary

On the initial live population, ArrayPull and the matched-algorithm/configuration
XLA scorer have top-decile overlap `1.0` across 237 finite score pairs, but
full-order Kendall tau is only `0.9862`. The maximum finite relative score
difference is `0.9727`.

The elite set agrees while the deeper ordering has bounded cross-engine
divergence. This is below the earlier `>0.99` full-ranking agreement threshold
and is consistent with the known FP32 sensitivity of ill-conditioned mixed
expressions. These are matched algorithm and configuration arms, not matched
scores. The live result does not remove the need to detect, simplify, reject,
or evaluate unstable finite expressions in higher precision.

## Decision

The controlled live-search protocol is complete and the bounded application
gate passes for:

- ArrayPull under the exact-shape, exact-dtype warm-cache contract;
- the cached ArrayPull plus precompiled-XLA-elite hybrid.

It does not pass for compile-charged ArrayPull. Search gains shared with matched
XLA belong to the Gauss-Newton lookahead algorithm. Cached-only ArrayPull gains
are limited to the declared long-lived-service contract.

The main-track scientific gate remains false because:

- no mature symbolic-regression baseline is included;
- only one GPU architecture is tested;
- exponential and rational recovery remain zero;
- unconditional FP32 correctness for unstable expressions is unresolved;
- the cold ArrayPull arm has no recovery under the compile-charged accounted
  decision-path budget.

The evidence supports a bounded controlled-host result. It does not establish
superiority over PySR, EvoGP, SAGE-Fit, or SRBench methods. Nor does it
establish a universal or literal end-to-end time-to-equation improvement
outside the controlled accounted decision-path clock or make the project ICLR
ready.

## Evidence

- Raw run:
  `gpu/results/live_search/20260725T121819Z-live_search/raw.json`
- Paired analysis:
  `gpu/results/live_search/20260725T121819Z-live_search/paired_analysis.json`
- Decision:
  `gpu/results/live_search/20260725T121819Z-live_search/decision.json`
- Resolved configuration:
  `gpu/results/live_search/20260725T121819Z-live_search/resolved_config.yaml`
- Per-arm trajectories:
  `gpu/results/live_search/20260725T121819Z-live_search/traces/`
