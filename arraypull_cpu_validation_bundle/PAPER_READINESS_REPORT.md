# CurvSift Paper Readiness Report

Status: not ICLR ready.

Current evidence-backed identity:

> **CurvSift uses Gauss-Newton lookahead to rank symbolic programs by
> post-refinement potential; ArrayPull is its fused sufficient-statistics
> backend.**

Working title:

> **Rank Before You Refine: Gauss-Newton Lookahead for Symbolic Program
> Selection**

The systems title “Compile Sufficient Statistics, Not Jacobians” remains
conditional because compilation does not amortize within the configured short
search horizon. The current working title remains appropriate for the bounded
ranking and controlled-search result, but a title implying universal
symbolic-search superiority remains premature.

## Established Primitive

For compact depth-1 EML populations, ArrayPull constructs loss, `J^T r`, and
`J^T J` without a full `[programs, samples, parameters]` Jacobian. Under the
same PyTorch LM state machine, this is 1.874x-2.240x faster than materialized
analytical Jacobians and 3.120x-3.151x faster than
`torch.func.jacfwd`/`vmap` across three configured rows.

The fixed-topology complete-refinement result remains negative. Matched
JAX/XLA LM is 15.6x-19.0x faster because it compiles the optimizer loop rather
than returning to PyTorch for damping, masking, small solves, and acceptance.
Paired Nsight Systems traces record 2,476 ArrayPull/PyTorch kernel instances
versus 228 JAX/XLA instances for the profiled fit.

That negative boundary is frozen and remains part of the project identity:
ArrayPull is not the fastest tested complete homogeneous LM solver.

## Heterogeneous Result

The new mixed postfix `ProgramBatch` and fused Triton interpreter support
variables, parameters, constants, add, subtract, multiply, divide, negation,
square, exp, log, sin, and cos. For the tested FP32 pilot it carries values and
four parameter derivatives through each program and reduces loss, `J^T r`, and
`J^T J` directly. Strict-domain invalidity is isolated by candidate.

The canonical suite now reports 145 passed tests and one expected legacy vmap
xfail. ArrayPull and matched padded XLA one-step scores have minimum
top-decile overlap 0.9927 and minimum Kendall tau 0.9948 across the central
candidate banks.

The randomized FP64 audit establishes only bounded correctness. In five
worst-case-enriched subsets of 64 programs, 93.75%-100% were FP32
reference-stable and ArrayPull matched the FP64 oracle on every stable row.
Unconditional correctness fails on finite but ill-conditioned expressions
with algebraically cancelling reused parameters. This is now an explicit
paper blocker rather than a tolerance adjustment.

## Ranking-Fidelity Result

The configured study contains 10 equation families, 4,096 candidates per
bank, 512 train and validation samples, five paired seeds, and both 0% and 1%
training noise. A 32-step XLA LM held-out validation score serves as the
high-budget local reference.

Across 100 paired banks, one ArrayPull Gauss-Newton lookahead produces:

| Paired metric | Median gain | Bootstrap 95% CI |
| --- | ---: | ---: |
| Top-decile recall | +0.1756 | [0.1537, 0.2707] |
| Kendall tau | +0.3380 | [0.3025, 0.4075] |
| Elite-25% reference recall | +0.2998 | [0.2754, 0.3838] |
| Relative false-discard reduction | +0.2232 | [0.1909, 0.3302] |

The ranking hypothesis passes its configured statistical gate in all ten
families through at least one metric. This is not a uniform win: rational
expressions lose 4.15 top-decile recall points while gaining 0.254 Kendall
correlation. The negative family must remain visible.

The gains remain at 1% noise, where median top-decile recall improves by
0.1756 and Kendall correlation by 0.3464.

## Controlled Live-Search Result

The canonical host study covers affine, quadratic, exponential, and rational
targets with ten paired seeds, six arms, 256-program populations, a
4,096-candidate budget, and a separate two-second accounted decision-path
host-search budget. Exact recovery requires symbolic equivalence, 60-digit
numerical checks, held-out data, and extrapolation checks.

Raw-loss and one-Adam selection recover no equations under either budget. The
matched-algorithm/configuration XLA Gauss-Newton arm reaches candidate-budget
recovery `0.175`, a gain of `0.175` with paired 95% interval
`[0.075, 0.300]` over raw. This passes the bounded algorithmic application
gate; the calibration does not establish matched scores.

The live study measures each compile once and counterfactually charges it to
the warm search trajectories; it does not execute 40 independent cold
launches. The ArrayPull compile charge is `54.612 s`, so the compile-charged
row has zero accounted decision-path recoveries. Under the explicitly declared
exact-shape, exact-dtype long-lived cache contract, ArrayPull accounted
decision-path recovery is `0.30` with gain interval `[0.175, 0.450]`. The
cached ArrayPull plus precompiled-XLA-elite hybrid reaches `0.50`
`[0.350, 0.650]`.

Those gains are not broad. Cached ArrayPull and the hybrid recover only affine
and quadratic; both remain at zero for exponential and rational. The hybrid
also performs 768 full refinements under the candidate budget versus 128 for
each nonhybrid arm, so no refinement-efficiency claim passes.

Initial live-population calibration has top-decile overlap `1.0` but Kendall
tau `0.9862` across 237 finite pairs, with maximum finite relative score
difference `0.9727`. The elite set agrees, but the arms have numerical
divergence rather than matched scores; known FP32 instability remains a paper
blocker.

The two-second value is a controlled accounted decision-path host-search
clock, not literal worker wall time. Target-lineage and exact-recovery audits
are excluded and logged separately. Cached ArrayPull preparation is excluded
under its declared contract. The eight-elite audit fitter is shared across
all arms, while the 48-elite fitter is a hybrid-specific cached exclusion.
Each generation executes three scorer
timing repeats, while the accounted clock charges their median as one modeled
invocation. Mean actual-worker/accounted-time ratios are `2.48x` for raw,
`2.65x` for Adam, `3.04x` for cached ArrayPull, and `7.38x` for the hybrid;
one hybrid worker reaches `67.04 s`. The ratios therefore combine extra
scorer repeats with excluded audits. No literal end-to-end time-to-equation
claim follows.

## Systems Boundary

For 4,096 candidates and 512 samples:

- ArrayPull one-step lookahead median: 2.558 ms;
- matched padded XLA one-step median: 17.833 ms;
- median paired warm advantage: 6.985x.

Fresh compilation reverses the comparison:

- ArrayPull: 54.542 s;
- XLA: 9.447 s.

A configured structural sweep used reuse ratios from 1 through 256 and 30
randomized timings per row. ArrayPull remains 6.781x-7.027x faster warm, but
the compile-inclusive crossover is 2,855-2,970 population evaluations. At the
configured 512-evaluation search horizon, ArrayPull wins zero of seven rows
and XLA is about 2.96x-3.01x faster in total.

The result therefore supports a warm fused-interpreter mechanism, not a
fresh-search systems advantage. Structural reuse does not change either
generic padded implementation. Per-signature specialization and adaptive
hot/cold scheduling remain hypotheses.

## Paper Decision

The bounded live-search application gate now passes under the declared cached
ArrayPull and hybrid contracts. It does not pass for compile-charged ArrayPull.
Search gains shared with XLA belong to Gauss-Newton lookahead, while cached-
only ArrayPull gains are limited to a long-lived precompiled service.

The result remains insufficient for an ICLR main paper. No mature
symbolic-regression baseline is included, only one GPU architecture is tested,
exponential and rational recovery remain zero, and unconditional FP32
correctness on ill-conditioned mixed expressions is unresolved. The cold
systems gate also remains false.

The current work is suitable for:

- an internal research report;
- a workshop systems paper centered on the positive ranking result and
  compile-amortization negative boundary;
- a bounded algorithmic workshop result showing that lookahead changes exact
  recovery in a controlled host;
- a foundation for a main-track study after mature-baseline, benchmark-transfer,
  numerical-stability, and cross-architecture validation.

It is not suitable for claims of:

- symbolic-search superiority;
- universal, cold-start, or literal end-to-end time-to-equation improvement
  outside the controlled accounted decision-path host clock;
- refinement efficiency for the hybrid;
- ICLR-ready end-to-end performance;
- cross-architecture or scientific-workload generality.

## Next Claim Gate

The controlled-host application consequence has been tested. The next claim
gate is transfer under a mature search baseline and broader benchmark groups,
with the same cold/cached accounting. A main-track result must also resolve or
safely contain unstable finite expressions and reproduce on a second GPU
architecture. ArrayPull-specific cold systems leadership still requires
compilation to fit within the actual search horizon.

## Remaining Main-Track Requirements

1. Clear the compile-inclusive heterogeneous systems gate.
2. Detect, simplify, reject, or evaluate in higher precision the numerically
   unstable finite expressions identified by the FP64 audit.
3. Implement and ablate signature specialization and adaptive scheduling if
   they are the proposed mechanism.
4. Replace the controlled host with at least one mature structural-search
   baseline and repeat paired literal worker time-to-recovery budgets including
   recovery audits.
5. Compare against EvoGP native scoring, matched-algorithm/configuration XLA
   lookahead, full XLA elite fitting, PySR transfer candidates, and SAGE-Fit
   where reproducible.
6. Expand beyond the ten constructed banks to held-out Feynman/SRBench tasks
   with interpolation, extrapolation, noise, and irrelevant variables.
7. Reproduce central systems evidence on a second NVIDIA architecture.
8. Obtain Nsight Compute counter access or explicitly avoid occupancy,
   spilling, and DRAM-traffic claims.

The complete narrative and claim separation are in `PAPER_STORY.md`.

## Evidence

- Full ranking report: `RANKING_FIDELITY_REPORT.md`
- Ranking raw data:
  `gpu/results/ranking_fidelity/20260725T070255Z-ranking_fidelity/raw.json`
- Paired analysis:
  `gpu/results/ranking_fidelity/20260725T070255Z-ranking_fidelity/paired_analysis.json`
- Full live-search report: `LIVE_SEARCH_REPORT.md`
- Live-search raw data:
  `gpu/results/live_search/20260725T121819Z-live_search/raw.json`
- Live-search paired analysis:
  `gpu/results/live_search/20260725T121819Z-live_search/paired_analysis.json`
- Live-search decision:
  `gpu/results/live_search/20260725T121819Z-live_search/decision.json`
- Structural amortization:
  `gpu/results/structural_amortization/20260725T071025Z-structural_amortization/raw.json`
- FP64-bounded correctness:
  `gpu/results/heterogeneous_correctness/20260725T070201Z-heterogeneous_correctness/raw.json`
- Research identity:
  `gpu/results/research_identity_decision.json`
- Paper decision:
  `gpu/results/paper/paper_readiness_decision.json`
- Claim policy: `PAPER_CLAIM_LEDGER.md`
- Experiment policy: `PAPER_EXPERIMENT_PROTOCOL.md`
