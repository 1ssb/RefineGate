# CurvSift Paper Story

Status: coherent bounded research story; a cached-host application consequence
is established, but cold-start and main-track claims remain false.

## One-Sentence Thesis

> **Symbolic-regression systems often discard good structures because they
> score them at poor constant initializations. A cheap Gauss-Newton lookahead
> estimates post-refinement quality before selection, and ArrayPull makes that
> curvature-aware score practical for large mixed-program populations by
> constructing reduced sufficient statistics without materializing population
> Jacobians.**

The paper is not fundamentally about making an optimizer loop much faster. It
is about allocating a fixed search budget more intelligently.

## The Failure Mode

A candidate structure is commonly scored using constants that are random or
only lightly optimized. That score mixes two causes:

1. whether the symbolic structure is useful;
2. whether its constants happened to start in a favorable location.

A promising structure can therefore receive a poor score, be removed during
selection, and lose every descendant it could have generated. Full nonlinear
least-squares refinement of every candidate would reduce this bias but is too
expensive.

Gauss-Newton lookahead asks a narrower question:

> What would this candidate's loss look like after one informed local fitting
> step?

For every candidate, the ArrayPull backend constructs loss, `J^T r`, and
`J^T J`; the scorer proposes one damped Gauss-Newton step, evaluates the
actual trial loss, and uses that value for ranking.

## Why Better Ranking Matters

Ranking is the control signal of structural search. A better scorer can help
without producing a large raw wall-clock speedup:

- more promising structures survive selection;
- fewer expensive full fits are spent on candidates that remain poor;
- useful parents remain available for mutation and crossover;
- a fixed candidate budget explores deeper around better structures;
- recovery rate or final equation quality can improve at similar runtime.

In the fixed-bank experiment, selecting by raw loss retained a median `0.1756`
of the high-budget-reference top decile, while Gauss-Newton lookahead retained
`0.3878`. At a 25% survival fraction, reference-elite recall increased from
`0.3457` to `0.6582`. The paired gains are:

| Outcome | Median gain | Bootstrap 95% CI |
| --- | ---: | ---: |
| Top-decile recall | +0.1756 | [0.1537, 0.2707] |
| Kendall tau | +0.3380 | [0.3025, 0.4075] |
| Elite-25% recall | +0.2998 | [0.2754, 0.3838] |

This is a meaningful selection result. It says a search that keeps only a
small fraction of its population would preserve substantially more candidates
that become good after serious fitting.

The controlled live-search follow-up now closes one part of that gap. Across
four families and ten paired seeds per family, raw and one-Adam selection
recover no exact equations. Matched-algorithm/configuration XLA
Gauss-Newton lookahead improves
candidate-budget recovery by `0.175` with paired 95% interval
`[0.075, 0.300]`. This is evidence that the ranking mechanism can affect
generational discovery, not only a frozen candidate bank.

## What Live Search Adds—and Does Not

Under the declared exact-shape ArrayPull cache contract, recovery on the
two-second accounted decision-path host-search clock is `0.30` with gain
interval `[0.175, 0.450]` over raw. Broad ArrayPull lookahead followed by
precompiled XLA elite fitting reaches `0.50` `[0.350, 0.650]`. Those
recoveries occur only in affine and quadratic: cached and hybrid recovery are
both zero on exponential and rational.

That two-second budget is the controlled accounted decision-path host-search
clock. Target-lineage and exact-recovery audits are excluded, as are declared
cache preparations. Each generation also executes three scorer timing repeats,
while the clock charges their median as one modeled invocation. Actual workers
are materially longer: raw and Adam average `2.48x` and `2.65x` their
accounted time, while cached ArrayPull and the hybrid average `3.04x` and
`7.38x`; one hybrid worker reaches `67.04 s`. The ratios combine extra scorer
repeats with excluded audits, not audit overhead alone. This is not literal
end-to-end wall-clock time to equation.

Counterfactual single-compile charging reverses the application result. The
live run measures the ArrayPull compile once at `54.612 s` and charges it to
each warm search trajectory; it does not execute 40 independent cold launches.
The compile-charged ArrayPull row therefore generates no candidates and has
zero recovery under the two-second accounted decision-path host-search budget.
The same policy prevents the compile-charged
matched-algorithm/configuration XLA row from entering search. The hybrid also
uses 768 full refinements under the candidate budget versus 128 for every
nonhybrid arm, so it establishes recovery rather than refinement efficiency.

The current evidence supports:

> Gauss-Newton lookahead improves aggregate exact recovery in this controlled
> candidate-budget search, and cached ArrayPull can realize an accounted
> host-clock gain on the tested affine and quadratic problems.

It does not support:

> ArrayPull provides a universal, cold-start, or literal end-to-end
> time-to-equation improvement outside the controlled accounted decision-path
> host clock.

The live calibration also has a numerical boundary. ArrayPull and the
matched-algorithm/configuration XLA scorer agree perfectly on the initial top
decile, but Kendall tau is `0.9862` across 237 finite pairs and the maximum
finite relative score difference is `0.9727`. These are not matched scores.
Full-order cross-engine agreement is bounded, and the known unstable finite
FP32 expressions remain unresolved.

## Three Separate Contributions

The work has three layers that must not be conflated.

### Algorithmic

Gauss-Newton lookahead reduces initialization-induced ranking error. This is
supported by the fixed-bank experiment and by the
matched-algorithm/configuration XLA
live-search candidate-budget gain of `0.175` `[0.075, 0.300]`. That
contribution is implementation independent.

### Systems

ArrayPull directly reduces mixed-program evaluation into loss, `J^T r`, and
`J^T J` without a `[programs, samples, parameters]` Jacobian. It is 6.985x
faster than the matched padded XLA scorer after warmup on the tested shape.
Its 54.5-second measured compilation means it is not currently the best
compile-inclusive implementation for a short search. The cold live-search arm
is a counterfactual charge to warm trajectories and confirms the accounting
consequence: the charge consumes the complete two-second budget before
candidate generation.

### Application

Better ranking improves aggregate recovery in the controlled live host under
the candidate budget. Cached ArrayPull and the cached hybrid also improve
accounted decision-path host-clock recovery, but only on affine and quadratic
and only under explicit precompiled contracts. The hybrid increases rather
than reduces full refinements.

The compile-inclusive loss blocks an ArrayPull runtime-superiority claim. It
does not erase the bounded algorithmic or cached-deployment results.

## Controlled Host Result

The executed host study separates the algorithm from the engine:

| Variant | Candidate-budget recovery | Two-second accounted decision-path recovery | Interpretation |
| --- | ---: | ---: | --- |
| Raw baseline | 0.000 | 0.000 | No recovery |
| One Adam | 0.000 | 0.000 | Any update is not sufficient |
| Matched-algorithm/configuration XLA GN | 0.175 | 0.000 | Algorithmic gain; single compile charge misses accounted budget |
| ArrayPull cold charge | 0.125 | 0.000 | Single measured compile charge misses accounted budget |
| ArrayPull cached | 0.125 | 0.300 | Exact-shape long-lived-service result |
| Hybrid | 0.300 | 0.500 | Best recovery, about six times the refinements |

The complete result, family split, timing policy, and exact-recovery checks are
in `LIVE_SEARCH_REPORT.md`.

## Correct Next Experiment

The next experiment must test transfer rather than repeat this constructed
host. Integrate a mature symbolic-regression baseline under matched operators,
seeds, and literal worker wall budgets that include recovery auditing; expand
to held-out Feynman/SRBench groups; preserve the cold/cached separation; handle
unstable finite expressions; and reproduce the central result on a second GPU
architecture.

## Paper Positioning

The strongest current title is:

> **Rank Before You Refine: Gauss-Newton Lookahead for Symbolic Program
> Selection**

ArrayPull is the fused implementation used to test the method. The stronger
systems title:

> **Compile Sufficient Statistics, Not Jacobians**

becomes appropriate only if compilation is amortized fairly or reduced enough
to win within a realistic search horizon.

## Current Conclusion

The present work establishes a credible mechanism and a consequential offline
selection effect. It also establishes bounded equation discovery in a
controlled host: candidate-budget lookahead gains aggregate across four
families, while cached accounted decision-path gains are confined to affine
and quadratic. It does not establish cold-start superiority, broad scientific
transfer, literal end-to-end time-to-equation outside the controlled accounted
decision-path clock, or refinement efficiency. The next scientific step is
mature-baseline and cross-benchmark validation, not a claim of universal
runtime superiority.
