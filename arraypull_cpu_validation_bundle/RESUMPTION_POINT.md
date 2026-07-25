# CurvSift Resumption Point

Updated: 2026-07-26

> **Superseded by RefineGate.** Do not resume this transfer branch. CurvSift is
> retained only as a possible FP64 one-step allocation probe, and ArrayPull is
> archived.

## Current Identity

> CurvSift uses Gauss-Newton lookahead to rank symbolic programs by
> post-refinement potential; ArrayPull is its fused sufficient-statistics
> backend.

Working paper title:

> Rank Before You Refine: Gauss-Newton Lookahead for Symbolic Program
> Selection

## Established

- One Gauss-Newton lookahead improves fixed-bank top-decile recall by a paired
  median `0.1756` with bootstrap 95% CI `[0.1537, 0.2707]`.
- Elite-25% reference recall improves by `0.2998`
  `[0.2754, 0.3838]`; Kendall tau improves by `0.3380`
  `[0.3025, 0.4075]`.
- ArrayPull is `6.985x` faster than matched padded XLA for warm one-step
  scoring on the tested RTX 4090 shape.
- Fresh compilation is `54.542 s` for ArrayPull versus `9.447 s` for XLA.
  Median crossover is about 2,925 population evaluations.
- In a controlled four-family live search, matched-algorithm/configuration XLA
  lookahead improves candidate-budget exact recovery by `0.175` with paired
  95% CI `[0.075, 0.300]` over raw selection.
- Under the declared exact-shape/dtype cache contract, ArrayPull recovery on
  the two-second accounted decision-path host-search clock is `0.30`
  `[0.175, 0.450]`; the cached ArrayPull plus precompiled-XLA hybrid reaches
  `0.50` `[0.350, 0.650]`.
- The deterministic CUDA suite reports 145 passes and one expected xfail.
  Bounded FP32 correctness passes on FP64-reference-stable programs.
- Deterministic numerical containment now catches all twelve retained unstable
  expressions. Across five central `2,048 x 257` banks, accepted FP32 plus
  FP64 fallback agrees with the analytical FP64 reference on every accepted
  row; minimum top-decile overlap is `1.0` and minimum Kendall tau is
  `0.9985`.
- A typed literal supervisor/worker timing and semantic-replay core, an
  equal-work four-arm contract/analysis layer, and a frozen PySR transfer-v1
  plan are implemented. The PySR plan contains `32` equations in four equal
  strata, `10` paired seeds, three arms, and `960` randomized jobs.
- PySR `1.5.10` and the native adapter execute in the merged
  `curvsift-transfer` qualification environment.

## Not Established

- The median best-target rank improvement is `0.0` with bootstrap interval
  `[0.0, 1.0]`.
- The live recovery gain is not broad: cached ArrayPull and the hybrid recover
  affine and quadratic but remain at zero on exponential and rational.
- The hybrid uses six times the candidate-budget full refinements, so no
  refinement-efficiency result exists.
- Target-lineage/recovery audits and declared cache preparation are excluded
  from the accounted host-search clock. The worker also runs three scorer
  timing repeats per generation while the clock charges their median as one
  modeled invocation; no literal end-to-end time-to-equation result exists.
- The live cold-charge row is counterfactual: it adds one separately measured
  compile to each warm trajectory rather than observing repeated cold
  launches.
- Unconditional FP32 correctness fails for some finite, ill-conditioned
  expressions.
- Numerical containment does not pass its continuation gate. FP64 fallback
  reaches `17.58%` on the worst central bank (limit `10%`), and contained
  lookahead takes about `1.41`-`1.50 s` versus `1.38 ms` for the warm fused
  scorer (overhead limit `20%`).
- The literal/equal-work layer has no live subprocess/service executor and no
  result-bearing live-search observations. Deployment-mode isolation is not
  validated, and literal time-to-equation language remains unauthorized.
- The frozen PySR study has not run. Its public custom objective is
  expression-at-a-time, lacks the exact lifecycle telemetry required by the
  protocol, and narrows objective values to FP32 when PySR precision is 32.
- ArrayPull has no compile-inclusive short-search advantage, mature
  symbolic-regression baseline, second-GPU replication, or final
  GPU-establishment claim.

## Stop Decision and Next Move

The predeclared sequence stops after numerical containment: five scientific
agreement checks pass, but the fallback and overhead limits fail decisively.
Do not launch the `960`-job PySR matrix or describe the current work as a
literal time-to-equation study.

The defensible near-term output is the bounded CurvSift workshop paper:

> Gauss-Newton lookahead improves ranking and controlled-host recovery, while
> the first deterministic numerical-containment policy is too expensive and
> fallback-heavy to authorize mature-system transfer.

If the transfer branch is resumed, require a new predeclared containment
policy to pass before search work. After that, first run a small serial
expression-at-a-time PySR semantic pilot with a mandatory backend handshake.
A result-bearing study still needs a SymbolicRegression.jl event sink (and
probably candidate batching) for exact generation, selection, refinement, and
discovery telemetry. Do not optimize compilation, add a second mature system,
or build more kernels in this branch.

Retain the current attribution: gains shared by XLA and ArrayPull belong to
Gauss-Newton lookahead. Cached-only gains are ArrayPull deployment results only
within the declared cache contract.

## Start Here

- `CURRENT_STATE_AND_FUTURE_WORK.md`
- `PAPER_STORY.md`
- `PAPER_READINESS_REPORT.md`
- `PAPER_EXPERIMENT_PROTOCOL.md`
- `PAPER_CLAIM_LEDGER.md`
- `RANKING_FIDELITY_REPORT.md`
- `LIVE_SEARCH_REPORT.md`
- `NUMERICAL_CONTAINMENT_DECISION.json`
- `LITERAL_TIMING_DECISION.json`
- `TRANSFER_DECISION.json`
- `gpu/results/research_identity_decision.json`
- `gpu/results/paper/paper_readiness_decision.json`
- `gpu/results/ranking_fidelity/20260725T070255Z-ranking_fidelity/paired_analysis.json`
- `gpu/results/live_search/20260725T121819Z-live_search/paired_analysis.json`
- `gpu/results/live_search/20260725T121819Z-live_search/decision.json`

Environment:

```bash
conda activate arraypull-paper-repro
export PYTHONNOUSERSITE=1
```

Optional native-PySR qualification environment:

```bash
conda create -n curvsift-transfer --clone arraypull-paper-repro
conda run -n curvsift-transfer \
  env PYTHONNOUSERSITE=1 python -m pip install pysr==1.5.10
```

The first PySR import provisions Julia dependencies and belongs inside a cold
deployment measurement. The qualification environment is local state, not a
tracked artifact.

After changing evidence or reports, regenerate:

```bash
python gpu/scripts/build_paper_evidence.py
python gpu/scripts/checksum_paper_artifacts.py
python scripts/make_manifest.py
python scripts/verify_bundle.py
```
