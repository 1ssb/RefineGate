# ArrayPull Resumption Point

Updated: 2026-07-26

## Current Identity

> ArrayPull is a fused sufficient-statistics evaluator for budgeted
> symbolic-program ranking.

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
- ArrayPull has no compile-inclusive short-search advantage, mature
  symbolic-regression baseline, second-GPU replication, or final
  GPU-establishment claim.

## Next Build

The small controlled host is complete. The next build should test transfer and
remove the blockers that its result exposes:

1. integrate at least one mature symbolic-regression baseline under matched
   operators, data, seeds, and literal worker wall budgets including recovery
   audits;
2. expand beyond the constructed families to held-out Feynman/SRBench groups
   with noise, extrapolation, and irrelevant variables;
3. detect, simplify, reject, or evaluate in higher precision the unstable
   finite FP32 expressions, then repeat the cross-engine calibration;
4. reduce fresh compilation enough to enter the search horizon or validate the
   exact precompiled-service contract as the explicit deployment boundary;
5. reproduce the central result on a second NVIDIA architecture.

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

After changing evidence or reports, regenerate:

```bash
python gpu/scripts/build_paper_evidence.py
python gpu/scripts/checksum_paper_artifacts.py
python scripts/make_manifest.py
python scripts/verify_bundle.py
```
