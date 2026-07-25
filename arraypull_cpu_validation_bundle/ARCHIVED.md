# ArrayPull / CurvSift historical archive

Status: **frozen on 2026-07-26**

This directory preserves the source, configurations, tests, and
human-readable reports from the ArrayPull systems work and the original
CurvSift lookahead study. It is retained for reproducibility and historical
claim auditing, not as the active project.

The active research direction is repository-level **RefineGate**: selective
allocation of high-fidelity parameter fitting under a hard budget.

Archive policy:

- do not add kernels, Triton code, compiler work, or new ArrayPull experiments;
- do not present ArrayPull in the RefineGate title, abstract, method, or primary
  experiment;
- keep the numerical decisions and bounded CurvSift ranking evidence intact;
- use CurvSift only as an optional FP64 one-step allocation feature;
- make archive changes only for reproducibility, security, or factual
  corrections.

The historical decisions remain:

- `NUMERICAL_CONTAINMENT_DECISION.json`
- `LITERAL_TIMING_DECISION.json`
- `TRANSFER_DECISION.json`

They do not authorize a mature-system transfer claim.
