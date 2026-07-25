# Experimental Protocol

## 1. Research questions

The campaign answers these questions independently:

1. Are the primal values and derivatives correct?
2. Are NumPy protocol dispatch, forward mode, reverse mode, reusable VJPs, higher-order derivatives, and external integration internally consistent?
3. Do fused pullbacks and rematerialization reduce retained structure?
4. Does exact AD improve numerical-optimization work relative to finite differences?
5. Does levelwise evaluation reduce CPU overhead for balanced repeated trees?
6. Can a one-line PyTorch backend apply the transformation conservatively?
7. Does the mechanism survive comparison with TorchInductor?
8. Which claims still require GPU evidence?

No single benchmark is allowed to answer all eight.

## 2. Frozen subject and independent harness

`subject/` is treated as the implementation under test. The independent harness lives under `validation/`. A baseline run must be completed before changing the subject. When an agent patches code, it must preserve the pre-patch result and produce a new result directory.

If restored from an external artifact, `reference_results/` contains
historical observations only. The runner never reads those values to decide
pass/fail.

## 3. Correctness hierarchy

The validation stack uses multiple oracles:

- analytic derivatives for the EML primitive;
- central directional differences for independent smooth programs;
- reverse/forward mode agreement;
- the JVP/VJP adjoint identity;
- `jacrev`/`jacfwd` agreement;
- fused/decomposed implementation agreement;
- PyTorch `gradcheck`, `gradgradcheck`, `opcheck`, `vmap`, JVP, and VJP;
- dense Jacobians as an oracle for matrix-free products;
- nodewise trees as an oracle for levelwise and custom-pullback trees.

A candidate is not declared correct merely because two implementations share the same code path.

## 4. Randomized programs

Random expression programs use bounded smooth operations to avoid turning finite-difference noise or undefined domains into false failures. Each generated scalar objective is checked by:

- reverse-mode directional derivative;
- forward-mode directional derivative;
- central directional difference;
- direct forward/reverse disagreement.

The expression text, error, and seed are retained for failures. Bounded deterministic replays must produce identical digests.

## 5. ArrayPull matcher contract

The prototype accepts only a complete balanced binary tree with internal form

\[
\exp(\alpha x)-\log y,
\]

one common scalar \(\alpha\), consecutive leaves, no shared interior nodes, and no unmatched call nodes.

Positive tests require an actual match plus value/gradient parity. Negative tests require rejection plus correct fallback. Controls include:

- a non-EML affine tree;
- heterogeneous \(\alpha\);
- an extra output operation;
- an unbalanced topology;
- a shared subgraph.

This ensures the backend does not manufacture a speedup by rewriting graphs outside its proven semantics.

## 6. Timing protocol

Performance comparisons use:

- warmups;
- paired measurements;
- randomized candidate order;
- equal iteration counts within a pair;
- per-call timings;
- medians, standard deviation, median absolute deviation;
- paired speedup samples;
- percentile-bootstrap intervals for median speedup.

The report treats a row as a statistically separated win only when the 95% interval is above 1.0. Small profiles are integrity tests; broad performance conclusions should use `standard` or `full`.

## 7. Compiler comparisons

Eager, hand-levelwise, custom-pullback, one-line backend, and Inductor paths are reported separately. Compile-and-first-run time is not mixed with steady-state latency. The focused Inductor grid prevents compiler cost from being silently skipped while keeping the campaign tractable.

A gain over eager mode is evidence of dispatch reduction, not automatically an advantage over Inductor.

## 8. Optimization protocol

SciPy L-BFGS-B receives either exact AD values/gradients or two-point finite differences. Runs are order-balanced. Report:

- success;
- final objective and solution agreement;
- iterations;
- function and gradient evaluations;
- median wall time;
- evaluation-reduction factor.

Matrix-free Gauss–Newton products are checked against a dense Jacobian oracle, then timed over an increasing size grid.

## 9. Claim discipline

`claims.json` is authoritative. Claims are classified as:

- `ESTABLISHED_*` — permitted within the recorded scope;
- `PRELIMINARY` — interesting but insufficient for a broad conclusion;
- `NOT_ESTABLISHED` — tested without adequate evidence;
- `NOT_TESTED` — outside the campaign;
- `FAILED` — blocked by validation failures.

No paper, abstract, README, or marketing page may promote a `PRELIMINARY`, `NOT_ESTABLISHED`, or `NOT_TESTED` item as a result.

## 10. Reproducibility

Every run records:

- exact profile JSON;
- Python/platform/package information;
- CPU and thread environment;
- all checks and failures;
- raw timing samples;
- generated claim status;
- component and total runtime.

Use the supplied manifest verifier before transferring the bundle.
