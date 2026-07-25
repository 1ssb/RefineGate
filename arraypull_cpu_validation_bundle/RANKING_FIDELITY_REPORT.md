# CurvSift Ranking-Fidelity Report

Artifact note: raw records and score vectors named below are generated evidence
and must be restored from an immutable artifact or regenerated; they are not
tracked in the source repository.

> **Historical stage report.** This document records the fixed-bank ranking
> gate and the decision that authorized a controlled host search. That search
> has since been completed. See `LIVE_SEARCH_REPORT.md` and
> `RESUMPTION_POINT.md` for the current evidence and claim boundary.

Status: ranking hypothesis supported; equal-time systems gate failed; a
controlled algorithmic host-search experiment is justified.

## Research Identity

The evidence supports this narrow description:

> **CurvSift uses Gauss-Newton lookahead to rank symbolic programs by
> post-refinement potential; ArrayPull is its fused sufficient-statistics
> backend.**

The tested mechanism directly computes per-program loss, `J^T r`, and `J^T J`
for padded mixed postfix programs without materializing a
`[programs, samples, parameters]` Jacobian. One damped Gauss-Newton trial then
scores each structure by its attainable local fit rather than only by loss at
its random initial constants.

The evidence does not support an ICLR-ready time-to-equation claim. Matched XLA
produces essentially the same one-step ranking and has a much lower fresh
compile cost. That blocks an ArrayPull-specific cold-start performance claim,
not the scientific question of whether better selection improves recovery.

## Protocol

The principal configured run used:

- 10 equation families: affine, quadratic, bilinear, exponential, decay,
  Gaussian, logarithmic, rational, saturation, and mixed interaction;
- 4,096 mixed candidate programs per bank;
- 512 training and 512 held-out validation samples;
- four parameter slots, at most 16 postfix instructions, and stack depth eight;
- five paired bank seeds at 0% and 1% training noise;
- 100 paired candidate banks in total;
- strict division and logarithm domains;
- 32-step XLA LM validation loss as the high-budget reference;
- 10 randomized warm timing samples per method in the ranking run;
- 10,000 paired bootstrap resamples in the final statistical analysis.

Every bank contained the target structure with multiple random initializations,
equivalent forms, one- and two-edit mutations, competitors, random expressions,
invalid-domain expressions, and overparameterized variants. The XLA score is a
high-budget local reference, not a global symbolic optimum.

Principal artifacts:

- `gpu/results/ranking_fidelity/20260725T070255Z-ranking_fidelity/raw.json`;
- `gpu/results/ranking_fidelity/20260725T070255Z-ranking_fidelity/paired_analysis.json`;
- score vectors under
  `gpu/results/ranking_fidelity/20260725T070255Z-ranking_fidelity/scores/`;
- resolved Hydra configuration in the same run directory.

## Implementation

The bounded experiment added:

- `arraypull/expression/mixed_ir.py`: compact padded postfix population IR,
  structural hashes, reuse ratio, and signature entropy;
- `arraypull/kernels/heterogeneous_stats.py`: fused Triton interpreter for
  variables, parameters, constants, arithmetic, division, square, exp, log,
  sin, and cos;
- `arraypull/search/lookahead.py`: raw, Adam, and damped Gauss-Newton trial
  scoring;
- `arraypull/search/ranking.py`: Kendall, Spearman, top-fraction recall, NDCG,
  false-discard, and target-rank metrics;
- configured candidate-bank, XLA-reference, ranking, paired-analysis, and
  structural-amortization experiments.

The fused pilot is currently FP32-only, supports at most four active parameter
slots, 24 instructions, and stack depth eight. Invalid programs receive
infinite loss and zero sufficient statistics; invalidity is isolated by
candidate.

## Correctness

The mixed-engine tests compare fused statistics with the materialized
analytical reference, including invalid-domain isolation and a Gauss-Newton
trial. The canonical CUDA suite reports:

```text
108 passed, 1 expected xfail
```

The population-scale Hydra audit tested five seeds of 2,048 mixed programs and
257 samples. Each 64-program analytical subset was deliberately enriched with
the largest ArrayPull/XLA disagreements. Against an FP64 materialized oracle:

- 60-64 of 64 selected programs per seed were FP32 reference-stable;
- ArrayPull matched the FP64 oracle for every statistic on every stable subset;
- bounded FP32 kernel correctness passed;
- unconditional FP32 scientific correctness failed.

The failures are finite but ill-conditioned formulas, including reused
parameters that cancel algebraically, such as `(p/x)/(p*x)`. Different FP32
evaluation orders leave small derivative residuals that large losses amplify.
These rows are retained rather than hidden by wider tolerances. ArrayPull does
not yet implement a runtime conditioning detector or symbolic cancellation
pass, so unconditional mixed-expression correctness is not claimed.

Audit artifact:
`gpu/results/heterogeneous_correctness/20260725T070201Z-heterogeneous_correctness/raw.json`.

ArrayPull and the independently implemented padded XLA one-step scorer also
agree closely on the central banks:

| Agreement metric | Result |
| --- | ---: |
| Minimum top-decile overlap | 0.9927 |
| Median top-decile overlap | 1.0000 |
| Minimum Kendall tau | 0.9948 |
| Median Kendall tau | 0.9979 |
| Maximum competitive-set p99 relative loss difference | 0.00281 |

Large absolute tail differences occur for extreme exponential expressions.
They do not materially change competitive-candidate rankings, but they rule out
an exact bitwise cross-framework equivalence claim.

## Ranking Result

Across 100 paired banks:

| Metric | Raw initial loss | ArrayPull GN | Paired median gain | Bootstrap 95% CI |
| --- | ---: | ---: | ---: | ---: |
| Top-decile recall | 0.1756 | 0.3878 | +0.1756 | [0.1537, 0.2707] |
| Kendall tau | 0.1474 | 0.4841 | +0.3380 | [0.3025, 0.4075] |
| Elite-25% reference recall | 0.3457 | 0.6582 | +0.2998 | [0.2754, 0.3838] |
| False-discard relative reduction | - | - | 0.2232 | [0.1909, 0.3302] |

One Adam step was close to raw scoring: median top-decile recall was 0.1878 and
median Kendall tau was 0.1691. The benefit is therefore not explained by merely
taking any parameter update.

At 1% noise, the paired median gains remain +0.1756 top-decile recall,
+0.3464 Kendall tau, and +0.3057 elite recall. The result is not restricted to
the noiseless rows.

The median improvement in the rank of the best known-target structure is
`0.0`, with bootstrap 95% interval `[0.0, 1.0]`. The aggregate result therefore
shows better preservation of reference-good candidates, not yet better
preservation or recovery of the single correct structure.

## Family Results

Each cell is the paired median gain with its bootstrap 95% interval.

| Family | Top-decile recall gain | Kendall gain |
| --- | ---: | ---: |
| Affine | +0.4085 [0.3488, 0.4329] | +0.4415 [0.4296, 0.4934] |
| Quadratic | +0.5256 [0.4902, 0.5610] | +0.5870 [0.5802, 0.6099] |
| Bilinear | +0.5939 [0.5805, 0.6220] | +0.6178 [0.6058, 0.6505] |
| Exponential | +0.1195 [0.1024, 0.1268] | +0.3739 [0.3654, 0.3856] |
| Decay | +0.1341 [0.1293, 0.1585] | +0.1926 [0.1383, 0.2382] |
| Gaussian | +0.1134 [0.1037, 0.1305] | +0.2740 [0.2628, 0.2897] |
| Logarithmic | +0.2171 [0.1805, 0.2439] | +0.3245 [0.3117, 0.3289] |
| Rational | -0.0415 [-0.0585, -0.0268] | +0.2537 [0.2437, 0.2587] |
| Saturation | +0.1573 [0.1488, 0.1707] | +0.2486 [0.2402, 0.2558] |
| Mixed interaction | +0.6390 [0.6146, 0.6488] | +0.6525 [0.6420, 0.6712] |

The rational family is a material negative control: global ordering improves,
but top-decile recall and false-discard behavior become worse. A search method
cannot treat one-step lookahead as uniformly beneficial.

## Systems Result

Warm medians for one 4,096-program bank were:

| Scorer | Median |
| --- | ---: |
| ArrayPull raw statistics | 1.288 ms |
| ArrayPull one Adam trial | 2.511 ms |
| ArrayPull one GN trial | 2.558 ms |
| Matched XLA one GN trial | 17.833 ms |
| XLA 32-step reference fit | 238.387 ms |

ArrayPull GN is 6.985x faster than matched XLA GN in the median paired warm
ratio. This is a steady-state result only.

Fresh compilation reverses the result:

| Compiler path | Compile plus first use |
| --- | ---: |
| ArrayPull Triton lookahead | 54.542 s |
| Matched XLA lookahead | 9.447 s |

The structural-amortization experiment swept uniform reuse ratios
`rho=P/G` of 1, 2, 4, 8, 16, 64, and 256 with 4,096 programs and 512 samples.
Each row retained 30 randomized warm samples. ArrayPull remained
6.781x-7.027x faster warm, independent of structural reuse, because both tested
paths are generic padded interpreters.

The compile-inclusive crossover was 2,855-2,970 population evaluations, with a
median of 2,925. At the configured 512-evaluation search horizon:

- ArrayPull won 0 of 7 reuse rows;
- the XLA/ArrayPull total-time ratio was approximately 0.333-0.338;
- equivalently, XLA was about 2.96x-3.01x faster after compilation.

At 4,096 evaluations ArrayPull is faster in all seven projections, but that
horizon is roughly eight times the frozen practical gate. It does not rescue
the configured short-search result.

## Memory

The structural sweep measured a 15,115,264-byte PyTorch allocator peak for
ArrayPull lookahead. XLA reported 1,005,892,912 bytes of static temporary
storage for its compiled
one-step executable. These are different measurement systems and are retained
separately. No cross-framework peak-memory reduction is claimed.

## Related Boundary

EvoGP already provides tensorized heterogeneous trees and population/data GPU
parallelism, so heterogeneous evaluation alone is not a novelty claim:
<https://arxiv.org/abs/2501.17168>. Its open constant-optimization request
confirms a possible future integration point:
<https://github.com/EMI-Group/evogp/issues/7>.

SAGE-Fit independently identifies the “good structure, bad score” problem and
improves parameter fitting inside symbolic regression:
<https://arxiv.org/abs/2605.23272>. ArrayPull would need an equal-budget
time-to-equation result, not only a ranking pilot, to establish a distinct
search contribution.

JAXopt exposes JIT-compiled LM with non-materialized Jacobian operation, so XLA
is a required strong baseline:
<https://jaxopt.github.io/stable/_autosummary/jaxopt.LevenbergMarquardt.html>.
Constant-optimization studies also show that no optimizer dominates every
symbolic-regression regime:
<https://arxiv.org/abs/2412.02126>.

## Decision

The scientific ranking-fidelity gate passes. The equal-time systems gate does
not. Under the original continuation charter, EvoGP/PySR integration and
time-to-equation experiments were not authorized and were not run.

That historical stop was too broad for the evidence now available. A
controlled host experiment is scientifically justified because ranking is the
selection signal and can improve recovery or reduce full refinements without a
massive runtime speedup. It must include matched XLA lookahead, charge fresh
ArrayPull compilation, label cached execution separately, and attribute any
shared search gain to Gauss-Newton lookahead rather than ArrayPull.

Supported:

- fused mixed-program construction of loss, `J^T r`, and `J^T J` on the tested
  CUDA shape for the configured FP32-reference-stable regime;
- improved fixed-bank ranking and elite survival from one GN lookahead;
- a warm steady-state advantage over the matched padded XLA scorer.

Unsupported:

- faster fresh or short-run heterogeneous search than XLA;
- signature-specialized or adaptive hot/cold execution;
- end-to-end time-to-equation improvement;
- superiority over EvoGP, PySR, SAGE-Fit, or SRBench methods;
- cross-architecture or real-scientific-workload generality;
- unconditional FP32 scientific correctness for ill-conditioned expressions;
- ICLR paper readiness.

The current result is a strong positive/negative systems study, not yet the
claimed symbolic-search paper.

The revised narrative and application gate are in `PAPER_STORY.md`.

## Reproduction

```bash
conda activate arraypull-paper-repro
export PYTHONNOUSERSITE=1

python gpu/benchmarks/ranking_fidelity.py
python gpu/benchmarks/structural_amortization.py
python gpu/benchmarks/ranking_fidelity_analysis.py
python gpu/benchmarks/heterogeneous_correctness.py
python -m pytest gpu/tests -q \
  --junitxml=gpu/results/paper/tests/pytest-py311-torch2.11.xml
python gpu/scripts/validate_paper_environment.py
python gpu/scripts/build_paper_evidence.py
```

All experiment matrices and thresholds are Hydra/OmegaConf YAML files under
`gpu/benchmarks/config/`.
