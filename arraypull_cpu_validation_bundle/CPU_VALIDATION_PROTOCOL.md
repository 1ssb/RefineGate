# CPU Experimental Validation Protocol

## 1. Research question

The central question is not whether a single mathematical identity can be wrapped in a custom operator. It is whether **structure-aware pullback compilation** can reliably convert a large homogeneous differentiable program into a smaller, faster, and easier-to-integrate execution form without changing its mathematical semantics.

The concrete test object is the binary operation

\[
\operatorname{eml}(x,y)=\exp(x)-\log(y),
\]

and a numerically controlled tree node

\[
T(x,y)=\operatorname{eml}(\alpha x,y)
      =\exp(\!\alpha x)-\log(y), \qquad \alpha>0.
\]

The scaling factor keeps deep balanced trees in a finite positive regime while preserving the repeated EML structure. The local reverse rule is

\[
\bar x \mathrel{+}= \bar z\,\alpha e^{\alpha x},
\qquad
\bar y \mathrel{+}= -\bar z/y.
\]

For a full balanced tree with \(L=2^d\) leaves, a nodewise framework program creates \(L-1\) copies of the same four-operation pattern. ArrayPull evaluates all independent nodes at one depth in a single tensor operation and propagates cotangents level by level. The CPU prototype saves only the leaf tensor and rematerializes levels in backward so that higher-order differentiation remains defined.

The scientific claim under examination is:

> Homogeneous differentiable expression trees admit a safe compiler pull-through from nodewise automatic differentiation to levelwise tensor execution, reducing dispatch and graph overhead while preserving values, first derivatives, and higher-order derivatives.

This protocol is intentionally broader than EML. EML supplies a clean, nontrivial operator with two distinct nonlinear derivatives. The validation must determine which gains arise from primitive fusion, which arise from tree regularity, and which would plausibly transfer to other homogeneous operators.

## 2. Falsifiable hypotheses

### H1 — Primitive equivalence

A fused EML primitive and the transparent decomposition `exp(x) - log(y)` produce equivalent values and vector–Jacobian products for valid real inputs, including broadcasting.

**Failure condition:** any finite test exceeds its dtype-specific tolerance, or broadcasting yields an incorrect reduced cotangent.

### H2 — Transform consistency

Reverse mode, forward mode, dense Jacobians from `jacrev`/`jacfwd`, PyTorch JVP/VJP, `vmap`, and numerical directional differences agree.

**Failure condition:** any adjoint identity, finite-difference comparison, gradcheck, gradgradcheck, or transform contract fails.

### H3 — Structural reduction

A fused primitive uses fewer active tape nodes than its decomposition, and a levelwise whole-tree pullback uses fewer autograd nodes and saved tensors than nodewise execution.

**Failure condition:** the claimed structural reduction is absent at nontrivial depth, or the measurement excludes objects retained for backward.

### H4 — Safe matching

The compiler rewrite accepts only the exact supported graph language and rejects semantically different graphs.

**Failure condition:** a heterogeneous alpha, affine tree, extra operation, unbalanced tree, shared subgraph, or reordered leaf program is rewritten; or fallback changes its result.

### H5 — CPU crossover

At sufficiently large tree depth or leaf count, levelwise execution and the one-line backend outperform nodewise eager execution in paired forward-plus-reverse measurements.

**Failure condition:** no tested nontrivial region has a lower 95% bootstrap bound above 1.0, or gains disappear when allocation, reduction, and backward are included.

### H6 — No universal-speedup fiction

Small trees and single-cotangent pullbacks may have little gain or a loss. The experiment must reveal the crossover rather than suppress it.

**Failure condition:** small or losing cases are removed, retimed under different rules, or summarized only by the maximum speedup.

### H7 — Retained-pullback amortization

Applying multiple cotangents to one retained VJP becomes faster than retracing once the cotangent count exceeds a measurable crossover.

**Failure condition:** the same trace is accidentally reused in the retracing baseline, or trace construction is omitted from the reuse path.

### H8 — Checkpoint tradeoff

Rematerialization preserves gradients and substantially reduces retained graph state, with an explicit compute tradeoff.

**Failure condition:** gradient equivalence fails, or only graph-node counts are reported without timing.

### H9 — Optimization consequence

Exact AD gradients reduce objective evaluations relative to two-point finite differences and produce equivalent optima. At moderate dimension this should translate into wall-clock gain; at tiny dimension overhead may dominate.

**Failure condition:** objective quality is worse, finite-difference calls are miscounted, or only favorable dimensions are reported.

### H10 — Matrix-free consequence

JVP/VJP composition computes \(J^TJv\) accurately without materializing a dense Jacobian and should become faster as residual/parameter dimensions grow.

**Failure condition:** dense Jacobian construction is hidden outside the timed region or the matrix-free product disagrees numerically.

### H11 — PyTorch integration

The primitive satisfies dispatcher, fake-tensor, autograd, AOT, `torch.func`, and compile contracts on CPU.

**Failure condition:** `torch.library.opcheck`, `gradcheck`, `gradgradcheck`, JVP, VJP, `vmap`, or full-graph compilation fails.

### H12 — Accelerator work is justified, not presumed

GPU implementation should proceed only after CPU correctness, safety, and nontrivial crossover gates pass.

**Failure condition:** GPU claims are inferred from CPU dispatch measurements or from a device-polymorphic Python implementation without accelerator profiling.

## 3. Experimental factors

The full campaign varies:

- random seed;
- tree depth and leaf count;
- batch size;
- float32 and float64;
- CPU thread count;
- fused versus decomposed primitive;
- nodewise versus direct levelwise versus custom-pullback versus one-line backend;
- eager versus focused TorchInductor execution;
- cotangent count for VJP reuse;
- array width and chain depth for NumPy tape experiments;
- optimization dimension;
- residual and parameter dimensions for matrix-free Gauss–Newton;
- supported and deliberately unsupported graph topology.

The configuration files define the matrix before results are observed. A reviewer may add a profile, but thresholds and existing rows must not be weakened post hoc.

## 4. Baselines

### 4.1 Mathematical baselines

1. Closed-form derivatives where available.
2. Central finite differences for scalar directional derivatives.
3. JVP–VJP adjoint identity:
   \[
   \langle w,Jv\rangle=\langle J^Tw,v\rangle.
   \]
4. `jacrev` versus `jacfwd`.
5. PyTorch transparent ATen expression.
6. Dense Jacobian construction for matrix-free products.

### 4.2 Performance baselines

1. **NumPy decomposed tape:** separate exp, log, subtraction nodes.
2. **NumPy fused primitive:** one EML node with direct VJP.
3. **Retraced VJP:** trace once per cotangent.
4. **Retained VJP:** trace once, apply many cotangents.
5. **PyTorch nodewise eager:** one operator sequence per internal node.
6. **PyTorch levelwise eager:** tensorize all nodes at a depth.
7. **PyTorch custom pullback:** one rematerializing autograd node.
8. **One-line ArrayPull backend:** `torch.compile(..., backend=ArrayPullBackend())`.
9. **TorchInductor nodewise and levelwise:** focused compiler baselines; compilation and first-run time reported separately.
10. **SciPy two-point finite difference:** `jac='2-point'`.
11. **SciPy exact AD:** one-line value-and-gradient adapter.

No speedup may be described without naming the denominator. In particular, “36× faster” against eager nodewise dispatch is not “36× faster than PyTorch” and is not evidence of superiority over Inductor.

## 5. Timing policy

### 5.1 Included work

Tree timings include:

- fresh differentiable input construction or gradient clearing as specified by the harness;
- forward execution;
- scalar reduction;
- reverse execution;
- gradient materialization.

The timing does not isolate a forward kernel and then imply a training-step gain.

### 5.2 Warmup and pairing

Each variant receives the same number of warmups. Repeated measurements randomize variant order with a fixed seed. Speedup samples are paired by repeat:

\[
s_i = t_{\text{baseline},i}/t_{\text{candidate},i}.
\]

The report retains every raw timing and speedup sample, plus minimum, median, maximum, mean, standard deviation, median absolute deviation, and a bootstrap 95% interval for the median.

### 5.3 Compilation

For compiler baselines, report separately:

- compilation plus first execution;
- steady-state forward-plus-reverse;
- graph-match success/failure;
- numerical error.

A large compile cost may be amortized for repeated workloads, but it cannot be silently omitted from an adoption claim.

### 5.4 Threading

Thread-control variables are recorded. The standard profile uses one thread to isolate dispatch and graph effects. Full and soak profiles vary thread count to test whether gains survive stronger CPU parallelism. The report must not compare a one-thread baseline against a multithreaded candidate.

### 5.5 Machine state

Record Python, NumPy, SciPy, PyTorch, OS, CPU model, logical CPU count, affinity, and thread environment. Avoid concurrent heavy work. Do not mix timings from different machines in one speedup calculation.

## 6. Correctness thresholds

Thresholds are dtype and experiment specific:

- float64 fused/reference values and gradients: typically \(2\times10^{-12}\) to \(4\times10^{-11}\);
- float32 tree values/gradients: typically \(8\times10^{-5}\), with a modest multiplier for accumulated gradients;
- finite-difference directional checks: \(2\times10^{-5}\) relative to a scale floor because truncation and cancellation are intrinsic;
- JVP–VJP adjoint identities: near machine precision in float64;
- optimization objective agreement: \(5\times10^{-8}\);
- matrix-free products: \(2\times10^{-10}\) absolute in the configured float64 problems.

Thresholds are encoded in the harness. If a threshold is scientifically wrong, change it in a new protocol revision before rerunning; do not patch it only for failed rows.

## 7. Experiment blocks

### E0 — Integrity and environment

1. Verify the SHA-256 manifest.
2. Record environment.
3. Ensure CPU-only execution for the present campaign.
4. Set deterministic seeds and thread controls.
5. Preserve the original subject snapshot.

### E1 — Replay shipped evidence

Run every test and benchmark shipped with `subject/`:

- engine gradients;
- forward-mode and transpose tests;
- NumPy protocol tests;
- robustness benchmark;
- fundamental benchmark;
- optimization benchmark;
- legacy problem bank;
- paper result generator when enabled.

This verifies reproducibility but is not independent evidence because the implementation and its tests share authorship.

### E2 — Independent NumPy differentiation

Generate random smooth objectives from matrix products, trigonometric kernels, stable log/exp forms, shape transformations, concatenation, broadcasting, clipping away from kinks, and Euclidean norms. Compare AD directional derivatives with central differences. Independently test JVP–VJP transpose and `jacrev`/`jacfwd` agreement.

### E3 — Primitive fusion

Across width/depth grids:

1. build identical EML chains with fused and decomposed primitives;
2. run forward plus backward;
3. count active graph nodes;
4. time with paired random order;
5. report crossover and confidence intervals.

### E4 — Reusable VJP

Across widths and cotangent counts:

- retained path: one trace plus all pullback applications;
- retrace path: a new trace for every cotangent.

Include cotangent count one, where reuse may not win.

### E5 — Checkpointing and deep tapes

Compare direct and checkpointed blocks for gradient identity, graph nodes, and timing. Build a tape well beyond normal recursion depth to ensure iterative traversal.

### E6 — PyTorch primitive contracts

Run:

- `torch.library.opcheck`;
- broadcasted forward and reverse comparisons;
- `gradcheck` and `gradgradcheck` for several shapes;
- JVP and VJP;
- `vmap` against a loop;
- full-graph compile of an ordinary EML expression.

### E7 — Whole-tree correctness

For every configured seed, dtype, and depth:

- nodewise reference;
- direct levelwise evaluation;
- custom rematerializing pullback;
- one-line backend.

Compare values and gradients. Run separate higher-order gradchecks on small whole trees.

### E8 — Rewrite safety

Positive controls must match complete balanced homogeneous trees. Negative controls must reject:

- non-EML affine trees;
- one differing alpha;
- extra arithmetic after the root;
- unbalanced topology;
- shared subgraphs;
- reordered leaves.

Fallback values and gradients must remain correct.

### E9 — PyTorch CPU scaling

Measure nodewise, levelwise, custom-pullback, and one-line backend over depth, batch, dtype, and thread grids. Profile saved tensors and autograd graph nodes at a fixed nontrivial point.

The expected mechanism is dispatch and graph compression, so depth is a primary independent variable. A convincing result should show speedup increasing with repeated structure rather than appearing only at one handpicked size.

### E10 — TorchInductor comparison

Compile nodewise and levelwise variants for a focused crossover grid. Report compile-first-run time and steady state. If Inductor eliminates most of the nodewise overhead, that is a scientifically important boundary: ArrayPull would then need a stronger kernel, memory, or compile-time advantage rather than an eager-only story.

### E11 — Numerical optimization

Run L-BFGS-B with exact AD and two-point finite differences on identical objectives and initial points. Report:

- success;
- final objective;
- solution gap;
- iterations;
- objective evaluations;
- gradient evaluations;
- paired wall time.

Retain the small-dimensional row even when exact AD is slower.

### E12 — Matrix-free Gauss–Newton

For increasing residual/parameter sizes, compare matrix-free \(J^TJv\) with dense Jacobian construction. Report error, work dimensions, and timing.

### E13 — Randomized adversarial testing

Generate random smooth NumPy expression programs and random stable EML trees. Replay a bounded subset to compare deterministic digests. Fuzz the matcher with positive and negative mutations.

## 8. Acceptance gates

A CPU prototype is considered established only when all of the following hold:

1. All shipped suites return zero.
2. All independent correctness checks pass.
3. All negative rewrite controls are rejected with correct fallback.
4. The complete configured PyTorch grid has geometric-mean ArrayPull speedup above 1.20×.
5. The scaled region (depth at least five, batch at least 64) has geometric-mean speedup above 1.50×.
6. Saved-tensor bytes fall by at least 1.50× at the memory profile point.
7. For dimensions at least 20, exact-AD optimization agrees in objective, reduces function evaluations by more than 5×, and is at least 1.20× faster in the configured campaign.

These gates establish the tested CPU prototype. They do not establish GPU SOTA or general applicability to arbitrary graphs.

## 9. Result interpretation

### Strong positive result

- zero correctness/safety failures;
- speedup rises with tree depth;
- levelwise and backend results agree;
- custom pullback reduces retained state;
- Inductor comparison clarifies whether gains remain after compiler fusion;
- optimization experiments demonstrate a practical downstream consequence;
- small-case losses remain visible.

### Narrow positive result

- correctness and large eager speedups pass;
- Inductor matches or beats the prototype;
- benefit is therefore a graph-normalization or eager-runtime result, not compiler SOTA.

This can still justify a paper and further work, but the marketing claim must be narrower.

### Negative result

- speedups vanish outside one synthetic shape;
- matcher cannot be made conservative;
- second-order differentiation fails;
- compile overhead dominates realistic reuse;
- Inductor consistently wins and no memory advantage remains;
- optimization consequences disappear.

A negative result is valuable: it prevents premature GPU and upstream work.

## 10. Threats to validity

1. **Synthetic regularity.** Balanced homogeneous trees are unusually favorable. Real programs may be heterogeneous or irregular.
2. **Whole-graph prototype.** The present backend recognizes a captured tree function, not arbitrary subgraphs inside a large model.
3. **Python implementation.** The custom pullback is not a C++/Triton kernel; CPU gains measure structure and dispatch, not final implementation quality.
4. **Machine specificity.** Absolute times depend on CPU, libraries, and scheduler state.
5. **Compiler evolution.** Inductor behavior may change across PyTorch versions.
6. **Numerical domain.** EML requires positive logarithm inputs. Stable test distributions do not replace a production domain policy.
7. **Precision coverage.** CPU validation covers float32/float64; BF16/FP16 accelerator behavior is not inferred.
8. **Workload representativeness.** Optimization and expression workloads are scientific proxies, not a claim about all neural networks.
9. **Measurement overhead.** Very small operations can be dominated by timer and Python overhead; crossover plots matter more than isolated tiny rows.
10. **Multiple comparisons.** The protocol reports complete grids and raw samples rather than selecting the best row.

## 11. Claims permitted after a passing CPU run

Permitted:

- “The tested CPU prototype preserves values and first/second derivatives.”
- “A conservative whole-tree rewrite safely rejects specified non-matching graphs.”
- “On the reported CPU and configured grid, levelwise pullback execution reduces dispatch/graph overhead and achieves the reported paired speedups.”
- “Fused EML and reusable VJPs reduce tape/retrace overhead.”
- “Exact AD and matrix-free products improve the reported numerical-optimization workloads.”
- “The CPU evidence justifies implementing and testing a GPU kernel.”

Not permitted:

- “Universal autodiff acceleration.”
- “SOTA PyTorch performance” without strongest-baseline and workload qualification.
- “GPU scalable” based only on device-polymorphic Python code.
- “Faster than TorchInductor” when only eager is the denominator.
- “Production-ready PyTorch backend.”
- “One-line speedup for arbitrary models.”

## 12. Reproduction commands

```bash
python scripts/verify_bundle.py
./scripts/run_cpu_validation.sh smoke
./scripts/run_cpu_validation.sh standard
./scripts/run_cpu_validation.sh full
```

To preserve a custom output directory:

```bash
./scripts/run_cpu_validation.sh standard \
  --output /absolute/path/to/results/run-name
```

To isolate correctness before expensive grids:

```bash
python run_validation.py --profile smoke --no-legacy
```

Every reported empirical statement must trace to `results.json` from the same run.
