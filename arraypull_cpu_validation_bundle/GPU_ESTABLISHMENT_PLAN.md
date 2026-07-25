# Does ArrayPull Need GPU Testing to Be Established?

## Direct answer

**A GPU is not required to establish the mathematical idea, the automatic-differentiation rules, the safety of the graph transformation, or a real CPU performance result.** Those can be established rigorously with the CPU campaign in this bundle.

**A GPU is required to establish the broader claim that this should become a PyTorch-level performance update for accelerator workloads.** No CPU experiment can prove CUDA/ROCm kernel-launch reduction, memory-bandwidth behavior, mixed-precision stability, or end-to-end accelerator speedup.

The project therefore has two distinct establishment levels.

## Level A — CPU/algorithmic establishment

A passing CPU campaign establishes:

1. the fused EML value and pullback;
2. forward/reverse/Jacobian consistency;
3. higher-order differentiation of the rematerializing tree primitive;
4. a conservative matcher with correct fallback;
5. graph-node and saved-tensor reductions;
6. a reproducible CPU crossover from nodewise to levelwise execution;
7. benefits from reusable pullbacks and matrix-free products;
8. practical optimization consequences;
9. exact conditions where the idea does not help.

That is enough for a defensible research statement such as:

> Repeated homogeneous expression trees can be compiled into levelwise pullback programs that preserve derivatives and reduce CPU framework overhead.

It is also enough to decide whether the engineering cost of an accelerator implementation is justified.

## Level B — accelerator and PyTorch-level establishment

GPU measurements become mandatory for claims such as:

- “scales on GPUs”;
- “reduces kernel launches”;
- “outperforms TorchInductor”;
- “improves training throughput”;
- “reduces accelerator peak memory”;
- “works in mixed precision”;
- “is suitable for a PyTorch pull request.”

A Python implementation that accepts CUDA tensors is not evidence. Device compatibility and device performance are different questions.

## CPU go/no-go gate before GPU work

Proceed to GPU implementation only if the standard or full CPU profile shows:

- zero correctness and matcher-safety failures;
- a nontrivial scaled-region speedup, not merely a best-case row;
- a clear mechanism: dispatch compression, graph compression, or retained-state reduction;
- visible crossover behavior rather than universal claims;
- no unresolved second-order or transform failure;
- focused comparison with TorchInductor;
- at least one downstream numerical workload with practical gain.

The current harness encodes these requirements in its CPU verdict.

## GPU implementation phases

### Phase 1 — device-correct prototype

Implement the exact levelwise algorithm using ordinary CUDA PyTorch operations. Test:

- values and gradients against nodewise PyTorch;
- JVP, VJP, `vmap`, gradcheck where practical, and double backward;
- float64 and float32 first;
- noncontiguous inputs and dynamic batch sizes;
- positive-domain enforcement for right operands.

This phase checks semantics only. It may still launch several kernels per level.

### Phase 2 — Triton or C++/CUDA kernel

Implement fused forward and backward kernels. Candidate designs:

1. one kernel per tree level;
2. several shallow levels fused in one kernel;
3. persistent or cooperative evaluation for small per-node payloads;
4. saved-intermediate and recompute variants;
5. specialized kernels for fixed depth and a generic dynamic-depth path.

The kernel must preserve the conservative pattern semantics and expose fake/meta implementations for compilation.

### Phase 3 — compiler integration

Move from a whole-function backend prototype to a real subgraph pass:

- identify maximal supported subtrees inside larger FX/AOT graphs;
- preserve surrounding operations;
- guard shapes, dtypes, devices, alpha, and domain assumptions;
- attach a decomposition/fallback;
- avoid graph breaks;
- integrate with Inductor scheduling rather than competing through an opaque call when transparency is better;
- quantify compile-time overhead and cache behavior.

### Phase 4 — accelerator benchmarking

At minimum compare:

1. eager nodewise PyTorch;
2. `torch.compile`/Inductor nodewise graph;
3. direct levelwise PyTorch;
4. compiled levelwise PyTorch;
5. ArrayPull custom kernel;
6. hand-fused reference when possible.

Measure:

- forward time;
- forward-plus-backward time;
- compile plus first-run time;
- steady-state time;
- peak allocated and reserved memory;
- saved activation bytes;
- kernel count and launch time;
- achieved memory bandwidth;
- occupancy and register pressure where relevant;
- numerical error;
- throughput versus depth, leaves, batch, dtype, and reuse count.

Use device synchronization around timing and a GPU-appropriate benchmark utility. Retain raw samples.

### Phase 5 — mixed precision

Test FP32, TF32 where applicable, FP16, and BF16. EML combines exponential and logarithmic sensitivity, so production kernels need an explicit precision policy:

- accumulation dtype;
- exp/log evaluation dtype;
- overflow and underflow limits;
- behavior near zero right operands;
- autocast registration;
- gradient scaling;
- finite/nonfinite propagation.

A fast mixed-precision kernel that changes optimization behavior is not acceptable.

### Phase 6 — realistic workloads

Use at least two real or openly specified workloads where the repeated structure arises naturally. Candidates include:

- batched symbolic-expression evaluation;
- generated scientific kernels;
- repeated likelihood or log-partition subexpressions;
- differentiable optimization residuals;
- physics/PDE residual expression trees;
- probabilistic-program expression graphs.

For each workload report pattern coverage, end-to-end time, peak memory, compile time, and fallback fraction. Do not describe a synthetic balanced tree as a universal application benchmark.

### Phase 7 — multi-device breadth

A serious upstream case should cover more than one accelerator generation and, where feasible, more than one backend family. At a minimum:

- multiple NVIDIA architectures;
- one AMD/ROCm path or a clear backend-neutral decomposition;
- CPU fallback;
- CI-friendly small correctness tests without mandatory accelerator access.

## Accelerator acceptance gates

A credible accelerator result should clear all of the following:

1. zero value/gradient/transform failures over the device test matrix;
2. no unsafe graph matches;
3. at least 1.30× end-to-end forward-plus-backward speedup over the strongest applicable compiled baseline on two representative workloads, **or** at least 25% peak-memory reduction at comparable time;
4. gains on more than one problem size and more than one accelerator;
5. compile overhead amortization reported explicitly;
6. no material convergence degradation in a downstream optimization task;
7. profiler evidence supporting the proposed mechanism;
8. small and unsupported cases fall back without significant regression.

These thresholds are research gates, not promises that every upstream maintainer will accept the design.

## What a PyTorch pull request would likely need

A PyTorch-level contribution cannot be only the EML formula. The reusable contribution is one of:

- a compiler pattern for homogeneous expression-tree levelization;
- a general custom pullback/rematerialization primitive;
- a scheduling optimization that batches isomorphic nodes across a graph level;
- a public extension mechanism that makes such pull-throughs easy to register.

An upstream-quality proposal should include:

- a problem statement independent of EML branding;
- generality beyond one operator or a compelling high-value workload;
- robust FX/AOT/Inductor integration;
- meta/fake, autograd, functionalization, `vmap`, JVP, export, dynamic-shape, and distributed tests as applicable;
- CPU and GPU benchmarks against current PyTorch main;
- compile-time and binary-size impact;
- fallback semantics;
- documentation and maintenance ownership.

## Recommended conclusion today

Use CPU evidence to establish and refine the idea now. Treat GPU work as the next experimental stage, not as a prerequisite for believing the mathematics or CPU mechanism. But do not market the project as a PyTorch SOTA backend until direct accelerator measurements beat the strongest compiled baseline on realistic workloads.
