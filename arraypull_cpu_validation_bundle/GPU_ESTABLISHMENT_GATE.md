# GPU Establishment Gate for ArrayPull

## Decision

GPU testing is **not required** to establish:

- the EML derivative and pullback formulas;
- correctness of reverse mode, forward mode, VJPs, JVPs, broadcasting, and higher-order derivatives;
- conservative FX-pattern recognition and fallback behavior;
- graph/tape/saved-tensor reductions;
- CPU performance gains;
- exact-gradient benefits in CPU numerical optimization;
- a paper explicitly scoped to CPU automatic differentiation and compiler structure.

GPU testing **is required** before claiming:

- state-of-the-art accelerator performance;
- a general PyTorch performance improvement for modern scientific or ML workloads;
- fewer CUDA kernels, higher occupancy, lower HBM traffic, or improved mixed-precision behavior;
- CUDA Graph, distributed, multi-GPU, or production accelerator readiness;
- that an upstream PyTorch change should affect CUDA/Inductor behavior by default.

The reason is architectural, not ceremonial. A CPU speedup may come from avoiding Python and dispatcher overhead. A GPU program may instead be dominated by kernel launch count, fusion boundaries, memory traffic, register pressure, synchronization, and compiler-generated code. A levelwise transformation that is excellent on CPU can be neutral or slower on GPU unless it lowers to an appropriate Triton/CUDA kernel.

## Minimum GPU campaign

### 1. Hardware coverage

Use at least two accelerator systems when making broad claims:

- one commonly deployed datacenter or workstation NVIDIA architecture;
- one materially different architecture or memory/compute balance.

Record GPU model, memory capacity, driver, CUDA runtime, PyTorch version, Triton version, clocks/power mode when accessible, and whether the device is shared.

A single GPU can support a preliminary result, but the paper and claim ledger must say so.

### 2. Baselines

Every workload must include:

1. eager PyTorch;
2. standard `torch.compile(..., backend="inductor")`;
3. hand-written levelwise PyTorch;
4. ArrayPull rewrite with its proposed lowering;
5. hand-fused Triton or CUDA reference where feasible.

Do not compare only against eager execution. Report compile latency separately from steady-state latency and show the invocation count needed to amortize compilation.

### 3. Workloads

Use both mechanism-isolating and real workloads.

**Synthetic:** balanced EML and non-EML homogeneous trees, depths spanning the crossover, multiple batches, and deliberately unsupported controls.

**Real scientific candidates:**

- generated symbolic-expression evaluation;
- PDE or physics residual trees;
- repeated log/exp likelihood terms;
- differentiable nonlinear least squares;
- probabilistic programs with repeated transform structure;
- expression kernels emitted by a symbolic compiler.

At least two real workloads must show end-to-end gains before describing the technique as broadly useful.

### 4. Shapes and dtypes

Test:

- small, medium, and large leaf counts;
- scalar/small batches where launch overhead matters;
- large batches where bandwidth and compute dominate;
- FP32 and FP64;
- FP16/BF16 where mathematically valid, with explicit stability checks;
- static and dynamic shapes;
- non-contiguous inputs and relevant broadcasting patterns.

### 5. Correctness gates

For every configuration:

- forward values agree with the reference within dtype-appropriate tolerance;
- first derivatives agree;
- second derivatives pass selected checks where the public contract permits them;
- no NaNs/Infs are introduced relative to the reference;
- fallback graphs remain semantically unchanged;
- AMP/autocast behavior is specified and tested;
- deterministic modes are respected when requested.

Any correctness failure blocks performance claims for that configuration.

### 6. Performance and memory metrics

Report paired samples and confidence intervals for:

- forward latency;
- forward-plus-backward latency;
- compile time and first-run time;
- peak allocated and reserved device memory;
- saved-tensor bytes;
- kernel launches;
- achieved memory bandwidth or a defensible proxy;
- graph breaks and recompilations;
- end-to-end solver or application time.

Warm up compilation and kernels. Synchronize around measurements. Randomize benchmark order. Avoid using the minimum of many samples as the headline.

### 7. Accelerator acceptance thresholds

A strong GPU result should satisfy all of the following:

- 100% correctness on the declared GPU matrix;
- no unexplained regression greater than 10% on supported small cases;
- at least **1.20× geometric-mean forward-plus-backward speedup over standard Inductor**, or at least **20% peak-memory reduction**, across two real workloads;
- a clearly positive crossover region on the synthetic grid;
- compile amortization documented for realistic invocation counts;
- at least one device-independent explanation supported by profiler evidence;
- unsupported graphs demonstrably fall back without semantic change.

These are research gates, not guarantees that an upstream project will accept a patch.

## PyTorch upstream readiness

A PyTorch-level proposal can begin as a CPU-only RFC or prototype when its scope is explicitly CPU/compiler-structural. A broadly marketed “PyTorch performance update” should not be considered established until the GPU campaign is complete, because the majority of performance-sensitive PyTorch adoption depends on accelerators.

Before an upstream PR, additionally require:

- a generic IR-level formulation rather than a hard-coded EML tree alone;
- clear ownership and maintenance boundaries;
- dynamic-shape, aliasing, mutation, fake-tensor, export, and AOTAutograd tests;
- CPU and CUDA CI where applicable;
- evidence that the optimization complements rather than duplicates Inductor passes;
- real-world benchmarks accepted by maintainers as representative.

## Permitted conclusion before GPU testing

> ArrayPull is established as a correct and conservative CPU proof of a levelwise pullback transformation for matched repeated expression trees, with measured CPU gains on the reported configurations. Accelerator performance remains an open empirical gate.
