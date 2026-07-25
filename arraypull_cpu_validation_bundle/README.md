# CurvSift / ArrayPull — Archived Source and Validation Repository

> **Archived 2026-07-26.** This directory is preserved for reproducibility.
> Active work has moved to repository-level RefineGate. See
> [`ARCHIVED.md`](ARCHIVED.md); do not extend the compiler, GPU, or systems
> tracks.

This repository contains the implementation, validation harness, experiment
configurations, and evidence-backed reports for **CurvSift**, a Gauss–Newton
lookahead-ranking research project. Its evaluated implementations include the
EML/Pullback automatic-differentiation engine, the experimental **ArrayPull**
PyTorch rewrite and fused expression-program backend, and the explicit
expression-program runtime.

Generated evidence is intentionally not tracked. Runs are written beneath
ignored `results/` and `gpu/results/` directories; immutable archives belong in
a GitHub Release or research-data store. See the repository-level
[`ARTIFACTS.md`](../ARTIFACTS.md) before packaging or publishing a result.

The subject implementation is vendored under `subject/`. The harness tests
distinct propositions rather than blending them into one headline:

1. **AD correctness:** values, reverse-mode gradients, forward-mode tangents, VJP/JVP adjoint identities, broadcasting, higher-order derivatives, deep tapes, and rematerialization.
2. **Numerical-optimization utility:** exact-gradient SciPy integration, matrix-free Gauss–Newton products, reusable pullbacks, and evaluation-count reductions.
3. **CPU implementation gains:** paired, order-randomized timings with medians, dispersion, and bootstrap intervals.
4. **One-line PyTorch integration:** a conservative `torch.compile(..., backend=ArrayPullBackend())` matcher that rewrites only exact balanced homogeneous EML trees and transparently rejects everything else.
5. **Expression-program direction:** a direct `ExpressionProgram` / `ExpressionForest` runtime that preserves expression topology before PyTorch expands it into many scalar operators.

The pack does **not** treat a win over eager PyTorch as a win over TorchInductor. It includes a focused Inductor crossover, compile latency, negative controls, and a machine-readable claim ledger.

## Run

From this directory:

```bash
./scripts/run_cpu_validation.sh smoke
./scripts/run_cpu_validation.sh standard
./scripts/run_cpu_validation.sh full
```

Equivalent direct command:

```bash
python run_validation.py --profile smoke
```

Results are written to a timestamped directory under `results/`:

- `results.json` — complete machine-readable evidence;
- `claims.json` — allowed, preliminary, and prohibited empirical claims;
- `report.md` — concise human-readable verdict.

`results/LATEST` points to the most recent completed run.


## External-agent entry points

- `CLAUDE_MANAGER_PROMPT.md` is the exhaustive manager prompt for Claude, GPT, Gemini, or a multi-agent coding system.
- `CLAUDE_VALIDATION_PROMPT.md` is a shorter prompt for smaller context windows.
- `CPU_VALIDATION_PROTOCOL.md` and `EXPERIMENT_PROTOCOL.md` separate hypotheses, baselines, falsifiers, timing policy, and claim language from the executable code.
- `GPU_ESTABLISHMENT_PLAN.md` and `GPU_ESTABLISHMENT_GATE.md` define exactly when accelerator evidence becomes mandatory.

Both prompts direct the agent to the single canonical runner,
`run_validation.py`. Superseded development runners are preserved only in
external pre-cleanup artifacts.

## Profiles

| Profile | Purpose |
|---|---|
| `smoke` | Fast end-to-end integrity check, including shipped tests and adversarial controls. |
| `standard` | Paper-development CPU matrix with full legacy problem bank and focused Inductor comparisons. |
| `full` | Multi-seed, multi-size, multi-thread validation suitable for an external replication attempt. |
| `soak` | Large stress campaign for unattended CPU infrastructure; intentionally expensive. |

All profiles are declared in JSON under `configs/`. The runner records the complete configuration in every result artifact.

## Current local CPU result

The canonical **standard** rerun completed with **722/722 checks passing** in 150.0 seconds on one pinned CPU thread (AMD EPYC 9V74, Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, PyTorch 2.10.0+cpu). An earlier independent standard run also passed **722/722** in 160.3 seconds, and the clean smoke campaign passed **118/118**.

| Tested proposition | Standard-run result | Scope boundary |
|---|---:|---|
| Fused NumPy EML vs. decomposed tape | best median **2.82×**; all 16 rows had a 95% bootstrap lower bound above 1 | EML-specific CPU grid |
| Reusing one retained VJP vs. retracing | best median **2.43×**; 9/12 rows statistically separated | repeated-cotangent workloads |
| One-line ArrayPull backend vs. eager nodewise tree | best median **70.45×**; all 18 depth≥5 rows statistically separated | exact matched balanced homogeneous trees, not arbitrary models |
| Focused levelwise vs. nodewise TorchInductor | best steady-state ratio **1.11×**; 1/2 rows exceeded 1.05× | **preliminary**, too small to claim general Inductor superiority |
| Exact AD in SciPy L-BFGS-B | best median **5.37×**, with **65×** fewer objective evaluations | supplied optimization family |
| Correctness and safety | **722/722** | reported seeds, shapes, dtypes, transforms, and negative controls |

The 70.45× figure is intentionally reported with its denominator: it is a synthetic whole-tree rewrite against **eager nodewise PyTorch**, where thousands of Python/framework dispatches collapse into a levelwise tensor program. It is evidence for the mechanism, not framework-wide SOTA. The strongest compiler baseline remains preliminary.

The historical canonical standard evidence was generated at
`results/20260724T104825Z-standard/`. That path is an external-artifact restore
location, not committed source. The summarized measurements remain in this
report; regenerate or restore raw evidence before conducting an artifact audit.

## Does the idea need GPU testing?

**Not to establish the mathematics, AD semantics, graph transformation, CPU gains, or a CPU-scoped paper. Yes to establish accelerator SOTA, broad PyTorch performance, or a GPU-facing upstream claim.**

CPU testing can establish that the transformation is correct, conservative, reproducible, structurally reduces dispatch/tape work, and produces real CPU crossover points. It cannot establish CUDA kernel fusion, launch reduction, mixed-precision behavior, device memory savings, bandwidth/occupancy effects, CUDA Graph compatibility, or multi-GPU scaling.

The exact accelerator acceptance campaign is specified in [`GPU_ESTABLISHMENT_GATE.md`](GPU_ESTABLISHMENT_GATE.md).

## GPU product direction

The latest GPU redesign cycle showed that direct whole-tree Triton kernels can
beat TorchInductor on synthetic balanced EML trees, but the user-facing
`torch.compile(..., backend="arraypull")` path loses once custom-op and
AOTAutograd integration overhead is included. The project should therefore not
present ArrayPull as an invisible universal PyTorch backend.

The stronger product boundary is:

```text
ArrayPull: a compiler for differentiable expression programs.
```

The direct MVP APIs are available as:

```python
import arraypull as ap

program = ap.compile_expression("balanced_eml:5", device="cuda")
value, grad = program.value_and_grad(leaves)

forest = ap.ExpressionForest.from_eml(
    depth=5,
    leaf_types=leaf_types,
    leaf_indices=leaf_indices,
    parameters=initial_parameters,
)
losses, parameter_gradients = ap.score_and_grad(forest, X, y)
result = forest.fit(X, y, steps=100)

refiner = ap.ConstantRefiner(method="auto", max_steps=16)
refined = refiner.fit(expressions=forest, X=X, y=y)
```

The compact `ExpressionForest` path is now the primary GPU product direction:
it scores fixed-depth homogeneous EML expression populations from compact leaf
metadata and computes per-expression trainable-parameter gradients without
passing through FX, AOTAutograd, or the ArrayPull `torch.compile` backend.
It also exposes conservative interval-domain checks and runtime validity
diagnostics; invalid EML log domains receive `+inf` loss and zero parameter
gradients.
The first constant-refinement API is also available:
`ExpressionForest.normal_equations(...)` computes per-expression `0.5*MSE`,
`J^T r`, and `J^T J`, while `ConstantRefiner` runs batched
Levenberg-Marquardt for up to eight parameter slots with Adam fallback.
The older `ExpressionForest.balanced_eml(...).mse_and_grad(forest_leaves, y)`
path remains as a direct materialized-leaf compatibility path.

Roadmap and rationale are in [`EXPRESSION_PROGRAM_ROADMAP.md`](EXPRESSION_PROGRAM_ROADMAP.md).
The controlled constant-refinement milestone is in
[`CONSTANT_REFINEMENT_REPORT.md`](CONSTANT_REFINEMENT_REPORT.md).
Current GPU evidence and negative gate decisions are in [`gpu/GPU_REPORT.md`](gpu/GPU_REPORT.md).
The evidence-backed narrative and separation between ranking, systems, and
equation-recovery claims are in [`PAPER_STORY.md`](PAPER_STORY.md).

### Paper audit result

The canonical Python 3.11 / PyTorch 2.11 audit isolates a real but narrower
result: fused depth-1 EML normal equations are 1.874x-2.240x faster than
materialized analytical Jacobians and 3.120x-3.151x faster than a
`torch.func` provider under the same PyTorch LM core. However, matched JAX/XLA
LM is 15.6x-19.0x faster end to end at the same success rate because
it compiles the complete optimizer loop. ArrayPull is therefore not currently
the fastest tested constant refiner and is not ICLR ready.

The bounded heterogeneous continuation establishes a second, distinct result.
A fused mixed-postfix Triton interpreter now computes per-program loss,
`J^T r`, and `J^T J`, and one damped Gauss-Newton trial improves fixed-bank
top-decile recall by a paired median 0.1756 [0.1537, 0.2707] and Kendall tau by
0.3380 [0.3025, 0.4075] across 100 configured candidate banks.

The systems conclusion remains conditional. ArrayPull is 6.985x faster than
matched padded XLA in warm one-step scoring, but fresh compilation takes
54.542 seconds versus 9.447 seconds for XLA. The median crossover is roughly
2,925 population evaluations, and ArrayPull wins zero of seven reuse rows
within the configured 512-evaluation search horizon.

The later controlled live-search study uses four constructed families, ten
paired seeds, and six arms. Raw and one Adam recover no exact equations.
Matched-algorithm/configuration XLA Gauss-Newton lookahead improves
candidate-budget recovery by 0.175 [0.075, 0.300]. Under the declared
exact-shape/dtype cache contract, ArrayPull recovery on the two-second
accounted decision-path host-search clock is 0.30 [0.175, 0.450], and broad
cached lookahead plus precompiled XLA elite fitting reaches 0.50
[0.350, 0.650].

This is a bounded cached-host result, not a cold systems win. The 54.612-second
live ArrayPull compile is measured once and counterfactually charged to each
warm trajectory, leaving the cold-charge row with zero accounted
decision-path recoveries; this is not a repeated-cold-launch distribution.
Cached and hybrid gains occur only on affine and quadratic; both are zero on
exponential and rational. The hybrid uses about six times as many full
refinements, and no mature symbolic-regression baseline or second GPU is
included. The project therefore remains not ICLR ready.

The accounted decision-path host-search clock excludes target-lineage and
exact-recovery audits. Cached ArrayPull preparation is excluded under its
declared contract. The eight-elite audit fitter is shared across arms, while
the 48-elite fitter is a hybrid-specific cached exclusion. Each generation executes three scorer timing
repeats, while the clock charges their median as one modeled invocation.
Actual workers are materially longer than two seconds for instrumentation and
audit reasons. Initial ArrayPull versus matched-algorithm/configuration XLA
calibration has top-decile overlap 1.0 but Kendall tau 0.9862 and maximum
finite relative score difference 0.9727, so the arms do not have matched
scores and the FP32 numerical boundary remains.

The randomized FP64 audit passes on every configured
FP32-reference-stable program but finds finite, ill-conditioned expressions
with unstable FP32 sufficient statistics. Unconditional mixed-expression
scientific correctness is therefore not claimed.

The current naming and research identity is:

```text
CurvSift: Gauss-Newton lookahead ranking for symbolic-program search.
ArrayPull: the fused sufficient-statistics backend used by the evaluated
GPU implementation.
```

The measured boundary, claim policy, and required next experiments are in:

- [`NUMERICAL_CONTAINMENT_DECISION.json`](NUMERICAL_CONTAINMENT_DECISION.json)
- [`LITERAL_TIMING_DECISION.json`](LITERAL_TIMING_DECISION.json)
- [`TRANSFER_DECISION.json`](TRANSFER_DECISION.json)
- [`CURRENT_STATE_AND_FUTURE_WORK.md`](CURRENT_STATE_AND_FUTURE_WORK.md)
- [`RESUMPTION_POINT.md`](RESUMPTION_POINT.md)
- [`RANKING_FIDELITY_REPORT.md`](RANKING_FIDELITY_REPORT.md)
- [`LIVE_SEARCH_REPORT.md`](LIVE_SEARCH_REPORT.md)
- [`PAPER_STORY.md`](PAPER_STORY.md)
- [`PAPER_READINESS_REPORT.md`](PAPER_READINESS_REPORT.md)
- [`PAPER_CLAIM_LEDGER.md`](PAPER_CLAIM_LEDGER.md)
- [`PAPER_EXPERIMENT_PROTOCOL.md`](PAPER_EXPERIMENT_PROTOCOL.md)
- [`gpu/results/paper/central_results.json`](gpu/results/paper/central_results.json)

## Legacy backend path

The following remains a compatibility and analysis path, not the current
research identity or performance product:

```python
backend = ArrayPullBackend()
compiled = torch.compile(function, backend=backend, fullgraph=True)
```

The current matcher accepts only a complete balanced tree whose internal node is exactly

```python
torch.exp(alpha * left) - torch.log(right)
```

with one common scalar `alpha` and consecutive leaves from one tensor. Anything outside that contract falls back to the original FX graph. This narrow scope is deliberate: it makes the performance mechanism falsifiable and the safety boundary auditable.

## Dependency surface

Required for the complete CPU campaign:

- Python 3.9 or newer;
- NumPy;
- SciPy for optimization comparisons;
- a CPU build of PyTorch with `torch.compile`, `torch.func`, and `torch.library.opcheck`;
- optional `psutil` for richer environment reporting.

The vendored subject itself retains its NumPy-only core. PyTorch and SciPy are validation extras, not mandatory runtime dependencies for that core.

## Map

| Path | Purpose |
|---|---|
| `subject/` | Frozen implementation under test, paper, shipped tests, and problem bank. |
| `validation/legacy_suite.py` | Replays every shipped test and benchmark. |
| `validation/numpy_suite.py` | Independent protocol, AD, checkpoint, deep-tape, fusion, and VJP experiments. |
| `validation/optimization_suite.py` | SciPy exact-gradient and matrix-free numerical-optimization validation. |
| `validation/arraypull_backend.py` | Strict balanced-tree matcher and rematerializing custom pullback. |
| `validation/torch_suite.py` | PyTorch contracts, transforms, matcher controls, timings, memory, and Inductor crossover. |
| `validation/stress_suite.py` | Random expression programs, randomized tree derivatives, matcher fuzzing, and deterministic replay. |
| `run_validation.py` | Orchestrator, claim ledger, report generator, and exit gate. |
| `START_HERE.md` | Minimal external-agent handoff and canonical execution sequence. |
| `CLAUDE_MANAGER_PROMPT.md` | Exhaustive external validation manager prompt. |
| `RESULTS_INDEX.md` | Included run inventory, scope, and evidence traceability. |
| `CURRENT_STATE_AND_FUTURE_WORK.md` | Evidence-backed project status, decision points, and phased research roadmap. |
| `LIVE_SEARCH_REPORT.md` | Controlled four-family exact-recovery result and cache/cold boundary. |
| `scripts/audit_results.py` | Independently recomputes headline claim counts from raw JSON. |
| `scripts/export_result_tables.py` | Exports compact CSV evidence tables. |
| `schemas/` | Lightweight JSON Schemas for results and claim ledgers. |
| `CLAUDE_VALIDATION_PROMPT.md` | Drop-in manager prompt for Claude or another coding/research agent. |
| `EXPERIMENT_PROTOCOL.md` | Full experimental design and interpretation rules. |
| `GPU_ESTABLISHMENT_GATE.md` | Required accelerator validation before GPU/SOTA claims. |
