# ArrayPull / EML — Self-Contained CPU Validation Pack

This bundle is an independent, adversarial validation campaign for the EML/Pullback automatic-differentiation engine, the experimental **ArrayPull** PyTorch rewrite, and the new explicit expression-program runtime.

The subject implementation is vendored under `subject/`; no repository checkout or network lookup is needed. The pack tests four distinct propositions rather than blending them into one headline:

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

Both prompts direct the agent to the single canonical runner, `run_validation.py`. Superseded development runners are retained only under `archive/` for auditability.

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

Canonical evidence is under `results/20260724T104825Z-standard/`; `results/LATEST` points there. Earlier development measurements are preserved under `archive/` and `reference_results/` but are never used as acceptance criteria.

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

The explicit MVP API is available as:

```python
import arraypull as ap

program = ap.compile_expression("balanced_eml:5", device="cuda")
value, grad = program.value_and_grad(leaves)

forest = ap.ExpressionForest.balanced_eml(programs=64, depth=5)
losses, gradients = forest.mse_and_grad(forest_leaves, target)
```

Roadmap and rationale are in [`EXPRESSION_PROGRAM_ROADMAP.md`](EXPRESSION_PROGRAM_ROADMAP.md).
Current GPU evidence and negative gate decisions are in [`gpu/GPU_REPORT.md`](gpu/GPU_REPORT.md).

## One-line research path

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
| `scripts/audit_results.py` | Independently recomputes headline claim counts from raw JSON. |
| `scripts/export_result_tables.py` | Exports compact CSV evidence tables. |
| `schemas/` | Lightweight JSON Schemas for results and claim ledgers. |
| `CLAUDE_VALIDATION_PROMPT.md` | Drop-in manager prompt for Claude or another coding/research agent. |
| `EXPERIMENT_PROTOCOL.md` | Full experimental design and interpretation rules. |
| `GPU_ESTABLISHMENT_GATE.md` | Required accelerator validation before GPU/SOTA claims. |
