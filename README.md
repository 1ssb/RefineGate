# RefineGate

> **Fit only when the ranking could change.**

RefineGate studies budgeted high-fidelity evaluation for symbolic regression.
It allocates expensive parameter fitting only to candidates whose structural
selection decision remains uncertain after cheap scoring and, where useful, a
single curvature probe.

The research question is not whether another optimizer fits every candidate
better. It is:

> Given a fixed fitting budget, which candidates require expensive refinement
> to preserve the structures that full high-quality fitting would select?

This allocation problem is complementary to strong inner-loop evaluators such
as [SAGE-Fit](https://arxiv.org/html/2605.23272v2). SAGE-Fit improves the fit
assigned to a candidate; RefineGate decides which candidates should receive
such a high-fidelity fit.

## Current state

The repository contains the first offline replay foundation:

- strict candidate-trajectory and passive-capture schemas;
- uniform, checksum-bound external oracle fitting;
- leakage-safe raw, boundary, curvature, and uncertainty features;
- seven predeclared allocation policies;
- hard per-selection-event fitting budgets;
- oracle top-k recall, false-discard, regret, structure, cost, and frontier
  metrics;
- a machine-recomputed 20% continuation gate;
- frozen `refinegate_v1` tasks, budgets, fitting policy, and metrics.

No result-bearing RefineGate experiment has run yet. A complete passive
all-generated PySR/SymbolicRegression event capture and one declared strong
oracle provider are still required. Hall-of-fame and population snapshots are
accepted only as qualification inputs and cannot clear the gate.

## Offline workflow

Normalize a complete external candidate event stream:

```bash
python experiments/collect_pysr_trajectories.py \
  --events results/refinegate/raw/events.jsonl \
  --output-directory results/refinegate/capture \
  --capture-id TASK-SEED \
  --task-id TASK \
  --run-id RUN \
  --seed 1729 \
  --capture-mode all_generated \
  --source-kind symbolic_regression_event_sink
```

Apply the same external high-budget fitter to every candidate:

```bash
python experiments/build_refinement_oracle.py \
  --trajectory results/refinegate/capture/trajectory.jsonl \
  --capture-manifest results/refinegate/capture/capture_manifest.json \
  --provider package.module:function \
  --fitter-id declared-strong-fitter-v1 \
  --fitter-config configs/provider.yaml \
  --output results/refinegate/oracle.jsonl
```

Once FP64 curvature observations exist for the same candidates, run and
analyze the frozen policy matrix:

```bash
python experiments/replay_budget_policies.py \
  --trajectory results/refinegate/capture/trajectory.jsonl \
  --capture-manifest results/refinegate/capture/capture_manifest.json \
  --oracle results/refinegate/oracle.jsonl \
  --probes results/refinegate/probes.jsonl \
  --output results/refinegate/replay.json

python experiments/analyze_selection_budget.py \
  --replay results/refinegate/replay.json \
  --output results/refinegate/analysis.json
```

The hard gate is evaluated at a 20% expensive-fit budget. RefineGate must
achieve either Recall@10% of at least 95% or reduce false discards by at least
50%, while using at least three times fewer expensive fits than full
refinement. Failure stops the project before live PySR integration.

Run the focused implementation checks with:

```bash
python -m pytest tests -q
ruff check refinegate experiments tests
```

## Scope boundary

The active project will not build:

- a live PySR modification before offline replay passes;
- GPU or Triton code;
- a custom compiler/backend;
- another parameter optimizer;
- a paper before the selection-budget result exists.

CurvSift survives only as the optional one-step FP64 curvature probe.
ArrayPull is frozen historical work and is absent from the active method and
experiments.

The preserved source and reports are in
[`arraypull_cpu_validation_bundle/`](arraypull_cpu_validation_bundle/); start
with its [`ARCHIVED.md`](arraypull_cpu_validation_bundle/ARCHIVED.md). Generated
RefineGate trajectories, oracle fits, probes, replays, and analyses belong
under ignored `results/` paths or in an immutable external artifact store.
