# RefineGate (research archive)

> [!IMPORTANT]
> RefineGate protocol v1 is permanently closed with `STOP_OFFLINE` after
> `STOP_PROTOCOL_HOST_MISMATCH`. Its final result-bearing state is preserved at
> [`refinegate-protocol-v1-stop`](https://github.com/1ssb/RefineGate/tree/refinegate-protocol-v1-stop).
> The reusable host-independent core now continues separately as
> [RefineReplay](https://github.com/1ssb/RefineReplay), whose private alpha is
> [`v0.1.0a1`](https://github.com/1ssb/RefineReplay/releases/tag/v0.1.0a1).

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

RefineGate v1 is closed with `STOP_OFFLINE`. The mandatory native-selection
qualification found `STOP_PROTOCOL_HOST_MISMATCH` before event-sink
instrumentation or result-bearing execution.

PySR 1.5.10's native 15-member parent tournaments are large enough for the
frozen budget, but independently resample an evolving 32-member population.
Under the frozen search configuration, one host iteration contains at least
90 tournament memberships but at most 44 distinct host candidate identities.
Identity reuse is therefore unavoidable, while generated children can enter
zero, one, or multiple later tournaments. Protocol v1 requires every generated
candidate exactly once and forbids assigning one candidate to multiple pools.
Synthetic occurrence IDs or combined tournaments would conceal the mismatch.

The repository retains the offline replay foundation:

- strict candidate-trajectory and passive-capture schemas;
- uniform, checksum-bound external oracle fitting;
- leakage-safe raw, boundary, curvature, and uncertainty features;
- seven predeclared allocation policies;
- hard per-selection-event fitting budgets;
- oracle top-k recall, false-discard, regret, structure, cost, and frontier
  metrics;
- a machine-recomputed 20% continuation gate;
- frozen `refinegate_v1` tasks, budgets, fitting policy, and metrics.

The generic record, JSONL, checksum, oracle-boundary, and hard-budget
primitives were extracted into RefineReplay without the RefineGate policy,
host integration, or any performance claim. No RefineReplay distribution is
built or released from this archive.

No result-bearing capture was authorized. Passivity runs, datasets, the
160-capture matrix, oracle fitting, FP64 probes, policy replay, and the
continuation gate were not run after the mandatory hard stop. The final and
qualification decisions are recorded in
[`REFINEGATE_FINAL_DECISION.json`](REFINEGATE_FINAL_DECISION.json) and
[`QUALIFICATION_DECISION.json`](QUALIFICATION_DECISION.json).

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

The frozen hard gate would have been evaluated at a 20% expensive-fit budget.
RefineGate had to achieve either Recall@10% of at least 95% or reduce false
discards by at least 50%, while using at least three times fewer expensive fits
than full refinement. Qualification failed first, so those performance metrics
remain unsupported and live PySR integration is not authorized.

Run the focused implementation checks with:

```bash
python -m pytest tests -q
ruff check refinegate experiments tests
```

## Scope boundary

This archived project will not build:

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
