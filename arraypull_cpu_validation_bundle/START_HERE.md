# CurvSift — archived reproducible validation handoff

> **Archived 2026-07-26.** The active project is RefineGate at repository
> root. This handoff remains available only for historical reproduction and
> claim auditing.

This directory contains the source, configurations, and reports for the
original CPU campaign and the later GPU ranking and controlled live-search
continuation. Raw measurements are external artifacts: reproduce them or
restore an immutable evidence release before auditing artifact-level claims.

For the current research result and its limitations, begin with:

- `CURRENT_STATE_AND_FUTURE_WORK.md`
- `RESUMPTION_POINT.md`
- `NUMERICAL_CONTAINMENT_DECISION.json`
- `LITERAL_TIMING_DECISION.json`
- `TRANSFER_DECISION.json`
- `LIVE_SEARCH_REPORT.md`
- `RANKING_FIDELITY_REPORT.md`
- `PAPER_READINESS_REPORT.md`
- `gpu/results/paper/central_results.json` after restoring or regenerating
  evidence

## For Claude, GPT, Gemini, or a multi-agent coding system

Use one of these as the manager/system prompt:

1. `CLAUDE_MANAGER_PROMPT.md` — exhaustive audit, role decomposition, acceptance gates, and final-report schema.
2. `CLAUDE_VALIDATION_PROMPT.md` — smaller-context alternative using the same runner and evidence rules.

Then execute, in order:

```bash
python scripts/preflight.py
./scripts/run_cpu_validation.sh smoke
./scripts/run_cpu_validation.sh standard
python scripts/audit_results.py results/$(cat results/LATEST)/results.json
python scripts/export_result_tables.py results/$(cat results/LATEST)/results.json
python scripts/make_manifest.py
python scripts/verify_bundle.py
```

Run `full` only for a publication-grade external replication or after diagnosing the standard matrix. Run `soak` only for rare-failure and stability investigations.

## GPU evidence audit

The canonical GPU environment is `arraypull-paper-repro`. With that
environment active and user-site packages disabled, validate the environment
and deterministic suite before rebuilding the paper evidence:

```bash
export PYTHONNOUSERSITE=1
python gpu/scripts/validate_paper_environment.py
python -m pytest gpu/tests -q
python benchmarks/numerical_containment.py
python gpu/scripts/build_paper_evidence.py
python gpu/scripts/checksum_paper_artifacts.py
```

When restored, the canonical live-search raw data, paired analysis, decision,
resolved configuration, and 240 per-arm traces occupy
`gpu/results/live_search/20260725T121819Z-live_search/`. The two-second
comparison is a predeclared decision-path accounted search clock. Target
lineage and exact-recovery audits are post hoc and excluded from that clock;
it is not literal end-to-end worker wall time.

## Frozen subject versus validation layer

- `subject/` is the implementation under test.
- `validation/` is an independent harness.
- `configs/` fixes the factor grids.
- `results/` and `gpu/results/` are ignored local artifact directories.

Patches to `subject/` require preserving the unmodified failure and a paired before/after campaign. Test-only corrections belong in `validation/` and must also preserve the original failure.

## Current boundary

The CPU campaign establishes correctness and CPU gains only within its tested
scope. The GPU continuation establishes a fixed-bank ranking result and a
bounded controlled-host live-search result on one RTX 4090. It does not
establish a cold-start systems win, superiority to a mature symbolic-regression
baseline, unconditional FP32 correctness, cross-architecture replication,
multi-GPU scaling, broad PyTorch SOTA, or ICLR readiness. Read
`GPU_ESTABLISHMENT_PLAN.md`, `GPU_ESTABLISHMENT_GATE.md`, and the current paper
reports before making accelerator or scientific-discovery claims.
