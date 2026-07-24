# Start here — external CPU validation handoff

This directory is complete. Do not fetch a repository and do not trust the included historical measurements as an oracle.

## For Claude, GPT, Gemini, or a multi-agent coding system

Use one of these as the manager/system prompt:

1. `CLAUDE_MANAGER_PROMPT.md` — exhaustive audit, role decomposition, acceptance gates, and final-report schema.
2. `CLAUDE_VALIDATION_PROMPT.md` — smaller-context alternative using the same runner and evidence rules.

Then execute, in order. `MANIFEST.sha256` covers every immutable shipped file; `results/LATEST` is deliberately excluded because each new run updates that pointer.

```bash
python scripts/preflight.py
python scripts/verify_bundle.py
./scripts/run_cpu_validation.sh smoke
./scripts/run_cpu_validation.sh standard
python scripts/audit_results.py results/$(cat results/LATEST)/results.json
python scripts/export_result_tables.py results/$(cat results/LATEST)/results.json
```

Run `full` only for a publication-grade external replication or after diagnosing the standard matrix. Run `soak` only for rare-failure and stability investigations.

## Frozen subject versus validation layer

- `subject/` is the implementation under test.
- `validation/` is an independent harness.
- `configs/` fixes the factor grids.
- `reference_results/` contains old measurements and cannot satisfy an acceptance gate.
- `results/` contains included canonical evidence and any new runs.
- `archive/` contains superseded harness-development material and is never imported.

Patches to `subject/` require preserving the unmodified failure and a paired before/after campaign. Test-only corrections belong in `validation/` and must also preserve the original failure.

## Current boundary

The included CPU campaign establishes correctness and CPU gains only within its tested scope. It does not establish CUDA speed, memory behavior, mixed precision, multi-GPU scaling, or broad PyTorch SOTA. Read `GPU_ESTABLISHMENT_PLAN.md` and `GPU_ESTABLISHMENT_GATE.md` before making accelerator claims.
