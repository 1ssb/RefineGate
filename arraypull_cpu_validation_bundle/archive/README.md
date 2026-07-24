# Archived validation artifacts

This directory preserves non-canonical material for auditability. Nothing here is used by the canonical runner or claim ledger.

- `precanonical_harness/` contains an earlier, parallel runner/report prototype and its smoke output. It used a different result schema and is retained only to document development history.
- `development_runs/` contains early runs of the canonical harness. One caught a malformed depth-one negative-control generator; another was a partial matrix during the correction. The corrected smoke and standard campaigns remain under `results/`.

The only supported execution entry point is:

```bash
python run_validation.py --profile smoke
```

or the wrapper:

```bash
./scripts/run_cpu_validation.sh smoke
```
