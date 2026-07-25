# ArrayPull research prototype

This is the source repository for the ArrayPull expression-program and
Gauss–Newton lookahead research prototype. The evidence-backed identity is:

> A fused sufficient-statistics evaluator for budgeted symbolic-program
> ranking.

The maintained project root is
[`arraypull_cpu_validation_bundle/`](arraypull_cpu_validation_bundle/).
Despite the historical directory name, Git now carries source, configurations,
tests, and human-readable reports only. Generated runs, profiler captures,
rendered papers, manifests, and release archives are deliberately excluded.

Start with:

- [`CURRENT_STATE_AND_FUTURE_WORK.md`](arraypull_cpu_validation_bundle/CURRENT_STATE_AND_FUTURE_WORK.md)
- [`START_HERE.md`](arraypull_cpu_validation_bundle/START_HERE.md)
- [`ARTIFACTS.md`](ARTIFACTS.md)
- [`SECURITY.md`](SECURITY.md)

Quick CPU validation:

```bash
cd arraypull_cpu_validation_bundle
python scripts/preflight.py
python -m pytest gpu/tests -q
./scripts/run_cpu_validation.sh smoke
```

New results are written to ignored directories. Publish immutable evidence as
a release or research-data deposit and record its checksum; do not commit it
to the source repository.
