# CurvSift

CurvSift is a research prototype for curvature-aware ranking of symbolic
programs. It uses a Gauss–Newton lookahead step to estimate each candidate's
post-refinement potential before structural selection.

The low-level fused implementation remains **ArrayPull**: it constructs loss,
`J^T r`, and `J^T J` for populations of expression programs without
materializing population Jacobians.

## Naming

- **CurvSift** is the project and repository.
- **Gauss–Newton lookahead ranking** is the scientific method.
- **ArrayPull** is the fused backend, Python package, and experimental
  implementation name retained by code, benchmarks, and historical evidence.

The maintained project root is
[`arraypull_cpu_validation_bundle/`](arraypull_cpu_validation_bundle/).
The historical directory name is a reproducibility interface and remains
stable. Git carries source, configurations, tests, and human-readable reports
only. Generated runs, profiler captures, rendered papers, manifests, and
release archives are deliberately excluded.

Start with:

- [`CURRENT_STATE_AND_FUTURE_WORK.md`](arraypull_cpu_validation_bundle/CURRENT_STATE_AND_FUTURE_WORK.md)
- [`NUMERICAL_CONTAINMENT_DECISION.json`](arraypull_cpu_validation_bundle/NUMERICAL_CONTAINMENT_DECISION.json)
- [`LITERAL_TIMING_DECISION.json`](arraypull_cpu_validation_bundle/LITERAL_TIMING_DECISION.json)
- [`TRANSFER_DECISION.json`](arraypull_cpu_validation_bundle/TRANSFER_DECISION.json)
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

On a compatible CUDA system, reproduce the current Phase-1 containment
decision with `python benchmarks/numerical_containment.py`.

New results are written to ignored directories. Publish immutable evidence as
a release or research-data deposit and record its checksum; do not commit it
to the source repository.
