# CurvSift artifact policy

Git contains source code, dependency declarations, configurations, tests, and
human-readable conclusions. It does not contain generated evidence or release
bundles.

The following paths are local outputs and are ignored:

- `arraypull_cpu_validation_bundle/results/`
- `arraypull_cpu_validation_bundle/gpu/results/`
- `arraypull_cpu_validation_bundle/reference_results/`
- `arraypull_cpu_validation_bundle/archive/`
- rendered paper outputs and profiler databases
- `MANIFEST.sha256`, `dist/`, and root release archives

Small deterministic test fixtures may be committed under a test `fixtures/`
directory. Raw runs, score arrays, traces, environment exports, JUnit XML,
plots, PDFs, and ZIP files must be published separately.

## Reproducing and packaging

From `arraypull_cpu_validation_bundle/`:

```bash
python -m pytest gpu/tests -q
./scripts/run_cpu_validation.sh smoke
python scripts/make_manifest.py
python scripts/verify_bundle.py
python scripts/package_bundle.py --output ../dist/validation-bundle.zip
```

Evidence-dependent paper commands require either freshly generated runs or an
external artifact restored at the paths declared in
`gpu/benchmarks/config/paper_evidence.yaml`.

The pre-cleanup v0.3.0 evidence bundle is preserved outside this working
repository under its historical ArrayPull filename,
`ArrayPull_EML_CPU_Validation_Bundle_v0.3.0.zip`, with SHA-256:

```text
b88fe29c572a13001617948550e25b5f6bf1ff12a6d9687aae8249c39138b553
```

Before sharing that artifact, upload it to a release or research-data archive
and add its immutable URL beside the checksum.
