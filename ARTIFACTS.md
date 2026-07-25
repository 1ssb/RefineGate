# RefineGate artifact policy

Git contains source, frozen protocols, tests, and human-readable status. It
does not contain candidate trajectories, oracle fits, curvature observations,
replay outputs, plots, profiler data, rendered papers, or release bundles.

Active generated outputs belong beneath ignored `results/` paths:

- raw PySR/SymbolicRegression candidate event streams;
- normalized `trajectory.jsonl` and capture manifests;
- oracle fit records and fitter logs;
- curvature probe observations;
- policy replay and analysis JSON;
- tables, arrays, figures, and timing traces.

Publish result-bearing data in an immutable release or research-data store and
record checksums in a future evidence index. A result is auditable only when
the capture, oracle, probe, configuration, and replay hashes are all retained.

The historical ArrayPull/CurvSift restore locations under
`arraypull_cpu_validation_bundle/results/` and `gpu/results/` remain ignored.
Its pre-cleanup v0.3.0 bundle checksum is preserved for archive identification:

```text
b88fe29c572a13001617948550e25b5f6bf1ff12a6d9687aae8249c39138b553
```

Do not commit that ZIP or restore its generated contents into Git.

The extracted RefineReplay package and its release assets live only in the
separate [RefineReplay repository](https://github.com/1ssb/RefineReplay).
Wheels, source distributions, manifests, and build directories from that
project must not be copied or committed here.
