# Reproducibility handoff

This repository is the permanent RefineGate research archive. The v1 protocol
is closed with `STOP_OFFLINE`; it must not be resumed by changing thresholds,
pool identity rules, or host semantics.

## Exact history

- Archive repository: https://github.com/1ssb/RefineGate
- Frozen protocol tag: `refinegate-protocol-v1-stop`
- Frozen protocol commit: `e9a78c548dca35f13798056bfd5336b5ed40c613`
- Current archive main: see `git rev-parse origin/main`
- Reusable host-independent package: https://github.com/1ssb/RefineReplay
- RefineReplay release: https://github.com/1ssb/RefineReplay/releases/tag/v0.1.0a1

The frozen tag is immutable on GitHub. The archive main branch contains the
same frozen evidence plus this handoff and the final archive links. No history
was rewritten and no local-only branch is required.

## Clean-machine verification

```bash
git clone https://github.com/1ssb/RefineGate.git
cd RefineGate
git fetch --tags --force
git checkout refinegate-protocol-v1-stop
python -m pytest tests -q
ruff check refinegate experiments tests
python -m compileall -q refinegate experiments tests
python experiments/verify_refinegate_v1.py \
  --study-directory results/refinegate/v1 \
  --decision REFINEGATE_FINAL_DECISION.json
sha256sum -c results/refinegate/v1/SHA256SUMS
```

The verification command checks the frozen decision, qualification records,
environment record, preflight records, configuration hashes, and the strict
`STOP_PROTOCOL_HOST_MISMATCH` proof. It does not claim a successful transfer
study: no result-bearing capture, oracle, probe, replay, or performance gate
was authorized.

## Re-running the stop audit

Use a disposable worktree so the archived evidence remains byte-for-byte
unchanged:

```bash
git worktree add --detach /tmp/refinegate-v1-rerun refinegate-protocol-v1-stop
cd /tmp/refinegate-v1-rerun
conda env create -f environments/refinegate-v1.yml
conda run -n refinegate-v1 bash experiments/run_refinegate_v1.sh --resume
conda run -n refinegate-v1 python experiments/verify_refinegate_v1.py \
  --study-directory results/refinegate/v1 \
  --decision REFINEGATE_FINAL_DECISION.json
```

The pinned backend is prepared outside the source tree by
`scripts/prepare_symbolicregression_backend.sh`; `.external/` remains ignored.
The recorded host used PySR 1.5.10 with SymbolicRegression.jl 1.11.3 at
`c3a974d8dfebf3ead2413fc670d9b86ef4a1c414`, as recorded in the frozen
environment and qualification evidence.

## What is intentionally published

The archive now tracks the small, frozen v1 evidence records under
`results/refinegate/v1/`. They are the checksum-bound decision and audit
records required to reproduce and inspect the stop. Raw event streams,
datasets, `.external/`, logs, profiler outputs, plots, arrays, build outputs,
and old ArrayPull/GPU results remain ignored and are not part of the method
or the release.

The extracted reusable core is maintained and released separately as
RefineReplay. Its current state and gated next directions are documented in
`STATUS_AND_DIRECTIONS.md` in that repository.
