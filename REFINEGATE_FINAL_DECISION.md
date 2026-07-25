# RefineGate v1 final decision

## Decision

`STOP_OFFLINE`

The mandatory qualification stopped at
`STOP_PROTOCOL_HOST_MISMATCH`. Live integration is not authorized.

## Final report

| Item | Result |
|---|---|
| Repository input commit | `7acc23d90f8efc1ec325324621dc1998bb86588f` |
| Environment | Python 3.11.15; PySR 1.5.10; SymbolicRegression.jl 1.11.3 at `c3a974d8dfebf3ead2413fc670d9b86ef4a1c414`; Julia 1.12.6; NumPy 2.2.6; SciPy 1.15.3; SymPy 1.14.0; JAX/jaxlib 0.6.2; PyYAML 6.0.3; pytest 9.1.1; ruff 0.11.8; CPU-only deterministic thread settings |
| Files added | Environment pin, backend preparation and environment scripts, host-semantics auditor, stop-aware runner/verifier, qualification test, qualification decisions, final decisions |
| Files modified | `.gitignore`, `README.md` |
| Qualification | Failed before instrumentation: `STOP_PROTOCOL_HOST_MISMATCH` |
| Passivity proof | Not claimed; 0/8 paired runs because selection semantics failed first |
| Native-pool proof | Native parent tournament size 15; at least 6 tournaments and 90 memberships per iteration; at most 44 distinct host identities; duplicate identity assignment is guaranteed |
| Tasks / seeds / captures | 16 frozen tasks; 10 frozen seeds; 0/160 captures |
| Candidates / result-bearing pools | 0 / 0 |
| Pool-size distribution | No result-bearing pools; audited native tournament size is exactly 15 |
| Oracle | Predeclared SciPy multistart TRF was not run; coverage 0.0; no failures hidden |
| Probe | Predeclared FP64 JAX CurvSift probe was not run; coverage 0.0 |
| Policy-by-budget matrix | Not run at 0.05, 0.10, 0.20, or 0.40 |
| Primary 20% result | Not available |
| Recall@10% / CI | Not available / not available |
| False-discard reduction / CI | Not available / not available |
| Full-refinement work reduction | Not available |
| Selective-evaluation wall time | Not available |
| Family-level regressions | Not evaluated |
| Negative controls | Not run after the mandatory hard stop |
| Exact gate recomputation | Qualification failure maps directly to `STOP_OFFLINE`; the performance gate was not computed |
| Integrity | Frozen configuration hashes preserved; performed-stage artifacts are checksummed and independently verified |

## Host-semantics proof

SymbolicRegression samples 15 members without replacement *inside* each parent
tournament. It starts a fresh sample for each host decision. With population
size 32, `ceil(32 / 15) = 3` tournaments occur in each evolution cycle. The
frozen two cycles therefore create at least six tournaments and 90 membership
observations per iteration.

Even if every step takes the identity-maximizing crossover branch, at most two
new children are created per step. At most `32 + 2 * 6 = 44` distinct host
candidate identities can occur during the iteration. Ninety memberships over
at most 44 identities guarantees that a host candidate belongs to multiple
native decisions. Conversely, a generated child replaces the oldest member
directly and can enter zero, one, or multiple later tournaments.

Creating selection-event-prefixed occurrence identities would conceal repeat
host identities. Combining tournaments or grouping by generation would create
an artificial pool. The frozen protocol forbids those workarounds.

## Claims

Supported:

- the pinned host provides genuine 15-member parent tournaments;
- those tournaments are incompatible with protocol v1's exact-once generated
  candidate assignment;
- no result-bearing capture, offline allocation claim, or live integration is
  authorized.

Unsupported:

- Recall@10%, false-discard reduction, work reduction, wall time, subgroup
  effects, or superiority over a baseline;
- any claim that a passive all-generated sink was qualified;
- any claim supporting live RefineGate integration.

## Evidence and reproduction

- Qualification decision: `QUALIFICATION_DECISION.json`
- Qualification report: `QUALIFICATION_REPORT.md`
- Final machine decision: `REFINEGATE_FINAL_DECISION.json`
- Environment record:
  `results/refinegate/v1/environment/environment.json`
- Selection-semantics evidence:
  `results/refinegate/v1/qualification/selection_semantics.json`
- Study stop manifest: `results/refinegate/v1/STUDY_MANIFEST.json`
- Checksums: `results/refinegate/v1/SHA256SUMS`

Reproduce from the repository root:

```bash
conda env create -f environments/refinegate-v1.yml
conda run -n refinegate-v1 bash experiments/run_refinegate_v1.sh --resume
```

Generated artifacts, `.external/`, raw events, datasets, oracle outputs,
probes, and logs remain ignored. The delivery commit and push status are
reported by Git after this decision record is committed.

RefineGate failed its frozen offline allocation gate. Live integration is not
authorized, and protocol-v1 development is closed.
