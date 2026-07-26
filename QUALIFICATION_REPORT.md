# RefineGate v1 qualification report

## Decision

`STOP_PROTOCOL_HOST_MISMATCH`

Qualification did not proceed to paired sink-on/sink-off execution. The
mandatory host-selection semantics audit failed first.

## Native-host evidence

PySR 1.5.10 uses SymbolicRegression.jl
1.11.3 at commit `c3a974d8dfebf3ead2413fc670d9b86ef4a1c414`. Its native
parent decision samples 15 members without replacement inside
one tournament. With the frozen population size 32 and two evolution cycles,
the host makes at least 6 tournaments
per iteration and observes 90 memberships.

Even the identity-maximizing crossover branch can expose at most
44 distinct host candidate
identities during that iteration. Therefore at least one identity must occur
in multiple native decisions. Generated children replace the oldest population
member directly and may be selected by zero, one, or multiple later
tournaments; the host provides no exact-one pool assignment.

Renaming repeated observations with selection-event-prefixed IDs would conceal
the host identity reuse. Combining tournaments or grouping a generation would
manufacture a RefineGate pool. Protocol v1 forbids all three.

## Qualification stages

- Native selection semantics: failed.
- Passive sink comparison: not run (0/8 paired runs).
- Expression reconstruction: not run (0 candidates).
- Result-bearing capture: not authorized.

The hard-stop mapping is `STOP_OFFLINE`.
