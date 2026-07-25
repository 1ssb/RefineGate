# CurvSift security policy

Security fixes are maintained on the default branch. Please report a suspected
vulnerability through a private GitHub security advisory rather than a public
issue.

## Dependency policy

- Track declared project dependencies, not ambient `pip freeze` snapshots.
- Keep generated environments and run-local dependency exports out of Git.
- Run the dependency-audit workflow on every dependency change and weekly.
- Treat CUDA, PyTorch, Triton, and driver upgrades as one tested platform
  migration.

The validated CUDA 12.8 environment currently retains PyTorch
`2.11.0+cu128`. GHSA-rrmf-rvhw-rf47 is a low-severity issue in
`torch.jit.script`; this repository does not call `torch.jit` or
`torch.jit.script`. The upstream fix is PyTorch 2.13.0, which also moves the
supported binary stack to CUDA 13 and Triton 3.7.1. Until that platform
migration is tested on a compatible driver, the vulnerable API is outside the
supported execution surface and must not be introduced.

PyTorch 2.11 also constrains Setuptools to `<82`, while
PYSEC-2026-3447 is fixed in Setuptools 83. The environment therefore uses the
newest compatible Setuptools 81 for packaging only; it is not exposed as an
application service. Both exceptions must be retired together when the
PyTorch/CUDA platform is upgraded.
