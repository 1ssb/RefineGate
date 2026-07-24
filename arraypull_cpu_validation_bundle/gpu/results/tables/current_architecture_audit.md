# Current Architecture Audit

Status: preliminary per-level implementation audited.

- Forward kernels per depth: `5` for depth 5.
- Backward kernels per depth: `5` backward kernels plus `5` recompute-forward kernels in default recompute mode.
- Intermediates are materialized to global memory after every level.
- Inductor does not trace through the current custom autograd Function body.
- Limitation assessment: mixed launch/global-memory overhead, with exp/log SFU work also present.
- Depth 2 can win by avoiding many tiny ATen launches; depth 5 loses because per-level fusion still leaves many launches and global boundaries.

## Profile Kernel Counts

```json
{
  "TritonEMLTree": {
    "count": 1,
    "cpu_time_total_us": 208.13599999999997,
    "cuda_time_total_us": 5.088000000000193
  },
  "TritonEMLTreeBackward": {
    "count": 1,
    "cpu_time_total_us": 302.4949999999999,
    "cuda_time_total_us": 11.265000000000327
  },
  "_eml_level_backward_kernel": {
    "count": 5,
    "cpu_time_total_us": 0.0,
    "cuda_time_total_us": 5.05600000000004
  },
  "_eml_level_forward_kernel": {
    "count": 10,
    "cpu_time_total_us": 0.0,
    "cuda_time_total_us": 10.049000000000433
  },
  "autograd::engine::evaluate_function: TritonEMLTreeBackward": {
    "count": 1,
    "cpu_time_total_us": 306.48800000000006,
    "cuda_time_total_us": 11.265000000000327
  }
}
```

## Reproduction Snapshot

```json
{
  "depth2_batch64": {
    "bootstrap_median_95pct": {
      "high": 1.0771513171167137,
      "low": 1.0458611820396775,
      "median": 1.0596869167661298,
      "resamples": 4000
    },
    "candidate": "arraypull_backend",
    "median_speedup_over_levelwise_inductor": 1.0738824379344782
  },
  "depth5_batch64": {
    "bootstrap_median_95pct": {
      "high": 0.8518322086562996,
      "low": 0.8206017896051819,
      "median": 0.8380688142101547,
      "resamples": 4000
    },
    "candidate": "arraypull_backend",
    "median_speedup_over_levelwise_inductor": 0.839891327548361
  },
  "synthetic_grid": "/home/rudra/projects/question_me_hard/arraypull_cpu_validation_bundle/gpu/results/raw/synthetic_grid_20260724T173722Z-synthetic_grid.json"
}
```
