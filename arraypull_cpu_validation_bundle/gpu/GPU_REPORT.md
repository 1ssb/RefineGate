# ArrayPull GPU Establishment Report

Status: not established.

The GPU implementation confirms CUDA execution and correctness on the tested
graph classes. It does not yet establish general accelerator-level superiority
over TorchInductor, cross-architecture reproducibility, or real-workload gains.

## Environment

Latest local run environment is captured in `gpu/results/gpu_gate_decision.json`
and `gpu/results/environment.json`.

- GPU: NVIDIA GeForce RTX 4090, Ada, compute capability 8.9, 24 GiB class memory.
- Python: 3.10.19.
- PyTorch: 2.9.1+cu128.
- CUDA runtime reported by PyTorch: 12.8.
- Triton: 3.5.1.
- OS: Linux 6.11.0-24-generic x86_64.
- Nsight Systems: present.
- Nsight Compute: present, but counter collection failed locally with
  `ERR_NVGPUCTRPERM`.

This is still not the canonical establishment environment requested by the GPU
gate, because it is Python 3.10 and PyTorch 2.9.1 rather than Python 3.11 and
PyTorch 2.10 or newer.

## Frozen Preliminary Run

The previous preliminary RTX 4090 / PyTorch 2.9.1 run was frozen at:

`gpu/results/runs/20260724-rtx4090-torch2.9.1-preliminary/`

The frozen directory contains copied preliminary environment, raw benchmark,
profile, decision, lock, and checksum artifacts plus `metadata.json` with:

```json
{
  "status": "preliminary_negative",
  "device_evidence": true,
  "performance_established": false,
  "canonical_environment": false,
  "cross_architecture": false,
  "real_workload_gate_passed": false
}
```

## Architectural Diagnosis

The old Triton implementation fused only one tree level at a time. For a
depth-5 first-order forward-plus-backward step in recompute mode, the profiler
observed:

- `_eml_level_forward_kernel`: 10 launches;
- `_eml_level_backward_kernel`: 5 launches.

That is one forward launch per level, plus one recompute-forward launch per
level inside backward, plus one backward launch per level. Intermediate values
are written to global memory at every level boundary. The current custom
autograd Function is not traceable by Inductor.

Audit artifacts:

- `gpu/results/tables/current_architecture_audit.json`
- `gpu/results/tables/current_architecture_audit.md`

Depth 2 can show isolated wins because it removes small ATen launches. By depth
5, the old per-level path remains launch-heavy and writes/read level boundaries;
TorchInductor already fuses the nodewise graph into a small number of kernels.

## Implementation Changes

Added in this redesign cycle:

- `arraypull/runtime/program.py`: explicit `ExpressionProgram` runtime for
  balanced EML trees using direct whole-tree/chunked kernels.
- `arraypull/expression/forest.py`: same-signature `ExpressionForest` MVP with
  fused MSE-and-input-gradient evaluation over `[programs, leaves, samples]`.
- `gpu/kernels/eml_chunked.py`: statically unrolled chunked EML kernels for up
  to five levels per launch.
- Whole-tree mode for depths up to 5, using one forward and one backward launch
  for save-all first-order execution.
- Chunked mode with tunable `levels_per_kernel` and memory policies:
  `save_all`, `recompute_all`, and `checkpointed`.
- `gpu/backend/profitability.py`: conservative strategy selection.
- `gpu/backend/registration.py`: registered `arraypull::eml_tree_chunked`
  custom op with fake, autograd, and vmap registrations. This registered path
  recomputes chunk boundaries in backward because only the root tensor is
  returned from the custom op.
- Backend rewrite support for per-level, whole-tree, chunked, and no-rewrite
  decisions.
- New tests, benchmarks, profiling target, scripts, and local gate decision.

The registered custom op can be lowered by Inductor, but the measured
backend-integrated forced rewrite is slower than Inductor. One contributor is
that the registered op currently cannot retain the direct-wrapper save-all
boundary schedule without returning auxiliary tensors. Therefore the default
`backend="arraypull"` auto policy now falls back to Inductor unless an
experimental override is enabled.

## Product Boundary Update

The strongest path is now the explicit expression-program runtime:

```python
import arraypull as ap

program = ap.compile_expression("balanced_eml:5", device="cuda")
value, grad = program.value_and_grad(leaves)

forest = ap.ExpressionForest.balanced_eml(programs=64, depth=5)
losses, gradients = forest.mse_and_grad(forest_leaves, target)
```

This avoids the `torch.compile(..., backend="arraypull")` hot path and calls the
direct whole-tree/chunked kernels. The backend remains useful as a conservative
analyzer and compatibility path, not as the primary performance product.

Roadmap:

`EXPRESSION_PROGRAM_ROADMAP.md`

## Correctness

Final CUDA correctness command:

```bash
python -m pytest gpu/tests -q
```

Result:

- 56 passed;
- 1 expected xfail.

The expected xfail is the legacy `TritonEMLTree` autograd Function vmap path.
The new registered chunked custom op has a positive vmap test and passes basic
`torch.library.opcheck` for schema, fake tensor, and autograd registration.

CPU bundle verification:

```bash
python scripts/verify_bundle.py
```

Result: `bundle manifest verified`.

## Whole-Tree and Chunked Results

Principal raw artifact:

`gpu/results/raw/architecture_comparison_20260724T180605Z-architecture_comparison.json`

Depth 5, batch 64, FP32, forward plus backward:

| Path | Speedup vs Inductor | 95% CI |
| --- | ---: | ---: |
| direct whole-tree save-all | 1.964x | [1.904, 2.080] |
| direct whole-tree recompute-all | 1.799x | [1.725, 1.849] |
| direct chunk4 checkpointed | 1.315x | [1.237, 1.383] |
| direct chunk2 save-all | 1.294x | [1.228, 1.321] |
| backend auto | 1.010x | [0.987, 1.024] |
| forced backend whole-tree | 0.810x | [0.795, 0.820] |
| forced backend chunk4 | 0.716x | [0.703, 0.727] |

Depth 5, batch 256, FP32, forward plus backward:

| Path | Speedup vs Inductor | 95% CI |
| --- | ---: | ---: |
| direct whole-tree save-all | 1.929x | [1.899, 2.014] |
| direct whole-tree recompute-all | 1.794x | [1.701, 1.844] |
| direct chunk2 save-all | 1.348x | [1.293, 1.386] |
| direct chunk4 checkpointed | 1.271x | [1.252, 1.394] |
| backend auto | 1.008x | [0.977, 1.043] |
| forced backend whole-tree | 0.816x | [0.789, 0.833] |
| forced backend chunk4 | 0.721x | [0.694, 0.745] |

The direct kernels validate the architectural hypothesis at the kernel-call
level: whole-tree fusion removes level-boundary launches and temporary global
materialization. The user-facing compiled backend does not yet preserve that
advantage.

## Backward Memory Policy

Memory artifact:

`gpu/results/raw/memory_benchmark_20260724T180704Z-memory_benchmark.json`

Depth 5, batch 64, FP32:

- Inductor peak allocated: 32,256 bytes.
- Direct whole-tree save-all peak allocated: 26,624 bytes, a 17.46% reduction.
- Direct chunk4 checkpointed peak allocated: 27,136 bytes, a 15.87% reduction.
- Backend auto peak allocated: 32,256 bytes, no reduction because it falls back.
- Peak reserved memory was 2,097,152 bytes for all rows.

The direct whole-tree memory reduction is real but below the 20% local memory
threshold and below the final 25% establishment threshold.

## Generic Operator Ablation

Ablation artifact:

`gpu/results/raw/generic_operator_ablation_20260724T180725Z-generic_operator_ablation.json`

Depth 5, batch 256, FP32:

- EML direct whole-tree Triton: 1.654x over nodewise Inductor.
- EML generic per-level Triton: 0.887x.
- EML specialized per-level Triton: 0.898x.
- Add generic per-level Triton: 0.777x.
- Multiply generic per-level Triton: 0.802x.
- Logaddexp generic per-level Triton: 1.134x.
- Affine-plus-sigmoid generic per-level Triton: 0.834x.

Generic per-level Triton fusion does not explain the EML whole-tree gain. The
gain comes from multi-level/whole-tree specialization. This does not yet prove
an EML-specific end-to-end contribution because the backend-integrated path
loses to Inductor.

## Inductor Comparison

Focused final artifact:

`gpu/results/raw/inductor_comparison_20260724T181351Z-inductor_comparison.json`

Depth 5, batch 64:

- Inductor median: 0.3138 ms.
- ArrayPull backend auto median: 0.3164 ms.
- ArrayPull/Inductor speedup: 0.992x.
- Backend matched one EML region but rewrote zero regions because calibrated
  auto fallback is enabled.

## Compile-Time and Graph-Size Analysis

Artifact:

`gpu/results/raw/compile_size_analysis_20260724T180856Z-compile_size_analysis.json`

Depth 5, batch 64:

- Original FX graph: 158 nodes, 156 call nodes, one matched EML region.
- Forced whole-tree rewrite: 3 nodes, 1 call node.
- Inductor compile plus first run: 1.4069 s.
- Forced whole-tree ArrayPull compile plus first run: 0.1027 s.
- Forced chunk4 ArrayPull compile plus first run: 0.0971 s.

This is a defensible compile-time and graph-size advantage for matched
synthetic EML regions, independent of steady-state GPU runtime. Generated
source/cache byte accounting was not available through a stable local PyTorch
2.9 API in this cycle.

## ExpressionProgram Direct API Overhead

Artifact:

`gpu/results/raw/expression_program_overhead_20260724T185047Z-expression_program_overhead.json`

Depth 5, batch 256:

- raw direct value-and-grad median: 0.0541 ms;
- `ExpressionProgram.value_and_grad` median: 0.0590 ms;
- raw/program ratio: 0.917x, equivalent to about 9.1% wrapper overhead.

This passes the proposed direct API preservation target for the narrow
balanced-EML MVP. It does not establish expression-forest usefulness.

## Workload Proxy Results

These remain `scientific_proxy` workloads, not validated real scientific
workloads.

Artifacts:

- `gpu/results/raw/workload_pde_20260724T181325Z-workload_pde.json`
- `gpu/results/raw/workload_likelihood_20260724T181329Z-workload_likelihood.json`
- `gpu/results/raw/workload_differentiable_optimization_20260724T181333Z-workload_differentiable_optimization.json`

End-to-end ArrayPull backend auto versus Inductor:

| Proxy | Speedup | Rewrite decision | Peak memory |
| --- | ---: | --- | --- |
| Burgers residual proxy | 1.005x | no rewrite | same as Inductor |
| Mixture likelihood proxy | 1.007x | no rewrite | same as Inductor |
| Nonlinear least-squares proxy | 0.985x | no rewrite | same as Inductor |

The backend correctly declines rewriting after local calibration. No proxy
passes the local speed or memory threshold.

## Profiler Explanation

Profiler summary:

`gpu/results/tables/profile_redesign_summary.json`

Raw Nsight captures:

Raw `.nsys-rep` and exported `.sqlite` profiler files are local-only artifacts
and are excluded from the published bundle because they can contain process and
environment metadata. The parsed profiler summaries are retained under
`gpu/results/tables/`, and fresh captures can be regenerated with
`gpu/scripts/run_profiling.sh`.

Profile highlights for depth 5, batch 64:

- Old per-level recompute path: 10 `_eml_level_forward_kernel` launches and 5
  `_eml_level_backward_kernel` launches.
- Direct whole-tree path: 1 `_eml_chunk_forward_kernel` launch and 1
  `_eml_chunk_backward_kernel` launch.
- Direct chunk4 checkpointed path: 4 total `_eml_chunk_forward_kernel` launches
  and 2 `_eml_chunk_backward_kernel` launches for forward plus backward.
- Inductor path: 3 Inductor-generated Triton kernels.
- Forced backend whole-tree path: 2 `_eml_chunk_forward_kernel` launches, 1
  `_eml_chunk_backward_kernel` launch, plus dispatcher-visible
  `arraypull::eml_tree_chunked` and `arraypull::eml_tree_chunked_backward`.

Mechanism:

1. Direct whole-tree gains are mainly launch-count and level-boundary memory
   reductions.
2. Chunked fusion reduces launches relative to per-level fusion but less than
   full whole-tree fusion.
3. Backend integration currently loses because the registered custom-op/AOT
   path adds enough overhead and recomputation to erase the direct kernel gain.
4. Inductor remains superior for the user-facing backend path in the tested
   rows.
5. Nsight Compute occupancy/register/local-memory metrics are unavailable
   because local counter access failed with `ERR_NVGPUCTRPERM`.

## Negative Controls

Observed or tested negative cases:

- Backend auto rejects shallow depth-2 regions.
- Backend auto rejects all tested EML rewrites after local calibration because
  forced registered rewrites lose to Inductor.
- Forced backend whole-tree and chunked rewrites lose to Inductor.
- Generic add, multiply, and affine-sigmoid per-level Triton paths do not beat
  Inductor.
- Workload proxies receive no rewrite and show no meaningful end-to-end gain.
- Legacy autograd Function vmap remains explicitly xfailed.

## Local Gate Decision

Machine-readable decision:

`gpu/results/local_gpu_gate_decision.json`

Result: local optimization gate failed.

Reasons:

- Correctness passed for the tested first-order CUDA paths.
- Direct whole-tree kernels produced multiple nontrivial synthetic wins.
- The user-facing backend-integrated forced rewrites did not beat Inductor.
- No workload proxy reached the required speed or memory threshold.
- Nsight Compute counter evidence is missing.

## Final GPU Establishment Decision

Machine-readable decision:

`gpu/results/gpu_gate_decision.json`

Result: final GPU establishment gate failed.

Blocking items:

- canonical Python 3.11 / PyTorch 2.10+ CUDA environment has not been run;
- only one GPU architecture was tested;
- no real validated scientific workloads were tested;
- backend-integrated rewrites do not beat Inductor on measured rows;
- workload proxies do not show meaningful end-to-end improvement;
- Nsight Compute occupancy/register/memory-traffic evidence is unavailable;
- fused higher-order derivative kernels are not implemented.

## Reproduction Commands

```bash
conda activate bl-audit
python -m pytest gpu/tests -q
bash gpu/scripts/run_architecture_audit.sh
python gpu/benchmarks/architecture_comparison.py --quick --include-backend-forced --repeats 60 --warmups 20
python gpu/benchmarks/architecture_comparison.py --depths 5 --batches 1024,4096 --include-backend-forced --repeats 40 --warmups 15
python gpu/benchmarks/memory_benchmark.py --quick
python gpu/benchmarks/generic_operator_ablation.py --quick --repeats 60 --warmups 20 --depth 5 --batch 256
python gpu/benchmarks/expression_program_overhead.py --quick --repeats 60 --warmups 20 --depth 5 --batch 256 --forest-programs 64 --forest-samples 128
python gpu/benchmarks/workload_pde.py --quick --repeats 60 --warmups 20
python gpu/benchmarks/workload_likelihood.py --quick --repeats 60 --warmups 20
python gpu/benchmarks/workload_differentiable_optimization.py --quick --repeats 60 --warmups 20
python gpu/benchmarks/compile_size_analysis.py --quick
python gpu/profiling/profile_architecture_cases.py
ARRAYPULL_SKIP_TORCH_PROFILER=1 nsys profile --trace=cuda,nvtx,osrt --sample=none --force-overwrite=true --output=gpu/results/profiles/redesign_$(date -u +%Y%m%dT%H%M%SZ) python gpu/profiling/profile_architecture_cases.py
python gpu/profiling/parse_profiles.py
python gpu/scripts/update_gate_decisions.py
```

CPU manifest verification:

```bash
conda activate base
python scripts/verify_bundle.py
```

## Supported Claims

- ArrayPull now has direct whole-tree and chunked Triton EML kernels for tested
  balanced trees.
- A narrow explicit `ExpressionProgram` and same-signature `ExpressionForest`
  MVP exists for balanced EML trees.
- Direct whole-tree kernels substantially reduce launch count and improve
  synthetic EML kernel-level runtime on the local RTX 4090.
- The measured `ExpressionProgram.value_and_grad` wrapper overhead is within
  10% of the raw direct whole-tree value-and-grad helper for depth 5, batch 256.
- A registered custom op with fake/autograd/vmap hooks exists and can be
  lowered by Inductor.
- The default backend is conservative and falls back to Inductor after local
  calibration.
- Matched EML regions can be reduced from 156 FX call nodes to one custom op.

## Unsupported Claims

- ArrayPull is not GPU-established.
- ArrayPull does not yet provide user-facing `torch.compile(...,
  backend="arraypull")` runtime superiority over TorchInductor.
- ArrayPull does not yet provide a complete native mixed-operator expression
  compiler, trainable-constant forest gradient reduction, SymPy frontend, or
  SciPy adapter.
- No real scientific workload gain has been established.
- No cross-architecture reproducibility has been established.
- No multi-GPU scaling claim has been tested.
- Nsight Compute register/occupancy/memory-traffic evidence is incomplete.

## Scientific Conclusion

CPU dispatch compression is effective, and direct whole-tree Triton fusion can
produce real synthetic kernel-level gains by removing per-level launches and
global-memory boundaries. In the tested PyTorch integration, modern
TorchInductor removes enough of the same overhead that the registered
ArrayPull backend path does not beat Inductor end to end. The credible product
direction is an explicit differentiable expression-program compiler with direct
value-and-pullback entrypoints and expression-forest workloads, not an
invisible universal PyTorch backend.
