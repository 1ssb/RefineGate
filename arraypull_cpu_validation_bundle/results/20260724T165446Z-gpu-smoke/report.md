# ArrayPull GPU Smoke Report
Run: `20260724T165446Z-gpu-smoke`
Result: **31/31 checks passed**
Device: `NVIDIA GeForce RTX 4090`, CUDA `12.8`, torch `2.9.1+cu128`
Best median synthetic speedup vs eager nodewise in this smoke: **62.25x** for `levelwise` at depth 10, batch 512.
Compile rows available: 6/6.

Limitations:
- single RTX 4090 only; not a multi-device establishment campaign
- CUDA env uses torch 2.9.1+cu128, while the canonical CPU bundle requires torch>=2.10
- benchmarks use ordinary CUDA PyTorch levelwise operations, not a fused Triton/C++/CUDA kernel
- synthetic balanced EML tree only; no real scientific workload coverage
- no FP16/BF16/AMP or profiler kernel-count acceptance run in this smoke
