#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

python gpu/scripts/print_environment.py
python -m pytest gpu/tests
python gpu/benchmarks/synthetic_grid.py
python gpu/benchmarks/compilation_amortization.py
python gpu/benchmarks/memory_benchmark.py
python gpu/benchmarks/inductor_comparison.py
python gpu/benchmarks/workload_pde.py
python gpu/benchmarks/workload_likelihood.py
python gpu/benchmarks/workload_differentiable_optimization.py
python gpu/scripts/update_gate_decision.py
