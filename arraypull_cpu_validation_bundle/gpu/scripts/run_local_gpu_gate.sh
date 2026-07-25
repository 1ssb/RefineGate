#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
bash gpu/scripts/run_correctness.sh -q
python gpu/profiling/current_architecture_audit.py
python gpu/benchmarks/architecture_comparison.py --quick --include-backend-forced --repeats 30 --warmups 10
python gpu/benchmarks/memory_benchmark.py --quick
python gpu/benchmarks/generic_operator_ablation.py --quick --repeats 30 --warmups 10
python gpu/benchmarks/workload_pde.py --quick --repeats 30 --warmups 10
python gpu/benchmarks/workload_likelihood.py --quick --repeats 30 --warmups 10
python gpu/benchmarks/workload_differentiable_optimization.py --quick --repeats 30 --warmups 10
python gpu/profiling/parse_profiles.py
