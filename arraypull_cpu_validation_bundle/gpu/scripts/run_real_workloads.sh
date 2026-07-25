#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

python gpu/benchmarks/workload_pde.py "$@"
python gpu/benchmarks/workload_likelihood.py "$@"
python gpu/benchmarks/workload_differentiable_optimization.py "$@"
