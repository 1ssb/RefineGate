#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

python gpu/benchmarks/synthetic_grid.py "$@"
python gpu/benchmarks/compilation_amortization.py "$@"
python gpu/benchmarks/memory_benchmark.py "$@"
python gpu/benchmarks/inductor_comparison.py "$@"
python gpu/benchmarks/expression_forest_scoring.py "$@"
