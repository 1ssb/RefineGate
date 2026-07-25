#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
python gpu/benchmarks/memory_benchmark.py "$@"
