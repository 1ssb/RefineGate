#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

python gpu/scripts/print_environment.py
python gpu/benchmarks/synthetic_grid.py --quick
echo "Run this script unchanged on each target GPU architecture and retain gpu/results/raw/*.json."
