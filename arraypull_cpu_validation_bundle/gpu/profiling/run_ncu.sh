#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

OUT_DIR="gpu/results/profiles"
mkdir -p "${OUT_DIR}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
ncu \
  --set full \
  --target-processes all \
  --force-overwrite \
  --export "${OUT_DIR}/arraypull_${STAMP}" \
  python gpu/benchmarks/inductor_comparison.py --quick --repeats 5 --warmups 5
