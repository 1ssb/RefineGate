#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

OUT_DIR="gpu/results/profiles"
mkdir -p "${OUT_DIR}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
nsys profile \
  --trace=cuda,nvtx,osrt \
  --sample=none \
  --force-overwrite=true \
  --output="${OUT_DIR}/arraypull_${STAMP}" \
  python gpu/benchmarks/inductor_comparison.py --quick --repeats 30 --warmups 10
