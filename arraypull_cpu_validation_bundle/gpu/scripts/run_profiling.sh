#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
bash gpu/profiling/run_nsys.sh "$@"
python gpu/profiling/parse_profiles.py
