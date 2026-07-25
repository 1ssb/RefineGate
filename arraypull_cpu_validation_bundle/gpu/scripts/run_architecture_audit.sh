#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
python gpu/profiling/current_architecture_audit.py "$@"
