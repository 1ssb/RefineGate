#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

PROFILE="smoke"
if [[ $# -gt 0 && "${1}" != --* ]]; then
  PROFILE="$1"
  shift
fi

exec python -u run_validation.py --profile "$PROFILE" "$@"
