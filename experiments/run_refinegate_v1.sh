#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -gt 1 || ("$#" -eq 1 && "$1" != "--resume") ]]; then
    echo "usage: $0 [--resume]" >&2
    exit 2
fi

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
study="${repo_root}/results/refinegate/v1"
mkdir -p "${study}/preflight" "${study}/environment" "${study}/qualification"
cd "${repo_root}"

export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export JAX_ENABLE_X64=True

git status --short > "${study}/preflight/git_status.txt"
git rev-parse HEAD > "${study}/preflight/git_head.txt"
sha256sum configs/refinegate_v1/*.yaml \
    > "${study}/preflight/frozen_config_sha256.txt"
python -m pytest tests -q > "${study}/preflight/pytest.txt"
ruff check refinegate experiments tests > "${study}/preflight/ruff.txt"
python -m compileall -q refinegate experiments tests \
    > "${study}/preflight/compileall.txt"

bash scripts/prepare_symbolicregression_backend.sh
python scripts/print_refinegate_environment.py \
    --repository "${repo_root}" \
    --output "${study}/environment/environment.json" \
    > "${study}/environment/environment.stdout.json"

set +e
python experiments/qualify_pysr_event_sink.py \
    --repository "${repo_root}" \
    --output-directory "${study}/qualification" \
    > "${study}/qualification/qualification.stdout.json"
qualification_status=$?
set -e
if [[ "${qualification_status}" -ne 2 ]]; then
    echo "Expected qualification hard stop, got ${qualification_status}" >&2
    exit 1
fi

python experiments/finalize_protocol_stop.py \
    --repository "${repo_root}" \
    --study-directory "${study}"
python experiments/verify_refinegate_v1.py \
    --repository "${repo_root}" \
    --study-directory "${study}" \
    --decision "${repo_root}/REFINEGATE_FINAL_DECISION.json"
sha256sum -c "${study}/SHA256SUMS"
