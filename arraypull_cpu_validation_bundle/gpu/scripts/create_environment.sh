#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

ENV_NAME="${ARRAYPULL_GPU_ENV:-arraypull-gpu}"
conda env create -n "${ENV_NAME}" -f gpu/environment.yml
conda run -n "${ENV_NAME}" python -m pip freeze > gpu/requirements-lock.txt
echo "created conda env ${ENV_NAME} and refreshed gpu/requirements-lock.txt"
