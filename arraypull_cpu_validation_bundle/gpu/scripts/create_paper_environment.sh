#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_NAME="${1:-arraypull-paper-repro}"

cd "${ROOT}"

if conda env list | awk '{print $1}' | grep -Fxq "${ENV_NAME}"; then
  echo "Conda environment '${ENV_NAME}' already exists." >&2
  echo "Use a fresh name or remove the existing environment before reproducing." >&2
  exit 2
fi

conda env create -n "${ENV_NAME}" -f gpu/environment-paper-py311-cu128.yml
conda env config vars set -n "${ENV_NAME}" PYTHONNOUSERSITE=1
PYTHONNOUSERSITE=1 conda run -n "${ENV_NAME}" python -m pip check
PYTHONNOUSERSITE=1 conda run -n "${ENV_NAME}" python -c \
  "import site, sys; assert not site.ENABLE_USER_SITE; assert site.getusersitepackages() not in sys.path"

echo "Created environment '${ENV_NAME}' from the maintained direct-dependency spec."
