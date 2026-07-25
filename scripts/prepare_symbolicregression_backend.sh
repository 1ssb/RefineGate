#!/usr/bin/env bash
set -euo pipefail

readonly SR_REMOTE="https://github.com/MilesCranmer/SymbolicRegression.jl.git"
readonly SR_COMMIT="c3a974d8dfebf3ead2413fc670d9b86ef4a1c414"
readonly SR_VERSION="1.11.3"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
checkout="${repo_root}/.external/SymbolicRegression.jl"

if [[ -e "${checkout}" && ! -d "${checkout}/.git" ]]; then
    echo "Refusing to replace non-Git path: ${checkout}" >&2
    exit 1
fi

if [[ ! -d "${checkout}/.git" ]]; then
    mkdir -p "${repo_root}/.external"
    git clone --filter=blob:none --no-checkout "${SR_REMOTE}" "${checkout}"
fi

git -C "${checkout}" fetch --quiet origin "${SR_COMMIT}"
git -C "${checkout}" checkout --quiet --detach "${SR_COMMIT}"

actual_commit="$(git -C "${checkout}" rev-parse HEAD)"
actual_version="$(
    sed -n 's/^version = "\(.*\)"/\1/p' "${checkout}/Project.toml" | head -1
)"
if [[ "${actual_commit}" != "${SR_COMMIT}" ]]; then
    echo "Unexpected SymbolicRegression commit: ${actual_commit}" >&2
    exit 1
fi
if [[ "${actual_version}" != "${SR_VERSION}" ]]; then
    echo "Unexpected SymbolicRegression version: ${actual_version}" >&2
    exit 1
fi

# Importing PySR asks juliapkg to materialize its private Julia project. The
# selected source is the exact v1.11.3 commit allowed by PySR 1.5.10's
# SymbolicRegression "~1.11" compatibility declaration.
python -c 'import pysr; assert pysr.__version__ == "1.5.10"'

julia_executable="${CONDA_PREFIX:-}/julia_env/pyjuliapkg/install/bin/julia"
if [[ ! -x "${julia_executable}" ]]; then
    echo "PySR Julia executable was not created at ${julia_executable}" >&2
    exit 1
fi

JULIA_PROJECT="${CONDA_PREFIX}/julia_env" \
    "${julia_executable}" --startup-file=no -e \
    'using Pkg; Pkg.develop(path=ARGS[1]); Pkg.resolve(); Pkg.instantiate()' \
    "${checkout}"

JULIA_PROJECT="${CONDA_PREFIX}/julia_env" \
    "${julia_executable}" --startup-file=no -e \
    'using SymbolicRegression; @assert string(Base.pkgversion(SymbolicRegression)) == ARGS[1]; println(pathof(SymbolicRegression))' \
    "${SR_VERSION}"

printf 'SymbolicRegression.jl %s at %s\n' "${SR_COMMIT}" "${checkout}"
