#!/usr/bin/env bash
# Source this file before running Ascend/NPU Python commands from this repo.

set -euo pipefail

_ascend_env_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export AUTOKERNEL_REPO_DIR="${AUTOKERNEL_REPO_DIR:-$(cd "${_ascend_env_script_dir}/.." && pwd)}"

export ASCEND_SET_ENV="${ASCEND_SET_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
if [[ ! -f "${ASCEND_SET_ENV}" ]]; then
  echo "Ascend set_env.sh not found: ${ASCEND_SET_ENV}" >&2
  return 1 2>/dev/null || exit 1
fi

# shellcheck disable=SC1090
source "${ASCEND_SET_ENV}"

export VIRTUAL_ENV="${VIRTUAL_ENV:-${AUTOKERNEL_REPO_DIR}/.venv}"
if [[ ! -x "${VIRTUAL_ENV}/bin/python" ]]; then
  echo "Project virtualenv Python not found: ${VIRTUAL_ENV}/bin/python" >&2
  return 1 2>/dev/null || exit 1
fi

export PATH="${VIRTUAL_ENV}/bin:${PATH}"
export PYTHONPATH="${AUTOKERNEL_REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export TORCH_DEVICE_BACKEND_AUTOLOAD="${TORCH_DEVICE_BACKEND_AUTOLOAD:-0}"
