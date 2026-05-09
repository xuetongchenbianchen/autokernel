#!/usr/bin/env bash
# Run the repository Python environment with Ascend/CANN variables loaded.

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${script_dir}/ascend-env.sh"

exec "${VIRTUAL_ENV}/bin/python" "$@"
