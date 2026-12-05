#!/usr/bin/env bash
set -euo pipefail
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
config=$(realpath -- "${1:?Usage: preflight.sh CONFIG [--relay]}")
shift
cd -- "$project_dir"
exec "${TEXT_TS_PYTHON:-python}" -m research preflight "$config" "$@"
