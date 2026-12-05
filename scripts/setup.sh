#!/usr/bin/env bash
set -euo pipefail
config=$(realpath -- "${1:?Usage: setup.sh CONFIG [--use-existing-assets]}")
shift
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec "${TEXT_TS_PYTHON:-python}" -m research.setup "$config" "$@"
