#!/usr/bin/env bash
set -euo pipefail
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
action=$1
shift
research_python=$(command -v "${TEXT_TS_PYTHON:-python}")
case "$action" in
  start|smoke)
    config=$(realpath -- "${1:?Configuration path required}")
    research_id=${2:?Research identifier required}
    run=$("$research_python" -c 'from research.__main__ import paths_for; import sys; print(paths_for(*sys.argv[1:])[1])' "$config" "$research_id")
    args=("$action" "$config" "$research_id")
    ;;
  resume|finalize)
    run=$(realpath -- "${1:?Run directory required}")
    args=("$action" "$run")
    ;;
  *) echo "Unknown research action: $action" >&2; exit 2 ;;
esac
umask 077
mkdir -p -- "$run"
session_hash=$(printf %s "$run" | sha256sum | cut -c1-16)
session="text-ts-$session_hash"
if tmux -L "$session" has-session -t "$session" 2>/dev/null; then
  printf 'Existing session. Attach with tmux -L %q attach -t %q\n' "$session" "$session"
  exit 0
fi
printf -v shell_command '%q ' "$research_python" -u -m research "${args[@]}"
printf -v shell_log '%q' "$run/session.log"
tmux -f /dev/null -L "$session" new-session -d -s "$session" -c "$project_dir" \
  "exec $shell_command >> $shell_log 2>&1"
printf 'Run directory: %s\nAttach: tmux -L %q attach -t %q\n' "$run" "$session" "$session"
