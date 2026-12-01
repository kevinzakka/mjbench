#!/usr/bin/env bash
# Wait up to WAIT_MIN (120) minutes for a quiet machine; exit 1 if it stays busy.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
max="$(python3 -c "import sys; sys.path.insert(0,'$ROOT/bench'); from common import machine; print(machine()['max_load'])")"
deadline=$(( $(date +%s) + ${WAIT_MIN:-120} * 60 ))
while :; do
  load="$(cut -d' ' -f1 /proc/loadavg)"
  if ! pgrep -f '^python3? [^ ]*bench/(bench|ab)\.py' >/dev/null && awk -v l="$load" -v m="$max" 'BEGIN { exit !(l < m) }'; then
    exit 0
  fi
  if (( $(date +%s) > deadline )); then echo "busy (load $load); skipping"; exit 1; fi
  sleep 300
done
