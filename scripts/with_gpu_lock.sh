#!/usr/bin/env bash
# Serialize exclusive Apple Silicon GPU runs across parallel worktree agents.
set -euo pipefail

LOCK_DIR="${IMPRINT_GPU_LOCK_DIR:-/tmp/imprint-gpu.lock}"
PID_FILE="$LOCK_DIR/pid"
WAIT_SEC=0
MAX_WAIT="${IMPRINT_GPU_LOCK_TIMEOUT:-3600}"

cleanup() {
  if [[ -f "$PID_FILE" ]] && [[ "$(cat "$PID_FILE" 2>/dev/null || true)" == "$$" ]]; then
    rm -rf "$LOCK_DIR"
  fi
}

while ! mkdir "$LOCK_DIR" 2>/dev/null; do
  if [[ -f "$PID_FILE" ]]; then
    holder="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ -n "$holder" ]] && ! kill -0 "$holder" 2>/dev/null; then
      rm -rf "$LOCK_DIR"
      continue
    fi
  fi
  if (( WAIT_SEC >= MAX_WAIT )); then
    echo "Timed out waiting for GPU lock $LOCK_DIR after ${MAX_WAIT}s" >&2
    exit 1
  fi
  sleep 2
  WAIT_SEC=$((WAIT_SEC + 2))
done

echo "$$" > "$PID_FILE"
trap cleanup EXIT INT TERM

exec "$@"
