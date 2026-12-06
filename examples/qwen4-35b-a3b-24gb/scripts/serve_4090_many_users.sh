#!/usr/bin/env bash
# RTX 4090, many users at once: Speed file, no draft head, 16 slots sharing a 64k context.
# Measured: 14 streams at once, each above 50 tok/s.
# THREADS = physical cores.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need_file "$SPEED_FILE"

exec "$LLAMA_SERVER" "${NET_ARGS[@]}" \
  -m "$SPEED_FILE" \
  --backend-sampling --cache-ram 0 \
  -ngl 999 -fa on -lm none \
  -b 2048 -ub 512 -t "${THREADS:-8}" -tb "${THREADS_BATCH:-16}" \
  -c 65536 -np 16 -kvu --jinja
