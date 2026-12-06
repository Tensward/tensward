#!/usr/bin/env bash
# Any 24 GB card: the Balanced file (4.33 bpw), the closer of the two to the source, no draft head,
# 64k context, four slots. THREADS = physical cores.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need_file "$BALANCED_FILE"

exec "$LLAMA_SERVER" "${NET_ARGS[@]}" \
  -m "$BALANCED_FILE" \
  -ngl 999 -fa on -lm none \
  -b 2048 -ub 2048 -t "${THREADS:-8}" -tb "${THREADS_BATCH:-14}" \
  -c 65536 -np 4 -kvu --cache-ram 8192 --jinja
