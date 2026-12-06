#!/usr/bin/env bash
# RTX 4090, mostly one to four users with occasional bursts: Speed file with the draft head (one draft token),
# 16 slots, q8_0 KV cache as measured. The draft head switches off above 12 active requests.
# THREADS = physical cores.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need_file "$SPEED_FILE"
need_file "$DRAFT_FILE"

# The variable only acts on the build made by build_llama_24gb.sh.
export LLAMA_SPEC_MAX_CONCURRENCY="${LLAMA_SPEC_MAX_CONCURRENCY:-12}"

exec "$LLAMA_SERVER" "${NET_ARGS[@]}" \
  -m "$SPEED_FILE" -md "$DRAFT_FILE" \
  --spec-draft-n-max 1 --spec-draft-n-min 1 --spec-draft-p-min 0 \
  --spec-draft-n-ubatch 512 --spec-draft-backend-sampling \
  --backend-sampling --cache-ram 0 \
  -ctk q8_0 -ctv q8_0 \
  -ngl 999 -fa on -lm none \
  -b 1024 -ub 512 -t "${THREADS:-8}" -tb "${THREADS_BATCH:-16}" \
  -c 65536 -np 16 -kvu --jinja
