#!/usr/bin/env bash
# RTX 4090, one user, fastest measured there: Speed file with the 4-bit MTP draft head, two draft tokens,
# draft threshold 0, sampling on the GPU, one slot with a 32k context.
# THREADS = physical cores.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need_file "$SPEED_FILE"
need_file "$DRAFT_FILE"

# The variable only acts on the build made by build_llama_24gb.sh.
export LLAMA_SPEC_MAX_CONCURRENCY="${LLAMA_SPEC_MAX_CONCURRENCY:-2}"

exec "$LLAMA_SERVER" "${NET_ARGS[@]}" \
  -m "$SPEED_FILE" -md "$DRAFT_FILE" \
  --spec-draft-n-max 2 --spec-draft-n-min 1 --spec-draft-p-min 0 \
  --spec-draft-n-ubatch 512 --spec-draft-backend-sampling \
  --backend-sampling --cache-ram 0 \
  -ngl 999 -fa on -lm none \
  -b 2048 -ub 2048 -t "${THREADS:-8}" -tb "${THREADS_BATCH:-16}" \
  -c 32768 -np 1 -kvu --jinja
