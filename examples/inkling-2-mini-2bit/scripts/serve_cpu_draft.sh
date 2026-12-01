#!/usr/bin/env bash
# Inkling-2-Mini 2-bit on CPU only, with the DFlash2 draft model.
# Needs llama.cpp built with its default OpenMP; without it, draft runs were half as fast in our tests.
set -euo pipefail

LLAMA_BIN_DIR="${LLAMA_BIN_DIR:-}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to Inkling-2-Mini-R2D-Q2K-Q20W-UnImat.gguf}"
DRAFT_PATH="${DRAFT_PATH:?Set DRAFT_PATH to Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
CTX="${CTX:-8192}"
PHYS_CORES="${PHYS_CORES:-$( (lscpu -p=CORE,SOCKET 2>/dev/null || true) | grep -v '^#' | sort -u | wc -l)}"
[ "$PHYS_CORES" -gt 0 ] || PHYS_CORES="$(nproc)"
THREADS="${THREADS:-$(nproc)}"

SERVER="${LLAMA_BIN_DIR:+${LLAMA_BIN_DIR}/}llama-server"

exec "$SERVER" -m "$MODEL_PATH" -md "$DRAFT_PATH" \
    --spec-type draft-dflash2 --spec-draft-n-max 8 \
    -ngl 0 -ngld 0 -np 1 -t "$PHYS_CORES" -tb "$THREADS" -td "$PHYS_CORES" -c "$CTX" \
    --reasoning-effort low --reasoning-budget 1536 \
    --host "$HOST" --port "$PORT" "$@"
