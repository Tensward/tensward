#!/usr/bin/env bash
# Inkling-2-Mini 2-bit fully on one 16 GB GPU (tested on a T4).
# For a 32k context: CTX=32768 KV_TYPE=q8_0.
set -euo pipefail

LLAMA_BIN_DIR="${LLAMA_BIN_DIR:-}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to Inkling-2-Mini-R2C-Q2K-AllQ40-UnImat.gguf}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
CTX="${CTX:-16384}"
KV_TYPE="${KV_TYPE:-f16}"

SERVER="${LLAMA_BIN_DIR:+${LLAMA_BIN_DIR}/}llama-server"

exec "$SERVER" -m "$MODEL_PATH" \
    -ngl 999 -np 1 -c "$CTX" -fa on -ctk "$KV_TYPE" -ctv "$KV_TYPE" \
    --reasoning-effort low --reasoning-budget 1536 \
    --host "$HOST" --port "$PORT" "$@"
