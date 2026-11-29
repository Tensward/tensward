#!/usr/bin/env bash
# Recipe 2: Dedicated Multi-Stream Team Server (c = 4..8 concurrent users on 1x H100 80 GB)
# Disables DSpark to reclaim ~7-8 GiB VRAM into a 63 GiB MoE cache.
# Note: -c 16384 -kvu allocates one shared 16K context pool across all NP slots.
# Tip: With --cache-ram > 0, partial-occupancy bursts (e.g. c=4 on -np 8) can land on
# non-contiguous slot IDs and miss llama.cpp graph reuse; set CACHE_RAM_MIB=0 if you
# prioritize steady partial-batch decode speed over evicted-prompt RAM caching.
# Binds to 127.0.0.1 by default; if exposing on a network (HOST=0.0.0.0), pass --api-key.
set -euo pipefail

LLAMA_BIN_DIR="${LLAMA_BIN_DIR:-./llama_build_h100/build/bin}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to shard 00001-of-00009.gguf}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
CTX="${CTX:-16384}"
NP="${NP:-8}"
DECODE_THREADS="${DECODE_THREADS:-13}"
BATCH_THREADS="${BATCH_THREADS:-24}"
MOE_CACHE_MIB="${MOE_CACHE_MIB:-63000}"
CACHE_RAM_MIB="${CACHE_RAM_MIB:-8192}"

if [ -r /sys/kernel/mm/transparent_hugepage/defrag ]; then
    if ! grep -q '\[never\]' /sys/kernel/mm/transparent_hugepage/defrag; then
        echo "WARNING: transparent_hugepage/defrag is not set to 'never'; kcompactd0 may degrade throughput." >&2
        echo "         Run once as root: echo never | sudo tee /sys/kernel/mm/transparent_hugepage/defrag" >&2
    fi
fi

export LD_LIBRARY_PATH="${LLAMA_BIN_DIR}:${LD_LIBRARY_PATH:-}"
export LLAMA_DECODE_FAST="${LLAMA_DECODE_FAST:-1}"

exec "${LLAMA_BIN_DIR}/llama-server" \
    -m "${MODEL_PATH}" \
    --alias deepseek-v4.1-coding-2bit \
    --jinja \
    -ngl 99 -fa on -c "${CTX}" -np "${NP}" -kvu --cache-ram "${CACHE_RAM_MIB}" \
    -ot 'per_layer_token_embd=CPU,blk\.[0-9]+\.ffn_.*_exps=CPU' \
    -lm none --moe-cache-mib "${MOE_CACHE_MIB}" --moe-cache-cpu-share 0.80 \
    -b 4096 -ub 4096 -t "${DECODE_THREADS}" -tb "${BATCH_THREADS}" \
    --host "${HOST}" --port "${PORT}" \
    "$@"
