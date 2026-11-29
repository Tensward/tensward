#!/usr/bin/env bash
# Recipe 1: Single-User 64K Coding Agent / OpenCode (1x H100 80 GB + >=230 GiB RAM)
# Uses -np 1 for maximum 64K single-stream speed (55 GiB MoE cache + DSpark + 8 GiB RAM KV cache).
# Note: --jinja is enabled for OpenCode tool calling; the 60-task benchmark ran without --jinja
# using raw DSML prompts. To enable concurrency auto-flip, raise NP (e.g. NP=8, CTX=16384,
# MOE_CACHE_MIB=56000, CACHE_RAM_MIB=0), pass -kvu as an extra argument, and set LLAMA_SPEC_MAX_CONCURRENCY=2.
set -euo pipefail

LLAMA_BIN_DIR="${LLAMA_BIN_DIR:-./llama_build_h100/build/bin}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to shard 00001-of-00009.gguf}"
DSPARK_PATH="${DSPARK_PATH:?Set DSPARK_PATH to dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
CTX="${CTX:-65536}"
NP="${NP:-1}"
DECODE_THREADS="${DECODE_THREADS:-13}"   # Physical core count (do not set equal to total vCPUs with OpenMP)
BATCH_THREADS="${BATCH_THREADS:-24}"     # <= n_vcpus - 2
MOE_CACHE_MIB="${MOE_CACHE_MIB:-55000}"  # Leaves ~2.4 GiB VRAM headroom at -c 65536 on 80 GB H100
CACHE_RAM_MIB="${CACHE_RAM_MIB:-8192}"

if [ -r /sys/kernel/mm/transparent_hugepage/defrag ]; then
    if ! grep -q '\[never\]' /sys/kernel/mm/transparent_hugepage/defrag; then
        echo "WARNING: transparent_hugepage/defrag is not set to 'never'; kcompactd0 may degrade throughput." >&2
        echo "         Run once as root: echo never | sudo tee /sys/kernel/mm/transparent_hugepage/defrag" >&2
    fi
fi

export LD_LIBRARY_PATH="${LLAMA_BIN_DIR}:${LD_LIBRARY_PATH:-}"
export LLAMA_DECODE_FAST="${LLAMA_DECODE_FAST:-1}"
export LLAMA_SPEC_MAX_CONCURRENCY="${LLAMA_SPEC_MAX_CONCURRENCY:-2}"

exec "${LLAMA_BIN_DIR}/llama-server" \
    -m "${MODEL_PATH}" \
    -md "${DSPARK_PATH}" \
    --spec-type draft-dspark --spec-draft-n-max 4 -ngld 99 \
    --alias deepseek-v4.1-coding-2bit \
    --jinja \
    -ngl 99 -fa on -c "${CTX}" -np "${NP}" --cache-ram "${CACHE_RAM_MIB}" \
    -ot 'per_layer_token_embd=CPU,blk\.[0-9]+\.ffn_.*_exps=CPU' \
    -lm none --moe-cache-mib "${MOE_CACHE_MIB}" --moe-cache-cpu-share 0.80 \
    -b 4096 -ub 4096 -t "${DECODE_THREADS}" -tb "${BATCH_THREADS}" \
    --host "${HOST}" --port "${PORT}" \
    "$@"
