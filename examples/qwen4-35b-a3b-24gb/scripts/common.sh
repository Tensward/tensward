# Sourced by the serve scripts. Sets where llama-server listens and checks the inputs.
# The default is this machine only (127.0.0.1). The server has no login of its own, so listening on a
# network address is refused unless an API key file is given, or ALLOW_OPEN=1 says another layer
# (firewall, reverse proxy) already protects the port.
MODEL_DIR="${MODEL_DIR:?set MODEL_DIR to the folder downloaded from the Hugging Face repo}"
LLAMA_SERVER="${LLAMA_SERVER:-./llama_build_24gb/build/bin/llama-server}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"

SPEED_FILE="$MODEL_DIR/Forge-Speed-4.01bpw/Qwen4-35B-A3B-Forge-FullGPU-4.01bpw-00001-of-00002.gguf"
BALANCED_FILE="$MODEL_DIR/Forge-Balanced-4.33bpw/Qwen4-35B-A3B-Forge-FullGPU-4.33bpw-00001-of-00002.gguf"
DRAFT_FILE="$MODEL_DIR/MTP/mtp-Qwen4-35B-A3B-Forge-FastQ4.gguf"

need_file() {
  [ -r "$1" ] || { echo "Missing file: $1" >&2; exit 1; }
}

command -v "$LLAMA_SERVER" >/dev/null 2>&1 || { echo "llama-server not found at $LLAMA_SERVER (run build_llama_24gb.sh or set LLAMA_SERVER)" >&2; exit 1; }

NET_ARGS=(--host "$HOST" --port "$PORT" --alias qwen4-35b-a3b)
if [ -n "${API_KEY_FILE:-}" ]; then
  need_file "$API_KEY_FILE"
  [ -s "$API_KEY_FILE" ] || { echo "API key file is empty: $API_KEY_FILE" >&2; exit 1; }
  NET_ARGS+=(--api-key-file "$API_KEY_FILE")
fi
case "$HOST" in
  127.0.0.1|localhost|::1) ;;
  *)
    if [ -z "${API_KEY_FILE:-}" ] && [ "${ALLOW_OPEN:-0}" != "1" ]; then
      echo "Refusing to listen on $HOST without an API key." >&2
      echo "Set API_KEY_FILE=/path/to/keyfile (one key per line), or ALLOW_OPEN=1 if the port is already protected." >&2
      exit 1
    fi
    ;;
esac
