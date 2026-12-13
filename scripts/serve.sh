#!/usr/bin/env bash
set -euo pipefail

# Launch Swift-Qwen4-35B-A3B (IQ4_XS + load-folded Heretic LoRA 0.8 + DFlash2 int8 + SealKV 512K) on seppia sm_86.

SEPPIA_BIN="${SEPPIA_BIN:-seppia}"
MODEL_DIR="${MODEL_DIR:-$PWD/models}"
MODEL="${MODEL:-$MODEL_DIR/Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf}"
DFLASH2="${DFLASH2:-$MODEL_DIR/DFlash2}"
VISION="${VISION:-$MODEL_DIR/mmproj-BF16.gguf}"
HERETIC_LORA="${HERETIC_LORA:-$MODEL_DIR/lora/Swift-Qwen4-35B-A3B-Uncensored-Heretic-LoRA.gguf:${HERETIC_LORA_SCALE:-0.8}}"

PORT="${SEPPIA_PORT:-18080}"
HOST="${SEPPIA_HOST:-127.0.0.1}"
CTX="${SEPPIA_CTX:-524288}"
KV="${SEPPIA_KV:-seal2}"
MODEL_ID="${SEPPIA_MODEL_ID:-qwen4-35b-swift-heretic08}"

VISION_ARGS=()
if [ -n "$VISION" ] && [ -f "$VISION" ]; then
  VISION_ARGS=(--vision "$VISION")
fi

exec "$SEPPIA_BIN" serve "$MODEL" \
  --drafter dflash2 \
  --drafter-path "$DFLASH2" \
  --quant "kv=${KV},vision=w4a8" \
  --kv-grow on \
  --embed-host on \
  --ctx "$CTX" \
  "${VISION_ARGS[@]}" \
  --lora "$HERETIC_LORA" \
  --host "$HOST" \
  --port "$PORT" \
  --model-id "$MODEL_ID" \
  "$@"
