#!/usr/bin/env bash
set -euo pipefail

# Download and SHA256-verify all upstream artifacts for Swift-Qwen4-35B-A3B-IQ4_XS + Heretic-LoRA:0.8 + DFlash2 + mmproj.
# Requires: aria2c (or curl fallback), sha256sum.
#
# Default source is the mirrored bundle at https://huggingface.co/nexuslink/Swift-Qwen4-35B-A3B-IQ4_XS-Heretic-LoRA-3090
# (byte-identical to the upstream files; SHA256 values below match the original repos).
# Set HF_MIRROR=0 to fetch every file from its original upstream repository instead.

MODEL_DIR="${MODEL_DIR:-$PWD/models}"
HF_MIRROR="${HF_MIRROR:-1}"
MIRROR="https://huggingface.co/nexuslink/Swift-Qwen4-35B-A3B-IQ4_XS-Heretic-LoRA-3090/resolve/main"

# src <upstream-url> <path-in-mirror>
src() {
  if [ "$HF_MIRROR" = "1" ]; then echo "$MIRROR/$2"; else echo "$1"; fi
}
mkdir -p "$MODEL_DIR/DFlash2" "$MODEL_DIR/lora"

fetch() {
  local url="$1"
  local dir="$2"
  local file="$3"
  local expected_sha="${4:-}"
  mkdir -p "$dir"
  if [ -n "$expected_sha" ] && [ -f "$dir/$file" ]; then
    local got
    got="$(sha256sum "$dir/$file" | awk '{print $1}')"
    if [ "$got" = "$expected_sha" ]; then
      echo "SKIP_VERIFIED $dir/$file"
      return 0
    fi
  fi
  echo "DOWNLOAD $url -> $dir/$file"
  if command -v aria2c >/dev/null 2>&1; then
    aria2c -x 8 -s 8 -k 1M --continue=true --auto-file-renaming=false \
      --file-allocation=none --console-log-level=notice --summary-interval=30 \
      --max-tries=5 --retry-wait=10 -d "$dir" -o "$file" "$url"
  else
    curl -fL --retry 5 --retry-delay 5 -C - -o "$dir/$file" "$url"
  fi
  if [ -n "$expected_sha" ]; then
    local got
    got="$(sha256sum "$dir/$file" | awk '{print $1}')"
    if [ "$got" != "$expected_sha" ]; then
      echo "SHA256_MISMATCH $dir/$file got=$got want=$expected_sha" >&2
      exit 1
    fi
    echo "VERIFIED $dir/$file $got"
  fi
}

# 1. Base Swift-Qwen4-35B-A3B IQ4_XS (20.52 GB shard 1 + 11.52 GB PLE n-gram shard 2) + mmproj BF16 (903 MB)
# Source: https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF
fetch \
  "$(src https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF/resolve/main/IQ4_XS/Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf)" \
  "$MODEL_DIR" \
  "Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf" \
  "5789d454f5edafd01ad383212d223d30ed7c6859c1525f98f8c251adb45bb2b3"

fetch \
  "$(src https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF/resolve/main/IQ4_XS/Swift-Qwen4-35B-A3B-IQ4_XS-00002-of-00002.gguf Swift-Qwen4-35B-A3B-IQ4_XS-00002-of-00002.gguf)" \
  "$MODEL_DIR" \
  "Swift-Qwen4-35B-A3B-IQ4_XS-00002-of-00002.gguf" \
  "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"

fetch \
  "$(src https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF/resolve/main/mmproj-BF16.gguf mmproj-BF16.gguf)" \
  "$MODEL_DIR" \
  "mmproj-BF16.gguf" \
  "1cc9c43b7d4eaa61d72849cd96ea6c9d3728ddaf4b021ef5cb5a0afe010e013c"

# 2. Load-folded OT-Ridge Heretic LoRA (200 MB, applied at scale 0.8)
# Source: https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF
fetch \
  "$(src https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF/resolve/main/lora/Swift-Qwen4-35B-A3B-Uncensored-Heretic-LoRA.gguf lora/Swift-Qwen4-35B-A3B-Uncensored-Heretic-LoRA.gguf)" \
  "$MODEL_DIR/lora" \
  "Swift-Qwen4-35B-A3B-Uncensored-Heretic-LoRA.gguf" \
  "4a872e6e23ab106b66c7a6308985fbc2aedad167b46bcc2242fb79ef26a517c7"

# 3. RadixArk DFlash2 speculative drafter (790 MB BF16 safetensors, quantized to int8 at load by seppia)
# Source: https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2
for f in config.json README.md LICENSE; do
  fetch "$(src "https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/$f" "DFlash2/$f")" "$MODEL_DIR/DFlash2" "$f" ""
done
fetch \
  "$(src https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/model.safetensors DFlash2/model.safetensors)" \
  "$MODEL_DIR/DFlash2" \
  "model.safetensors" \
  "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"

echo "ALL_DOWNLOADS_VERIFIED in $MODEL_DIR"
