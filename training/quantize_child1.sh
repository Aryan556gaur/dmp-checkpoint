#!/usr/bin/env bash
# Convert merged HF out/child1 -> GGUF Q4_K_M (~390 MB) for fast CPU inference on 8 GB Mac.
# Run once (on Kaggle or local machine with llama.cpp cloned) BEFORE starting offline Docker Compose.
set -euo pipefail

MODEL_DIR="${1:-out/child1}"
OUT_GGUF="${2:-out/child1/model-q4_k_m.gguf}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-/tmp/llama.cpp}"

if [ ! -d "$LLAMA_CPP_DIR" ]; then
  git clone --depth 1 https://github.com/ggml-cpp/llama.cpp "$LLAMA_CPP_DIR" 2>/dev/null || \
  git clone --depth 1 https://github.com/ggerganov/llama.cpp "$LLAMA_CPP_DIR"
fi

python3 "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" "$MODEL_DIR" --outfile "${MODEL_DIR}/model-f16.gguf" --outtype f16

if [ -x "$LLAMA_CPP_DIR/build/bin/llama-quantize" ]; then
  "$LLAMA_CPP_DIR/build/bin/llama-quantize" "${MODEL_DIR}/model-f16.gguf" "$OUT_GGUF" Q4_K_M
  rm -f "${MODEL_DIR}/model-f16.gguf"
  echo "Created quantized GGUF: $OUT_GGUF"
else
  echo "Built F16 GGUF at ${MODEL_DIR}/model-f16.gguf; build llama-quantize to compress to Q4_K_M."
fi
