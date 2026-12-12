#!/usr/bin/env bash
# Run the GPT-2 decode GPU baseline on the Orin and fetch the result.
#   ./run_orin_gpu.sh <model.safetensors> <tokenizer.json> [host=jetson]
# Uses the existing venv ~/data/af-venv (torch + transformers for the hf_eager check).
set -euo pipefail
W=${1:?model.safetensors}; TOK=${2:?tokenizer.json}; HOST=${3:-jetson}
HERE=$(cd "$(dirname "$0")" && pwd)
REMOTE='~/data/pva-gpu-baseline/gpt2'
ssh "$HOST" "mkdir -p $REMOTE"
scp -q "$HERE/gpt2_model.py" "$HERE/gpu_baseline_gpt2.py" "$TOK" "$HOST:$REMOTE/"
ssh "$HOST" "test -f $REMOTE/model.safetensors" || scp -q "$W" "$HOST:$REMOTE/model.safetensors"
ssh "$HOST" "cd $REMOTE && ~/data/af-venv/bin/python gpu_baseline_gpt2.py --weights model.safetensors \
  --tokenizer $(basename "$TOK") --device cuda --iters 20 --out gpu_baseline_gpt2_orin.json"
scp -q "$HOST:$REMOTE/gpu_baseline_gpt2_orin.json" "$HERE/run/"
echo "saved $HERE/run/gpu_baseline_gpt2_orin.json"
