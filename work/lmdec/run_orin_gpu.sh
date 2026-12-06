#!/usr/bin/env bash
# Run the TinyLM decode GPU baseline on the lab Orin and fetch the result.
#   ./run_orin_gpu.sh [host=jetson]
# Uses the existing venv ~/data/af-venv (torch 2.9.1+cu130). Copies only the three Python files it needs.
set -euo pipefail
HOST=${1:-jetson}
HERE=$(cd "$(dirname "$0")" && pwd)
REMOTE='~/data/pva-gpu-baseline'

ssh "$HOST" "mkdir -p $REMOTE/lmdec $REMOTE/dit"
scp "$HERE/gpu_baseline.py" "$HOST:$REMOTE/lmdec/"
scp "$HERE/../dit/make_lm.py" "$HERE/../dit/make_dit.py" "$HOST:$REMOTE/dit/"
ssh "$HOST" "cd $REMOTE/lmdec && nvpmodel -q 2>/dev/null | head -2; \
  ~/data/af-venv/bin/python gpu_baseline.py --device cuda --n 32 --iters 100 --out gpu_baseline_orin.json"
scp "$HOST:$REMOTE/lmdec/gpu_baseline_orin.json" "$HERE/run/"
echo "saved $HERE/run/gpu_baseline_orin.json"
