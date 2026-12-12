#!/usr/bin/env bash
# GPT-2 small decode on the Orin's real PVA: cross-build, deploy, run, fetch logits + per-token timing.
#   ./run_orin_pva.sh        (HOST / IMAGE as in work/orin.sh)
# Needs run/{wstream,params,emb}.bin from prep.py. Then: cd run && python3 ../compare.py
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ORIN="$HERE/../orin.sh"
HOST=${HOST:-jetson}
N=$(( $(stat -f %z "$HERE/run/emb.bin" 2>/dev/null || stat -c %s "$HERE/run/emb.bin") / (768 * 4) ))

"$ORIN" build gpt2
"$ORIN" deploy gpt2
scp -q "$HERE"/run/{wstream,params,emb}.bin "$HOST:data/pva-run/gpt2/"
"$ORIN" run gpt2 "nvpmodel -q | head -1 &&
  PVA_VPU=0 ./gpt2 -n $N -r 3 -o logits_pva.bin -t timing_pva.csv | tail -1 &&
  PVA_VPU=0 ./gpt2_prof -n $N -r 1 -o logits_prof.bin -t timing_prof.csv | tail -2 &&
  cmp logits_pva.bin logits_prof.bin && echo 'profiling build: identical logits'"
scp -q "$HOST:data/pva-run/gpt2/"{logits_pva.bin,timing_pva.csv,timing_prof.csv} "$HERE/run/"
echo "saved run/logits_pva.bin, run/timing_pva.csv, run/timing_prof.csv"
