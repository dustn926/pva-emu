#!/usr/bin/env bash
# TinyLM decode on the Orin's real PVA: cross-build, deploy, run, fetch logits + per-token timing.
#   ./run_orin_pva.sh        (HOST / IMAGE as in work/orin.sh)
# Needs run/{wstream,params,emb}.bin from prep.py. Then: cd run && python3 ../compare.py
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ORIN="$HERE/../orin.sh"
HOST=${HOST:-jetson}

"$ORIN" build lmdec
"$ORIN" deploy lmdec
scp -q "$HERE"/run/{wstream,params,emb}.bin "$HOST:data/pva-run/lmdec/"
"$ORIN" run lmdec 'nvpmodel -q | head -1 &&
  ./lmdec -n 32 -r 50 -o logits_pva.bin -t timing_pva.csv | tail -1 &&
  ./lmdec_prof -n 32 -r 5 -o logits_prof.bin -t timing_prof.csv | tail -2 &&
  cmp logits_pva.bin logits_prof.bin && echo "profiling build: identical logits"'
scp -q "$HOST:data/pva-run/lmdec/logits_pva.bin" "$HERE/run/logits_pva.bin"
scp -q "$HOST:data/pva-run/lmdec/timing_pva.csv" "$HERE/run/timing_pva_orin.csv"
scp -q "$HOST:data/pva-run/lmdec/timing_prof.csv" "$HERE/run/timing_prof_orin.csv"
echo "saved run/logits_pva.bin, run/timing_pva_orin.csv, run/timing_prof_orin.csv"
