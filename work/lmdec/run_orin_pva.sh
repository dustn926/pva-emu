#!/usr/bin/env bash
# Cross-build lmdec for L4T, run it on the Orin's real PVA and fetch logits + per-token timing.
#   ./run_orin_pva.sh [host=jetson]
# Needs: image pva-emu:2.10-l4t (Dockerfile.l4t), run/{wstream,params,emb}.bin from prep.py, and the
# PVA SDK installer in downloads/ (the arm64 cuPVA 2.10 runtime is taken from it; the Orin ships 2.9).
# No root needed on the Orin: the runtime goes to ~/data/pva-run/lib (LD_LIBRARY_PATH), and VPU app
# authentication (allowlist) is off by default on JetPack.
set -euo pipefail
HOST=${1:-jetson}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
R='data/pva-run'

docker run --rm --platform linux/amd64 -v "$ROOT/work:/work" pva-emu:2.10-l4t bash -lc \
  'mkdir -p /work/lmdec/build_l4t && cd /work/lmdec/build_l4t && cmake -DPVA_BUILD_MODE=L4T -DPVA_GEN=GEN2 .. >/dev/null && make -j8 lmdec lmdec_prof'

if ! ssh "$HOST" "test -e $R/lib/libcupva_host.so.2.10"; then
  T=$(mktemp -d)
  (cd "$T" && tar xf <(ar p "$ROOT/downloads/pva-sdk-2.10-local_2.10.1_all.deb" data.tar) \
     ./var/pva-sdk-local/pva-sdk-2.10-l4t_2.10.1_arm64.deb \
   && ar p var/pva-sdk-local/pva-sdk-2.10-l4t_2.10.1_arm64.deb data.tar.gz | tar xz)
  ssh "$HOST" "mkdir -p $R/lib"
  scp -q "$T/opt/nvidia/pva-sdk-2.10/lib/aarch64-linux-gnu/libcupva_host.so.2.10.1" "$HOST:$R/lib/"
  ssh "$HOST" "cd $R/lib && ln -sf libcupva_host.so.2.10.1 libcupva_host.so.2.10"
  rm -rf "$T"
fi

ssh "$HOST" "mkdir -p $R/lmdec"
scp -q "$HERE/build_l4t/lmdec" "$HERE/build_l4t/lmdec_prof" "$HERE"/run/{wstream,params,emb}.bin "$HOST:$R/lmdec/"
ssh "$HOST" "cd $R/lmdec && export LD_LIBRARY_PATH=\$HOME/$R/lib && nvpmodel -q | head -1 && \
  ./lmdec -n 32 -r 50 -o logits_pva.bin -t timing_pva.csv | tail -1 && \
  ./lmdec_prof -n 32 -r 5 -o logits_prof.bin -t timing_prof.csv | tail -2"
scp -q "$HOST:$R/lmdec/logits_pva.bin" "$HERE/run/logits_pva_orin.bin"
scp -q "$HOST:$R/lmdec/timing_pva.csv" "$HERE/run/timing_pva_orin.csv"
scp -q "$HOST:$R/lmdec/timing_prof.csv" "$HERE/run/timing_prof_orin.csv"
echo "saved run/logits_pva_orin.bin, run/timing_pva_orin.csv, run/timing_prof_orin.csv"
