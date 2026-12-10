#!/usr/bin/env bash
# ONNX-path models on the Orin's real PVA via PVA Solutions DLInference: tiny DiT and window TinyLM (work/dit),
# vision encoders (work/vision, e.g. swin_t: 224x224x3 int8 in, 1000 logits out).
#   work/dit/run_orin_pva.sh [names...]        default: tiny_dit_n32 tiny_lm swin_t
# Needs: image pva-sdk-onnx:2.10 (Dockerfile.onnx) and the Docker volume pva-src holding a PVA Solutions v0.6.0
# checkout at /src/pva-solutions whose samples/deep_learning/CMakeLists.txt adds /work/dit/runner (see README),
# plus <name>_processed.onnx / <name>_test_*.npy here (make_dit.py / make_lm.py + quantize_dit.py), or for a vision
# encoder <name>_processed.onnx + the FP32 model + daisy.jpg in work/vision (see vision.py).
# The DLInference VPU kernels (pva_dl_lib) are a prebuilt aarch64 binary fetched by PVA Solutions' CMake.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
HOST=${HOST:-jetson}
IMAGE=${IMAGE:-pva-sdk-onnx:2.10}
NAMES=${*:-tiny_dit_n32 tiny_lm swin_t}
R='data/pva-run/dit'

docker run --rm --platform linux/amd64 -v pva-src:/src -v "$HERE/..:/work" "$IMAGE" bash -lc "set -e
  mkdir -p /src/pva-solutions/build_l4t && cd /src/pva-solutions/build_l4t
  cmake -DPVA_BUILD_MODE=L4T -DPVA_GEN=GEN2 -DPVA_BUILD_OP_FILTER=dl_inference -DDIT_NETS='${NAMES// /;}' .. >cfg.log 2>&1
  make -j8 dit_runner 2>&1 | grep -E 'error|Built target dit_runner' || true
  mkdir -p /work/dit/build_l4t
  cp samples/deep_learning/dit_runner/dit_runner /work/dit/build_l4t/
  cp -L lib/libnvcv_types_d.so.0 src/operator/libpva_operator.so /work/dit/build_l4t/"

"$HERE/../orin.sh" runtime
ssh "$HOST" "mkdir -p $R"
scp -q "$HERE"/build_l4t/* "$HOST:$R/"
for n in $NAMES; do
    if [ -f "$HERE/../vision/${n}_processed.onnx" ]; then  # vision encoder: image in, 1000 logits out
        cd "$HERE/../vision"
        SHAPE=224,224,3
        NOUT=1000
        python3 vision.py prep "$n" >/dev/null
    else
        cd "$HERE"
        SHAPE=1,$(python3 -c "import numpy as np; print(np.load('${n}_test_in.npy').shape[3])"),256
        NOUT=$(python3 -c "import numpy as np; print(np.load('${n}_test_ref.npy').size)")
        python3 compare.py prep "$n" >/dev/null
    fi
    scp -q "${n}_in_s8.bin" "$HOST:$R/"
    ssh "$HOST" "cd $R && export LD_LIBRARY_PATH=\$HOME/data/pva-run/lib:\$HOME/$R && \
      ./dit_runner -m $n -i ${n}_in_s8.bin -o ${n}_out_pva.bin -s $SHAPE -n $NOUT -r 200 > ${n}_run.log && \
      grep -o 'run [0-9]*: [0-9.]*' ${n}_run.log | awk '{print \$3}' | sort -n | \
      awk '{a[NR]=\$1} END {printf \"### $n: submit->fence median %.3f ms, min %.3f ms (%d runs)\n\", a[int((NR+1)/2)], a[1], NR}'"
    scp -q "$HOST:$R/${n}_out_pva.bin" .
    if [ "$SHAPE" = 224,224,3 ]; then python3 vision.py cmp "$n"
    elif [[ $n == tiny_lm* ]]; then python3 compare_lm.py "$n" | tail -3
    else python3 compare.py cmp "$n" | tail -4; fi
done
