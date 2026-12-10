#!/usr/bin/env bash
# Cross-build the VPU apps in Docker and run them on the Orin's real PVA.
#   work/orin.sh build [app...]        cross-build (PVA_BUILD_MODE=L4T, GEN2) into work/<app>/build_l4t
#   work/orin.sh runtime               cuPVA 2.10 runtime -> $HOST:~/data/pva-run/lib (once; deploy does it too)
#   work/orin.sh deploy [app...]       cuPVA 2.10 runtime + binaries + check scripts -> $HOST:~/data/pva-run/<app>
#   work/orin.sh run <app> '<cmd>'     run <cmd> on the Orin in ~/data/pva-run/<app> ($PY = Orin python with numpy)
# apps: gemv attn lmdec (default: all). Env: HOST (default jetson), IMAGE (default pva-sdk:2.10).
# No root on the Orin: the runtime lives in ~/data/pva-run/lib (LD_LIBRARY_PATH; the Orin itself ships cuPVA
# 2.9), VPU app authentication (allowlist) is off by default on JetPack, and the user is in the `video` group.
set -euo pipefail
HOST=${HOST:-jetson}
IMAGE=${IMAGE:-pva-sdk:2.10}
WORK=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$WORK/.." && pwd)
R='data/pva-run'
PY='~/data/af-venv/bin/python'
ALL="gemv attn lmdec"

cmd=${1:?usage: orin.sh build|deploy|run ...}
shift

case "$cmd" in
build)
    apps=${*:-$ALL}
    docker run --rm --platform linux/amd64 -v "$WORK:/work" "$IMAGE" bash -lc "set -e; for a in $apps; do
        mkdir -p /work/\$a/build_l4t && cd /work/\$a/build_l4t
        cmake -DPVA_BUILD_MODE=L4T -DPVA_GEN=GEN2 .. >/dev/null && make -j8 2>&1 | grep -E 'error|Built target [a-z_]+\$' || true
        test -n \"\$(find . -maxdepth 1 -type f -perm -u+x -name \"\$a*\")\"
    done"
    ;;
runtime | deploy)
    if ! ssh "$HOST" "test -e $R/lib/libcupva_host.so.2.10"; then
        T=$(mktemp -d)
        (cd "$T" && tar xf <(ar p "$ROOT/downloads/pva-sdk-2.10-local_2.10.1_all.deb" data.tar) \
            ./var/pva-sdk-local/pva-sdk-2.10-l4t_2.10.1_arm64.deb &&
            ar p var/pva-sdk-local/pva-sdk-2.10-l4t_2.10.1_arm64.deb data.tar.gz | tar xz)
        ssh "$HOST" "mkdir -p $R/lib"
        scp -q "$T/opt/nvidia/pva-sdk-2.10/lib/aarch64-linux-gnu/libcupva_host.so.2.10.1" "$HOST:$R/lib/"
        ssh "$HOST" "cd $R/lib && ln -sf libcupva_host.so.2.10.1 libcupva_host.so.2.10"
        rm -rf "$T"
    fi
    [ "$cmd" = runtime ] && exit 0
    apps=${*:-$ALL}
    for a in $apps; do
        ssh "$HOST" "mkdir -p $R/$a"
        bins=$(find "$WORK/$a/build_l4t" -maxdepth 1 -type f -perm -u+x -name "$a*")
        scp -q $bins $(ls "$WORK/$a"/*.py 2>/dev/null) "$HOST:$R/$a/"
    done
    ;;
run)
    a=${1:?app}
    ssh "$HOST" "cd $R/$a && export LD_LIBRARY_PATH=\$HOME/$R/lib PY=$PY && $2"
    ;;
*)
    echo "unknown command $cmd" >&2
    exit 1
    ;;
esac
