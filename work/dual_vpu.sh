#!/usr/bin/env bash
# Two-VPU experiment on the Orin's PVA (one PVA, two VPUs): run jobs alone and as two concurrent processes,
# each pinned with PVA_VPU=0|1 (CupvaStreamCreate affinity; unset = CUPVA_VPU_ANY), and compare per-call times.
#   work/dual_vpu.sh            (after work/dit/run_orin_pva.sh tiny_dit_n32 swin_t)
# Output: per job the median per-call time while running (dit_runner: submit->fence per call) and its wall time
# incl. setup. Run lengths are chosen so concurrent jobs overlap.
set -euo pipefail
HOST=${HOST:-jetson}
ssh "$HOST" 'bash -s' <<'EOF'
set -e
R=$HOME/data/pva-run
export LD_LIBRARY_PATH=$R/lib:$R/dit
T=$(mktemp -d)
nvpmodel -q 2>/dev/null | head -1

# job <tag> <vpu|any> <kind> : kinds dit / swin ; runs in background, writes $T/<tag>.{log,t}
job() {
    local tag=$1 vpu=$2 kind=$3 v
    [ "$vpu" = any ] && v= || v=$vpu
    case $kind in
    dit)  ( cd $R/dit; s=$(date +%s.%N); PVA_VPU=$v ./dit_runner -m tiny_dit_n32 -i tiny_dit_n32_in_s8.bin \
              -o $T/$tag.out -s 1,32,256 -n 8192 -r 1500 > $T/$tag.log; echo "$s $(date +%s.%N) 1500" > $T/$tag.t ) & ;;
    swin) ( cd $R/dit; s=$(date +%s.%N); PVA_VPU=$v ./dit_runner -m swin_t -i swin_t_in_s8.bin \
              -o $T/$tag.out -s 224,224,3 -n 1000 -r 100 > $T/$tag.log; echo "$s $(date +%s.%N) 100" > $T/$tag.t ) & ;;
    esac
}

med() {  # median per-call ms of a job log
    grep -o 'run [0-9]*: [0-9.]*' $T/$1.log | awk '{print $3}' | sort -n | awk '{a[NR]=$1} END {print a[int((NR+1)/2)]}'
}

scenario() {  # scenario <name> <tag:vpu:kind>...
    local name=$1; shift
    rm -f $T/*
    for j in "$@"; do IFS=: read tag vpu kind <<< "$j"; job $tag $vpu $kind; done
    wait
    local t0=9e99 t1=0 n=0 line=""
    for j in "$@"; do
        IFS=: read tag vpu kind <<< "$j"
        grep -q "Test Pass" $T/$tag.log || { echo "$name: $tag FAILED"; tail -3 $T/$tag.log; }
        read s e c < $T/$tag.t
        t0=$(awk -v a=$t0 -v b=$s 'BEGIN{print (b<a)?b:a}'); t1=$(awk -v a=$t1 -v b=$e 'BEGIN{print (b>a)?b:a}')
        line="$line  $kind@VPU$vpu $(med $tag) ms [$(awk -v s=$s -v e=$e 'BEGIN{printf "%.1f s", e-s}')]"
    done
    echo "### $name:$line"
}

scenario "DiT  alone VPU0      " a:0:dit
scenario "DiT  alone VPU1      " a:1:dit
scenario "DiT  x2  VPU0+VPU1   " a:0:dit b:1:dit
scenario "DiT  x2  VPU0+VPU0   " a:0:dit b:0:dit
scenario "DiT  x2  ANY+ANY     " a:any:dit b:any:dit
scenario "Swin alone VPU0      " a:0:swin
scenario "Swin x2  VPU0+VPU1   " a:0:swin b:1:swin
scenario "Swin x2  VPU0+VPU0   " a:0:swin b:0:swin
scenario "Swin VPU0 + DiT VPU1 " a:0:swin b:1:dit
rm -rf $T
EOF
