#!/bin/bash
# Quantize+compile each named model, rebuild dit_runner, run each on EMU and compare (inside pva-emu:2.10).
# usage: run_probe.sh name1 name2 ...
cd /work/dit
for n in "$@"; do
  ./compile.sh "$n" 2>&1 | grep -E "error|exit=[^0]" | sort -u | head -5
done
(cd /src/pva-solutions/build_emu && cmake . >/dev/null && make dit_runner 2>&1 | grep -iE "error" | head)
for n in "$@"; do
  [ -f "$n.s" ] || { echo "### $n: did not compile"; continue; }
  N=$(python3 -c "import numpy as np;print(np.load('${n}_test_in.npy').shape[3])")
  python3 compare.py prep "$n" >/dev/null
  /src/pva-solutions/build_emu/samples/deep_learning/dit_runner/dit_runner -m "$n" -i "${n}_in_s8.bin" \
     -o "${n}_out_pva.bin" -s 1,$N,256 -n $((N*256)) | grep -q "Test Pass" || { echo "### $n: run failed"; continue; }
  echo "### $n"; python3 compare.py cmp "$n" | tail -2
done
