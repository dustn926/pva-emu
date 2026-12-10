#!/bin/bash
# Quantize + compile an ONNX model for PVA (run inside pva-sdk-onnx:2.10 with the pva-src volume at /src).
# usage: compile.sh <name> [onnx-format] [engine-format]   (expects <name>.onnx and <name>_calib.npy)
set -o pipefail
name=$1; in_fmt=${2:-CHW}; eng_fmt=${3:-HWC}
cd "$(dirname "$0")"
python3 quantize_dit.py "$name.onnx" "${name}_calib.npy" "${name}_processed.onnx" 2>&1 \
  | grep -vE "modelopt\]\[onnx\] - (INFO|WARNING|ERROR)|histogram|quantized bins|threshold|Number of tensors" || exit 1
/src/pva-solutions/tools/pva-onnx-compiler -onnx-format="$in_fmt" -engine-format="$eng_fmt" -name="$name" \
  "${name}_processed.onnx" -o "$name.ll" 2>&1 | sort | uniq -c | sort -rn | head -30
echo "pva-onnx-compiler exit=${PIPESTATUS[0]}"
[ -f "$name.ll" ] && llc -relocation-model=pic "$name.ll" -o "$name.s" && echo "llc ok: $(wc -l < "$name.s") lines of $name.s"
