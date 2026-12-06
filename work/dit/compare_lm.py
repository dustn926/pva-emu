"""Compare LM logits: PVA(EMU) vs ORT INT8 QDQ vs PyTorch FP32.   python3 compare_lm.py <name>
(input prep is compare.py prep <name>; output file <name>_out_pva.bin with N x V floats)"""
import sys

import numpy as np
import onnx
import onnxruntime as ort

name = sys.argv[1]
x = np.load(f"{name}_test_in.npy")
N = x.shape[3]
q = onnx.load(f"{name}_processed.onnx")
inp = q.graph.input[0].name
dq = next(n for n in q.graph.node if n.op_type == "DequantizeLinear" and n.input[0] == inp)
scale = float(onnx.numpy_helper.to_array(next(i for i in q.graph.initializer if i.name == dq.input[1])).flat[0])
xq = np.clip(np.round(x / scale), -128, 127).astype(np.int8)

ref = np.load(f"{name}_test_ref.npy").reshape(N, -1)
fq = ort.InferenceSession(f"{name}_processed.onnx").run(None, {inp: xq})[0].reshape(N, -1)
pva = np.fromfile(f"{name}_out_pva.bin", np.float32).reshape(N, -1)


def cos(a, b):
    a, b = a.ravel(), b.ravel()
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def top1(a, b):  # fraction of positions with identical argmax
    return float((a.argmax(-1) == b.argmax(-1)).mean())


def top5_last(a, b):
    return len(set(np.argsort(-a[-1])[:5]) & set(np.argsort(-b[-1])[:5]))


print(f"logits {N} x {ref.shape[1]}")
for lbl, a, b in [("ORT INT8 vs FP32", fq, ref), ("PVA EMU  vs FP32", pva, ref), ("PVA EMU  vs ORT INT8", pva, fq)]:
    print(f"{lbl:22s}: cos(all)={cos(a, b):.4f}  cos(last)={cos(a[-1], b[-1]):.4f}  "
          f"top1-agree={top1(a, b):.2f}  top5(last) overlap={top5_last(a, b)}/5")
