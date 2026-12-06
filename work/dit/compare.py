"""prep: write the int8 HWC input for dit_runner.  cmp: compare PVA(EMU) output with FP32 and ORT fake-quant.
  python3 compare.py prep tiny_dit           -> tiny_dit_in_s8.bin
  python3 compare.py cmp  tiny_dit           (after dit_runner wrote tiny_dit_out_pva.bin)
"""
import sys

import numpy as np
import onnx
import onnxruntime as ort

N_CTX, ACT_DIM = 8, 7
mode, name = sys.argv[1], sys.argv[2]
x = np.load(f"{name}_test_in.npy")  # [1, D, 1, N] float
D, N = x.shape[1], x.shape[3]
N_CTX = N - 1 - 16 if name.startswith("tiny_dit") else N_CTX

# input scale = scale of the removed first QuantizeLinear (= scale of the first DequantizeLinear on the new input)
q = onnx.load(f"{name}_processed.onnx")
inp = q.graph.input[0].name
dq = next(n for n in q.graph.node if n.op_type == "DequantizeLinear" and n.input[0] == inp)
inits = {i.name: onnx.numpy_helper.to_array(i) for i in q.graph.initializer}
scale = float(inits[dq.input[1]].flat[0])
xq = np.clip(np.round(x / scale), -128, 127).astype(np.int8)  # [1, D, 1, N]

if mode == "prep":
    xq[0].transpose(1, 2, 0).tofile(f"{name}_in_s8.bin")  # HWC = [1, N, D]
    print(f"scale={scale}, wrote {name}_in_s8.bin  shape HWC=(1,{N},{D})")
    sys.exit()

ref = np.load(f"{name}_test_ref.npy").reshape(N, D)  # PyTorch FP32
fp32 = ort.InferenceSession(f"{name}.onnx").run(None, {"x": x})[0].reshape(N, D)
fq = ort.InferenceSession(f"{name}_processed.onnx").run(None, {inp: xq})[0].reshape(N, D)  # INT8 QDQ on CPU
pva = np.fromfile(f"{name}_out_pva.bin", np.float32).reshape(N, D)

act = slice(1 + N_CTX, N)  # velocity tokens, first ACT_DIM lanes


def stats(a, b, full=False):
    a, b = (a.ravel(), b.ravel()) if full else (a[act, :ACT_DIM].ravel(), b[act, :ACT_DIM].ravel())
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    return f"max|d|={np.abs(a - b).max():.4f}  rel-L2={np.linalg.norm(a - b) / np.linalg.norm(b):.4f}  cos={cos:.5f}"


print(f"velocity tokens: {N - 1 - N_CTX} x {ACT_DIM},  |ref| range [{ref[act, :ACT_DIM].min():.3f}, {ref[act, :ACT_DIM].max():.3f}]")
print(f"ORT FP32       vs PyTorch FP32 : {stats(fp32, ref)}")
print(f"ORT INT8 (QDQ) vs PyTorch FP32 : {stats(fq, ref)}")
print(f"PVA EMU        vs PyTorch FP32 : {stats(pva, ref)}")
print(f"PVA EMU        vs ORT INT8 QDQ : {stats(pva, fq)}")
print(f"  (all N x D)  PVA vs ORT INT8 : {stats(pva, fq, True)}   ORT INT8 vs FP32 : {stats(fq, ref, True)}")
