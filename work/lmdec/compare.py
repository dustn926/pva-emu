"""Compare PVA decode logits (logits_pva.bin) with the FP32 window model and the numpy int8 mirror.
Optionally the ONNX-compiled PVA window model (work/dit/tiny_lm_out_pva.bin) for reference."""
import os

import numpy as np

r = np.load("ref.npz")
fp, mi = r["fp32"], r["mirror"]
n = os.path.getsize("logits_pva.bin") // (4 * fp.shape[1])
pva = np.fromfile("logits_pva.bin", np.float32).reshape(n, -1)
fp, mi = fp[:n], mi[:n]


def cos(a, b):
    return float((a * b).sum() / np.linalg.norm(a) / np.linalg.norm(b))


def row(lbl, a, b):
    top5 = len(set(np.argsort(-a[-1])[:5]) & set(np.argsort(-b[-1])[:5]))
    print(f"{lbl:34s} cos(all)={cos(a, b):.4f} cos(last)={cos(a[-1], b[-1]):.4f} "
          f"top1={float((a.argmax(1) == b.argmax(1)).mean()):.2f} top5(last)={top5}/5 max|d|={np.abs(a - b).max():.2e}")


print(f"{n} decode steps")
row("PVA decode vs numpy int8 mirror", pva, mi)
row("PVA decode vs FP32", pva, fp)
row("numpy int8 mirror vs FP32", mi, fp)
onnx = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dit", "tiny_lm_out_pva.bin")
if os.path.exists(onnx) and n == 32:
    row("[ref] ONNX-path PVA window vs FP32", np.fromfile(onnx, np.float32).reshape(32, -1), fp)
