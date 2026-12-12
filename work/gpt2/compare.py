"""Compare GPT-2 PVA decode logits (logits_pva.bin) with the numpy int8 mirror and PyTorch FP32 (run/ref.npz).
  cd run && python3 ../compare.py [logits_pva.bin]"""
import os
import sys

import numpy as np

r = np.load("ref.npz")
ids, fp, mi = r["ids"], r["fp32"], r["mirror"]
V = fp.shape[1]
path = sys.argv[1] if len(sys.argv) > 1 else "logits_pva.bin"
n = os.path.getsize(path) // (4 * V)
pva = np.fromfile(path, np.float32).reshape(n, V)
fp, mi = fp[:n], mi[:n]


def ppl(lg):
    if n < 2:
        return float("nan")
    lg = lg[:-1].astype(np.float64)
    lse = np.log(np.exp(lg - lg.max(1, keepdims=True)).sum(1)) + lg.max(1)
    return float(np.exp((lse - lg[np.arange(n - 1), ids[1:n]]).mean()))


def row(lbl, a, b):
    c = ((a - a.mean(1, keepdims=True)) * (b - b.mean(1, keepdims=True))).sum(1) / (
        np.linalg.norm(a - a.mean(1, keepdims=True), axis=1) * np.linalg.norm(b - b.mean(1, keepdims=True), axis=1))
    t5 = np.mean([len(set(np.argsort(-a[i])[:5]) & set(np.argsort(-b[i])[:5])) / 5 for i in range(n)])
    print(f"{lbl:28s} top1 agree {float((a.argmax(1) == b.argmax(1)).mean()):.3f}  top5 overlap {t5:.3f}  "
          f"centered cos {float(c.mean()):.4f}  max|d| {np.abs(a - b).max():.3g}")


print(f"{n} decode steps (teacher forcing)   perplexity: FP32 {ppl(fp):.2f}  int8 mirror {ppl(mi):.2f}  PVA {ppl(pva):.2f}")
row("PVA vs numpy int8 mirror", pva, mi)
row("PVA vs FP32", pva, fp)
row("int8 mirror vs FP32", mi, fp)
