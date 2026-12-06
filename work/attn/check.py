"""Inputs and checks for the KV-cache decode attention kernel (layouts in attn_params.h).
  python3 check.py gen H C CMAX   -> q_s8.bin kt_s8.bin v_s8.bin ref.npz, prints the attn arguments
  python3 check.py cmp            -> compares out_f32.bin with three references"""
import sys

import numpy as np

DH = 64


def quant(a):
    s = float(np.abs(a).max()) / 127.0
    return np.clip(np.round(a / s), -127, 127).astype(np.int8), s


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


if sys.argv[1] == "gen":
    H, C, CM = map(int, sys.argv[2:5])
    rng = np.random.default_rng(C)
    # keys share a direction with the query for some positions so the softmax is not flat
    q = rng.standard_normal((H, DH)).astype(np.float32)
    K = rng.standard_normal((H, C, DH)).astype(np.float32)
    K[:, rng.choice(C, max(1, C // 8), replace=False)] += 0.8 * q[:, None]
    V = rng.standard_normal((H, C, DH)).astype(np.float32)
    qq, sq = quant(q)
    kq, sk = quant(K)
    vq, sv = quant(V)
    kt = np.zeros((H, DH, CM), np.int8)
    kt[:, :, :C] = kq.transpose(0, 2, 1)
    vbuf = np.zeros((CM, H, DH), np.int8)
    vbuf[:C] = vq.transpose(1, 0, 2)
    qq.tofile("q_s8.bin")
    kt.tofile("kt_s8.bin")
    vbuf.tofile("v_s8.bin")
    sscale = float(sq * sk / np.sqrt(DH))

    ref_fp = np.einsum("hc,hcd->hd", softmax(np.einsum("hd,hcd->hc", q, K) / np.sqrt(DH)), V)
    deq = lambda a, s: a.astype(np.float32) * s
    ref_dq = np.einsum("hc,hcd->hd", softmax(np.einsum("hd,hcd->hc", deq(qq, sq), deq(kq, sk)) / np.sqrt(DH)), deq(vq, sv))
    # bit-level mirror of the kernel: int32 scores, Q15 numerators, int32 context, float rescale
    s = np.einsum("hd,hcd->hc", qq.astype(np.int64), kq.astype(np.int64))
    p = np.floor(32767.0 * np.exp(((s - s.max(-1, keepdims=True)) * np.float32(sscale)).astype(np.float32)) + 0.5).astype(np.int64)
    o = np.einsum("hc,hcd->hd", p, vq.astype(np.int64))
    ref_k = (o * (sv / p.sum(-1, keepdims=True))).astype(np.float32)
    np.savez("ref.npz", fp=ref_fp, dq=ref_dq, k=ref_k)
    print(f"-H {H} -C {C} -M {CM} -s {sscale!r} -S {sv!r}")
else:
    r = np.load("ref.npz")
    out = np.fromfile("out_f32.bin", np.float32).reshape(r["fp"].shape)
    for name, lbl in [("k", "kernel mirror (int math)"), ("dq", "fp32 attn on int8-dequant"), ("fp", "fp32 attn on fp32 inputs")]:
        ref = r[name]
        cos = float((out * ref).sum() / np.linalg.norm(out) / np.linalg.norm(ref))
        print(f"PVA vs {lbl:28s}: max|d|={np.abs(out - ref).max():.2e}  cos={cos:.6f}")
