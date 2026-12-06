"""Pack TinyLM (work/dit/make_lm.py, seed 0 = the same weights as tiny_lm.onnx) for the VPU decode step,
and build the references.

  python3 prep.py            -> wstream.bin params.bin emb.bin ref.npz

wstream.bin : T tiles of [264][32] int8 laid out as a [T/8 x 264][8 x 32] image, raster order = order consumed:
              inp, then per layer qkv, proj, fc1, fc2, then head. For W [M,K] (per-output-row int8 scale),
              strip s (outputs 32s..32s+31), chunk c (inputs 256c..256c+255):
                rows 0..255   : Wq[32s + j, 256c + r]   (row r, lane j)  -- transposed, as the GEMV wants
                rows 256..259 : float32 scale[32] (bytes)
                rows 260..263 : float32 bias[32]  (bytes)
params.bin  : float32 [19][256]: rows LN gamma,beta (l0.ln1, l0.ln2, ..., final ln), row 18 = kScale[L], vScale[L]
emb.bin     : float32 [N][256] token embedding + position (the model input, one row per step)
ref.npz     : fp32 = PyTorch FP32 window-model logits [N][V]; mirror = numpy model of the kernel's int8 scheme
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dit"))
import make_lm as ml  # noqa: E402

D, L, H, DH, V, N = 256, 4, 4, 64, 512, 32
KCH, TM = 256, 32


def qrow(W):
    s = np.abs(W).max(1) / 127.0
    s[s == 0] = 1.0
    return np.clip(np.round(W / s[:, None]), -127, 127).astype(np.int8), s.astype(np.float32)


def tiles(W, b):
    Wq, s = qrow(W)
    M, K = W.shape
    out = []
    for st in range(M // TM):
        for c in range(K // KCH):
            t = np.zeros((264, TM), np.int8)
            t[:256] = Wq[st * TM:(st + 1) * TM, c * KCH:(c + 1) * KCH].T
            t[256:260] = s[st * TM:(st + 1) * TM].view(np.int8).reshape(4, 32)
            t[260:264] = b[st * TM:(st + 1) * TM].astype(np.float32).view(np.int8).reshape(4, 32)
            out.append(t)
    return out, (Wq, s)


torch.manual_seed(0)
lm = ml.TinyLM(n=N).eval()
emb = np.random.default_rng(42).standard_normal((V, D)).astype(np.float32) * 0.5
x = ml.make_tokens(np.random.default_rng(1), D, N, emb)  # [1, D, 1, N] -- same test input as tiny_lm
with torch.no_grad():
    ref_fp = lm(torch.from_numpy(x))[0, 0].numpy()  # [N, V]

g = lambda t: t.detach().numpy().astype(np.float32)
lin = [(g(lm.inp.weight).reshape(D, D), g(lm.inp.bias))]
for b in lm.blocks:
    lin += [(g(b.qkv.weight), g(b.qkv.bias)), (g(b.proj.weight), g(b.proj.bias)),
            (g(b.fc1.weight), g(b.fc1.bias)), (g(b.fc2.weight), g(b.fc2.bias))]
lin.append((g(lm.head.weight), g(lm.head.bias)))
stream, qlin = [], []
for W, bias in lin:
    t, q = tiles(W, bias)
    stream += t
    qlin.append((q[0], q[1], bias))
# RDF repeats a tile at most 256 times per dimension: lay the tiles out as a [T/G][G] grid image
# (raster order = consumption order), G = W_GRID in lmdec_params.h
G = 8
assert len(stream) % G == 0
np.stack(stream).reshape(len(stream) // G, G, 264, TM).transpose(0, 2, 1, 3).tofile("wstream.bin")

lns = []
for b in lm.blocks:
    lns += [g(b.ln1.weight), g(b.ln1.bias), g(b.ln2.weight), g(b.ln2.bias)]
lns += [g(lm.ln.weight), g(lm.ln.bias)]

# static per-layer K/V cache scales: max |k|, |v| of the FP32 model over the calibration windows
calib = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dit", "tiny_lm_calib.npy"))
kmax, vmax = np.zeros(L), np.zeros(L)
with torch.no_grad():
    for i in range(calib.shape[0]):
        h = lm.inp(torch.from_numpy(calib[i:i + 1])).permute(0, 2, 3, 1)
        for l, b in enumerate(lm.blocks):
            qkv = b.qkv(b.ln1(h))[0, 0]  # [N, 3D]
            kmax[l] = max(kmax[l], float(qkv[:, D:2 * D].abs().max()))
            vmax[l] = max(vmax[l], float(qkv[:, 2 * D:].abs().max()))
            h = b(h, lm.mask)
kS, vS = (kmax / 127).astype(np.float32), (vmax / 127).astype(np.float32)
prow = np.zeros(D, np.float32)
prow[:L], prow[L:2 * L] = kS, vS
np.stack(lns + [prow]).astype(np.float32).tofile("params.bin")  # [19][256]
xin = x[0, :, 0, :].T.copy()  # [N, D]
xin.astype(np.float32).tofile("emb.bin")


# ---- numpy mirror of the kernel's arithmetic (int8 GEMVs, dynamic activation scales, static KV scales)
def dq(v):
    s = max(float(np.abs(v).max()) / 127.0, 1e-12)
    return np.clip(np.round(v / s), -127, 127), s


def gemv(i, v):
    Wq, s, bias = qlin[i]
    vq, vs = dq(v)
    return (Wq.astype(np.float64) @ vq) * s * vs + bias


def ln(v, gm, bt):
    m = v.mean()
    return (v - m) / np.sqrt(((v - m) ** 2).mean() + 1e-5) * gm + bt


from math import erf  # noqa: E402

gelu = np.vectorize(lambda v: 0.5 * v * (1 + erf(v / np.sqrt(2))))
Kc = np.zeros((L, H, N, DH))
Vc = np.zeros((L, H, N, DH))
mirror = []
for t in range(N):
    h = gemv(0, xin[t].astype(np.float64))
    for l in range(L):
        a = ln(h, lns[4 * l], lns[4 * l + 1])
        qkv = gemv(1 + 4 * l, a)
        q, k, v = qkv[:D], qkv[D:2 * D], qkv[2 * D:]
        Kc[l, :, t] = np.clip(np.round(k / kS[l]), -127, 127).reshape(H, DH)
        Vc[l, :, t] = np.clip(np.round(v / vS[l]), -127, 127).reshape(H, DH)
        qq, qs = dq(q)
        ctx = np.zeros(D)
        for hd in range(H):
            s = Kc[l, hd, :t + 1] @ qq[hd * DH:(hd + 1) * DH]
            p = np.floor(32767 * np.exp((s - s.max()) * qs * kS[l] / np.sqrt(DH)) + 0.5)
            ctx[hd * DH:(hd + 1) * DH] = (p @ Vc[l, hd, :t + 1]) * vS[l] / p.sum()
        h = h + gemv(2 + 4 * l, ctx)
        a = ln(h, lns[4 * l + 2], lns[4 * l + 3])
        h = h + gemv(4 + 4 * l, gelu(gemv(3 + 4 * l, a)))
    mirror.append(gemv(1 + 4 * L, ln(h, lns[-2], lns[-1])))
np.savez("ref.npz", fp32=ref_fp, mirror=np.array(mirror, np.float32))


def cos(a, b):
    return float((a * b).sum() / np.linalg.norm(a) / np.linalg.norm(b))


mi = np.array(mirror)
print(f"tiles={len(stream)} ({len(stream) * 264 * 32 / 1e6:.2f} MB)  kS={kS}  vS={vS}")
print(f"numpy int8 mirror vs FP32: cos(all)={cos(mi, ref_fp):.4f} cos(last)={cos(mi[-1], ref_fp[-1]):.4f} "
      f"top1={float((mi.argmax(1) == ref_fp.argmax(1)).mean()):.2f}")
