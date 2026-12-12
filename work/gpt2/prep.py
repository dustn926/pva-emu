"""Pack GPT-2 small (openai-community/gpt2) for the VPU decode step and build the references.

  python3 prep.py --weights model.safetensors --tokenizer tokenizer.json [--out run]
     -> run/wstream.bin run/params.bin run/emb.bin run/ref.npz

wstream.bin : T tiles of [264][32] int8 laid out as a [T/G x 264][G x 32] image (G = W_GRID = 64), raster order =
              order consumed: per layer qkv, proj, fc1, fc2, then the LM head (wte, padded to 50304 rows), then
              zero tiles up to a multiple of G. The head input is smoothed (see ALPHA below). For W [M,K] (per-output-row int8 scale), strip s (outputs
              32s..32s+31), chunk c (inputs 256c..256c+255):
                rows 0..255   : Wq[32s + j, 256c + r]   (row r, lane j)  -- transposed, as the GEMV wants
                rows 256..259 : float32 scale[32] (bytes)
                rows 260..263 : float32 bias[32]  (bytes)
params.bin  : float32 [(L+1)*5][768]: per layer ln1 g, ln1 b, ln2 g, ln2 b, [kScale, vScale, 0...];
              then ln_f g, ln_f b (smoothed), zeros
emb.bin     : float32 [N][768] token embedding + position embedding of EVAL_TEXT (teacher forcing)
ref.npz     : ids, fp32 = PyTorch FP32 logits [N][V]; mirror = numpy model of the kernel's int8 arithmetic
"""
import argparse
import math
import os

import numpy as np
import torch

import gpt2_model as gm

D, L, H, DH, DM, V = gm.D, gm.L, gm.H, gm.DH, gm.D_MLP, gm.VOCAB
VP, KCH, TM, G = 50304, 256, 32, 64

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="model.safetensors")
ap.add_argument("--tokenizer", default="tokenizer.json")
ap.add_argument("--out", default="run")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
w = gm.load_weights(a.weights)
model = gm.GPT2(w).eval()
ids = gm.tokenize(gm.EVAL_TEXT, a.tokenizer)
cal = gm.tokenize(gm.CALIB_TEXT, a.tokenizer)
N = len(ids)
assert N <= 256, N


def qrow(W):
    s = np.abs(W).max(1) / 127.0
    s[s == 0] = 1.0
    return np.clip(np.round(W / s[:, None]), -127, 127).astype(np.int8), s.astype(np.float32)


def tiles(W, b):
    Wq, s = qrow(W)
    M, K = W.shape
    out = np.zeros((M // TM, K // KCH, 264, TM), np.int8)
    for st in range(M // TM):
        for c in range(K // KCH):
            t = out[st, c]
            t[:256] = Wq[st * TM:(st + 1) * TM, c * KCH:(c + 1) * KCH].T
            t[256:260] = s[st * TM:(st + 1) * TM].view(np.int8).reshape(4, 32)
            t[260:264] = b[st * TM:(st + 1) * TM].astype(np.float32).view(np.int8).reshape(4, 32)
    return out.reshape(-1, 264, TM), (Wq, s, b.astype(np.float32))


lin = []  # (W [M, K], b) in consumption order; the LM head is appended after calibration (smoothing)
for i in range(L):
    p = f"h.{i}."
    lin += [(w[p + "attn.c_attn.weight"].T, w[p + "attn.c_attn.bias"]),
            (w[p + "attn.c_proj.weight"].T, w[p + "attn.c_proj.bias"]),
            (w[p + "mlp.c_fc.weight"].T, w[p + "mlp.c_fc.bias"]),
            (w[p + "mlp.c_proj.weight"].T, w[p + "mlp.c_proj.bias"])]
# ---- FP32 reference and calibration (static per-layer K/V scales = max |k|, |v| over CALIB_TEXT)
with torch.no_grad():
    ref_fp = model(torch.tensor(ids)).numpy()
    x = model.embed(torch.tensor(cal))
    kmax, vmax = np.zeros(L), np.zeros(L)
    Tc = x.shape[0]
    causal = torch.full((Tc, Tc), float("-inf")).triu(1)
    for l, b in enumerate(model.blocks):
        a_ = torch.nn.functional.layer_norm(x, (D,), b.ln1_w, b.ln1_b, 1e-5)
        qkv = a_ @ b.attn_w + b.attn_b
        kmax[l], vmax[l] = float(qkv[:, D:2 * D].abs().max()), float(qkv[:, 2 * D:].abs().max())
        q, k, v = (z.view(Tc, H, DH).transpose(0, 1) for z in qkv.split(D, -1))
        pr = torch.softmax(q @ k.transpose(1, 2) / 8 + causal, -1)
        x = x + (pr @ v).transpose(0, 1).reshape(Tc, D) @ b.proj_w + b.proj_b
        a_ = torch.nn.functional.layer_norm(x, (D,), b.ln2_w, b.ln2_b, 1e-5)
        x = x + gm.gelu_new(a_ @ b.fc_w + b.fc_b) @ b.fc2_w + b.fc2_b
    xf = torch.nn.functional.layer_norm(x, (D,), model.lnf_w, model.lnf_b, 1e-5).numpy()
kS, vS = (kmax / 127).astype(np.float32), (vmax / 127).astype(np.float32)

# SmoothQuant (alpha 0.5) at the LM-head input only: ln_f output has outlier channels (|x| up to ~290 vs a
# median channel max of ~1.3), which per-tensor INT8 cannot represent (top-1 vs FP32 drops to ~0.3). Divide
# ln_f gamma/beta by s per channel and multiply the head's input columns by s: exact in FP32, no kernel change.
ALPHA = 0.5
smooth = (np.maximum(np.abs(xf).max(0), 1e-5) ** ALPHA /
          np.maximum(np.abs(w["wte.weight"]).max(0), 1e-5) ** (1 - ALPHA)).astype(np.float32)
head = np.zeros((VP, D), np.float32)
head[:V] = w["wte.weight"] * smooth[None, :]
lin.append((head, np.zeros(VP, np.float32)))

stream, qlin = [], []
for W, b in lin:
    t, q = tiles(np.ascontiguousarray(W), b)
    stream.append(t)
    qlin.append(q)
stream = np.concatenate(stream)
T = len(stream)
Tp = -(-T // G) * G
stream = np.concatenate([stream, np.zeros((Tp - T, 264, TM), np.int8)])
stream.reshape(Tp // G, G, 264, TM).transpose(0, 2, 1, 3).tofile(os.path.join(a.out, "wstream.bin"))

PR = 5  # rows per params tile (P_ROWS)
P = np.zeros(((L + 1) * PR, D), np.float32)
for i in range(L):
    p = f"h.{i}."
    P[PR * i:PR * i + 4] = [w[p + "ln_1.weight"], w[p + "ln_1.bias"], w[p + "ln_2.weight"], w[p + "ln_2.bias"]]
    P[PR * i + 4, :2] = kS[i], vS[i]
P[PR * L], P[PR * L + 1] = w["ln_f.weight"] / smooth, w["ln_f.bias"] / smooth
P.tofile(os.path.join(a.out, "params.bin"))
emb = (w["wte.weight"][ids] + w["wpe.weight"][:N]).astype(np.float32)
emb.tofile(os.path.join(a.out, "emb.bin"))


# ---- numpy mirror of the kernel's arithmetic, batched over the N tokens (teacher forcing: row t only sees
# rows <= t through the causal attention, so all tokens of one layer can be processed at once)
def dq(v):  # dynamic per-row (= per token) symmetric INT8
    s = np.maximum(np.abs(v).max(-1, keepdims=True) / 127.0, 1e-12)
    return np.clip(np.round(v / s), -127, 127), s


def gemm(i, v):
    Wq, s, b = qlin[i]
    vq, vs = dq(v)
    return (vq @ Wq.T.astype(np.float64)) * s * vs + b


def ln(v, g, b):
    m = v.mean(-1, keepdims=True)
    return (v - m) / np.sqrt(((v - m) ** 2).mean(-1, keepdims=True) + 1e-5) * g + b


def gelu(v):
    return 0.5 * v * (1 + np.tanh(math.sqrt(2 / math.pi) * (v + 0.044715 * v ** 3)))


h = emb.astype(np.float64)
for l in range(L):
    qkv = gemm(4 * l, ln(h, P[PR * l], P[PR * l + 1]))
    q, k, v = qkv[:, :D], qkv[:, D:2 * D], qkv[:, 2 * D:]
    Kc = np.clip(np.round(k / kS[l]), -127, 127).reshape(N, H, DH)
    Vc = np.clip(np.round(v / vS[l]), -127, 127).reshape(N, H, DH)
    qq, qs = dq(q)
    ctx = np.zeros((N, D))
    for hd in range(H):
        s = qq[:, hd * DH:(hd + 1) * DH] @ Kc[:, hd].T  # [N, N] int scores
        s = np.where(np.tril(np.ones((N, N), bool)), s, -np.inf)
        pr = np.floor(32767 * np.exp((s - s.max(1, keepdims=True)) * qs * kS[l] / 8) + 0.5)
        ctx[:, hd * DH:(hd + 1) * DH] = (pr @ Vc[:, hd]) * vS[l] / pr.sum(1, keepdims=True)
    h = h + gemm(4 * l + 1, ctx)
    h = h + gemm(4 * l + 3, gelu(gemm(4 * l + 2, ln(h, P[PR * l + 2], P[PR * l + 3]))))
mirror = gemm(4 * L, ln(h, P[PR * L], P[PR * L + 1]))[:, :V].astype(np.float32)
np.savez(os.path.join(a.out, "ref.npz"), ids=np.array(ids), fp32=ref_fp, mirror=mirror)


def ppl(lg):
    lg = lg[:-1].astype(np.float64)
    lse = np.log(np.exp(lg - lg.max(1, keepdims=True)).sum(1)) + lg.max(1)
    return float(np.exp((lse - lg[np.arange(N - 1), ids[1:]]).mean()))


def cos(x, y):
    return float((x * y).sum() / np.linalg.norm(x) / np.linalg.norm(y))


print(f"N={N} tokens, {T} weight tiles (+{Tp - T} pad) = {Tp * 264 * 32 / 1e6:.1f} MB")
print(f"FP32 ppl {ppl(ref_fp):.2f} | int8 mirror ppl {ppl(mirror):.2f}, cos {cos(mirror, ref_fp):.4f}, "
      f"top1 agree {float((mirror.argmax(1) == ref_fp.argmax(1)).mean()):.3f}")
