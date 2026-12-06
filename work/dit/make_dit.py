"""Small flow-matching action expert (DiT-style) exported to ONNX for the PVA ONNX compiler.

PVA DLInference constraints (from pva-solutions quantize_model.py / pva-onnx-compiler):
  * exactly one graph input, >= 3 dims (it is fed as a CHW/HWC "image" tensor)
  * INT8 QDQ quantized (modelopt) -> first QuantizeLinear removed -> int8 input

So the single input packs every token of one denoising step:
  x : [1, D, 1, N]   (NCHW, feature-major)   N = 1 time token + N_CTX context tokens (VLM features) + N_ACT action tokens
Each token is already a D-dim vector (time = sinusoidal embedding, actions = zero-padded noisy
actions).  One network call = one flow-matching step; the 10-step Euler loop runs on the host.
Output: [1, 1, N, D]; velocity = tokens [1+N_CTX:], first ACT_DIM lanes (sliced on the host).
"""
import argparse
import math

import numpy as np
import torch
import torch.nn as nn

N_CTX, N_ACT, ACT_DIM = 8, 16, 7


class Block(nn.Module):
    def __init__(self, d, heads, mlp_ratio=4):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, mlp_ratio * d)
        self.fc2 = nn.Linear(mlp_ratio * d, d)

    def forward(self, x):  # x: [1, 1, N, D]  (NHWC with H=1, W=token) -- kept 4-D like Swin-T
        n, d = x.shape[2], x.shape[3]
        # torchvision-Swin attention form (the pattern pva-onnx-compiler accepts):
        # LN/MLP on the 4-D tensor, 3-D only inside attention; index q/k/v with Gather
        # (not unbind->Split/Squeeze) and pre-scale q (not divide the scores)
        y = self.ln1(x).reshape(1, n, d)
        qkv = self.qkv(y).reshape(1, n, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * (self.dh ** -0.5)
        a = torch.softmax(q.matmul(k.transpose(-2, -1)), dim=-1).matmul(v)
        x = x + self.proj(a.transpose(1, 2).reshape(1, n, d)).reshape(1, 1, n, d)
        return x + self.fc2(torch.nn.functional.gelu(self.fc1(self.ln2(x))))


class TinyDiT(nn.Module):
    def __init__(self, d=256, depth=4, heads=4):
        super().__init__()
        n = 1 + N_CTX + N_ACT
        self.inp = nn.Conv2d(d, d, 1)  # token-wise input projection, Swin-style "patch embed" on NCHW input
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(depth))
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, d)

    def forward(self, x):  # [1, D, 1, N]  (NCHW: C = feature, W = token)
        # 1x1 Conv on the NCHW input, then NHWC transpose -- the same entry pattern Swin-T uses,
        # so the graph input feeds a quantizable Conv and the compiler's CHW->HWC handling applies.
        h = self.inp(x).permute(0, 2, 3, 1)  # [1, 1, N, D]
        # no learned absolute pos-embedding Add here: a constant [1,1,N,D] Add before LayerNorm does not
        # lower in pva-onnx-compiler; token-position information is put into the input by the host instead
        for b in self.blocks:
            h = b(h)
        return self.out(self.ln(h))  # [1, 1, N, D]; host takes tokens [1+N_CTX:] (a trailing Slice does not lower)


def time_embedding(t, d):
    half = d // 2
    f = np.exp(-math.log(10000) * np.arange(half) / half)
    return np.concatenate([np.sin(t * 1000 * f), np.cos(t * 1000 * f)]).astype(np.float32)


def make_input(rng, d, t=None):
    """One realistic step input: time token, N(0,1)-ish context, noisy actions in the first ACT_DIM lanes."""
    t = rng.uniform() if t is None else t
    x = np.zeros((1, 1, 1 + N_CTX + N_ACT, d), np.float32)
    x[0, 0, 0] = time_embedding(t, d)
    x[0, 0, 1:1 + N_CTX] = rng.standard_normal((N_CTX, d)) * 0.5
    x[0, 0, 1 + N_CTX:, :ACT_DIM] = rng.standard_normal((N_ACT, ACT_DIM))
    return x.transpose(0, 3, 1, 2).copy()  # [1, D, 1, N]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=N_CTX, help="context tokens (N = 1 + ctx + 16)")
    ap.add_argument("--out", default="tiny_dit.onnx")
    a = ap.parse_args()
    N_CTX = a.ctx  # module-level constant used by TinyDiT / make_input

    torch.manual_seed(0)
    m = TinyDiT(a.d, a.depth, a.heads).eval()
    rng = np.random.default_rng(0)
    calib = np.concatenate([make_input(rng, a.d) for _ in range(32)])  # [32,1,N,D] calibration set
    test = make_input(np.random.default_rng(1), a.d, t=0.5)
    np.save(a.out.replace(".onnx", "_calib.npy"), calib)
    np.save(a.out.replace(".onnx", "_test_in.npy"), test)
    with torch.no_grad():
        np.save(a.out.replace(".onnx", "_test_ref.npy"), m(torch.from_numpy(test)).numpy())
        torch.onnx.export(m, torch.from_numpy(test), a.out, opset_version=17, dynamo=False,
                          input_names=["x"], output_names=["v"])
    nparam = sum(p.numel() for p in m.parameters())
    print(f"exported {a.out}: d={a.d} depth={a.depth} heads={a.heads} tokens={test.shape[3]} params={nparam/1e6:.2f}M")
