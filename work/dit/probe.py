"""Single-op probe networks (same entry/exit as TinyDiT) to find which op PVA computes differently.
  python3 probe.py <variant> [--n TOKENS]   variants: proj, ln, mlp, attn, attn_nosm, block
Writes probe_<variant>[_nN].onnx + _calib/_test_in/_test_ref .npy (same file contract as make_dit.py).
"""
import argparse

import numpy as np
import torch
import torch.nn as nn

import make_dit as md


class Probe(nn.Module):
    def __init__(self, variant, d=256, heads=4):
        super().__init__()
        self.v = variant
        self.inp = nn.Conv2d(d, d, 1)
        self.blk = md.Block(d, heads)
        self.out = nn.Linear(d, d)

    def forward(self, x):
        h = self.inp(x).permute(0, 2, 3, 1)  # [1,1,N,D]
        b, n, d = self.blk, h.shape[2], h.shape[3]
        if self.v == "ln":
            h = b.ln1(h)
        elif self.v == "mlp":
            h = h + b.fc2(torch.nn.functional.gelu(b.fc1(b.ln2(h))))
        elif self.v in ("attn", "attn_nosm"):
            y = b.ln1(h).reshape(1, n, d)
            qkv = b.qkv(y).reshape(1, n, 3, b.h, b.dh).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            s = (q * (b.dh ** -0.5)).matmul(k.transpose(-2, -1))
            p = torch.softmax(s, dim=-1) if self.v == "attn" else s * 0.05
            h = h + b.proj(p.matmul(v).transpose(1, 2).reshape(1, n, d)).reshape(1, 1, n, d)
        elif self.v == "block":
            h = b(h)
        return self.out(h)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("variant")
    ap.add_argument("--n", type=int, default=1 + md.N_CTX + md.N_ACT)
    a = ap.parse_args()
    md.N_ACT = a.n - 1 - md.N_CTX
    name = f"probe_{a.variant}" + (f"_n{a.n}" if a.n != 25 else "")
    torch.manual_seed(0)
    m = Probe(a.variant).eval()
    rng = np.random.default_rng(0)
    calib = np.concatenate([md.make_input(rng, 256) for _ in range(32)])
    test = md.make_input(np.random.default_rng(1), 256, t=0.5)
    np.save(f"{name}_calib.npy", calib)
    np.save(f"{name}_test_in.npy", test)
    with torch.no_grad():
        np.save(f"{name}_test_ref.npy", m(torch.from_numpy(test)).numpy())
        torch.onnx.export(m, torch.from_numpy(test), f"{name}.onnx", opset_version=17, dynamo=False,
                          input_names=["x"], output_names=["v"])
    print(name)
