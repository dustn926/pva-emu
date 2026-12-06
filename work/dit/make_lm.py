"""Small decoder-only LM for the PVA ONNX compiler, following the rules found with make_dit.py.

mode "window": causal LM over a fixed window of N tokens (no KV cache; recomputes the window each step).
  input  x : [1, D, 1, N]  token embeddings (+ position info) built on the host (embedding lookup = host Gather)
  output   : [1, 1, N, V]  logits for every position; host reads the last one
mode "kv":   one decode step with a KV cache packed into the single input (see LMDecode).

Causal mask = constant added to the attention scores, the same pattern as Swin-T's relative-position bias.
"""
import argparse

import numpy as np
import torch
import torch.nn as nn

import make_dit as md


class CausalBlock(md.Block):
    def forward(self, x, mask):  # x: [1, 1, N, D]
        n, d = x.shape[2], x.shape[3]
        y = self.ln1(x).reshape(1, n, d)
        qkv = self.qkv(y).reshape(1, n, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * (self.dh ** -0.5)
        s = q.matmul(k.transpose(-2, -1)) + mask  # [1, h, N, N] + [1, h, N, N]
        a = torch.softmax(s, dim=-1).matmul(v)
        x = x + self.proj(a.transpose(1, 2).reshape(1, n, d)).reshape(1, 1, n, d)
        return x + self.fc2(torch.nn.functional.gelu(self.fc1(self.ln2(x))))


class TinyLM(nn.Module):
    def __init__(self, d=256, depth=4, heads=4, vocab=512, n=32):
        super().__init__()
        self.inp = nn.Conv2d(d, d, 1)
        self.blocks = nn.ModuleList(CausalBlock(d, heads) for _ in range(depth))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)
        # -100 like torchvision Swin's shifted-window mask (finite: survives INT8 calibration).
        # Shape [1, heads, N, N] (per-head, like Swin's relative-position bias): the compiler's fused
        # MHSA rejects a broadcast [1, 1, N, N] bias ("Unsupported bias shape for PVA MHSA").
        self.register_buffer("mask", torch.triu(torch.full((1, heads, n, n), -100.0), diagonal=1))

    def forward(self, x):  # [1, D, 1, N]
        h = self.inp(x).permute(0, 2, 3, 1)  # [1, 1, N, D]
        for b in self.blocks:
            h = b(h, self.mask)
        return self.head(self.ln(h))  # [1, 1, N, V]


def make_tokens(rng, d, n, emb):
    """Embedded random token sequence with sinusoidal positions, as NCHW [1, D, 1, N]."""
    ids = rng.integers(0, emb.shape[0], n)
    pos = np.stack([md.time_embedding(i / n, d) for i in range(n)]) * 0.1
    x = emb[ids] + pos
    return x.T[None, :, None, :].astype(np.float32).copy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--out", default="tiny_lm.onnx")
    a = ap.parse_args()

    torch.manual_seed(0)
    m = TinyLM(a.d, a.depth, a.heads, a.vocab, a.n).eval()
    emb = np.random.default_rng(42).standard_normal((a.vocab, a.d)).astype(np.float32) * 0.5  # host-side table
    rng = np.random.default_rng(0)
    calib = np.concatenate([make_tokens(rng, a.d, a.n, emb) for _ in range(32)])
    test = make_tokens(np.random.default_rng(1), a.d, a.n, emb)
    base = a.out.replace(".onnx", "")
    np.save(f"{base}_calib.npy", calib)
    np.save(f"{base}_test_in.npy", test)
    with torch.no_grad():
        np.save(f"{base}_test_ref.npy", m(torch.from_numpy(test)).numpy())
        torch.onnx.export(m, torch.from_numpy(test), a.out, opset_version=17, dynamo=False,
                          input_names=["x"], output_names=["logits"])
    nparam = sum(p.numel() for p in m.parameters())
    print(f"exported {a.out}: d={a.d} depth={a.depth} heads={a.heads} vocab={a.vocab} window={a.n} params={nparam/1e6:.2f}M")
