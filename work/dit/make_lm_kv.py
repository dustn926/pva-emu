"""One KV-cache decode step of TinyLM, packed into the single PVA input.

input  x : [1, D, 1, T]   T = 1 + 2*L*C tokens:  [new token | K_0 cache (C) | V_0 cache (C) | K_1 | V_1 | ...]
           (caches hold per-layer K and V, stored head-major: the C x D region is [h, C, dh] in memory order)
output   : [1, 1, 1, V]   logits of the new token  (the new k/v rows are not returned: single output)
Attention for the new token: q [1,h,1,dh] against K = [cache ; k_new] [1,h,C+1,dh]  (a GEMV-shaped decode step).
"""
import argparse

import numpy as np
import torch
import torch.nn as nn

import make_lm as ml


class TinyLMDecode(nn.Module):
    def __init__(self, lm, cache, nocat=False):
        super().__init__()
        self.lm, self.C, self.nocat = lm, cache, nocat

    def forward(self, x):  # [1, D, 1, T]
        t = x.permute(0, 2, 3, 1)  # [1, 1, T, D] (Swin-style NHWC)
        lm, C = self.lm, self.C
        h = lm.inp(t[:, :, 0:1].permute(0, 3, 1, 2)).permute(0, 2, 3, 1)  # new token: [1, 1, 1, D]
        d = h.shape[3]
        for l, b in enumerate(lm.blocks):
            kc = t[:, :, 1 + 2 * l * C: 1 + (2 * l + 1) * C]  # [1, 1, C, D]
            vc = t[:, :, 1 + (2 * l + 1) * C: 1 + (2 * l + 2) * C]
            qkv = b.qkv(b.ln1(h).reshape(1, 1, d)).reshape(1, 1, 3, b.h, b.dh).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]  # [1, h, 1, dh]
            if self.nocat:  # host stores K^T as [h, dh, C]: no Concat, no Transpose; new token not attended
                Kt, V = kc.reshape(1, b.h, b.dh, C), vc.reshape(1, b.h, C, b.dh)
            else:  # cache region stored head-major by the host -> plain reshape, no transpose (unsupported)
                Kt = torch.cat([kc.reshape(1, b.h, C, b.dh), k], dim=2).transpose(-2, -1)  # [1, h, dh, C+1]
                V = torch.cat([vc.reshape(1, b.h, C, b.dh), v], dim=2)
            a = torch.softmax((q * (b.dh ** -0.5)).matmul(Kt), dim=-1).matmul(V)
            h = h + b.proj(a.transpose(1, 2).reshape(1, 1, d)).reshape(1, 1, 1, d)
            h = h + b.fc2(torch.nn.functional.gelu(b.fc1(b.ln2(h))))
        return lm.head(lm.ln(h))  # [1, 1, 1, V]


def build_input(lm, seq, C, nocat=False):
    """Run the window model's layers on seq[:C] (fp32) to get real K/V caches, then pack [new | caches]."""
    with torch.no_grad():
        x = torch.from_numpy(seq)  # [1, D, 1, C+1]
        h = lm.inp(x).permute(0, 2, 3, 1)[:, :, :C]  # prefix tokens [1,1,C,D]
        d, parts = h.shape[3], [seq[..., C:C + 1]]
        mask = torch.triu(torch.full((1, lm.blocks[0].h, C, C), -100.0), diagonal=1)
        for b in lm.blocks:
            qkv = b.qkv(b.ln1(h).reshape(1, C, d)).reshape(1, C, 3, d)
            hm = lambda r: r.reshape(C, b.h, b.dh).permute(1, 0, 2).reshape(C, d)  # head-major rows [h, C, dh]
            hmT = lambda r: r.reshape(C, b.h, b.dh).permute(1, 2, 0).reshape(C, d)  # [h, dh, C]
            parts += [(hmT if nocat else hm)(qkv[0, :, 1]).T[None, :, None, :].numpy(), hm(qkv[0, :, 2]).T[None, :, None, :].numpy()]
            h = ml.CausalBlock.forward(b, h, mask)
        return np.concatenate(parts, axis=3).astype(np.float32)  # [1, D, 1, 1+2LC]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=int, default=31)
    ap.add_argument("--nocat", action="store_true")
    ap.add_argument("--out", default="tiny_lm_kv.onnx")
    a = ap.parse_args()
    torch.manual_seed(0)
    lm = ml.TinyLM(n=32).eval()  # same weights as tiny_lm.onnx (same seed/constructor)
    m = TinyLMDecode(lm, a.cache, a.nocat).eval()
    emb = np.random.default_rng(42).standard_normal((512, 256)).astype(np.float32) * 0.5
    rng = np.random.default_rng(0)
    calib = np.concatenate([build_input(lm, ml.make_tokens(rng, 256, a.cache + 1, emb), a.cache, a.nocat) for _ in range(32)])
    seq = ml.make_tokens(np.random.default_rng(1), 256, a.cache + 1, emb)
    test = build_input(lm, seq, a.cache, a.nocat)
    if a.cache + 1 == 32 and not a.nocat:  # sanity: decode step == last position of the full-window model (fp32)
        with torch.no_grad():
            full = lm(torch.from_numpy(seq))[0, 0, -1].numpy()
            step = m(torch.from_numpy(test))[0, 0, 0].numpy()
        print(f"decode-vs-window max|d| = {np.abs(full - step).max():.2e}")
    base = a.out.replace(".onnx", "")
    np.save(f"{base}_calib.npy", calib)
    np.save(f"{base}_test_in.npy", test)
    with torch.no_grad():
        np.save(f"{base}_test_ref.npy", m(torch.from_numpy(test)).numpy())
        torch.onnx.export(m, torch.from_numpy(test), a.out, opset_version=17, dynamo=False,
                          input_names=["x"], output_names=["logits"])
    print(f"exported {a.out}: cache={a.cache} input tokens={test.shape[3]}")
