"""GPU baseline for the TinyLM decode step that work/lmdec runs on the PVA (same weights, same 32-token input).

  python3 gpu_baseline.py [--device cuda|cpu|mps] [--n 32] [--iters 50] [--out gpu_baseline.json]

Variants (all batch 1, one token per step, logits checked against the FP32 window model):
  kv_eager_fp32 / kv_eager_fp16 : PyTorch eager KV-cache decode (what the PVA lmdec kernel does)
  kv_graph_fp32 / kv_graph_fp16 : same step captured as one CUDA graph (static cache of n slots + mask),
                                  removes kernel-launch overhead -- the fair "best GPU" number for a tiny model
  window_eager_fp32/fp16        : recompute the full n-token window each step (what the ONNX-path PVA model does)
Timing: CUDA events around a whole n-token decode, median over --iters runs, reported per token.
Needs work/dit/make_lm.py and make_dit.py next to this directory (../dit).
"""
import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dit"))
import make_lm as ml  # noqa: E402

D, V = 256, 512


class KVDecoder(torch.nn.Module):
    """KV-cache decode of TinyLM with a static cache of `cap` slots (shape-stable -> CUDA-graph capturable)."""

    def __init__(self, lm, cap):
        super().__init__()
        self.lm, self.cap = lm, cap
        b0 = lm.blocks[0]
        self.h, self.dh = b0.h, b0.dh
        L = len(lm.blocks)
        p = next(lm.parameters())
        self.register_buffer("K", torch.zeros(L, self.h, cap, self.dh, dtype=p.dtype, device=p.device))
        self.register_buffer("V", torch.zeros(L, self.h, cap, self.dh, dtype=p.dtype, device=p.device))
        self.register_buffer("mask", torch.full((cap,), float("-inf"), dtype=p.dtype, device=p.device))
        self.register_buffer("onehot", torch.zeros(cap, 1, dtype=p.dtype, device=p.device))

    def reset(self):
        self.K.zero_()
        self.V.zero_()
        self.mask.fill_(float("-inf"))

    def set_pos(self, t):  # host-side, outside the graph: open slot t
        self.mask[t] = 0
        self.onehot.zero_()
        self.onehot[t] = 1

    def forward(self, x):  # x: [D] embedding of the new token -> logits [V]
        lm, d = self.lm, x.shape[0]
        h = lm.inp.weight.view(d, d) @ x + lm.inp.bias
        sel = self.onehot.view(1, self.cap, 1)  # write slot t without a data-dependent index
        for l, b in enumerate(lm.blocks):
            qkv = b.qkv(b.ln1(h)).view(3, self.h, self.dh)
            q, k, v = qkv[0], qkv[1], qkv[2]
            self.K[l].mul_(1 - sel).add_(sel * k.unsqueeze(1))
            self.V[l].mul_(1 - sel).add_(sel * v.unsqueeze(1))
            s = (self.K[l] @ (q * self.dh ** -0.5).unsqueeze(-1)).squeeze(-1) + self.mask  # [h, cap]
            a = (torch.softmax(s.float(), -1).to(s.dtype).unsqueeze(1) @ self.V[l]).reshape(d)
            h = h + b.proj(a)
            h = h + b.fc2(torch.nn.functional.gelu(b.fc1(b.ln2(h))))
        return lm.head(lm.ln(h))


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()
    elif dev == "mps":
        torch.mps.synchronize()


def timed(fn, dev, iters):
    fn()  # warm-up (cuBLAS handles, allocator)
    fn()
    ts = []
    for _ in range(iters):
        if dev == "cuda":
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            fn()
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        else:
            sync(dev)
            t0 = time.perf_counter()
            fn()
            sync(dev)
            ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts), min(ts)


def cos(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--out", default="gpu_baseline.json")
    a = ap.parse_args()
    dev, n = a.device, a.n

    torch.manual_seed(0)
    lm32 = ml.TinyLM(n=n).eval()  # same seed/constructor as tiny_lm.onnx and prep.py
    emb = np.random.default_rng(42).standard_normal((V, D)).astype(np.float32) * 0.5
    x = ml.make_tokens(np.random.default_rng(1), D, n, emb)  # [1, D, 1, n]
    with torch.no_grad():
        ref = lm32(torch.from_numpy(x))[0, 0].numpy()  # FP32 CPU reference logits [n, V]
    xs = torch.from_numpy(x[0, :, 0, :].T.copy())  # [n, D]

    res = {"device": dev, "n_tokens": n, "torch": torch.__version__, "host": platform.node(), "variants": {}}
    if dev == "cuda":
        res["gpu"] = torch.cuda.get_device_name()
        try:
            res["nvpmodel"] = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:
            pass

    for dt in [torch.float32, torch.float16] if dev != "cpu" else [torch.float32]:
        tag = "fp32" if dt == torch.float32 else "fp16"
        lm = ml.TinyLM(n=n)
        lm.load_state_dict(lm32.state_dict())
        lm = lm.eval().to(dev, dt)
        xin = xs.to(dev, dt)
        dec = KVDecoder(lm, n).to(dev)

        with torch.inference_mode():
            def kv_eager(out=None):
                dec.reset()
                for t in range(n):
                    dec.set_pos(t)
                    y = dec(xin[t])
                    if out is not None:
                        out.append(y.float().cpu().numpy())

            logits = []
            kv_eager(logits)
            med, best = timed(kv_eager, dev, a.iters)
            res["variants"][f"kv_eager_{tag}"] = dict(ms_per_token=med / n, best_ms_per_token=best / n,
                                                      cos_vs_fp32=cos(np.array(logits), ref),
                                                      top1_vs_fp32=float((np.array(logits).argmax(1) == ref.argmax(1)).mean()))

            if dev == "cuda":  # one CUDA graph per decode step (static shapes; slot select / mask set outside)
                xbuf = torch.zeros(D, device=dev, dtype=dt)
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        dec.set_pos(0)
                        dec(xbuf)
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    ybuf = dec(xbuf)

                def kv_graph(out=None):
                    dec.reset()
                    for t in range(n):
                        dec.set_pos(t)
                        xbuf.copy_(xin[t])
                        g.replay()
                        if out is not None:
                            out.append(ybuf.float().cpu().numpy())

                logits = []
                kv_graph(logits)
                med, best = timed(kv_graph, dev, a.iters)
                res["variants"][f"kv_graph_{tag}"] = dict(ms_per_token=med / n, best_ms_per_token=best / n,
                                                          cos_vs_fp32=cos(np.array(logits), ref),
                                                          top1_vs_fp32=float((np.array(logits).argmax(1) == ref.argmax(1)).mean()))

            xw = torch.from_numpy(x).to(dev, dt)

            def window():
                for _ in range(n):
                    y = lm(xw)
                return y

            yw = window()[0, 0].float().cpu().numpy()
            med, best = timed(window, dev, max(5, a.iters // 5))
            res["variants"][f"window_eager_{tag}"] = dict(ms_per_token=med / n, best_ms_per_token=best / n,
                                                          cos_vs_fp32=cos(yw, ref),
                                                          top1_vs_fp32=float((yw.argmax(1) == ref.argmax(1)).mean()))

    print(f"device={dev} {res.get('gpu', '')} torch={torch.__version__} n={n}")
    for k, v in res["variants"].items():
        print(f"  {k:20s} {v['ms_per_token']:8.3f} ms/token (best {v['best_ms_per_token']:.3f})  "
              f"cos={v['cos_vs_fp32']:.5f} top1={v['top1_vs_fp32']:.2f}")
    if dev != "cuda":
        print("  (timings off-GPU are only a functional check)")
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
