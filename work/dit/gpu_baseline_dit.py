"""GPU baseline for one flow-matching step of the tiny DiT that dit_runner runs on the PVA
(same weights: make_dit.TinyDiT with torch.manual_seed(0); same input: tiny_dit_n32_test_in.npy).

  python3 gpu_baseline_dit.py [--device cuda|cpu|mps] [--name tiny_dit_n32] [--iters 200] [--out gpu_baseline_dit.json]

Variants (batch 1, N tokens, output checked against the FP32 reference tiny_dit_n32_test_ref.npy):
  eager_fp32 / eager_fp16 : PyTorch eager forward
  graph_fp32 / graph_fp16 : the forward captured as one CUDA graph (removes kernel-launch overhead)
Timing: CUDA events around one forward (= one denoising step), median and best over --iters runs.
A full action chunk is 10 Euler steps = 10 forwards.
"""
import argparse
import json
import platform
import statistics
import subprocess
import time

import numpy as np
import torch

import make_dit as md


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()
    elif dev == "mps":
        torch.mps.synchronize()


def timed(fn, dev, iters):
    for _ in range(10):
        fn()
    sync(dev)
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
            t0 = time.perf_counter()
            fn()
            sync(dev)
            ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts), min(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--name", default="tiny_dit_n32")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--out", default="gpu_baseline_dit.json")
    a = ap.parse_args()
    dev = a.device

    x = np.load(f"{a.name}_test_in.npy")  # [1, D, 1, N]
    ref = np.load(f"{a.name}_test_ref.npy")  # [1, 1, N, D]
    D, N = x.shape[1], x.shape[3]
    md.N_CTX = N - 1 - md.N_ACT
    torch.manual_seed(0)
    m32 = md.TinyDiT(D, 4, 4).eval()
    act = slice(1 + md.N_CTX, N)

    def cos(out):  # velocity tokens, first ACT_DIM lanes (what the action expert uses), and all N x D
        o, r = out.reshape(N, D), ref.reshape(N, D)
        f = lambda p, q: float(p.ravel() @ q.ravel() / (np.linalg.norm(p) * np.linalg.norm(q)))
        return f(o[act, :md.ACT_DIM], r[act, :md.ACT_DIM]), f(o, r)

    res = dict(device=dev, torch=torch.__version__, host=platform.node(), name=a.name, tokens=N, d=D,
               params=sum(p.numel() for p in m32.parameters()), variants={})
    if dev == "cuda":
        res["gpu"] = torch.cuda.get_device_name()
        try:
            res["nvpmodel"] = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True).stdout.strip()
        except OSError:
            pass
    print(f"device={dev} {res.get('gpu', '')} torch={torch.__version__} N={N} D={D}")

    for tag, dt in [("fp32", torch.float32), ("fp16", torch.float16)]:
        if dt == torch.float16 and dev == "cpu":
            continue
        m = md.TinyDiT(D, 4, 4).eval()
        m.load_state_dict(m32.state_dict())
        m = m.to(dev, dt)
        xin = torch.from_numpy(x).to(dev, dt)
        with torch.no_grad():
            out = m(xin)
            sync(dev)
            cv, ca = cos(out.float().cpu().numpy())
            med, best = timed(lambda: m(xin), dev, a.iters)
            res["variants"][f"eager_{tag}"] = dict(ms_per_step=med, best_ms_per_step=best, cos_velocity=cv, cos_all=ca)
            print(f"  eager_{tag:4s}  {med:7.3f} ms/step (best {best:.3f})  cos velocity={cv:.5f} all={ca:.5f}")
            if dev == "cuda":
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        m(xin)
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    gout = m(xin)
                g.replay()
                torch.cuda.synchronize()
                cv, ca = cos(gout.float().cpu().numpy())
                med, best = timed(g.replay, dev, a.iters)
                res["variants"][f"graph_{tag}"] = dict(ms_per_step=med, best_ms_per_step=best, cos_velocity=cv,
                                                       cos_all=ca)
                print(f"  graph_{tag:4s}  {med:7.3f} ms/step (best {best:.3f})  cos velocity={cv:.5f} all={ca:.5f}")

    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
