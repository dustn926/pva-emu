"""GPU baseline for the vision encoder run on the PVA (torchvision swin_t, IMAGENET1K_V1 = the ONNX model zoo
swin_t_Opset18 weights), batch 1, 224x224, daisy.jpg with the same preprocessing as vision.py.

  python3 gpu_baseline_vision.py [--device cuda|cpu|mps] [--weights swin_t_weights.pth] [--iters 200]

Variants: eager_fp32 / eager_fp16 / graph_fp32 / graph_fp16 (one forward captured as a CUDA graph).
Timing: CUDA events around one forward, median and best over --iters. Logits checked against FP32 (top-1/top-5, cos).
--weights: a state_dict saved on a machine with internet (torchvision.models.swin_t(weights="IMAGENET1K_V1")).
"""
import argparse
import json
import platform
import statistics
import subprocess
import time

import numpy as np
import torch
import torchvision
from PIL import Image


def imagenet_normalize(path, h=224, w=224):
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = Image.open(path).convert("RGB").resize((w, h))
    return (np.float32(img) / 255 - mean) / std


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
    ap.add_argument("--weights", default="swin_t_weights.pth")
    ap.add_argument("--image", default="daisy.jpg")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--out", default="gpu_baseline_vision.json")
    a = ap.parse_args()
    dev = a.device

    m32 = torchvision.models.swin_t()
    m32.load_state_dict(torch.load(a.weights, map_location="cpu"))
    m32.eval()
    x = torch.from_numpy(imagenet_normalize(a.image).transpose(2, 0, 1)[None].copy())
    with torch.no_grad():
        ref = m32(x).numpy().ravel()
    rtop5 = np.argsort(-ref)[:5]

    res = dict(device=dev, torch=torch.__version__, torchvision=torchvision.__version__, host=platform.node(),
               model="swin_t", params=sum(p.numel() for p in m32.parameters()), top5_fp32_cpu=rtop5.tolist(),
               variants={})
    if dev == "cuda":
        res["gpu"] = torch.cuda.get_device_name()
        try:
            res["nvpmodel"] = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True).stdout.strip()
        except OSError:
            pass
    print(f"device={dev} {res.get('gpu', '')} torch={torch.__version__} swin_t FP32(cpu) top5={rtop5.tolist()}")

    def check(out):
        o = out.float().cpu().numpy().ravel()
        cos = float(o @ ref / np.linalg.norm(o) / np.linalg.norm(ref))
        t5 = np.argsort(-o)[:5]
        return cos, int(t5[0] == rtop5[0]), len(set(t5) & set(rtop5))

    for tag, dt in [("fp32", torch.float32), ("fp16", torch.float16)]:
        if dt == torch.float16 and dev == "cpu":
            continue
        m = torchvision.models.swin_t()
        m.load_state_dict(m32.state_dict())
        m = m.eval().to(dev, dt)
        xin = x.to(dev, dt)
        with torch.no_grad():
            c, t1, t5 = check(m(xin))
            med, best = timed(lambda: m(xin), dev, a.iters)
            res["variants"][f"eager_{tag}"] = dict(ms=med, best_ms=best, cos=c, top1_same=t1, top5_overlap=t5)
            print(f"  eager_{tag:4s} {med:7.3f} ms (best {best:.3f})  cos={c:.5f} top1 same={t1} top5 {t5}/5")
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
                c, t1, t5 = check(gout)
                med, best = timed(g.replay, dev, a.iters)
                res["variants"][f"graph_{tag}"] = dict(ms=med, best_ms=best, cos=c, top1_same=t1, top5_overlap=t5)
                print(f"  graph_{tag:4s} {med:7.3f} ms (best {best:.3f})  cos={c:.5f} top1 same={t1} top5 {t5}/5")

    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
