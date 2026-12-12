"""GPU baseline for the GPT-2 small decode that work/gpt2 runs on the PVA (same weights, same 254-token text,
teacher forcing, batch 1, one token per step).

  python3 gpu_baseline_gpt2.py --weights model.safetensors --tokenizer tokenizer.json [--device cuda] [--iters 20]

Variants (logits checked against the FP32 full forward pass: top-1 agreement, perplexity):
  kv_eager_fp32 / kv_eager_fp16 : PyTorch eager static-KV-cache decode (gpt2_model.GPT2.step)
  kv_graph_fp32 / kv_graph_fp16 : the same step captured as one CUDA graph (static cache of 256 slots + mask)
  hf_eager_fp32 / hf_eager_fp16 : transformers GPT2LMHeadModel with past_key_values (if transformers is installed)
Timing: CUDA events around the whole N-token decode, median over --iters runs, reported per token.
"""
import argparse
import json
import platform
import statistics
import subprocess
import time

import numpy as np
import torch

import gpt2_model as gm


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def timed(fn, dev, iters):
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
            ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts), min(ts)


def metrics(lg, ref, ids):
    lg = lg.astype(np.float64)
    n = lg.shape[0]
    lse = np.log(np.exp(lg - lg.max(1, keepdims=True)).sum(1)) + lg.max(1)
    ppl = float(np.exp((lse[:-1] - lg[np.arange(n - 1), ids[1:n]]).mean()))
    return dict(top1_agree=float((lg.argmax(1) == ref.argmax(1)).mean()), ppl=ppl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="model.safetensors")
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out", default="gpu_baseline_gpt2.json")
    a = ap.parse_args()
    dev = a.device
    w = gm.load_weights(a.weights)
    ids = np.array(gm.tokenize(gm.EVAL_TEXT, a.tokenizer))
    n = len(ids)
    ref_model = gm.GPT2(w).eval()
    with torch.no_grad():
        ref = ref_model(torch.from_numpy(ids)).numpy()
    res = dict(device=dev, torch=torch.__version__, host=platform.node(), n_tokens=n,
               fp32_ppl=metrics(ref, ref, ids)["ppl"], variants={})
    if dev == "cuda":
        res["gpu"] = torch.cuda.get_device_name()
        try:
            res["nvpmodel"] = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True).stdout.strip()
        except OSError:
            pass
    print(f"device={dev} {res.get('gpu', '')} torch={torch.__version__} N={n} FP32 ppl {res['fp32_ppl']:.2f}")

    def report(name, med, best, lg):
        m = metrics(lg, ref, ids)
        res["variants"][name] = dict(ms_per_token=med / n, best_ms_per_token=best / n, **m)
        print(f"  {name:15s} {med / n:7.3f} ms/token (best {best / n:.3f})  top1 agree {m['top1_agree']:.3f}  "
              f"ppl {m['ppl']:.2f}")

    for tag, dt in [("fp32", torch.float32), ("fp16", torch.float16)]:
        if dt == torch.float16 and dev == "cpu":
            continue
        m = gm.GPT2(w).eval().to(dev, dt)
        with torch.no_grad():
            x = m.embed(torch.from_numpy(ids).to(dev))  # [N, D] inputs (wte + wpe), precomputed like on the PVA
            out = torch.zeros(n, gm.VOCAB, device=dev, dtype=dt)

            def eager():
                m.reset()
                for t in range(n):
                    m.set_pos(t)
                    out[t] = m.step(x[t])

            med, best = timed(eager, dev, a.iters)
            report(f"kv_eager_{tag}", med, best, out.float().cpu().numpy())

            if dev == "cuda":
                xin = torch.zeros(gm.D, device=dev, dtype=dt)
                m.reset()
                m.set_pos(0)
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        m.step(xin)
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    gout = m.step(xin)

                def graph():
                    m.reset()
                    for t in range(n):
                        m.set_pos(t)
                        xin.copy_(x[t])
                        g.replay()
                        out[t] = gout

                med, best = timed(graph, dev, a.iters)
                report(f"kv_graph_{tag}", med, best, out.float().cpu().numpy())

    try:
        from transformers import GPT2LMHeadModel
    except ImportError:
        GPT2LMHeadModel = None
    if GPT2LMHeadModel is not None:
        for tag, dt in [("fp32", torch.float32), ("fp16", torch.float16)]:
            if dt == torch.float16 and dev == "cpu":
                continue
            hf = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", torch_dtype=dt).eval().to(dev)
            tid = torch.from_numpy(ids).to(dev)
            out = torch.zeros(n, gm.VOCAB, device=dev, dtype=dt)
            with torch.no_grad():
                def hf_eager():
                    past = None
                    for t in range(n):
                        o = hf(tid[t:t + 1].view(1, 1), past_key_values=past, use_cache=True)
                        past = o.past_key_values
                        out[t] = o.logits[0, -1]

                med, best = timed(hf_eager, dev, max(3, a.iters // 4))
            report(f"hf_eager_{tag}", med, best, out.float().cpu().numpy())

    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
