"""Minimal GPT-2 (openai-community/gpt2, 124M) in PyTorch, loaded from model.safetensors, plus the test texts.

Used by prep.py (FP32 reference logits, KV-cache calibration) and gpu_baseline_gpt2.py (static-cache decode
that can be captured as a CUDA graph). Matches transformers' GPT2LMHeadModel (gelu_new, LayerNorm eps 1e-5,
tied LM head); gpu_baseline_gpt2.py checks that against transformers when it is installed.

Weights: hf download openai-community/gpt2 model.safetensors tokenizer.json  (or --weights / --tokenizer)
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

D, L, H, DH, D_MLP, VOCAB = 768, 12, 12, 64, 3072, 50257

# Test texts (written for this experiment). EVAL is decoded token by token (teacher forcing); CALIB only sets
# the static per-layer KV-cache scales.
EVAL_TEXT = (
    "A small robot arm sits on a workbench next to a camera and a laptop. Every few hundred milliseconds the "
    "camera takes a picture, a vision model turns the picture into a short list of features, and a language "
    "model reads those features together with a written instruction such as pick up the red block and place it "
    "in the bowl. The language model then predicts the next motion of the arm, one small step at a time. "
    "Because the arm keeps moving while the model thinks, the whole loop has to finish quickly, and the "
    "computer that runs it has to fit inside the robot and run on a battery. Engineers therefore try to split "
    "the work across every processor on the board: the graphics processor handles the largest networks, while "
    "smaller accelerators take over image filtering, feature tracking, or parts of the decision step. Moving "
    "work between processors is not free, however. Each one has its own memory layout, its own compiler, and "
    "its own limits on which operations it can run, so a model that is easy to run on one chip may need to be "
    "rewritten by hand for another. The question is whether the time saved on the graphics processor is worth "
    "the effort of rewriting the model, and whether the smaller chip can finish its share of the work before "
    "the next picture arrives."
)
CALIB_TEXT = (
    "The weather in the mountains changed quickly that afternoon. Clouds rolled over the ridge, the wind picked "
    "up, and the hikers decided to turn back before the trail became slippery. On the way down they passed a "
    "small lake, a wooden bridge, and a field of tall grass where a few sheep were grazing. When they reached "
    "the village, the bakery was still open, so they bought bread and cheese and sat by the window to watch the "
    "rain. Later that evening the storm passed, the sky cleared, and the stars came out over the valley. "
    "In the city, meanwhile, the evening train was running late. Commuters checked their phones, read the news, "
    "and talked about the football match, the price of groceries, and the new library that had opened near the "
    "river. A teacher graded homework, a student practiced the piano, and a programmer fixed a bug that had "
    "crashed the server twice that week. The report listed three causes, two possible fixes, and one open "
    "question about the database. Numbers such as 42, 1024, and 3.14 appeared in the logs, along with dates, "
    "names of functions, and long lines of error messages that nobody wanted to read."
)


def load_weights(path):
    from safetensors.numpy import load_file

    return load_file(path)


def tokenize(text, tokenizer_json):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(tokenizer_json).encode(text).ids


def gelu_new(x):
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


class GPT2(torch.nn.Module):
    """GPT-2 small. forward(ids) = full causal pass; step(x) = one-token decode with a static KV cache of
    `cap` slots (slot selection by a one-hot vector and a mask, so the step is shape-stable for CUDA graphs)."""

    def __init__(self, w, cap=256):
        super().__init__()
        t = lambda k: torch.nn.Parameter(torch.from_numpy(np.ascontiguousarray(w[k])), requires_grad=False)
        self.wte, self.wpe = t("wte.weight"), t("wpe.weight")
        self.lnf_w, self.lnf_b = t("ln_f.weight"), t("ln_f.bias")
        self.blocks = torch.nn.ModuleList()
        for i in range(L):
            b = torch.nn.Module()
            for name, key in [("ln1_w", "ln_1.weight"), ("ln1_b", "ln_1.bias"), ("ln2_w", "ln_2.weight"),
                              ("ln2_b", "ln_2.bias"), ("attn_w", "attn.c_attn.weight"), ("attn_b", "attn.c_attn.bias"),
                              ("proj_w", "attn.c_proj.weight"), ("proj_b", "attn.c_proj.bias"),
                              ("fc_w", "mlp.c_fc.weight"), ("fc_b", "mlp.c_fc.bias"),
                              ("fc2_w", "mlp.c_proj.weight"), ("fc2_b", "mlp.c_proj.bias")]:
                setattr(b, name, t(f"h.{i}.{key}"))  # Conv1D weights are [in, out]: y = x @ W + b
            self.blocks.append(b)
        self.cap = cap
        self.register_buffer("K", torch.zeros(L, H, cap, DH))
        self.register_buffer("V", torch.zeros(L, H, cap, DH))
        self.register_buffer("mask", torch.full((cap,), float("-inf")))
        self.register_buffer("onehot", torch.zeros(cap, 1))

    def embed(self, ids, pos0=0):  # ids: LongTensor [T] -> [T, D]
        return self.wte[ids] + self.wpe[pos0:pos0 + ids.shape[0]]

    def forward(self, ids):  # [T] -> logits [T, VOCAB]
        x = self.embed(ids)
        T = x.shape[0]
        causal = torch.full((T, T), float("-inf"), device=x.device, dtype=x.dtype).triu(1)
        for b in self.blocks:
            a = F.layer_norm(x, (D,), b.ln1_w, b.ln1_b, 1e-5)
            q, k, v = (a @ b.attn_w + b.attn_b).split(D, dim=-1)
            q, k, v = (z.view(T, H, DH).transpose(0, 1) for z in (q, k, v))
            p = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(DH) + causal, dim=-1)
            x = x + ((p @ v).transpose(0, 1).reshape(T, D) @ b.proj_w + b.proj_b)
            a = F.layer_norm(x, (D,), b.ln2_w, b.ln2_b, 1e-5)
            x = x + gelu_new(a @ b.fc_w + b.fc_b) @ b.fc2_w + b.fc2_b
        return F.layer_norm(x, (D,), self.lnf_w, self.lnf_b, 1e-5) @ self.wte.T

    # ---- static-cache decode (host sets the slot with set_pos before each step)
    def reset(self):
        self.K.zero_()
        self.V.zero_()
        self.mask.fill_(float("-inf"))

    def set_pos(self, t):
        self.mask[t] = 0
        self.onehot.zero_()
        self.onehot[t] = 1

    def step(self, x):  # x: [D] embedding (wte + wpe) of the new token -> logits [VOCAB]
        sel = self.onehot.view(1, self.cap, 1)
        for l, b in enumerate(self.blocks):
            a = F.layer_norm(x, (D,), b.ln1_w, b.ln1_b, 1e-5)
            q, k, v = (a @ b.attn_w + b.attn_b).view(3, H, 1, DH)
            self.K[l].mul_(1 - sel).add_(sel * k)
            self.V[l].mul_(1 - sel).add_(sel * v)
            s = (q @ self.K[l].transpose(1, 2)).squeeze(1) / math.sqrt(DH) + self.mask  # [H, cap]
            o = (torch.softmax(s, -1).unsqueeze(1) @ self.V[l]).reshape(D)
            x = x + o @ b.proj_w + b.proj_b
            a = F.layer_norm(x, (D,), b.ln2_w, b.ln2_b, 1e-5)
            x = x + gelu_new(a @ b.fc_w + b.fc_b) @ b.fc2_w + b.fc2_b
        return F.layer_norm(x, (D,), self.lnf_w, self.lnf_b, 1e-5) @ self.wte.T
