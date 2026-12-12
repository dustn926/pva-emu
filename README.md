# PVA on Jetson Orin: hand-written VPU kernels for VLA decode

Study of running VLA parts (LM decode, action expert) on the Orin PVA vs the GPU, **measured on a real
Jetson AGX Orin**. The PVA SDK's VPU compiler (NVVPU) is x86_64-only and the Jetson ships only the cuPVA
runtime, so VPU apps are cross-built in an x86 Docker image (Rosetta on Apple Silicon) and run on the Orin.

## Layout
- `Dockerfile` — image `pva-sdk:2.10` (≈0.9 GB): PVA SDK 2.10.1 (NVVPU compiler, L4T cross libs, no EMU) and
  aarch64 cross gcc. `Dockerfile.onnx` — `pva-sdk-onnx:2.10` on top of it with CUDA 12.6 (+ aarch64 cross
  cudart/nvcc), LLVM 17 and the ONNX quantization packages, only for the PVA Solutions ONNX path (`work/dit`).
- Docker volume `pva-src` → `/src/pva-solutions`: PVA Solutions v0.6.0 (+ CV-CUDA/NVCV) for the ONNX path; a Linux
  volume because macOS' case-insensitive FS breaks the CV-CUDA checkout. Its `samples/deep_learning/CMakeLists.txt`
  has one added line, `add_subdirectory(/work/dit/runner ${CMAKE_CURRENT_BINARY_DIR}/dit_runner)`.
- `downloads/pva-sdk-2.10-local_2.10.1_all.deb` — SDK installer (public NVIDIA Artifactory, sha256 0838234…67a6;
  not in git). Also the source of the arm64 cuPVA 2.10 runtime that `work/orin.sh` deploys.
- `work/orin.sh` — cross-build / deploy / run the VPU apps on the Orin.
- `work/gemv`, `work/attn` — hand-written VPU kernel building blocks; `work/gpt2` — GPT-2 small (124M, pretrained)
  KV-cache decode as one hand-written VPU program per token. `work/dit` — tiny DiT action expert run through PVA
  Solutions DLInference (ONNX path). `work/vision` — vision encoder (Swin-T) on the same path.

## Usage
```bash
docker build --platform linux/amd64 -t pva-sdk:2.10 .      # once
work/orin.sh build                  # gemv attn gpt2 -> work/<app>/build_l4t (PVA_BUILD_MODE=L4T, GEN2 = Orin)
work/orin.sh deploy                 # runtime + binaries + check scripts -> jetson:~/data/pva-run/<app>
work/orin.sh run gemv '$PY check.py gen 512 256 && ./gemv -w wt_s8.bin -x x_s8.bin -o y_s32.bin -M 512 -K 256 -r 200 && $PY check.py cmp 512'
```
`HOST` (default `jetson`) and `IMAGE` (default `pva-sdk:2.10`) override the target and image; `$PY` is the
Orin's `~/data/af-venv` python (numpy). Thor would be `PVA_GEN=GEN3`.

Orin setup facts (AGX Orin, JetPack R39.2): no root needed. The Orin has cuPVA 2.9 only, so the 2.10 runtime
goes to `~/data/pva-run/lib` (`LD_LIBRARY_PATH`); VPU app authentication (allowlist) is off by default on
JetPack; the user must be in the `video` group (`/dev/nvhost-ctrl-pva0`). The PVA clock follows nvpmodel:
PVA0 VPS max 307 MHz (15W), **512 MHz (30W, 30W_16SM)**, 704 MHz (50W), uncapped (MAXN).

Gotcha: NVVPU configure needs `python3-pyelftools`.

## Hand-written INT8 GEMV VPU kernel (`work/gemv/`)

First building block for KV-cache LM decode, which the ONNX compiler cannot express.
`y[M] (int32) = W[M,K] (int8) · x[K] (int8)`.

- Layout: W is stored transposed in DRAM (`Wt[K][M]`, done once offline). A raster data flow
  (RDF, double-buffered) streams `Wt` in strips of `TILE_M=32` outputs × K rows into VMEM A.
- Compute (outer product, no horizontal reduction): per strip, for k in 0..K-1
  `vchar_dvshortx_load` (32 int8 → int16) then `dvmaddhw(w, x[k], lo, hi, …, pred=k!=0)`
  (int16 × scalar → two 16-lane int32 accumulators). Output goes through a second RDF.
- Gotcha: `dvmaddhw` keeps the int32 accumulators split into even|odd lanes; storing with
  `vstore` gives `[0,2,4,…,14,1,3,…]`. Use **`vstore_i`** (interleaving store).
- Gotcha: `RDF_DOUBLE(int8, 64, 1024)` overflows VMEM_A on GEN3 → `TILE_M=32`, `K_MAX=1024`.
- `x` is a VMEM parameter (set by the host); in a real decode it would come by DMA.

```bash
work/orin.sh run gemv 'for mk in "512 256" "768 256" "256 1024" "1024 1024"; do set -- $mk;
  $PY check.py gen $1 $2 && ./gemv -w wt_s8.bin -x x_s8.bin -o y_s32.bin -M $1 -K $2 -r 200 && $PY check.py cmp $1; done'
```

Orin PVA (2026-12-10, 30W): random full-range int8, M×K = 512×256, 768×256, 256×1024, 1024×1024 →
**exact int32 match** with numpy. Best submit→fence 0.09 / 0.10 / 0.11 / 0.23 ms (includes the fixed
submit cost, ≈0.09 ms). Not done: per-row requantization inside this kernel (done in `gpt2`).

## Hand-written KV-cache decode attention VPU kernel (`work/attn/`)

One decode step of multi-head attention for the new token against an INT8 KV cache, all heads,
written with the same outer-product GEMV as `work/gemv/` (layouts and math in `attn_params.h`).

- Cache layouts chosen so both GEMVs need no transpose and a new token is a cheap append:
  `Kt [H][DH][C_MAX]` (append = one column) and `V [C_MAX][H][DH]` (append = one row of H·DH bytes).
- Per head, one RDF tile each (double-buffered; next head prefetched while computing):
  1. `s = q·Kᵀ`: lanes = cache positions, reduction over DH (int32, exact).
  2. softmax on the scalar unit: `p = round(32767·exp((s − max)·scoreScale))` (Q15). The VPU has no
     `exp`: `exp_neg()` = 2ⁿ by exponent bits × degree-5 polynomial for 2ᶠ.
  3. `o = p·V`: lanes = head dims, reduction over cache positions (int32); `out = o·vScale/Σp` (fp32).
- `scoreScale = qScale·kScale/√DH`; per-tensor symmetric INT8 scales. DH = 64, C ≤ 512, H ≤ 16.
- Any C works (not only multiples of 32): loads past C read padding and are ignored.

```bash
work/orin.sh run attn 'for c in 31 100 257 512; do A=$($PY check.py gen 4 $c 512) &&
  ./attn -q q_s8.bin -k kt_s8.bin -v v_s8.bin $A -r 200 && $PY check.py cmp; done'
```

Orin PVA (2026-12-10, 30W), H=4, C = 31, 100, 257, 512:

| PVA vs | max abs diff | cos |
|---|---|---|
| numpy mirror of the kernel's integer math | ≤ 4e-5 | 1.000000 |
| fp32 attention on the dequantized int8 inputs | ≤ 1.3e-4 | 1.000000 |
| fp32 attention on the original fp32 inputs | ≤ 2.5e-2 | ≥ 0.99988 |

Best submit→fence: 0.10 / 0.16 / 0.29 / 0.49 ms for C = 31 / 100 / 257 / 512 (4 heads).
The kernel adds essentially no error beyond INT8 quantization of q/K/V (contrast: the ONNX-compiled
fused MHSA was 0.94–0.99 vs ORT INT8 depending on token count).

## GPT-2 small KV-cache decode on the VPU (`work/gpt2/`)

The pretrained [GPT-2 small](https://huggingface.co/openai-community/gpt2) (124M: d768, 12 layers, 12 heads × 64,
MLP 3072, vocab 50257, `gelu_new`): the whole decode step — 12 layers, final LayerNorm and the 50257-way LM head —
as one VPU program per token on **one VPU**, built from the GEMV and attention kernels above. The host only adds the
token + position embedding (one table lookup) and appends the new token's int8 k/v to the DRAM caches.

Why hand-written: `pva-onnx-compiler` cannot express a KV-cache decode — token-axis `Concat` (cache ++ new k/v) is
"not implemented", and activation × activation MatMuls (q·Kᵀ, P·V) only lower inside its fused self-attention
(MHSA) pattern.

```bash
hf download openai-community/gpt2 model.safetensors tokenizer.json --local-dir <dir>   # weights are not in git
cd work/gpt2
python3 prep.py --weights <dir>/model.safetensors --tokenizer <dir>/tokenizer.json   # pack + references -> run/
./run_orin_pva.sh                                   # build, deploy, decode 254 tokens on the Orin PVA, profile
./run_orin_gpu.sh <dir>/model.safetensors <dir>/tokenizer.json                       # GPU baseline on the Orin
cd run && python3 ../compare.py
```

Design (`gpt2_params.h`, `vpu/gpt2_top.c`, packing and numpy mirror in `prep.py`):
- Quantization: INT8 weights with per-output-row scales, dynamic per-tensor INT8 activations (scale computed on
  the VPU before every linear layer), static per-layer INT8 K/V cache scales (max |k|, |v| on `CALIB_TEXT`).
- Weight stream: every linear layer (qkv, proj, fc1, fc2 × 12, LM head) is cut into tiles of 32 outputs × 256
  inputs + 4 rows float scale + 4 rows float bias (`[264][32]` int8), consumed in order through one
  double-buffered RDF: 15104 tiles = 127.6 MB per token.
- GEN2 VMEM is 3 × 128 KB, so the per-layer LayerNorm params + KV scales (`[5][768]` tile per layer,
  double-buffered), the input embedding, the K/V cache tiles (per layer and head) and the logits (131 chunks of
  384 floats written while the LM head runs) are streamed too.
- Scalar unit: LayerNorm (own `rsqrt`), `gelu_new` (tanh from the own `exp`), softmax (own `exp`, Q15
  probabilities into the int GEMV), requantization.
- New token: its k/v are written into column/row C of the cache tiles in VMEM before attention and returned
  (`kvOut`) so the host appends them to the DRAM caches (Kt column t, V row t) for the next step.
- Host (`gpt2`): one program per token (the cache tile size changes), 7 RDFs; `-r R` submits each step R times
  (idempotent) → median submit→fence; the VPU returns perfmon deltas. `gpt2_prof` adds a perfmon sample at
  every section switch → VPU cycles per section (identical logits; time with `gpt2`).

**Quantization needed one fix.** The scheme above as is: perplexity 33.9 → 138, top-1 vs FP32 0.32. An ablation in
the numpy mirror pins it on one tensor: the LM-head input (ln_f output has outlier channels, |x| up to ≈290 vs a
median channel max of ≈1.3; per-tensor INT8 of every other activation, the weights or the KV cache costs ≤ 1.4
perplexity). Fix: SmoothQuant (α = 0.5) folded into ln_f γ/β and the head's input columns offline (exact in
FP32, no kernel change) → mirror perplexity 34.98.

Test text: `gpt2_model.EVAL_TEXT` (254 tokens, written for this), teacher forcing; FP32 reference =
`gpt2_model.GPT2` (checked against transformers' `GPT2LMHeadModel`: same top-1 and perplexity).

Results (Orin, 2026-12-12, `MODE_30W_16SM`, **PVA0 VPS capped at 512 MHz** by nvpmodel, VPU0; GPU max 612 MHz,
torch 2.9.1+cu130, CUDA events over the 254-token decode, median of 20; PVA: submit→fence per token, median of 3,
averaged over the 254 tokens):

| | ms / token | perplexity (FP32 33.86) | top-1 = FP32 | top-5 overlap |
|---|---|---|---|---|
| **PVA, hand-written INT8 kernel (1 VPU)** | **85.7** (82.2 at t=0 → 89.3 at t=253) | **34.61** | 0.843 | 0.896 |
| numpy mirror of the kernel's INT8 scheme | — | 34.98 | 0.850 | 0.889 |
| GPU FP16, static KV cache, CUDA graph | **6.34** | 33.87 | 0.980 | — |
| GPU FP32, static KV cache, CUDA graph | 8.17 | 33.86 | 1.000 | — |
| GPU FP32 / FP16 eager (static cache) | 24.8 / 24.5 | 33.86 / 33.87 | | |
| GPU transformers eager, FP32 / FP16 | 20.4 / 20.0 | 33.86 / 33.90 | | |

- The PVA is **13.5×** slower than the GPU's best and 3.5× slower than eager PyTorch.
- PVA vs the numpy mirror: top-1 0.94, centered logit cos 0.998 (the VPU computes in float32, the mirror in
  float64; small differences flip some int8 roundings) — the PVA's perplexity is within the mirror's.
- ≈43–47 M VPU cycles per token (≈84–92 ms at 512 MHz) → submit/launch overhead is negligible. DMA wait
  ≈ 70 K cycles (0.17 %): **compute-bound**, weights streamed at ≈1.5 GB/s.

VPU cycles per section (`gpt2_prof`), t = 0 → 253:

| section | share | note |
|---|---|---|
| GEMV in the 12 layers (incl. chunk add + dequant) | 55 → 50 % | 85 M MACs; the `dvmaddhw` chain on one accumulator pair is latency-bound (≈3.3 MAC/cycle of 32 lanes) |
| LM head (GEMV, 50304 × 768) | 25 → 23 % | 38.6 M MACs |
| GELU (scalar `gelu_new`) | 13 → 12 % | 36 864 elements per token |
| attention (scores, softmax, P·V) | 1 → 9 % | grows with cache length |
| activation quantization | 5 % | scalar max + round |
| LayerNorm / other | 1 % | |

Gotchas found here:
- `CupvaParameterSetValueArray` rejects a large array → deliver params and inputs by DMA (RDF tile).
- RDF repeats a tile at most **256 times per dimension** (`CupvaCmdProgramCompileDataFlows`: "Valid tile
  repetitions in second dimension range is [1, 256]") → the weight stream is laid out as a 64-tile-wide grid.
- A dataflow that still has tiles left when the program exits fails the command with
  `CUPVA_DATA_FLOW_ACTIVE_AFTER_VPU_EXIT` (error 30) → the kernel drains the grid's 20 padding tiles.
- `rp.handler` must point to storage that is alive at `CompileDataFlows`; `CupvaGetLastError(&msg)` gives the
  readable reason behind a bare error code.

Next steps: several independent accumulator chains in `gemv_outer` (GEMV-type work is ≈75 % of the cycles),
vectorized GELU and quantization, both VPUs, and re-measuring at MAXN (VPS clock uncapped).

## Two VPUs (`work/dual_vpu.sh`)

Orin has one PVA with **two VPUs**; every number above uses one (one cuPVA stream per process, and the compiled
ONNX networks submit all their operators to the one stream they are given). `dit_runner` and `gpt2` take
`PVA_VPU=0|1` (stream affinity; unset = `CUPVA_VPU_ANY`). `dual_vpu.sh` runs each job alone and as two concurrent
processes (2026-12-11, `MODE_30W_16SM`; median per call while both run):

| job | alone | two on VPU0 + VPU1 | two on the same VPU | throughput with both VPUs |
|---|---|---|---|---|
| Swin-T (ONNX path) | 57.95 ms | 59.31 / 59.32 ms (+2%) | 115.5 ms (2.0×) | **1.95×** |
| tiny DiT step (ONNX path) | 3.706 ms | 4.648 / 4.651 ms (+25%) | 7.37 ms (2.0×) | **1.59×** |
| Swin-T on VPU0 + DiT on VPU1 | 57.95 / 3.71 ms | 60.88 / 3.99 ms (+5% / +8%) | — | — |

- The two VPUs are independent: the same VPU serializes (exactly 2×), different VPUs barely slow each other.
  `CUPVA_VPU_ANY` streams from two processes land on different VPUs (DiT ANY+ANY 4.61 / 4.62 ms ≈ VPU0+VPU1).
- The DiT loses 25% when both run: it is many short operators (~3.7 ms for a whole network), so per-operator
  costs shared by the two VPUs — likely the PVA's command processing / host submit path, not measured directly —
  weigh more than for Swin-T's long GEMMs.
- This is throughput (two independent jobs), not latency of one job: splitting one network across both VPUs needs
  per-layer synchronization between two streams and is not done. For a VLA it maps onto running the vision
  encoder and the action expert on different VPUs at the same time.

## ONNX path (`work/dit/`, `work/vision/`): vision encoder and tiny DiT through PVA Solutions DLInference

How it works (checked in the generated code): `pva-onnx-compiler` (MLIR-based, **prebuilt x86 binary**, fetched by
PVA Solutions' CMake) turns the INT8 QDQ ONNX graph into **host** LLVM IR that allocates cuPVA buffers and calls
prebuilt VPU operators (`pva_lib_gemm_i8`, `pva_lib_layernorm_f32i8`, `pva_lib_windowed_qk_matmul_add_softmax`,
`pva_lib_windowed_av_matmul`, …); `llc` compiles that IR for the host CPU (aarch64 on L4T). The VPU kernels
themselves (`pva_dl_lib`) are a **prebuilt binary** downloaded from NVIDIA Artifactory at configure time — no VPU
code is generated per model, so only graphs that map onto these operators compile (hence no KV cache).

```bash
docker build --platform linux/amd64 -f Dockerfile.onnx -t pva-sdk-onnx:2.10 .   # once
work/dit/run_orin_pva.sh                    # L4T build of DLInference + dit_runner, run on the Orin PVA, compare
python3 work/dit/gpu_baseline_dit.py ...    # on the Orin (see below)
python3 work/vision/gpu_baseline_vision.py --weights swin_t_weights.pth   # on the Orin
```

Orin results (2026-12-10, `MODE_30W_16SM`, PVA0 VPS 512 MHz; GPU numbers from `gpu_baseline_dit.py`, CUDA events,
median of 200; PVA = submit→fence of one `dit_runner` call incl. the DLInference host submit, median of 200):

| model (one call) | PVA INT8 | GPU FP16 CUDA graph | GPU FP32 CUDA graph | GPU eager | PVA accuracy vs FP32 |
|---|---|---|---|---|---|
| Swin-T vision encoder (224×224, 28M, 4.5 GMAC) | **57.8 ms** | **8.2 ms** | 16.3 ms | 31 ms | cos 0.976, top-1 same, top-5 4/5 (1 image) |
| tiny DiT, 1 flow-matching step (N=32 tokens, 3.3M) | **3.71 ms** | **0.59 ms** | 1.06 ms | 5.6 ms | velocity cos 0.981 |

- PVA outputs are **bit-identical** to the earlier EMU runs, so the EMU accuracy numbers below are silicon numbers.
- Swin-T: the GPU (CUDA graph, FP16) is **7.0× faster**; the PVA is still 1.9× slower than eager PyTorch here
  (≈78 GMAC/s on the PVA). Accuracy is checked on one image only (`daisy.jpg`, the PVA Solutions sample; ORT INT8
  QDQ vs FP32 cos 0.989), not on an ImageNet set.
- DiT: the GPU (CUDA graph, FP16) is **6.3× faster** per step; a 10-step Euler action chunk is ≈37 ms on the PVA vs
  ≈5.9 ms on the GPU.
- NVIDIA's prebuilt GEMM-based operators reach ≈28 GMAC/s (DiT, ≈105 M MACs in 3.7 ms) to ≈78 GMAC/s (Swin-T)
  vs ≈1.5 GMAC/s for the hand-written GPT-2 decode (124 M MACs in 85.7 ms, GEMV at batch 1) — the headroom of
  the hand-written kernel.
- GPU cos vs FP32: 1.00000 (FP32 and FP16).

### Vision encoder (`work/vision/`)
- Model: `swin_t_Opset18.onnx` (ONNX model zoo, = torchvision `swin_t` IMAGENET1K_V1, FP32 cos 1.000000), quantized
  by PVA Solutions' `quantize_model.py` (modelopt INT8 QDQ, calibrated on `daisy.jpg`, first Q node removed →
  int8 HWC input). Copy `swin_t_Opset18.onnx`, the `*_processed.onnx` from a PVA Solutions build and `daisy.jpg`
  (`samples/assets/onnx`) into `work/vision`; `run_orin_pva.sh swin_t` builds it into `dit_runner`.
- `vision.py prep|cmp` (input / PVA vs ORT FP32 / INT8), `gpu_baseline_vision.py` (torchvision weights saved as
  `swin_t_weights.pth` on a machine with internet).
- Vision encoders in real VLAs are mostly plain ViTs (SigLIP, DINOv2); the compiler's attention pattern is the
  Swin windowed one, so whether those compile is not checked yet.

### Tiny flow-matching DiT
- `make_dit.py` → `tiny_dit*.onnx` (+ calib/test npy), `quantize_dit.py` (modelopt INT8 QDQ, int8 input),
  `compile.sh <name>` (quantize + pva-onnx-compiler + llc, to check a model compiles), `runner/` (`dit_runner`;
  `-DDIT_NETS=...` picks the networks, default every `*_processed.onnx`), `run_orin_pva.sh <names…>`
  (build + run on the Orin + compare), `compare.py` (PVA vs ORT INT8 vs FP32), `gpu_baseline_dit.py`,
  `probe.py` single-op probes, `inspect_ops.py` op/shape dump.
- Model rules pva-onnx-compiler (v0.6.0) accepts — learned from failures, mirror torchvision Swin-T:
  1. one 4-D NCHW input `[1, D, 1, N]` entering a 1×1 Conv, then `permute(0,2,3,1)` → keep tokens 4-D `[1,1,N,D]`;
     LayerNorm/MLP on 4-D, reshape to 3-D only inside attention.
  2. attention: `qkv[0], qkv[1], qkv[2]` (Gather) — not `unbind` (Split/Squeeze); pre-scale q (`q * dh**-0.5`).
  3. no constant `[1,1,N,D]` Add (learned pos-embedding) before LayerNorm — put position info in the input.
  4. no trailing Slice on the output — return all tokens, slice on the host.
  5. attention without Softmax does not compile (compiler pattern-matches MatMul→Softmax→MatMul).
- Accuracy (cos, PVA vs PyTorch FP32 on the 16×7 velocity; found on the EMU, identical on the Orin):
  N=25 tokens 0.38 (bad) · **N=32 tokens 0.98**. Probes: Conv/LN exact vs ORT INT8, MLP 0.995,
  attention is the deviating op (N=25 0.94, 32 0.99, 49 0.97, 64 0.94 vs ORT INT8) → use N = 32.
