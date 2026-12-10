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
- `work/gemv`, `work/attn`, `work/lmdec` — hand-written VPU kernels (below). `work/dit` — ONNX-path models
  (tiny DiT action expert, window TinyLM) run through PVA Solutions DLInference. `work/vision` — vision encoder
  (Swin-T) on the same path.

## Usage
```bash
docker build --platform linux/amd64 -t pva-sdk:2.10 .      # once
work/orin.sh build                  # gemv attn lmdec -> work/<app>/build_l4t (PVA_BUILD_MODE=L4T, GEN2 = Orin)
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
submit cost, ≈0.09 ms). Not done: per-row requantization inside this kernel (done in `lmdec`).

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

## Full TinyLM KV-cache decode step on the VPU (`work/lmdec/`)

The whole decode step of the TinyLM (d256, 4 layers, 4×64 heads, MLP 1024, vocab 512; same weights as
`tiny_lm.onnx`) as one VPU program per token, built from the GEMV and attention kernels above.

- Quantization: INT8 weights with per-output-row scales, dynamic per-tensor INT8 activations (scale computed
  on the VPU before every linear layer), static per-layer INT8 K/V cache scales (max |k|,|v| on calibration data).
- Weight stream: every linear layer (inp, qkv, proj, fc1, fc2, head) is cut into tiles of 32 outputs × 256
  inputs + 4 rows float scale + 4 rows float bias (`[264][32]` int8), 408 tiles = 3.45 MB per token, consumed in
  order through one double-buffered RDF. K = 1024 (fc2) = 4 tiles accumulated.
- Scalar unit: LayerNorm (own `rsqrt`), exact-erf GELU (A&S 7.1.26), softmax (own `exp`), requantization.
- New token: its k/v are written into column/row C of the cache tiles in VMEM before attention, and returned
  (`kvOut`) so the host appends them to the DRAM caches (Kt column t, V row t) for the next step.
- Host (`lmdec`): one program per token (the cache tile size changes), 6 RDFs: params, weights, Kt, V, logits, kvOut.

Gotchas found here:
- `CupvaParameterSetValueArray` rejects a large array (18 KB of LN params) → deliver params by DMA (RDF tile).
- RDF repeats a tile at most **256 times per dimension** (`CupvaCmdProgramCompileDataFlows`: "Valid tile
  repetitions in second dimension range is [1, 256]") → the 408-tile weight stream is laid out as an 8-wide grid.
- `rp.handler` must point to storage that is alive at `CompileDataFlows`.
- `CupvaGetLastError(&msg)` gives the readable reason behind a bare error code.

```bash
cd work/lmdec/run && python3 ../prep.py     # (Mac python with torch) wstream/params/emb + references
../run_orin_pva.sh && python3 ../compare.py # cross-build, run 32 tokens on the Orin PVA, fetch, compare
```

Orin PVA, 32 tokens decoded autoregressively (cache grows 0→31, all K/V produced by the PVA itself),
compared with the FP32 window model's logits at every position:

| | cos(all) | cos(last) | top-1 agree | top-5 (last) |
|---|---|---|---|---|
| PVA decode vs numpy mirror of the same int8 scheme | 0.9999 | 0.9999 | 1.00 | 4/5 |
| **PVA decode vs FP32** | **0.9998** | **0.9999** | **1.00** | **5/5** |
| [ref] ONNX-compiled window model (Orin PVA) vs FP32 | 0.9924 | 0.9968 | 0.81 | 5/5 |

Per token: 3.34 M MACs and 3.45 MB of weights streamed.
Not yet: both VPUs (one program uses one VPU), batching tokens, x/k/v by DMA instead of the host append.

### GPU baseline for the same decode (`work/lmdec/gpu_baseline.py`)

Same weights and 32-token input as the PVA run; logits checked against the FP32 window model.
Variants: `kv_eager_{fp32,fp16}` (PyTorch KV-cache decode = what `lmdec` does on the PVA),
`kv_graph_{fp32,fp16}` (each step one CUDA graph, static cache + mask: removes launch overhead, the fair
best-GPU number for a 3.4M model), `window_eager_*` (recompute the 32-token window = the ONNX-path PVA model).
Per-token time = CUDA-event time of a whole 32-token decode / 32, median of 100 runs.

```bash
work/lmdec/run_orin_gpu.sh            # copies 3 .py files to jetson:~/data/pva-gpu-baseline, uses ~/data/af-venv
```

Jetson AGX Orin, 2026-12-10, `MODE_30W_16SM` (GPU max 612 MHz), JetPack R39.2, torch 2.9.1+cu130,
median ms/token (`run/gpu_baseline_orin.json`), all cos 1.00000 / top-1 1.00 vs FP32:

| variant | FP32 | FP16 |
|---|---|---|
| KV cache, eager | 6.52 | 6.64 |
| **KV cache, CUDA graph** | 1.33 | **0.96** |
| window recompute, eager | 5.18 | 5.22 |

Eager time is launch overhead (~50 kernels per token for a 3.4M model); CUDA graph is the fair GPU number.

### PVA timing (`work/lmdec/run_orin_pva.sh`)

- `lmdec -r R -t timing.csv`: each step's program is submitted R times (idempotent) → median submit→fence
  time; the VPU also returns perfmon deltas for the whole step (appended to the kvOut tile).
- `lmdec_prof`: same kernel with a perfmon sample at every section switch → VPU cycles per section
  (≈8% sampling overhead, so time it with `lmdec`, not `lmdec_prof`).

Results (2026-12-10, `MODE_30W_16SM`, **PVA0 VPS capped at 512 MHz** by nvpmodel; MAXN uncaps it, 50W = 704 MHz):

- **4.13 ms/token** submit→fence (4.09 ms at t=0 → 4.18 ms at t=31), + 0.18 ms/token host program build
  (create + `CompileDataFlows`, could be cached per cache length). 2.04–2.09 M VPU cycles/token = 4.08 ms at
  512 MHz → launch overhead is < 0.1 ms.
- VPU waits on DMA only ~1.3 K cycles/token: **compute-bound, not weight-bandwidth-bound**. Of the active
  cycles, 43% issue instructions and 56% are decode stalls (register dependencies).
- One VPU of one PVA; the GPU (CUDA graph, FP16) is **4.3× faster** at 0.96 ms/token in the same power mode.

VPU cycles per section at t=31 (`lmdec_prof`):

| section | cycles | share | note |
|---|---|---|---|
| GEMV (incl. chunk add + dequant) | 1.01 M | 48% | 3.34 M MACs → 3.3 MAC/cycle vs 32 lanes: the `dvmaddhw` chain on one accumulator pair is latency-bound (~9.6 cycles per reduction step) |
| GELU (scalar exact erf) | 0.67 M | 32% | 4096 elements × ~164 cycles, scalar float |
| activation quantization | 0.23 M | 11% | scalar max + round |
| attention (scores, softmax, P·V) | 0.06–0.11 M | 3–5% | grows with cache length |
| LayerNorm / other | 0.07 M | 3% | |

Obvious next steps: several independent accumulator chains in `gemv_outer`, vectorized GELU (or a LUT /
tanh form) and quantization, both VPUs, and re-measuring at MAXN (VPS clock uncapped).

## ONNX path (`work/dit/`, `work/vision/`): vision encoder, tiny DiT and LM through PVA Solutions DLInference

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
| TinyLM window recompute (32 tokens) | 3.74 ms | — | — | 5.2 ms | cos 0.992, top-1 0.81 |

- PVA outputs are **bit-identical** to the earlier EMU runs, so the EMU accuracy numbers below are silicon numbers.
- Swin-T: the GPU (CUDA graph, FP16) is **7.0× faster**; the PVA is still 1.9× slower than eager PyTorch here
  (≈78 GMAC/s on the PVA). Accuracy is checked on one image only (`daisy.jpg`, the PVA Solutions sample; ORT INT8
  QDQ vs FP32 cos 0.989), not on an ImageNet set.
- DiT: the GPU (CUDA graph, FP16) is **6.3× faster** per step; a 10-step Euler action chunk is ≈37 ms on the PVA vs
  ≈5.9 ms on the GPU.
- NVIDIA's prebuilt GEMM-based operators reach ≈28 GMAC/s (≈105 M MACs in 3.7 ms) vs ≈0.8 GMAC/s for the
  hand-written GEMV decode (`lmdec`): the window LM recomputing 32 tokens per step (3.74 ms) is *faster* than the
  hand-written one-token KV decode (4.13 ms), but less accurate (top-1 0.81 vs 1.00). The gap is the headroom of the
  hand-written kernels.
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

### Tiny LM decoder (`make_lm.py`, `make_lm_kv.py`, `compare_lm.py`)
- **Window mode works** (`tiny_lm`: d256, 4 layers, vocab 512, causal window N=32, 3.4M): recomputes all 32
  positions per step. PVA vs PyTorch FP32: cos 0.992 (last token 0.997), last-token top-5 5/5
  (ORT INT8: 0.991). Rule 6: the causal mask must be per-head `[1, h, N, N]` (Swin rel-pos-bias shape);
  `[1, 1, N, N]` → "Unsupported bias shape for PVA MHSA".
- **KV-cache decode does not compile** (`tiny_lm_kv*`, cache packed into the single input; fp32-verified
  == window model to 1e-6). Blockers, in order: token-axis `Concat` (cache ++ new k/v) "not implemented";
  `Transpose` of K outside the MHSA pattern unsupported; with both removed (host stores Kᵀ, no concat) the
  activation×activation MatMuls (q·Kᵀ, P·V) still do not lower — attention exists only as the fused
  self-attention (MHSA) pattern. → GEMV-shaped decode needs hand-written NVVPU kernels (cuPVA), not the
  ONNX path.
