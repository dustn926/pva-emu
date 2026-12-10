# PVA SDK 2.10 EMU

x86_64 Ubuntu 22.04 Docker image (Rosetta) with PVA SDK 2.10.1 (NVVPU compiler + EMU), a minimal CUDA 12.6 toolkit,
LLVM 17 and the ONNX quantization packages for PVA Solutions DLInference.

**EMU is functional only: no timing/cycles, no CUDA/NvSci interop.** Measure time on a real Orin/Thor:
`Dockerfile.l4t` adds the aarch64 cross compiler for `PVA_BUILD_MODE=L4T` builds (see "Real Orin PVA" below).

## Layout
- `Dockerfile` — image `pva-emu:2.10`
- `downloads/pva-sdk-2.10-local_2.10.1_all.deb` — SDK installer (public NVIDIA Artifactory, sha256 0838234…67a6)
- `work/` (bind mount) — SDK samples built in `work/sdk-samples/build_emu`
- Docker volume `pva-src` → `/src/pva-solutions` (PVA Solutions v0.6.0 + CV-CUDA; kept in a Linux volume because
  macOS' case-insensitive FS breaks the CV-CUDA checkout). Build dir: `/src/pva-solutions/build_emu`.

## Usage
```bash
docker run --rm -it --platform linux/amd64 -v "$PWD/work:/work" -v pva-src:/src -e PVA_GEN=GEN2 pva-emu:2.10 bash
```
`PVA_GEN=GEN2` = Orin, `GEN3` = Thor.

Inside:
```bash
# SDK sample
cd /work/sdk-samples/build_emu/mat_add && ./mat_add_cpp
# PVA Solutions operator sample
cd /src/pva-solutions/build_emu && ./samples/image_processing/cornersubpix/cornersubpix -a ../samples/assets/
# DLInference (ONNX -> INT8 QDQ -> pva-onnx-compiler -> llc), very slow under Rosetta
cd samples/deep_learning/classification && ./classification -m swin_t -a /src/pva-solutions/samples/assets
```

Rebuild PVA Solutions: `cd /src/pva-solutions/build_emu && cmake -DPVA_BUILD_MODE=EMU .. && make -j8`
(first full build ≈ 30+ min under Rosetta).

## Gotchas hit during setup
- NVVPU configure needs `python3-pyelftools`.
- PVA Solutions CMake requires `nvcc` even for EMU.
- CV-CUDA stub `.so` files are Git LFS objects → `git lfs pull` inside the submodule.
- DL sample quantization prints cuDNN/TensorRT "ERROR"s from modelopt; harmless (falls back to CPU EP).

## Verified on this Mac (2026-12-06, PVA_GEN=GEN2)
| Sample | Result | Wall time (EMU under Rosetta, not PVA time) |
|---|---|---|
| SDK `mat_add` (C/C++) | Test Pass | seconds |
| `cornersubpix`, `batch_svd` | Test Pass | ~60 s |
| DLInference ResNet50 (INT8) | Test Pass, top-5 309/308/985/303/304 | 849 s |
| DLInference Swin-T (INT8) | Test Pass, top-5 308/309/985/319/301 | 666 s |

## Tiny flow-matching DiT on PVA (`work/dit/`)
- `make_dit.py` → `tiny_dit*.onnx` (+ calib/test npy), `quantize_dit.py` (modelopt INT8 QDQ, int8 input),
  `compile.sh <name>` (quantize + pva-onnx-compiler + llc), `runner/` (`dit_runner`, auto-links every
  `*_processed.onnx`), `run_probe.sh <names…>` (compile+build+run+compare), `compare.py` (PVA vs ORT INT8 vs FP32),
  `probe.py` single-op probes, `inspect_ops.py` op/shape dump.
- Model rules pva-onnx-compiler (v0.6.0) accepts — learned from failures, mirror torchvision Swin-T:
  1. one 4-D NCHW input `[1, D, 1, N]` entering a 1×1 Conv, then `permute(0,2,3,1)` → keep tokens 4-D `[1,1,N,D]`;
     LayerNorm/MLP on 4-D, reshape to 3-D only inside attention.
  2. attention: `qkv[0], qkv[1], qkv[2]` (Gather) — not `unbind` (Split/Squeeze); pre-scale q (`q * dh**-0.5`).
  3. no constant `[1,1,N,D]` Add (learned pos-embedding) before LayerNorm — put position info in the input.
  4. no trailing Slice on the output — return all tokens, slice on the host.
  5. attention without Softmax does not compile (compiler pattern-matches MatMul→Softmax→MatMul).
- Accuracy on EMU GEN2 (cos, PVA vs PyTorch FP32 on the 16×7 velocity):
  N=25 tokens 0.38 (bad) · **N=32 tokens 0.98**. Probes: Conv/LN exact vs ORT INT8, MLP 0.995,
  attention is the deviating op (N=25 0.94, 32 0.99, 49 0.97, 64 0.94 vs ORT INT8) → use N = 32.

## Tiny LM decoder on PVA (`work/dit/make_lm.py`, `make_lm_kv.py`, `compare_lm.py`)
- **Window mode works** (`tiny_lm`: d256, 4 layers, vocab 512, causal window N=32, 3.4M): recomputes all 32
  positions per step. EMU GEN2 vs PyTorch FP32: cos 0.992 (last token 0.997), last-token top-5 5/5
  (ORT INT8: 0.991). Rule 6: the causal mask must be per-head `[1, h, N, N]` (Swin rel-pos-bias shape);
  `[1, 1, N, N]` → "Unsupported bias shape for PVA MHSA".
- **KV-cache decode does not compile** (`tiny_lm_kv*`, cache packed into the single input; fp32-verified
  == window model to 1e-6). Blockers, in order: token-axis `Concat` (cache ++ new k/v) "not implemented";
  `Transpose` of K outside the MHSA pattern unsupported; with both removed (host stores Kᵀ, no concat) the
  activation×activation MatMuls (q·Kᵀ, P·V) still do not lower — attention exists only as the fused
  self-attention (MHSA) pattern. → GEMV-shaped decode needs hand-written NVVPU kernels (cuPVA), not the
  ONNX path.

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
cd /work/gemv && mkdir -p build_emu && cd build_emu && cmake -DPVA_BUILD_MODE=EMU .. && make
cd ../run && python3 ../check.py gen 512 256 && ../build_emu/gemv -w wt_s8.bin -x x_s8.bin -M 512 -K 256 && python3 ../check.py cmp 512
```

EMU (GEN2), random full-range int8: M×K = 64×256, 512×256, 768×256, 256×1024 → **exact int32 match**
with numpy for all outputs. Host wall times printed by `gemv` are EMU times and mean nothing.
Not yet done: per-row requantization (int32 → int8 / fp), cycle measurement (needs Orin or the
NVVPU profiler), and the cache attention kernel (q·Kᵀ GEMV + softmax + P·V).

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
cd /work/attn && mkdir -p build_emu run && cd build_emu && cmake -DPVA_BUILD_MODE=EMU .. && make
cd ../run && A=$(python3 ../check.py gen 4 100 512) && ../build_emu/attn -q q_s8.bin -k kt_s8.bin -v v_s8.bin $A && python3 ../check.py cmp
```

EMU (GEN2), H=4 (and H=8), C = 31, 32, 100, 257, 512:

| PVA vs | max abs diff | cos |
|---|---|---|
| numpy mirror of the kernel's integer math | ≤ 4e-5 | 1.000000 |
| fp32 attention on the dequantized int8 inputs | ≤ 1.3e-4 | 1.000000 |
| fp32 attention on the original fp32 inputs | ≤ 2.5e-2 | ≥ 0.99984 |

So the kernel adds essentially no error beyond INT8 quantization of q/K/V (contrast: the ONNX-compiled
fused MHSA was 0.94–0.99 vs ORT INT8 depending on token count).
Not yet: wiring GEMV + attention into a full TinyLM decode step (LN, GELU, residual, requant on the
scalar/vector unit or host), x/q delivered by DMA instead of VMEM parameters, cycle counts (needs Orin).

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
cd /work/lmdec/run && python3 ../prep.py          # (Mac python with torch) wstream/params/emb + references
cd /work/lmdec && mkdir -p build_emu && cd build_emu && cmake -DPVA_BUILD_MODE=EMU .. && make
cd ../run && ../build_emu/lmdec -n 32 && python3 ../compare.py
```

EMU (GEN2), 32 tokens decoded autoregressively (cache grows 0→31, all K/V produced by the PVA itself),
compared with the FP32 window model's logits at every position (~1 s of EMU time per token):

| | cos(all) | cos(last) | top-1 agree | top-5 (last) |
|---|---|---|---|---|
| PVA decode vs numpy mirror of the same int8 scheme | 0.9999 | 0.9999 | 1.00 | 4/5 |
| **PVA decode vs FP32** | **0.9998** | **0.9999** | **1.00** | **5/5** |
| [ref] ONNX-compiled window model on PVA vs FP32 | 0.9924 | 0.9968 | 0.81 | 5/5 |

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

Checked on the Mac (2026-12-06, CPU and MPS): KV decode and window variants give cos 1.00000 / top-1 1.00
vs FP32.

Jetson AGX Orin, 2026-12-10, `MODE_30W_16SM` (GPU max 612 MHz), JetPack R39.2, torch 2.9.1+cu130,
median ms/token (`run/gpu_baseline_orin.json`), all cos 1.00000 / top-1 1.00 vs FP32:

| variant | FP32 | FP16 |
|---|---|---|
| KV cache, eager | 6.52 | 6.64 |
| **KV cache, CUDA graph** | 1.33 | **0.96** |
| window recompute, eager | 5.18 | 5.22 |

Eager time is launch overhead (~50 kernels per token for a 3.4M model); CUDA graph is the fair GPU number.

### Real Orin PVA (`work/lmdec/run_orin_pva.sh`)

The Orin has only the cuPVA 2.9 runtime and no compiler, so the app is cross-built in Docker
(`PVA_BUILD_MODE=L4T`, GEN2) and the arm64 cuPVA **2.10** runtime from the SDK installer is copied to
`~/data/pva-run/lib` (`LD_LIBRARY_PATH`; no root, no system package change). VPU app authentication is off
by default on JetPack, so no allowlist was needed; the user only has to be in the `video` group
(`/dev/nvhost-ctrl-pva0`).

```bash
docker build --platform linux/amd64 -f Dockerfile.l4t -t pva-emu:2.10-l4t .   # once
work/lmdec/run_orin_pva.sh                                                     # build, run, fetch
```

- `lmdec -r R -t timing.csv`: each step's program is submitted R times (idempotent) → median submit→fence
  time; the VPU also returns perfmon deltas for the whole step (appended to the kvOut tile).
- `lmdec_prof`: same kernel with a perfmon sample at every section switch → VPU cycles per section
  (≈8% sampling overhead, so time it with `lmdec`, not `lmdec_prof`).

Results (2026-12-10, `MODE_30W_16SM`, **PVA0 VPS capped at 512 MHz** by nvpmodel; MAXN uncaps it, 50W = 704 MHz):

- Correctness: logits are **bit-identical to the EMU** (max |d| = 0) → same accuracy table as above
  (cos 0.9998 / top-1 1.00 vs FP32). GEMV (`work/gemv`) is exact int32 on silicon too.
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
