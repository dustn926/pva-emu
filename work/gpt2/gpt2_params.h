#ifndef GPT2_PARAMS_H
#define GPT2_PARAMS_H

/* One full GPT-2 small decode step on the VPU (d=768, 12 layers, 12 heads x 64, MLP 3072, vocab 50257).
 * INT8 weights with per-output-row scale, dynamic per-tensor INT8 activations, static per-layer INT8 KV cache.
 * GEN2 VMEM is 3 x 128 KB, so everything big is streamed.
 * Streams (raster data flows):
 *   W   : all linear layers as [264][32] int8 tiles in consumption order (see prep.py), image W_GRID tiles wide
 *   P   : per layer one [5][768] float tile (ln1 g,b, ln2 g,b, [kScale, vScale, 0..]); tile L = ln_f g,b, 0
 *   X   : the new token's input embedding (wte + wpe), float[768]
 *   Kt  : K cache, DRAM [L*H*DH rows][C_MAX pitch] int8, tile (C+1) x DH per (layer, head)
 *   Vc  : V cache, DRAM [C_MAX rows][L*H*DH] int8,     tile DH x (C+1) per (layer, head)
 *   out : logits float[VOCAB_PAD] written in LCH-float chunks; kvOut: new token's int8 k,v [L][2][D] + perf */
#define D_MODEL 768
#define N_LAYER 12
#define N_HEAD 12
#define DH 64
#define D_MLP 3072
#define VOCAB 50257
#define VOCAB_PAD 50304 /* 1572 strips of 32 */
#define LCH 384         /* logits floats per output tile (12 strips); VOCAB_PAD / LCH = 131 tiles */
#define P_ROWS 5        /* rows per params tile */
#define C_MAX 256       /* cache positions incl. the new token */

#define TM 32        /* outputs per weight tile */
#define KCH 256      /* reduction rows per weight tile */
#define W_ROWS 264   /* 256 weight rows + 4 rows float scale + 4 rows float bias */
#define W_GRID 64    /* weight stream image is W_GRID tiles wide (RDF: <= 256 tiles per dimension) */
#define W_TILES 15084 /* tiles consumed per step: 12 x (216 qkv + 72 proj + 288 fc1 + 288 fc2) + 4716 head */
#define W_TILES_PAD 15104 /* stream length: rounded up to W_GRID; the kernel drains the padding tiles */
#define VEC 32
#define PAD 64

/* kvOut tile = new k/v [L][2][D] int8, then PERF_N int32:
 *   [0..12]  perfmon deltas for the whole step (index = PerfmonCounters enum)
 *   [16..23] VPU cycles per section (gpt2_prof build only, see PROF_* below) */
#define PERF_N 24
#define PROF_BASE 16
enum { PROF_OTHER, PROF_QUANT, PROF_GEMV, PROF_LN, PROF_ATTN, PROF_GELU, PROF_HEAD, PROF_N };
#define KV_BYTES (2 * N_LAYER * D_MODEL)
#define KV_OUT_BYTES (KV_BYTES + PERF_N * 4)

#endif
