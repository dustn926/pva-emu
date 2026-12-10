#ifndef LMDEC_PARAMS_H
#define LMDEC_PARAMS_H

/* One full TinyLM decode step on the VPU (d=256, 4 layers, 4 heads x 64, MLP 1024, vocab 512).
 * Streams (raster data flows):
 *   W   : all linear layers as [264][32] int8 tiles in consumption order (see prep.py)
 *   Kt  : K cache, DRAM [L*H*DH rows][C_MAX pitch] int8, tile (C+1) x DH per (layer, head)
 *   Vc  : V cache, DRAM [C_MAX rows][L*H*DH] int8,     tile DH x (C+1) per (layer, head)
 *   out : logits float[VOCAB];  kvOut : new token's int8 k,v [L][2][D] for the host to append
 * Column/row C of the cache tiles (the new token) is written in VMEM by the kernel before use. */
#define D_MODEL 256
#define N_LAYER 4
#define N_HEAD 4
#define DH 64
#define D_MLP 1024
#define VOCAB 512
#define P_ROWS 19 /* params tile: 18 LN rows + 1 row of KV scales */
#define C_MAX 256 /* cache positions incl. the new token */

#define TM 32        /* outputs per weight tile */
#define KCH 256      /* reduction rows per weight tile */
#define W_ROWS 264   /* 256 weight rows + 4 rows float scale + 4 rows float bias */
#define W_GRID 8     /* weight stream image is W_GRID tiles wide (RDF: <= 256 tiles per dimension) */
#define VEC 32
#define PAD 64

/* kvOut tile = new k/v [L][2][D] int8, then PERF_N int32:
 *   [0..12]  perfmon deltas for the whole step (index = PerfmonCounters enum; zeros on EMU)
 *   [16..23] VPU cycles per section (lmdec_prof build only, see PROF_* below) */
#define PERF_N 24
#define PROF_BASE 16
enum { PROF_OTHER, PROF_QUANT, PROF_GEMV, PROF_LN, PROF_ATTN, PROF_GELU, PROF_N };
#define KV_BYTES (2 * N_LAYER * D_MODEL)
#define KV_OUT_BYTES (KV_BYTES + PERF_N * 4)

#endif
