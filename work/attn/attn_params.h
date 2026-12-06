#ifndef ATTN_PARAMS_H
#define ATTN_PARAMS_H

/* One decode step of multi-head attention against an INT8 KV cache, all heads.
 *   q   : [H][DH] int8 (VMEM parameter)
 *   Kt  : DRAM [H][DH][C_MAX] int8   (K cache stored transposed: a new token appends one column)
 *   V   : DRAM [C_MAX][H][DH] int8   (a new token appends one row of H*DH bytes)
 *   out : DRAM [H][DH] float32
 * Per head (one raster-data-flow tile each of Kt and V):
 *   s[c]  = sum_d q[d] * Kt[d][c]                    int32, outer-product GEMV (lanes = cache positions)
 *   p[c]  = round(32767 * exp((s[c] - max s) * scoreScale))   Q15, scalar float softmax numerator
 *   o[d]  = sum_c p[c] * V[c][d]                     int32, outer-product GEMV (lanes = head dims)
 *   out[d]= o[d] * vScale / sum_c p[c]               float
 * scoreScale = qScale * kScale / sqrt(DH). */
#define DH 64       /* head dim (multiple of 32) */
#define C_MAX 512   /* longest cache the VMEM buffers hold */
#define VEC 32      /* int16 lanes in a dvshortx */
#define PAD 64      /* slack so a 32-lane load past the last valid cache position stays inside the buffer */

#endif
