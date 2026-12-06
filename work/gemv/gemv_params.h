#ifndef GEMV_PARAMS_H
#define GEMV_PARAMS_H

/* y[M] (int32) = W[M,K] (int8) . x[K] (int8)
 * W is stored transposed in DRAM, Wt[K][M] (row k = column k of W), so a vector load of
 * 32 consecutive bytes of row k gives W[m..m+31, k] -> outer-product accumulation,
 * acc[m..m+31] += Wt[k, m..m+31] * x[k], with no horizontal reduction.
 * The raster data flow streams Wt in column strips of TILE_M outputs x K rows. */
#define TILE_M 32   /* outputs per tile (multiple of 32 = one dvshortx); 2 x 32 x K_MAX bytes must fit VMEM A */
#define K_MAX 1024  /* largest reduction length the VMEM buffers are sized for */
#define VEC_M 32    /* int16 lanes in a dvshortx */

#endif
