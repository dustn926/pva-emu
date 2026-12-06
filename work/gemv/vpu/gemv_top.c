/* INT8 GEMV on the VPU: y = W x, W streamed from DRAM as Wt[K][M] column strips. See gemv_params.h. */
#include "../gemv_params.h"

#include <cupva_device.h>

VMEM(A, int8_t, wTileVMEM, RDF_DOUBLE(int8_t, TILE_M, K_MAX));
VMEM(B, int32_t, yTileVMEM, RDF_DOUBLE(int32_t, TILE_M, 1));
VMEM(C, int8_t, xVMEM, K_MAX);
VMEM(C, int32_t, tileCount);
VMEM(C, int32_t, kLen);

VMEM(A, RasterDataFlowHandler, wDataFlowHandler);
VMEM(B, RasterDataFlowHandler, yDataFlowHandler);

/* One TILE_M x K strip: for each 32-output chunk, K multiply-accumulates of a 32-lane int16 vector
 * (sign-extended int8 weights) by the scalar x[k], widened into two 16-lane int32 accumulators. */
static void gemv_tile(int8_t *w, int32_t pitch, int8_t *x, int32_t K, int32_t *y)
{
    for (int32_t c = 0; c < TILE_M / VEC_M; c++)
    {
        AgenWrapper ww;
        ww.size = sizeof(int8_t);
        ww.n1   = K;
        ww.s1   = pitch; /* next row k of the strip */
        agen_A aw = init_A((vchar *)(w + c * VEC_M));
        INIT_AGEN1(aw, ww);

        AgenWrapper wy;
        wy.size = sizeof(int32_t);
        wy.n1   = 2;
        wy.s1   = VEC_M / 2; /* lo then hi 16 outputs */
        agen_B ay = init_B((dvint *)(y + c * VEC_M));
        INIT_AGEN1(ay, wy);
        chess_separator_scheduler();

        dvintx lo, hi;
        for (int32_t k = 0; k < K; k++) chess_prepare_for_pipelining
        {
            dvshortx wv = vchar_dvshortx_load(aw);
            dvmaddhw(wv, (int32_t)x[k], lo, hi, VPU_ROUND_0, k != 0, lo, hi); /* pred 0: acc = a*b */
        }
        vstore_i(lo, ay); /* dvmaddhw keeps int32 lanes split even|odd: interleave back */
        vstore_i(hi, ay);
    }
}

CUPVA_VPU_MAIN()
{
    int32_t wPitch    = cupvaRasterDataFlowGetLinePitch(wDataFlowHandler);
    int32_t yPitch    = cupvaRasterDataFlowGetLinePitch(yDataFlowHandler);
    int32_t wOffset   = 0;
    int32_t yOffset   = 0;
    (void)yPitch;

    cupvaRasterDataFlowTrig(wDataFlowHandler);
    for (int32_t t = 0; t < tileCount; t++)
    {
        cupvaRasterDataFlowSync(wDataFlowHandler);
        cupvaRasterDataFlowTrig(wDataFlowHandler); /* prefetch next strip while computing this one */

        gemv_tile(&wTileVMEM[wOffset], wPitch, xVMEM, kLen, &yTileVMEM[yOffset]);

        wOffset = cupvaRasterDataFlowGetOffset(wDataFlowHandler, wOffset);
        yOffset = cupvaRasterDataFlowGetOffset(yDataFlowHandler, yOffset);
        cupvaRasterDataFlowSync(yDataFlowHandler);
        cupvaRasterDataFlowTrig(yDataFlowHandler);
    }
    cupvaRasterDataFlowSync(yDataFlowHandler);
    return 0;
}
