/* KV-cache decode attention on the VPU. Layouts and math: see attn_params.h. */
#include "../attn_params.h"

#include <cupva_device.h>

VMEM(A, int8_t, ktTileVMEM, RDF_DOUBLE(int8_t, C_MAX, DH) + PAD);
VMEM(B, int8_t, vTileVMEM, RDF_DOUBLE(int8_t, DH, C_MAX) + PAD);
VMEM(C, float, oTileVMEM, RDF_DOUBLE(float, DH, 1));
VMEM(A, RasterDataFlowHandler, ktDataFlowHandler);
VMEM(B, RasterDataFlowHandler, vDataFlowHandler);
VMEM(C, RasterDataFlowHandler, oDataFlowHandler);

VMEM(C, int8_t, qVMEM, 16 * DH); /* up to 16 heads */
VMEM(C, int32_t, numHeads);
VMEM(C, int32_t, cacheLen);
VMEM(C, float, scoreScale);
VMEM(C, float, vScale);

VMEM(C, int32_t, sVMEM, C_MAX + VEC);  /* scores, padded to whole vectors */
VMEM(C, int16_t, pVMEM, C_MAX + VEC);  /* Q15 softmax numerators */
VMEM(C, int32_t, oVMEM, DH);

/* acc[0..nOut) = sum_{r<nRed} coef[r] * mat[r*pitch + 0..nOut), nOut rounded up to 32.
 * mat is int8 (sign-extended to int16 lanes); coef is a scalar per reduction step. */
template <typename T>
static void gemv_outer(int8_t *mat, int32_t pitch, T *coef, int32_t nRed, int32_t nOut, int32_t *acc)
{
    for (int32_t c = 0; c < nOut; c += VEC)
    {
        AgenWrapper wm;
        wm.size = sizeof(int8_t);
        wm.n1   = nRed;
        wm.s1   = pitch;
        agen_A am = init_A((vchar *)(mat + c));
        INIT_AGEN1(am, wm);

        AgenWrapper wo;
        wo.size = sizeof(int32_t);
        wo.n1   = 2;
        wo.s1   = VEC / 2;
        agen_B ao = init_B((dvint *)(acc + c));
        INIT_AGEN1(ao, wo);
        chess_separator_scheduler();

        dvintx lo, hi;
        for (int32_t r = 0; r < nRed; r++) chess_prepare_for_pipelining
        {
            dvshortx m = vchar_dvshortx_load(am);
            dvmaddhw(m, (int32_t)coef[r], lo, hi, VPU_ROUND_0, r != 0, lo, hi);
        }
        vstore_i(lo, ao); /* dvmaddhw keeps int32 lanes split even|odd */
        vstore_i(hi, ao);
    }
}

/* e^x for x <= 0: 2^(x*log2 e) = 2^n * 2^f, f in [0,1), 2^f by a degree-5 polynomial (rel. err ~2e-6). */
static float exp_neg(float x)
{
    float t = x * 1.44269504f;
    if (t < -126.0f)
        return 0.0f;
    int32_t n = (int32_t)t;
    if ((float)n > t)
        n -= 1; /* floor */
    float f = t - (float)n;
    float p = 1.0f + f * (0.693147182f + f * (0.240226507f + f * (0.0555041087f + f * (0.00961812911f + f * 0.00133335581f))));
    union
    {
        int32_t i;
        float f;
    } s;
    s.i = (n + 127) << 23;
    return p * s.f;
}

CUPVA_VPU_MAIN()
{
    int32_t ktPitch = cupvaRasterDataFlowGetLinePitch(ktDataFlowHandler);
    int32_t vPitch  = cupvaRasterDataFlowGetLinePitch(vDataFlowHandler);
    int32_t ktOff = 0, vOff = 0, oOff = 0;
    int32_t C = cacheLen;

    cupvaRasterDataFlowTrig(ktDataFlowHandler);
    cupvaRasterDataFlowTrig(vDataFlowHandler);
    for (int32_t h = 0; h < numHeads; h++)
    {
        cupvaRasterDataFlowSync(ktDataFlowHandler);
        cupvaRasterDataFlowTrig(ktDataFlowHandler);

        /* scores: lanes = cache positions, reduction over the head dim */
        gemv_outer(&ktTileVMEM[ktOff], ktPitch, &qVMEM[h * DH], DH, C, sVMEM);

        /* softmax numerators in Q15 (only the first C scores are valid) */
        int32_t smax = sVMEM[0];
        for (int32_t c = 1; c < C; c++)
            smax = max(smax, sVMEM[c]);
        int32_t psum = 0;
        for (int32_t c = 0; c < C; c++)
        {
            int32_t pc = (int32_t)(32767.0f * exp_neg((float)(sVMEM[c] - smax) * scoreScale) + 0.5f);
            pVMEM[c]   = (int16_t)pc;
            psum += pc;
        }

        cupvaRasterDataFlowSync(vDataFlowHandler);
        cupvaRasterDataFlowTrig(vDataFlowHandler);

        /* context: lanes = head dims, reduction over cache positions */
        gemv_outer(&vTileVMEM[vOff], vPitch, pVMEM, C, DH, oVMEM);

        float k = vScale / (float)psum;
        for (int32_t d = 0; d < DH; d++)
            oTileVMEM[oOff + d] = (float)oVMEM[d] * k;

        ktOff = cupvaRasterDataFlowGetOffset(ktDataFlowHandler, ktOff);
        vOff  = cupvaRasterDataFlowGetOffset(vDataFlowHandler, vOff);
        oOff  = cupvaRasterDataFlowGetOffset(oDataFlowHandler, oOff);
        cupvaRasterDataFlowSync(oDataFlowHandler);
        cupvaRasterDataFlowTrig(oDataFlowHandler);
    }
    cupvaRasterDataFlowSync(oDataFlowHandler);
    return 0;
}
