/* One TinyLM decode step on the VPU. Layouts: lmdec_params.h, weight packing and math mirror: prep.py.
 * INT8 weights (per-output-row scale), dynamic per-tensor INT8 activations, static per-layer INT8 KV cache.
 * GEMVs on the vector unit (outer product); LayerNorm / GELU / softmax / requant on the scalar unit. */
#include "../lmdec_params.h"

#include <cupva_device.h>

/* perfmon only on real silicon (the EMU has no cycle model) */
#ifndef LMDEC_PERF
#if defined(PVA_BUILD_MODE) && defined(PVA_EMU) && PVA_BUILD_MODE == PVA_EMU
#define LMDEC_PERF 0
#else
#define LMDEC_PERF 1
#endif
#endif
#if LMDEC_PERF
#include <cupva_device_debug.h>
#endif

/* section profiler (LMDEC_PROF=1, built as lmdec_prof): perfmon sample at every section switch */
#ifndef LMDEC_PROF
#define LMDEC_PROF 0
#endif
#if LMDEC_PROF && LMDEC_PERF
static PerfmonSample profLast;
static int32_t profCur;
static int32_t profAcc[PROF_N];
static int32_t cyc(PerfmonSample const &a, PerfmonSample const &b)
{
    return cupvaPerfmonReportRaw(a, b, PERFMON_NO_INSTRUCTION) + cupvaPerfmonReportRaw(a, b, PERFMON_VALID_INSTRUCTION) +
           cupvaPerfmonReportRaw(a, b, PERFMON_STALL_INSTRUCTION_DECODE) + cupvaPerfmonReportRaw(a, b, PERFMON_VPU_WAITING);
}
static void prof(int32_t next)
{
    PerfmonSample s;
    cupvaPerfmonTakeSample(s);
    profAcc[profCur] += cyc(profLast, s);
    profLast = s;
    profCur  = next;
}
#define PROF(x) prof(x)
#else
#define PROF(x) ((void)0)
#endif

VMEM(A, int8_t, wTileVMEM, RDF_DOUBLE(int8_t, TM, W_ROWS) + PAD);
VMEM(A, int8_t, ktTileVMEM, RDF_DOUBLE(int8_t, C_MAX, DH) + PAD);
VMEM(B, int8_t, vTileVMEM, RDF_DOUBLE(int8_t, DH, C_MAX) + PAD);
VMEM(B, float, logitsTileVMEM, RDF_DOUBLE(float, VOCAB, 1));
VMEM(B, int8_t, kvTileVMEM, RDF_DOUBLE(int8_t, KV_OUT_BYTES, 1));
VMEM(A, RasterDataFlowHandler, wDF);
VMEM(A, RasterDataFlowHandler, ktDF);
VMEM(B, RasterDataFlowHandler, vDF);
VMEM(B, RasterDataFlowHandler, logitsDF);
VMEM(B, RasterDataFlowHandler, kvDF);

VMEM(C, float, xIn, D_MODEL);                              /* embedding + position of the new token */
VMEM(C, float, lnKvTileVMEM, RDF_SINGLE(float, D_MODEL, P_ROWS)); /* rows: LN gamma,beta x9; kScale[L] vScale[L] */
VMEM(C, RasterDataFlowHandler, pDF);
VMEM(C, int32_t, cacheLen);                                /* C = tokens already in the cache */

VMEM(C, float, hBuf, D_MODEL);      /* residual stream */
VMEM(C, float, aBuf, D_MLP);        /* LN output / GELU output */
VMEM(C, float, yBuf, 3 * D_MODEL);  /* GEMV outputs (qkv up to 768, fc1 uses aBuf) */
VMEM(C, int8_t, xq, D_MLP + VEC);   /* quantized GEMV input */
VMEM(C, int32_t, acc, VEC);
VMEM(C, int32_t, tmp, VEC);
VMEM(C, int8_t, qq, D_MODEL);
VMEM(C, int8_t, kq, D_MODEL);
VMEM(C, int8_t, vq, D_MODEL);
VMEM(C, int32_t, sBuf, C_MAX + VEC);
VMEM(C, int16_t, pBuf, C_MAX + VEC);
VMEM(C, int32_t, oBuf, DH);
VMEM(C, float, ctx, D_MODEL);

/* ---------------------------------------------------------------- vector GEMV core (see work/gemv) */
template <typename T>
static void gemv_outer(int8_t *mat, int32_t pitch, T *coef, int32_t nRed, int32_t nOut, int32_t *out)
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
        agen_B ao = init_B((dvint *)(out + c));
        INIT_AGEN1(ao, wo);
        chess_separator_scheduler();

        dvintx lo, hi;
        for (int32_t r = 0; r < nRed; r++) chess_prepare_for_pipelining
        {
            dvshortx m = vchar_dvshortx_load(am);
            dvmaddhw(m, (int32_t)coef[r], lo, hi, VPU_ROUND_0, r != 0, lo, hi);
        }
        vstore_i(lo, ao);
        vstore_i(hi, ao);
    }
}

/* ---------------------------------------------------------------- scalar math (no libm on the VPU) */
static float exp_neg(float x) /* e^x, x <= 0 */
{
    float t = x * 1.44269504f;
    if (t < -126.0f)
        return 0.0f;
    int32_t n = (int32_t)t;
    if ((float)n > t)
        n -= 1;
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

static float rsqrt_f(float x)
{
    union
    {
        float f;
        int32_t i;
    } u;
    u.f     = x;
    u.i     = 0x5f3759df - (u.i >> 1);
    float y = u.f;
    for (int32_t i = 0; i < 3; i++)
        y = y * (1.5f - 0.5f * x * y * y);
    return y;
}

static float gelu_f(float x) /* exact-erf GELU, erf by Abramowitz-Stegun 7.1.26 (|err| < 1.5e-7) */
{
    float z  = x * 0.70710678f;
    float az = z < 0.0f ? -z : z;
    float t  = 1.0f / (1.0f + 0.3275911f * az);
    float e  = 1.0f - t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f)))) *
                         exp_neg(-az * az);
    return 0.5f * x * (1.0f + (z < 0.0f ? -e : e));
}

static int8_t sat8(float v)
{
    int32_t i = (int32_t)(v + (v >= 0.0f ? 0.5f : -0.5f));
    return (int8_t)(i > 127 ? 127 : (i < -127 ? -127 : i));
}

static float quant(const float *v, int32_t n, int8_t *q) /* dynamic per-tensor symmetric INT8 */
{
    float m = 0.0f;
    for (int32_t i = 0; i < n; i++)
    {
        float a = v[i] < 0.0f ? -v[i] : v[i];
        m       = a > m ? a : m;
    }
    float s   = m > 1e-12f ? m / 127.0f : 1e-12f;
    float inv = 1.0f / s;
    for (int32_t i = 0; i < n; i++)
        q[i] = sat8(v[i] * inv);
    return s;
}

static void layernorm(const float *x, const float *g, const float *b, float *y)
{
    float m = 0.0f, v = 0.0f;
    for (int32_t i = 0; i < D_MODEL; i++)
        m += x[i];
    m /= D_MODEL;
    for (int32_t i = 0; i < D_MODEL; i++)
        v += (x[i] - m) * (x[i] - m);
    float r = rsqrt_f(v / D_MODEL + 1e-5f);
    for (int32_t i = 0; i < D_MODEL; i++)
        y[i] = (x[i] - m) * r * g[i] + b[i];
}

/* ---------------------------------------------------------------- streamed linear layer */
struct Flow
{
    int32_t off, pitch;
};

/* y[M] = W x + b with x quantized here; consumes (M/32)*(K/256) tiles of the weight stream. */
static void linear(Flow &w, const float *x, int32_t K, int32_t M, float *y)
{
    PROF(PROF_QUANT);
    float xs = quant(x, K, xq);
    PROF(PROF_GEMV);
    for (int32_t s = 0; s < M / TM; s++)
    {
        for (int32_t c = 0; c < K / KCH; c++)
        {
            cupvaRasterDataFlowSync(wDF);
            cupvaRasterDataFlowTrig(wDF); /* prefetch the next tile */
            int8_t *t = &wTileVMEM[w.off];
            gemv_outer(t, w.pitch, &xq[c * KCH], KCH, TM, c == 0 ? acc : tmp);
            if (c > 0)
                for (int32_t j = 0; j < TM; j++)
                    acc[j] += tmp[j];
            if (c == K / KCH - 1)
                for (int32_t j = 0; j < TM; j++)
                {
                    float sc = *(float *)(t + (KCH + j / 8) * w.pitch + (j % 8) * 4);
                    float bi = *(float *)(t + (KCH + 4 + j / 8) * w.pitch + (j % 8) * 4);
                    y[s * TM + j] = (float)acc[j] * sc * xs + bi;
                }
            w.off = cupvaRasterDataFlowGetOffset(wDF, w.off);
        }
    }
    PROF(PROF_OTHER);
}

CUPVA_VPU_MAIN()
{
#if LMDEC_PERF
    PerfmonSample s0, s1;
    cupvaPerfmonTakeSample(s0);
#endif
#if LMDEC_PROF && LMDEC_PERF
    for (int32_t i = 0; i < PROF_N; i++)
        profAcc[i] = 0;
    profCur = PROF_OTHER;
    cupvaPerfmonTakeSample(profLast);
#endif
    Flow w  = {0, cupvaRasterDataFlowGetLinePitch(wDF)};
    Flow kt = {0, cupvaRasterDataFlowGetLinePitch(ktDF)};
    Flow vc = {0, cupvaRasterDataFlowGetLinePitch(vDF)};
    int32_t C   = cacheLen;
    int32_t len = C + 1; /* attend to the cache and the new token */
    int8_t *kvOut = kvTileVMEM;
    /* parameters arrive by DMA (a large VMEM parameter array is rejected by the host API) */
    cupvaRasterDataFlowTrig(pDF);
    cupvaRasterDataFlowSync(pDF);
    int32_t pp      = cupvaRasterDataFlowGetLinePitch(pDF);
    const float *P  = lnKvTileVMEM;
    const float *kS = P + 18 * pp;
    const float *vS = kS + N_LAYER;

    cupvaRasterDataFlowTrig(wDF);
    cupvaRasterDataFlowTrig(ktDF);
    cupvaRasterDataFlowTrig(vDF);

    linear(w, xIn, D_MODEL, D_MODEL, hBuf); /* input projection (the 1x1 conv) */

    for (int32_t l = 0; l < N_LAYER; l++)
    {
        /* ---- attention */
        PROF(PROF_LN);
        layernorm(hBuf, P + (4 * l) * pp, P + (4 * l + 1) * pp, aBuf);
        PROF(PROF_OTHER);
        linear(w, aBuf, D_MODEL, 3 * D_MODEL, yBuf); /* [q | k | v], each [H][DH] */
        PROF(PROF_ATTN);
        float qs  = quant(yBuf, D_MODEL, qq);
        float ikS = 1.0f / kS[l], ivS = 1.0f / vS[l];
        for (int32_t i = 0; i < D_MODEL; i++)
        {
            kq[i] = sat8(yBuf[D_MODEL + i] * ikS);
            vq[i] = sat8(yBuf[2 * D_MODEL + i] * ivS);
            kvOut[(2 * l) * D_MODEL + i]     = kq[i];
            kvOut[(2 * l + 1) * D_MODEL + i] = vq[i];
        }
        float sScale = qs * kS[l] * 0.125f; /* 1/sqrt(64) */
        for (int32_t hd = 0; hd < N_HEAD; hd++)
        {
            cupvaRasterDataFlowSync(ktDF);
            cupvaRasterDataFlowTrig(ktDF);
            int8_t *ktT = &ktTileVMEM[kt.off];
            for (int32_t d = 0; d < DH; d++)
                ktT[d * kt.pitch + C] = kq[hd * DH + d]; /* new token = column C */
            gemv_outer(ktT, kt.pitch, &qq[hd * DH], DH, len, sBuf);

            int32_t smax = sBuf[0];
            for (int32_t c = 1; c < len; c++)
                smax = max(smax, sBuf[c]);
            int32_t psum = 0;
            for (int32_t c = 0; c < len; c++)
            {
                int32_t pc = (int32_t)(32767.0f * exp_neg((float)(sBuf[c] - smax) * sScale) + 0.5f);
                pBuf[c]    = (int16_t)pc;
                psum += pc;
            }

            cupvaRasterDataFlowSync(vDF);
            cupvaRasterDataFlowTrig(vDF);
            int8_t *vT = &vTileVMEM[vc.off];
            for (int32_t d = 0; d < DH; d++)
                vT[C * vc.pitch + d] = vq[hd * DH + d]; /* new token = row C */
            gemv_outer(vT, vc.pitch, pBuf, len, DH, oBuf);
            float k = vS[l] / (float)psum;
            for (int32_t d = 0; d < DH; d++)
                ctx[hd * DH + d] = (float)oBuf[d] * k;

            kt.off = cupvaRasterDataFlowGetOffset(ktDF, kt.off);
            vc.off = cupvaRasterDataFlowGetOffset(vDF, vc.off);
        }
        PROF(PROF_OTHER);
        linear(w, ctx, D_MODEL, D_MODEL, yBuf);
        for (int32_t i = 0; i < D_MODEL; i++)
            hBuf[i] += yBuf[i];

        /* ---- MLP */
        PROF(PROF_LN);
        layernorm(hBuf, P + (4 * l + 2) * pp, P + (4 * l + 3) * pp, aBuf);
        PROF(PROF_OTHER);
        linear(w, aBuf, D_MODEL, D_MLP, aBuf + 0); /* in place is fine: x is quantized before any output */
        PROF(PROF_GELU);
        for (int32_t i = 0; i < D_MLP; i++)
            aBuf[i] = gelu_f(aBuf[i]);
        PROF(PROF_OTHER);
        linear(w, aBuf, D_MLP, D_MODEL, yBuf);
        for (int32_t i = 0; i < D_MODEL; i++)
            hBuf[i] += yBuf[i];
    }

    PROF(PROF_LN);
    layernorm(hBuf, P + 16 * pp, P + 17 * pp, aBuf);
    PROF(PROF_OTHER);
    linear(w, aBuf, D_MODEL, VOCAB, logitsTileVMEM);

    int32_t *perf = (int32_t *)(kvOut + KV_BYTES);
#if LMDEC_PERF
    cupvaPerfmonTakeSample(s1);
    for (int32_t i = 0; i < PERF_N; i++)
        perf[i] = i < PERFMON_COUNT ? cupvaPerfmonReportRaw(s0, s1, (PerfmonCounters)i) : 0;
#if LMDEC_PROF
    prof(PROF_OTHER);
    for (int32_t i = 0; i < PROF_N; i++)
        perf[PROF_BASE + i] = profAcc[i];
#endif
#else
    for (int32_t i = 0; i < PERF_N; i++)
        perf[i] = 0;
#endif

    cupvaRasterDataFlowSync(logitsDF);
    cupvaRasterDataFlowTrig(logitsDF);
    cupvaRasterDataFlowSync(kvDF);
    cupvaRasterDataFlowTrig(kvDF);
    cupvaRasterDataFlowSync(logitsDF);
    cupvaRasterDataFlowSync(kvDF);
    return 0;
}
