/* One GPT-2 small decode step on the VPU (d768 / 12 layers / 12 heads / vocab 50257), one program per token.
 * Layouts: gpt2_params.h, weight packing and math mirror: prep.py.
 * INT8 weights (per-output-row scale), dynamic per-tensor INT8 activations, static per-layer INT8 KV cache.
 * GEMVs on the vector unit (outer product); LayerNorm / GELU / softmax / requant on the scalar unit.
 * Everything that does not fit the 3 x 128 KB VMEM is streamed: weights, per-layer LN params, KV cache tiles,
 * and the logits (written out in LCH-float chunks while the LM head runs). */
#include "../gpt2_params.h"

#include <cupva_device.h>

#include <cupva_device_debug.h> /* perfmon */

/* section profiler (GPT2_PROF=1, built as gpt2_prof): perfmon sample at every section switch */
#ifndef GPT2_PROF
#define GPT2_PROF 0
#endif
#if GPT2_PROF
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

/* bank A (~80 KB): weight tiles, K tiles, params tiles */
VMEM(A, int8_t, wTileVMEM, RDF_DOUBLE(int8_t, TM, W_ROWS) + PAD);
VMEM(A, int8_t, ktTileVMEM, RDF_DOUBLE(int8_t, C_MAX, DH) + PAD);
VMEM(A, float, pTileVMEM, RDF_DOUBLE(float, D_MODEL, P_ROWS));
VMEM(A, RasterDataFlowHandler, wDF);
VMEM(A, RasterDataFlowHandler, ktDF);
VMEM(A, RasterDataFlowHandler, pDF);
/* bank B (~76 KB): V tiles, outputs, input embedding */
VMEM(B, int8_t, vTileVMEM, RDF_DOUBLE(int8_t, DH, C_MAX) + PAD);
VMEM(B, float, logitsTileVMEM, RDF_DOUBLE(float, LCH, 1));
VMEM(B, int8_t, kvTileVMEM, RDF_SINGLE(int8_t, KV_OUT_BYTES, 1));
VMEM(B, float, xTileVMEM, RDF_SINGLE(float, D_MODEL, 1));
VMEM(B, RasterDataFlowHandler, vDF);
VMEM(B, RasterDataFlowHandler, logitsDF);
VMEM(B, RasterDataFlowHandler, kvDF);
VMEM(B, RasterDataFlowHandler, xDF);

/* bank C (~45 KB): working buffers */
VMEM(C, int32_t, cacheLen);         /* C = tokens already in the cache */
VMEM(C, float, hBuf, D_MODEL);      /* residual stream */
VMEM(C, float, aBuf, D_MLP);        /* LN output / GELU output */
VMEM(C, float, yBuf, 3 * D_MODEL);  /* GEMV outputs (qkv 2304, fc1 uses aBuf) */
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

static float gelu_f(float x) /* GPT-2 "gelu_new": 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))) */
{
    float u  = 0.7978845608f * (x + 0.044715f * x * x * x);
    float au = u < 0.0f ? -u : u;
    float e  = exp_neg(-2.0f * au);
    float t  = (1.0f - e) / (1.0f + e); /* tanh(|u|) */
    return 0.5f * x * (1.0f + (u < 0.0f ? -t : t));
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

/* y[(s - s0) * 32 + j] for strips s0..s0+ns-1 of W x + b, x already quantized in xq with scale xs;
 * consumes ns * (K/256) tiles of the weight stream. */
static void strips(Flow &w, float xs, int32_t K, int32_t s0, int32_t ns, float *y)
{
    for (int32_t s = 0; s < ns; s++)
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
    (void)s0;
}

/* y[M] = W x + b with x quantized here */
static void linear(Flow &w, const float *x, int32_t K, int32_t M, float *y)
{
    PROF(PROF_QUANT);
    float xs = quant(x, K, xq);
    PROF(PROF_GEMV);
    strips(w, xs, K, 0, M / TM, y);
    PROF(PROF_OTHER);
}

CUPVA_VPU_MAIN()
{
    PerfmonSample s0, s1;
    cupvaPerfmonTakeSample(s0);
#if GPT2_PROF
    for (int32_t i = 0; i < PROF_N; i++)
        profAcc[i] = 0;
    profCur = PROF_OTHER;
    cupvaPerfmonTakeSample(profLast);
#endif
    Flow w  = {0, cupvaRasterDataFlowGetLinePitch(wDF)};
    Flow kt = {0, cupvaRasterDataFlowGetLinePitch(ktDF)};
    Flow vc = {0, cupvaRasterDataFlowGetLinePitch(vDF)};
    Flow pf = {0, cupvaRasterDataFlowGetLinePitch(pDF)};
    Flow lo = {0, 0};
    int32_t C     = cacheLen;
    int32_t len   = C + 1; /* attend to the cache and the new token */
    int8_t *kvOut = kvTileVMEM;

    cupvaRasterDataFlowTrig(xDF);
    cupvaRasterDataFlowTrig(pDF);
    cupvaRasterDataFlowTrig(wDF);
    cupvaRasterDataFlowTrig(ktDF);
    cupvaRasterDataFlowTrig(vDF);
    cupvaRasterDataFlowSync(xDF);
    for (int32_t i = 0; i < D_MODEL; i++)
        hBuf[i] = xTileVMEM[i];

    for (int32_t l = 0; l < N_LAYER; l++)
    {
        cupvaRasterDataFlowSync(pDF);
        cupvaRasterDataFlowTrig(pDF); /* next layer's params (the last trigger fetches ln_f) */
        const float *P = &pTileVMEM[pf.off];
        float kS = P[4 * pf.pitch], vS = P[4 * pf.pitch + 1];

        /* ---- attention */
        PROF(PROF_LN);
        layernorm(hBuf, P, P + pf.pitch, aBuf);
        PROF(PROF_OTHER);
        linear(w, aBuf, D_MODEL, 3 * D_MODEL, yBuf); /* [q | k | v], each [H][DH] */
        PROF(PROF_ATTN);
        float qs  = quant(yBuf, D_MODEL, qq);
        float ikS = 1.0f / kS, ivS = 1.0f / vS;
        for (int32_t i = 0; i < D_MODEL; i++)
        {
            kq[i] = sat8(yBuf[D_MODEL + i] * ikS);
            vq[i] = sat8(yBuf[2 * D_MODEL + i] * ivS);
            kvOut[(2 * l) * D_MODEL + i]     = kq[i];
            kvOut[(2 * l + 1) * D_MODEL + i] = vq[i];
        }
        float sScale = qs * kS * 0.125f; /* 1/sqrt(64) */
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
            float k = vS / (float)psum;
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
        layernorm(hBuf, P + 2 * pf.pitch, P + 3 * pf.pitch, aBuf);
        PROF(PROF_OTHER);
        linear(w, aBuf, D_MODEL, D_MLP, aBuf + 0); /* in place is fine: x is quantized before any output */
        PROF(PROF_GELU);
        for (int32_t i = 0; i < D_MLP; i++)
            aBuf[i] = gelu_f(aBuf[i]);
        PROF(PROF_OTHER);
        linear(w, aBuf, D_MLP, D_MODEL, yBuf);
        for (int32_t i = 0; i < D_MODEL; i++)
            hBuf[i] += yBuf[i];
        pf.off = cupvaRasterDataFlowGetOffset(pDF, pf.off);
    }

    /* ---- final LN + LM head, logits streamed out LCH floats at a time */
    cupvaRasterDataFlowSync(pDF);
    const float *P = &pTileVMEM[pf.off];
    PROF(PROF_LN);
    layernorm(hBuf, P, P + pf.pitch, aBuf);
    PROF(PROF_QUANT);
    float xs = quant(aBuf, D_MODEL, xq);
    PROF(PROF_HEAD);
    for (int32_t ch = 0; ch < VOCAB_PAD / LCH; ch++)
    {
        cupvaRasterDataFlowSync(logitsDF);
        strips(w, xs, D_MODEL, ch * (LCH / TM), LCH / TM, &logitsTileVMEM[lo.off]);
        cupvaRasterDataFlowTrig(logitsDF);
        lo.off = cupvaRasterDataFlowGetOffset(logitsDF, lo.off);
    }
    PROF(PROF_OTHER);

    int32_t *perf = (int32_t *)(kvOut + KV_BYTES);
    cupvaPerfmonTakeSample(s1);
    for (int32_t i = 0; i < PERF_N; i++)
        perf[i] = i < PERFMON_COUNT ? cupvaPerfmonReportRaw(s0, s1, (PerfmonCounters)i) : 0;
#if GPT2_PROF
    prof(PROF_OTHER);
    for (int32_t i = 0; i < PROF_N; i++)
        perf[PROF_BASE + i] = profAcc[i];
#endif

    cupvaRasterDataFlowSync(kvDF);
    cupvaRasterDataFlowTrig(kvDF);
    cupvaRasterDataFlowSync(logitsDF);
    cupvaRasterDataFlowSync(kvDF);
    /* drain the weight stream's padding tiles: a dataflow must be complete when the program exits
     * (else CUPVA_DATA_FLOW_ACTIVE_AFTER_VPU_EXIT); the final trigger past the end returns immediately */
    for (int32_t i = W_TILES; i < W_TILES_PAD; i++)
    {
        cupvaRasterDataFlowSync(wDF);
        cupvaRasterDataFlowTrig(wDF);
    }
    cupvaRasterDataFlowSync(wDF);
    return 0;
}
