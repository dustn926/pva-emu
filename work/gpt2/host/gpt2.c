/* Autoregressive GPT-2 small decode on the VPU, one program submit per token (layouts in gpt2_params.h).
 *   gpt2 -w wstream.bin -p params.bin -x emb.bin -n N -o logits_pva.bin [-r R] [-t timing.csv]
 * Teacher forcing: step t feeds row t of emb.bin (wte + wpe of the test text) and stores the logits [VOCAB].
 * -r R : submit each step's program R times (the step is idempotent) and report the median
 * -t   : per-token CSV: build ms (program create + dataflow compile), submit->fence ms, perfmon counters
 * Step t: cache holds t tokens; the VPU returns logits and the new token's int8 k/v, which the host
 * appends to the DRAM caches (Kt column t, V row t) before the next step. */
#include "gpt2_params.h"

#include <cupva_host.h>
#include <cupva_platform.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define CHECK(__v)                                                              \
    do                                                                          \
    {                                                                           \
        cupvaError_t __e = (__v);                                               \
        if (__e != CUPVA_ERROR_NONE)                                            \
        {                                                                       \
            char const *__m = "";                                               \
            CupvaGetLastError(&__m);                                            \
            printf("cuPVA error %d at %s:%d: %s\n", (int)__e, __FILE__, __LINE__, __m); \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

/* GPT2_DEV selects the device image: gpt2_dev, or gpt2_prof_dev for the profiling build */
#ifndef GPT2_DEV
#define GPT2_DEV gpt2_dev
#endif
#define DECLARE_EXEC(x) PVA_DECLARE_EXECUTABLE(x)
#define EXEC_DATA(x) PVA_EXECUTABLE_DATA(x)
#define EXEC_SIZE(x) PVA_EXECUTABLE_SIZE(x)
DECLARE_EXEC(GPT2_DEV)

#define KV_ROW (N_LAYER * N_HEAD * DH) /* = N_LAYER * D_MODEL */

static void *readAll(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    if (!f)
    {
        printf("cannot open %s\n", path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    *n = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    void *b = malloc(*n);
    if (fread(b, 1, *n, f) != *n)
        exit(1);
    fclose(f);
    return b;
}

static double nowMs(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static int cmpDouble(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void *devPtr(cupvaCmd_t *prog, const char *name)
{
    cupvaParameter_t p;
    void *ptr;
    CHECK(CupvaCmdProgramGetParameter(prog, &p, name));
    CHECK(CupvaParameterGetDevicePointer(&p, (void const **)&ptr));
    return ptr;
}

/* the handler parameter must outlive CupvaCmdProgramCompileDataFlows: keep it in caller storage */
static void addRdf(cupvaCmd_t *prog, cupvaParameter_t *h, const char *handler, const char *tile,
                   cupvaRasterDataFlowParams_t *rp)
{
    cupvaDataFlow_t df;
    CHECK(CupvaCmdProgramAddDataFlowHead(prog, &df, CUPVA_RASTER_DATAFLOW, 0, 1.0F));
    CHECK(CupvaCmdProgramGetParameter(prog, h, handler));
    rp->handler       = h;
    rp->ptrTileBuffer = devPtr(prog, tile);
    CHECK(CupvaRasterDataFlowSetParams(df, rp));
}

/* PVA_VPU=0|1 pins the stream to that VPU (Orin's PVA has two); unset/other = CUPVA_VPU_ANY */
static cupvaAffinityType_t vpu_from_env(void)
{
    const char *v = getenv("PVA_VPU");
    if (v && !strcmp(v, "0")) return CUPVA_VPU0;
    if (v && !strcmp(v, "1")) return CUPVA_VPU1;
    return CUPVA_VPU_ANY;
}

int main(int argc, char **argv)
{
    const char *wPath = "wstream.bin", *pPath = "params.bin", *xPath = "emb.bin", *oPath = "logits_pva.bin";
    int32_t N = 1;
    int opt;
    int32_t R = 1;
    const char *tPath = NULL;
    while ((opt = getopt(argc, argv, "w:p:x:n:o:r:t:")) != -1)
    {
        switch (opt)
        {
        case 'w': wPath = optarg; break;
        case 'p': pPath = optarg; break;
        case 'x': xPath = optarg; break;
        case 'n': N = atoi(optarg); break;
        case 'o': oPath = optarg; break;
        case 'r': R = atoi(optarg) < 1 ? 1 : atoi(optarg); break;
        case 't': tPath = optarg; break;
        default: return 1;
        }
    }
    if (N < 1 || N > C_MAX)
    {
        printf("N must be in 1..%d\n", C_MAX);
        return 1;
    }
    size_t wBytes, pBytes, xBytes;
    int8_t *wHost  = (int8_t *)readAll(wPath, &wBytes);
    float *params  = (float *)readAll(pPath, &pBytes);
    float *emb     = (float *)readAll(xPath, &xBytes);
    int32_t tiles  = (int32_t)(wBytes / (W_ROWS * TM));
    if (pBytes != (size_t)(N_LAYER + 1) * P_ROWS * D_MODEL * sizeof(float) ||
        xBytes < (size_t)N * D_MODEL * sizeof(float) || tiles != W_TILES_PAD)
    {
        printf("bad params/emb size\n");
        return 1;
    }

    cupvaExecutable_t exec;
    CHECK(CupvaExecutableCreate(&exec, EXEC_DATA(GPT2_DEV), EXEC_SIZE(GPT2_DEV)));

    float *p_d, *p_h;
    CHECK(CupvaMemAlloc((void **)&p_d, pBytes, CUPVA_READ_WRITE, CUPVA_ALLOC_DRAM));
    CHECK(CupvaMemGetHostPointer((void **)&p_h, p_d));
    memcpy(p_h, params, pBytes);
    int8_t *w_d, *w_h, *kt_d, *kt_h, *v_d, *v_h, *kv_d, *kv_h;
    float *lg_d, *lg_h, *x_d, *x_h;
    size_t ktBytes = (size_t)KV_ROW * C_MAX, vBytes = (size_t)C_MAX * KV_ROW;
    CHECK(CupvaMemAlloc((void **)&w_d, wBytes, CUPVA_READ_WRITE, CUPVA_ALLOC_DRAM));
    CHECK(CupvaMemGetHostPointer((void **)&w_h, w_d));
    CHECK(CupvaMemAlloc((void **)&kt_d, ktBytes, CUPVA_READ_WRITE, CUPVA_ALLOC_DRAM));
    CHECK(CupvaMemGetHostPointer((void **)&kt_h, kt_d));
    CHECK(CupvaMemAlloc((void **)&v_d, vBytes, CUPVA_READ_WRITE, CUPVA_ALLOC_DRAM));
    CHECK(CupvaMemGetHostPointer((void **)&v_h, v_d));
    CHECK(CupvaMemAlloc((void **)&kv_d, KV_OUT_BYTES, CUPVA_READ_WRITE, CUPVA_ALLOC_DRAM));
    CHECK(CupvaMemGetHostPointer((void **)&kv_h, kv_d));
    CHECK(CupvaMemAlloc((void **)&lg_d, VOCAB_PAD * sizeof(float), CUPVA_READ_WRITE, CUPVA_ALLOC_DRAM));
    CHECK(CupvaMemGetHostPointer((void **)&lg_h, lg_d));
    CHECK(CupvaMemAlloc((void **)&x_d, D_MODEL * sizeof(float), CUPVA_READ_WRITE, CUPVA_ALLOC_DRAM));
    CHECK(CupvaMemGetHostPointer((void **)&x_h, x_d));
    memcpy(w_h, wHost, wBytes);
    memset(kt_h, 0, ktBytes);
    memset(v_h, 0, vBytes);

    cupvaSyncObj_t sync;
    cupvaStream_t stream;
    CHECK(CupvaSyncObjCreate(&sync, false, CUPVA_SIGNALER_WAITER, CUPVA_SYNC_YIELD));
    CHECK(CupvaStreamCreate(&stream, CUPVA_PVA0, vpu_from_env()));

    float *logits = (float *)malloc((size_t)N * VOCAB * sizeof(float));
    double total = 0.0, totalBuild = 0.0;
    double *runs = (double *)malloc((size_t)R * sizeof(double));
    FILE *tf     = tPath ? fopen(tPath, "w") : NULL;
    if (tf)
    {
        fprintf(tf, "token,build_ms,run_ms_median,run_ms_min");
        for (int32_t i = 0; i < PERF_N; i++)
            fprintf(tf, ",pm%d", i);
        fprintf(tf, "\n");
    }
    for (int32_t t = 0; t < N; t++)
    {
        int32_t len = t + 1;
        double tb   = nowMs();
        cupvaCmd_t prog;
        CHECK(CupvaCmdProgramCreate(&prog, exec));
        cupvaParameter_t p, hnd[7];
        memcpy(x_h, &emb[(size_t)t * D_MODEL], D_MODEL * sizeof(float));
        CHECK(CupvaCmdProgramGetParameter(&prog, &p, "cacheLen"));
        CHECK(CupvaParameterSetValueScalar(&p, &t, sizeof(int32_t)));

        cupvaRasterDataFlowParams_t pp = {.ptrSrc = p_d, .linePitchSrc = D_MODEL, .srcWidth = D_MODEL,
                                          .srcHeight = (N_LAYER + 1) * P_ROWS, .tileWidth = D_MODEL,
                                          .tileHeight = P_ROWS, .bpp = sizeof(float)};
        addRdf(&prog, &hnd[0], "pDF", "pTileVMEM", &pp);
        cupvaRasterDataFlowParams_t xp = {.ptrSrc = x_d, .linePitchSrc = D_MODEL, .srcWidth = D_MODEL,
                                          .srcHeight = 1, .tileWidth = D_MODEL, .tileHeight = 1,
                                          .bpp = sizeof(float)};
        addRdf(&prog, &hnd[6], "xDF", "xTileVMEM", &xp);
        cupvaRasterDataFlowParams_t wp = {.ptrSrc = w_d, .linePitchSrc = TM * W_GRID, .srcWidth = TM * W_GRID,
                                          .srcHeight = tiles / W_GRID * W_ROWS,
                                          .tileWidth = TM, .tileHeight = W_ROWS, .bpp = 1};
        addRdf(&prog, &hnd[1], "wDF", "wTileVMEM", &wp);
        cupvaRasterDataFlowParams_t kp = {.ptrSrc = kt_d, .linePitchSrc = C_MAX, .srcWidth = len, .srcHeight = KV_ROW,
                                          .tileWidth = len, .tileHeight = DH, .bpp = 1};
        addRdf(&prog, &hnd[2], "ktDF", "ktTileVMEM", &kp);
        cupvaRasterDataFlowParams_t vp = {.ptrSrc = v_d, .linePitchSrc = KV_ROW, .srcWidth = KV_ROW, .srcHeight = len,
                                          .tileWidth = DH, .tileHeight = len, .bpp = 1};
        addRdf(&prog, &hnd[3], "vDF", "vTileVMEM", &vp);
        cupvaRasterDataFlowParams_t lp = {.ptrDst = lg_d, .linePitchDst = LCH, .dstWidth = LCH,
                                          .dstHeight = VOCAB_PAD / LCH, .tileWidth = LCH, .tileHeight = 1,
                                          .bpp = sizeof(float)};
        addRdf(&prog, &hnd[4], "logitsDF", "logitsTileVMEM", &lp);
        cupvaRasterDataFlowParams_t op = {.ptrDst = kv_d, .linePitchDst = KV_OUT_BYTES, .dstWidth = KV_OUT_BYTES,
                                          .dstHeight = 1, .tileWidth = KV_OUT_BYTES, .tileHeight = 1, .bpp = 1};
        addRdf(&prog, &hnd[5], "kvDF", "kvTileVMEM", &op);
        CHECK(CupvaCmdProgramCompileDataFlows(&prog));
        double build = nowMs() - tb;
        totalBuild += build;

        for (int32_t r = 0; r < R; r++)
        {
            cupvaFence_t fence;
            cupvaCmd_t rf;
            CHECK(CupvaFenceInit(&fence, sync));
            CHECK(CupvaCmdRequestFencesInit(&rf, &fence, 1));
            cupvaCmd_t const *cmds[2]  = {&prog, &rf};
            cupvaCmdStatus_t status[2] = {NULL, NULL};
            double t0                  = nowMs();
            CHECK(CupvaStreamSubmit(stream, cmds, status, 2, CUPVA_IN_ORDER, -1, -1));
            bool ok;
            CHECK(CupvaFenceWait(&fence, -1, &ok));
            runs[r]         = nowMs() - t0;
            cupvaError_t sc = CUPVA_ERROR_NONE;
            CupvaCheckCommandStatus(status[0], &sc);
            if (sc != CUPVA_ERROR_NONE)
            {
                printf("step %d: VPU program error %d\n", t, (int)sc);
                return 1;
            }
            CupvaCmdDestroy(&rf);
        }
        qsort(runs, (size_t)R, sizeof(double), cmpDouble);
        double med = runs[R / 2];
        total += med;
        memcpy(&logits[(size_t)t * VOCAB], lg_h, VOCAB * sizeof(float));
        int32_t pm[PERF_N];
        memcpy(pm, kv_h + KV_BYTES, sizeof(pm));
        if (tf)
        {
            fprintf(tf, "%d,%.4f,%.4f,%.4f", t, build, med, runs[0]);
            for (int32_t i = 0; i < PERF_N; i++)
                fprintf(tf, ",%d", pm[i]);
            fprintf(tf, "\n");
        }

        /* append the new token: kv_h = [L][k|v][H*DH] */
        for (int32_t l = 0; l < N_LAYER; l++)
            for (int32_t i = 0; i < D_MODEL; i++)
            {
                kt_h[(size_t)(l * D_MODEL + i) * C_MAX + t] = kv_h[(2 * l) * D_MODEL + i];
                v_h[(size_t)t * KV_ROW + l * D_MODEL + i]   = kv_h[(2 * l + 1) * D_MODEL + i];
            }
        CupvaCmdDestroy(&prog);
        printf("step %2d  build %.3f ms  run %.3f ms (min %.3f)  vpu active %d cyc, waiting %d cyc", t, build, med,
               runs[0], pm[0] + pm[1] + pm[2], pm[8]);
        if (pm[PROF_BASE + PROF_GEMV])
            printf("  | other %d quant %d gemv %d ln %d attn %d gelu %d head %d", pm[PROF_BASE + PROF_OTHER],
                   pm[PROF_BASE + PROF_QUANT], pm[PROF_BASE + PROF_GEMV], pm[PROF_BASE + PROF_LN],
                   pm[PROF_BASE + PROF_ATTN], pm[PROF_BASE + PROF_GELU], pm[PROF_BASE + PROF_HEAD]);
        printf("\n");
        fflush(stdout);
    }
    printf("decoded %d tokens, %d weight tiles/step; run %.3f ms/token (median of %d), build %.3f ms/token\n", N,
           tiles, total / N, R, totalBuild / N);
    if (tf)
        fclose(tf);

    FILE *f = fopen(oPath, "wb");
    fwrite(logits, sizeof(float), (size_t)N * VOCAB, f);
    fclose(f);

    CupvaStreamDestroy(stream);
    CupvaSyncObjDestroy(sync);
    CupvaMemFree(p_d);
    CupvaMemFree(w_d);
    CupvaMemFree(kt_d);
    CupvaMemFree(v_d);
    CupvaMemFree(kv_d);
    CupvaMemFree(lg_d);
    CupvaMemFree(x_d);
    CupvaExecutableDestroy(exec);
    return 0;
}
