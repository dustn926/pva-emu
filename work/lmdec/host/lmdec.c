/* Autoregressive TinyLM decode on the VPU, one program submit per token (layouts in lmdec_params.h).
 *   lmdec -w wstream.bin -p params.bin -x emb.bin -n N -o logits_pva.bin
 * Step t: cache holds t tokens; the VPU returns logits and the new token's int8 k/v, which the host
 * appends to the DRAM caches (Kt column t, V row t) before the next step. */
#include "lmdec_params.h"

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

PVA_DECLARE_EXECUTABLE(lmdec_dev)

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

int main(int argc, char **argv)
{
    const char *wPath = "wstream.bin", *pPath = "params.bin", *xPath = "emb.bin", *oPath = "logits_pva.bin";
    int32_t N = 1;
    int opt;
    while ((opt = getopt(argc, argv, "w:p:x:n:o:")) != -1)
    {
        switch (opt)
        {
        case 'w': wPath = optarg; break;
        case 'p': pPath = optarg; break;
        case 'x': xPath = optarg; break;
        case 'n': N = atoi(optarg); break;
        case 'o': oPath = optarg; break;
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
    if (pBytes != (size_t)P_ROWS * D_MODEL * sizeof(float) || xBytes < (size_t)N * D_MODEL * sizeof(float))
    {
        printf("bad params/emb size\n");
        return 1;
    }

    cupvaExecutable_t exec;
    CHECK(CupvaExecutableCreate(&exec, PVA_EXECUTABLE_DATA(lmdec_dev), PVA_EXECUTABLE_SIZE(lmdec_dev)));

    float *p_d, *p_h;
    CHECK(CupvaMemAlloc((void **)&p_d, pBytes, CUPVA_READ_WRITE, CUPVA_ALLOC_DRAM));
    CHECK(CupvaMemGetHostPointer((void **)&p_h, p_d));
    memcpy(p_h, params, pBytes);
    int8_t *w_d, *w_h, *kt_d, *kt_h, *v_d, *v_h, *kv_d, *kv_h;
    float *lg_d, *lg_h;
    size_t ktBytes = (size_t)KV_ROW * C_MAX, vBytes = (size_t)C_MAX * KV_ROW;
    CHECK(CupvaMemAlloc((void **)&w_d, wBytes, CUPVA_READ_WRITE, CUPVA_ALLOC_DRAM));
    CHECK(CupvaMemGetHostPointer((void **)&w_h, w_d));
    CHECK(CupvaMemAlloc((void **)&kt_d, ktBytes, CUPVA_READ_WRITE, CUPVA_ALLOC_DRAM));
    CHECK(CupvaMemGetHostPointer((void **)&kt_h, kt_d));
    CHECK(CupvaMemAlloc((void **)&v_d, vBytes, CUPVA_READ_WRITE, CUPVA_ALLOC_DRAM));
    CHECK(CupvaMemGetHostPointer((void **)&v_h, v_d));
    CHECK(CupvaMemAlloc((void **)&kv_d, 2 * KV_ROW, CUPVA_READ_WRITE, CUPVA_ALLOC_DRAM));
    CHECK(CupvaMemGetHostPointer((void **)&kv_h, kv_d));
    CHECK(CupvaMemAlloc((void **)&lg_d, VOCAB * sizeof(float), CUPVA_READ_WRITE, CUPVA_ALLOC_DRAM));
    CHECK(CupvaMemGetHostPointer((void **)&lg_h, lg_d));
    memcpy(w_h, wHost, wBytes);
    memset(kt_h, 0, ktBytes);
    memset(v_h, 0, vBytes);

    cupvaSyncObj_t sync;
    cupvaStream_t stream;
    CHECK(CupvaSyncObjCreate(&sync, false, CUPVA_SIGNALER_WAITER, CUPVA_SYNC_YIELD));
    CHECK(CupvaStreamCreate(&stream, CUPVA_PVA0, CUPVA_VPU_ANY));

    float *logits = (float *)malloc((size_t)N * VOCAB * sizeof(float));
    double total  = 0.0;
    for (int32_t t = 0; t < N; t++)
    {
        int32_t len = t + 1;
        cupvaCmd_t prog;
        CHECK(CupvaCmdProgramCreate(&prog, exec));
        cupvaParameter_t p, hnd[6];
        CHECK(CupvaCmdProgramGetParameter(&prog, &p, "xIn"));
        CHECK(CupvaParameterSetValueArray(&p, (uint8_t *)&emb[t * D_MODEL], D_MODEL * sizeof(float)));
        CHECK(CupvaCmdProgramGetParameter(&prog, &p, "cacheLen"));
        CHECK(CupvaParameterSetValueScalar(&p, &t, sizeof(int32_t)));

        cupvaRasterDataFlowParams_t pp = {.ptrSrc = p_d, .linePitchSrc = D_MODEL, .srcWidth = D_MODEL,
                                          .srcHeight = P_ROWS, .tileWidth = D_MODEL, .tileHeight = P_ROWS,
                                          .bpp = sizeof(float)};
        addRdf(&prog, &hnd[0], "pDF", "lnKvTileVMEM", &pp);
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
        cupvaRasterDataFlowParams_t lp = {.ptrDst = lg_d, .linePitchDst = VOCAB, .dstWidth = VOCAB, .dstHeight = 1,
                                          .tileWidth = VOCAB, .tileHeight = 1, .bpp = sizeof(float)};
        addRdf(&prog, &hnd[4], "logitsDF", "logitsTileVMEM", &lp);
        cupvaRasterDataFlowParams_t op = {.ptrDst = kv_d, .linePitchDst = 2 * KV_ROW, .dstWidth = 2 * KV_ROW,
                                          .dstHeight = 1, .tileWidth = 2 * KV_ROW, .tileHeight = 1, .bpp = 1};
        addRdf(&prog, &hnd[5], "kvDF", "kvTileVMEM", &op);
        CHECK(CupvaCmdProgramCompileDataFlows(&prog));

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
        total += nowMs() - t0;
        cupvaError_t sc = CUPVA_ERROR_NONE;
        CupvaCheckCommandStatus(status[0], &sc);
        if (sc != CUPVA_ERROR_NONE)
        {
            printf("step %d: VPU program error %d\n", t, (int)sc);
            return 1;
        }
        memcpy(&logits[t * VOCAB], lg_h, VOCAB * sizeof(float));

        /* append the new token: kv_h = [L][k|v][H*DH] */
        for (int32_t l = 0; l < N_LAYER; l++)
            for (int32_t i = 0; i < D_MODEL; i++)
            {
                kt_h[(size_t)(l * D_MODEL + i) * C_MAX + t] = kv_h[(2 * l) * D_MODEL + i];
                v_h[(size_t)t * KV_ROW + l * D_MODEL + i]   = kv_h[(2 * l + 1) * D_MODEL + i];
            }
        CupvaCmdDestroy(&prog);
        printf("step %2d done\n", t);
        fflush(stdout);
    }
    printf("decoded %d tokens, %d weight tiles/step; host wall %.1f ms total (EMU: meaningless)\n", N, tiles, total);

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
    CupvaExecutableDestroy(exec);
    return 0;
}
