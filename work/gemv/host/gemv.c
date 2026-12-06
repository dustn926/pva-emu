/* Host side of the INT8 GEMV VPU kernel.
 *   gemv -w wt_s8.bin -x x_s8.bin -o y_s32.bin -M M -K K [-r repeats]
 * wt_s8.bin: Wt[K][M] int8 (W transposed), x_s8.bin: x[K] int8, y_s32.bin: y[M] int32. */
#include "gemv_params.h"

#include <cupva_host.h>
#include <cupva_platform.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define CHECK(__v)                                                       \
    do                                                                   \
    {                                                                    \
        cupvaError_t __e = (__v);                                        \
        if (__e != CUPVA_ERROR_NONE)                                     \
        {                                                                \
            printf("cuPVA error %d at %s:%d\n", (int)__e, __FILE__, __LINE__); \
            exit(1);                                                     \
        }                                                                \
    } while (0)

PVA_DECLARE_EXECUTABLE(gemv_dev)

static void readFile(const char *path, void *dst, size_t n)
{
    FILE *f = fopen(path, "rb");
    if (!f || fread(dst, 1, n, f) != n)
    {
        printf("cannot read %zu bytes from %s\n", n, path);
        exit(1);
    }
    fclose(f);
}

static double nowMs(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

int main(int argc, char **argv)
{
    const char *wPath = NULL, *xPath = NULL, *yPath = "y_s32.bin";
    int32_t M = 0, K = 0, reps = 1;
    int opt;
    while ((opt = getopt(argc, argv, "w:x:o:M:K:r:")) != -1)
    {
        switch (opt)
        {
        case 'w': wPath = optarg; break;
        case 'x': xPath = optarg; break;
        case 'o': yPath = optarg; break;
        case 'M': M = atoi(optarg); break;
        case 'K': K = atoi(optarg); break;
        case 'r': reps = atoi(optarg); break;
        default: return 1;
        }
    }
    if (!wPath || !xPath || M <= 0 || K <= 0 || M % TILE_M != 0 || K > K_MAX)
    {
        printf("usage: gemv -w wt_s8.bin -x x_s8.bin -o y.bin -M M -K K  (M %% %d == 0, K <= %d)\n", TILE_M, K_MAX);
        return 1;
    }

    cupvaExecutable_t exec;
    CHECK(CupvaExecutableCreate(&exec, PVA_EXECUTABLE_DATA(gemv_dev), PVA_EXECUTABLE_SIZE(gemv_dev)));
    cupvaCmd_t prog;
    CHECK(CupvaCmdProgramCreate(&prog, exec));

    int8_t *w_d, *w_h;
    int32_t *y_d, *y_h;
    CHECK(CupvaMemAlloc((void **)&w_d, (size_t)K * M, CUPVA_READ_WRITE, CUPVA_ALLOC_DRAM));
    CHECK(CupvaMemGetHostPointer((void **)&w_h, w_d));
    CHECK(CupvaMemAlloc((void **)&y_d, (size_t)M * sizeof(int32_t), CUPVA_READ_WRITE, CUPVA_ALLOC_DRAM));
    CHECK(CupvaMemGetHostPointer((void **)&y_h, y_d));
    readFile(wPath, w_h, (size_t)K * M);
    memset(y_h, 0, (size_t)M * sizeof(int32_t));

    int8_t x[K_MAX] = {0};
    readFile(xPath, x, (size_t)K);

    cupvaParameter_t p;
    int32_t tiles = M / TILE_M;
    CHECK(CupvaCmdProgramGetParameter(&prog, &p, "xVMEM"));
    CHECK(CupvaParameterSetValueArray(&p, (uint8_t *)x, K_MAX));
    CHECK(CupvaCmdProgramGetParameter(&prog, &p, "tileCount"));
    CHECK(CupvaParameterSetValueScalar(&p, &tiles, sizeof(int32_t)));
    CHECK(CupvaCmdProgramGetParameter(&prog, &p, "kLen"));
    CHECK(CupvaParameterSetValueScalar(&p, &K, sizeof(int32_t)));

    /* Wt[K][M] -> strips of TILE_M columns x K rows */
    cupvaDataFlow_t wFlow;
    cupvaParameter_t wHandler;
    void *wTile;
    CHECK(CupvaCmdProgramAddDataFlowHead(&prog, &wFlow, CUPVA_RASTER_DATAFLOW, 0, 1.0F));
    CHECK(CupvaCmdProgramGetParameter(&prog, &wHandler, "wDataFlowHandler"));
    CHECK(CupvaCmdProgramGetParameter(&prog, &p, "wTileVMEM"));
    CHECK(CupvaParameterGetDevicePointer(&p, (void const **)&wTile));
    cupvaRasterDataFlowParams_t wp = {.handler       = &wHandler,
                                      .ptrSrc        = w_d,
                                      .linePitchSrc  = M,
                                      .srcWidth      = M,
                                      .srcHeight     = K,
                                      .ptrTileBuffer = wTile,
                                      .tileWidth     = TILE_M,
                                      .tileHeight    = K,
                                      .bpp           = sizeof(int8_t)};
    CHECK(CupvaRasterDataFlowSetParams(wFlow, &wp));

    /* y[M] as a 1-row int32 image, written TILE_M at a time */
    cupvaDataFlow_t yFlow;
    cupvaParameter_t yHandler;
    void *yTile;
    CHECK(CupvaCmdProgramAddDataFlowHead(&prog, &yFlow, CUPVA_RASTER_DATAFLOW, 0, 1.0F));
    CHECK(CupvaCmdProgramGetParameter(&prog, &yHandler, "yDataFlowHandler"));
    CHECK(CupvaCmdProgramGetParameter(&prog, &p, "yTileVMEM"));
    CHECK(CupvaParameterGetDevicePointer(&p, (void const **)&yTile));
    cupvaRasterDataFlowParams_t yp = {.handler       = &yHandler,
                                      .ptrDst        = y_d,
                                      .linePitchDst  = M,
                                      .dstWidth      = M,
                                      .dstHeight     = 1,
                                      .ptrTileBuffer = yTile,
                                      .tileWidth     = TILE_M,
                                      .tileHeight    = 1,
                                      .bpp           = sizeof(int32_t)};
    CHECK(CupvaRasterDataFlowSetParams(yFlow, &yp));
    CHECK(CupvaCmdProgramCompileDataFlows(&prog));

    cupvaSyncObj_t sync;
    cupvaFence_t fence;
    cupvaCmd_t rf;
    cupvaStream_t stream;
    CHECK(CupvaSyncObjCreate(&sync, false, CUPVA_SIGNALER_WAITER, CUPVA_SYNC_YIELD));
    CHECK(CupvaStreamCreate(&stream, CUPVA_PVA0, CUPVA_VPU_ANY));

    double best = 1e30;
    for (int32_t r = 0; r < reps; r++)
    {
        CHECK(CupvaFenceInit(&fence, sync));
        CHECK(CupvaCmdRequestFencesInit(&rf, &fence, 1));
        cupvaCmd_t const *cmds[2]  = {&prog, &rf};
        cupvaCmdStatus_t status[2] = {NULL, NULL};
        double t0                  = nowMs();
        CHECK(CupvaStreamSubmit(stream, cmds, status, 2, CUPVA_IN_ORDER, -1, -1));
        bool ok;
        CHECK(CupvaFenceWait(&fence, -1, &ok));
        double dt = nowMs() - t0;
        best      = dt < best ? dt : best;
        cupvaError_t sc = CUPVA_ERROR_NONE;
        CupvaCheckCommandStatus(status[0], &sc);
        if (sc != CUPVA_ERROR_NONE)
        {
            printf("VPU program error %d\n", (int)sc);
            return 1;
        }
    }
    printf("gemv M=%d K=%d tiles=%d: best host wall %.3f ms over %d run(s) (meaningful on HW only)\n", M, K, tiles,
           best, reps);

    FILE *f = fopen(yPath, "wb");
    fwrite(y_h, sizeof(int32_t), (size_t)M, f);
    fclose(f);
    printf("wrote %s\n", yPath);

    CupvaStreamDestroy(stream);
    CupvaSyncObjDestroy(sync);
    CupvaMemFree(w_d);
    CupvaMemFree(y_d);
    CupvaCmdDestroy(&prog);
    CupvaExecutableDestroy(exec);
    return 0;
}
