/* Host side of the KV-cache decode attention VPU kernel (layouts in attn_params.h).
 *   attn -q q_s8.bin -k kt_s8.bin -v v_s8.bin -o out_f32.bin -H heads -C len -M cmax -s scoreScale -S vScale [-r reps] */
#include "attn_params.h"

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
            printf("cuPVA error %d at %s:%d\n", (int)__e, __FILE__, __LINE__); \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

PVA_DECLARE_EXECUTABLE(attn_dev)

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

static void setScalar(cupvaCmd_t *prog, const char *name, const void *v)
{
    cupvaParameter_t p;
    CHECK(CupvaCmdProgramGetParameter(prog, &p, name));
    CHECK(CupvaParameterSetValueScalar(&p, v, 4));
}

static void *devPtr(cupvaCmd_t *prog, const char *name)
{
    cupvaParameter_t p;
    void *ptr;
    CHECK(CupvaCmdProgramGetParameter(prog, &p, name));
    CHECK(CupvaParameterGetDevicePointer(&p, (void const **)&ptr));
    return ptr;
}

int main(int argc, char **argv)
{
    const char *qPath = NULL, *kPath = NULL, *vPath = NULL, *oPath = "out_f32.bin";
    int32_t H = 0, C = 0, CM = 0, reps = 1;
    float sScale = 0.f, vScale = 0.f;
    int opt;
    while ((opt = getopt(argc, argv, "q:k:v:o:H:C:M:s:S:r:")) != -1)
    {
        switch (opt)
        {
        case 'q': qPath = optarg; break;
        case 'k': kPath = optarg; break;
        case 'v': vPath = optarg; break;
        case 'o': oPath = optarg; break;
        case 'H': H = atoi(optarg); break;
        case 'C': C = atoi(optarg); break;
        case 'M': CM = atoi(optarg); break;
        case 's': sScale = (float)atof(optarg); break;
        case 'S': vScale = (float)atof(optarg); break;
        case 'r': reps = atoi(optarg); break;
        default: return 1;
        }
    }
    if (!qPath || !kPath || !vPath || H < 1 || H > 16 || C < 1 || C > CM || CM > C_MAX)
    {
        printf("usage: attn -q q -k kt -v v -o out -H heads(<=16) -C len -M cmax(<=%d) -s scoreScale -S vScale\n", C_MAX);
        return 1;
    }

    cupvaExecutable_t exec;
    CHECK(CupvaExecutableCreate(&exec, PVA_EXECUTABLE_DATA(attn_dev), PVA_EXECUTABLE_SIZE(attn_dev)));
    cupvaCmd_t prog;
    CHECK(CupvaCmdProgramCreate(&prog, exec));

    size_t ktBytes = (size_t)H * DH * CM, vBytes = (size_t)CM * H * DH, oBytes = (size_t)H * DH * sizeof(float);
    int8_t *kt_d, *kt_h, *v_d, *v_h;
    float *o_d, *o_h;
    CHECK(CupvaMemAlloc((void **)&kt_d, ktBytes, CUPVA_READ_WRITE, CUPVA_ALLOC_DRAM));
    CHECK(CupvaMemGetHostPointer((void **)&kt_h, kt_d));
    CHECK(CupvaMemAlloc((void **)&v_d, vBytes, CUPVA_READ_WRITE, CUPVA_ALLOC_DRAM));
    CHECK(CupvaMemGetHostPointer((void **)&v_h, v_d));
    CHECK(CupvaMemAlloc((void **)&o_d, oBytes, CUPVA_READ_WRITE, CUPVA_ALLOC_DRAM));
    CHECK(CupvaMemGetHostPointer((void **)&o_h, o_d));
    readFile(kPath, kt_h, ktBytes);
    readFile(vPath, v_h, vBytes);
    memset(o_h, 0, oBytes);

    int8_t q[16 * DH] = {0};
    readFile(qPath, q, (size_t)H * DH);
    cupvaParameter_t p;
    CHECK(CupvaCmdProgramGetParameter(&prog, &p, "qVMEM"));
    CHECK(CupvaParameterSetValueArray(&p, (uint8_t *)q, sizeof(q)));
    setScalar(&prog, "numHeads", &H);
    setScalar(&prog, "cacheLen", &C);
    setScalar(&prog, "scoreScale", &sScale);
    setScalar(&prog, "vScale", &vScale);

    /* Kt [H*DH rows][CM pitch]: tiles of C x DH, one per head (down the rows) */
    cupvaDataFlow_t ktFlow;
    cupvaParameter_t ktHandler;
    CHECK(CupvaCmdProgramAddDataFlowHead(&prog, &ktFlow, CUPVA_RASTER_DATAFLOW, 0, 1.0F));
    CHECK(CupvaCmdProgramGetParameter(&prog, &ktHandler, "ktDataFlowHandler"));
    cupvaRasterDataFlowParams_t ktp = {.handler       = &ktHandler,
                                       .ptrSrc        = kt_d,
                                       .linePitchSrc  = CM,
                                       .srcWidth      = C,
                                       .srcHeight     = H * DH,
                                       .ptrTileBuffer = devPtr(&prog, "ktTileVMEM"),
                                       .tileWidth     = C,
                                       .tileHeight    = DH,
                                       .bpp           = sizeof(int8_t)};
    CHECK(CupvaRasterDataFlowSetParams(ktFlow, &ktp));

    /* V [CM rows][H*DH]: first C rows, tiles of DH x C, one per head (across the columns) */
    cupvaDataFlow_t vFlow;
    cupvaParameter_t vHandler;
    CHECK(CupvaCmdProgramAddDataFlowHead(&prog, &vFlow, CUPVA_RASTER_DATAFLOW, 0, 1.0F));
    CHECK(CupvaCmdProgramGetParameter(&prog, &vHandler, "vDataFlowHandler"));
    cupvaRasterDataFlowParams_t vp = {.handler       = &vHandler,
                                      .ptrSrc        = v_d,
                                      .linePitchSrc  = H * DH,
                                      .srcWidth      = H * DH,
                                      .srcHeight     = C,
                                      .ptrTileBuffer = devPtr(&prog, "vTileVMEM"),
                                      .tileWidth     = DH,
                                      .tileHeight    = C,
                                      .bpp           = sizeof(int8_t)};
    CHECK(CupvaRasterDataFlowSetParams(vFlow, &vp));

    /* out [H][DH] float, one row per head */
    cupvaDataFlow_t oFlow;
    cupvaParameter_t oHandler;
    CHECK(CupvaCmdProgramAddDataFlowHead(&prog, &oFlow, CUPVA_RASTER_DATAFLOW, 0, 1.0F));
    CHECK(CupvaCmdProgramGetParameter(&prog, &oHandler, "oDataFlowHandler"));
    cupvaRasterDataFlowParams_t op = {.handler       = &oHandler,
                                      .ptrDst        = o_d,
                                      .linePitchDst  = DH,
                                      .dstWidth      = DH,
                                      .dstHeight     = H,
                                      .ptrTileBuffer = devPtr(&prog, "oTileVMEM"),
                                      .tileWidth     = DH,
                                      .tileHeight    = 1,
                                      .bpp           = sizeof(float)};
    CHECK(CupvaRasterDataFlowSetParams(oFlow, &op));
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
    printf("attn H=%d DH=%d C=%d (cmax %d): best host wall %.3f ms over %d run(s) (meaningful on HW only)\n", H, DH, C,
           CM, best, reps);

    FILE *f = fopen(oPath, "wb");
    fwrite(o_h, 1, oBytes, f);
    fclose(f);

    CupvaStreamDestroy(stream);
    CupvaSyncObjDestroy(sync);
    CupvaMemFree(kt_d);
    CupvaMemFree(v_d);
    CupvaMemFree(o_d);
    CupvaCmdDestroy(&prog);
    CupvaExecutableDestroy(exec);
    return 0;
}
