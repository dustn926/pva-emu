/*
 * Run a pva-onnx-compiler network that takes one int8 HWC tensor [H, W, C] and returns one f32 tensor,
 * with raw binary files for input/output.  Derived from pva-solutions samples/deep_learning/classification.
 *
 *   dit_runner -m <network> -i in_s8.bin -o out_f32.bin -s H,W,C -n <num output floats> [-r repeats]
 */
#include <OpDLInference.h>
#include <PvaAllocator.h>
#include <cupva_host.h>
#include <nvcv/Tensor.h>
#include <nvcv/alloc/Allocator.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(x)                                                     \
    do                                                               \
    {                                                                \
        int _e = (int)(x);                                           \
        if (_e != 0)                                                 \
        {                                                            \
            printf("%s failed (%d) at line %d\n", #x, _e, __LINE__); \
            return 1;                                                \
        }                                                            \
    } while (0)

/* PVA_VPU=0|1 pins the stream to that VPU (Orin's PVA has two); unset/other = CUPVA_VPU_ANY */
static cupvaAffinityType_t vpu_from_env(void)
{
    const char *v = getenv("PVA_VPU");
    if (v && !strcmp(v, "0")) return CUPVA_VPU0;
    if (v && !strcmp(v, "1")) return CUPVA_VPU1;
    return CUPVA_VPU_ANY;
}

static double now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

int main(int argc, char **argv)
{
    const char *net = NULL, *inPath = NULL, *outPath = NULL;
    int64_t H = 0, W = 0, C = 0, nOut = 0;
    int repeats = 1;
    for (int i = 1; i + 1 < argc; i += 2)
    {
        if (!strcmp(argv[i], "-m")) net = argv[i + 1];
        else if (!strcmp(argv[i], "-i")) inPath = argv[i + 1];
        else if (!strcmp(argv[i], "-o")) outPath = argv[i + 1];
        else if (!strcmp(argv[i], "-s")) sscanf(argv[i + 1], "%ld,%ld,%ld", &H, &W, &C);
        else if (!strcmp(argv[i], "-n")) nOut = atol(argv[i + 1]);
        else if (!strcmp(argv[i], "-r")) repeats = atoi(argv[i + 1]);
    }
    if (!net || !inPath || !outPath || !H || !W || !C || !nOut)
    {
        printf("usage: %s -m net -i in_s8.bin -o out_f32.bin -s H,W,C -n nOut [-r repeats]\n", argv[0]);
        return 2;
    }

    NVCVAllocatorHandle alloc = NULL;
    NVCVTensorHandle inT = NULL, outT = NULL;
    NVCVOperatorHandle op = NULL;
    NVCVTensorRequirements inReq, outReq;
    CHECK(nvcvAllocatorConstructPva(&alloc));

    NVCVTensorLayout inLayout, outLayout;
    nvcvTensorLayoutMake("HWC", &inLayout);
    int64_t inShape[] = {H, W, C};
    CHECK(nvcvTensorCalcRequirementsPva(3, inShape, NVCV_DATA_TYPE_S8, inLayout, 0, 0, &inReq));
    CHECK(nvcvTensorConstruct(&inReq, alloc, &inT));
    nvcvTensorLayoutMake("", &outLayout);
    int64_t outShape[] = {nOut};
    CHECK(nvcvTensorCalcRequirementsPva(1, outShape, NVCV_DATA_TYPE_F32, outLayout, 0, 0, &outReq));
    CHECK(nvcvTensorConstruct(&outReq, alloc, &outT));

    NVCVTensorData inData, outData;
    nvcvTensorExportData(inT, &inData);
    nvcvTensorExportData(outT, &outData);
    int8_t *in_h = NULL;
    float *out_h = NULL;
    CHECK(CupvaMemGetHostPointer((void **)&in_h, (void *)inData.buffer.strided.basePtr));
    CHECK(CupvaMemGetHostPointer((void **)&out_h, (void *)outData.buffer.strided.basePtr));

    /* input file is dense HWC; the PVA tensor may have a padded row pitch */
    FILE *f = fopen(inPath, "rb");
    if (!f) { printf("cannot open %s\n", inPath); return 1; }
    int64_t rowPitch = inData.buffer.strided.strides[0];
    for (int64_t h = 0; h < H; h++)
        if (fread(in_h + h * rowPitch, 1, W * C, f) != (size_t)(W * C)) { printf("short input\n"); return 1; }
    fclose(f);

    PvaDLInferenceCreateParams cp;
    cp.inReqs[0] = &inReq;
    cp.outReqs[0] = &outReq;
    cp.numInReqs = 1;
    cp.numOutReqs = 1;
    cp.networkName = (char *)net;
    CHECK(pvaDLInferenceCreate(&op, &cp));

    cupvaSyncObj_t sync = NULL;
    cupvaStream_t stream = NULL;
    CHECK(CupvaSyncObjCreate(&sync, true, CUPVA_SIGNALER_WAITER, CUPVA_SYNC_YIELD));
    CHECK(CupvaStreamCreate(&stream, CUPVA_PVA0, vpu_from_env()));

    PvaDLInferenceSubmitParams sp;
    sp.inTensors[0] = inT;
    sp.outTensors[0] = outT;
    sp.numInTensors = 1;
    sp.numOutTensors = 1;

    for (int r = 0; r < repeats; r++)
    {
        cupvaFence_t fence;
        CHECK(CupvaFenceInit(&fence, sync));
        cupvaCmd_t rf;
        CHECK(CupvaCmdRequestFencesInit(&rf, &fence, 1));
        cupvaCmd_t const *cmds[1] = {&rf};
        cupvaCmdStatus_t status[1] = {NULL};
        double t0 = now_ms();
        CHECK(pvaDLInferenceSubmit(op, stream, &sp));
        CHECK(CupvaStreamSubmit(stream, cmds, status, 1, CUPVA_IN_ORDER, -1, -1));
        bool ok = false;
        CHECK(CupvaFenceWait(&fence, -1, &ok));
        /* host wall time: submit -> fence, includes the DLInference host-side submit */
        printf("run %d: %.3f ms (host wall)\n", r, now_ms() - t0);
    }

    f = fopen(outPath, "wb");
    fwrite(out_h, sizeof(float), nOut, f);
    fclose(f);
    printf("wrote %ld floats to %s\nTest Pass\n", (long)nOut, outPath);

    CupvaStreamDestroy(stream);
    CupvaSyncObjDestroy(sync);
    nvcvTensorDecRef(inT, NULL);
    nvcvTensorDecRef(outT, NULL);
    nvcvOperatorDestroy(op);
    nvcvAllocatorDecRef(alloc, NULL);
    return 0;
}
