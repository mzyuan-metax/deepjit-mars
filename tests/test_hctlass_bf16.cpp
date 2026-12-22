// Deep test of hctlassEx BF16 API surface: UniversalGemmBasic with scale pointers,
// epilogue types, and layout descriptors; plus status logging.
#include <cstring>
#include <cstdio>
#include <vector>
#include <string>
#include <chrono>
#include <hc_runtime.h>
#include <hctlassEx/hctlassEx.h>

static unsigned short f2bf(float f){ unsigned int u; memcpy(&u,&f,4); return (unsigned short)((u+0x8000u)>>16); }
static float bf2f(unsigned short b){ unsigned int u=((unsigned int)b)<<16; float f; memcpy(&f,&u,4); return f; }

static void try_gemm(const char* tag, hctlassExHandle_t h, hctlassExDesc_t d,
                     void* da, void* db, void* dc, void* sa, void* sb,
                     int M, int N, int K, hctlassExOrder_t oa, hctlassExOrder_t ob, hctlassExOrder_t oc,
                     int ep, hctlassExDataType ct, hcStream_t s) {
    hctlassExMatrixLayout_t la, lb, lc;
    hctlassExMatrixLayoutCreate(&la, HCTLASS_EX_DATATYPE_BF16, M, K, K);
    hctlassExMatrixLayoutCreate(&lb, HCTLASS_EX_DATATYPE_BF16, N, K, K);
    hctlassExMatrixLayoutCreate(&lc, HCTLASS_EX_DATATYPE_BF16, M, N, N);
    hctlassExMatrixLayoutSetAttribute(la, HCTLASS_EX_MATRIX_LAYOUT_ORDER, &oa, sizeof(oa));
    hctlassExMatrixLayoutSetAttribute(lb, HCTLASS_EX_MATRIX_LAYOUT_ORDER, &ob, sizeof(ob));
    hctlassExMatrixLayoutSetAttribute(lc, HCTLASS_EX_MATRIX_LAYOUT_ORDER, &oc, sizeof(oc));
    hctlassExDescSetAttribute(d, HCTLASS_EX_DESC_COMPUTE_TYPE, &ct, sizeof(ct));
    hctlassExDescSetAttribute(d, HCTLASS_EX_DESC_EPILOGUE_TYPE, &ep, sizeof(ep));
    hctlassExDataType st = HCTLASS_EX_DATATYPE_FP32;
    hctlassExDescSetAttribute(d, HCTLASS_EX_DESC_A_SCALE_TYPE, &st, sizeof(st));
    hctlassExDescSetAttribute(d, HCTLASS_EX_DESC_B_SCALE_TYPE, &st, sizeof(st));
    hctlassExDescSetAttribute(d, HCTLASS_EX_DESC_A_SCALE_POINTER, &sa, sizeof(sa));
    hctlassExDescSetAttribute(d, HCTLASS_EX_DESC_B_SCALE_POINTER, &sb, sizeof(sb));
    hctlassExUniversalGemmAlgo_t algo = HCTLASS_EX_UNIVERSAL_ALGO_DEFAULT;
    hcMemset(dc, 0, (size_t)M * N * 2);
    hctlassExStatus s1 = hctlassExUniversalGemmBasic(h, d, da, la, db, lb, dc, lc, &algo, nullptr, 0, s);
    hcError_t s2 = hcStreamSynchronize(s);
    std::vector<unsigned short> out((size_t)M * N);
    hcMemcpy(out.data(), dc, (size_t)M * N * 2, hcMemcpyDeviceToHost);
    double sum = 0; for (auto v : out) sum += bf2f(v);
    printf("%-34s status=%d sync=%d sum=%.1f\n", tag, int(s1), int(s2), sum);
    hctlassExMatrixLayoutDestroy(la); hctlassExMatrixLayoutDestroy(lb); hctlassExMatrixLayoutDestroy(lc);
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int M = 128, N = 128, K = 128;
    hcStream_t s; hcStreamCreate(&s);
    std::vector<unsigned short> ha((size_t)M*K, f2bf(1.0f)), hb((size_t)N*K, f2bf(2.0f));
    void *da, *db, *dc;
    hcMalloc(&da, (size_t)M*K*2); hcMalloc(&db, (size_t)N*K*2); hcMalloc(&dc, (size_t)M*N*2);
    hcMemcpy(da, ha.data(), (size_t)M*K*2, hcMemcpyHostToDevice);
    hcMemcpy(db, hb.data(), (size_t)N*K*2, hcMemcpyHostToDevice);
    float *sa, *sb; hcMalloc((void**)&sa, N*4); hcMalloc((void**)&sb, N*4);
    std::vector<float> ones(N, 1.0f);
    hcMemcpy(sa, ones.data(), N*4, hcMemcpyHostToDevice); hcMemcpy(sb, ones.data(), N*4, hcMemcpyHostToDevice);

    hctlassExHandle_t h; hctlassExHandleCreate(&h);
    hctlassExDesc_t d; hctlassExCreateDesc(&d);

    printf("=== hctlassEx BF16 universal gemm matrix ===\n");
    // Try all order combos with scale-mode attributes (A_SCALE_MODE / B_SCALE_MODE)
    for (int sm = 0; sm < 3; ++sm) {
        int a_mode = sm, b_mode = sm;
        hctlassExDescSetAttribute(d, HCTLASS_EX_DESC_A_SCALE_MODE, &a_mode, sizeof(a_mode));
        hctlassExDescSetAttribute(d, HCTLASS_EX_DESC_B_SCALE_MODE, &b_mode, sizeof(b_mode));
        char tag[64]; snprintf(tag, sizeof(tag), "scale_mode=%d", sm);
        try_gemm(tag, h, d, da, db, dc, sa, sb, M, N, K,
                 HCTLASS_EX_ORDER_ROW_MAJOR, HCTLASS_EX_ORDER_COLUMN_MAJOR, HCTLASS_EX_ORDER_ROW_MAJOR,
                 8, HCTLASS_EX_DATATYPE_BF16, s);
    }
    // Try A/B order combos with scale_mode=0
    for (int a = 0; a < 2; ++a) for (int b = 0; b < 2; ++b) for (int c = 0; c < 2; ++c) {
        int sm = 0;
        hctlassExDescSetAttribute(d, HCTLASS_EX_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        hctlassExDescSetAttribute(d, HCTLASS_EX_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        char tag[64]; snprintf(tag, sizeof(tag), "order=%d%d%d", a, b, c);
        try_gemm(tag, h, d, da, db, dc, sa, sb, M, N, K,
                 (hctlassExOrder_t)a, (hctlassExOrder_t)b, (hctlassExOrder_t)c,
                 8, HCTLASS_EX_DATATYPE_BF16, s);
    }
    return 0;
}
