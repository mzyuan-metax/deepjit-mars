#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include <hc_runtime.h>

#include "../csrc/runtime/jit.hpp"
#include "../csrc/jit_kernels/impls/bf16_gemm.hpp"

static unsigned short f2bf(float f) { unsigned int u; memcpy(&u, &f, 4); return (unsigned short)((u + 0x8000u) >> 16); }
static float bf2f(unsigned short b) { unsigned int u = ((unsigned int)b) << 16; float f; memcpy(&f, &u, 4); return f; }

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const auto root = std::filesystem::absolute(std::filesystem::path("."));
    deep_gemm::init_jit(root.string());

    // Compile through the DeepGEMM style wrapper on a tiny shape first.
    {
        int M = 128, N = 128, K = 32;
        void *da, *db, *dc;
        hcMalloc(&da, (size_t)M * K * 2); hcMalloc(&db, (size_t)N * K * 2); hcMalloc(&dc, (size_t)M * N * 2);
        hcMemset(da, 0, (size_t)M * K * 2); hcMemset(db, 0, (size_t)N * K * 2); hcMemset(dc, 0, (size_t)M * N * 2);
        auto t0 = std::chrono::steady_clock::now();
        deep_gemm::bf16_gemm_nt(da, db, dc, M, N, K);
        hcDeviceSynchronize();
        auto t1 = std::chrono::steady_clock::now();
        printf("cold_compile_and_launch_ms=%.1f\n", std::chrono::duration<double, std::milli>(t1 - t0).count());
        auto t2 = std::chrono::steady_clock::now();
        deep_gemm::bf16_gemm_nt(da, db, dc, M, N, K);
        hcDeviceSynchronize();
        auto t3 = std::chrono::steady_clock::now();
        printf("warm_launch_ms=%.4f\n", std::chrono::duration<double, std::milli>(t3 - t2).count());
        hcFree(da); hcFree(db); hcFree(dc);
    }

    struct Shape { int M, N, K; };
    Shape shapes[] = {{512,512,512},{1024,1024,1024},{2048,2048,2048},{4096,4096,4096},{8192,8192,8192},{4096,4096,14336},{2048,7168,2048}};
    for (auto& s : shapes) {
        int M = s.M, N = s.N, K = s.K;
        std::vector<unsigned short> ha((size_t)M * K), hb((size_t)N * K);
        for (int i = 0; i < M * K; ++i) ha[i] = f2bf((float)((i * 37 % 19) - 9) * 0.125f);
        for (int i = 0; i < N * K; ++i) hb[i] = f2bf((float)((i * 53 % 17) - 8) * 0.125f);
        void *da, *db, *dc;
        hcMalloc(&da, (size_t)M * K * 2); hcMalloc(&db, (size_t)N * K * 2); hcMalloc(&dc, (size_t)M * N * 2);
        hcMemcpy(da, ha.data(), (size_t)M * K * 2, hcMemcpyHostToDevice);
        hcMemcpy(db, hb.data(), (size_t)N * K * 2, hcMemcpyHostToDevice);
        hcMemset(dc, 0, (size_t)M * N * 2);
        for (int i = 0; i < 3; ++i) deep_gemm::bf16_gemm_nt(da, db, dc, M, N, K);
        hcDeviceSynchronize();
        std::vector<unsigned short> hc((size_t)M * N);
        hcMemcpy(hc.data(), dc, (size_t)M * N * 2, hcMemcpyDeviceToHost);
        double maxdiff = 0;
        for (int m = 0; m < M; m += 37) for (int n = 0; n < N; n += 41) {
            double ref = 0;
            for (int k = 0; k < K; ++k) ref += (double)bf2f(ha[(size_t)m * K + k]) * (double)bf2f(hb[(size_t)n * K + k]);
            double d = fabs(ref - bf2f(hc[(size_t)m * N + n])); if (d > maxdiff) maxdiff = d;
        }
        const int iters = (M >= 4096) ? 10 : 20;
        auto a0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iters; ++i) deep_gemm::bf16_gemm_nt(da, db, dc, M, N, K);
        hcDeviceSynchronize();
        auto a1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(a1 - a0).count() / iters;
        printf("deepgemm_cpp %dx%dx%d: %.3f ms  %.1f TFLOPS  maxdiff=%g\n", M, N, K, ms, 2.0 * M * N * K / (ms * 1e-3) / 1e12, maxdiff);
        fflush(stdout);
        hcFree(da); hcFree(db); hcFree(dc);
    }
    return 0;
}
