#pragma once

#include <string>
#include <utility>

#include <deep_jit/backend/hpcc/backend.hpp>
#include <deep_jit/utils/format_compat.hpp>

namespace deep_gemm {

// DeepGEMM-style shape-specialized JIT entry. Generates a kernel source for the
// requested shape class, compiles it through DeepJIT's HPCC backend and
// launches it. Three tuned Mars specializations:
//   * tall-K / wide-N (K >= 4096 and N >= 4096): 128x256, warp 64x64, group 8
//   * default (M % 256 == 0, N % 128 == 0, K % 32 == 0):
//        256x128, warp 64x32, group 4
//   * fallback (any shape divisible by 128x128x32):
//        128x128, warp 64x32, group 4
inline void bf16_gemm_nt(const void* a, const void* b, void* out, int m, int n, int k) {
    const bool tall_k = (k >= 4096 && n >= 4096);
    const bool default_tile = (m % 256 == 0) && (n % 128 == 0);
    int bm, bn, warps;
    std::string source;
    if (tall_k) {
        bm = 128; bn = 256; warps = (128 / 64) * (256 / 64);
        source = R"(
#include <deep_gemm/impls/bf16_gemm.cuh>

using namespace deep_gemm;

extern "C" __global__ void bf16_gemm_nt(const hpcc_bfloat16* a, const hpcc_bfloat16* b,
                                        hpcc_bfloat16* out, int M, int N, int K) {
    bf16_gemm_impl<128, 256, 32, 4, 64, 64, 8>(a, b, out, M, N, K);
}
)";
    } else if (default_tile) {
        bm = 256; bn = 128; warps = (256 / 64) * (128 / 32);
        source = R"(
#include <deep_gemm/impls/bf16_gemm.cuh>

using namespace deep_gemm;

extern "C" __global__ void bf16_gemm_nt(const hpcc_bfloat16* a, const hpcc_bfloat16* b,
                                        hpcc_bfloat16* out, int M, int N, int K) {
    bf16_gemm_impl<256, 128, 32, 4, 64, 32, 4>(a, b, out, M, N, K);
}
)";
    } else {
        bm = 128; bn = 128; warps = (128 / 64) * (128 / 32);
        source = R"(
#include <deep_gemm/impls/bf16_gemm.cuh>

using namespace deep_gemm;

extern "C" __global__ void bf16_gemm_nt(const hpcc_bfloat16* a, const hpcc_bfloat16* b,
                                        hpcc_bfloat16* out, int M, int N, int K) {
    bf16_gemm_impl<128, 128, 32, 4, 64, 32, 4>(a, b, out, M, N, K);
}
)";
    }
    const auto kernel = jit->compile("bf16_gemm_nt", source);
    const int grid = (m / bm) * (n / bn);
    jit->launch(
        kernel,
        {
            .stream = std::nullopt,
            .num_smem_bytes = 0,
            .grid_dim = dim3(grid, 1, 1),
            .block_dim = dim3(warps * 64, 1, 1),
            .cooperative = false,
        },
        a, b, out, m, n, k);
}

}  // namespace deep_gemm
