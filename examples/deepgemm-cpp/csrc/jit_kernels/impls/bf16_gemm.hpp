#pragma once

#include <map>
#include <memory>
#include <string>
#include <utility>

#include <deep_jit/backend/hpcc/backend.hpp>
#include <deep_jit/utils/format_compat.hpp>

namespace deep_gemm {

namespace detail {

struct KernelCache {
    std::map<int, std::shared_ptr<deep_jit::hpcc::Kernel>> kernels;
};

inline KernelCache& kernel_cache() {
    static KernelCache cache;
    return cache;
}

}  // namespace detail

// DeepGEMM-style shape-specialized JIT entry. Generates a kernel source for the
// requested shape class, compiles it through DeepJIT's HPCC backend and
// launches it. Tuned Mars specializations:
//   * default (M % 256 == 0, N % 128 == 0, K % 64 == 0):
//        256x128, BK=64, warp 64x32, group 4, single shared buffer with
//        register double-buffering (measured 115 TFLOPS @4096^3 standalone)
//   * square fallback (M % 128 == 0, N % 128 == 0, K % 32 == 0):
//        128x128, BK=32, warp 64x32, group 4
//   * tall-K / wide-N (K >= 4096 and N >= 4096):
//        128x256, BK=32, warp 64x64, group 8
inline void bf16_gemm_nt(const void* a, const void* b, void* out, int m, int n, int k) {
    const bool tall_k = (k >= 4096 && n >= 4096);
    const bool bk64 = (m % 256 == 0) && (n % 128 == 0) && (k % 64 == 0);
    int bm, bn, warps, key;
    std::string source;
    if (bk64) {
        bm = 256; bn = 128; warps = (256 / 64) * (128 / 32); key = 0;
        source = R"(
#include <deep_gemm/impls/bf16_gemm.cuh>

using namespace deep_gemm;

extern "C" __global__ void bf16_gemm_nt(const hpcc_bfloat16* a, const hpcc_bfloat16* b,
                                        hpcc_bfloat16* out, int M, int N, int K) {
    bf16_gemm_impl<256, 128, 64, 4, 64, 32, 4>(a, b, out, M, N, K);
}
)";
    } else if (tall_k) {
        bm = 128; bn = 256; warps = (128 / 64) * (256 / 64); key = 2;
        source = R"(
#include <deep_gemm/impls/bf16_gemm.cuh>

using namespace deep_gemm;

extern "C" __global__ void bf16_gemm_nt(const hpcc_bfloat16* a, const hpcc_bfloat16* b,
                                        hpcc_bfloat16* out, int M, int N, int K) {
    bf16_gemm_impl<128, 256, 32, 4, 64, 64, 8>(a, b, out, M, N, K);
}
)";
    } else if ((m % 256 == 0) && (n % 128 == 0)) {
        bm = 256; bn = 128; warps = (256 / 64) * (128 / 32); key = 1;
        source = R"(
#include <deep_gemm/impls/bf16_gemm.cuh>

using namespace deep_gemm;

extern "C" __global__ void bf16_gemm_nt(const hpcc_bfloat16* a, const hpcc_bfloat16* b,
                                        hpcc_bfloat16* out, int M, int N, int K) {
    bf16_gemm_impl<256, 128, 32, 4, 64, 32, 4>(a, b, out, M, N, K);
}
)";
    } else {
        bm = 128; bn = 128; warps = (128 / 64) * (128 / 32); key = 3;
        source = R"(
#include <deep_gemm/impls/bf16_gemm.cuh>

using namespace deep_gemm;

extern "C" __global__ void bf16_gemm_nt(const hpcc_bfloat16* a, const hpcc_bfloat16* b,
                                        hpcc_bfloat16* out, int M, int N, int K) {
    bf16_gemm_impl<128, 128, 32, 4, 64, 32, 4>(a, b, out, M, N, K);
}
)";
    }
    auto& cache = detail::kernel_cache().kernels;
    auto it = cache.find(key);
    if (it == cache.end()) {
        it = cache.emplace(key, jit->compile("bf16_gemm_nt", source)).first;
    }
    const auto& kernel = it->second;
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
