#pragma once

#include <string>
#include <utility>

#include <deep_jit/backend/hpcc/backend.hpp>
#include <deep_jit/utils/format_compat.hpp>

namespace deep_gemm {

// DeepGEMM-style JIT wrapper: builds a shape-specialized Mars BF16 GEMM source
// (A: M x K row-major bf16, B: N x K row-major bf16, out = A @ B^T).
// Block tile 128x128, BK=32, 16 warps (32x32 warp tile), L2 block swizzle.
inline void bf16_gemm_nt(const void* a, const void* b, void* out, int m, int n, int k) {
    (void)0;
    const std::string source = R"(
#include <deep_gemm/impls/bf16_gemm.cuh>

using namespace deep_gemm;

extern "C" __global__ void bf16_gemm_nt(const hpcc_bfloat16* a, const hpcc_bfloat16* b,
                                        hpcc_bfloat16* out, int M, int N, int K) {
    bf16_gemm_impl<128, 128, 32, 2, 32, 32, 8>(a, b, out, M, N, K);
}
)";
    const auto kernel = jit->compile("bf16_gemm_nt", source);
    const int grid = (m / 128) * (n / 128);
    jit->launch(
        kernel,
        {
            .stream = std::nullopt,
            .num_smem_bytes = 0,
            .grid_dim = dim3(grid, 1, 1),
            .block_dim = dim3(1024, 1, 1),
            .cooperative = false,
        },
        a, b, out, m, n, k);
}

}  // namespace deep_gemm
