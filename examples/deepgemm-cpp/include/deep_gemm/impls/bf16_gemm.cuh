#pragma once

#include <hpcc_bfloat16.h>
#include <__clang_hpcc_mma_functions.h>
#include <hc_runtime.h>

namespace deep_gemm {

namespace wmma = hthpcc::wmma;

// Mars BF16 GEMM implementation template (A: M x K row-major bf16,
// B: N x K row-major bf16, out = A @ B^T: M x N row-major bf16).
//
// Tuned configuration (Mars 64-lane warp, 16x16x16 BF16 MMA):
//   block 256x128, BK=64, PAD=4, warp tile 64x32, 16 warps,
//   SINGLE shared buffer (halves smem => 2 CTAs/SM) with register
//   double-buffering (global->register prefetch overlapped with MMA),
//   4x32-bit shared stores, L2 block swizzle GROUP_M=4.
//
// Template axes are the DeepJIT specialization dimension.
template <int BM, int BN, int BK, int PAD, int WT_M, int WT_N, int GROUP_M>
__device__ __forceinline__ void bf16_gemm_impl(const hpcc_bfloat16* __restrict__ a,
                                               const hpcc_bfloat16* __restrict__ b,
                                               hpcc_bfloat16* __restrict__ out,
                                               int M, int N, int K) {
    constexpr int WARP = 64;
    constexpr int NW_N = BN / WT_N;
    constexpr int NW_M = BM / WT_M;
    constexpr int NW = NW_M * NW_N;
    constexpr int THREADS = NW * WARP;
    constexpr int MF = WT_M / 16;
    constexpr int NF = WT_N / 16;
    constexpr int VEC = 8;
    constexpr int CA = BM * BK / VEC;
    constexpr int CB = BN * BK / VEC;
    constexpr int NA = (CA + THREADS - 1) / THREADS;
    constexpr int NB = (CB + THREADS - 1) / THREADS;

    const int num_n = N / BN;
    const int pid = blockIdx.x;
    const int group_size = GROUP_M * num_n;
    const int gid = pid / group_size;
    const int first_m = gid * GROUP_M;
    const int gm = min((M / BM) - first_m, GROUP_M);
    const int pid_m = first_m + (pid % gm);
    const int pid_n = (pid % group_size) / gm;
    const int bm = pid_m * BM;
    const int bn = pid_n * BN;
    const int tid = threadIdx.x;
    const int warp = tid / WARP;
    const int lane = tid % WARP;
    const int wm = warp / NW_N;
    const int wn = warp % NW_N;

    __shared__ hpcc_bfloat16 smem_raw[BM * (BK + PAD) + BN * (BK + PAD)];
    hpcc_bfloat16* sa = smem_raw;
    hpcc_bfloat16* sb = smem_raw + BM * (BK + PAD);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[MF][NF];
    #pragma unroll
    for (int i = 0; i < MF; ++i)
        #pragma unroll
        for (int j = 0; j < NF; ++j)
            wmma::fill_fragment(acc[i][j], 0.0f);

    const unsigned short* ga = reinterpret_cast<const unsigned short*>(a + static_cast<size_t>(bm) * K);
    const unsigned short* gb = reinterpret_cast<const unsigned short*>(b + static_cast<size_t>(bn) * K);

    uint4 ra[NA], rb[NB];
    auto issue_load = [&](int kb) {
        #pragma unroll
        for (int l = 0; l < NA; ++l) {
            const int idx = tid + l * THREADS;
            if (idx < CA) {
                const int r = idx / (BK / VEC);
                const int c = (idx % (BK / VEC)) * VEC;
                ra[l] = *reinterpret_cast<const uint4*>(ga + static_cast<size_t>(r) * K + kb + c);
            }
        }
        #pragma unroll
        for (int l = 0; l < NB; ++l) {
            const int idx = tid + l * THREADS;
            if (idx < CB) {
                const int r = idx / (BK / VEC);
                const int c = (idx % (BK / VEC)) * VEC;
                rb[l] = *reinterpret_cast<const uint4*>(gb + static_cast<size_t>(r) * K + kb + c);
            }
        }
    };
    auto commit_stage = [&]() {
        #pragma unroll
        for (int l = 0; l < NA; ++l) {
            const int idx = tid + l * THREADS;
            if (idx < CA) {
                const int r = idx / (BK / VEC);
                const int c = (idx % (BK / VEC)) * VEC;
                unsigned int* p = reinterpret_cast<unsigned int*>(&sa[r * (BK + PAD) + c]);
                const unsigned int* q = reinterpret_cast<const unsigned int*>(&ra[l]);
                p[0] = q[0]; p[1] = q[1]; p[2] = q[2]; p[3] = q[3];
            }
        }
        #pragma unroll
        for (int l = 0; l < NB; ++l) {
            const int idx = tid + l * THREADS;
            if (idx < CB) {
                const int r = idx / (BK / VEC);
                const int c = (idx % (BK / VEC)) * VEC;
                unsigned int* p = reinterpret_cast<unsigned int*>(&sb[r * (BK + PAD) + c]);
                const unsigned int* q = reinterpret_cast<const unsigned int*>(&rb[l]);
                p[0] = q[0]; p[1] = q[1]; p[2] = q[2]; p[3] = q[3];
            }
        }
    };

    const int ktiles = K / BK;
    issue_load(0);
    commit_stage();
    __syncthreads();
    for (int kt = 0; kt < ktiles; ++kt) {
        if (kt + 1 < ktiles)
            issue_load((kt + 1) * BK);

        #pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, hpcc_bfloat16, wmma::row_major> fa[MF];
            #pragma unroll
            for (int i = 0; i < MF; ++i)
                wmma::load_matrix_sync(fa[i], &sa[(wm * WT_M + i * 16) * (BK + PAD) + kk * 16], BK + PAD);
            #pragma unroll
            for (int j = 0; j < NF; ++j) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, hpcc_bfloat16, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, &sb[(wn * WT_N + j * 16) * (BK + PAD) + kk * 16], BK + PAD);
                #pragma unroll
                for (int i = 0; i < MF; ++i)
                    wmma::mma_sync(acc[i][j], fa[i], fb, acc[i][j]);
            }
        }

        if (kt + 1 < ktiles) {
            __syncthreads();
            commit_stage();
            __syncthreads();
        }
    }

    const int r0 = ((lane >> 4) << 2);
    const int c0 = lane & 0xf;
    #pragma unroll
    for (int i = 0; i < MF; ++i)
        #pragma unroll
        for (int j = 0; j < NF; ++j) {
            const int orow = bm + wm * WT_M + i * 16 + r0;
            const int ocol = bn + wn * WT_N + j * 16 + c0;
            hpcc_bfloat16* dst = out + static_cast<size_t>(orow) * N + ocol;
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                dst[static_cast<size_t>(r) * N] = hpcc_bfloat16(acc[i][j].x[r]);
        }
}

}  // namespace deep_gemm
