// test_attention_jit.cpp — DeepJIT attention experimental kernels: JIT chain +
// correctness vs CPU fp32 reference + TFLOPS sanity.
//
// Kernels (attention/fa_deepjit.hpcc, extern "C", tag == function name):
//   fa2_deepjit      BLOCK_M=64,  BLOCK_N=32, 4 warps
//   fa3_deepjit      same + next-tile K/V register prefetch
//   fa2_deepjit_128  BLOCK_M=128, BLOCK_N=32, 8 warps
// Layout: q/k/v/o are (B, S, H, 128) BF16; non-causal; sm_scale = 1/sqrt(128).
//
// Experimental kernels — the GEMM path (kernels/, examples/deepgemm-cpp/) is
// the production artifact. This test proves the JIT chain end-to-end for the
// attention sources and re-verifies the documented correctness (maxdiff ~ 0).
//
// Run from the repo root (mars/tests/run_all.sh orchestrates). Requires a
// Mars GPU (CUDA_VISIBLE_DEVICES) and the HTHPCC SDK.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <deep_jit/backend/hpcc/backend.hpp>

using Runtime = deep_jit::Runtime<deep_jit::HPCC>;

static int g_failures = 0;
static void report(const char* name, bool ok, const std::string& detail = {}) {
    std::printf("[%s] %s %s\n", ok ? "PASS" : "FAIL", name, detail.c_str());
    if (!ok) ++g_failures;
}

static unsigned short f2bf(float f) {
    unsigned int u; std::memcpy(&u, &f, 4);
    return static_cast<unsigned short>((u + 0x8000u) >> 16);
}
static float bf2f(unsigned short b) {
    unsigned int u = static_cast<unsigned int>(b) << 16;
    float f; std::memcpy(&f, &u, 4);
    return f;
}

// CPU fp32 reference: o = softmax(Q K^T * scale) V per (b, h), (S, S) scores.
static void attn_reference(const std::vector<float>& q, const std::vector<float>& k,
                           const std::vector<float>& v, std::vector<float>& o,
                           int B, int S, int H, float scale) {
    const int D = 128;
    std::vector<float> score(static_cast<size_t>(S) * S);
    for (int b = 0; b < B; ++b)
        for (int h = 0; h < H; ++h) {
            const float* qb = &q[static_cast<size_t>(b) * S * H * D + static_cast<size_t>(h) * D];
            const float* kb = &k[static_cast<size_t>(b) * S * H * D + static_cast<size_t>(h) * D];
            const float* vb = &v[static_cast<size_t>(b) * S * H * D + static_cast<size_t>(h) * D];
            float* ob = &o[static_cast<size_t>(b) * S * H * D + static_cast<size_t>(h) * D];
            // stride between consecutive rows of one head is H*D
            for (int i = 0; i < S; ++i) {
                float maxv = -1e30f;
                for (int j = 0; j < S; ++j) {
                    double dot = 0;
                    for (int d = 0; d < D; ++d)
                        dot += static_cast<double>(qb[static_cast<size_t>(i) * H * D + d]) *
                               kb[static_cast<size_t>(j) * H * D + d];
                    score[static_cast<size_t>(i) * S + j] = static_cast<float>(dot) * scale;
                    if (score[static_cast<size_t>(i) * S + j] > maxv) maxv = score[static_cast<size_t>(i) * S + j];
                }
                double sum = 0;
                for (int j = 0; j < S; ++j) {
                    score[static_cast<size_t>(i) * S + j] = std::exp(score[static_cast<size_t>(i) * S + j] - maxv);
                    sum += score[static_cast<size_t>(i) * S + j];
                }
                for (int j = 0; j < S; ++j) score[static_cast<size_t>(i) * S + j] /= static_cast<float>(sum);
                for (int d = 0; d < D; ++d) {
                    double acc = 0;
                    for (int j = 0; j < S; ++j)
                        acc += static_cast<double>(score[static_cast<size_t>(i) * S + j]) *
                               vb[static_cast<size_t>(j) * H * D + d];
                    ob[static_cast<size_t>(i) * H * D + d] = static_cast<float>(acc);
                }
            }
        }
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const auto root = std::filesystem::absolute(std::filesystem::path("."));
    std::ifstream in("attention/fa_deepjit.hpcc");
    std::stringstream ss; ss << in.rdbuf();
    const std::string source = ss.str();
    if (source.empty()) {
        std::fprintf(stderr, "attention/fa_deepjit.hpcc not found (run from repo root)\n");
        return 2;
    }

    auto jit = std::make_shared<Runtime>(deep_jit::Config(root, "DGATTN"));
    const std::shared_ptr<deep_jit::hpcc::Kernel> kernel = jit->compile("fa2_deepjit", source);
    report("A1 jit_compile_fa_deepjit", kernel != nullptr);

    const float scale = 0.08838834764831845f;  // 1/sqrt(128)

    // A2: correctness of fa2_deepjit on a small shape (CPU reference, fp32)
    {
        const int B = 1, S = 512, H = 4, D = 128;
        std::mt19937 rng(1234);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<unsigned short> hq(static_cast<size_t>(B) * S * H * D),
            hk(hq.size()), hv(hq.size()), ho(hq.size(), 0);
        for (auto& x : hq) x = f2bf(dist(rng));
        for (auto& x : hk) x = f2bf(dist(rng));
        for (auto& x : hv) x = f2bf(dist(rng));
        void *dq, *dk, *dv, *do_;
        hcMalloc(&dq, hq.size() * 2); hcMalloc(&dk, hk.size() * 2);
        hcMalloc(&dv, hv.size() * 2); hcMalloc(&do_, ho.size() * 2);
        hcMemcpy(dq, hq.data(), hq.size() * 2, hcMemcpyHostToDevice);
        hcMemcpy(dk, hk.data(), hk.size() * 2, hcMemcpyHostToDevice);
        hcMemcpy(dv, hv.data(), hv.size() * 2, hcMemcpyHostToDevice);
        hcMemset(do_, 0, ho.size() * 2);
        const int warps = 64 / 16;  // BLOCK_M=64 -> 4 warps
        jit->launch(kernel, {.num_smem_bytes = 0,
                             .grid_dim = dim3(S / 64, B * H, 1),
                             .block_dim = dim3(warps * 64, 1, 1)},
                    dq, dk, dv, do_, B, S, H, scale);
        hcDeviceSynchronize();
        hcMemcpy(ho.data(), do_, ho.size() * 2, hcMemcpyDeviceToHost);

        std::vector<float> fq(hq.size()), fk(hk.size()), fv(hv.size()), fo(ho.size());
        for (size_t i = 0; i < hq.size(); ++i) { fq[i] = bf2f(hq[i]); fk[i] = bf2f(hk[i]); fv[i] = bf2f(hv[i]); }
        attn_reference(fq, fk, fv, fo, B, S, H, scale);
        double maxdiff = 0;
        for (size_t i = 0; i < ho.size(); ++i) {
            double d = std::fabs(static_cast<double>(bf2f(ho[i])) - fo[i]);
            if (d > maxdiff) maxdiff = d;
        }
        // BF16 P-tile + fp32 online softmax vs fp32 reference: small absolute
        // differences expected on O(1) outputs.
        report("A2 fa2_deepjit_correctness", maxdiff < 0.05,
               "maxdiff=" + std::to_string(maxdiff));
        hcFree(dq); hcFree(dk); hcFree(dv); hcFree(do_);
    }

    // A3: same module, other kernel names (tag == function name contract)
    {
        const int B = 1, S = 256, H = 2, D = 128;
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<unsigned short> hq(static_cast<size_t>(B) * S * H * D),
            hk(hq.size()), hv(hq.size()), ho(hq.size(), 0);
        for (auto& x : hq) x = f2bf(dist(rng));
        for (auto& x : hk) x = f2bf(dist(rng));
        for (auto& x : hv) x = f2bf(dist(rng));
        void *dq, *dk, *dv, *do_;
        hcMalloc(&dq, hq.size() * 2); hcMalloc(&dk, hk.size() * 2);
        hcMalloc(&dv, hv.size() * 2); hcMalloc(&do_, ho.size() * 2);
        hcMemcpy(dq, hq.data(), hq.size() * 2, hcMemcpyHostToDevice);
        hcMemcpy(dk, hk.data(), hk.size() * 2, hcMemcpyHostToDevice);
        hcMemcpy(dv, hv.data(), hv.size() * 2, hcMemcpyHostToDevice);

        std::vector<float> fq(hq.size()), fk(hk.size()), fv(hv.size()), fo(hq.size());
        for (size_t i = 0; i < hq.size(); ++i) { fq[i] = bf2f(hq[i]); fk[i] = bf2f(hk[i]); fv[i] = bf2f(hv[i]); }

        struct Case { const char* name; int bm; int warps; };
        for (const Case& c : {Case{"fa3_deepjit", 64, 4}, Case{"fa2_deepjit_128", 128, 8}}) {
            bool launched = false;
            double maxdiff = -1;
            try {
                // Cache tag == compile name ("fa2_deepjit"); same .hcfb module.
                const auto k = deep_jit::hpcc::Kernel::load(
                    jit->disk_cache.entry("fa2_deepjit", jit->cache_key(source, jit->default_compiler_options)).path,
                    jit->env, c.name);
                hcMemset(do_, 0, ho.size() * 2);
                jit->launch(k, {.num_smem_bytes = 0,
                                .grid_dim = dim3(S / c.bm, B * H, 1),
                                .block_dim = dim3(c.warps * 64, 1, 1)},
                            dq, dk, dv, do_, B, S, H, scale);
                hcDeviceSynchronize();
                hcMemcpy(ho.data(), do_, ho.size() * 2, hcMemcpyDeviceToHost);
                attn_reference(fq, fk, fv, fo, B, S, H, scale);
                maxdiff = 0;
                for (size_t i = 0; i < ho.size(); ++i) {
                    double d = std::fabs(static_cast<double>(bf2f(ho[i])) - fo[i]);
                    if (d > maxdiff) maxdiff = d;
                }
                launched = true;
            } catch (const std::exception& e) {
                std::printf("  %s exception: %.120s\n", c.name, e.what());
            }
            report((std::string("A3 ") + c.name + "_load_launch_correct").c_str(),
                   launched && maxdiff >= 0 && maxdiff < 0.05,
                   launched ? ("maxdiff=" + std::to_string(maxdiff)) : "load/launch failed");
        }
        hcFree(dq); hcFree(dk); hcFree(dv); hcFree(do_);
    }

    // A4: TFLOPS sanity on the documented shape (1, 4096, 32, 128),
    // fa2_deepjit_128 — documented ~16.0 TFLOPS; require > 8 as sanity.
    {
        const int B = 1, S = 4096, H = 32, D = 128;
        const size_t n = static_cast<size_t>(B) * S * H * D;
        void *dq, *dk, *dv, *do_;
        hcMalloc(&dq, n * 2); hcMalloc(&dk, n * 2); hcMalloc(&dv, n * 2); hcMalloc(&do_, n * 2);
        hcMemset(dq, 0x3f, n * 2); hcMemset(dk, 0x3f, n * 2);
        hcMemset(dv, 0x3f, n * 2); hcMemset(do_, 0, n * 2);
        const auto k = deep_jit::hpcc::Kernel::load(
            jit->disk_cache.entry("fa2_deepjit", jit->cache_key(source, jit->default_compiler_options)).path,
            jit->env, "fa2_deepjit_128");
        const int gridx = S / 128, warps = 8;
        for (int i = 0; i < 3; ++i)
            jit->launch(k, {.num_smem_bytes = 0, .grid_dim = dim3(gridx, B * H, 1),
                            .block_dim = dim3(warps * 64, 1, 1)},
                        dq, dk, dv, do_, B, S, H, scale);
        hcDeviceSynchronize();
        const int iters = 8;
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < iters; ++i)
            jit->launch(k, {.num_smem_bytes = 0, .grid_dim = dim3(gridx, B * H, 1),
                            .block_dim = dim3(warps * 64, 1, 1)},
                        dq, dk, dv, do_, B, S, H, scale);
        hcDeviceSynchronize();
        auto t1 = std::chrono::high_resolution_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        const double tflops = 4.0 * B * S * S * H * D / ms / 1e9;
        std::printf("fa2_deepjit_128 s=4096 h=32: %.3f ms %.1f TFLOPS\n", ms, tflops);
        report("A4 attention_tflops_sanity", tflops > 8.0, "TFLOPS=" + std::to_string(tflops));
        hcFree(dq); hcFree(dk); hcFree(dv); hcFree(do_);
    }

    std::printf("SUMMARY %s failures=%d\n", g_failures == 0 ? "ALL_PASS" : "FAILURES", g_failures);
    return g_failures == 0 ? 0 : 1;
}
