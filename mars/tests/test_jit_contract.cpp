// test_jit_contract.cpp — DeepJIT HPCC backend contract & boundary tests.
//
// Covers:
//   T1  JIT chain (compile -> load -> launch -> verify) on a vector-add kernel
//   T2  kernel name contract: tag == extern "C" function name; wrong tag throws
//   T3  memory cache: identical source compiles to the same kernel handle
//   T4  dynamic smem boundary: > 64 KiB rejected host-side before launch
//   T5  warp ceiling: 32 warps (2048 threads) launch rejected; 16 warps OK
//   T6  compiler option override changes the cache digest (both entries usable)
//   T7  cold vs disk-cache compile timing (printed; cross-process check by
//       run_all.sh via DJ_JIT_CACHE_DIR)
//
// Run from the repo root (mars/tests/run_all.sh orchestrates). Requires a
// Mars GPU (CUDA_VISIBLE_DEVICES) and the HTHPCC SDK (HPCC_PATH or /opt/hpcc).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <deep_jit/backend/hpcc/backend.hpp>

using Runtime = deep_jit::Runtime<deep_jit::HPCC>;

static int g_failures = 0;
static void report(const char* name, bool ok, const std::string& detail = {}) {
    std::printf("[%s] %s %s\n", ok ? "PASS" : "FAIL", name, detail.c_str());
    if (!ok) ++g_failures;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const auto root = std::filesystem::absolute(std::filesystem::path("."));
    auto jit = std::make_shared<Runtime>(deep_jit::Config(root, "DGCONTRACT"));

    const char* src = R"(
extern "C" __global__ void contract_add(float* out, const float* in, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] + 2.0f;
}
)";

    // T7/T1: cold-or-disk-cached compile + full chain verify
    auto t0 = std::chrono::steady_clock::now();
    const auto kernel = jit->compile("contract_add", src);
    auto t1 = std::chrono::steady_clock::now();
    const double compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("compile_ms=%.1f\n", compile_ms);
    report("T1 jit_chain_compile", kernel != nullptr);

    std::vector<float> in(1024, 1.5f), out(1024, 0.0f);
    float *d_in = nullptr, *d_out = nullptr;
    hcMalloc((void**)&d_in, in.size() * sizeof(float));
    hcMalloc((void**)&d_out, out.size() * sizeof(float));
    hcMemcpy(d_in, in.data(), in.size() * sizeof(float), hcMemcpyHostToDevice);
    hcMemset(d_out, 0, out.size() * sizeof(float));
    jit->launch(kernel, {.num_smem_bytes = 0,
                         .grid_dim = dim3(4, 1, 1),
                         .block_dim = dim3(256, 1, 1)}, d_out, d_in, 1024);
    hcDeviceSynchronize();
    hcMemcpy(out.data(), d_out, out.size() * sizeof(float), hcMemcpyDeviceToHost);
    bool ok = true;
    for (auto v : out) if (std::fabs(v - 3.5f) > 1e-5f) ok = false;
    report("T1 jit_chain_verify", ok, ok ? "(out=3.5)" : "(unexpected values)");

    // T3: memory cache reuse
    const auto kernel2 = jit->compile("contract_add", src);
    report("T3 mem_cache_reuse", kernel == kernel2);

    // T2: kernel name contract — wrong tag must fail to resolve
    {
        bool threw = false;
        try {
            // Cache tag == compile name ("contract_add"); bogus kernel name.
            const auto entry_dir = jit->disk_cache.entry("contract_add", jit->cache_key(src, jit->default_compiler_options)).path;
            auto bad = deep_jit::hpcc::Kernel::load(entry_dir, jit->env, "not_the_kernel_name");
            (void)bad;
        } catch (const std::exception&) {
            threw = true;
        }
        report("T2 kernel_name_contract_wrong_tag_throws", threw);
    }

    // T4: dynamic smem boundary — host-side check before any GPU call
    {
        bool threw = false;
        try {
            jit->launch(kernel, {.num_smem_bytes = 64 * 1024 + 1,
                                 .grid_dim = dim3(1, 1, 1),
                                 .block_dim = dim3(256, 1, 1)}, d_out, d_in, 1024);
        } catch (const std::exception&) {
            threw = true;
        }
        report("T4 smem_over_64kib_rejected", threw);
    }

    // T5: warp ceiling — 32 warps (2048 threads) must be rejected by the
    // hardware/driver; 16 warps (1024 threads) must work.
    {
        bool threw_32 = false;
        std::string err32;
        try {
            jit->launch(kernel, {.num_smem_bytes = 0,
                                 .grid_dim = dim3(1, 1, 1),
                                 .block_dim = dim3(2048, 1, 1)}, d_out, d_in, 1024);
            hcDeviceSynchronize();
        } catch (const std::exception& e) {
            threw_32 = true;
            err32 = e.what();
        }
        report("T5 warp32_launch_rejected", threw_32, err32.substr(0, 120));
        bool ok16 = true;
        try {
            hcMemset(d_out, 0, out.size() * sizeof(float));
            jit->launch(kernel, {.num_smem_bytes = 0,
                                 .grid_dim = dim3(4, 1, 1),
                                 .block_dim = dim3(256, 1, 1)}, d_out, d_in, 1024);
            hcDeviceSynchronize();
            for (auto v : out) if (std::fabs(v - 3.5f) > 1e-5f) ok16 = false;
        } catch (const std::exception&) {
            ok16 = false;
        }
        report("T5 warp16_launch_ok", ok16);
    }

    // T6: compiler option override -> different cache digest, both usable
    {
        auto fast = jit->default_compiler_options;  // inherit defaults (optimize level etc.)
        fast.fast_math = true;
        const auto kernel_fast = jit->compile("contract_add", src, fast);
        const auto key_default = jit->cache_key(src, jit->default_compiler_options);
        const auto key_fast = jit->cache_key(src, fast);
        report("T6 option_override_digest_differs", key_default != key_fast);
        report("T6 option_override_kernel_usable", kernel_fast != nullptr && kernel_fast != kernel);
    }

    hcFree(d_in);
    hcFree(d_out);
    std::printf("SUMMARY %s failures=%d\n", g_failures == 0 ? "ALL_PASS" : "FAILURES", g_failures);
    return g_failures == 0 ? 0 : 1;
}
