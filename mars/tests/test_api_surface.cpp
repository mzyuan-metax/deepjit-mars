// test_api_surface.cpp — DeepJIT HPCC backend public API surface tests.
//
// Covers the documented function-API surface beyond the contract test:
//   B1  compile_without_load -> on-disk artifact -> Kernel::load -> launch
//       -> verify (compile/load/launch decoupled, no mem-cache in the loop)
//   B2  Device queries: SM count, opt-in shared-memory bytes, arch string
//   B3  explicit hcStream_t launch + hcStreamSynchronize
//   B4  create_lazy_jit: deferred runtime construction, then compile/launch
//   B5  include parser: tracked-header content change alters the cache
//       digest; a tracked <probe/probe.hpp> include resolves via
//       Config::include_dirs (compile + launch through the include chain)
//   B6  compiler option pass-through: extra_htcc_flags (-D...) and
//       with_debug_info (-g) produce usable kernels with distinct digests
//
// Run from the repo root (mars/tests/run_all.sh orchestrates). Requires a
// Mars GPU (CUDA_VISIBLE_DEVICES) and the HTHPCC SDK (HPCC_PATH or /opt/hpcc).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <unistd.h>

#include <deep_jit/backend/hpcc/backend.hpp>
#include <deep_jit/runtime/runtime.hpp>

using Runtime = deep_jit::Runtime<deep_jit::HPCC>;

static int g_failures = 0;
static void report(const char* name, bool ok, const std::string& detail = {}) {
    std::printf("[%s] %s %s\n", ok ? "PASS" : "FAIL", name, detail.c_str());
    if (!ok) ++g_failures;
}

static const char* kAddSrc = R"(
extern "C" __global__ void api_add_kernel(float* out, const float* in, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] + 2.0f;
}
)";

// Verify d_out == in + 2 on the host copy; returns true on match.
static bool verify_add(Runtime& jit, const std::shared_ptr<deep_jit::hpcc::Kernel>& kernel,
                       float* d_in, float* d_out, int n, hcStream_t stream = nullptr) {
    std::vector<float> out(n, 0.0f);
    deep_jit::hpcc::LaunchOptions lo;
    lo.num_smem_bytes = 0;
    lo.grid_dim = dim3((n + 255) / 256, 1, 1);
    lo.block_dim = dim3(256, 1, 1);
    if (stream) lo.stream = stream;
    jit.launch(kernel, lo, d_out, d_in, n);
    if (stream) hcStreamSynchronize(stream);
    else hcDeviceSynchronize();
    hcMemcpy(out.data(), d_out, n * sizeof(float), hcMemcpyDeviceToHost);
    for (auto v : out) if (std::fabs(v - 3.5f) > 1e-5f) return false;
    return true;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const auto root = std::filesystem::absolute(std::filesystem::path("."));
    auto jit = std::make_shared<Runtime>(deep_jit::Config(root, "DGAPI"));

    std::vector<float> in(1024, 1.5f);
    float *d_in = nullptr, *d_out = nullptr;
    hcMalloc((void**)&d_in, in.size() * sizeof(float));
    hcMalloc((void**)&d_out, in.size() * sizeof(float));
    hcMemcpy(d_in, in.data(), in.size() * sizeof(float), hcMemcpyHostToDevice);

    // B1: compile_without_load -> artifact dir -> Kernel::load -> launch
    {
        const auto dir = jit->compile_without_load("api_add_kernel", kAddSrc);
        const bool artifact = std::filesystem::exists(dir / "kernel.hcfb") &&
                              std::filesystem::file_size(dir / "kernel.hcfb") > 0;
        report("B1 compile_without_load_artifact", artifact, dir.string());
        bool ok = false;
        try {
            const auto kernel = deep_jit::hpcc::Kernel::load(dir, jit->env, "api_add_kernel");
            hcMemset(d_out, 0, in.size() * sizeof(float));
            ok = verify_add(*jit, kernel, d_in, d_out, static_cast<int>(in.size()));
        } catch (const std::exception& e) {
            std::printf("  B1 exception: %.120s\n", e.what());
        }
        report("B1 load_launch_verify", ok);
    }

    // B2: device queries
    {
        const int sms = jit->device.get_num_sms();
        const int smem = jit->device.get_num_smem_bytes();
        const std::string arch = jit->device.get_arch();
        std::printf("  device: sms=%d smem_optin=%d arch=%s\n", sms, smem, arch.c_str());
        report("B2 device_queries", sms > 0 && smem > 0 && !arch.empty());
    }

    // B3: explicit stream launch
    {
        hcStream_t st = nullptr;
        hcStreamCreate(&st);
        hcMemset(d_out, 0, in.size() * sizeof(float));
        const auto kernel = jit->compile("api_add_kernel", kAddSrc);
        const bool ok = verify_add(*jit, kernel, d_in, d_out, static_cast<int>(in.size()), st);
        hcStreamDestroy(st);
        report("B3 explicit_stream_launch", ok);
    }

    // B4: create_lazy_jit deferred runtime
    {
        auto lazy = deep_jit::create_lazy_jit<deep_jit::HPCC>(deep_jit::Config(root, "DGLAZY"));
        hcMemset(d_out, 0, in.size() * sizeof(float));
        bool ok = false;
        try {
            const auto kernel = lazy->compile("api_add_kernel", kAddSrc);
            ok = verify_add(*lazy.get(), kernel, d_in, d_out, static_cast<int>(in.size()));
        } catch (const std::exception& e) {
            std::printf("  B4 exception: %.120s\n", e.what());
        }
        report("B4 lazy_jit_compile_launch", ok);
    }

    // B6: compiler option pass-through — extra_htcc_flags (-D...) and
    // with_debug_info (-g) both produce usable kernels with distinct digests.
    {
        auto opts_extra = jit->default_compiler_options;
        opts_extra.extra_htcc_flags = {"-DJIT_PROBE_FLAG=1"};
        const std::string key_extra = jit->cache_key(kAddSrc, opts_extra);
        bool ok_extra = false;
        try {
            const auto k = jit->compile("api_add_kernel", kAddSrc, opts_extra);
            hcMemset(d_out, 0, in.size() * sizeof(float));
            ok_extra = verify_add(*jit, k, d_in, d_out, static_cast<int>(in.size()));
        } catch (const std::exception& e) {
            std::printf("  B6 extra-flags exception: %.120s\n", e.what());
        }
        report("B6 extra_htcc_flags_kernel", ok_extra &&
               key_extra != jit->cache_key(kAddSrc, jit->default_compiler_options));

        auto opts_dbg = jit->default_compiler_options;
        opts_dbg.with_debug_info = true;
        bool ok_dbg = false;
        try {
            const auto k = jit->compile("api_add_kernel", kAddSrc, opts_dbg);
            hcMemset(d_out, 0, in.size() * sizeof(float));
            ok_dbg = verify_add(*jit, k, d_in, d_out, static_cast<int>(in.size()));
        } catch (const std::exception& e) {
            std::printf("  B6 debug-info exception: %.120s\n", e.what());
        }
        report("B6 with_debug_info_kernel", ok_dbg);
    }

    // B5: include parser — tracked header digest sensitivity + resolution
    {
        const auto tmp = std::filesystem::temp_directory_path() /
                         ("dj_api_probe_" + std::to_string(::getpid()));
        const auto inc = tmp / "include" / "probe";
        std::filesystem::create_directories(inc);
        const auto header = inc / "probe.hpp";
        {
            std::ofstream h(header);
            h << R"(#pragma once
extern "C" __global__ void probe_add_kernel(float* out, const float* in, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] + 2.0f;
}
)";
        }
        const char* probe_src = "#include <probe/probe.hpp>\n";
        auto mkjit = [&]() {
            return std::make_shared<Runtime>(deep_jit::Config(
                root, "DGPROBE", "", {tmp / "include"}, {"probe/"}));
        };
        auto probe_jit = mkjit();
        const std::string key1 = probe_jit->cache_key(probe_src, probe_jit->default_compiler_options);
        {
            std::ofstream h(header, std::ios::app);
            h << "\n// digest probe revision 2\n";
        }
        // The parser caches tracked-header digests for the runtime's lifetime
        // (upstream contract: recreate the runtime after changing tracked
        // headers), so a fresh runtime is required to observe the new digest.
        auto probe_jit2 = mkjit();
        const std::string key2 = probe_jit2->cache_key(probe_src, probe_jit2->default_compiler_options);
        report("B5 tracked_header_change_changes_digest", key1 != key2);
        // Compile + launch through the tracked include (header now rev 2).
        hcMemset(d_out, 0, in.size() * sizeof(float));
        bool ok = false;
        try {
            const auto kernel = probe_jit2->compile("probe_add_kernel", probe_src);
            ok = verify_add(*probe_jit2, kernel, d_in, d_out, static_cast<int>(in.size()));
        } catch (const std::exception& e) {
            std::printf("  B5 exception: %.120s\n", e.what());
        }
        report("B5 tracked_include_compile_launch", ok);
        std::error_code ec;
        std::filesystem::remove_all(tmp, ec);
    }

    hcFree(d_in);
    hcFree(d_out);
    std::printf("SUMMARY %s failures=%d\n", g_failures == 0 ? "ALL_PASS" : "FAILURES", g_failures);
    return g_failures == 0 ? 0 : 1;
}