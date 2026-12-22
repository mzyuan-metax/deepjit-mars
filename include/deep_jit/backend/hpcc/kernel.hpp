#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <type_traits>

#include <hc_runtime.h>

#include <deep_jit/backend/hpcc/driver.hpp>
#include <deep_jit/backend/hpcc/options.hpp>
#include <deep_jit/backend/hpcc/stable_torch_utils.h>
#include <deep_jit/utils/env.hpp>
#include <deep_jit/utils/executor.hpp>
#include <deep_jit/utils/filesystem.hpp>
#include <deep_jit/utils/exception.hpp>
#include <deep_jit/utils/format_compat.hpp>
#include <deep_jit/utils/gil.hpp>
#include <deep_jit/utils/no_ref_ptr.hpp>

namespace deep_jit::hpcc {

template <typename T>
inline void* kernel_arg_pointer(const T& value) {
    if constexpr (std::is_base_of_v<NoRefPtr, std::decay_t<T>>) {
        return value.ptr;
    } else {
        return const_cast<void*>(static_cast<const void*>(&value));
    }
}

// Immutable HPCC kernel handles with shared ownership. Driver resources are
// unloaded when the last shared owner is destroyed.
class Kernel {
public:
    hcModule_t module_handle{};
    hcFunction_t kernel_handle{};

    Kernel(const hcModule_t module_handle, const hcFunction_t kernel_handle)
        : module_handle(module_handle), kernel_handle(kernel_handle) {}

    ~Kernel() { unload(); }
    Kernel(const Kernel&) = delete;
    Kernel& operator=(const Kernel&) = delete;
    Kernel(Kernel&&) = delete;
    Kernel& operator=(Kernel&&) = delete;

    // The kernel source must define exactly one externally visible kernel
    // named `kernel_name` (the DeepGEMM/DeepJIT compile tag).
    static std::shared_ptr<Kernel> load(const std::filesystem::path& dir,
                                        const Env& env,
                                        const std::string& kernel_name) {
        [[maybe_unused]] GilScopedRelease gil_release;

        const auto binary_path = dir / "kernel.hcfb";

        const bool debug = env.get<bool>("JIT_DEBUG", false);
        const bool print_load_time = debug or env.get<bool>("JIT_PRINT_LOAD_TIME", false);
        if (debug)
            std::fputs(DJ_FORMAT("Loading HCFB: {}\n", binary_path.string()).c_str(), stdout);
        const auto start_time = print_load_time ? std::chrono::steady_clock::now()
                                                : std::chrono::steady_clock::time_point{};
        auto data = run_in_iothread([binary_path] {
            DJ_HOST_ASSERT(std::filesystem::is_regular_file(binary_path),
                           "missing HPCC HCFB: {}", binary_path.string());
            return read_bytes(binary_path);
        });

        hcModule_t module_handle{};
        hcFunction_t kernel_handle{};
        DJ_HPCC_DRIVER_CHECK(driver::lazy_hcModuleLoadData(&module_handle, data.data()));
        try {
            DJ_HOST_ASSERT(not kernel_name.empty(), "kernel name must not be empty");
            DJ_HPCC_DRIVER_CHECK(driver::lazy_hcModuleGetFunction(
                &kernel_handle, module_handle, kernel_name.c_str()));
        } catch (...) {
            driver::lazy_hcModuleUnload(module_handle);
            throw;
        }

        if (print_load_time) {
            const std::chrono::duration<double, std::milli> elapsed =
                std::chrono::steady_clock::now() - start_time;
            std::fputs(DJ_FORMAT("Load time ({}): {:.2f} ms\n", dir.string(), elapsed.count()).c_str(),
                       stdout);
        }
        return std::make_shared<Kernel>(module_handle, kernel_handle);
    }

    template <typename... Args>
    void launch(const LaunchOptions& launch_options, const Args&... args) const {
        [[maybe_unused]] GilScopedRelease gil_release;

        DJ_HOST_ASSERT(kernel_handle != nullptr, "kernel must be loaded before launch");
        DJ_HOST_ASSERT(launch_options.num_smem_bytes.has_value(),
                       "HPCC dynamic shared-memory size must be specified");
        DJ_HOST_ASSERT(launch_options.grid_dim.has_value(),
                       "HPCC grid dimension must be specified");
        DJ_HOST_ASSERT(launch_options.block_dim.has_value(),
                       "HPCC block dimension must be specified");
        DJ_HOST_ASSERT(*launch_options.num_smem_bytes >= 0,
                       "HPCC dynamic shared-memory size must not be negative");
        DJ_HOST_ASSERT(launch_options.grid_dim->x > 0 and launch_options.grid_dim->y > 0 and
                           launch_options.grid_dim->z > 0,
                       "HPCC grid dimensions must be positive");
        DJ_HOST_ASSERT(launch_options.block_dim->x > 0 and launch_options.block_dim->y > 0 and
                           launch_options.block_dim->z > 0,
                       "HPCC block dimensions must be positive");
        DJ_HOST_ASSERT(*launch_options.num_smem_bytes <= 64 * 1024,
                       "HPCC dynamic shared-memory size exceeds the 64 KiB limit");

        void* kernel_arg_ptrs[sizeof...(Args) + 1] = {kernel_arg_pointer(args)..., nullptr};
        const hcStream_t stream = launch_options.stream
            ? *launch_options.stream
            : get_current_hpcc_stream(torch::stable::accelerator::getCurrentDeviceIndex());

        if (launch_options.cooperative.value_or(false)) {
            hcLaunchAttribute attribute{};
            attribute.id = hcLaunchAttributeCooperative;
            attribute.val.cooperative = 1;

            hcLaunchConfigExtension config{};
            config.gridDimX = launch_options.grid_dim->x;
            config.gridDimY = launch_options.grid_dim->y;
            config.gridDimZ = launch_options.grid_dim->z;
            config.blockDimX = launch_options.block_dim->x;
            config.blockDimY = launch_options.block_dim->y;
            config.blockDimZ = launch_options.block_dim->z;
            config.sharedMemBytes = *launch_options.num_smem_bytes;
            config.hStream = stream;
            config.attrs = &attribute;
            config.numAttrs = 1;
            DJ_HPCC_DRIVER_CHECK(driver::lazy_hcModuleLaunchKernelEx(
                &config, kernel_handle, sizeof...(Args) == 0 ? nullptr : kernel_arg_ptrs, nullptr));
        } else {
            DJ_HPCC_DRIVER_CHECK(driver::lazy_hcModuleLaunchKernel(
                kernel_handle,
                launch_options.grid_dim->x, launch_options.grid_dim->y, launch_options.grid_dim->z,
                launch_options.block_dim->x, launch_options.block_dim->y, launch_options.block_dim->z,
                static_cast<unsigned int>(*launch_options.num_smem_bytes),
                stream,
                sizeof...(Args) == 0 ? nullptr : kernel_arg_ptrs,
                nullptr));
        }
    }

    void unload() noexcept {
        if (module_handle == nullptr)
            return;
        try {
            DJ_HPCC_DRIVER_CHECK(driver::lazy_hcModuleUnload(module_handle));
        } catch (...) {
        }
        module_handle = nullptr;
        kernel_handle = nullptr;
    }
};

}  // namespace deep_jit::hpcc
