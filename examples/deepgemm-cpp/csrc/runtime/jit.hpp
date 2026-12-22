#pragma once

#include <filesystem>
#include <memory>
#include <string>

#include <deep_jit/backend/hpcc/backend.hpp>
#include <deep_jit/utils/env.hpp>

namespace deep_gemm {

inline deep_jit::LazyInit<deep_jit::Runtime<deep_jit::HPCC>> jit(nullptr);

inline void init_jit(const std::string& library_root_path) {
    const auto library_root = std::filesystem::absolute(library_root_path);
    const auto include_dir = library_root / "include";
    const auto config = deep_jit::Config(
        library_root,
        "DG",
        "deepgemm-mars-cpp",
        {include_dir},
        {"deep_gemm/"});

    jit = deep_jit::LazyInit<deep_jit::Runtime<deep_jit::HPCC>>([config] {
        auto runtime = std::make_shared<deep_jit::Runtime<deep_jit::HPCC>>(config);
        return runtime;
    });
}

}  // namespace deep_gemm
