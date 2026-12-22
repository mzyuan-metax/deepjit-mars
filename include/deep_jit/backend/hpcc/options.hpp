#pragma once

#include <optional>
#include <string>
#include <vector>

#include <hc_runtime.h>

#include <deep_jit/backend/hpcc/device.hpp>
#include <deep_jit/runtime/config.hpp>
#include <deep_jit/utils/env.hpp>
#include <deep_jit/utils/exception.hpp>
#include <deep_jit/utils/filesystem.hpp>
#include <deep_jit/utils/format_compat.hpp>
#include <deep_jit/utils/hash.hpp>
#include <deep_jit/utils/json.hpp>
#include <deep_jit/utils/str.hpp>

namespace deep_jit::hpcc {

// Per-compile htcc options. Unset fields inherit from backend defaults.
struct CompilerOptions {
    std::optional<std::string> optimize_level;
    std::optional<bool> fast_math;
    std::optional<bool> with_debug_info;
    std::optional<std::string> arch;
    std::optional<std::vector<std::string>> htcc_flags;
    std::vector<std::string> extra_htcc_flags;

    static CompilerOptions default_options(const Env& env, Device& device) {
        return {
            .optimize_level = "3",
            .fast_math = false,
            .with_debug_info = env.get<bool>("JIT_DEBUG", false),
            .arch = device.get_arch(),
            .htcc_flags = std::vector<std::string> {},
            .extra_htcc_flags = {},
        };
    }

    [[nodiscard]] CompilerOptions override_with(const CompilerOptions& overrides) const {
        CompilerOptions result = *this;
        if (overrides.optimize_level)
            result.optimize_level = overrides.optimize_level;
        if (overrides.fast_math)
            result.fast_math = overrides.fast_math;
        if (overrides.with_debug_info)
            result.with_debug_info = overrides.with_debug_info;
        if (overrides.arch)
            result.arch = overrides.arch;
        if (overrides.htcc_flags)
            result.htcc_flags = overrides.htcc_flags;
        result.extra_htcc_flags.insert(result.extra_htcc_flags.end(),
                                       overrides.extra_htcc_flags.begin(),
                                       overrides.extra_htcc_flags.end());
        return result;
    }

    [[nodiscard]] std::vector<std::string> get_flags() const {
        DJ_HOST_ASSERT(optimize_level.has_value() and not optimize_level->empty(),
                       "optimize level must be specified");
        std::vector<std::string> flags;
        flags.emplace_back("-O" + *optimize_level);
        if (fast_math.value_or(false))
            flags.emplace_back("-use-fast-math");
        if (with_debug_info.value_or(false))
            flags.emplace_back("-g");
        if (htcc_flags)
            flags.insert(flags.end(), htcc_flags->begin(), htcc_flags->end());
        flags.insert(flags.end(), extra_htcc_flags.begin(), extra_htcc_flags.end());
        return flags;
    }

    [[nodiscard]] std::string get_post_hook_hash(const Config&) const {
        return "";
    }

    void update_hash(hash::FNV1a& hasher) const {
        hasher.update(str::join(get_flags()));
        hasher.update(arch.value_or(""));
    }

    [[nodiscard]] json to_json() const {
        return json::object_t {
            {"optimize_level", optimize_level},
            {"fast_math", fast_math},
            {"with_debug_info", with_debug_info},
            {"arch", arch},
            {"htcc_flags", htcc_flags},
            {"extra_htcc_flags", extra_htcc_flags},
        };
    }
};

struct LaunchOptions {
    std::optional<hcStream_t> stream;
    std::optional<int> num_smem_bytes;
    std::optional<dim3> grid_dim;
    std::optional<dim3> block_dim;
    std::optional<bool> cooperative;

    static LaunchOptions default_options(const Env&) {
        return {
            .stream = std::nullopt,
            .num_smem_bytes = 0,
            .grid_dim = std::nullopt,
            .block_dim = std::nullopt,
            .cooperative = false,
        };
    }

    [[nodiscard]] LaunchOptions override_with(const LaunchOptions& overrides) const {
        LaunchOptions result = *this;
        if (overrides.stream)
            result.stream = overrides.stream;
        if (overrides.num_smem_bytes)
            result.num_smem_bytes = overrides.num_smem_bytes;
        if (overrides.grid_dim)
            result.grid_dim = overrides.grid_dim;
        if (overrides.block_dim)
            result.block_dim = overrides.block_dim;
        if (overrides.cooperative)
            result.cooperative = overrides.cooperative;
        return result;
    }
};

}  // namespace deep_jit::hpcc
