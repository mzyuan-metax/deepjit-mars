#pragma once

#include <cstdio>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <deep_jit/backend/hpcc/device.hpp>
#include <deep_jit/backend/hpcc/kernel.hpp>
#include <deep_jit/backend/hpcc/options.hpp>
#include <deep_jit/runtime/config.hpp>
#include <deep_jit/runtime/runtime.hpp>
#include <deep_jit/utils/command.hpp>
#include <deep_jit/utils/env.hpp>
#include <deep_jit/utils/exception.hpp>
#include <deep_jit/utils/filesystem.hpp>
#include <deep_jit/utils/format_compat.hpp>
#include <deep_jit/utils/gil.hpp>
#include <deep_jit/utils/hash.hpp>
#include <deep_jit/utils/json.hpp>
#include <deep_jit/utils/str.hpp>

namespace deep_jit {

class HPCC {
public:
    using Device = hpcc::Device;
    using Kernel = hpcc::Kernel;
    using CompilerOptions = hpcc::CompilerOptions;
    using LaunchOptions = hpcc::LaunchOptions;

    struct CompilerInfo {
        std::filesystem::path path;
        std::string version;

        [[nodiscard]] std::string get_hash() const {
            return hash::get_hex_digest(version);
        }

        [[nodiscard]] json to_json() const {
            return json::object_t {
                {"path", path.string()},
                {"version", version},
            };
        }
    };

    struct Toolkit {
        std::filesystem::path htcc;
    };

    Toolkit toolkit;
    CompilerInfo compiler_info;

    explicit HPCC(const Env& env)
        : toolkit(find_hpcc_toolkit(env)),
          compiler_info(get_compiler_info()) {}

    [[nodiscard]] CompilerInfo get_compiler_info() const {
        const auto version = call_external_command(toolkit.htcc.string() + " --version");
        return { .path = toolkit.htcc, .version = version };
    }

    void compile(const std::string& source,
                 std::filesystem::path dir,
                 const Env& env,
                 const Config& config,
                 const CompilerOptions& options) const {
        [[maybe_unused]] GilScopedRelease gil_release;

        const bool debug = env.get<bool>("JIT_DEBUG", false);
        const bool print_compiler_command =
            debug or env.get<bool>("JIT_PRINT_COMPILER_COMMAND", false);

        dir = run_in_iothread([dir, source] {
            const auto path = std::filesystem::absolute(dir).lexically_normal();
            write_file_sync(path / "kernel.hpcc", source);
            return path;
        });
        const auto source_path = dir / "kernel.hpcc";
        const auto binary_path = dir / "kernel.hcfb";

        std::vector<std::string> args = {
            toolkit.htcc.string(),
            "-x", "hpcc",
            "-fatbc",
            "--hpcc-path=/opt/hpcc",
        };
        if (options.arch)
            args.emplace_back("-offload-arch=" + *options.arch);
        const auto option_flags = options.get_flags();
        args.insert(args.end(), option_flags.begin(), option_flags.end());
        for (const auto& include_dir: config.include_dirs)
            args.emplace_back("-I" + include_dir.string());
        args.emplace_back(source_path.string());
        args.emplace_back("-o");
        args.emplace_back(binary_path.string());
        const auto command = str::join(args);

        const auto compiler_output = call_external_command(command, print_compiler_command);
        if (debug and not compiler_output.empty())
            std::fputs(compiler_output.c_str(), stdout);

        const json metadata = json::object_t {
            {"command", command},
            {"config", config.to_json()},
            {"compiler_info", compiler_info.to_json()},
            {"compiler_options", options.to_json()},
        };
        run_in_iothread([dir, binary_path, data = metadata.dump()] {
            DJ_HOST_ASSERT(std::filesystem::is_regular_file(binary_path) and
                               std::filesystem::file_size(binary_path) != 0,
                           "htcc did not produce a valid HCFB: {}", binary_path.string());
            write_file_sync(dir / "meta.json", data);
        });
    }

    [[nodiscard]] static std::shared_ptr<Kernel> load(const std::filesystem::path& dir,
                                                      const Env& env,
                                                      const std::string& kernel_name) {
        return Kernel::load(dir, env, kernel_name);
    }

    static Toolkit find_hpcc_toolkit(const Env& env) {
        std::filesystem::path home_path;
        const auto hpcc_path = get_env<std::string>("HPCC_PATH");
        if (not hpcc_path.empty())
            home_path = hpcc_path;
        if (home_path.empty() and std::filesystem::is_directory("/opt/hpcc"))
            home_path = "/opt/hpcc";
        DJ_HOST_ASSERT(not home_path.empty() and std::filesystem::is_directory(home_path),
                       "HPCC toolkit home was not found");
        home_path = std::filesystem::absolute(home_path).lexically_normal();

        std::filesystem::path htcc;
        if (const auto path = env.get<std::string>("JIT_HTCC_COMPILER"); path and not path->empty()) {
            htcc = std::filesystem::absolute(*path).lexically_normal();
        } else {
            htcc = home_path / "htgpu_llvm/bin/htcc";
        }
        DJ_HOST_ASSERT(is_executable(htcc), "htcc compiler is not executable: {}", htcc.string());
        return { .htcc = htcc };
    }
};

}  // namespace deep_jit
