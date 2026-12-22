#pragma once

// Format shim for toolchains without C++20 <format> (e.g. older libstdc++).
// Prefers std::format when available; falls back to the bundled {fmt} header.
#include <string>

#if defined(__has_include)
#  if __has_include(<format>) && !defined(DJ_FORCE_FMT)
#    include <format>
#    define DJ_HAS_STD_FORMAT 1
#  endif
#endif

#ifndef DJ_HAS_STD_FORMAT
#  ifndef FMT_HEADER_ONLY
#    define FMT_HEADER_ONLY
#  endif
#  include <fmt/format.h>
namespace deep_jit::detail {
template <typename... Args>
inline std::string vformat(const char* fmt_str, Args&&... args) {
    return fmt::format(fmt::runtime(fmt_str), std::forward<Args>(args)...);
}
}
#  define DJ_FORMAT(...) ::deep_jit::detail::vformat(__VA_ARGS__)
#else
#  define DJ_FORMAT(...) std::format(__VA_ARGS__)
#endif

namespace deep_jit::str {
inline std::string hex32(const uint64_t value) {
    return DJ_FORMAT("{:016x}", value);
}
}
