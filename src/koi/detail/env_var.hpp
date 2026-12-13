#pragma once

// Safe cross-platform environment variable lookup. Uses _dupenv_s on Windows
// (avoiding MSVC C4996 and shared-buffer races) and std::getenv on POSIX.

#include <cstdlib>
#include <optional>
#include <string>

namespace koi::detail {

[[nodiscard]] inline std::optional<std::string> read_env_var(const char* const name) noexcept {
    if (name == nullptr || *name == '\0') {
        return std::nullopt;
    }
    try {
#if defined(_WIN32)
        char* raw = nullptr;
        std::size_t length = 0;
        if (::_dupenv_s(&raw, &length, name) != 0 || raw == nullptr) {
            return std::nullopt;
        }
        std::string value(raw);
        std::free(raw);
        if (value.empty()) {
            return std::nullopt;
        }
        return value;
#else
        const char* const raw = std::getenv(name);
        if (raw == nullptr || *raw == '\0') {
            return std::nullopt;
        }
        return std::string(raw);
#endif
    } catch (...) {
        return std::nullopt;
    }
}

} // namespace koi::detail
