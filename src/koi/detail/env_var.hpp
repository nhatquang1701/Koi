#pragma once

// Safe cross-platform environment variable lookup and mutation. Uses
// _dupenv_s / _putenv_s on Windows (avoiding MSVC C4996 and shared-buffer
// races) and std::getenv / setenv / unsetenv on POSIX.

#include <cstddef>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace koi::detail {

[[nodiscard]] inline std::optional<std::string> read_env_var(const char* const name) noexcept {
    if (name == nullptr || *name == '\0') {
        return std::nullopt;
    }
    try {
#if defined(_WIN32)
        struct FreeDeleter {
            void operator()(char* const ptr) const noexcept {
                std::free(ptr);
            }
        };
        char* raw = nullptr;
        std::size_t length = 0;
        if (::_dupenv_s(&raw, &length, name) != 0 || raw == nullptr) {
            return std::nullopt;
        }
        const std::unique_ptr<char, FreeDeleter> owned(raw);
        if (owned.get()[0] == '\0') {
            return std::nullopt;
        }
        return std::string(owned.get());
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

inline void set_env_var(const char* const name, const std::string_view value) noexcept {
    if (name == nullptr || *name == '\0') {
        return;
    }
    try {
        const std::string value_copy(value);
#if defined(_WIN32)
        (void)::_putenv_s(name, value_copy.c_str());
#else
        (void)::setenv(name, value_copy.c_str(), 1);
#endif
    } catch (...) {
    }
}

inline void unset_env_var(const char* const name) noexcept {
    if (name == nullptr || *name == '\0') {
        return;
    }
#if defined(_WIN32)
    (void)::_putenv_s(name, "");
#else
    (void)::unsetenv(name);
#endif
}

} // namespace koi::detail
