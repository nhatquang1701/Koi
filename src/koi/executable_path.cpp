#include "koi/executable_path.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <system_error>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <string>
#elif defined(__linux__)
#include <climits>
#include <unistd.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#include <string>
#endif

namespace koi {

std::filesystem::path current_executable_path() noexcept {
    try {
#if defined(_WIN32)
        constexpr std::size_t kMaximumWin32PathChars = 32'768;
        std::wstring buffer(260, L'\0');
        while (true) {
            const DWORD length =
                ::GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
            if (length == 0) {
                return {};
            }
            if (length < buffer.size()) {
                return std::filesystem::path(std::wstring_view(buffer.data(), length));
            }
            if (buffer.size() >= kMaximumWin32PathChars) {
                return {};
            }
            const std::size_t next_size =
                buffer.size() <= kMaximumWin32PathChars / 2 ? buffer.size() * 2
                                                            : kMaximumWin32PathChars;
            buffer.resize(next_size, L'\0');
        }
#elif defined(__linux__)
        std::array<char, PATH_MAX + 1> buffer{};
        const ssize_t length = ::readlink("/proc/self/exe", buffer.data(), buffer.size() - 1);
        if (length > 0 && static_cast<std::size_t>(length) < buffer.size() - 1) {
            buffer[static_cast<std::size_t>(length)] = '\0';
            return std::filesystem::path(buffer.data());
        }
        return {};
#elif defined(__APPLE__)
        // _NSGetExecutablePath returns the path used to launch the process, which
        // may be relative; canonicalize it so sibling lookups (koi.nnue, the CPU
        // variant executables) resolve beside the running binary.
        std::array<char, 4096> buffer{};
        std::uint32_t size = static_cast<std::uint32_t>(buffer.size());
        std::filesystem::path path;
        if (::_NSGetExecutablePath(buffer.data(), &size) == 0) {
            path = std::filesystem::path(buffer.data());
        } else if (size > buffer.size()) {
            std::string dynamic_buffer(size, '\0');
            if (::_NSGetExecutablePath(dynamic_buffer.data(), &size) != 0) {
                return {};
            }
            path = std::filesystem::path(dynamic_buffer.c_str());
        } else {
            return {};
        }
        std::error_code canonical_error;
        const std::filesystem::path canonical =
            std::filesystem::weakly_canonical(path, canonical_error);
        return canonical_error ? path : canonical;
#else
        return {};
#endif
    } catch (...) {
        return {};
    }
}

} // namespace koi
