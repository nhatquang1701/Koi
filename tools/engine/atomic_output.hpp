#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <type_traits>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace koi::tool_io {

enum class AtomicWriteStatus : std::uint8_t {
    ok,
    open_failed,
    write_failed,
    rename_failed,
};

[[nodiscard]] inline std::uint64_t current_process_id() noexcept {
#ifdef _WIN32
    return static_cast<std::uint64_t>(static_cast<unsigned int>(_getpid()));
#else
    return static_cast<std::uint64_t>(::getpid());
#endif
}

[[nodiscard]] inline std::filesystem::path make_atomic_temp_path(
    const std::filesystem::path& destination) {
    static std::atomic<std::uint64_t> sequence{0};
    const std::uint64_t pid = current_process_id();
    const std::uint64_t seq = sequence.fetch_add(1, std::memory_order_relaxed);
    const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();

    std::filesystem::path temp_path = destination;
    temp_path += ".tmp.";
    temp_path += std::to_string(pid);
    temp_path += '.';
    temp_path += std::to_string(seq);
    temp_path += '.';
    temp_path += std::to_string(ticks);
    return temp_path;
}

template <typename Writer>
[[nodiscard]] AtomicWriteStatus write_binary_file_atomically(
    const std::filesystem::path& destination, Writer&& writer) {
    const std::filesystem::path parent = destination.parent_path();
    if (!parent.empty()) {
        std::error_code dir_error;
        std::filesystem::create_directories(parent, dir_error);
        if (dir_error) {
            return AtomicWriteStatus::open_failed;
        }
    }

    const std::filesystem::path temp_path = make_atomic_temp_path(destination);

    // Declared before std::ofstream so stack unwinding closes the file handle
    // before removing temp_path (required on Windows).
    struct TempFileGuard {
        const std::filesystem::path& path;
        bool active = false;
        ~TempFileGuard() {
            if (active) {
                std::error_code cleanup_error;
                std::filesystem::remove(path, cleanup_error);
            }
        }
    } guard{temp_path, false};

    {
        std::ofstream output(temp_path, std::ios::binary | std::ios::trunc);
        if (!output) {
            return AtomicWriteStatus::open_failed;
        }
        guard.active = true;

        if constexpr (std::is_void_v<std::invoke_result_t<Writer&, std::ofstream&>>) {
            writer(output);
        } else {
            if (!writer(output)) {
                output.close();
                return AtomicWriteStatus::write_failed;
            }
        }

        output.flush();
        output.close();
        if (!output) {
            return AtomicWriteStatus::write_failed;
        }
    }

    std::error_code rename_error;
    std::filesystem::rename(temp_path, destination, rename_error);
    if (rename_error) {
        return AtomicWriteStatus::rename_failed;
    }

    guard.active = false;
    return AtomicWriteStatus::ok;
}

} // namespace koi::tool_io
