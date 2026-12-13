#include "koi/detail/debug_log.hpp"

#include <cstdint>
#include <ios>
#include <string>
#include <system_error>
#include <utility>

#include "koi/detail/uci_support.hpp"

namespace koi::detail {
namespace {

constexpr std::uintmax_t kDebugRotationBytes = 8U * 1024U * 1024U;

[[nodiscard]] bool is_openable_regular_file(const std::filesystem::path& path) {
    std::error_code error;
    if (!std::filesystem::exists(path, error)) {
        return !error;
    }
    if (error) {
        return false;
    }
    return std::filesystem::is_regular_file(path, error) && !error;
}

[[nodiscard]] std::filesystem::path backup_log_path(const std::filesystem::path& target,
                                                    const int backup) {
    std::filesystem::path result = target;
    result += ".";
    result += std::to_string(backup);
    return result;
}

} // namespace

DebugLog::~DebugLog() {
    std::lock_guard lock(mutex_);
    if (file_.is_open()) {
        file_.close();
    }
}

void DebugLog::set_executable_directory(std::filesystem::path directory) {
    std::lock_guard lock(mutex_);
    executable_directory_ = std::move(directory);
}

void DebugLog::set_requested_path(std::filesystem::path path) {
    std::lock_guard lock(mutex_);
    requested_path_ = std::move(path);
}

std::filesystem::path DebugLog::requested_path() const {
    std::lock_guard lock(mutex_);
    return requested_path_;
}

bool DebugLog::enabled() const noexcept {
    return enabled_.load(std::memory_order_acquire);
}

void DebugLog::set_enabled(bool enabled) noexcept {
    std::lock_guard lock(mutex_);
    enabled_.store(enabled, std::memory_order_release);
}

std::filesystem::path DebugLog::path_locked() const {
    std::error_code error;
    const std::filesystem::path base = executable_directory_.empty() ?
        std::filesystem::current_path(error) : executable_directory_;
    const std::filesystem::path requested = requested_path_.empty() ?
        std::filesystem::path{"koi-debug.log"} : requested_path_;
    if (requested.is_absolute()) {
        return requested;
    }
    if (executable_directory_.empty() && (error || base.empty())) {
        return requested;
    }
    return base / requested;
}

bool DebugLog::ensure_open_locked(const std::filesystem::path& target) {
    if (file_.is_open()) {
        return true;
    }
    if (!is_openable_regular_file(target)) {
        return false;
    }
    file_.clear();
    file_.open(target, std::ios::binary | std::ios::app);
    return file_.is_open();
}

void DebugLog::configure_locked() {
    if (file_.is_open()) {
        file_.close();
    }
    if (!enabled_.load(std::memory_order_relaxed)) {
        return;
    }
    const std::filesystem::path target = path_locked();
    if (!is_openable_regular_file(target)) {
        return;
    }
    std::error_code error;
    const bool oversized = std::filesystem::exists(target, error) && !error &&
        std::filesystem::file_size(target, error) >= kDebugRotationBytes;
    if (oversized && !error) {
        rotate_if_needed_locked(target, 0);
    }
    (void)ensure_open_locked(target);
}

void DebugLog::configure() {
    std::lock_guard lock(mutex_);
    configure_locked();
}

void DebugLog::rotate_if_needed_locked(const std::filesystem::path& target,
                                       std::size_t incoming_bytes) {
    std::error_code error;
    const std::uintmax_t current_size =
        std::filesystem::exists(target, error) && !error ? std::filesystem::file_size(target, error)
                                                       : 0;
    if (error || (current_size < kDebugRotationBytes &&
                  incoming_bytes <= kDebugRotationBytes - current_size)) {
        return;
    }
    if (file_.is_open()) {
        file_.close();
    }
    for (int backup = 2; backup >= 1; --backup) {
        const std::filesystem::path source = backup_log_path(target, backup);
        const std::filesystem::path destination = backup_log_path(target, backup + 1);
        std::filesystem::remove(destination, error);
        error.clear();
        if (std::filesystem::exists(source, error) && !error) {
            std::filesystem::rename(source, destination, error);
            error.clear();
        }
    }
    const std::filesystem::path first_backup = backup_log_path(target, 1);
    std::filesystem::remove(first_backup, error);
    error.clear();
    std::filesystem::rename(target, first_backup, error);
}

void DebugLog::write_event(std::string_view event, std::string_view fields) noexcept {
    try {
        std::lock_guard lock(mutex_);
        if (!enabled_.load(std::memory_order_relaxed)) {
            return;
        }
        const std::filesystem::path target = path_locked();
        if (!ensure_open_locked(target)) {
            return;
        }
        const std::string quoted_event = debug_quoted(event);
        std::string message;
        message.reserve(13U + quoted_event.size() + (fields.empty() ? 0U : 1U + fields.size()));
        message += "{\"event\":";
        message += quoted_event;
        if (!fields.empty()) {
            message.push_back(',');
            message += fields;
        }
        message += "}\n";
        rotate_if_needed_locked(target, message.size());
        if (!ensure_open_locked(target)) {
            return;
        }
        file_.write(message.data(), static_cast<std::streamsize>(message.size()));
        file_.flush();
    } catch (...) {
        // Developer diagnostics are strictly best effort and never affect UCI.
    }
}

} // namespace koi::detail
