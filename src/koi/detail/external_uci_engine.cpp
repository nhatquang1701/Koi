#include "koi/detail/external_uci_engine.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <utility>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "koi/detail/annotation_backend.hpp"
#include "koi/detail/uci_support.hpp"
#include "koi/game_state.hpp"

namespace koi::detail {
namespace {

constexpr std::uint64_t kHandshakeTimeoutMs = 30'000ULL;
constexpr std::uint64_t kReadyTimeoutMs = 30'000ULL;
constexpr std::uint64_t kDefaultSearchIdleTimeoutMs = 120'000ULL;
constexpr std::uint64_t kMaximumSearchTotalTimeoutMs = 600'000ULL;
constexpr std::size_t kMaximumExternalLineBytes = 1024U * 1024U;

// Prevent parent Koi CLI/bench env vars from altering a nested Koi subprocess.
constexpr std::array<const char*, 42> kClearEnvVars{{
    "KOI_PROTOCOL",
    "KOI_CLI_HASH",
    "KOI_CLI_THREADS",
    "KOI_CLI_COMMANDS",
    "KOI_CLI_COMPILER",
    "KOI_CLI_DISPLAY",
    "KOI_CLI_FEN_CMD",
    "KOI_CLI_EPD",
    "KOI_CLI_KEY",
    "KOI_CLI_MOVES",
    "KOI_CLI_MOVES_SAN",
    "KOI_CLI_HISTORY",
    "KOI_CLI_PGN",
    "KOI_CLI_FLIP",
    "KOI_CLI_BOOK",
    "KOI_CLI_TB",
    "KOI_CLI_NNUE_INFO",
    "KOI_CLI_NNUE_INFO_PATH",
    "KOI_CLI_BOOK_PATH",
    "KOI_CLI_SYZYGY_PATH",
    "KOI_CLI_SEE_MOVE",
    "KOI_CLI_FEN",
    "KOI_CLI_EVAL",
    "KOI_CLI_OPTIONS",
    "KOI_CLI_EVAL_FEN",
    "KOI_CLI_PERFT",
    "KOI_CLI_PERFT_SUITE",
    "KOI_CLI_PERFT_FEN",
    "KOI_CLI_ELO",
    "KOI_CLI_ELO_ENGINE",
    "KOI_CLI_ELO_PGN",
    "KOI_CLI_ELO_POSITION",
    "KOI_CLI_ELO_DEPTH",
    "KOI_CLI_ELO_MOVETIME",
    "KOI_CLI_ELO_NODES",
    "KOI_BENCH_DEPTH",
    "KOI_BENCH_HASH",
    "KOI_BENCH_THREADS",
    "KOI_SPEEDTEST",
    "KOI_SPEEDTEST_THREADS",
    "KOI_SPEEDTEST_HASH",
    "KOI_SPEEDTEST_SECONDS",
}};

#if defined(_WIN32)
[[nodiscard]] bool is_cleared_windows_env_name(const std::wstring_view name) noexcept {
    for (const char* raw_target : kClearEnvVars) {
        const std::string_view target(raw_target);
        if (name.size() != target.size()) {
            continue;
        }
        bool match = true;
        for (std::size_t i = 0; i < target.size(); ++i) {
            wchar_t ch = name[i];
            if (ch >= L'a' && ch <= L'z') {
                ch = static_cast<wchar_t>(ch - L'a' + L'A');
            }
            if (ch != static_cast<wchar_t>(static_cast<unsigned char>(target[i]))) {
                match = false;
                break;
            }
        }
        if (match) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] std::optional<std::wstring> build_filtered_windows_environment() {
    struct EnvStringsGuard {
        LPWCH ptr = nullptr;
        ~EnvStringsGuard() {
            if (ptr != nullptr) {
                ::FreeEnvironmentStringsW(ptr);
            }
        }
    };
    EnvStringsGuard raw{::GetEnvironmentStringsW()};
    if (raw.ptr == nullptr) {
        return std::nullopt;
    }
    std::wstring filtered;
    for (const wchar_t* cursor = raw.ptr; *cursor != L'\0';) {
        const std::wstring_view entry(cursor);
        cursor += entry.size() + 1;
        const std::size_t eq = entry.find(L'=', 1);
        const std::wstring_view name =
            eq == std::wstring_view::npos ? entry : entry.substr(0, eq);
        if (is_cleared_windows_env_name(name)) {
            continue;
        }
        filtered.append(entry);
        filtered.push_back(L'\0');
    }
    if (filtered.empty()) {
        filtered.assign(2, L'\0');
    } else {
        filtered.push_back(L'\0');
    }
    return filtered;
}
#endif

[[nodiscard]] std::string take_tail_line(std::string& read_buffer) {
    std::string tail = std::move(read_buffer);
    read_buffer.clear();
    if (!tail.empty() && tail.back() == '\r') {
        tail.pop_back();
    }
    return tail;
}

[[nodiscard]] std::uint64_t monotonic_ms() noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

[[nodiscard]] bool parse_signed_int(std::string_view text, int& value) noexcept {
    if (text.empty()) {
        return false;
    }
    if (text[0] == '+') {
        text.remove_prefix(1);
        if (text.empty() || text[0] < '0' || text[0] > '9') {
            return false;
        }
    }
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    return ec == std::errc{} && end == text.data() + text.size();
}

struct ParsedExternalInfo {
    int depth = 0;
    std::size_t multipv = 1;
    MoveScoreEval eval{};
    bool is_bound = false;
    std::vector<Move> pv;
};

[[nodiscard]] bool should_replace_info(const std::optional<ParsedExternalInfo>& existing,
                                       const ParsedExternalInfo& candidate) noexcept {
    if (!existing.has_value()) {
        return true;
    }
    if (candidate.depth != existing->depth) {
        return candidate.depth > existing->depth;
    }
    if (!candidate.is_bound && existing->is_bound) {
        return true;
    }
    if (candidate.is_bound && !existing->is_bound) {
        return false;
    }
    return true;
}

[[nodiscard]] std::optional<ParsedExternalInfo> parse_external_info_line(
    const std::string_view line, const GameState& root) {
    const std::vector<std::string_view> tokens = split_ascii_tokens(line);
    if (tokens.size() < 2 || tokens[0] != "info") {
        return std::nullopt;
    }
    if (tokens[1] == "string") {
        return std::nullopt;
    }

    ParsedExternalInfo parsed;
    bool has_depth = false;
    bool has_score = false;

    for (std::size_t i = 1; i < tokens.size(); ++i) {
        const std::string_view tok = tokens[i];
        if (tok == "string") {
            return std::nullopt;
        }
        if (tok == "depth" && i + 1 < tokens.size()) {
            int d = 0;
            if (parse_signed_int(tokens[++i], d) && d >= 0) {
                parsed.depth = d;
                has_depth = true;
            }
            continue;
        }
        if (tok == "multipv" && i + 1 < tokens.size()) {
            int mpv = 0;
            if (parse_signed_int(tokens[++i], mpv) && mpv >= 1) {
                parsed.multipv = static_cast<std::size_t>(mpv);
            }
            continue;
        }
        if (tok == "score" && i + 2 < tokens.size()) {
            const std::string_view kind = tokens[i + 1];
            int score_val = 0;
            if ((kind == "cp" || kind == "mate") && parse_signed_int(tokens[i + 2], score_val)) {
                if (kind == "cp") {
                    parsed.eval = MoveScoreEval{score_val, std::nullopt};
                } else {
                    parsed.eval = MoveScoreEval{0, score_val};
                }
                has_score = true;
                i += 2;
                if (i + 1 < tokens.size() &&
                    (tokens[i + 1] == "upperbound" || tokens[i + 1] == "lowerbound")) {
                    parsed.is_bound = true;
                    ++i;
                }
            }
            continue;
        }
        if (tok == "pv") {
            for (std::size_t j = i + 1; j < tokens.size(); ++j) {
                const auto parsed_move = Move::parse_uci(tokens[j]);
                if (!parsed_move.has_value()) {
                    break;
                }
                parsed.pv.push_back(*parsed_move);
            }
            break;
        }
    }

    if (!has_depth || !has_score || parsed.pv.empty()) {
        return std::nullopt;
    }
    if (!root.is_legal(parsed.pv.front())) {
        return std::nullopt;
    }
    return parsed;
}

[[nodiscard]] int info_effective_cp(const MoveScoreEval& eval) noexcept {
    if (eval.mate.has_value()) {
        const auto raw_distance = static_cast<std::int64_t>(*eval.mate);
        const int clamped = static_cast<int>(
            std::min<std::int64_t>(raw_distance < 0 ? -raw_distance : raw_distance, 1'000));
        return *eval.mate > 0 ? (100'000 - clamped) : (-100'000 + clamped);
    }
    return std::clamp(eval.score_cp, -98'999, 98'999);
}

[[nodiscard]] bool has_safe_command_path(const std::filesystem::path& path) noexcept {
    if (path.empty()) {
        return false;
    }
    for (const auto ch : path.native()) {
        if (ch == '\0' || ch == '\n' || ch == '\r' || ch == '"') {
            return false;
        }
    }
    return true;
}

} // namespace

struct ExternalUciEngine::PlatformHandle {
#if defined(_WIN32)
    HANDLE process = nullptr;
    HANDLE stdin_write = nullptr;
    HANDLE stdout_read = nullptr;
    HANDLE stderr_nul = nullptr;
#else
    pid_t pid = -1;
    int stdin_write = -1;
    int stdout_read = -1;
#endif
};

ExternalUciEngine::~ExternalUciEngine() {
    close();
}

ExternalUciEngine::ExternalUciEngine(ExternalUciEngine&& other) noexcept {
    steal_from(other);
}

ExternalUciEngine& ExternalUciEngine::operator=(ExternalUciEngine&& other) noexcept {
    if (this != &other) {
        close();
        steal_from(other);
    }
    return *this;
}

void ExternalUciEngine::steal_from(ExternalUciEngine& other) noexcept {
    handle_ = std::exchange(other.handle_, nullptr);
    read_buffer_ = std::move(other.read_buffer_);
    engine_name_ = std::move(other.engine_name_);
    has_threads_ = std::exchange(other.has_threads_, false);
    has_hash_ = std::exchange(other.has_hash_, false);
    has_multipv_ = std::exchange(other.has_multipv_, false);
    has_analyse_mode_ = std::exchange(other.has_analyse_mode_, false);
    current_multipv_ = std::exchange(other.current_multipv_, 1);
}

void ExternalUciEngine::close() noexcept {
    if (handle_ == nullptr) {
        return;
    }
    PlatformHandle* raw = std::exchange(handle_, nullptr);

#if defined(_WIN32)
    if (raw->stdin_write != nullptr) {
        static constexpr char kQuitCmd[] = "quit\n";
        DWORD written = 0;
        (void)::WriteFile(raw->stdin_write, kQuitCmd, sizeof(kQuitCmd) - 1, &written, nullptr);
        ::CloseHandle(raw->stdin_write);
        raw->stdin_write = nullptr;
    }
    if (raw->stdout_read != nullptr) {
        ::CloseHandle(raw->stdout_read);
        raw->stdout_read = nullptr;
    }
    if (raw->process != nullptr) {
        if (::WaitForSingleObject(raw->process, 1500) == WAIT_TIMEOUT) {
            (void)::TerminateProcess(raw->process, 0);
            (void)::WaitForSingleObject(raw->process, 1500);
        }
        ::CloseHandle(raw->process);
        raw->process = nullptr;
    }
    if (raw->stderr_nul != nullptr && raw->stderr_nul != INVALID_HANDLE_VALUE) {
        ::CloseHandle(raw->stderr_nul);
        raw->stderr_nul = nullptr;
    }
#else
    if (raw->stdin_write >= 0) {
        static constexpr char kQuitCmd[] = "quit\n";
#if defined(MSG_NOSIGNAL)
        const int send_flags = MSG_NOSIGNAL;
#else
        const int send_flags = 0;
#endif
        const ssize_t ignored =
            ::send(raw->stdin_write, kQuitCmd, sizeof(kQuitCmd) - 1, send_flags);
        (void)ignored;
        ::close(raw->stdin_write);
        raw->stdin_write = -1;
    }
    if (raw->stdout_read >= 0) {
        ::close(raw->stdout_read);
        raw->stdout_read = -1;
    }
    if (raw->pid > 0) {
        bool reaped = false;
        int status = 0;
        for (int attempt = 0; attempt < 20; ++attempt) {
            const pid_t res = ::waitpid(raw->pid, &status, WNOHANG);
            if (res == raw->pid || (res < 0 && errno != EINTR)) {
                reaped = true;
                break;
            }
            ::poll(nullptr, 0, 50);
        }
        if (!reaped) {
            (void)::kill(raw->pid, SIGTERM);
            for (int attempt = 0; attempt < 10; ++attempt) {
                const pid_t res = ::waitpid(raw->pid, &status, WNOHANG);
                if (res == raw->pid || (res < 0 && errno != EINTR)) {
                    reaped = true;
                    break;
                }
                ::poll(nullptr, 0, 30);
            }
        }
        if (!reaped) {
            (void)::kill(raw->pid, SIGKILL);
            while (::waitpid(raw->pid, &status, 0) < 0 && errno == EINTR) {
            }
        }
        raw->pid = -1;
    }
#endif

    delete raw;
}

std::expected<void, std::string> ExternalUciEngine::write_command(const std::string_view line) {
    if (handle_ == nullptr) {
        return std::unexpected("external engine process is not running");
    }
    std::string payload;
    payload.reserve(line.size() + 1);
    payload.append(line);
    payload.push_back('\n');

#if defined(_WIN32)
    if (handle_->stdin_write == nullptr) {
        return std::unexpected("external engine stdin pipe is closed");
    }
    std::size_t offset = 0;
    while (offset < payload.size()) {
        DWORD written = 0;
        const DWORD chunk = static_cast<DWORD>(payload.size() - offset);
        if (!::WriteFile(handle_->stdin_write, payload.data() + offset, chunk, &written, nullptr) ||
            written == 0) {
            return std::unexpected("failed writing command to external engine");
        }
        offset += static_cast<std::size_t>(written);
    }
#else
    if (handle_->stdin_write < 0) {
        return std::unexpected("external engine stdin pipe is closed");
    }
    std::size_t offset = 0;
#if defined(MSG_NOSIGNAL)
    const int send_flags = MSG_NOSIGNAL;
#else
    const int send_flags = 0;
#endif
    while (offset < payload.size()) {
        const ssize_t written = ::send(
            handle_->stdin_write, payload.data() + offset, payload.size() - offset, send_flags);
        if (written < 0) {
            if (errno == EINTR) {
                continue;
            }
            return std::unexpected("failed writing command to external engine");
        }
        if (written == 0) {
            return std::unexpected("external engine closed stdin prematurely");
        }
        offset += static_cast<std::size_t>(written);
    }
#endif
    return {};
}

std::expected<std::string, std::string> ExternalUciEngine::read_line_with_timeout(
    const std::uint64_t timeout_ms) {
    if (handle_ == nullptr) {
        return std::unexpected("external engine process is not running");
    }

    const std::uint64_t deadline = monotonic_ms() + timeout_ms;
    for (;;) {
        const std::size_t newline = read_buffer_.find('\n');
        if (newline != std::string::npos) {
            std::string line = read_buffer_.substr(0, newline);
            read_buffer_.erase(0, newline + 1);
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            return line;
        }

        if (read_buffer_.size() > kMaximumExternalLineBytes) {
            return std::unexpected("external engine emitted an excessively long output line");
        }

        const std::uint64_t now = monotonic_ms();
        if (now >= deadline) {
            return std::unexpected("timed out waiting for external UCI engine output");
        }
        const std::uint64_t remaining = deadline - now;

#if defined(_WIN32)
        DWORD available = 0;
        if (!::PeekNamedPipe(handle_->stdout_read, nullptr, 0, nullptr, &available, nullptr)) {
            if (!read_buffer_.empty()) {
                return take_tail_line(read_buffer_);
            }
            return std::unexpected("external engine closed output stream unexpectedly");
        }
        if (available > 0) {
            std::array<char, 4096> chunk{};
            DWORD bytes_read = 0;
            const DWORD to_read = static_cast<DWORD>(std::min<DWORD>(
                available, static_cast<DWORD>(chunk.size())));
            if (!::ReadFile(handle_->stdout_read, chunk.data(), to_read, &bytes_read, nullptr) ||
                bytes_read == 0) {
                if (!read_buffer_.empty()) {
                    return take_tail_line(read_buffer_);
                }
                return std::unexpected("external engine closed output stream unexpectedly");
            }
            read_buffer_.append(chunk.data(), static_cast<std::size_t>(bytes_read));
            continue;
        }
        if (handle_->process != nullptr &&
            ::WaitForSingleObject(handle_->process, 0) == WAIT_OBJECT_0) {
            DWORD post_avail = 0;
            if (!::PeekNamedPipe(handle_->stdout_read, nullptr, 0, nullptr, &post_avail, nullptr) ||
                post_avail == 0) {
                if (!read_buffer_.empty()) {
                    return take_tail_line(read_buffer_);
                }
                return std::unexpected("external engine exited unexpectedly");
            }
            continue;
        }
        ::Sleep(static_cast<DWORD>(std::min<std::uint64_t>(2ULL, remaining)));
#else
        pollfd pfd{};
        pfd.fd = handle_->stdout_read;
        pfd.events = POLLIN;
        const int slice = static_cast<int>(std::min<std::uint64_t>(remaining, 250ULL));
        const int poll_rc = ::poll(&pfd, 1, slice);
        if (poll_rc < 0) {
            if (errno == EINTR) {
                continue;
            }
            return std::unexpected("failed polling external engine pipe");
        }
        if (poll_rc == 0) {
            continue;
        }
        std::array<char, 4096> chunk{};
        const ssize_t bytes_read = ::read(handle_->stdout_read, chunk.data(), chunk.size());
        if (bytes_read < 0) {
            if (errno == EINTR || errno == EAGAIN) {
                continue;
            }
            return std::unexpected("failed reading from external engine");
        }
        if (bytes_read == 0) {
            if (!read_buffer_.empty()) {
                return take_tail_line(read_buffer_);
            }
            return std::unexpected("external engine exited unexpectedly");
        }
        read_buffer_.append(chunk.data(), static_cast<std::size_t>(bytes_read));
#endif
    }
}

std::expected<void, std::string> ExternalUciEngine::wait_readyok() {
    if (auto sent = write_command("isready"); !sent) {
        return std::unexpected(sent.error());
    }
    const std::uint64_t deadline = monotonic_ms() + kReadyTimeoutMs;
    for (;;) {
        const std::uint64_t now = monotonic_ms();
        if (now >= deadline) {
            return std::unexpected("external UCI engine did not respond with readyok");
        }
        auto line = read_line_with_timeout(deadline - now);
        if (!line) {
            return std::unexpected(line.error());
        }
        if (trim_ascii(*line) == "readyok") {
            return {};
        }
    }
}

std::expected<void, std::string> ExternalUciEngine::ensure_multipv(const std::size_t multipv) {
    const std::size_t clamped = std::max<std::size_t>(1, multipv);
    if (!has_multipv_ || current_multipv_ == clamped) {
        return {};
    }
    if (auto sent = write_command("setoption name MultiPV value " + std::to_string(clamped));
        !sent) {
        return std::unexpected(sent.error());
    }
    if (auto ready = wait_readyok(); !ready) {
        return std::unexpected(ready.error());
    }
    current_multipv_ = clamped;
    return {};
}

std::expected<ExternalUciEngine, std::string> ExternalUciEngine::launch(
    const std::filesystem::path& executable, const std::size_t threads,
    const std::size_t hash_mb) {
    if (!has_safe_command_path(executable)) {
        return std::unexpected("invalid external engine executable path");
    }

    auto* handle = new PlatformHandle();

#if defined(_WIN32)
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.lpSecurityDescriptor = nullptr;
    sa.bInheritHandle = TRUE;

    HANDLE stdin_read = nullptr;
    HANDLE stdin_write = nullptr;
    HANDLE stdout_read = nullptr;
    HANDLE stdout_write = nullptr;

    if (!::CreatePipe(&stdout_read, &stdout_write, &sa, 0)) {
        delete handle;
        return std::unexpected("failed creating stdout pipe for external engine");
    }
    if (!::SetHandleInformation(stdout_read, HANDLE_FLAG_INHERIT, 0)) {
        ::CloseHandle(stdout_read);
        ::CloseHandle(stdout_write);
        delete handle;
        return std::unexpected("failed configuring stdout pipe inheritance");
    }

    if (!::CreatePipe(&stdin_read, &stdin_write, &sa, 0)) {
        ::CloseHandle(stdout_read);
        ::CloseHandle(stdout_write);
        delete handle;
        return std::unexpected("failed creating stdin pipe for external engine");
    }
    if (!::SetHandleInformation(stdin_write, HANDLE_FLAG_INHERIT, 0)) {
        ::CloseHandle(stdin_read);
        ::CloseHandle(stdin_write);
        ::CloseHandle(stdout_read);
        ::CloseHandle(stdout_write);
        delete handle;
        return std::unexpected("failed configuring stdin pipe inheritance");
    }

    HANDLE stderr_nul = ::CreateFileW(
        L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = stdin_read;
    si.hStdOutput = stdout_write;
    si.hStdError = (stderr_nul != INVALID_HANDLE_VALUE) ? stderr_nul : stdout_write;

    PROCESS_INFORMATION pi{};
    std::wstring cmdline = L"\"" + executable.wstring() + L"\"";
    std::optional<std::wstring> child_env = build_filtered_windows_environment();
    const DWORD creation_flags =
        CREATE_NO_WINDOW | (child_env.has_value() ? CREATE_UNICODE_ENVIRONMENT : 0U);
    LPVOID env_ptr = child_env.has_value() ? static_cast<LPVOID>(child_env->data()) : nullptr;
    const BOOL created = ::CreateProcessW(
        nullptr, cmdline.data(), nullptr, nullptr, TRUE, creation_flags,
        env_ptr, nullptr, &si, &pi);

    ::CloseHandle(stdin_read);
    ::CloseHandle(stdout_write);

    if (!created) {
        const DWORD err = ::GetLastError();
        ::CloseHandle(stdin_write);
        ::CloseHandle(stdout_read);
        if (stderr_nul != INVALID_HANDLE_VALUE) {
            ::CloseHandle(stderr_nul);
        }
        delete handle;
        const std::u8string utf8 = executable.u8string();
        const std::string display_path(reinterpret_cast<const char*>(utf8.data()), utf8.size());
        return std::unexpected(
            "failed to launch external UCI engine '" + display_path +
            "' (win32 error " + std::to_string(err) + ")");
    }

    ::CloseHandle(pi.hThread);
    handle->process = pi.hProcess;
    handle->stdin_write = stdin_write;
    handle->stdout_read = stdout_read;
    handle->stderr_nul = stderr_nul;
#else
    int in_sv[2]{-1, -1};
    int out_sv[2]{-1, -1};
    int exec_err_pipe[2]{-1, -1};
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, in_sv) != 0) {
        delete handle;
        return std::unexpected("failed creating stdin socket for external engine");
    }
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, out_sv) != 0) {
        ::close(in_sv[0]);
        ::close(in_sv[1]);
        delete handle;
        return std::unexpected("failed creating stdout socket for external engine");
    }
    if (::pipe(exec_err_pipe) != 0) {
        ::close(in_sv[0]);
        ::close(in_sv[1]);
        ::close(out_sv[0]);
        ::close(out_sv[1]);
        delete handle;
        return std::unexpected("failed creating exec status pipe for external engine");
    }
    (void)::fcntl(in_sv[1], F_SETFD, FD_CLOEXEC);
    (void)::fcntl(out_sv[0], F_SETFD, FD_CLOEXEC);
    (void)::fcntl(exec_err_pipe[1], F_SETFD, FD_CLOEXEC);

    const std::string exe_str = executable.string();
    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(in_sv[0]);
        ::close(in_sv[1]);
        ::close(out_sv[0]);
        ::close(out_sv[1]);
        ::close(exec_err_pipe[0]);
        ::close(exec_err_pipe[1]);
        delete handle;
        return std::unexpected("failed to fork external UCI engine process");
    }

    if (pid == 0) {
        ::close(in_sv[1]);
        ::close(out_sv[0]);
        ::close(exec_err_pipe[0]);
        (void)::dup2(in_sv[0], STDIN_FILENO);
        (void)::dup2(out_sv[1], STDOUT_FILENO);
        const int devnull = ::open("/dev/null", O_WRONLY);
        if (devnull >= 0 && devnull != STDERR_FILENO) {
            (void)::dup2(devnull, STDERR_FILENO);
            ::close(devnull);
        }
        if (in_sv[0] > STDERR_FILENO) {
            ::close(in_sv[0]);
        }
        if (out_sv[1] > STDERR_FILENO) {
            ::close(out_sv[1]);
        }

        for (const char* name : kClearEnvVars) {
            (void)::unsetenv(name);
        }

        char* const argv[] = {const_cast<char*>(exe_str.c_str()), nullptr};
        ::execvp(exe_str.c_str(), argv);
        const int err = errno;
        const ssize_t ignored = ::write(exec_err_pipe[1], &err, sizeof(err));
        (void)ignored;
        ::close(exec_err_pipe[1]);
        ::_exit(127);
    }

    ::close(in_sv[0]);
    ::close(out_sv[1]);
    ::close(exec_err_pipe[1]);

    int child_errno = 0;
    std::size_t err_read = 0;
    while (err_read < sizeof(child_errno)) {
        const ssize_t n = ::read(
            exec_err_pipe[0],
            reinterpret_cast<char*>(&child_errno) + err_read,
            sizeof(child_errno) - err_read);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (n == 0) {
            break;
        }
        err_read += static_cast<std::size_t>(n);
    }
    ::close(exec_err_pipe[0]);

    if (err_read == sizeof(child_errno)) {
        ::close(in_sv[1]);
        ::close(out_sv[0]);
        int status = 0;
        while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
        }
        delete handle;
        return std::unexpected(
            "failed to launch external UCI engine '" + executable.string() +
            "' (errno " + std::to_string(child_errno) + ")");
    }

#if defined(SO_NOSIGPIPE)
    const int one = 1;
    (void)::setsockopt(in_sv[1], SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    handle->pid = pid;
    handle->stdin_write = in_sv[1];
    handle->stdout_read = out_sv[0];
#endif

    const auto to_utf8 = [](const std::filesystem::path& path) {
        const std::u8string utf8 = path.u8string();
        return std::string(reinterpret_cast<const char*>(utf8.data()), utf8.size());
    };
    ExternalUciEngine engine;
    engine.handle_ = handle;
    engine.engine_name_ = executable.filename().empty()
        ? to_utf8(executable)
        : to_utf8(executable.filename());

    if (auto sent = engine.write_command("uci"); !sent) {
        return std::unexpected(sent.error());
    }

    const std::uint64_t deadline = monotonic_ms() + kHandshakeTimeoutMs;
    bool got_uciok = false;
    while (!got_uciok) {
        const std::uint64_t now = monotonic_ms();
        if (now >= deadline) {
            return std::unexpected("external engine did not complete UCI handshake");
        }
        auto line = engine.read_line_with_timeout(deadline - now);
        if (!line) {
            return std::unexpected(
                "failed reading UCI handshake from '" + to_utf8(executable) + "': " +
                line.error());
        }
        const std::string_view trimmed = trim_ascii(*line);
        if (trimmed == "uciok") {
            got_uciok = true;
            break;
        }
        if (trimmed.starts_with("id name ")) {
            const std::string_view parsed_name = trim_ascii(trimmed.substr(8));
            if (!parsed_name.empty()) {
                engine.engine_name_ = std::string(parsed_name);
            }
            continue;
        }
        if (trimmed.starts_with("option name ")) {
            const std::size_t type_pos = trimmed.find(" type ", 12);
            if (type_pos != std::string_view::npos) {
                const std::string_view opt_name = trim_ascii(trimmed.substr(12, type_pos - 12));
                if (equals_ignore_case(opt_name, "Threads")) {
                    engine.has_threads_ = true;
                } else if (equals_ignore_case(opt_name, "Hash")) {
                    engine.has_hash_ = true;
                } else if (equals_ignore_case(opt_name, "MultiPV")) {
                    engine.has_multipv_ = true;
                } else if (equals_ignore_case(opt_name, "UCI_AnalyseMode")) {
                    engine.has_analyse_mode_ = true;
                }
            }
        }
    }

    if (engine.has_threads_ && threads >= 1) {
        if (auto sent = engine.write_command("setoption name Threads value " + std::to_string(threads));
            !sent) {
            return std::unexpected(sent.error());
        }
    }
    if (engine.has_hash_ && hash_mb >= 1) {
        if (auto sent = engine.write_command("setoption name Hash value " + std::to_string(hash_mb));
            !sent) {
            return std::unexpected(sent.error());
        }
    }
    if (engine.has_analyse_mode_) {
        if (auto sent = engine.write_command("setoption name UCI_AnalyseMode value true"); !sent) {
            return std::unexpected(sent.error());
        }
    }
    if (auto ready = engine.wait_readyok(); !ready) {
        return std::unexpected(ready.error());
    }
    if (auto ng = engine.new_game(); !ng) {
        return std::unexpected(ng.error());
    }

    return engine;
}

std::expected<void, std::string> ExternalUciEngine::new_game() {
    if (auto sent = write_command("ucinewgame"); !sent) {
        return std::unexpected(sent.error());
    }
    return wait_readyok();
}

std::expected<ExternalAnalysisLine, std::string> ExternalUciEngine::analyze_position(
    const GameState& root, const SearchLimits& limits, const std::size_t requested_multipv,
    const std::optional<Move> restricted_move) {
    const std::size_t target_multipv =
        restricted_move.has_value() ? 1U : std::max<std::size_t>(1U, requested_multipv);
    if (auto mpv = ensure_multipv(target_multipv); !mpv) {
        return std::unexpected(mpv.error());
    }

    if (auto pos = write_command("position fen " + root.fen()); !pos) {
        return std::unexpected(pos.error());
    }

    std::string go_cmd = "go";
    go_cmd.reserve(64);
    const auto append_int = [&](const auto value) {
        std::array<char, 32> buf{};
        const auto [ptr, ec] = std::to_chars(buf.data(), buf.data() + buf.size(), value);
        if (ec == std::errc{}) {
            go_cmd.append(buf.data(), static_cast<std::size_t>(ptr - buf.data()));
        }
    };
    bool has_limit = false;
    if (limits.depth.has_value()) {
        go_cmd += " depth ";
        append_int(*limits.depth);
        has_limit = true;
    }
    if (limits.movetime.has_value()) {
        go_cmd += " movetime ";
        append_int(std::max<std::int64_t>(1, limits.movetime->count()));
        has_limit = true;
    }
    if (limits.nodes.has_value()) {
        go_cmd += " nodes ";
        append_int(*limits.nodes);
        has_limit = true;
    }
    if (!has_limit) {
        go_cmd += " depth 4";
    }
    if (restricted_move.has_value()) {
        std::array<char, 5> move_buf{};
        go_cmd += " searchmoves ";
        go_cmd += restricted_move->format_uci(move_buf);
    }

    if (auto sent = write_command(go_cmd); !sent) {
        return std::unexpected(sent.error());
    }

    std::optional<ParsedExternalInfo> primary;
    std::optional<ParsedExternalInfo> secondary;
    std::vector<ParsedExternalInfo> by_root_move;
    std::optional<Move> final_bestmove;

    std::uint64_t idle_budget_ms = kDefaultSearchIdleTimeoutMs;
    if (limits.movetime.has_value()) {
        const std::uint64_t safe_movetime_ms = static_cast<std::uint64_t>(std::clamp<std::int64_t>(
            limits.movetime->count(), 1, static_cast<std::int64_t>(kMaximumSearchTotalTimeoutMs)));
        idle_budget_ms = std::clamp<std::uint64_t>(
            safe_movetime_ms * 10ULL + 10'000ULL, 60'000ULL, kMaximumSearchTotalTimeoutMs);
    }
    const std::uint64_t hard_deadline = monotonic_ms() + kMaximumSearchTotalTimeoutMs;
    std::uint64_t idle_deadline = monotonic_ms() + idle_budget_ms;

    for (;;) {
        const std::uint64_t now = monotonic_ms();
        const std::uint64_t next_deadline = std::min(idle_deadline, hard_deadline);
        if (now >= next_deadline) {
            return std::unexpected("timed out waiting for external UCI engine search completion");
        }
        auto line = read_line_with_timeout(next_deadline - now);
        if (!line) {
            return std::unexpected(line.error());
        }
        const std::string_view trimmed = trim_ascii(*line);
        if (trimmed.empty()) {
            continue;
        }
        if (trimmed.starts_with("bestmove ") || trimmed == "bestmove") {
            const std::vector<std::string_view> tokens = split_ascii_tokens(trimmed);
            if (tokens.size() >= 2 && tokens[1] != "0000" && tokens[1] != "(none)") {
                const auto parsed = Move::parse_uci(tokens[1]);
                if (parsed.has_value() && root.is_legal(*parsed)) {
                    final_bestmove = *parsed;
                }
            }
            break;
        }
        if (trimmed.starts_with("info ")) {
            if (const auto info = parse_external_info_line(trimmed, root); info.has_value()) {
                idle_deadline = monotonic_ms() + idle_budget_ms;
                if (info->multipv == 1) {
                    if (should_replace_info(primary, *info)) {
                        primary = *info;
                    }
                } else if (info->multipv == 2) {
                    if (should_replace_info(secondary, *info)) {
                        secondary = *info;
                    }
                }
                const Move root_move = info->pv.front();
                auto existing = std::find_if(
                    by_root_move.begin(), by_root_move.end(),
                    [root_move](const ParsedExternalInfo& entry) {
                        return !entry.pv.empty() && entry.pv.front() == root_move;
                    });
                if (existing == by_root_move.end()) {
                    by_root_move.push_back(*info);
                } else if (should_replace_info(*existing, *info)) {
                    *existing = *info;
                }
            }
        }
    }

    if (!final_bestmove.has_value() && primary.has_value() && !primary->pv.empty()) {
        final_bestmove = primary->pv.front();
    }
    if (!final_bestmove.has_value()) {
        return std::unexpected("external UCI engine returned no legal bestmove");
    }

    ExternalAnalysisLine output;
    output.best_move = *final_bestmove;
    const ParsedExternalInfo* chosen_primary = nullptr;
    if (primary.has_value() && !primary->pv.empty() && primary->pv.front() == output.best_move) {
        chosen_primary = &*primary;
    } else {
        for (const ParsedExternalInfo& candidate : by_root_move) {
            if (!candidate.pv.empty() && candidate.pv.front() == output.best_move) {
                chosen_primary = &candidate;
                break;
            }
        }
        if (chosen_primary == nullptr && primary.has_value()) {
            chosen_primary = &*primary;
        }
    }
    if (chosen_primary != nullptr) {
        output.best_eval = chosen_primary->eval;
        output.depth = chosen_primary->depth;
        output.best_pv = chosen_primary->pv;
    }

    if (!restricted_move.has_value() && target_multipv >= 2) {
        if (secondary.has_value() && !secondary->pv.empty() &&
            secondary->depth >= output.depth && secondary->pv.front() != output.best_move) {
            output.second_best_move = secondary->pv.front();
            output.second_best_eval = secondary->eval;
            output.second_pv = std::move(secondary->pv);
        } else {
            const ParsedExternalInfo* runner_up = nullptr;
            int runner_up_cp = std::numeric_limits<int>::min();
            for (const ParsedExternalInfo& candidate : by_root_move) {
                if (candidate.pv.empty() || candidate.pv.front() == output.best_move ||
                    candidate.depth + 1 < output.depth) {
                    continue;
                }
                const int cp = info_effective_cp(candidate.eval);
                if (runner_up == nullptr || candidate.depth > runner_up->depth ||
                    (candidate.depth == runner_up->depth && cp > runner_up_cp)) {
                    runner_up = &candidate;
                    runner_up_cp = cp;
                }
            }
            if (runner_up != nullptr) {
                output.second_best_move = runner_up->pv.front();
                output.second_best_eval = runner_up->eval;
                output.second_pv = runner_up->pv;
            }
        }
    }

    return output;
}

std::expected<GameAnnotationResult, std::string> annotate_game_with_external_engine(
    ExternalUciEngine& engine, const GameState& initial_position,
    const std::span<const Move> moves, const MoveAnnotationOptions& options) {
    const auto analyze_root = [](void* ctx, const GameState& root, const Move played_move,
                                 const SearchLimits& base_limits, const std::size_t legal_count,
                                 const MoveAnnotationOptions&)
        -> std::expected<RootAnalysisOutput, std::string> {
        auto* ext = static_cast<ExternalUciEngine*>(ctx);
        const std::size_t requested_multipv = std::min<std::size_t>(2, legal_count);
        auto line = ext->analyze_position(root, base_limits, requested_multipv, std::nullopt);
        if (!line) {
            return std::unexpected(line.error());
        }
        RootAnalysisOutput out;
        out.best_move = line->best_move.is_no_move() ? played_move : line->best_move;
        out.best_eval = line->best_eval;
        out.second_best_move = line->second_best_move;
        out.second_best_eval = line->second_best_eval;
        out.completed_depth = line->depth;
        out.best_pv = std::move(line->best_pv);
        out.second_pv = std::move(line->second_pv);
        return out;
    };

    const auto analyze_played = [](void* ctx, const GameState& root, const Move played_move,
                                   const SearchLimits& base_limits, const MoveAnnotationOptions&)
        -> std::expected<PlayedMoveAnalysisOutput, std::string> {
        auto* ext = static_cast<ExternalUciEngine*>(ctx);
        auto line = ext->analyze_position(root, base_limits, 1, played_move);
        if (!line) {
            return std::unexpected(line.error());
        }
        PlayedMoveAnalysisOutput out;
        out.eval = line->best_eval;
        out.pv = std::move(line->best_pv);
        return out;
    };

    return annotate_game_with_backend(
        &engine, analyze_root, analyze_played, initial_position, moves, options);
}

} // namespace koi::detail
