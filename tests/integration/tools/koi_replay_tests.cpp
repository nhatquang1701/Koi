#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <initializer_list>
#include <iostream>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "koi/detail/path_utf8.hpp"
#include "koi_test_support.hpp"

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
#include <fcntl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

std::filesystem::path replay_path;

struct ProcessResult {
    int exit_code = 1;
    std::string stdout_text;
};

ProcessResult run_replay_process(const std::filesystem::path& replay,
                                 std::span<const std::string_view> args) {
#if defined(_WIN32)
    const auto quote_argument = [](std::wstring_view argument) {
        std::wstring quoted{L"\""};
        std::size_t backslashes = 0;
        for (const wchar_t character : argument) {
            if (character == L'\\') {
                ++backslashes;
            } else if (character == L'"') {
                quoted.append(backslashes * 2U + 1U, L'\\');
                quoted.push_back(character);
                backslashes = 0;
            } else {
                quoted.append(backslashes, L'\\');
                backslashes = 0;
                quoted.push_back(character);
            }
        }
        quoted.append(backslashes * 2U, L'\\');
        quoted.push_back(L'"');
        return quoted;
    };

    SECURITY_ATTRIBUTES security{};
    security.nLength = sizeof(security);
    security.bInheritHandle = TRUE;

    HANDLE read_pipe = nullptr;
    HANDLE write_pipe = nullptr;
    if (!::CreatePipe(&read_pipe, &write_pipe, &security, 0)) {
        throw std::runtime_error("unable to create stdout pipe for koi-replay");
    }
    struct HandleGuard {
        HANDLE handle = nullptr;
        ~HandleGuard() {
            if (handle != nullptr && handle != INVALID_HANDLE_VALUE) {
                ::CloseHandle(handle);
            }
        }
    };
    HandleGuard read_guard{read_pipe};
    HandleGuard write_guard{write_pipe};
    (void)::SetHandleInformation(read_pipe, HANDLE_FLAG_INHERIT, 0);

    HANDLE nul_stderr = ::CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                      &security, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    HandleGuard stderr_guard{nul_stderr};

    std::wstring command = quote_argument(replay.wstring());
    for (const std::string_view arg : args) {
        command += L' ';
        command += quote_argument(koi::detail::path_from_utf8(arg).wstring());
    }

    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = ::GetStdHandle(STD_INPUT_HANDLE);
    startup.hStdOutput = write_pipe;
    startup.hStdError = (nul_stderr != nullptr && nul_stderr != INVALID_HANDLE_VALUE)
        ? nul_stderr
        : ::GetStdHandle(STD_ERROR_HANDLE);

    PROCESS_INFORMATION process{};
    if (!::CreateProcessW(replay.c_str(), command.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
                          nullptr, nullptr, &startup, &process)) {
        throw std::runtime_error("unable to start koi-replay");
    }
    HandleGuard thread_guard{process.hThread};
    HandleGuard proc_guard{process.hProcess};

    // Close the parent's copy of the write end so ReadFile terminates at EOF.
    ::CloseHandle(write_guard.handle);
    write_guard.handle = nullptr;

    ProcessResult result;
    std::array<char, 512> buffer{};
    DWORD bytes_read = 0;
    while (::ReadFile(read_pipe, buffer.data(), static_cast<DWORD>(buffer.size()), &bytes_read,
                      nullptr) &&
           bytes_read > 0) {
        result.stdout_text.append(buffer.data(), static_cast<std::size_t>(bytes_read));
    }

    ::WaitForSingleObject(process.hProcess, INFINITE);
    DWORD exit_code = 1;
    ::GetExitCodeProcess(process.hProcess, &exit_code);
    result.exit_code = static_cast<int>(exit_code);

    std::erase(result.stdout_text, '\r');
    return result;
#else
    int pipe_fds[2]{-1, -1};
    if (::pipe(pipe_fds) != 0) {
        throw std::runtime_error("unable to create stdout pipe for koi-replay");
    }

    std::vector<std::string> owned;
    owned.reserve(args.size() + 1U);
    owned.push_back(replay.string());
    for (const std::string_view arg : args) {
        owned.emplace_back(arg);
    }
    std::vector<char*> argv;
    argv.reserve(owned.size() + 1U);
    for (std::string& item : owned) {
        argv.push_back(item.data());
    }
    argv.push_back(nullptr);

    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipe_fds[0]);
        ::close(pipe_fds[1]);
        throw std::runtime_error("unable to fork koi-replay");
    }
    if (pid == 0) {
        ::close(pipe_fds[0]);
        ::dup2(pipe_fds[1], STDOUT_FILENO);
        ::close(pipe_fds[1]);
        const int devnull = ::open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDERR_FILENO);
            ::close(devnull);
        }
        ::execv(owned[0].c_str(), argv.data());
        ::_exit(127);
    }

    ::close(pipe_fds[1]);
    ProcessResult result;
    std::array<char, 512> buffer{};
    for (;;) {
        const ssize_t n = ::read(pipe_fds[0], buffer.data(), buffer.size());
        if (n > 0) {
            result.stdout_text.append(buffer.data(), static_cast<std::size_t>(n));
        } else if (n == 0) {
            break;
        } else if (errno != EINTR) {
            break;
        }
    }
    ::close(pipe_fds[0]);

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            throw std::runtime_error("waitpid failed for koi-replay");
        }
    }
    if (WIFEXITED(status)) {
        result.exit_code = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        result.exit_code = 128 + WTERMSIG(status);
    }
    return result;
#endif
}

std::string run_replay_raw(const std::filesystem::path& replay,
                           std::initializer_list<std::string_view> args) {
    const std::vector<std::string_view> arg_vec(args);
    const ProcessResult result = run_replay_process(replay, arg_vec);
    if (result.exit_code != 0) {
        throw std::runtime_error("koi-replay exited unsuccessfully (" +
                                 std::to_string(result.exit_code) + "): " + result.stdout_text);
    }
    return result.stdout_text;
}

std::map<std::string, std::string> run_replay(const std::filesystem::path& replay,
                                              std::initializer_list<std::string_view> args) {
    const std::string output = run_replay_raw(replay, args);

    std::map<std::string, std::string> fields;
    std::size_t offset = 0;
    while (offset < output.size()) {
        const std::size_t newline = output.find('\n', offset);
        const std::string line = output.substr(offset, newline - offset);
        const std::size_t separator = line.find(' ');
        if (separator != std::string::npos) {
            fields.emplace(line.substr(0, separator), line.substr(separator + 1));
        }
        if (newline == std::string::npos) {
            break;
        }
        offset = newline + 1;
    }
    return fields;
}

int run_replay_exit_code(const std::filesystem::path& replay,
                         std::initializer_list<std::string_view> args) {
    const std::vector<std::string_view> arg_vec(args);
    return run_replay_process(replay, arg_vec).exit_code;
}

void require_field(const std::map<std::string, std::string>& fields, std::string_view field,
                   std::string_view expected) {
    const auto iterator = fields.find(std::string(field));
    koi::test::require(iterator != fields.end() && iterator->second == expected,
                       "expected " + std::string(field) + " " + std::string(expected));
}

void test_startpos_replay() {
    const auto fields = run_replay(replay_path, {"startpos", "moves", "e2e4", "e7e5", "g1f3"});
    require_field(fields, "legal", "1");
    require_field(fields, "result", "*");
    require_field(fields, "termination", "ongoing");
    require_field(fields, "fen", "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2");
}

void test_castling_replay() {
    const auto fields = run_replay(
        replay_path, {"fen", "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "moves", "e1g1"});
    require_field(fields, "legal", "1");
    require_field(fields, "fen", "r3k2r/8/8/8/8/8/8/R4RK1 b kq - 1 1");
}

void test_en_passant_replay() {
    const auto fields = run_replay(
        replay_path,
        {"fen", "rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 2", "moves", "d5e6"});
    require_field(fields, "legal", "1");
    require_field(fields, "fen", "rnbqkbnr/pppp1ppp/4P3/8/8/8/PPP1PPPP/RNBQKBNR b KQkq - 0 2");
}

void test_promotion_replay() {
    const auto fields =
        run_replay(replay_path, {"fen", "4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "moves", "a7a8q"});
    require_field(fields, "legal", "1");
    require_field(fields, "fen", "Q3k3/8/8/8/8/8/8/4K3 b - - 0 1");
}

void test_illegal_move_does_not_corrupt_state() {
    const auto fields = run_replay(replay_path, {"startpos", "moves", "e2e4", "e2e5"});
    require_field(fields, "legal", "0");
    require_field(fields, "termination", "illegal move");
    require_field(fields, "fen", "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
}

void test_checkmate_classification() {
    const auto fields = run_replay(replay_path, {"fen", "7k/6Q1/5K2/8/8/8/8/8 b - - 0 1"});
    require_field(fields, "legal", "1");
    require_field(fields, "result", "1-0");
    require_field(fields, "termination", "checkmate");
}

void test_stalemate_classification() {
    const auto fields = run_replay(replay_path, {"fen", "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"});
    require_field(fields, "legal", "1");
    require_field(fields, "result", "1/2-1/2");
    require_field(fields, "termination", "stalemate");
}

void test_rule_draw_classification() {
    const auto fields = run_replay(replay_path, {"fen", "4k3/8/8/8/8/8/8/4K3 w - - 0 1"});
    require_field(fields, "legal", "1");
    require_field(fields, "result", "1/2-1/2");
    require_field(fields, "termination", "rule draw");
}

void test_repetition_draw_classification() {
    const auto fields = run_replay(
        replay_path,
        {"startpos", "moves", "g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"});
    require_field(fields, "legal", "1");
    require_field(fields, "result", "1/2-1/2");
    require_field(fields, "termination", "rule draw");
}

void test_stray_move_is_rejected_without_moves_marker() {
    koi::test::require(run_replay_exit_code(replay_path, {"startpos", "e2e4"}) == 2,
                       "stray coordinate argument must be rejected with exit code 2");
}

void test_san_moves_replay() {
    const auto ruy = run_replay(
        replay_path, {"startpos", "moves", "e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6", "O-O"});
    require_field(ruy, "legal", "1");
    require_field(ruy, "result", "*");
    require_field(ruy, "termination", "ongoing");
    require_field(ruy, "fen",
                  "r1bqkb1r/1ppp1ppp/p1n2n2/4p3/B3P3/5N2/PPPP1PPP/RNBQ1RK1 b kq - 3 5");

    const auto fools = run_replay(replay_path, {"startpos", "moves", "f3", "e5", "g4", "Qh4#"});
    require_field(fools, "legal", "1");
    require_field(fools, "result", "0-1");
    require_field(fools, "termination", "checkmate");

    const auto four_field =
        run_replay(replay_path, {"fen", "r3k2r/8/8/8/8/8/8/R3K2R w KQkq -", "moves", "O-O"});
    require_field(four_field, "legal", "1");
    require_field(four_field, "fen", "r3k2r/8/8/8/8/8/8/R4RK1 b kq - 1 1");
}

void test_pgn_output_and_illegal_pgn_exit() {
    const std::string pgn =
        run_replay_raw(replay_path, {"--pgn", "startpos", "moves", "e4", "e5", "Nf3", "Nc6", "Bb5"});
    koi::test::require(pgn.contains("[Event \"Koi Session\"]"),
                       "PGN export must include Event tag");
    koi::test::require(pgn.contains("[Result \"*\"]"),
                       "PGN export must include Result tag");
    koi::test::require(pgn.contains("1. e4 e5 2. Nf3 Nc6 3. Bb5 *"),
                       "PGN export must format SAN movetext");

    koi::test::require(
        run_replay_exit_code(replay_path, {"--pgn", "startpos", "moves", "e4", "e5", "Qh9"}) == 2,
        "koi-replay --pgn must exit 2 on illegal moves");
}

void test_queenside_castling_underpromotion_and_ep_pin() {
    const auto queenside = run_replay(
        replay_path, {"fen", "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "moves", "e1c1"});
    require_field(queenside, "legal", "1");
    require_field(queenside, "fen", "r3k2r/8/8/8/8/8/8/2KR3R b kq - 1 1");

    const auto knight_promo =
        run_replay(replay_path, {"fen", "4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "moves", "a7a8n"});
    require_field(knight_promo, "legal", "1");
    require_field(knight_promo, "fen", "N3k3/8/8/8/8/8/8/4K3 b - - 0 1");

    // Horizontal en-passant pin: capturing c6 exposes White's king on a5 to Black's rook on h5.
    // Canonical FEN serialization also clears uncapturable en-passant targets to '-'.
    const auto ep_pin =
        run_replay(replay_path, {"fen", "8/8/8/KPp4r/8/8/8/7k w - c6 0 1", "moves", "b5c6"});
    require_field(ep_pin, "legal", "0");
    require_field(ep_pin, "termination", "illegal move");
    require_field(ep_pin, "fen", "8/8/8/KPp4r/8/8/8/7k w - - 0 1");
}

void test_cli_flags_and_invalid_fen_rejection() {
    const std::string help = run_replay_raw(replay_path, {"--help"});
    koi::test::require(help.contains("usage: koi-replay"),
                       "koi-replay --help must print usage text");

    const std::string pgn_help = run_replay_raw(replay_path, {"--pgn", "--help"});
    koi::test::require(pgn_help.contains("usage: koi-replay"),
                       "koi-replay --pgn --help must print usage text");

    const std::string version = run_replay_raw(replay_path, {"--version"});
    koi::test::require(version.contains("koi-replay "),
                       "koi-replay --version must print version banner");

    const std::string pgn_version = run_replay_raw(replay_path, {"--pgn", "--version"});
    koi::test::require(pgn_version.contains("koi-replay "),
                       "koi-replay --pgn --version must print version banner");

    koi::test::require(run_replay_exit_code(replay_path, {"--bogus", "--help"}) == 2,
                       "koi-replay must reject unknown flags before --help");
    koi::test::require(run_replay_exit_code(replay_path, {"--bogus", "startpos"}) == 2,
                       "koi-replay must reject unknown flags before startpos");
    koi::test::require(
        run_replay_exit_code(replay_path, {"fen", "8/8/8/8/8/8/8/8 w - - 0 1"}) == 2,
        "koi-replay must exit 2 on a kingless invalid FEN");
    koi::test::require(run_replay_exit_code(replay_path, {"fen", "not-a-fen"}) == 2,
                       "koi-replay must exit 2 on a malformed FEN");
    koi::test::require(run_replay_exit_code(replay_path, {}) == 2,
                       "koi-replay with no arguments must exit 2");
    koi::test::require(run_replay_exit_code(replay_path, {"--pgn"}) == 2,
                       "koi-replay --pgn without a position must exit 2");
}

void test_bare_fen_and_custom_fen_pgn_export() {
    // Bare 4-field and 6-field FENs without the optional leading "fen" token.
    const auto bare_four =
        run_replay(replay_path, {"r3k2r/8/8/8/8/8/8/R3K2R w KQkq -", "moves", "e1g1"});
    require_field(bare_four, "legal", "1");
    require_field(bare_four, "fen", "r3k2r/8/8/8/8/8/8/R4RK1 b kq - 1 1");

    const auto bare_six =
        run_replay(replay_path, {"7k/5Q2/5K2/8/8/8/8/8 w - - 0 1", "moves", "f7g7"});
    require_field(bare_six, "legal", "1");
    require_field(bare_six, "result", "1-0");
    require_field(bare_six, "termination", "checkmate");

    // --pgn from a custom non-startpos FEN must emit SetUp/FEN headers and mate result.
    const std::string pgn = run_replay_raw(
        replay_path, {"--pgn", "fen", "7k/5Q2/5K2/8/8/8/8/8 w - - 0 1", "moves", "Qg7#"});
    koi::test::require(pgn.contains("[SetUp \"1\"]"),
                       "custom FEN PGN export must include SetUp tag");
    koi::test::require(pgn.contains("[FEN \"7k/5Q2/5K2/8/8/8/8/8 w - - 0 1\"]"),
                       "custom FEN PGN export must include starting FEN tag");
    koi::test::require(pgn.contains("[Result \"1-0\"]"),
                       "checkmate PGN export must record 1-0 result");
    koi::test::require(pgn.contains("1. Qg7# 1-0"),
                       "checkmate PGN export must format mate SAN movetext");
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || argv[1] == nullptr) {
        std::cerr << "usage: koi_replay_tests <koi-replay-path>\n";
        return 2;
    }
    replay_path = koi::detail::path_from_utf8(argv[1]);

    const std::vector<koi::test::TestCase> tests{
        {"startpos replay", test_startpos_replay},
        {"castling replay", test_castling_replay},
        {"en passant replay", test_en_passant_replay},
        {"promotion replay", test_promotion_replay},
        {"illegal move transaction", test_illegal_move_does_not_corrupt_state},
        {"checkmate classification", test_checkmate_classification},
        {"stalemate classification", test_stalemate_classification},
        {"rule draw classification", test_rule_draw_classification},
        {"repetition draw classification", test_repetition_draw_classification},
        {"stray move rejection", test_stray_move_is_rejected_without_moves_marker},
        {"SAN moves replay", test_san_moves_replay},
        {"PGN output and illegal PGN exit", test_pgn_output_and_illegal_pgn_exit},
        {"queenside castling underpromotion and EP pin",
         test_queenside_castling_underpromotion_and_ep_pin},
        {"CLI flags and invalid FEN rejection", test_cli_flags_and_invalid_fen_rejection},
        {"bare FEN and custom FEN PGN export", test_bare_fen_and_custom_fen_pgn_export},
    };
    return koi::test::run_tests(tests, argc, argv);
}
