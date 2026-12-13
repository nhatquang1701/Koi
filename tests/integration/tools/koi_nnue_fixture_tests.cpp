#include <array>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "koi/detail/path_utf8.hpp"
#include "koi/nnue.hpp"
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
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

std::filesystem::path fixture_path;

int run_fixture_args(std::span<const std::string_view> args) {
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
    const auto to_wide = [](std::string_view utf8) {
        return koi::detail::path_from_utf8(utf8).wstring();
    };
    std::wstring command = quote_argument(fixture_path.wstring());
    for (const std::string_view arg : args) {
        command += L' ';
        command += quote_argument(to_wide(arg));
    }

    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    if (!CreateProcessW(fixture_path.c_str(), command.data(), nullptr, nullptr, TRUE,
                        CREATE_NO_WINDOW, nullptr, nullptr, &startup, &process)) {
        return static_cast<int>(GetLastError());
    }
    WaitForSingleObject(process.hProcess, INFINITE);
    DWORD exit_code = 1;
    GetExitCodeProcess(process.hProcess, &exit_code);
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    return static_cast<int>(exit_code);
#else
    std::vector<std::string> owned;
    owned.reserve(args.size() + 1U);
    owned.push_back(fixture_path.string());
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
        return errno != 0 ? errno : 1;
    }
    if (pid == 0) {
        ::execv(owned[0].c_str(), argv.data());
        ::_exit(127);
    }
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            return errno != 0 ? errno : 1;
        }
    }
    if (WIFEXITED(status)) {
        return WEXITSTATUS(status);
    }
    if (WIFSIGNALED(status)) {
        return 128 + WTERMSIG(status);
    }
    return 1;
#endif
}

int run_fixture(std::string_view arch, const std::filesystem::path* output = nullptr) {
    if (output == nullptr) {
        const std::array<std::string_view, 2> args{"--arch", arch};
        return run_fixture_args(args);
    }
    const std::string output_utf8 = koi::detail::path_to_utf8(*output);
    const std::array<std::string_view, 4> args{"--arch", arch, "--output", output_utf8};
    return run_fixture_args(args);
}

std::vector<std::uint8_t> read_bytes(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("fixture generator did not create " +
                                 koi::detail::path_to_utf8(path));
    }
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

void test_architectures_generate_deterministic_loadable_distinct_containers() {
    struct ArchExpectation {
        std::string_view name;
        std::uint32_t version;
        std::string_view feature_set;
        std::uint32_t expected_inputs;
        bool expect_l1_only;
        bool expect_dual_l2;
        std::size_t expected_psqt_size;
    };
    constexpr std::array<ArchExpectation, 8> kExpectations{{
        {"v4", 4, "", 0, false, false, 0},
        {"v5", 5, "", 0, false, false, 0},
        {"v9", 9, "halfka-hm-v2", 0, false, false, 0},
        {"v10", 10, "halfka-hm-v2", 0, true, false, 0},
        {"v11", 11, "halfka-hm-v2", 0, false, true, 0},
        {"v12", 12, "halfka-hm-v2", 0, false, true, 0},
        {"v13", 13, "halfka-hm-v2", 0, false, true, 7680U * 8U},
        {"v14", 14, "halfka-hm32-v1", 24576U, false, true, 0},
    }};

    koi::test::TempDirectory scratch;
    std::vector<std::vector<std::uint8_t>> generated_bytes;
    generated_bytes.reserve(kExpectations.size());

    for (const ArchExpectation& spec : kExpectations) {
        const auto first_path = scratch.file(std::string(spec.name) + "-first.nnue");
        const auto second_path = scratch.file(std::string(spec.name) + "-second.nnue");
        koi::test::require(run_fixture(spec.name, &first_path) == 0,
                           std::string(spec.name) + " fixture generation should succeed");
        koi::test::require(run_fixture(spec.name, &second_path) == 0,
                           "repeated " + std::string(spec.name) +
                               " fixture generation should succeed");

        const auto first_bytes = read_bytes(first_path);
        const auto second_bytes = read_bytes(second_path);
        koi::test::require(!first_bytes.empty() && first_bytes == second_bytes,
                           "repeated " + std::string(spec.name) +
                               " generation must produce identical bytes");

        const auto loaded = koi::NnueLoader::load_file(first_path);
        koi::test::require(loaded.has_value() && loaded->manifest.version == spec.version,
                           "generated " + std::string(spec.name) +
                               " fixture must load with expected NNUE version");
        if (spec.version == 5) {
            koi::test::require(loaded->manifest.layer_sizes[1] == 1536 &&
                                   loaded->manifest.layer_sizes[3] == 32,
                               "generated v5 fixture must use hidden 1536 and L1 32");
        }
        if (!spec.feature_set.empty()) {
            koi::test::require(loaded->manifest.feature_set == spec.feature_set,
                               "generated " + std::string(spec.name) +
                                   " fixture must carry expected feature set");
        }
        if (spec.expected_inputs != 0) {
            koi::test::require(loaded->manifest.layer_sizes[0] == spec.expected_inputs,
                               "generated " + std::string(spec.name) +
                                   " fixture must carry expected input dimension");
        }
        if (spec.expect_l1_only) {
            koi::test::require(loaded->manifest.layer_sizes[3] > 0,
                               "generated " + std::string(spec.name) +
                                   " fixture must carry non-zero residual L1 width");
        }
        if (spec.expect_dual_l2) {
            koi::test::require((loaded->manifest.layer_sizes[3] & 0xFFFFU) > 0 &&
                                   ((loaded->manifest.layer_sizes[3] >> 16U) & 0xFFFFU) > 0,
                               "generated " + std::string(spec.name) +
                                   " fixture must carry packed dual L1/L2 widths");
        }
        koi::test::require(loaded->psqt_weights.size() == spec.expected_psqt_size,
                           "generated " + std::string(spec.name) +
                               " fixture must carry expected PSQT weight count");
        generated_bytes.push_back(first_bytes);
    }

    for (std::size_t left = 0; left < generated_bytes.size(); ++left) {
        for (std::size_t right = left + 1U; right < generated_bytes.size(); ++right) {
            koi::test::require(
                generated_bytes[left] != generated_bytes[right],
                "every supported NNUE fixture architecture must produce a distinct container");
        }
    }
}

void test_invalid_architecture_and_missing_arguments_are_rejected() {
    koi::test::TempDirectory scratch;
    const auto invalid_output = scratch.file("invalid.nnue");
    koi::test::require(run_fixture("v6", &invalid_output) != 0,
                       "an unsupported architecture must return a nonzero status");
    koi::test::require(!std::filesystem::exists(invalid_output),
                       "an unsupported architecture must not create an output file");
    koi::test::require(run_fixture("v4") != 0,
                       "missing required output argument must return a nonzero status");
}

void test_help_version_equals_flags_and_duplicate_rejection() {
    koi::test::TempDirectory scratch;
    for (const std::string_view flag : {"-h", "--help", "-v", "--version"}) {
        const std::array<std::string_view, 1> args{flag};
        koi::test::require(run_fixture_args(args) == 0,
                           std::string("flag ") + std::string(flag) + " must exit 0");
    }

    const auto equals_output = scratch.file("equals-v9.nnue");
    const std::string output_flag = "--output=" + koi::detail::path_to_utf8(equals_output);
    {
        const std::array<std::string_view, 2> args{"--arch=v9", output_flag};
        koi::test::require(run_fixture_args(args) == 0,
                           "--arch=VALUE --output=VALUE form must succeed");
        const auto loaded = koi::NnueLoader::load_file(equals_output);
        koi::test::require(loaded.has_value() && loaded->manifest.version == 9,
                           "--arch=v9 output must load cleanly as NNUE v9");
    }

    const auto dup_output = scratch.file("dup.nnue");
    const std::string dup_utf8 = koi::detail::path_to_utf8(dup_output);
    {
        const std::array<std::string_view, 6> dup_arch{
            "--arch", "v4", "--arch", "v9", "--output", dup_utf8};
        koi::test::require(run_fixture_args(dup_arch) == 2,
                           "duplicate --arch must exit with usage status 2");
        const std::array<std::string_view, 6> dup_out{
            "--arch", "v4", "--output", dup_utf8, "--output", dup_utf8};
        koi::test::require(run_fixture_args(dup_out) == 2,
                           "duplicate --output must exit with usage status 2");
        const std::array<std::string_view, 2> missing_arch{"--output", dup_utf8};
        koi::test::require(run_fixture_args(missing_arch) == 2,
                           "missing --arch must exit with usage status 2");
        const std::array<std::string_view, 2> empty_output{"--arch=v4", "--output="};
        koi::test::require(run_fixture_args(empty_output) == 2,
                           "empty --output= must exit with usage status 2");
        const std::string dup_output_flag = "--output=" + dup_utf8;
        const std::array<std::string_view, 3> unknown_flag{
            "--arch=v4", dup_output_flag, "--bogus"};
        koi::test::require(run_fixture_args(unknown_flag) == 2,
                           "unknown CLI flag must exit with usage status 2");
        koi::test::require(!std::filesystem::exists(dup_output),
                           "rejected invocations must not create output files");
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || argv[1] == nullptr) {
        return 2;
    }
    fixture_path = koi::detail::path_from_utf8(argv[1]);
    const std::vector<koi::test::TestCase> tests{
        {"deterministic loadable architecture fixtures",
         test_architectures_generate_deterministic_loadable_distinct_containers},
        {"invalid fixture arguments", test_invalid_architecture_and_missing_arguments_are_rejected},
        {"help, version, equals flags, and duplicate rejection",
         test_help_version_equals_flags_and_duplicate_rejection},
    };
    return koi::test::run_tests(tests, argc, argv);
}
