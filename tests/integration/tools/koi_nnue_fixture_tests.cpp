#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "koi/nnue.hpp"
#include "koi_test_support.hpp"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <cerrno>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

std::filesystem::path fixture_path;

int run_fixture(std::string_view arch, const std::filesystem::path* output = nullptr) {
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
    std::wstring command = quote_argument(fixture_path.wstring());
    command += L" --arch " + quote_argument(std::wstring(arch.begin(), arch.end()));
    if (output != nullptr) {
        command += L" --output " + quote_argument(output->wstring());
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
    std::string executable = fixture_path.string();
    std::string arch_flag = "--arch";
    std::string arch_value(arch);
    std::string output_flag = "--output";
    std::string output_value = output != nullptr ? output->string() : std::string{};
    std::vector<char*> argv{executable.data(), arch_flag.data(), arch_value.data()};
    if (output != nullptr) {
        argv.push_back(output_flag.data());
        argv.push_back(output_value.data());
    }
    argv.push_back(nullptr);

    const pid_t pid = ::fork();
    if (pid < 0) {
        return errno != 0 ? errno : 1;
    }
    if (pid == 0) {
        ::execv(executable.c_str(), argv.data());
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

std::vector<std::uint8_t> read_bytes(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("fixture generator did not create " + path.string());
    }
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

void test_architectures_generate_deterministic_loadable_distinct_containers() {
    koi::test::TempDirectory scratch;
    const auto v4_first = scratch.file("v4-first.nnue");
    const auto v4_second = scratch.file("v4-second.nnue");
    const auto v5 = scratch.file("v5.nnue");
    const auto v5_second = scratch.file("v5-second.nnue");
    const auto v9 = scratch.file("v9.nnue");
    const auto v9_second = scratch.file("v9-second.nnue");
    const auto v10 = scratch.file("v10.nnue");
    const auto v10_second = scratch.file("v10-second.nnue");
    const auto v11 = scratch.file("v11.nnue");
    const auto v11_second = scratch.file("v11-second.nnue");
    const auto v12 = scratch.file("v12.nnue");
    const auto v12_second = scratch.file("v12-second.nnue");
    const auto v13 = scratch.file("v13.nnue");
    const auto v13_second = scratch.file("v13-second.nnue");
    const auto v14 = scratch.file("v14.nnue");
    const auto v14_second = scratch.file("v14-second.nnue");

    koi::test::require(run_fixture("v4", &v4_first) == 0,
                       "v4 fixture generation should succeed");
    koi::test::require(run_fixture("v4", &v4_second) == 0,
                       "repeated v4 fixture generation should succeed");
    koi::test::require(run_fixture("v5", &v5) == 0,
                       "v5 fixture generation should succeed");
    koi::test::require(run_fixture("v5", &v5_second) == 0,
                       "repeated v5 fixture generation should succeed");
    koi::test::require(run_fixture("v9", &v9) == 0,
                       "v9 fixture generation should succeed");
    koi::test::require(run_fixture("v9", &v9_second) == 0,
                       "repeated v9 fixture generation should succeed");
    koi::test::require(run_fixture("v10", &v10) == 0,
                       "v10 fixture generation should succeed");
    koi::test::require(run_fixture("v10", &v10_second) == 0,
                       "repeated v10 fixture generation should succeed");
    koi::test::require(run_fixture("v11", &v11) == 0,
                       "v11 fixture generation should succeed");
    koi::test::require(run_fixture("v11", &v11_second) == 0,
                       "repeated v11 fixture generation should succeed");
    koi::test::require(run_fixture("v12", &v12) == 0,
                       "v12 fixture generation should succeed");
    koi::test::require(run_fixture("v12", &v12_second) == 0,
                       "repeated v12 fixture generation should succeed");
    koi::test::require(run_fixture("v13", &v13) == 0,
                       "v13 fixture generation should succeed");
    koi::test::require(run_fixture("v13", &v13_second) == 0,
                       "repeated v13 fixture generation should succeed");
    koi::test::require(run_fixture("v14", &v14) == 0,
                       "v14 fixture generation should succeed");
    koi::test::require(run_fixture("v14", &v14_second) == 0,
                       "repeated v14 fixture generation should succeed");

    const auto v4_first_bytes = read_bytes(v4_first);
    const auto v4_second_bytes = read_bytes(v4_second);
    const auto v5_bytes = read_bytes(v5);
    const auto v5_second_bytes = read_bytes(v5_second);
    const auto v9_bytes = read_bytes(v9);
    const auto v9_second_bytes = read_bytes(v9_second);
    const auto v10_bytes = read_bytes(v10);
    const auto v10_second_bytes = read_bytes(v10_second);
    const auto v11_bytes = read_bytes(v11);
    const auto v11_second_bytes = read_bytes(v11_second);
    const auto v12_bytes = read_bytes(v12);
    const auto v12_second_bytes = read_bytes(v12_second);
    const auto v13_bytes = read_bytes(v13);
    const auto v13_second_bytes = read_bytes(v13_second);
    const auto v14_bytes = read_bytes(v14);
    const auto v14_second_bytes = read_bytes(v14_second);
    koi::test::require(!v4_first_bytes.empty() && v4_first_bytes == v4_second_bytes,
                       "repeated v4 generation must produce identical bytes");
    koi::test::require(!v5_bytes.empty(), "v5 generation must produce bytes");
    koi::test::require(v5_bytes == v5_second_bytes,
                       "repeated v5 generation must produce identical bytes");
    koi::test::require(!v9_bytes.empty() && v9_bytes == v9_second_bytes,
                       "repeated v9 generation must produce identical bytes");
    koi::test::require(!v10_bytes.empty() && v10_bytes == v10_second_bytes,
                       "repeated v10 generation must produce identical bytes");
    koi::test::require(!v11_bytes.empty() && v11_bytes == v11_second_bytes,
                       "repeated v11 generation must produce identical bytes");
    koi::test::require(!v12_bytes.empty() && v12_bytes == v12_second_bytes,
                       "repeated v12 generation must produce identical bytes");
    koi::test::require(!v13_bytes.empty() && v13_bytes == v13_second_bytes,
                       "repeated v13 generation must produce identical bytes");
    koi::test::require(!v14_bytes.empty() && v14_bytes == v14_second_bytes,
                       "repeated v14 generation must produce identical bytes");
    koi::test::require(v4_first_bytes != v5_bytes && v4_first_bytes != v9_bytes &&
                           v5_bytes != v9_bytes && v9_bytes != v10_bytes &&
                           v10_bytes != v11_bytes && v11_bytes != v12_bytes &&
                           v12_bytes != v13_bytes && v11_bytes != v13_bytes &&
                           v11_bytes != v14_bytes && v13_bytes != v14_bytes,
                       "v4, v5, v9, v10, v11, v12, v13, and v14 fixture containers must have distinct identities");

    const auto loaded_v4 = koi::NnueLoader::load_file(v4_first);
    const auto loaded_v5 = koi::NnueLoader::load_file(v5);
    const auto loaded_v9 = koi::NnueLoader::load_file(v9);
    const auto loaded_v10 = koi::NnueLoader::load_file(v10);
    const auto loaded_v11 = koi::NnueLoader::load_file(v11);
    const auto loaded_v12 = koi::NnueLoader::load_file(v12);
    const auto loaded_v13 = koi::NnueLoader::load_file(v13);
    const auto loaded_v14 = koi::NnueLoader::load_file(v14);
    koi::test::require(loaded_v4.has_value() && loaded_v4->manifest.version == 4,
                       "generated v4 fixture must be accepted as NNUE v4");
    koi::test::require(loaded_v5.has_value() && loaded_v5->manifest.version == 5,
                       "generated v5 fixture must be accepted as NNUE v5");
    koi::test::require(loaded_v5->manifest.layer_sizes[1] == 1536 &&
                           loaded_v5->manifest.layer_sizes[3] == 32,
                       "generated v5 fixture must use the large hidden 1536 and L1 32 dimensions");
    koi::test::require(loaded_v9.has_value() && loaded_v9->manifest.version == 9 &&
                           loaded_v9->manifest.feature_set == "halfka-hm-v2",
                       "generated v9 fixture must be accepted as NNUE v9 (halfka-hm-v2)");
    koi::test::require(loaded_v10.has_value() && loaded_v10->manifest.version == 10 &&
                           loaded_v10->manifest.feature_set == "halfka-hm-v2" &&
                           loaded_v10->manifest.layer_sizes[3] > 0,
                       "generated v10 fixture must be accepted as NNUE v10 (halfka-hm-v2 residual)");
    koi::test::require(loaded_v11.has_value() && loaded_v11->manifest.version == 11 &&
                           loaded_v11->manifest.feature_set == "halfka-hm-v2" &&
                           (loaded_v11->manifest.layer_sizes[3] & 0xFFFFU) > 0 &&
                           ((loaded_v11->manifest.layer_sizes[3] >> 16U) & 0xFFFFU) > 0,
                       "generated v11 fixture must be accepted as NNUE v11 (halfka-hm-v2 dual L2 residual)");
    koi::test::require(loaded_v12.has_value() && loaded_v12->manifest.version == 12 &&
                           loaded_v12->manifest.feature_set == "halfka-hm-v2" &&
                           (loaded_v12->manifest.layer_sizes[3] & 0xFFFFU) > 0 &&
                           ((loaded_v12->manifest.layer_sizes[3] >> 16U) & 0xFFFFU) > 0,
                       "generated v12 fixture must be accepted as NNUE v12 (halfka-hm-v2 pairwise dual L2 residual)");
    koi::test::require(loaded_v13.has_value() && loaded_v13->manifest.version == 13 &&
                           loaded_v13->manifest.feature_set == "halfka-hm-v2" &&
                           (loaded_v13->manifest.layer_sizes[3] & 0xFFFFU) > 0 &&
                           ((loaded_v13->manifest.layer_sizes[3] >> 16U) & 0xFFFFU) > 0 &&
                           loaded_v13->psqt_weights.size() == 7680U * 8U,
                       "generated v13 fixture must be accepted as NNUE v13 (halfka-hm-v2 PSQT + dual L2 residual)");
    koi::test::require(loaded_v14.has_value() && loaded_v14->manifest.version == 14 &&
                           loaded_v14->manifest.feature_set == "halfka-hm32-v1" &&
                           loaded_v14->manifest.layer_sizes[0] == 24576U &&
                           (loaded_v14->manifest.layer_sizes[3] & 0xFFFFU) > 0 &&
                           ((loaded_v14->manifest.layer_sizes[3] >> 16U) & 0xFFFFU) > 0 &&
                           loaded_v14->psqt_weights.empty(),
                       "generated v14 fixture must be accepted as NNUE v14 (halfka-hm32-v1 dual L2 residual)");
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

} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || argv[1] == nullptr) {
        return 2;
    }
    fixture_path = std::filesystem::path(argv[1]);
    const std::vector<koi::test::TestCase> tests{
        {"deterministic loadable architecture fixtures",
         test_architectures_generate_deterministic_loadable_distinct_containers},
        {"invalid fixture arguments", test_invalid_architecture_and_missing_arguments_are_rejected},
    };
    return koi::test::run_tests(tests, argc, argv);
}
