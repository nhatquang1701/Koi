#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>

#include "koi/detail/cli_flag.hpp"
#include "koi/detail/path_utf8.hpp"
#include "koi/nnue.hpp"
#include "../../tests/support/nnue_synthetic.hpp"

#ifndef KOI_ENGINE_BUILD_VERSION
#define KOI_ENGINE_BUILD_VERSION "1.2.0"
#endif
#ifndef KOI_ENGINE_BUILD_COMMIT
#define KOI_ENGINE_BUILD_COMMIT "unknown"
#endif

namespace {

constexpr std::string_view kUsage =
    "usage: koi-nnue-fixture --arch v4|v5|v9|v10|v11|v12|v13|v14 --output <path>\n";
constexpr std::uint32_t kV5HiddenUnits = 1'536;
constexpr std::uint32_t kV5L1Units = 32;

struct FixtureArchSpec {
    std::string_view name;
    koi::NnueNetwork (*build)();
};

enum class CommandAction : std::uint8_t {
    run,
    help,
    version,
};

struct Arguments {
    CommandAction action = CommandAction::run;
    const FixtureArchSpec* arch = nullptr;
    std::filesystem::path output;
};

koi::NnueNetwork large_v5_fixture() {
    koi::NnueNetwork network = koi::test::synthetic_network_v5();
    // Keep the seed weights while value-initializing the added dimensions.
    // A large v5 network shape keeps the v5 fixture exercising its stress path.
    network.manifest.layer_sizes[1] = kV5HiddenUnits;
    network.manifest.layer_sizes[3] = kV5L1Units;

    const std::size_t input_units = network.manifest.layer_sizes[0];
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    const std::size_t output_buckets = network.manifest.layer_sizes[2];
    const std::size_t l1_units = network.manifest.layer_sizes[3];
    network.feature_weights.resize(input_units * hidden_units);
    network.hidden_bias.resize(hidden_units);
    network.l1_weights.resize(l1_units * hidden_units);
    network.l1_bias.resize(l1_units);
    network.bottleneck_weights.resize(output_buckets * l1_units);
    return network;
}

constexpr std::array<FixtureArchSpec, 8> kFixtureArches{{
    {"v4", []() { return koi::test::synthetic_network_v4(); }},
    {"v5", &large_v5_fixture},
    {"v9", []() { return koi::test::synthetic_network_v9(); }},
    {"v10", []() { return koi::test::synthetic_network_v10(); }},
    {"v11", []() { return koi::test::synthetic_network_v11(); }},
    {"v12", []() { return koi::test::synthetic_network_v12(); }},
    {"v13", []() { return koi::test::synthetic_network_v13(); }},
    {"v14", []() { return koi::test::synthetic_network_v14(); }},
}};

constexpr const FixtureArchSpec* find_fixture_arch(std::string_view name) noexcept {
    const auto it = std::ranges::find(kFixtureArches, name, &FixtureArchSpec::name);
    return it != kFixtureArches.end() ? &*it : nullptr;
}

static_assert(find_fixture_arch("v4") != nullptr);
static_assert(find_fixture_arch("v14") != nullptr);
static_assert(find_fixture_arch("v6") == nullptr);

enum class FlagMatch : std::uint8_t {
    unmatched,
    parsed,
    failed,
};

FlagMatch consume_unique_value_flag(std::string_view argument, int& index, int argc, char** argv,
                                    std::string_view flag, std::optional<std::string_view>& target,
                                    std::string& error) {
    std::string_view value;
    const auto status = koi::detail::consume_value_flag(argument, index, argc, argv, flag, value);
    if (status == koi::detail::ValueFlagStatus::not_matched) {
        return FlagMatch::unmatched;
    }
    if (status == koi::detail::ValueFlagStatus::missing_value) {
        error = "missing value for " + std::string(flag);
        return FlagMatch::failed;
    }
    if (target.has_value()) {
        error = "duplicate argument " + std::string(flag);
        return FlagMatch::failed;
    }
    target = value;
    return FlagMatch::parsed;
}

std::optional<Arguments> parse_arguments(int argc, char** argv, std::string& error) {
    std::optional<std::string_view> arch_name;
    std::optional<std::string_view> output_text;
    for (int index = 1; index < argc; ++index) {
        if (argv[index] == nullptr) {
            continue;
        }
        const std::string_view argument(argv[index]);
        if (argument == "-h" || argument == "--help") {
            return Arguments{CommandAction::help, nullptr, {}};
        }
        if (argument == "-v" || argument == "--version") {
            return Arguments{CommandAction::version, nullptr, {}};
        }
        const FlagMatch arch_match =
            consume_unique_value_flag(argument, index, argc, argv, "--arch", arch_name, error);
        if (arch_match == FlagMatch::failed) {
            return std::nullopt;
        }
        if (arch_match == FlagMatch::parsed) {
            continue;
        }
        const FlagMatch output_match =
            consume_unique_value_flag(argument, index, argc, argv, "--output", output_text, error);
        if (output_match == FlagMatch::failed) {
            return std::nullopt;
        }
        if (output_match == FlagMatch::parsed) {
            continue;
        }
        error = "unknown argument " + std::string(argument);
        return std::nullopt;
    }

    if (!arch_name.has_value() || !output_text.has_value() || output_text->empty()) {
        error = "--arch and --output are required";
        return std::nullopt;
    }
    const FixtureArchSpec* arch = find_fixture_arch(*arch_name);
    if (arch == nullptr) {
        error = "unsupported architecture '" + std::string(*arch_name) +
                "' (expected v4, v5, v9, v10, v11, v12, v13, or v14)";
        return std::nullopt;
    }
    return Arguments{CommandAction::run, arch, koi::detail::path_from_utf8(*output_text)};
}

} // namespace

int main(int argc, char** argv) {
    std::string parse_error;
    const auto arguments = parse_arguments(argc, argv, parse_error);
    if (!arguments.has_value()) {
        std::cerr << "koi-nnue-fixture: " << parse_error << '\n' << kUsage;
        return 2;
    }
    if (arguments->action == CommandAction::help) {
        std::cout << kUsage;
        return 0;
    }
    if (arguments->action == CommandAction::version) {
        std::cout << "koi-nnue-fixture " << KOI_ENGINE_BUILD_VERSION << " ("
                  << KOI_ENGINE_BUILD_COMMIT << ")\n";
        return 0;
    }

    std::error_code status_error;
    if (std::filesystem::is_directory(arguments->output, status_error) && !status_error) {
        std::cerr << "koi-nnue-fixture: --output path is a directory: "
                  << koi::detail::path_to_utf8(arguments->output) << '\n';
        return 2;
    }

    const koi::NnueNetwork network = arguments->arch->build();
    const auto encoded = koi::NnueLoader::serialize(network);
    if (!encoded.has_value()) {
        std::cerr << "unable to serialize NNUE fixture: " << encoded.error().message << '\n';
        return 1;
    }

    const std::filesystem::path parent = arguments->output.parent_path();
    if (!parent.empty()) {
        std::error_code dir_error;
        std::filesystem::create_directories(parent, dir_error);
        if (dir_error) {
            std::cerr << "unable to open NNUE fixture output: "
                      << koi::detail::path_to_utf8(arguments->output) << '\n';
            return 1;
        }
    }

    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    std::filesystem::path temp_path = arguments->output;
    temp_path += ".tmp.";
    temp_path += std::to_string(stamp);

    {
        std::ofstream output(temp_path, std::ios::binary | std::ios::trunc);
        if (!output) {
            std::cerr << "unable to open NNUE fixture output: "
                      << koi::detail::path_to_utf8(arguments->output) << '\n';
            return 1;
        }
        output.write(reinterpret_cast<const char*>(encoded->data()),
                     static_cast<std::streamsize>(encoded->size()));
        output.close();
        if (!output) {
            std::error_code cleanup_ec;
            std::filesystem::remove(temp_path, cleanup_ec);
            std::cerr << "unable to write NNUE fixture output: "
                      << koi::detail::path_to_utf8(arguments->output) << '\n';
            return 1;
        }
    }
    std::error_code rename_error;
    std::filesystem::rename(temp_path, arguments->output, rename_error);
    if (rename_error) {
        std::error_code cleanup_ec;
        std::filesystem::remove(temp_path, cleanup_ec);
        std::cerr << "unable to write NNUE fixture output: "
                  << koi::detail::path_to_utf8(arguments->output) << '\n';
        return 1;
    }
    return 0;
}
