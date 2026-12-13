// Dump NNUE or HCE evaluations for a position corpus as CSV.
//
// Input rows are a 6-field `FEN`, the label-corpus format `FEN;cp;best_move`,
// a 4-field FEN, or a 4-field EPD line (`4-field-fen [ops...];`). Select NNUE
// with `--nnue NET` or the clean HCE with `--hce` (no network). The echoed
// `label_cp` is the corpus label in centipawns from the side to move (empty
// for bare FEN or EPD lines); the final column is the selected evaluator's
// static evaluation for the same perspective. The FEN field never contains a
// comma, so the output is plain CSV with the FEN first.

#include "koi/classical_evaluator.hpp"
#include "koi/detail/cli_flag.hpp"
#include "koi/detail/path_utf8.hpp"
#include "koi/detail/uci_support.hpp"
#include "koi/game_state.hpp"
#include "koi/nnue.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

#ifndef KOI_ENGINE_BUILD_VERSION
#define KOI_ENGINE_BUILD_VERSION "1.2.0"
#endif
#ifndef KOI_ENGINE_BUILD_COMMIT
#define KOI_ENGINE_BUILD_COMMIT "unknown"
#endif

namespace {

struct ParsedEvalInput {
    koi::GameState state;
    std::string fen;
    std::string label;
};

std::optional<ParsedEvalInput> parse_fen_or_epd_line(std::string_view line) {
    if (line.starts_with("\xEF\xBB\xBF")) {
        line.remove_prefix(3);
    }
    const std::size_t separator = line.find(';');
    const std::string_view raw_fen = koi::detail::trim_ascii(
        separator == std::string_view::npos ? line : line.substr(0, separator));
    std::string_view label;
    if (separator != std::string_view::npos) {
        const std::size_t start = separator + 1;
        const std::size_t end = line.find(';', start);
        label = std::string_view{line}.substr(
            start, end == std::string_view::npos ? std::string_view::npos : end - start);
    }
    if (!raw_fen.empty()) {
        if (const auto state = koi::GameState::from_fen(raw_fen); state.has_value()) {
            return ParsedEvalInput{*state, std::string(raw_fen), std::string(label)};
        }
    }

    const auto epd = koi::detail::parse_epd_prefix(line);
    if (!epd.has_value()) {
        return std::nullopt;
    }
    return ParsedEvalInput{epd->state, epd->state.fen(), {}};
}

bool consume_value_flag(const std::string_view argument, const std::string_view flag,
                        int& index, const int argc, char** argv, std::string& destination,
                        std::string& error) {
    std::string_view value;
    const auto status =
        koi::detail::consume_value_flag(argument, index, argc, argv, flag, value);
    if (status == koi::detail::ValueFlagStatus::not_matched) {
        return false;
    }
    if (status == koi::detail::ValueFlagStatus::missing_value) {
        error = "missing value for " + std::string(flag);
        return true;
    }
    destination = std::string(value);
    return true;
}

struct EvalFeaturesConfig {
    std::string input_path;
    std::string output_path;
    std::string nnue_path;
    std::optional<std::uint64_t> limit;
    bool use_hce = false;
    bool early_exit = false;
    int exit_code = 0;
};

[[nodiscard]] EvalFeaturesConfig parse_arguments(int argc, char** argv) {
    EvalFeaturesConfig config;
    std::string limit_text;
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument = argv[index];
        std::string parse_error;
        if (consume_value_flag(argument, "--input", index, argc, argv, config.input_path, parse_error) ||
            consume_value_flag(argument, "--output", index, argc, argv, config.output_path, parse_error) ||
            consume_value_flag(argument, "--nnue", index, argc, argv, config.nnue_path, parse_error)) {
            if (!parse_error.empty()) {
                std::cerr << "koi-eval-features: " << parse_error << '\n';
                config.early_exit = true;
                config.exit_code = 2;
                return config;
            }
        } else if (consume_value_flag(argument, "--limit", index, argc, argv, limit_text,
                                      parse_error)) {
            if (!parse_error.empty()) {
                std::cerr << "koi-eval-features: " << parse_error << '\n';
                config.early_exit = true;
                config.exit_code = 2;
                return config;
            }
            std::uint64_t parsed_limit = 0;
            if (!koi::detail::parse_uint64(limit_text, parsed_limit) || parsed_limit == 0) {
                std::cerr << "koi-eval-features: invalid --limit '" << limit_text
                          << "' (expected positive integer)\n";
                config.early_exit = true;
                config.exit_code = 2;
                return config;
            }
            config.limit = parsed_limit;
        } else if (argument == "--hce") {
            config.use_hce = true;
        } else if (argument == "-h" || argument == "--help") {
            std::cout << "usage: koi-eval-features (--nnue NET | --hce) [--input FILE] [--output FILE] [--limit N]\n"
                         "  reads FEN, EPD, or FEN;cp;... rows (stdin by default) and writes\n"
                         "  CSV rows fen,label_cp,<evaluator>_cp from the side-to-move perspective\n";
            config.early_exit = true;
            return config;
        } else if (argument == "-v" || argument == "--version") {
            std::cout << "koi-eval-features " << KOI_ENGINE_BUILD_VERSION << " (" << KOI_ENGINE_BUILD_COMMIT << ")\n";
            config.early_exit = true;
            return config;
        } else {
            std::cerr << "koi-eval-features: unknown argument " << argument << '\n';
            config.early_exit = true;
            config.exit_code = 2;
            return config;
        }
    }
    if (config.use_hce && !config.nnue_path.empty()) {
        std::cerr << "koi-eval-features: --hce and --nnue are mutually exclusive\n";
        config.early_exit = true;
        config.exit_code = 2;
        return config;
    }
    if (config.nnue_path.empty() && !config.use_hce) {
        std::cerr << "koi-eval-features: --nnue NET or --hce is required\n";
        config.early_exit = true;
        config.exit_code = 2;
        return config;
    }
    return config;
}

[[nodiscard]] std::optional<koi::EvaluatorSelection> load_evaluator(
    const EvalFeaturesConfig& config) {
    koi::EvaluatorSelection selection;
    if (config.use_hce) {
        selection.evaluator = std::make_shared<koi::ClassicalEvaluator>();
        return selection;
    }
    try {
        selection = koi::make_evaluator(koi::detail::path_from_utf8(config.nnue_path));
    } catch (const std::exception& error) {
        std::cerr << "koi-eval-features: cannot load network: " << error.what() << '\n';
        return std::nullopt;
    }
    if (selection.evaluator == nullptr) {
        std::cerr << "koi-eval-features: rejected network";
        if (selection.nnue_error.has_value()) {
            std::cerr << " (" << selection.nnue_error->message << ")";
        }
        std::cerr << '\n';
        return std::nullopt;
    }
    return selection;
}

int stream_evaluated_csv(const EvalFeaturesConfig& config, const koi::Evaluator& evaluator,
                         std::istream& input, std::ostream& output) {
    output << (config.use_hce ? "fen,label_cp,hce_cp\n" : "fen,label_cp,nnue_cp\n");
    const std::unique_ptr<koi::EvaluatorWorker> worker = evaluator.create_worker();
    std::string line;
    std::uint64_t emitted = 0;
    while ((!config.limit.has_value() || emitted < *config.limit) && std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (emitted == 0 && line.starts_with("\xEF\xBB\xBF")) {
            line.erase(0, 3);
        }
        const std::string_view trimmed = koi::detail::trim_ascii(line);
        if (trimmed.empty() || trimmed.front() == '#') {
            continue;
        }
        auto parsed = parse_fen_or_epd_line(line);
        if (!parsed.has_value()) {
            const std::size_t separator = line.find(';');
            const std::string_view raw_fen = koi::detail::trim_ascii(
                separator == std::string::npos ? std::string_view{line}
                                               : std::string_view{line}.substr(0, separator));
            if (!raw_fen.empty()) {
                std::cerr << "koi-eval-features: skipped unparsable FEN " << raw_fen << '\n';
            }
            continue;
        }
        parsed->state.detach_mirror();
        const int score = worker
            ? worker->evaluate(parsed->state, parsed->state.side_to_move())
            : evaluator.evaluate(parsed->state, parsed->state.side_to_move());
        output << parsed->fen << ',' << parsed->label << ',' << score << '\n';
        ++emitted;
    }
    output.flush();
    if (!output) {
        std::cerr << "koi-eval-features: failed writing CSV output\n";
        return 1;
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    const EvalFeaturesConfig config = parse_arguments(argc, argv);
    if (config.early_exit) {
        return config.exit_code;
    }

    std::filesystem::path input_fs;
    std::ifstream file_input;
    if (!config.input_path.empty()) {
        input_fs = koi::detail::path_from_utf8(config.input_path);
        std::error_code status_error;
        if (std::filesystem::is_directory(input_fs, status_error) && !status_error) {
            std::cerr << "koi-eval-features: --input path is a directory: " << config.input_path
                      << '\n';
            return 2;
        }
        file_input.open(input_fs, std::ios::binary);
        if (!file_input) {
            std::cerr << "koi-eval-features: cannot open " << config.input_path << '\n';
            return 2;
        }
    }

    std::filesystem::path output_fs;
    if (!config.output_path.empty()) {
        output_fs = koi::detail::path_from_utf8(config.output_path);
        std::error_code status_error;
        if (std::filesystem::is_directory(output_fs, status_error) && !status_error) {
            std::cerr << "koi-eval-features: --output path is a directory: " << config.output_path
                      << '\n';
            return 2;
        }
        status_error.clear();
        if (!config.input_path.empty() &&
            std::filesystem::equivalent(input_fs, output_fs, status_error) && !status_error) {
            std::cerr << "koi-eval-features: --input and --output must refer to different files\n";
            return 2;
        }
        status_error.clear();
        if (!config.nnue_path.empty() &&
            std::filesystem::equivalent(koi::detail::path_from_utf8(config.nnue_path), output_fs,
                                        status_error) && !status_error) {
            std::cerr << "koi-eval-features: --output must not overwrite --nnue in place\n";
            return 2;
        }
    }

    const std::optional<koi::EvaluatorSelection> selection = load_evaluator(config);
    if (!selection.has_value()) {
        return 2;
    }

    std::istream& input = config.input_path.empty() ? std::cin : file_input;
    if (config.output_path.empty()) {
        return stream_evaluated_csv(config, *selection->evaluator, input, std::cout);
    }

    const std::filesystem::path parent = output_fs.parent_path();
    if (!parent.empty()) {
        std::error_code dir_error;
        std::filesystem::create_directories(parent, dir_error);
        if (dir_error) {
            std::cerr << "koi-eval-features: cannot write " << config.output_path << '\n';
            return 2;
        }
    }
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    std::filesystem::path temp_path = output_fs;
    temp_path += ".tmp.";
    temp_path += std::to_string(stamp);

    int status = 0;
    {
        std::ofstream file_output(temp_path, std::ios::binary | std::ios::trunc);
        if (!file_output) {
            std::cerr << "koi-eval-features: cannot write " << config.output_path << '\n';
            return 2;
        }
        status = stream_evaluated_csv(config, *selection->evaluator, input, file_output);
        file_output.close();
        if (status != 0 || !file_output) {
            std::error_code cleanup_error;
            std::filesystem::remove(temp_path, cleanup_error);
            if (status == 0) {
                std::cerr << "koi-eval-features: failed writing CSV output\n";
                status = 1;
            }
            return status;
        }
    }
    std::error_code rename_error;
    std::filesystem::rename(temp_path, output_fs, rename_error);
    if (rename_error) {
        std::error_code cleanup_error;
        std::filesystem::remove(temp_path, cleanup_error);
        std::cerr << "koi-eval-features: cannot write " << config.output_path << '\n';
        return 1;
    }
    return 0;
}
