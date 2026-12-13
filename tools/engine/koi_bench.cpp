#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "koi_bench_report.hpp"

#include "koi/classical_evaluator.hpp"
#include "koi/detail/cli_flag.hpp"
#include "koi/detail/path_utf8.hpp"
#include "koi/detail/uci_support.hpp"
#include "koi/game_state.hpp"
#include "koi/nnue.hpp"
#include "koi/search_service.hpp"
#include "koi/strength_suite.hpp"

#ifndef KOI_ENGINE_BUILD_VERSION
#define KOI_ENGINE_BUILD_VERSION "1.2.0"
#endif
#ifndef KOI_ENGINE_BUILD_COMMIT
#define KOI_ENGINE_BUILD_COMMIT "unknown"
#endif

namespace {

using koi::bench_tool::BenchmarkConfig;
using koi::bench_tool::BenchmarkRun;
using koi::bench_tool::BenchPosition;
using koi::bench_tool::DepthSample;
using koi::bench_tool::PositionProfile;
using koi::bench_tool::compute_nps;
using koi::bench_tool::median_run;
using koi::bench_tool::median_sample;
using koi::bench_tool::suite_name;
using koi::bench_tool::write_requested_reports;

bool accepts_move(const BenchPosition& benchmark, const koi::Move& move) {
    std::array<char, 5> buf{};
    const std::string_view uci = move.format_uci(buf);
    return std::ranges::contains(benchmark.accepted_moves, uci);
}

bool avoids_move(const BenchPosition& benchmark, const koi::Move& move) {
    std::array<char, 5> buf{};
    const std::string_view uci = move.format_uci(buf);
    return std::ranges::contains(benchmark.avoid_moves, uci);
}

bool parse_depth_sweep(std::string_view value, std::uint8_t& from, std::uint8_t& to) {
    const std::size_t separator = value.find("..");
    if (separator == std::string_view::npos || separator == 0 ||
        separator + 2 >= value.size()) {
        return false;
    }
    std::uint64_t low = 0;
    std::uint64_t high = 0;
    if (!koi::detail::parse_uint64(value.substr(0, separator), low) ||
        !koi::detail::parse_uint64(value.substr(separator + 2), high)) {
        return false;
    }
    if (low < 1 || high > 255 || low > high) {
        return false;
    }
    from = static_cast<std::uint8_t>(low);
    to = static_cast<std::uint8_t>(high);
    return true;
}

bool match_value_flag(const std::string_view argument, const std::string_view flag,
                      int& index, const int argc, char** argv,
                      std::string_view& value, bool& bad_value) {
    const auto status =
        koi::detail::consume_value_flag(argument, index, argc, argv, flag, value);
    if (status == koi::detail::ValueFlagStatus::not_matched) {
        return false;
    }
    if (status == koi::detail::ValueFlagStatus::missing_value) {
        bad_value = true;
    }
    return true;
}

enum class FlagParseStatus : std::uint8_t {
    unmatched,
    applied,
    invalid,
};

bool parse_bounded_uint64(const std::string_view text, const bool bad_flag_value,
                          const std::uint64_t min_value, const std::uint64_t max_value,
                          std::uint64_t& parsed) {
    return !bad_flag_value && koi::detail::parse_uint64(text, parsed) &&
        parsed >= min_value && parsed <= max_value;
}

FlagParseStatus apply_path_flag(const std::string_view argument, int& index,
                                const int argc, char** argv, BenchmarkConfig& config) {
    struct PathFlagSpec {
        std::string_view flag;
        std::optional<std::string> BenchmarkConfig::* target;
    };
    static constexpr std::array<PathFlagSpec, 6> kPathFlags{{
        {"--profile-json", &BenchmarkConfig::profile_json_path},
        {"--iteration-profile-json", &BenchmarkConfig::iteration_profile_json_path},
        // Speed artifact for tools/build/speed_gate.ps1 (schema: koi-bench-speed-v1).
        {"--report", &BenchmarkConfig::report_json_path},
        // External position list (FEN, EPD with bm/id, or move list).
        {"--fen-file", &BenchmarkConfig::fen_file_path},
        {"--epd", &BenchmarkConfig::fen_file_path},
        // Default production mode requires `--nnue <path>` (or `--hce`).
        {"--nnue", &BenchmarkConfig::nnue_path},
    }};
    std::string_view flag_value;
    bool bad_flag_value = false;
    for (const PathFlagSpec& spec : kPathFlags) {
        if (match_value_flag(argument, spec.flag, index, argc, argv, flag_value, bad_flag_value)) {
            if (bad_flag_value) {
                return FlagParseStatus::invalid;
            }
            config.*(spec.target) = std::string(flag_value);
            return FlagParseStatus::applied;
        }
    }
    return FlagParseStatus::unmatched;
}

FlagParseStatus apply_numeric_flag(const std::string_view argument, int& index,
                                   const int argc, char** argv, BenchmarkConfig& config) {
    std::string_view flag_value;
    bool bad_flag_value = false;
    std::uint64_t value = 0;

    if (match_value_flag(argument, "--depth", index, argc, argv, flag_value, bad_flag_value)) {
        if (!parse_bounded_uint64(flag_value, bad_flag_value, 1, 255, value)) {
            return FlagParseStatus::invalid;
        }
        config.fixed_depth = static_cast<std::uint8_t>(value);
        return FlagParseStatus::applied;
    }
    if (match_value_flag(argument, "--depth-sweep", index, argc, argv, flag_value, bad_flag_value)) {
        std::uint8_t from = 0;
        std::uint8_t to = 0;
        if (bad_flag_value || !parse_depth_sweep(flag_value, from, to)) {
            return FlagParseStatus::invalid;
        }
        config.depth_sweep = std::pair<std::uint8_t, std::uint8_t>{from, to};
        return FlagParseStatus::applied;
    }
    if (match_value_flag(argument, "--nodes", index, argc, argv, flag_value, bad_flag_value)) {
        if (!parse_bounded_uint64(flag_value, bad_flag_value, 1,
                                  std::numeric_limits<std::uint64_t>::max(), value)) {
            return FlagParseStatus::invalid;
        }
        config.node_limit = value;
        return FlagParseStatus::applied;
    }
    if (match_value_flag(argument, "--warmup", index, argc, argv, flag_value, bad_flag_value)) {
        if (!parse_bounded_uint64(flag_value, bad_flag_value, 0,
                                  std::numeric_limits<std::uint64_t>::max(), value)) {
            return FlagParseStatus::invalid;
        }
        config.warmup = static_cast<std::size_t>(value);
        return FlagParseStatus::applied;
    }
    if (match_value_flag(argument, "--repeat", index, argc, argv, flag_value, bad_flag_value)) {
        if (!parse_bounded_uint64(flag_value, bad_flag_value, 1,
                                  std::numeric_limits<std::uint64_t>::max(), value)) {
            return FlagParseStatus::invalid;
        }
        config.repeat = static_cast<std::size_t>(value);
        return FlagParseStatus::applied;
    }
    if (match_value_flag(argument, "--limit", index, argc, argv, flag_value, bad_flag_value)) {
        if (!parse_bounded_uint64(flag_value, bad_flag_value, 1,
                                  std::numeric_limits<std::size_t>::max(), value)) {
            return FlagParseStatus::invalid;
        }
        config.position_limit = static_cast<std::size_t>(value);
        return FlagParseStatus::applied;
    }
    if (match_value_flag(argument, "--hash", index, argc, argv, flag_value, bad_flag_value)) {
        if (!parse_bounded_uint64(flag_value, bad_flag_value, 1, 4'096, value)) {
            return FlagParseStatus::invalid;
        }
        config.hash_mb = static_cast<std::size_t>(value);
        return FlagParseStatus::applied;
    }
    if (match_value_flag(argument, "--threads", index, argc, argv, flag_value, bad_flag_value)) {
        if (!parse_bounded_uint64(flag_value, bad_flag_value, 1,
                                  std::numeric_limits<std::uint64_t>::max(), value)) {
            return FlagParseStatus::invalid;
        }
        config.threads = std::min<std::size_t>(static_cast<std::size_t>(value),
                                               koi::maximum_search_threads());
        return FlagParseStatus::applied;
    }
    if (match_value_flag(argument, "--speed", index, argc, argv, flag_value, bad_flag_value)) {
        if (!parse_bounded_uint64(flag_value, bad_flag_value, 1, 100, value)) {
            return FlagParseStatus::invalid;
        }
        config.speed_percent = static_cast<std::uint8_t>(value);
        return FlagParseStatus::applied;
    }
    return FlagParseStatus::unmatched;
}

bool validate_config_combinations(const BenchmarkConfig& config) {
    if (config.fixed_depth.has_value() && config.depth_sweep.has_value()) {
        return false;
    }
    if (config.depth_sweep.has_value() && config.node_limit != 0) {
        return false;
    }
    if (config.iteration_profile_json_path.has_value() &&
        (!config.fen_file_path.has_value() || config.node_limit == 0 ||
         config.fixed_depth.has_value() || config.depth_sweep.has_value() ||
         config.profile_json_path.has_value() || config.report_json_path.has_value() ||
         config.warmup != 0 || config.repeat != 1)) {
        return false;
    }
    return true;
}

struct BenchCliParseResult {
    std::optional<BenchmarkConfig> config;
    bool help_requested = false;
    bool version_requested = false;
};

BenchCliParseResult parse_arguments(int argc, char** argv) {
    BenchmarkConfig config;
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument(argv[index]);
        if (argument == "-h" || argument == "--help") {
            return {std::nullopt, true, false};
        }
        if (argument == "-v" || argument == "--version") {
            return {std::nullopt, false, true};
        }
        if (argument == "--timed") {
            config.timed = true;
            continue;
        }
        if (argument == "--warm-hash") {
            config.warm_hash = true;
            continue;
        }
        if (argument == "--optional") {
            config.optional = true;
            continue;
        }
        if (argument == "--hce") {
            config.hce = true;
            continue;
        }
        const FlagParseStatus path_status = apply_path_flag(argument, index, argc, argv, config);
        if (path_status == FlagParseStatus::applied) {
            continue;
        }
        if (path_status == FlagParseStatus::invalid) {
            return {};
        }
        const FlagParseStatus num_status = apply_numeric_flag(argument, index, argc, argv, config);
        if (num_status == FlagParseStatus::applied) {
            continue;
        }
        return {};
    }
    if (!validate_config_combinations(config)) {
        return {};
    }
    return {std::optional<BenchmarkConfig>(std::move(config)), false, false};
}

std::vector<BenchPosition> load_suite_positions(const bool optional) {
    const std::span<const koi::StrengthPosition> suite =
        optional ? koi::optional_strength_positions() : koi::strength_positions();
    std::vector<BenchPosition> positions;
    positions.reserve(suite.size());
    for (const koi::StrengthPosition& fixture : suite) {
        BenchPosition position;
        position.name = std::string(fixture.name);
        position.fen = std::string(fixture.fen);
        position.expected_move = std::string(fixture.expected_move);
        for (const std::string_view accepted : fixture.accepted_moves) {
            if (!accepted.empty()) {
                position.accepted_moves.emplace_back(accepted);
            }
        }
        position.category = std::string(fixture.category);
        position.depth = fixture.depth;
        positions.push_back(std::move(position));
    }
    return positions;
}

std::size_t find_epd_operation_end(const std::string_view ops) noexcept {
    bool in_quotes = false;
    bool escaped = false;
    for (std::size_t idx = 0; idx < ops.size(); ++idx) {
        const char ch = ops[idx];
        if (in_quotes) {
            if (escaped) {
                escaped = false;
            } else if (ch == '\\') {
                escaped = true;
            } else if (ch == '"') {
                in_quotes = false;
            }
        } else if (ch == '"') {
            in_quotes = true;
        } else if (ch == ';') {
            return idx;
        }
    }
    return std::string_view::npos;
}

std::string unquote_epd_string(const std::string_view operand) {
    if (operand.size() < 2 || operand.front() != '"' || operand.back() != '"') {
        return std::string(operand);
    }
    std::string out;
    out.reserve(operand.size() - 2);
    bool escaped = false;
    for (std::size_t idx = 1; idx + 1 < operand.size(); ++idx) {
        const char ch = operand[idx];
        if (escaped) {
            out.push_back(ch);
            escaped = false;
        } else if (ch == '\\') {
            escaped = true;
        } else {
            out.push_back(ch);
        }
    }
    if (escaped) {
        out.push_back('\\');
    }
    return out;
}

void parse_epd_move_list(const koi::GameState& state, std::string_view operand,
                         std::string_view opcode, std::string_view payload,
                         std::vector<std::string>& destination,
                         std::string* first_move) {
    while (const auto move_tok = koi::detail::next_ascii_token(operand)) {
        const auto move = koi::detail::parse_move_uci_or_san(state, *move_tok);
        if (!move.has_value()) {
            throw std::runtime_error("illegal EPD " + std::string(opcode) + " move '" +
                                     std::string(*move_tok) + "' in: " + std::string(payload));
        }
        std::string uci = move->uci();
        if (destination.empty() && first_move != nullptr) {
            *first_move = uci;
        }
        if (!std::ranges::contains(destination, uci)) {
            destination.push_back(std::move(uci));
        }
    }
}

void apply_epd_operations(
    const koi::detail::ParsedEpdPrefix& epd, const std::string_view payload,
    koi::GameState& parsed_state, BenchPosition& position, std::string& epd_id) {
    std::string_view ops = epd.operations;
    std::uint64_t halfmove_clock = 0;
    std::uint64_t fullmove_number = 1;
    bool has_epd_clocks = false;

    while (!ops.empty()) {
        const std::size_t semi = find_epd_operation_end(ops);
        std::string_view op = koi::detail::trim_ascii(
            semi == std::string_view::npos ? ops : ops.substr(0, semi));
        ops = semi == std::string_view::npos
            ? std::string_view{}
            : ops.substr(semi + 1);
        const auto opcode_opt = koi::detail::next_ascii_token(op);
        if (!opcode_opt.has_value()) {
            continue;
        }
        const std::string_view opcode = *opcode_opt;
        const std::string_view operand = koi::detail::trim_ascii(op);
        if (opcode == "id" && !operand.empty()) {
            std::string cleaned = unquote_epd_string(operand);
            if (!cleaned.empty()) {
                epd_id = std::move(cleaned);
            }
        } else if (opcode == "bm" && !operand.empty()) {
            parse_epd_move_list(parsed_state, operand, "bm", payload,
                                position.accepted_moves, &position.expected_move);
        } else if (opcode == "am" && !operand.empty()) {
            parse_epd_move_list(parsed_state, operand, "am", payload,
                                position.avoid_moves, nullptr);
        } else if (opcode == "hmvc") {
            std::uint64_t parsed_hmvc = 0;
            if (operand.empty() ||
                !koi::detail::parse_uint64(operand, parsed_hmvc) ||
                parsed_hmvc > 65535) {
                throw std::runtime_error(
                    "invalid EPD hmvc value '" + std::string(operand) +
                    "' in: " + std::string(payload));
            }
            halfmove_clock = parsed_hmvc;
            has_epd_clocks = true;
        } else if (opcode == "fmvn") {
            std::uint64_t parsed_fmvn = 0;
            if (operand.empty() ||
                !koi::detail::parse_uint64(operand, parsed_fmvn) ||
                parsed_fmvn < 1 || parsed_fmvn > 65535) {
                throw std::runtime_error(
                    "invalid EPD fmvn value '" + std::string(operand) +
                    "' in: " + std::string(payload));
            }
            fullmove_number = parsed_fmvn;
            has_epd_clocks = true;
        }
    }

    if (has_epd_clocks) {
        const std::string fen_clocked =
            epd.four_field_fen + ' ' + std::to_string(halfmove_clock) + ' ' +
            std::to_string(fullmove_number);
        const auto clocked_state = koi::GameState::from_fen(fen_clocked);
        if (!clocked_state.has_value()) {
            throw std::runtime_error("invalid benchmark position: " + std::string(payload));
        }
        parsed_state = *clocked_state;
    }
}

[[nodiscard]] BenchPosition parse_fen_file_line(
    const std::string_view trimmed, const std::size_t one_based_index,
    const std::string& path) {
    // A line is `[name|]<FEN or UCI move list>`. The move-list form keeps
    // opening corpora (name | e2e4 e7e5 ...) usable for depth sweeps.
    std::string_view name;
    std::string_view payload = trimmed;
    if (const std::size_t separator = trimmed.find('|'); separator != std::string_view::npos) {
        const std::string_view prefix = trimmed.substr(0, separator);
        if (!prefix.contains('/') && !prefix.contains(';') && !prefix.contains('"')) {
            name = koi::detail::trim_ascii(prefix);
            payload = koi::detail::trim_ascii(trimmed.substr(separator + 1));
        }
    }
    if (payload.empty()) {
        throw std::runtime_error("empty benchmark position in FEN file: " + path);
    }

    BenchPosition position;
    std::string epd_id;
    bool is_epd = false;
    if (payload.contains('/')) {
        std::optional<koi::GameState> parsed_state;
        if (!payload.contains(';')) {
            if (const auto fen_state = koi::GameState::from_fen(payload); fen_state.has_value()) {
                parsed_state = *fen_state;
            }
        }
        if (!parsed_state.has_value()) {
            const auto epd = koi::detail::parse_epd_prefix(payload);
            if (!epd.has_value()) {
                throw std::runtime_error("invalid benchmark position: " + std::string(payload));
            }
            parsed_state = epd->state;
            if (!epd->operations.empty()) {
                is_epd = true;
                apply_epd_operations(*epd, payload, *parsed_state, position, epd_id);
            }
        }
        position.fen = parsed_state->fen();
    } else {
        koi::GameState state = koi::GameState::startpos();
        state.detach_mirror();
        std::string_view remaining = payload;
        while (const auto token = koi::detail::next_ascii_token(remaining)) {
            const auto move = koi::detail::parse_move_uci_or_san(state, *token);
            if (!move.has_value() || !state.make_move(*move)) {
                throw std::runtime_error(
                    "illegal move in FEN/EPD file: " + std::string(*token));
            }
        }
        position.fen = state.fen();
    }

    position.category = is_epd ? "epd" : "fen-file";
    if (!name.empty()) {
        position.name = std::string(name);
    } else if (!epd_id.empty()) {
        position.name = std::move(epd_id);
    } else {
        position.name = "fen-";
        if (one_based_index < 100) {
            position.name += '0';
        }
        if (one_based_index < 10) {
            position.name += '0';
        }
        position.name += std::to_string(one_based_index);
    }
    return position;
}

std::vector<BenchPosition> load_fen_positions(const std::string& path) {
    std::ifstream input(koi::detail::path_from_utf8(path), std::ios::binary);
    if (!input) {
        throw std::runtime_error("unable to open FEN file: " + path);
    }
    std::vector<BenchPosition> positions;
    std::string line;
    bool first_line = true;
    while (std::getline(input, line)) {
        if (first_line && line.starts_with("\xEF\xBB\xBF")) {
            line.erase(0, 3);
        }
        first_line = false;
        const std::string_view trimmed = koi::detail::trim_ascii(line);
        if (trimmed.empty() || trimmed.front() == '#') {
            continue;
        }
        positions.push_back(parse_fen_file_line(trimmed, positions.size() + 1, path));
    }
    if (positions.empty()) {
        throw std::runtime_error("FEN file contains no positions: " + path);
    }
    return positions;
}

DepthSample final_sample(const koi::SearchResult& result, const std::uint64_t elapsed_ms) {
    DepthSample sample;
    sample.depth = static_cast<std::uint8_t>(std::clamp(result.completed_depth, 0, 255));
    sample.nodes = result.stats.nodes;
    sample.qnodes = result.stats.qnodes;
    sample.tt_hits = result.stats.tt_hits;
    sample.elapsed_ms = elapsed_ms;
    sample.nps = compute_nps(sample.nodes + sample.qnodes, elapsed_ms);
    sample.score_cp = result.score_cp;
    if (result.best_move.has_value()) {
        sample.best_move = result.best_move->uci();
    }
    return sample;
}

BenchmarkRun run_position(const BenchPosition& benchmark, const BenchmarkConfig& config,
                          koi::SearchService& service) {
    const auto root = koi::GameState::from_fen(benchmark.fen);
    if (!root.has_value()) {
        throw std::runtime_error("invalid benchmark position: " + benchmark.name);
    }

    koi::SearchLimits limits;
    if (config.node_limit != 0) {
        limits.nodes = config.node_limit;
    } else {
        limits.depth = static_cast<int>(benchmark.depth);
    }
    koi::SearchOptions options;
    options.threads = config.threads;
    // A benchmark sample labelled `depth d` must describe the *completed*
    // iteration d, not a 250 ms interim refresh of it (which carries the
    // previous score and a partial node count).  Disable interim reporting so
    // the sweep table only ever sees completed iteration lines.
    options.interim_report_interval = config.iteration_profile_json_path.has_value() ?
        std::chrono::milliseconds{250} : std::chrono::milliseconds{0};

    std::optional<koi::SearchResult> result;
    std::vector<koi::Move> pv;
    std::vector<DepthSample> samples;
    std::vector<koi::SearchIterationProfile> iteration_profiles;
    // In sweep mode every iterative-deepening info line is retained so the
    // report carries the full time-to-depth table; other modes only keep the
    // completed search.
    const bool sweep = config.depth_sweep.has_value();
    const auto started = std::chrono::steady_clock::now();
    koi::SearchEventSink sink;
    sink.on_info = [&pv, &samples, sweep, &config](const koi::SearchInfo& info) {
             if (info.multipv != 1 || info.pv.empty()) {
                 return;
             }
             pv = info.pv;
             if (!sweep || info.depth <= 0) {
                 return;
             }
             DepthSample sample;
             sample.depth = static_cast<std::uint8_t>(std::min(info.depth, 255));
             if (sample.depth < config.depth_sweep->first ||
                 sample.depth > config.depth_sweep->second) {
                 return;
             }
             // SearchInfo::nodes counts every visited node, quiescence
             // included, and SearchInfo::qnodes repeats the quiescence
             // subset; split them so sweep samples match the final sample
             // and the totals, which come from SearchStats.
             const std::uint64_t info_qnodes = info.qnodes;
             sample.nodes = info.nodes >= info_qnodes ? info.nodes - info_qnodes : 0;
             sample.qnodes = info_qnodes;
             sample.tt_hits = info.tt_hits;
             sample.elapsed_ms = static_cast<std::uint64_t>(std::max<std::int64_t>(0, info.elapsed.count()));
             sample.nps = compute_nps(sample.nodes + sample.qnodes, sample.elapsed_ms);
             sample.score_cp = info.score_cp;
             sample.best_move = info.pv.front().uci();
             // Keep the FIRST line for each depth: the completed-iteration
             // line.  A long search re-publishes its last completed depth
             // with live, growing counters (interim progress lines), so a
             // later line for the same depth carries the next iteration's
             // wall time and node totals, not this depth's.  Picking the
             // first line keeps every sweep sample a completed iteration.
             const auto existing = std::ranges::find(samples, sample.depth, &DepthSample::depth);
             if (existing == samples.end()) {
                 samples.push_back(std::move(sample));
             }
         };
    sink.on_complete = [&result](const koi::SearchResult& completed) {
        result = completed;
    };
    if (config.iteration_profile_json_path.has_value()) {
        sink.on_profile = [&iteration_profiles](const koi::SearchIterationProfile& profile) {
             iteration_profiles.push_back(profile);
        };
    }
    koi::SearchHandle handle = service.start(*root, limits, std::move(sink), options);
    handle.wait();
    if (!result.has_value()) {
        throw std::runtime_error("benchmark search did not report a result");
    }
    const auto wall_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started);
    if (!sweep) {
        samples.clear();
    }
    const DepthSample completed = final_sample(*result, static_cast<std::uint64_t>(wall_time.count()));
    if (!sweep ||
        (completed.depth >= config.depth_sweep->first &&
         completed.depth <= config.depth_sweep->second)) {
        const auto existing = std::ranges::find(samples, completed.depth, &DepthSample::depth);
        if (existing == samples.end()) {
            samples.push_back(completed);
        } else {
            *existing = completed;
        }
    }
    std::ranges::sort(samples, {}, &DepthSample::depth);
    return {*result, wall_time, std::move(pv), std::move(samples),
            std::move(iteration_profiles)};
}

constexpr std::string_view kBenchUsage =
    "usage: koi-bench [--hash MB] [--threads N] [--speed 1-100] [--timed] [--warm-hash] [--optional] [--nodes N] [--warmup K] [--repeat K] [--limit N] [--depth N] [--depth-sweep a..b] [--fen-file|--epd path] [--nnue path | --hce] [--profile-json path] [--iteration-profile-json path] [--report path]\n";

void print_config_header(const BenchmarkConfig& config) {
    std::cout << "Koi benchmark\n"
              << "config threads " << config.threads
              << " speed " << static_cast<unsigned>(config.speed_percent)
              << " timed " << (config.timed ? 1 : 0)
              << " hash " << (config.warm_hash ? "warm" : "cold");
    if (config.optional && !config.fen_file_path.has_value()) {
        std::cout << " suite " << suite_name(config);
    }
    if (config.node_limit != 0) {
        std::cout << " nodes " << config.node_limit;
    }
    if (config.warmup != 0) {
        std::cout << " warmup " << config.warmup;
    }
    if (config.repeat != 1) {
        std::cout << " repeat " << config.repeat;
    }
    if (config.position_limit.has_value()) {
        std::cout << " limit " << *config.position_limit;
    }
    if (config.fixed_depth.has_value()) {
        std::cout << " depth " << static_cast<unsigned>(*config.fixed_depth);
    }
    if (config.depth_sweep.has_value()) {
        std::cout << " depth-sweep " << static_cast<unsigned>(config.depth_sweep->first)
                  << ".." << static_cast<unsigned>(config.depth_sweep->second);
    }
    if (config.fen_file_path.has_value()) {
        std::cout << " fen-file " << *config.fen_file_path;
    }
    std::cout << '\n';
}

void print_position_run(
    const BenchPosition& benchmark, const BenchmarkRun& run, const BenchmarkConfig& config) {
    if (config.depth_sweep.has_value()) {
        for (const DepthSample& sample : run.samples) {
            if (sample.depth < config.depth_sweep->first ||
                sample.depth > config.depth_sweep->second) {
                continue;
            }
            std::cout << "position " << benchmark.name
                      << " depth " << static_cast<unsigned>(sample.depth)
                      << " nodes " << sample.nodes
                      << " qnodes " << sample.qnodes
                      << " tt_hits " << sample.tt_hits
                      << " score " << sample.score_cp
                      << " move " << (sample.best_move.empty() ? "0000" : sample.best_move);
            if (config.timed) {
                std::cout << " elapsed_ms " << sample.elapsed_ms
                          << " nps " << sample.nps;
            }
            std::cout << '\n';
        }
        return;
    }

    const koi::SearchResult& result = run.result;
    const std::string move_text =
        result.best_move.has_value() ? result.best_move->uci() : "0000";
    std::cout << "position " << benchmark.name
              << " depth " << result.completed_depth
              << " nodes " << result.stats.nodes
              << " qnodes " << result.stats.qnodes
              << " tt_hits " << result.stats.tt_hits
              << " score " << result.score_cp;
    if (!benchmark.expected_move.empty()) {
        const bool matched = result.best_move.has_value() &&
            accepts_move(benchmark, *result.best_move) &&
            !avoids_move(benchmark, *result.best_move);
        std::cout << " expected " << benchmark.expected_move
                  << " move " << move_text
                  << " match " << (matched ? 1 : 0);
    } else if (!benchmark.avoid_moves.empty()) {
        const bool avoided = result.best_move.has_value() &&
            !avoids_move(benchmark, *result.best_move);
        std::cout << " avoid " << benchmark.avoid_moves[0]
                  << " move " << move_text
                  << " match " << (avoided ? 1 : 0);
    } else {
        std::cout << " move " << move_text;
    }
    if (config.timed) {
        const std::uint64_t visited = result.stats.nodes + result.stats.qnodes;
        const std::uint64_t elapsed = static_cast<std::uint64_t>(run.wall_time.count());
        std::cout << " elapsed_ms " << run.wall_time.count()
                  << " nps " << compute_nps(visited, elapsed);
    }
    std::cout << '\n';
}

[[nodiscard]] std::vector<PositionProfile> run_benchmark_suite(
    const std::vector<BenchPosition>& positions, const BenchmarkConfig& config,
    koi::SearchService& service, const bool record) {
    std::vector<PositionProfile> collected;
    if (record && (config.profile_json_path.has_value() ||
                   config.report_json_path.has_value())) {
        collected.reserve(positions.size());
    }
    for (const BenchPosition& benchmark : positions) {
        if (!config.warm_hash) {
            // Reuse the configured hash allocation while keeping every cold
            // position independent of entries produced by its predecessor.
            service.clear_hash();
        }
        const BenchmarkRun run = run_position(benchmark, config, service);
        if (!record) {
            continue;
        }
        auto existing = std::ranges::find_if(collected,
            [&benchmark](const PositionProfile& profile) {
                return profile.benchmark.name == benchmark.name &&
                    profile.measured_depth == benchmark.depth;
            });
        if (existing == collected.end()) {
            collected.push_back(PositionProfile{benchmark, benchmark.depth, {run}});
        } else {
            existing->runs.push_back(run);
        }
        print_position_run(benchmark, run, config);
    }
    return collected;
}

void merge_repeat_profiles(std::vector<PositionProfile>& destination,
                           const std::vector<PositionProfile>& pass_profiles) {
    for (const PositionProfile& profile : pass_profiles) {
        auto existing = std::ranges::find_if(destination,
            [&profile](const PositionProfile& candidate) {
                return candidate.benchmark.name == profile.benchmark.name &&
                    candidate.measured_depth == profile.measured_depth;
            });
        if (existing != destination.end()) {
            existing->runs.insert(existing->runs.end(),
                                  profile.runs.begin(), profile.runs.end());
        }
    }
}

void print_repeat_median_summary(const std::vector<PositionProfile>& profile_runs,
                                 const BenchmarkConfig& config) {
    const bool sweep = config.depth_sweep.has_value();
    std::cout << "repeat " << config.repeat << " median summary\n";
    for (const PositionProfile& profile : profile_runs) {
        if (sweep) {
            std::map<std::uint8_t, std::vector<DepthSample>> grouped;
            for (const BenchmarkRun& run : profile.runs) {
                for (const DepthSample& sample : run.samples) {
                    grouped[sample.depth].push_back(sample);
                }
            }
            for (const auto& [depth, depth_samples] : grouped) {
                (void)depth;
                const DepthSample& sample = median_sample(depth_samples);
                std::cout << "position " << profile.benchmark.name
                          << " depth " << static_cast<unsigned>(sample.depth)
                          << " nodes " << sample.nodes
                          << " qnodes " << sample.qnodes
                          << " score " << sample.score_cp
                          << " elapsed_ms " << sample.elapsed_ms
                          << " nps " << sample.nps
                          << '\n';
            }
            continue;
        }
        const BenchmarkRun& run = median_run(profile.runs);
        const koi::SearchResult& result = run.result;
        const std::uint64_t visited = result.stats.nodes + result.stats.qnodes;
        const std::uint64_t elapsed = static_cast<std::uint64_t>(run.wall_time.count());
        std::cout << "position " << profile.benchmark.name
                  << " nodes " << result.stats.nodes
                  << " qnodes " << result.stats.qnodes
                  << " score " << result.score_cp
                  << " elapsed_ms " << run.wall_time.count()
                  << " nps " << compute_nps(visited, elapsed)
                  << '\n';
    }
}

std::vector<BenchPosition> prepare_bench_positions(const BenchmarkConfig& config) {
    std::vector<BenchPosition> positions = config.fen_file_path.has_value()
        ? load_fen_positions(*config.fen_file_path)
        : load_suite_positions(config.optional);
    if (config.position_limit.has_value() && positions.size() > *config.position_limit) {
        positions.resize(*config.position_limit);
    }
    for (BenchPosition& position : positions) {
        if (config.depth_sweep.has_value()) {
            position.depth = config.depth_sweep->second;
        } else if (config.fixed_depth.has_value()) {
            position.depth = *config.fixed_depth;
        }
    }
    return positions;
}

koi::EvaluatorSelection create_bench_evaluator(BenchmarkConfig& config) {
    koi::EvaluatorSelection selection;
    if (config.hce) {
        selection.evaluator = std::make_shared<koi::ClassicalEvaluator>();
        config.nnue_active = false;
    } else {
        selection = koi::make_evaluator(koi::detail::path_from_utf8(*config.nnue_path));
        config.nnue_active = selection.nnue_enabled;
    }
    if (!selection.evaluator && selection.nnue_error.has_value()) {
        config.nnue_error_message = selection.nnue_error->message;
        std::cerr << "koi-bench: NNUE network rejected ("
                  << selection.nnue_error->message << ")\n";
    }
    return selection;
}

[[nodiscard]] bool paths_alias(const std::filesystem::path& left,
                               const std::filesystem::path& right) {
    std::error_code ec;
    if (std::filesystem::exists(left, ec) && !ec &&
        std::filesystem::exists(right, ec) && !ec) {
        const bool same = std::filesystem::equivalent(left, right, ec);
        if (!ec) {
            return same;
        }
    }
    ec.clear();
    std::filesystem::path norm_left = std::filesystem::weakly_canonical(left, ec);
    if (ec) {
        ec.clear();
        norm_left = std::filesystem::absolute(left, ec).lexically_normal();
    }
    ec.clear();
    std::filesystem::path norm_right = std::filesystem::weakly_canonical(right, ec);
    if (ec) {
        ec.clear();
        norm_right = std::filesystem::absolute(right, ec).lexically_normal();
    }
#ifdef _WIN32
    return koi::detail::equals_ignore_case(
        koi::detail::path_to_utf8(norm_left), koi::detail::path_to_utf8(norm_right));
#else
    return norm_left == norm_right;
#endif
}

[[nodiscard]] bool validate_io_paths(const BenchmarkConfig& config, std::string& error) {
    if (config.fen_file_path.has_value()) {
        std::error_code ec;
        const std::filesystem::path fen_path = koi::detail::path_from_utf8(*config.fen_file_path);
        if (std::filesystem::is_directory(fen_path, ec) && !ec) {
            error = "--fen-file must be a regular file, not a directory: " + *config.fen_file_path;
            return false;
        }
    }
    struct OutputSpec {
        std::string_view flag;
        const std::string* raw;
        std::filesystem::path path;
    };
    std::vector<OutputSpec> outputs;
    const auto add_output = [&](const std::string_view flag,
                                const std::optional<std::string>& value) {
        if (value.has_value()) {
            outputs.push_back(OutputSpec{flag, &*value, koi::detail::path_from_utf8(*value)});
        }
    };
    add_output("--profile-json", config.profile_json_path);
    add_output("--iteration-profile-json", config.iteration_profile_json_path);
    add_output("--report", config.report_json_path);

    for (std::size_t i = 0; i < outputs.size(); ++i) {
        std::error_code ec;
        if (std::filesystem::is_directory(outputs[i].path, ec) && !ec) {
            error = std::string(outputs[i].flag) +
                " must be a file path, not a directory: " + *outputs[i].raw;
            return false;
        }
        if (config.fen_file_path.has_value() &&
            paths_alias(outputs[i].path, koi::detail::path_from_utf8(*config.fen_file_path))) {
            error = std::string(outputs[i].flag) +
                " must not overwrite --fen-file in place: " + *outputs[i].raw;
            return false;
        }
        if (config.nnue_path.has_value() &&
            paths_alias(outputs[i].path, koi::detail::path_from_utf8(*config.nnue_path))) {
            error = std::string(outputs[i].flag) +
                " must not overwrite --nnue in place: " + *outputs[i].raw;
            return false;
        }
        for (std::size_t j = i + 1; j < outputs.size(); ++j) {
            if (paths_alias(outputs[i].path, outputs[j].path)) {
                error = std::string(outputs[i].flag) + " and " + std::string(outputs[j].flag) +
                    " must target distinct files: " + *outputs[i].raw;
                return false;
            }
        }
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    BenchCliParseResult parsed = parse_arguments(argc, argv);
    if (parsed.help_requested) {
        std::cout << kBenchUsage;
        return 0;
    }
    if (parsed.version_requested) {
        std::cout << "koi-bench " << KOI_ENGINE_BUILD_VERSION << " (" << KOI_ENGINE_BUILD_COMMIT << ")\n";
        return 0;
    }
    auto& config = parsed.config;
    if (!config.has_value()) {
        std::cerr << kBenchUsage;
        return 2;
    }
    if (config->iteration_profile_json_path.has_value() && config->threads != 1) {
        std::cerr << "koi-bench: --iteration-profile-json requires --threads 1\n";
        return 2;
    }
    if (!config->hce && !config->nnue_path.has_value()) {
        std::cerr << "koi-bench: --nnue NET or --hce is required\n";
        return 2;
    }
    if (config->hce && config->nnue_path.has_value()) {
        std::cerr << "koi-bench: --hce and --nnue are mutually exclusive\n";
        return 2;
    }
    std::string io_error;
    if (!validate_io_paths(*config, io_error)) {
        std::cerr << "koi-bench: " << io_error << '\n';
        return 2;
    }
    config->evaluator = config->hce ? "hce" : "nnue";
    if (config->fen_file_path.has_value() && !config->depth_sweep.has_value() &&
        !config->fixed_depth.has_value() && config->node_limit == 0) {
        // External FEN lists carry no per-position depth, so fixed-depth mode
        // is the default measurement for them.
        config->fixed_depth = config->default_fen_depth;
    }

    try {
        print_config_header(*config);
        const std::vector<BenchPosition> positions = prepare_bench_positions(*config);
        koi::EvaluatorSelection selection = create_bench_evaluator(*config);
        if (!selection.evaluator) {
            return 2;
        }

        koi::SearchService service(std::move(selection.evaluator), {}, config->hash_mb);
        // Warmup passes keep the transposition table hot so measured runs
        // reflect steady-state throughput rather than first-touch behavior.
        for (std::size_t pass = 0; pass < config->warmup; ++pass) {
            (void)run_benchmark_suite(positions, *config, service, false);
        }
        std::vector<PositionProfile> profile_runs;
        for (std::size_t pass = 0; pass < config->repeat; ++pass) {
            std::vector<PositionProfile> collected =
                run_benchmark_suite(positions, *config, service, true);
            if (pass == 0) {
                profile_runs = std::move(collected);
            } else {
                merge_repeat_profiles(profile_runs, collected);
            }
        }
        if (config->repeat > 1) {
            print_repeat_median_summary(profile_runs, *config);
        }
        write_requested_reports(*config, profile_runs);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
