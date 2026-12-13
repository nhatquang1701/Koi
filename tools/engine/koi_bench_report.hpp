#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "koi/move.hpp"
#include "koi/search_types.hpp"

namespace koi::bench_tool {

struct BenchmarkConfig {
    std::size_t hash_mb = 512;
    std::size_t threads = 1;
    std::uint8_t speed_percent = 100;
    bool timed = false;
    bool warm_hash = false;
    bool optional = false;
    std::uint64_t node_limit = 0;
    std::optional<std::size_t> position_limit;
    std::size_t warmup = 0;
    std::size_t repeat = 1;
    std::uint8_t default_fen_depth = 6;
    std::optional<std::string> fen_file_path;
    std::optional<std::uint8_t> fixed_depth;
    std::optional<std::pair<std::uint8_t, std::uint8_t>> depth_sweep;
    std::optional<std::string> profile_json_path;
    std::optional<std::string> iteration_profile_json_path;
    std::optional<std::string> report_json_path;
    std::optional<std::string> nnue_path;
    bool hce = false;
    std::string evaluator = "nnue";
    // Effective evaluator after loading: a requested-but-rejected network must
    // never make the report claim it measured NNUE.
    bool nnue_active = false;
    std::string nnue_error_message;
};

// One measurement position: either a built-in strength fixture or one FEN
// line from an external list. The depth is resolved before the run starts.
struct BenchPosition {
    std::string name;
    std::string fen;
    std::string expected_move;
    std::vector<std::string> accepted_moves;
    std::vector<std::string> avoid_moves;
    std::string category;
    std::uint8_t depth = 0;
};

// One row of a time-to-depth table: the state of an iterative-deepening
// iteration as reported by the search info callback.
struct DepthSample {
    std::uint8_t depth = 0;
    std::uint64_t nodes = 0;
    std::uint64_t qnodes = 0;
    std::uint64_t tt_hits = 0;
    std::uint64_t elapsed_ms = 0;
    std::uint64_t nps = 0;
    int score_cp = 0;
    std::string best_move;
};

struct BenchmarkRun {
    koi::SearchResult result;
    std::chrono::milliseconds wall_time{0};
    std::vector<koi::Move> pv;
    std::vector<DepthSample> samples;
    std::vector<koi::SearchIterationProfile> iteration_profiles;
};

struct PositionProfile {
    BenchPosition benchmark;
    std::uint8_t measured_depth = 0;
    std::vector<BenchmarkRun> runs;
};

[[nodiscard]] std::string suite_name(const BenchmarkConfig& config);
[[nodiscard]] std::uint64_t compute_nps(std::uint64_t visited, std::uint64_t elapsed_ms) noexcept;
[[nodiscard]] const BenchmarkRun& median_run(const std::vector<BenchmarkRun>& runs);
[[nodiscard]] DepthSample median_sample(const std::vector<DepthSample>& samples);

void write_profile_json(const std::string& path, const BenchmarkConfig& config,
                        const std::vector<PositionProfile>& profiles);
void write_iteration_profile_json(const std::string& path, const BenchmarkConfig& config,
                                  const std::vector<PositionProfile>& profiles);
void write_speed_json(const std::string& path, const BenchmarkConfig& config,
                      const std::vector<PositionProfile>& profiles);
void write_requested_reports(const BenchmarkConfig& config,
                             const std::vector<PositionProfile>& profile_runs);

} // namespace koi::bench_tool
