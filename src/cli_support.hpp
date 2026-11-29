#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace koi::cli {

struct CliOptions {
    std::optional<std::string> initial_protocol;
    std::optional<std::size_t> initial_hash_mb;
    std::optional<std::size_t> initial_threads;
    std::vector<std::string> commands;
    std::optional<int> bench_depth;
    std::size_t bench_hash_mb = 16;
    std::size_t bench_threads = 1;
    bool speedtest = false;
    std::size_t speedtest_threads = 1;
    std::size_t speedtest_hash_mb = 128;
    int speedtest_seconds = 3;
    bool compiler = false;
    bool display = false;
    bool fen = false;
    bool epd = false;
    bool key = false;
    bool moves = false;
    bool moves_san = false;
    bool history = false;
    bool pgn = false;
    bool flip = false;
    bool book = false;
    bool tb = false;
    bool nnue_info = false;
    bool eval = false;
    bool options = false;
    std::optional<std::string> see_move;
    std::optional<std::string> book_path;
    std::optional<std::string> syzygy_path;
    std::optional<std::string> nnue_info_path;
    std::optional<std::string> inspect_fen;
    std::optional<std::string> eval_fen;
    std::optional<int> perft_depth;
    bool perft_suite = false;
    std::optional<std::string> perft_fen;
    bool elo = false;
    std::optional<std::string> elo_engine;
    std::optional<std::string> elo_pgn;
    std::optional<std::string> elo_position;
    std::optional<int> elo_depth;
    std::optional<std::int64_t> elo_movetime_ms;
    std::optional<std::uint64_t> elo_nodes;
};

struct BootNnueResolution {
    std::filesystem::path path;
    bool autodiscovered = false;
};

[[nodiscard]] std::filesystem::path resolved_executable_path(int argc, char* argv[]);
[[nodiscard]] std::filesystem::path executable_directory(int argc, char* argv[]);
[[nodiscard]] BootNnueResolution resolve_boot_nnue_path(
    const std::filesystem::path& engine_directory,
    const std::optional<std::string>& explicit_override = std::nullopt);
[[nodiscard]] bool hce_requested_from_environment() noexcept;

[[nodiscard]] std::optional<int> parse_cli_options(
    int argc, char* argv[], std::string_view version, std::string_view commit,
    int default_bench_depth, std::size_t default_bench_hash_mb,
    std::size_t default_bench_threads, bool (*is_valid_protocol)(std::string_view) noexcept,
    CliOptions& out);

[[nodiscard]] std::optional<int> run_zero_network_cli_command(
    const CliOptions& options, int argc, char* argv[], std::string_view version,
    std::string_view commit);

[[nodiscard]] std::string build_command_batch_script(const std::vector<std::string>& commands);
void clear_cli_forwarding_environment() noexcept;
[[nodiscard]] bool requires_baseline_process_launcher(const CliOptions& options) noexcept;

} // namespace koi::cli
