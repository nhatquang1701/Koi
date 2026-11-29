#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "koi/move.hpp"
#include "koi/move_annotation.hpp"
#include "koi/search_types.hpp"

namespace koi {
class GameState;
} // namespace koi

namespace koi::detail {

struct ExternalAnalysisLine {
    Move best_move = Move::no_move();
    MoveScoreEval best_eval{};
    std::optional<Move> second_best_move;
    std::optional<MoveScoreEval> second_best_eval;
    int depth = 0;
    std::vector<Move> best_pv;
    std::vector<Move> second_pv;
};

class ExternalUciEngine {
public:
    ExternalUciEngine() = default;
    ~ExternalUciEngine();

    ExternalUciEngine(const ExternalUciEngine&) = delete;
    ExternalUciEngine& operator=(const ExternalUciEngine&) = delete;
    ExternalUciEngine(ExternalUciEngine&& other) noexcept;
    ExternalUciEngine& operator=(ExternalUciEngine&& other) noexcept;

    [[nodiscard]] static std::expected<ExternalUciEngine, std::string> launch(
        const std::filesystem::path& executable, std::size_t threads = 1,
        std::size_t hash_mb = 128);

    [[nodiscard]] const std::string& engine_name() const noexcept {
        return engine_name_;
    }

    [[nodiscard]] std::expected<void, std::string> new_game();

    [[nodiscard]] std::expected<ExternalAnalysisLine, std::string> analyze_position(
        const GameState& root, const SearchLimits& limits, std::size_t requested_multipv,
        std::optional<Move> restricted_move = std::nullopt);

    void close() noexcept;

private:
    struct PlatformHandle;

    [[nodiscard]] std::expected<void, std::string> write_command(std::string_view line);
    [[nodiscard]] std::expected<std::string, std::string> read_line_with_timeout(
        std::uint64_t timeout_ms);
    [[nodiscard]] std::expected<void, std::string> wait_readyok();
    [[nodiscard]] std::expected<void, std::string> ensure_multipv(std::size_t multipv);
    void steal_from(ExternalUciEngine& other) noexcept;

    PlatformHandle* handle_ = nullptr;
    std::string read_buffer_;
    std::string engine_name_;
    bool has_threads_ = false;
    bool has_hash_ = false;
    bool has_multipv_ = false;
    bool has_analyse_mode_ = false;
    std::size_t current_multipv_ = 1;
};

[[nodiscard]] std::expected<GameAnnotationResult, std::string>
annotate_game_with_external_engine(
    ExternalUciEngine& engine, const GameState& initial_position,
    std::span<const Move> moves, const MoveAnnotationOptions& options);

} // namespace koi::detail
