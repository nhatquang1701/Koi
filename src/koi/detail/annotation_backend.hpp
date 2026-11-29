#pragma once

#include <expected>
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

struct RootAnalysisOutput {
    Move best_move = Move::no_move();
    MoveScoreEval best_eval{};
    std::optional<Move> second_best_move;
    std::optional<MoveScoreEval> second_best_eval;
    int completed_depth = 0;
    std::vector<Move> best_pv;
    std::vector<Move> second_pv;
};

struct PlayedMoveAnalysisOutput {
    MoveScoreEval eval{};
    std::vector<Move> pv;
};

using AnalyzeRootFn = std::expected<RootAnalysisOutput, std::string> (*)(
    void* context, const GameState& root, Move played_move,
    const SearchLimits& base_limits, std::size_t legal_count,
    const MoveAnnotationOptions& options);

using AnalyzePlayedMoveFn = std::expected<PlayedMoveAnalysisOutput, std::string> (*)(
    void* context, const GameState& root, Move played_move,
    const SearchLimits& base_limits, const MoveAnnotationOptions& options);

[[nodiscard]] std::expected<MoveAnnotationResult, std::string> analyze_move_with_backend(
    void* context, AnalyzeRootFn root_fn, AnalyzePlayedMoveFn played_fn,
    const GameState& root, Move played_move,
    const SearchLimits& base_limits, const MoveAnnotationOptions& options);

[[nodiscard]] std::expected<GameAnnotationResult, std::string> annotate_game_with_backend(
    void* context, AnalyzeRootFn root_fn, AnalyzePlayedMoveFn played_fn,
    const GameState& initial_position, std::span<const Move> moves,
    const MoveAnnotationOptions& options);

} // namespace koi::detail
