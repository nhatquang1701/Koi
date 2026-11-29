#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "koi/move_annotation.hpp"

namespace koi {

class GameState;

enum class GamePhaseBand : std::uint8_t { opening, middlegame, endgame };

struct EloPlySample {
    MoveAnnotationResult annotation{};
    std::optional<int> game_phase;
    std::optional<std::size_t> piece_count;
};

struct EloPhaseMetrics {
    std::size_t move_count = 0;
    std::size_t analyzed_moves = 0;
    double weighted_accuracy = 100.0;
    double trimmed_acpl = 0.0;
};

struct PlayerEloEstimate {
    int elo = 1500;
    int elo_low = 900;
    int elo_high = 2100;
    int uncertainty = 600;
    std::size_t total_moves = 0;
    std::size_t analyzed_moves = 0;
    double effective_weight = 0.0;
    double weighted_accuracy = 100.0;
    double raw_accuracy = 100.0;
    double trimmed_acpl = 0.0;
    double best_move_rate = 0.0;
    double blunder_rate = 0.0;
    double mistake_rate = 0.0;
    double inaccuracy_rate = 0.0;
    std::size_t blunders = 0;
    std::size_t mistakes = 0;
    std::size_t inaccuracies = 0;
    EloPhaseMetrics opening{};
    EloPhaseMetrics middlegame{};
    EloPhaseMetrics endgame{};
};

struct GameEloEstimate {
    PlayerEloEstimate white{};
    PlayerEloEstimate black{};
    std::size_t total_plies = 0;
    double average_depth = 0.0;
};

// Replays `moves` from `initial_position` to attach exact game-phase and piece-count
// metadata to each move annotation sample without re-searching positions.
[[nodiscard]] std::vector<EloPlySample> build_elo_samples(
    const GameState& initial_position, std::span<const Move> moves,
    std::span<const MoveAnnotationResult> annotations);

// Estimates White and Black playing strength strictly from engine analysis
// (no player ratings, no game outcome).
[[nodiscard]] GameEloEstimate estimate_game_elo(
    std::span<const EloPlySample> samples);
[[nodiscard]] GameEloEstimate estimate_game_elo(
    std::span<const MoveAnnotationResult> moves);
[[nodiscard]] GameEloEstimate estimate_game_elo(
    const GameAnnotationResult& game);

} // namespace koi
