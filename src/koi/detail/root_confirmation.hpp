#pragma once

#include <algorithm>
#include <optional>
#include <vector>

#include "koi/detail/search_constants.hpp"
#include "koi/detail/search_context.hpp"
#include "koi/detail/search_stack.hpp"
#include "koi/game_state.hpp"
#include "koi/search_types.hpp"

namespace koi::detail {

inline constexpr int kRootSelectiveDepth = 3;
inline constexpr int kRootSelectiveMargin = 20;
inline constexpr int kRootSelectiveImprovement = 15;
// A depth-two root commonly has enough work for PVS scouts to establish a
// useful ordering, but not enough horizon to make every scout fail-low an
// exact score. Recheck a small, score-banded set at the same depth so root
// ranking is based on comparable full-window results rather than a mixture of
// exact scores and upper bounds.
inline constexpr int kRootShallowConfirmationDepth = 2;

[[nodiscard]] inline std::optional<int> mate_from_score(const int score) noexcept {
    if (score >= kMateThreshold) {
        return (kMateScore - score + 1) / 2;
    }
    if (score <= -kMateThreshold) {
        return -((kMateScore + score + 1) / 2);
    }
    return std::nullopt;
}

[[nodiscard]] inline const MoveMetadata* find_legal_move(
    const MoveMetadataList& legal_moves, const Move move) noexcept {
    const auto it = std::find_if(
        legal_moves.begin(), legal_moves.end(),
        [move](const MoveMetadata& metadata) { return metadata.move == move; });
    return it != legal_moves.end() ? &*it : nullptr;
}

[[nodiscard]] inline bool is_forcing_move(const MoveMetadata& metadata) noexcept {
    return metadata.is_capture() || metadata.gives_check ||
        metadata.move.promotion() != Promotion::none;
}

[[nodiscard]] inline bool is_quiet_non_checking_move(const MoveMetadata& metadata) noexcept {
    return !metadata.is_capture() && !metadata.gives_check &&
        metadata.move.promotion() == Promotion::none;
}

struct SerialRootConfirmationState {
    const SearchLimits& limits;
    GameState& root;
    const MoveMetadataList& legal_moves;
    const std::vector<SearchContext::RootMoveScore>& root_score_snapshot;
    int depth = 0;
    SearchContext& context;
    SearchResult& result;
    int& score;
    PrincipalVariation& pv;
    bool& bounded_fallback_result;
    bool& root_authoritative;
};

// Runs bounded shallow-depth (depth 1..2) selective root confirmation passes
// after a serial root iteration completes.
void run_shallow_root_confirmations(SerialRootConfirmationState& state);

} // namespace koi::detail
