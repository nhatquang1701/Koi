#pragma once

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

[[nodiscard]] constexpr std::optional<int> mate_from_score(const int score) noexcept {
    if (score >= kMateThreshold) {
        return (kMateScore - score + 1) / 2;
    }
    if (score <= -kMateThreshold) {
        return -((kMateScore + score + 1) / 2);
    }
    return std::nullopt;
}

static_assert(!mate_from_score(0).has_value() &&
              !mate_from_score(kMateThreshold - 1).has_value() &&
              mate_from_score(kMateScore - 1) == 1 &&
              mate_from_score(kMateScore - 2) == 1 &&
              mate_from_score(kMateScore - 3) == 2 &&
              mate_from_score(-(kMateScore - 1)) == -1 &&
              mate_from_score(-(kMateScore - 3)) == -2,
              "mate_from_score must map +/-mate ply distances to full moves");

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
