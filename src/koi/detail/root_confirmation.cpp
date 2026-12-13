#include "koi/detail/root_confirmation.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <vector>

#include "koi/detail/root_fallback.hpp"
#include "koi/detail/search_context_support.hpp"

namespace koi::detail {

namespace {

constexpr std::size_t kMaximumRootCheckConfirmationCandidates = 2;
constexpr int kRootShallowConfirmationMargin = 32;
constexpr int kRootShallowForcingMargin = 200;
constexpr std::size_t kMaximumRootShallowConfirmationCandidates = 4;
constexpr int kRootKingSafetySelectiveDepth = 5;
constexpr int kRootKingSafetyTieMargin = 50;
constexpr std::size_t kMaximumRootKingSafetyCandidates = 2;
// Re-evaluates a candidate move at the nominal iteration depth so deeper
// tactical confirmations still report score and PV for the requested horizon.
[[nodiscard]] std::optional<SearchContext::RootVerification> nominal_root_verification(
    SerialRootConfirmationState& state, const Move move, const int nominal_depth,
    const bool allow_estimated_line = false) {
    const MoveMetadata* const metadata = find_legal_move(state.legal_moves, move);
    if (metadata == nullptr) {
        return std::nullopt;
    }
    ++state.context.stats.root_selective_candidates;
    const SearchContext::RootVerification verification =
        state.context.selectively_research_root_move(state.root, *metadata, nominal_depth);
    if (state.context.aborted ||
        (!verification.authoritative &&
         !(allow_estimated_line && verification.line_complete))) {
        return std::nullopt;
    }
    return verification;
}

void apply_confirmed_root_choice(
    SerialRootConfirmationState& state, const Move chosen_move, const int chosen_score,
    const PrincipalVariation& chosen_pv, const bool count_change_only_when_diff,
    const bool clear_bounded_fallback, const bool fallback_single_move_pv,
    const int previous_reference_score) {
    if (!count_change_only_when_diff || chosen_move != state.result.best_move ||
        chosen_score != previous_reference_score) {
        ++state.context.stats.root_selective_researches;
    }
    state.score = chosen_score;
    state.result.score_cp = chosen_score;
    state.result.mate = mate_from_score(chosen_score);
    state.result.best_move = chosen_move;
    state.pv = chosen_pv;
    state.result.pv = (!fallback_single_move_pv || chosen_pv.length > 0) ?
        chosen_pv.to_vector() : std::vector<Move>{chosen_move};
    if (clear_bounded_fallback) {
        state.bounded_fallback_result = false;
    }
}

struct ShallowRootCandidate {
    MoveMetadata metadata{};
    int score = -kInfinity;
    bool forcing = false;
};

[[nodiscard]] constexpr bool is_same_target_capture_move(
    const MoveMetadata& incumbent, const MoveMetadata& candidate) noexcept {
    return incumbent.is_capture() && candidate.is_capture() &&
        candidate.move.to() == incumbent.move.to();
}

static_assert([]() constexpr -> bool {
    MoveMetadata cap_d5{};
    cap_d5.move = Move{Square::from_index(28), Square::from_index(35)};
    cap_d5.kind = MoveKind::capture;
    MoveMetadata alt_cap_d5{};
    alt_cap_d5.move = Move{Square::from_index(21), Square::from_index(35)};
    alt_cap_d5.kind = MoveKind::capture;
    MoveMetadata quiet_d5 = alt_cap_d5;
    quiet_d5.kind = MoveKind::quiet;
    MoveMetadata cap_e5 = alt_cap_d5;
    cap_e5.move = Move{Square::from_index(21), Square::from_index(36)};
    return is_same_target_capture_move(cap_d5, alt_cap_d5) &&
        !is_same_target_capture_move(cap_d5, quiet_d5) &&
        !is_same_target_capture_move(cap_d5, cap_e5);
}());

[[nodiscard]] bool has_mixed_forcing_root_alternative(
    const SerialRootConfirmationState& state, const MoveMetadata& incumbent,
    const bool incumbent_forcing) noexcept {
    return std::ranges::any_of(
        state.root_score_snapshot,
        [&state, &incumbent, incumbent_forcing](
            const SearchContext::RootMoveScore& root_score) {
            if (root_score.move == *state.result.best_move) {
                return false;
            }
            const MoveMetadata* const metadata =
                find_legal_move(state.legal_moves, root_score.move);
            if (metadata == nullptr) {
                return false;
            }
            return (root_score.exact && is_forcing_move(*metadata) != incumbent_forcing) ||
                is_same_target_capture_move(incumbent, *metadata);
        });
}

[[nodiscard]] std::size_t collect_shallow_confirmation_candidates(
    const SerialRootConfirmationState& state, const MoveMetadata& incumbent,
    const bool incumbent_forcing,
    std::array<ShallowRootCandidate, kMaximumRootShallowConfirmationCandidates>& out) {
    std::vector<ShallowRootCandidate> alternatives;
    alternatives.reserve(state.root_score_snapshot.size());
    for (const SearchContext::RootMoveScore& root_score : state.root_score_snapshot) {
        if (root_score.move == *state.result.best_move) {
            continue;
        }
        const MoveMetadata* const metadata = find_legal_move(state.legal_moves, root_score.move);
        if (metadata == nullptr) {
            continue;
        }
        const bool same_target_capture = is_same_target_capture_move(incumbent, *metadata);
        if (!root_score.exact && !same_target_capture) {
            // A scout bound may nominate a defensive recapture cluster, but no
            // other inexact root line enters the authoritative confirmation set.
            continue;
        }
        const bool forcing = is_forcing_move(*metadata);
        const int score_margin = forcing ? kRootShallowForcingMargin :
            kRootShallowConfirmationMargin;
        if (root_score.score < state.score - score_margin) {
            continue;
        }
        alternatives.push_back(ShallowRootCandidate{*metadata, root_score.score, forcing});
    }
    std::ranges::stable_sort(
        alternatives,
        [](const ShallowRootCandidate& left, const ShallowRootCandidate& right) {
            if (left.forcing != right.forcing) {
                return left.forcing;
            }
            if (left.score != right.score) {
                return left.score > right.score;
            }
            return detail::move_tie_break_key(left.metadata.move) <
                detail::move_tie_break_key(right.metadata.move);
        });

    std::size_t count = 0;
    out[count++] = ShallowRootCandidate{incumbent, state.score, incumbent_forcing};
    for (const ShallowRootCandidate& candidate : alternatives) {
        if (count == out.size()) {
            break;
        }
        out[count++] = candidate;
    }
    return count;
}

// Compares the incumbent and a narrow band of exact mixed forcing/quiet or
// same-target capture lines at depth 2 with full windows.
void confirm_shallow_mixed_forcing_root(SerialRootConfirmationState& state) {
    if (!state.limits.depth.has_value() ||
        *state.limits.depth != kRootShallowConfirmationDepth ||
        state.depth != kRootShallowConfirmationDepth ||
        state.limits.search_moves_specified || state.context.aborted ||
        state.root_score_snapshot.empty() || !state.result.best_move.has_value() ||
        mate_from_score(state.score).has_value()) {
        return;
    }
    const MoveMetadata* const incumbent_metadata =
        find_legal_move(state.legal_moves, *state.result.best_move);
    if (incumbent_metadata == nullptr) {
        return;
    }
    const bool incumbent_forcing = is_forcing_move(*incumbent_metadata);
    if (!has_mixed_forcing_root_alternative(state, *incumbent_metadata, incumbent_forcing)) {
        return;
    }

    std::array<ShallowRootCandidate, kMaximumRootShallowConfirmationCandidates> candidates{};
    const std::size_t candidate_count = collect_shallow_confirmation_candidates(
        state, *incumbent_metadata, incumbent_forcing, candidates);

    int confirmed_score = -kInfinity;
    std::optional<Move> confirmed_move;
    PrincipalVariation confirmed_pv;
    for (std::size_t index = 0; index < candidate_count; ++index) {
        ++state.context.stats.root_selective_candidates;
        const SearchContext::RootVerification verification =
            state.context.selectively_research_root_move(
                state.root, candidates[index].metadata, kRootShallowConfirmationDepth);
        if (state.context.aborted) {
            break;
        }
        if (!verification.authoritative) {
            continue;
        }
        if (!confirmed_move.has_value() || verification.score > confirmed_score) {
            confirmed_score = verification.score;
            confirmed_move = candidates[index].metadata.move;
            confirmed_pv = verification.pv;
        }
    }
    if (!state.context.aborted && confirmed_move.has_value()) {
        apply_confirmed_root_choice(
            state, *confirmed_move, confirmed_score, confirmed_pv,
            true, true, true, state.score);
    }
}

void confirm_depth_one_capture_vs_quiet(
    SerialRootConfirmationState& state, const MoveMetadata& best_metadata,
    const bool short_timed_root_research, const int shallow_root_margin) {
    struct QuietCandidate {
        int score = -kInfinity;
        MoveMetadata metadata{};
    };
    std::array<MoveMetadata, 3> candidates{};
    std::size_t candidate_count = 0;
    std::array<QuietCandidate, 2> quiet_candidates{};
    std::size_t quiet_count = 0;
    for (std::size_t index = 0; index < state.context.root_move_score_count; ++index) {
        const SearchContext::RootMoveScore& root_score =
            state.context.root_move_scores[index];
        // Nominates candidates for a deeper full-window comparison only;
        // scout scores never become authoritative directly.
        if (!short_timed_root_research && root_score.score < state.score - shallow_root_margin) {
            continue;
        }
        const MoveMetadata* const metadata = find_legal_move(state.legal_moves, root_score.move);
        if (metadata == nullptr || metadata->move == *state.result.best_move ||
            !is_quiet_non_checking_move(*metadata)) {
            continue;
        }
        QuietCandidate quiet{root_score.score, *metadata};
        if (quiet_count < quiet_candidates.size()) {
            quiet_candidates[quiet_count++] = quiet;
        } else if (root_score.score > quiet_candidates.back().score) {
            quiet_candidates.back() = quiet;
        } else {
            continue;
        }
        for (std::size_t quiet_index = quiet_count; quiet_index > 1; --quiet_index) {
            if (quiet_candidates[quiet_index - 2].score >=
                quiet_candidates[quiet_index - 1].score) {
                break;
            }
            std::swap(quiet_candidates[quiet_index - 2], quiet_candidates[quiet_index - 1]);
        }
    }

    candidates[candidate_count++] = best_metadata;
    for (std::size_t quiet_index = 0;
         quiet_index < quiet_count && candidate_count < candidates.size();
         ++quiet_index) {
        candidates[candidate_count++] = quiet_candidates[quiet_index].metadata;
    }
    if (quiet_count == 0) {
        return;
    }

    int extended_score = -kInfinity;
    std::optional<Move> extended_move;
    PrincipalVariation extended_pv;
    for (std::size_t index = 0; index < candidate_count; ++index) {
        ++state.context.stats.root_selective_candidates;
        const SearchContext::RootVerification verification =
            state.context.selectively_research_root_move(
                state.root, candidates[index], state.depth + 1);
        if (state.context.aborted) {
            break;
        }
        if (!verification.authoritative) {
            continue;
        }
        if (!extended_move.has_value() || verification.score > extended_score) {
            extended_score = verification.score;
            extended_move = candidates[index].move;
            extended_pv = verification.pv;
        }
    }
    // Refresh the selected candidate at nominal depth so shallow capture
    // horizon inflation and quiet escape scores are compared fairly.
    if (!extended_move.has_value() || state.context.aborted) {
        return;
    }
    const auto nominal = nominal_root_verification(state, *extended_move, state.depth);
    if (!nominal.has_value() || state.context.aborted) {
        return;
    }
    apply_confirmed_root_choice(
        state, *extended_move, nominal->score, nominal->pv,
        true, true, false, state.score);
}

void confirm_depth_one_quiet_vs_forcing(
    SerialRootConfirmationState& state, const MoveMetadata& best_metadata,
    const int shallow_root_margin) {
    const PositionFeatures root_features = state.root.position_features();
    const auto is_root_forcing_candidate = [&state, &root_features](const MoveMetadata& metadata) {
        if (is_forcing_move(metadata)) {
            return true;
        }
        if (!quiet_move_has_direct_forcing_target(root_features, metadata) ||
            !state.root.make_search_move(metadata)) {
            return false;
        }
        QuietForcingAfterView after_view;
        build_quiet_forcing_after_view(state.root, root_features.side_to_move, after_view);
        const bool forcing = quiet_move_is_forcing(
            root_features, state.root, after_view, metadata);
        (void)state.root.unmake_move();
        return forcing;
    };

    std::array<MoveMetadata, 4> candidates{};
    std::size_t candidate_count = 0;
    bool has_quiet_forcing_candidate = false;
    candidates[candidate_count++] = best_metadata;
    const auto append_candidates = [&](const bool quiet_only) {
        for (std::size_t index = 0;
             index < state.context.root_move_score_count &&
             candidate_count < candidates.size();
             ++index) {
            const SearchContext::RootMoveScore& root_score =
                state.context.root_move_scores[index];
            if (root_score.move == *state.result.best_move ||
                root_score.score < state.score - shallow_root_margin) {
                continue;
            }
            const MoveMetadata* const metadata =
                find_legal_move(state.legal_moves, root_score.move);
            if (metadata == nullptr) {
                continue;
            }
            const bool conventional_forcing = is_forcing_move(*metadata);
            if (quiet_only) {
                if (conventional_forcing || !is_root_forcing_candidate(*metadata)) {
                    continue;
                }
                has_quiet_forcing_candidate = true;
            } else if (!conventional_forcing) {
                continue;
            }
            candidates[candidate_count++] = *metadata;
        }
    };
    // Keep checks, captures, and promotions ahead of quiet-forcing checks.
    append_candidates(false);
    append_candidates(true);
    if (candidate_count <= 1) {
        return;
    }

    int extended_score = -kInfinity;
    std::optional<Move> extended_move;
    bool extended_forcing = false;
    bool estimated_candidate_used = false;
    PrincipalVariation extended_pv;
    const int confirmation_depth =
        has_quiet_forcing_candidate && state.limits.depth.has_value() ?
            state.depth + 2 : state.depth + 1;
    for (std::size_t index = 0; index < candidate_count; ++index) {
        ++state.context.stats.root_selective_candidates;
        const SearchContext::RootVerification verification =
            state.context.selectively_research_root_move(
                state.root, candidates[index], confirmation_depth);
        if (state.context.aborted) {
            break;
        }
        const bool usable_tactical_probe =
            verification.authoritative ||
            (state.limits.depth.has_value() && state.depth == 1 &&
             verification.line_complete);
        if (!usable_tactical_probe) {
            continue;
        }
        estimated_candidate_used = estimated_candidate_used || !verification.authoritative;
        const bool candidate_forcing = is_forcing_move(candidates[index]);
        if (!extended_move.has_value() || verification.score > extended_score ||
            (verification.score == extended_score && candidate_forcing && !extended_forcing)) {
            extended_score = verification.score;
            extended_move = candidates[index].move;
            extended_forcing = candidate_forcing;
            extended_pv = verification.pv;
        }
    }
    if (!extended_move.has_value() || state.context.aborted) {
        return;
    }
    const auto nominal = nominal_root_verification(
        state, *extended_move, state.depth,
        state.limits.depth.has_value() && state.depth == 1);
    if (!nominal.has_value() || state.context.aborted) {
        return;
    }
    state.root_authoritative = state.root_authoritative &&
        !estimated_candidate_used && nominal->authoritative;
    apply_confirmed_root_choice(
        state, *extended_move, nominal->score, nominal->pv,
        true, false, false, state.score);
}

// Guards depth-1 fixed-depth and short timed iterations against poisoned
// captures and missed nearby forcing alternatives.
void confirm_depth_one_root(SerialRootConfirmationState& state) {
    const bool shallow_root_research =
        (state.limits.depth.has_value() ||
         (state.limits.movetime.has_value() &&
          *state.limits.movetime <= kShortTimedSerialThreshold)) &&
        !state.limits.search_moves_specified;
    const bool short_timed_root_research =
        state.limits.movetime.has_value() &&
        *state.limits.movetime >= kShortTimedFallbackMinimum &&
        *state.limits.movetime <= kShortTimedSerialThreshold;
    const int shallow_root_margin =
        short_timed_root_research ? 50 : kRootSelectiveMargin;
    if (!shallow_root_research || state.depth != 1 || state.context.aborted ||
        !state.result.best_move.has_value() || mate_from_score(state.score).has_value()) {
        return;
    }
    const MoveMetadata* const best_metadata =
        find_legal_move(state.legal_moves, *state.result.best_move);
    if (best_metadata == nullptr) {
        return;
    }
    if (best_metadata->is_capture()) {
        confirm_depth_one_capture_vs_quiet(
            state, *best_metadata, short_timed_root_research, shallow_root_margin);
    } else if (is_quiet_non_checking_move(*best_metadata)) {
        confirm_depth_one_quiet_vs_forcing(state, *best_metadata, shallow_root_margin);
    }
}

// Re-searches near-tied quiet forcing moves one ply deeper at the diagnostic
// selective depth (depth 3) for explicit depth-limited runs.
void confirm_shallow_quiet_forcing_root(SerialRootConfirmationState& state) {
    if (!state.limits.depth.has_value() || state.limits.search_moves_specified ||
        state.depth != kRootSelectiveDepth || state.context.aborted ||
        !state.result.best_move.has_value() || mate_from_score(state.score).has_value()) {
        return;
    }
    const MoveMetadata* const best_metadata =
        find_legal_move(state.legal_moves, *state.result.best_move);
    if (best_metadata == nullptr || !is_quiet_non_checking_move(*best_metadata)) {
        return;
    }

    std::array<MoveMetadata, 3> candidates{};
    std::size_t candidate_count = 0;
    std::array<MoveMetadata, 3> forcing_candidates{};
    std::size_t forcing_count = 0;
    std::array<MoveMetadata, 3> quiet_candidates{};
    std::size_t quiet_count = 0;
    const PositionFeatures root_features = state.root.position_features();
    const auto is_forcing_quiet = [&state, &root_features](const MoveMetadata& metadata) {
        if (!state.root.make_search_move(metadata)) {
            return false;
        }
        QuietForcingAfterView after_view;
        build_quiet_forcing_after_view(state.root, root_features.side_to_move, after_view);
        const bool forcing = quiet_move_is_forcing(
            root_features, state.root, after_view, metadata);
        (void)state.root.unmake_move();
        return forcing;
    };
    for (std::size_t index = 0; index < state.context.root_move_score_count; ++index) {
        const SearchContext::RootMoveScore& root_score =
            state.context.root_move_scores[index];
        if (root_score.move == *state.result.best_move ||
            root_score.score < state.score - kRootSelectiveMargin) {
            continue;
        }
        const MoveMetadata* const metadata = find_legal_move(state.legal_moves, root_score.move);
        if (metadata != nullptr && is_quiet_non_checking_move(*metadata)) {
            if (is_forcing_quiet(*metadata)) {
                if (forcing_count < forcing_candidates.size()) {
                    forcing_candidates[forcing_count++] = *metadata;
                }
            } else if (quiet_count < quiet_candidates.size()) {
                quiet_candidates[quiet_count++] = *metadata;
            }
        }
    }
    const auto append_candidates = [&candidates, &candidate_count](
        const std::array<MoveMetadata, 3>& source, const std::size_t count) {
        for (std::size_t idx = 0; idx < count && candidate_count < candidates.size(); ++idx) {
            candidates[candidate_count++] = source[idx];
        }
    };
    append_candidates(forcing_candidates, forcing_count);
    append_candidates(quiet_candidates, quiet_count);

    const int shallow_score = state.score;
    for (std::size_t index = 0; index < candidate_count; ++index) {
        const MoveMetadata& candidate = candidates[index];
        ++state.context.stats.root_selective_candidates;
        const SearchContext::RootVerification verification =
            state.context.selectively_research_root_move(
                state.root, candidate, state.depth + 1);
        if (state.context.aborted) {
            break;
        }
        if (!verification.authoritative ||
            verification.score <= shallow_score + kRootSelectiveImprovement) {
            continue;
        }
        const auto nominal = nominal_root_verification(state, candidate.move, state.depth);
        if (!nominal.has_value()) {
            continue;
        }
        apply_confirmed_root_choice(
            state, candidate.move, nominal->score, nominal->pv,
            false, true, false, shallow_score);
        break;
    }
}

// Resolves near-tied quiet checks at a common full-window depth 4 horizon
// before refreshing the winning line at nominal depth 3.
void confirm_shallow_quiet_check_root(SerialRootConfirmationState& state) {
    if (!state.limits.depth.has_value() || state.limits.search_moves_specified ||
        state.depth != kRootSelectiveDepth || state.context.aborted ||
        !state.result.best_move.has_value() || state.root_score_snapshot.empty() ||
        mate_from_score(state.score).has_value()) {
        return;
    }
    const MoveMetadata* const best_metadata =
        find_legal_move(state.legal_moves, *state.result.best_move);
    if (best_metadata == nullptr || best_metadata->is_capture() ||
        !best_metadata->gives_check || best_metadata->move.promotion() != Promotion::none) {
        return;
    }

    std::vector<std::pair<int, MoveMetadata>> alternatives;
    for (const SearchContext::RootMoveScore& root_score : state.root_score_snapshot) {
        if (root_score.move == *state.result.best_move ||
            root_score.score < state.score - kRootSelectiveMargin) {
            continue;
        }
        const MoveMetadata* const metadata = find_legal_move(state.legal_moves, root_score.move);
        if (metadata == nullptr || metadata->is_capture() ||
            !metadata->gives_check || metadata->move.promotion() != Promotion::none) {
            continue;
        }
        alternatives.emplace_back(root_score.score, *metadata);
    }
    std::ranges::stable_sort(
        alternatives,
        [](const auto& left, const auto& right) {
            if (left.first != right.first) {
                return left.first > right.first;
            }
            return detail::move_tie_break_key(left.second.move) <
                detail::move_tie_break_key(right.second.move);
        });
    if (alternatives.size() > kMaximumRootCheckConfirmationCandidates) {
        alternatives.resize(kMaximumRootCheckConfirmationCandidates);
    }
    if (alternatives.empty()) {
        return;
    }

    int confirmed_score = -kInfinity;
    std::optional<Move> confirmed_move;
    PrincipalVariation confirmed_pv;
    ++state.context.stats.root_selective_candidates;
    const SearchContext::RootVerification incumbent_verification =
        state.context.selectively_research_root_move(
            state.root, *best_metadata, state.depth + 1);
    if (!state.context.aborted && incumbent_verification.authoritative) {
        confirmed_score = incumbent_verification.score;
        confirmed_move = best_metadata->move;
        confirmed_pv = incumbent_verification.pv;
    }
    for (const auto& [unused_shallow_score, candidate] : alternatives) {
        (void)unused_shallow_score;
        if (state.context.aborted) {
            break;
        }
        ++state.context.stats.root_selective_candidates;
        const SearchContext::RootVerification verification =
            state.context.selectively_research_root_move(
                state.root, candidate, state.depth + 1);
        if (state.context.aborted) {
            break;
        }
        if (!verification.authoritative) {
            continue;
        }
        if (!confirmed_move.has_value() || verification.score > confirmed_score) {
            confirmed_score = verification.score;
            confirmed_move = candidate.move;
            confirmed_pv = verification.pv;
        }
    }
    if (state.context.aborted || !confirmed_move.has_value()) {
        return;
    }
    const auto nominal = nominal_root_verification(state, *confirmed_move, state.depth);
    if (state.context.aborted || !nominal.has_value()) {
        return;
    }
    apply_confirmed_root_choice(
        state, *confirmed_move, nominal->score, nominal->pv,
        true, true, true, state.score);
}

[[nodiscard]] std::vector<std::pair<int, MoveMetadata>> collect_king_escape_candidates(
    SerialRootConfirmationState& state, const PositionFeatures& root_features,
    const std::size_t own_side) {
    std::vector<std::pair<int, MoveMetadata>> candidates;
    for (const SearchContext::RootMoveScore& root_score : state.root_score_snapshot) {
        if (root_score.move == *state.result.best_move) {
            continue;
        }
        const MoveMetadata* const metadata = find_legal_move(state.legal_moves, root_score.move);
        if (metadata == nullptr || metadata->moving_piece != PieceType::king ||
            !is_quiet_non_checking_move(*metadata)) {
            continue;
        }
        if (!state.root.make_search_move(*metadata)) {
            continue;
        }
        const PositionFeatures after_features = state.root.position_features();
        (void)state.root.unmake_move();
        if (after_features.king_zone_attacks[own_side] <
            root_features.king_zone_attacks[own_side]) {
            candidates.emplace_back(root_score.score, *metadata);
        }
    }
    std::ranges::stable_sort(
        candidates,
        [](const auto& left, const auto& right) { return left.first > right.first; });
    if (candidates.size() > kMaximumRootKingSafetyCandidates) {
        candidates.resize(kMaximumRootKingSafetyCandidates);
    }
    return candidates;
}

struct ConfirmedKingEscapeSelection {
    Move move{};
    bool from_estimate = false;
    bool valid = false;
};

[[nodiscard]] ConfirmedKingEscapeSelection evaluate_king_escape_candidates(
    SerialRootConfirmationState& state, const MoveMetadata& best_metadata,
    const SearchContext::RootVerification& best_verification,
    const std::vector<std::pair<int, MoveMetadata>>& defensive_candidates) {
    int selected_score = best_verification.score;
    Move selected_move = best_metadata.move;
    bool found_escape_estimate = false;
    int escape_estimate_score = -kInfinity;

    for (const auto& [unused_shallow_score, candidate] : defensive_candidates) {
        (void)unused_shallow_score;
        if (state.context.aborted) {
            break;
        }
        ++state.context.stats.root_selective_candidates;
        const SearchContext::RootVerification verification =
            state.context.selectively_research_root_move(
                state.root, candidate, kRootKingSafetySelectiveDepth);
        if (state.context.aborted) {
            break;
        }
        if (best_verification.authoritative) {
            if (!verification.authoritative) {
                continue;
            }
            if (verification.score > selected_score ||
                verification.score >= best_verification.score - kRootKingSafetyTieMargin) {
                selected_score = verification.score;
                selected_move = candidate.move;
            }
        } else {
            // Without a proven incumbent score, let any completed non-losing
            // king escape compete rather than letting an estimate veto it.
            if (!verification.line_complete || verification.proves_losing_mate()) {
                continue;
            }
            if (!found_escape_estimate || verification.score > escape_estimate_score) {
                found_escape_estimate = true;
                escape_estimate_score = verification.score;
                selected_move = candidate.move;
            }
        }
    }

    const bool from_estimate = !best_verification.authoritative && found_escape_estimate;
    const bool valid = !state.context.aborted &&
        (best_verification.authoritative || from_estimate);
    return ConfirmedKingEscapeSelection{selected_move, from_estimate, valid};
}

// Confirms quiet king escapes that shed king-zone pressure against a shallow
// depth-3 non-forcing incumbent before publishing the fixed-depth result.
void confirm_shallow_king_safety_root(SerialRootConfirmationState& state) {
    if (!state.limits.depth.has_value() ||
        *state.limits.depth != kRootSelectiveDepth ||
        state.depth != kRootSelectiveDepth ||
        state.limits.search_moves_specified || state.context.aborted ||
        !state.result.best_move.has_value() || state.root_score_snapshot.empty() ||
        state.root.in_check() || mate_from_score(state.score).has_value()) {
        return;
    }
    const MoveMetadata* const best_metadata =
        find_legal_move(state.legal_moves, *state.result.best_move);
    const PositionFeatures root_features = state.root.position_features();
    const std::size_t own_side = state.root.side_to_move() == Color::white ? 0U : 1U;
    if (best_metadata == nullptr || !is_quiet_non_checking_move(*best_metadata) ||
        root_features.game_phase < 8 || root_features.fullmove_number <= 10 ||
        root_features.king_zone_attacks[own_side] == 0) {
        return;
    }

    const auto defensive_candidates =
        collect_king_escape_candidates(state, root_features, own_side);
    if (defensive_candidates.empty()) {
        return;
    }

    ++state.context.stats.king_safety_extensions;
    ++state.context.stats.root_selective_candidates;
    const SearchContext::RootVerification best_verification =
        state.context.selectively_research_root_move(
            state.root, *best_metadata, kRootKingSafetySelectiveDepth);
    if (state.context.aborted ||
        (!best_verification.authoritative && !best_verification.line_complete)) {
        return;
    }

    const ConfirmedKingEscapeSelection selection = evaluate_king_escape_candidates(
        state, *best_metadata, best_verification, defensive_candidates);
    if (!selection.valid) {
        return;
    }
    const auto nominal = nominal_root_verification(
        state, selection.move, state.depth, selection.from_estimate);
    if (!nominal.has_value()) {
        return;
    }
    const bool nominal_score_usable = nominal->authoritative ||
        (selection.from_estimate && nominal->line_complete);
    if (selection.from_estimate || !nominal->authoritative) {
        state.root_authoritative = false;
    }
    if (!nominal_score_usable || state.context.aborted) {
        return;
    }
    apply_confirmed_root_choice(
        state, selection.move, nominal->score, nominal->pv,
        true, true, true, state.result.score_cp);
}


} // namespace

void run_shallow_root_confirmations(SerialRootConfirmationState& state) {
    confirm_shallow_mixed_forcing_root(state);
    confirm_depth_one_root(state);
    confirm_shallow_quiet_forcing_root(state);
    confirm_shallow_quiet_check_root(state);
    confirm_shallow_king_safety_root(state);
}

} // namespace koi::detail
