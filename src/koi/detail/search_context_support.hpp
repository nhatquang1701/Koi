#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>

#include "koi/game_state.hpp"

namespace koi::detail {

[[nodiscard]] inline const MoveMetadata* find_legal_move(
    const MoveMetadataList& legal_moves, const Move move) noexcept {
    const auto it = std::ranges::find(legal_moves, move, &MoveMetadata::move);
    return it != legal_moves.end() ? &*it : nullptr;
}

[[nodiscard]] inline const MoveMetadata* find_legal_move(
    const MoveMetadataList& legal_moves, const std::optional<Move>& move) noexcept {
    return move.has_value() ? find_legal_move(legal_moves, *move) : nullptr;
}

[[nodiscard]] constexpr bool is_forcing_move(const MoveMetadata& metadata) noexcept {
    return metadata.is_capture() || metadata.gives_check ||
        metadata.move.promotion() != Promotion::none;
}

[[nodiscard]] constexpr bool is_quiet_non_checking_move(const MoveMetadata& metadata) noexcept {
    return !metadata.is_capture() && !metadata.gives_check &&
        metadata.move.promotion() == Promotion::none;
}

static_assert([]() constexpr {
    MoveMetadata quiet{};
    quiet.move = Move{Square::from_index(12), Square::from_index(28)};
    quiet.kind = MoveKind::quiet;
    MoveMetadata capture = quiet;
    capture.kind = MoveKind::capture;
    MoveMetadata check = quiet;
    check.gives_check = true;
    MoveMetadata promo = quiet;
    promo.move = Move{Square::from_index(48), Square::from_index(56), Promotion::queen};
    return !is_forcing_move(quiet) && is_quiet_non_checking_move(quiet) &&
           is_forcing_move(capture) && !is_quiet_non_checking_move(capture) &&
           is_forcing_move(check) && !is_quiet_non_checking_move(check) &&
           is_forcing_move(promo) && !is_quiet_non_checking_move(promo);
}(), "is_forcing_move and is_quiet_non_checking_move must be exact complements");

[[nodiscard]] int piece_value(PieceType type) noexcept;

[[nodiscard]] bool quiet_move_is_forcing(const PositionFeatures& before,
                                         const PositionFeatures& after_features,
                                         const MoveMetadata& metadata);

// Compact after-move view for the quiet forcing probe.  It carries only the
// child fields quiet_move_is_forcing() consumes, built directly from the
// native position bitboards, so LMR candidates that are pruned before
// evaluation do not pay for a full PositionFeatures snapshot.
struct QuietForcingAfterView {
    // Post-move occupancy from the maintained bitboards.  Zero marks an
    // unbuilt view (or a native position with no pieces), which makes the
    // compact probe fall back to the full-features decision.
    std::uint64_t occupied = 0;
    std::uint64_t enemy_pieces = 0;
    std::uint64_t enemy_pawns = 0;
    std::uint64_t enemy_rooks_queens = 0;
    std::uint64_t enemy_non_king = 0;
    std::uint64_t enemy_major_or_minor = 0;
    // Union of the mover's piece attacks with post-move occupancy; equals
    // PositionFeatures::attacked_squares[own].
    std::uint64_t own_attacked_squares = 0;
    // Equals PositionFeatures::king_zone_attacks[enemy].
    std::uint8_t enemy_king_zone_attacks = 0;
};

// Builds the compact view for the child position reached by a quiet move of
// `mover`.  Uses the same attack tables and post-move occupancy as the full
// feature extraction, so every field matches the corresponding
// PositionFeatures field bit for bit.
void build_quiet_forcing_after_view(const GameState& after, Color mover,
                                    QuietForcingAfterView& out) noexcept;

// Compact twin of quiet_move_is_forcing(before, after_features, metadata):
// decides from a prebuilt view instead of a full child snapshot.  The
// metadata guard, king-zone comparison, attacked-piece scan, newly-attacked
// scan, and passed-pawn branch run in the same order and visit the same
// squares, so the returned bool is identical.  A view with occupied == 0
// falls back to the full-features path, preserving the board-scanning
// behavior for hand-built fixtures.
[[nodiscard]] bool quiet_move_is_forcing(const PositionFeatures& before,
                                         const GameState& after_state,
                                         const QuietForcingAfterView& after_view,
                                         const MoveMetadata& metadata);

[[nodiscard]] bool quiet_move_has_direct_forcing_target(
    const PositionFeatures& before, const MoveMetadata& metadata);

[[nodiscard]] bool quiet_move_has_king_ring_target(
    const PositionFeatures& before, const MoveMetadata& metadata);

[[nodiscard]] bool quiet_move_has_pawn_break_target(
    const MoveMetadata& metadata) noexcept;

[[nodiscard]] bool narrow_deep_quiet_check_candidate(
    GameState& state, const MoveMetadata& metadata);

[[nodiscard]] bool root_move_exposes_immediate_check(
    const GameState& root, const MoveMetadata& metadata) noexcept;

} // namespace koi::detail
