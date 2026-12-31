#include "koi/detail/root_fallback.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <mutex>
#include <optional>
#include <span>
#include <utility>

#include "koi/detail/search_context_support.hpp"
#include "koi/detail/static_exchange.hpp"
#include "koi/evaluator.hpp"
#include "koi/time_manager.hpp"

namespace koi::detail {

namespace {

constexpr int kEmergencyKingEscapeSafetyMargin = 650;
constexpr int kEmergencyKingZoneAttackWeight = 400;
constexpr int kEmergencyKingCaptureRisk = 160;
constexpr int kEmergencyQuietForcingMargin = 200;
// A narrow check can look artificially dominant in the bounded fallback
// because its small evasion set lets the one-ply oracle see the same tactical
// resource repeatedly.  Allow a sound, non-hanging major-piece check with a
// larger evasion set to displace that narrow check when the raw scores are
// still close.  This remains local to an interrupted root; completed search
// keeps the normal score ordering.
constexpr int kEmergencyBroadCheckReplacementMargin = 400;
constexpr int kEmergencySafeCaptureTieMargin = 32;
constexpr int kEmergencySafeExchangeTieMargin = 80;
// In an interrupted root, an irreversible quiet pawn push that leaves an
// immediate checking resource is more dangerous than a similarly scored
// piece move. Keep this discount local to the unsafe fallback ranking; normal
// completed search and ordinary pawn evaluation are unchanged.
constexpr int kEmergencyUnsafePawnQuietPenalty = 75;
constexpr std::size_t kMaximumEmergencyForcingCheckEvasions = 3;
constexpr std::size_t kMaximumEmergencyQuietForcingResearches = 16;
constexpr std::size_t kMaximumEmergencyRootEvasionReplies = 6;

[[nodiscard]] constexpr bool is_safe_short_capture(const MoveMetadata& metadata) noexcept {
    return metadata.is_capture() && metadata.see_computed && metadata.see_score >= 0;
}

[[nodiscard]] constexpr bool is_safe_material_capture(const MoveMetadata& metadata) noexcept {
    return is_safe_short_capture(metadata) &&
        metadata.captured_piece != PieceType::pawn;
}

[[nodiscard]] constexpr bool is_safe_equal_non_pawn_exchange(const MoveMetadata& metadata) noexcept {
    return is_safe_short_capture(metadata) && metadata.moving_piece != PieceType::pawn &&
        metadata.captured_piece == metadata.moving_piece &&
        metadata.captured_piece != PieceType::none;
}

static_assert([]() constexpr -> bool {
    MoveMetadata safe_knight_cap{};
    safe_knight_cap.kind = MoveKind::capture;
    safe_knight_cap.moving_piece = PieceType::knight;
    safe_knight_cap.captured_piece = PieceType::knight;
    safe_knight_cap.see_computed = true;
    safe_knight_cap.see_score = 0;

    MoveMetadata unsafe_cap = safe_knight_cap;
    unsafe_cap.see_score = -50;

    MoveMetadata uncomputed_cap = safe_knight_cap;
    uncomputed_cap.see_computed = false;

    MoveMetadata pawn_cap = safe_knight_cap;
    pawn_cap.moving_piece = PieceType::pawn;
    pawn_cap.captured_piece = PieceType::pawn;

    MoveMetadata unequal_cap = safe_knight_cap;
    unequal_cap.captured_piece = PieceType::rook;

    return is_safe_short_capture(safe_knight_cap) &&
        !is_safe_short_capture(unsafe_cap) &&
        !is_safe_short_capture(uncomputed_cap) &&
        is_safe_material_capture(safe_knight_cap) &&
        !is_safe_material_capture(pawn_cap) &&
        is_safe_equal_non_pawn_exchange(safe_knight_cap) &&
        !is_safe_equal_non_pawn_exchange(pawn_cap) &&
        !is_safe_equal_non_pawn_exchange(unequal_cap);
}());

[[nodiscard]] bool quiet_move_leaves_safe_capture(
    const MoveMetadata& candidate, const MoveMetadataList& opponent_moves) noexcept {
    if (!is_quiet_non_checking_move(candidate)) {
        return false;
    }
    return std::ranges::any_of(opponent_moves,
                               [&candidate](const MoveMetadata& opponent_move) {
                           if (!opponent_move.is_capture() || !opponent_move.see_computed ||
                               opponent_move.see_score < 0) {
                               return false;
                           }
                           return opponent_move.move.to() == candidate.move.to() ||
                               opponent_move.captured_piece != PieceType::pawn;
                       });
}

} // namespace

bool FallbackControl::interrupted() const noexcept {
    if (stop_requested != nullptr && stop_requested->load(std::memory_order_relaxed)) {
        return true;
    }
    return time_manager != nullptr && time_manager->should_stop(0);
}

namespace {

int apply_claimable_draw_option(const GameState& state, const Color root_color,
                                const int score) noexcept {
    // Preserve the interruption sentinel: it is control flow, not a chess
    // score that can be replaced by the draw option.
    if (score <= -kInfinity || !state.is_claimable_draw()) {
        return score;
    }
    return state.side_to_move() == root_color ?
        std::max(0, score) : std::min(0, score);
}

int short_fallback_evaluate(const Evaluator& evaluator, const GameState& state,
                            const Color root_color, std::mutex* evaluator_mutex) {
    int score = 0;
    if (evaluator_mutex != nullptr) {
        std::lock_guard lock(*evaluator_mutex);
        score = evaluator.evaluate(state, root_color);
    } else {
        score = evaluator.evaluate(state, root_color);
    }
    return apply_claimable_draw_option(state, root_color, score);
}

// Emergency scanners evaluate a position from the original root's
// perspective, while the side to move changes after every copied move.  Keep
// terminal ordering in one place: a no-legal-move mate must win over a rule
// draw, and a stalemate must remain neutral.  Returning nullopt means the
// position is live and not currently draw-terminated.
std::optional<int> fallback_terminal_or_draw_score(
    const GameState& state, const Color root_color, const int mate_distance) {
    if (!state.has_legal_move()) {
        if (!state.in_check()) {
            return 0;
        }
        return state.side_to_move() == root_color ?
            -kMateScore + mate_distance : kMateScore - mate_distance;
    }
    // Claimable draws are not terminal: the emergency scanner must continue
    // through legal moves and let the side to move choose the zero option.
    if (state.is_forced_draw()) {
        return 0;
    }
    return std::nullopt;
}

std::optional<int> emergency_king_escape_risk(
    const bool root_in_check, const Color root_color,
    const MoveMetadata& metadata, const GameState& after_move) noexcept {
    if (!root_in_check || metadata.moving_piece != PieceType::king) {
        return std::nullopt;
    }

    const std::size_t side = root_color == Color::white ? 0U : 1U;
    const auto features = after_move.position_features();
    return static_cast<int>(features.king_zone_attacks[side]) *
            kEmergencyKingZoneAttackWeight +
        (metadata.is_capture() ? kEmergencyKingCaptureRisk : 0);
}

int quiet_forcing_fallback_score(
    const GameState& after_move, const Color root_color,
    const Evaluator& evaluator, std::mutex* evaluator_mutex,
    const FallbackControl* control = nullptr) {
    if (control != nullptr && control->interrupted()) {
        return -kInfinity;
    }
    if (const auto terminal = fallback_terminal_or_draw_score(
            after_move, root_color, 1); terminal.has_value()) {
        return *terminal;
    }
    MoveMetadataList opponent_moves;
    after_move.legal_moves_with_metadata(opponent_moves, false, false);
    if (opponent_moves.empty()) {
        // after_move is the position immediately after the root candidate,
        // so no legal reply while in check means the root side delivered
        // mate, not that it was mated.
        return after_move.in_check() ? kMateScore - 1 : 0;
    }

    int worst_score = kInfinity;
    bool found_reply = false;
    for (const MoveMetadata& opponent_move : opponent_moves) {
        if (control != nullptr && control->interrupted()) {
            return -kInfinity;
        }
        GameState after_opponent = after_move;
        if (!after_opponent.make_search_move(opponent_move)) {
            continue;
        }

        if (const auto terminal = fallback_terminal_or_draw_score(
                after_opponent, root_color, 2); terminal.has_value()) {
            worst_score = std::min(worst_score, *terminal);
            found_reply = true;
            continue;
        }

        MoveMetadataList responses;
        after_opponent.legal_moves_with_metadata(responses, false, false);
        if (responses.empty()) {
            worst_score = std::min(
                worst_score, after_opponent.in_check() ? -kMateScore + 2 : 0);
            found_reply = true;
            continue;
        }

        // The root side may already be able to claim a draw after the
        // opponent's reply.  That claim is a real zero-valued response and
        // must compete with the legal continuations below; otherwise a
        // short fallback can incorrectly treat an all-losing response set as
        // an interruption sentinel and let the opponent's minimization hide
        // the draw option.
        int best_response_score = after_opponent.is_claimable_draw() ? 0 : -kInfinity;
        for (const MoveMetadata& response : responses) {
            if (control != nullptr && control->interrupted()) {
                return -kInfinity;
            }
            GameState after_response = after_opponent;
            if (!after_response.make_search_move(response)) {
                continue;
            }
            if (const auto terminal = fallback_terminal_or_draw_score(
                    after_response, root_color, 2); terminal.has_value()) {
                best_response_score = std::max(best_response_score, *terminal);
                continue;
            }
            best_response_score = std::max(
                best_response_score,
                short_fallback_evaluate(evaluator, after_response,
                                        root_color, evaluator_mutex));
        }
        if (best_response_score > -kInfinity) {
            worst_score = std::min(worst_score, best_response_score);
            found_reply = true;
        }
    }
    return apply_claimable_draw_option(
        after_move, root_color, found_reply ? worst_score : -kInfinity);
}

int checked_root_fallback_score(
    const GameState& after_check, const Color root_color,
    const Evaluator& evaluator, std::mutex* evaluator_mutex,
    const FallbackControl* control = nullptr) {
    if (control != nullptr && control->interrupted()) {
        return -kInfinity;
    }
    if (const auto terminal = fallback_terminal_or_draw_score(
            after_check, root_color, 1); terminal.has_value()) {
        return *terminal;
    }
    MoveMetadataList evasions;
    after_check.legal_moves_with_metadata(evasions, false, false);
    if (evasions.empty()) {
        return after_check.in_check() ? kMateScore - 1 : 0;
    }

    int worst_evasion_score = kInfinity;
    bool found_evasion = false;
    for (const MoveMetadata& evasion : evasions) {
        if (control != nullptr && control->interrupted()) {
            return -kInfinity;
        }
        GameState after_evasion = after_check;
        if (!after_evasion.make_search_move(evasion)) {
            continue;
        }
        if (const auto terminal = fallback_terminal_or_draw_score(
                after_evasion, root_color, 2); terminal.has_value()) {
            worst_evasion_score = std::min(worst_evasion_score, *terminal);
            found_evasion = true;
            continue;
        }
        // A static score immediately after the evasion rewards a checking
        // move even when the checked side's reply leaves a quiet, strong
        // continuation for the original side.  Give the original side one
        // bounded reply after every legal evasion before comparing checking
        // root candidates.  This remains confined to the emergency short
        // fallback; the normal search and qsearch retain their usual depth.
        MoveMetadataList replies;
        after_evasion.legal_moves_with_metadata(replies, false, false);
        if (replies.empty()) {
            worst_evasion_score = std::min(
                worst_evasion_score,
                after_evasion.in_check() ? -kMateScore + 2 : 0);
            found_evasion = true;
            continue;
        }

        int best_reply_score = short_fallback_evaluate(
            evaluator, after_evasion, root_color, evaluator_mutex);
        for (const MoveMetadata& reply : replies) {
            if (control != nullptr && control->interrupted()) {
                return -kInfinity;
            }
            GameState after_reply = after_evasion;
            if (!after_reply.make_search_move(reply)) {
                continue;
            }
            if (const auto terminal = fallback_terminal_or_draw_score(
                    after_reply, root_color, 2); terminal.has_value()) {
                best_reply_score = std::max(best_reply_score, *terminal);
                continue;
            }
            int reply_score = short_fallback_evaluate(
                evaluator, after_reply, root_color, evaluator_mutex);
            if (after_reply.in_check() && !after_reply.has_legal_move()) {
                reply_score = kMateScore - 2;
            }
            best_reply_score = std::max(best_reply_score, reply_score);
        }
        worst_evasion_score = std::min(worst_evasion_score, best_reply_score);
        found_evasion = true;
    }
    return apply_claimable_draw_option(
        after_check, root_color, found_evasion ? worst_evasion_score : -kInfinity);
}

bool hanging_major_piece_check(const GameState& after_check,
                               const MoveMetadata& checking_move) noexcept {
    if (!after_check.in_check() ||
        (checking_move.moving_piece != PieceType::queen &&
         checking_move.moving_piece != PieceType::rook)) {
        return false;
    }
    MoveMetadataList evasions;
    after_check.legal_moves_with_metadata(evasions, false, false);
    return std::ranges::any_of(evasions,
                               [&checking_move](const MoveMetadata& evasion) {
                           return evasion.is_capture() &&
                               evasion.move.to() == checking_move.move.to();
                       });
}

int shallow_checked_root_fallback_score(
    const GameState& after_check, const MoveMetadata& checking_move,
    const Color root_color,
    const Evaluator& evaluator, std::mutex* evaluator_mutex,
    const FallbackControl* control = nullptr) {
    if (control != nullptr && control->interrupted()) {
        return -kInfinity;
    }
    if (const auto terminal = fallback_terminal_or_draw_score(
            after_check, root_color, 1); terminal.has_value()) {
        return *terminal;
    }
    MoveMetadataList evasions;
    after_check.legal_moves_with_metadata(evasions, false, false);
    if (evasions.empty()) {
        return after_check.in_check() ? kMateScore - 1 : 0;
    }

    // The checking move has just been made by the root side, so every
    // evasion belongs to the opponent.  Select the worst root-perspective
    // result, not the best one; using max here lets one attractive evasion
    // hide a stronger defensive answer and makes a shallow check look
    // artificially decisive.
    int worst_evasion_score = kInfinity;
    bool found_evasion = false;
    for (const MoveMetadata& evasion : evasions) {
        if (control != nullptr && control->interrupted()) {
            return -kInfinity;
        }
        GameState after_evasion = after_check;
        if (!after_evasion.make_search_move(evasion)) {
            continue;
        }
        if (const auto terminal = fallback_terminal_or_draw_score(
                after_evasion, root_color, 2); terminal.has_value()) {
            worst_evasion_score = std::min(worst_evasion_score, *terminal);
            found_evasion = true;
            continue;
        }
        int evasion_score = short_fallback_evaluate(
            evaluator, after_evasion, root_color, evaluator_mutex);
        const bool captures_checking_piece = evasion.is_capture() &&
            evasion.move.to() == checking_move.move.to();
        const bool valuable_hanging_checker = captures_checking_piece &&
            (checking_move.moving_piece == PieceType::queen ||
             checking_move.moving_piece == PieceType::rook);
        if (valuable_hanging_checker) {
            // A checking queen/rook that can be taken safely is not a useful
            // emergency candidate. Keep a genuine mate-in-one sacrifice
            // available, but make a plainly hanging checker lose its tie
            // against quiet defensive moves.
            evasion_score = std::min(evasion_score, -3'000);
        }
        if (after_evasion.in_check() && !after_evasion.has_legal_move()) {
            // The root side is to move after the opponent's evasion.  If
            // that evasion also checks the root and leaves no legal move,
            // the original checking candidate has been refuted by mate.
            evasion_score = -kMateScore + 2;
        }
        worst_evasion_score = std::min(worst_evasion_score, evasion_score);
        found_evasion = true;
    }
    return apply_claimable_draw_option(
        after_check, root_color, found_evasion ? worst_evasion_score : -kInfinity);
}

int forcing_reply_fallback_score(const GameState& after_forcing_reply,
                                 Color root_color, const Evaluator& evaluator,
                                 std::mutex* evaluator_mutex,
                                 PieceType captured_piece,
                                 const FallbackControl* control);

int king_evasion_fallback_score(
    const GameState& after_evasion, const Color root_color,
    const Evaluator& evaluator, std::mutex* evaluator_mutex,
    const bool is_capture,
    const FallbackControl* control = nullptr) {
    // This helper is evaluated from Koi's perspective after the opponent has
    // checked. Do not reuse shallow_checked_root_fallback_score here: that
    // helper intentionally penalizes a capturable *root* checker, whereas a
    // capturable opponent checker is favorable to Koi.
    if (control != nullptr && control->interrupted()) {
        return -kInfinity;
    }
    if (const auto terminal = fallback_terminal_or_draw_score(
            after_evasion, root_color, 2); terminal.has_value()) {
        return *terminal;
    }

    const PositionFeatures evasion_features = after_evasion.position_features();
    const std::size_t root_side = root_color == Color::white ? 0U : 1U;
    const int king_exposure_penalty =
        static_cast<int>(evasion_features.king_zone_attacks[root_side]) *
            kEmergencyKingZoneAttackWeight +
        (is_capture ? kEmergencyKingCaptureRisk : 0);
    const int static_score = short_fallback_evaluate(
        evaluator, after_evasion, root_color, evaluator_mutex) - king_exposure_penalty;
    int worst_score = kInfinity;
    bool found_check = false;
    MoveMetadataList opponent_moves;
    after_evasion.legal_moves_with_metadata(
        opponent_moves, true, false, CheckFlagMode::all_moves);
    for (const MoveMetadata& opponent_move : opponent_moves) {
        if (!is_forcing_move(opponent_move)) {
            continue;
        }
        if (control != nullptr && control->interrupted()) {
            return -kInfinity;
        }
        GameState after_check = after_evasion;
        if (!after_check.make_search_move(opponent_move)) {
            continue;
        }
        if (const auto terminal = fallback_terminal_or_draw_score(
                after_check, root_color, 1); terminal.has_value()) {
            found_check = true;
            worst_score = std::min(worst_score, *terminal);
            continue;
        }
        if (!opponent_move.gives_check) {
            const int forcing_score = forcing_reply_fallback_score(
                after_check, root_color, evaluator, evaluator_mutex,
                opponent_move.captured_piece, control);
            if (forcing_score <= -kInfinity) {
                return -kInfinity;
            }
            found_check = true;
            worst_score = std::min(worst_score, forcing_score);
            continue;
        }
        found_check = true;
        MoveMetadataList evasions;
        after_check.legal_moves_with_metadata(evasions, false, false);
        if (evasions.empty()) {
            const int check_score = after_check.in_check() ? -kMateScore + 1 : 0;
            worst_score = std::min(worst_score, check_score);
            continue;
        }
        int best_evasion_score = -kInfinity;
        for (const MoveMetadata& evasion : evasions) {
            if (control != nullptr && control->interrupted()) {
                return -kInfinity;
            }
            GameState after_check_evasion = after_check;
            if (!after_check_evasion.make_search_move(evasion)) {
                continue;
            }
            int evasion_score = 0;
            if (const auto terminal = fallback_terminal_or_draw_score(
                    after_check_evasion, root_color, 2); terminal.has_value()) {
                evasion_score = *terminal;
            } else {
                evasion_score = short_fallback_evaluate(
                    evaluator, after_check_evasion, root_color, evaluator_mutex);
            }
            best_evasion_score = std::max(best_evasion_score, evasion_score);
        }
        // A king move that leaves the opponent a check with only one or two
        // legal answers is usually a confinement/continuation trap.  The
        // emergency scanner cannot afford a full mate search here, so charge
        // a bounded pressure penalty for a very narrow evasion set.  Normal
        // completed search is unaffected and still evaluates the position at
        // its ordinary depth.
        const int confinement_penalty = evasions.size() == 1 ? 900 :
            (evasions.size() == 2 ? 250 : 0);
        const int check_score = best_evasion_score - confinement_penalty;
        if (check_score <= -kInfinity) {
            return -kInfinity;
        }
        worst_score = std::min(worst_score, check_score);
    }
    return apply_claimable_draw_option(
        after_evasion, root_color,
        found_check ? worst_score - king_exposure_penalty : static_score);
}

int checked_reply_fallback_score(const GameState& after_check, const Color root_color,
                                 const Evaluator& evaluator,
                                 std::mutex* evaluator_mutex,
                                 const FallbackControl* control = nullptr) {
    if (control != nullptr && control->interrupted()) {
        return -kInfinity;
    }
    if (const auto terminal = fallback_terminal_or_draw_score(
            after_check, root_color, 2); terminal.has_value()) {
        return *terminal;
    }
    MoveMetadataList evasions;
    after_check.legal_moves_with_metadata(evasions, false, false);
    if (evasions.empty()) {
        return after_check.in_check() ? -kMateScore + 2 : 0;
    }

    int best_evasion_score = -kInfinity;
    for (const MoveMetadata& evasion : evasions) {
        if (control != nullptr && control->interrupted()) {
            return -kInfinity;
        }
        GameState after_evasion = after_check;
        if (!after_evasion.make_search_move(evasion)) {
            continue;
        }

        const auto evasion_terminal = fallback_terminal_or_draw_score(
            after_evasion, root_color, 2);
        if (evasion_terminal.has_value()) {
            best_evasion_score = std::max(best_evasion_score, *evasion_terminal);
            continue;
        }
        int evasion_score = short_fallback_evaluate(
            evaluator, after_evasion, root_color, evaluator_mutex);
        if (after_evasion.in_check()) {
            if (!after_evasion.has_legal_move()) {
                evasion_score = kMateScore - 2;
            }
        } else {
            MoveMetadataList opponent_moves;
            after_evasion.legal_moves_with_metadata(
                opponent_moves, true, false, CheckFlagMode::all_moves);
            for (const MoveMetadata& opponent_move : opponent_moves) {
                if (control != nullptr && control->interrupted()) {
                    return -kInfinity;
                }
                if (!is_forcing_move(opponent_move)) {
                    continue;
                }
                GameState after_forcing_reply = after_evasion;
                if (!after_forcing_reply.make_search_move(opponent_move)) {
                    continue;
                }
                const auto forcing_terminal = fallback_terminal_or_draw_score(
                    after_forcing_reply, root_color, 2);
                const int forcing_score = forcing_terminal.has_value() ? *forcing_terminal :
                    forcing_reply_fallback_score(
                        after_forcing_reply, root_color, evaluator, evaluator_mutex,
                        opponent_move.captured_piece, control);
                evasion_score = std::min(evasion_score, forcing_score);
            }
        }
        best_evasion_score = std::max(best_evasion_score, evasion_score);
    }
    return apply_claimable_draw_option(after_check, root_color, best_evasion_score);
}

int root_evasion_fallback_score(
    const GameState& after_evasion, const Color root_color,
    const Evaluator& evaluator, std::mutex* evaluator_mutex,
    const FallbackControl* control = nullptr) {
    // This helper is entered after the root side has answered an initial
    // check, so the opponent is to move.  `checked_reply_fallback_score()`
    // has the opposite contract: it expects the side to move to be in check.
    // Keep the minimax direction explicit here so a non-king evasion is not
    // accidentally evaluated as though it were itself a checked position.
    if (control != nullptr && control->interrupted()) {
        return -kInfinity;
    }
    if (const auto terminal = fallback_terminal_or_draw_score(
            after_evasion, root_color, 2); terminal.has_value()) {
        return *terminal;
    }

    MoveMetadataList opponent_moves;
    after_evasion.legal_moves_with_metadata(
        opponent_moves, true, false, CheckFlagMode::all_moves);
    if (opponent_moves.empty()) {
        return after_evasion.in_check() ? kMateScore - 2 : 0;
    }

    int score = short_fallback_evaluate(
        evaluator, after_evasion, root_color, evaluator_mutex);
    std::size_t examined_forcing_replies = 0;
    for (const MoveMetadata& opponent_move : opponent_moves) {
        if (!is_forcing_move(opponent_move)) {
            continue;
        }
        if (control == nullptr && examined_forcing_replies++ >=
                kMaximumEmergencyRootEvasionReplies) {
            // The no-control form is used after a very short deadline, where
            // completion matters more than exhaustive emergency scanning.
            // Keep that path bounded even if the opponent has a wide forcing
            // move set.
            break;
        }
        if (control != nullptr && control->interrupted()) {
            return -kInfinity;
        }
        GameState after_forcing = after_evasion;
        if (!after_forcing.make_search_move(opponent_move)) {
            continue;
        }
        const auto forcing_terminal = fallback_terminal_or_draw_score(
            after_forcing, root_color, 2);
        const int forcing_score = forcing_terminal.has_value() ? *forcing_terminal :
            (opponent_move.gives_check ?
                checked_reply_fallback_score(
                    after_forcing, root_color, evaluator, evaluator_mutex, control) :
                forcing_reply_fallback_score(
                    after_forcing, root_color, evaluator, evaluator_mutex,
                    opponent_move.captured_piece, control));
        if (forcing_score <= -kInfinity) {
            return -kInfinity;
        }
        score = std::min(score, forcing_score);
    }
    return apply_claimable_draw_option(after_evasion, root_color, score);
}

[[nodiscard]] constexpr int overdue_evasion_priority(const MoveMetadata& move) noexcept {
    if (move.is_capture()) {
        return 0;
    }
    if (move.moving_piece == PieceType::king) {
        return 1;
    }
    if (move.moving_piece == PieceType::queen || move.moving_piece == PieceType::rook) {
        return 2;
    }
    return 3;
}

int apply_overdue_major_capture_reply(
    const GameState& after_evasion, const Color root_color,
    const Evaluator& evaluator, std::mutex* evaluator_mutex,
    int evasion_score) {
    MoveMetadataList replies;
    after_evasion.legal_moves_with_metadata(replies, false, false);
    const auto major_capture = std::ranges::find_if(
        replies, [](const MoveMetadata& move) {
            return move.is_capture() &&
                (move.captured_piece == PieceType::queen ||
                 move.captured_piece == PieceType::rook);
        });
    if (major_capture == replies.end()) {
        return evasion_score;
    }
    GameState after_reply = after_evasion;
    if (!after_reply.make_search_move(*major_capture)) {
        return evasion_score;
    }
    const auto reply_terminal =
        fallback_terminal_or_draw_score(after_reply, root_color, 2);
    int reply_score = reply_terminal.has_value()
        ? *reply_terminal
        : forcing_reply_fallback_score(
              after_reply, root_color, evaluator, evaluator_mutex,
              major_capture->captured_piece, nullptr);
    if (!reply_terminal.has_value()) {
        // The overdue continuation is an emergency safety oracle, not a
        // complete search. Do not let a shallow evaluation after a major-piece
        // capture erase the material loss that the continuation just established.
        reply_score = std::min(
            reply_score, -piece_value(major_capture->captured_piece));
    }
    // After the root side has answered the check, it is the opponent's turn,
    // so a forcing reply minimizes the root-perspective score.
    return std::min(evasion_score, reply_score);
}

int overdue_check_reply_fallback_score(
    const GameState& after_check, const Color root_color,
    const Evaluator& evaluator, std::mutex* evaluator_mutex) {
    constexpr std::size_t kMaximumEvasions = 2;

    if (const auto terminal = fallback_terminal_or_draw_score(
            after_check, root_color, 2); terminal.has_value()) {
        return *terminal;
    }

    MoveMetadataList evasions;
    after_check.legal_moves_with_metadata(evasions, false, false);
    if (evasions.empty()) {
        return after_check.in_check() ? -kMateScore + 2 : 0;
    }

    // Examine captures and king moves before quiet interpositions so the
    // bounded continuation sees critical queen escapes or recaptures first.
    std::ranges::stable_sort(evasions,
                             [](const MoveMetadata& left, const MoveMetadata& right) {
                         return overdue_evasion_priority(left) <
                             overdue_evasion_priority(right);
                     });

    int best_evasion_score = -kInfinity;
    std::size_t evasion_count = 0;
    for (const MoveMetadata& evasion : evasions) {
        if (evasion_count++ >= kMaximumEvasions) {
            break;
        }
        GameState after_evasion = after_check;
        if (!after_evasion.make_search_move(evasion)) {
            continue;
        }
        if (const auto terminal = fallback_terminal_or_draw_score(
                after_evasion, root_color, 2); terminal.has_value()) {
            best_evasion_score = std::max(best_evasion_score, *terminal);
            continue;
        }

        int evasion_score = short_fallback_evaluate(
            evaluator, after_evasion, root_color, evaluator_mutex);
        if (after_evasion.in_check()) {
            if (!after_evasion.has_legal_move()) {
                // A checking evasion by the root side that mates the opponent
                // is a win for the root, not a loss.
                evasion_score = kMateScore - 2;
            }
            best_evasion_score = std::max(best_evasion_score, evasion_score);
            continue;
        }

        evasion_score = apply_overdue_major_capture_reply(
            after_evasion, root_color, evaluator, evaluator_mutex, evasion_score);
        best_evasion_score = std::max(best_evasion_score, evasion_score);
    }
    return apply_claimable_draw_option(after_check, root_color, best_evasion_score);
}

int forcing_reply_fallback_score(const GameState& after_forcing_reply,
                                 const Color root_color, const Evaluator& evaluator,
                                 std::mutex* evaluator_mutex,
                                 const PieceType captured_piece,
                                 const FallbackControl* control = nullptr) {
    if (control != nullptr && control->interrupted()) {
        return -kInfinity;
    }
    if (const auto terminal = fallback_terminal_or_draw_score(
            after_forcing_reply, root_color, 2); terminal.has_value()) {
        return *terminal;
    }
    MoveMetadataList responses;
    after_forcing_reply.legal_moves_with_metadata(
        responses, true, false, CheckFlagMode::all_moves);
    if (responses.empty()) {
        return after_forcing_reply.in_check() ? -kMateScore + 2 : 0;
    }

    int best_score = short_fallback_evaluate(
        evaluator, after_forcing_reply, root_color, evaluator_mutex);
    // A shallow static evaluation can miss the significance of a forcing
    // move that has just taken a major root piece, especially when the root
    // still has checking or material counterplay. Keep this emergency
    // comparison conservative unless a forcing reply or mate compensates for
    // the loss.
    const bool has_forcing_loss_floor = captured_piece == PieceType::queen ||
        captured_piece == PieceType::rook || captured_piece == PieceType::bishop ||
        captured_piece == PieceType::knight;
    const int forcing_loss_floor = captured_piece == PieceType::queen ? -1'200 :
        captured_piece == PieceType::rook ? -650 : -425;
    if (has_forcing_loss_floor) {
        // A pawn capture (and a non-capturing promotion, represented by
        // `none`) still has a real static continuation when the defender's
        // replies are quiet.  Do not turn that ordinary baseline into the
        // interruption sentinel merely because no major/minor material floor
        // applies.
        best_score = std::min(best_score, forcing_loss_floor);
    }
    for (const MoveMetadata& response : responses) {
        if (control != nullptr && control->interrupted()) {
            return -kInfinity;
        }
        if (!response.is_capture() && !response.gives_check &&
            response.move.promotion() == Promotion::none) {
            continue;
        }
        GameState after_response = after_forcing_reply;
        if (!after_response.make_search_move(response)) {
            continue;
        }
        const auto response_terminal = fallback_terminal_or_draw_score(
            after_response, root_color, 2);
        int response_score = response_terminal.has_value() ? *response_terminal :
            short_fallback_evaluate(evaluator, after_response, root_color, evaluator_mutex);
        if (!response_terminal.has_value() && response.is_capture() &&
            captured_piece == PieceType::none &&
            (response.captured_piece == PieceType::rook ||
             response.captured_piece == PieceType::queen)) {
            // A checking sacrifice is often answered by capturing the checker,
            // but that capture can itself be refuted by an immediate recapture.
            // The interrupted-root fallback must not treat the material-winning
            // middle position as stable before seeing that one tactical reply.
            MoveMetadataList counter_responses;
            after_response.legal_moves_with_metadata(counter_responses, false, false);
            for (const MoveMetadata& counter_response : counter_responses) {
                if (control != nullptr && control->interrupted()) {
                    return -kInfinity;
                }
                if (!counter_response.is_capture() ||
                    counter_response.move.to() != response.move.to()) {
                    continue;
                }
                GameState after_counter = after_response;
                if (!after_counter.make_search_move(counter_response)) {
                    continue;
                }
                const auto counter_terminal = fallback_terminal_or_draw_score(
                    after_counter, root_color, 3);
                const int counter_score = counter_terminal.has_value() ? *counter_terminal :
                    short_fallback_evaluate(
                        evaluator, after_counter, root_color, evaluator_mutex);
                response_score = std::min(
                    response_score,
                    counter_score);
            }
        }
        best_score = std::max(best_score, response_score);
    }
    return apply_claimable_draw_option(after_forcing_reply, root_color, best_score);
}

} // namespace

bool root_move_is_broad_quiet_check(
    const GameState& root, const MoveMetadata& metadata) noexcept {
    if (!metadata.gives_check || metadata.is_capture() ||
        metadata.move.promotion() != Promotion::none) {
        return false;
    }
    try {
        GameState after_check = root;
        return after_check.make_search_move(metadata) && after_check.in_check() &&
            after_check.count_legal_moves_up_to(kMaximumEmergencyForcingCheckEvasions + 1) >
                kMaximumEmergencyForcingCheckEvasions;
    } catch (...) {
        return false;
    }
}

namespace {

[[nodiscard]] bool after_move_hangs_piece_in_one_ply(
    const GameState& after_move, const Square destination) noexcept {
    MoveMetadataList replies;
    const bool has_legal =
        after_move.legal_tactical_search_moves_with_metadata(replies, false, false);
    // Immediate checkmate or stalemate cannot lose the moved piece.
    if (!has_legal) {
        return false;
    }
    return std::ranges::any_of(
        replies, [&after_move, destination](const MoveMetadata& reply) {
            return reply.is_capture() && reply.move.to() == destination &&
                static_exchange_gain(after_move, reply) > 0;
        });
}

} // namespace

bool root_move_hangs_piece_in_one_ply(
    const GameState& root, const MoveMetadata& metadata) noexcept {
    try {
        if (metadata.is_capture()) {
            const int see = metadata.see_computed ? metadata.see_score
                                                  : static_exchange_gain(root, metadata);
            if (see < 0) {
                return true;
            }
        }
        GameState after_move = root;
        if (!after_move.make_search_move(metadata)) {
            return true;
        }
        return after_move_hangs_piece_in_one_ply(after_move, metadata.move.to());
    } catch (...) {
        return false;
    }
}

std::optional<Move> first_safe_short_search_move(
    const GameState& root, const MoveMetadataList& legal_moves) noexcept {
    try {
        if (legal_moves.empty()) {
            return std::nullopt;
        }
        if (legal_moves.size() == 1) {
            return legal_moves.front().move;
        }
        std::optional<Move> safe_exposing_check;
        std::optional<Move> fallback_legacy;
        for (const MoveMetadata& metadata : legal_moves) {
            bool hangs_piece = false;
            if (metadata.is_capture()) {
                const int see = metadata.see_computed ? metadata.see_score
                                                      : static_exchange_gain(root, metadata);
                if (see < 0) {
                    hangs_piece = true;
                }
            }
            GameState after_move = root;
            if (!after_move.make_search_move(metadata)) {
                continue;
            }
            const bool after_in_check = after_move.in_check();
            if (metadata.gives_check && !metadata.is_capture() &&
                metadata.move.promotion() == Promotion::none && after_in_check &&
                after_move.count_legal_moves_up_to(kMaximumEmergencyForcingCheckEvasions + 1) >
                    kMaximumEmergencyForcingCheckEvasions) {
                continue;
            }
            const bool exposes_check = !after_in_check && after_move.has_legal_checking_move();
            if (!hangs_piece) {
                hangs_piece = after_move_hangs_piece_in_one_ply(after_move, metadata.move.to());
            }
            if (!exposes_check && !hangs_piece) {
                return metadata.move;
            }
            if (!hangs_piece && !safe_exposing_check.has_value()) {
                safe_exposing_check = metadata.move;
            }
            if (!exposes_check && !fallback_legacy.has_value()) {
                fallback_legacy = metadata.move;
            }
        }
        if (safe_exposing_check.has_value()) {
            return safe_exposing_check;
        }
        return fallback_legacy;
    } catch (...) {
    }
    return std::nullopt;
}

std::optional<ShortFallbackChoice> scored_safe_checking_capture(
    const GameState& root, const MoveMetadataList& legal_moves,
    const Evaluator& evaluator, std::mutex* evaluator_mutex,
    const bool allow_deep_fallback, const FallbackControl* control) noexcept {
    try {
        const Color root_color = root.side_to_move();
        for (const MoveMetadata& metadata : legal_moves) {
            if (control != nullptr && control->interrupted()) {
                return std::nullopt;
            }
            if (!metadata.is_capture() || !metadata.see_computed || metadata.see_score < 0 ||
                (!metadata.gives_check && !root.move_gives_check(metadata.move))) {
                continue;
            }

            GameState after_check = root;
            if (!after_check.make_search_move(metadata)) {
                continue;
            }
            // The move itself may end the game.  Preserve an immediate mate,
            // but do not nominate a stalemate or rule-draw move as a tactical
            // replacement for a completed root line.
            if (const auto terminal = fallback_terminal_or_draw_score(
                    after_check, root_color, 1); terminal.has_value()) {
                if (*terminal >= kMateThreshold) {
                    return ShortFallbackChoice{metadata.move, *terminal};
                }
                continue;
            }

            if (!after_check.has_legal_move()) {
                return ShortFallbackChoice{
                    metadata.move, after_check.in_check() ? kMateScore - 1 : 0};
            }

            const bool deadline_seen = control != nullptr && control->interrupted();
            const bool use_deep_fallback = allow_deep_fallback && !deadline_seen;
            const FallbackControl* score_control = use_deep_fallback ? control : nullptr;
            const int score = use_deep_fallback ?
                checked_root_fallback_score(
                    after_check, root_color, evaluator, evaluator_mutex, score_control) :
                shallow_checked_root_fallback_score(
                    after_check, metadata, root_color, evaluator, evaluator_mutex,
                    score_control);
            if (score <= -kInfinity && control != nullptr && control->interrupted()) {
                return std::nullopt;
            }
            if (score > -kInfinity) {
                // A move-only safety helper is allowed to nominate this
                // candidate, but it must publish the score obtained from the
                // candidate's own checked continuation.
                return ShortFallbackChoice{metadata.move, score};
            }
        }
    } catch (...) {
    }
    return std::nullopt;
}

namespace {

struct FallbackScanContext {
    const GameState& root;
    Color root_color = Color::white;
    bool root_in_check = false;
    PositionFeatures root_features{};
    const Evaluator& evaluator;
    std::mutex* evaluator_mutex = nullptr;
    SearchStats* stats = nullptr;
    bool allow_deep_checked_fallback = true;
    const FallbackControl* control = nullptr;
    bool permit_overdue_shallow = true;
    bool reject_hanging_major_checks = true;
};

struct FallbackCandidateEvaluation {
    int score = 0;
    bool is_terminal = false;
    bool hanging_major_check = false;
    bool rejected = false;
    bool interrupted_deadline = false;
    bool exposes_immediate_check = false;
    std::size_t forcing_reply_count = 0;
};

struct FallbackSelectionState {
    std::optional<Move> best_move;
    int best_score = -kInfinity;
    int best_king_escape_risk = kInfinity;
    bool best_is_king_evasion = false;
    bool best_king_evasion_is_capture = false;
    bool best_is_safe_capture = false;
    bool best_is_safe_forcing_capture = false;
    bool best_is_safe_equal_non_pawn_exchange = false;
    bool best_is_forcing_check = false;
    bool best_is_hanging_major_check = false;

    std::optional<Move> best_quiet_forcing_move;
    int best_quiet_forcing_score = -kInfinity;
    std::optional<Move> broad_check_fallback_move;
    int broad_check_fallback_score = -kInfinity;
    bool broad_check_fallback_is_major = false;
    std::size_t quiet_forcing_researches = 0;

    std::optional<Move> unsafe_best_move;
    int unsafe_best_score = -kInfinity;
    bool unsafe_best_is_quiet = false;
    std::optional<Move> first_unsafe_quiet_move;
    int first_unsafe_quiet_score = -kInfinity;
    std::optional<Move> best_safe_pawn_capture;
    int best_safe_pawn_capture_score = -kInfinity;

    [[nodiscard]] constexpr std::optional<ShortFallbackChoice> finalize_choice() const noexcept {
        if (best_quiet_forcing_move.has_value() &&
            !best_is_safe_capture &&
            (!best_is_safe_equal_non_pawn_exchange ||
             best_quiet_forcing_score > best_score + kEmergencySafeExchangeTieMargin) &&
            (!best_is_forcing_check ||
             best_quiet_forcing_score > best_score + kEmergencyQuietForcingMargin) &&
            (!best_move.has_value() ||
             best_quiet_forcing_score >= best_score - kEmergencyQuietForcingMargin)) {
            return ShortFallbackChoice{*best_quiet_forcing_move, best_quiet_forcing_score};
        }
        const bool broad_check_can_replace_competitive_move =
            broad_check_fallback_move.has_value() && broad_check_fallback_is_major &&
            best_move.has_value() &&
            !best_is_safe_capture && !best_is_safe_forcing_capture &&
            !best_is_safe_equal_non_pawn_exchange &&
            broad_check_fallback_score >= best_score - kEmergencyBroadCheckReplacementMargin;
        if (broad_check_can_replace_competitive_move ||
            (broad_check_fallback_move.has_value() && broad_check_fallback_is_major &&
             !best_move.has_value() &&
             (!unsafe_best_move.has_value() ||
              broad_check_fallback_score >=
                  unsafe_best_score - kEmergencyBroadCheckReplacementMargin))) {
            return ShortFallbackChoice{*broad_check_fallback_move, broad_check_fallback_score};
        }
        if (!best_move.has_value() && best_safe_pawn_capture.has_value() &&
            first_unsafe_quiet_move.has_value()) {
            // If every positive-SEE pawn capture was quarantined and all useful
            // quiet alternatives expose immediate checks, retain stable move
            // ordering instead of promoting the least-bad unsafe quiet score.
            return ShortFallbackChoice{*first_unsafe_quiet_move, first_unsafe_quiet_score};
        }
        if (unsafe_best_move.has_value() &&
            (unsafe_best_is_quiet || best_is_hanging_major_check) &&
            (!best_move.has_value() ||
             unsafe_best_score >= best_score + kEmergencyQuietForcingMargin)) {
            return ShortFallbackChoice{*unsafe_best_move, unsafe_best_score};
        }
        if (broad_check_fallback_move.has_value() && broad_check_fallback_is_major &&
            !best_move.has_value()) {
            return ShortFallbackChoice{*broad_check_fallback_move, broad_check_fallback_score};
        }
        if (best_move.has_value()) {
            return ShortFallbackChoice{*best_move, best_score};
        }
        if (unsafe_best_move.has_value()) {
            return ShortFallbackChoice{*unsafe_best_move, unsafe_best_score};
        }
        return std::nullopt;
    }
};

[[nodiscard]] FallbackCandidateEvaluation score_initial_fallback_candidate(
    const FallbackScanContext& ctx, const MoveMetadata& metadata,
    const GameState& after_move, const bool after_move_in_check,
    const bool deadline_seen, const bool perform_deep_fallback,
    const bool bounded_shallow_fallback) {
    FallbackCandidateEvaluation eval;
    const auto move_terminal = fallback_terminal_or_draw_score(after_move, ctx.root_color, 1);
    eval.is_terminal = move_terminal.has_value();

    if (eval.is_terminal) {
        // A fallback move reaching a terminal position or forced rule draw must
        // not be replaced by a static evaluation; immediate checkmate wins over draw.
        eval.score = *move_terminal;
    } else if (after_move_in_check) {
        if (!after_move.has_legal_move()) {
            eval.score = kMateScore - 1;
        } else if (perform_deep_fallback) {
            eval.score = checked_root_fallback_score(
                after_move, ctx.root_color, ctx.evaluator, ctx.evaluator_mutex, ctx.control);
        } else {
            // A post-deadline shallow pass is bounded to legal evasions of this
            // check so useful checks remain distinguishable from hanging ones.
            const FallbackControl* shallow_control =
                ctx.permit_overdue_shallow && (deadline_seen || bounded_shallow_fallback)
                    ? nullptr : ctx.control;
            eval.score = shallow_checked_root_fallback_score(
                after_move, metadata, ctx.root_color, ctx.evaluator, ctx.evaluator_mutex,
                shallow_control);
        }
        eval.hanging_major_check = hanging_major_piece_check(after_move, metadata);
        if (ctx.reject_hanging_major_checks && eval.hanging_major_check && !metadata.is_capture()) {
            eval.rejected = true;
            return eval;
        }
    } else if (ctx.root_in_check) {
        // Judge non-checking evasions against the opponent's immediate forcing
        // replies so static material never prefers walking into a checking net.
        const FallbackControl* evasion_control =
            ctx.permit_overdue_shallow && (deadline_seen || bounded_shallow_fallback)
                ? nullptr : ctx.control;
        eval.score = metadata.moving_piece == PieceType::king
            ? king_evasion_fallback_score(
                  after_move, ctx.root_color, ctx.evaluator, ctx.evaluator_mutex,
                  metadata.is_capture(), evasion_control)
            : root_evasion_fallback_score(
                  after_move, ctx.root_color, ctx.evaluator, ctx.evaluator_mutex,
                  evasion_control);
    } else {
        eval.score = short_fallback_evaluate(
            ctx.evaluator, after_move, ctx.root_color, ctx.evaluator_mutex);
    }

    // A bounded reply scanner returns -kInfinity as an interruption sentinel;
    // never let it feed scores or tie-breaks.
    if (eval.score <= -kInfinity) {
        eval.rejected = true;
        eval.interrupted_deadline = ctx.control != nullptr && ctx.control->interrupted();
    }
    return eval;
}

void scan_deep_fallback_consequences(
    const FallbackScanContext& ctx, const MoveMetadata& metadata,
    const GameState& after_move, FallbackCandidateEvaluation& eval) {
    MoveMetadataList opponent_moves;
    after_move.legal_moves_with_metadata(
        opponent_moves, true, true, CheckFlagMode::all_moves);
    if (quiet_move_leaves_safe_capture(metadata, opponent_moves)) {
        eval.rejected = true;
        return;
    }

    bool incomplete = false;
    for (const MoveMetadata& opponent_move : opponent_moves) {
        if (ctx.control != nullptr && ctx.control->interrupted()) {
            incomplete = true;
            break;
        }
        if (!is_forcing_move(opponent_move)) {
            continue;
        }
        ++eval.forcing_reply_count;
        if (opponent_move.gives_check) {
            eval.exposes_immediate_check = true;
        }
        GameState after_reply = after_move;
        if (!after_reply.make_search_move(opponent_move)) {
            continue;
        }
        const int forcing_score = opponent_move.gives_check
            ? checked_reply_fallback_score(
                  after_reply, ctx.root_color, ctx.evaluator, ctx.evaluator_mutex, ctx.control)
            : forcing_reply_fallback_score(
                  after_reply, ctx.root_color, ctx.evaluator, ctx.evaluator_mutex,
                  opponent_move.captured_piece, ctx.control);
        if (forcing_score <= -kInfinity) {
            incomplete = true;
            break;
        }
        eval.score = std::min(eval.score, forcing_score);
    }
    if (incomplete) {
        // Partial minima from an interrupted consequence scan are not reliably
        // comparable between root moves; revert to the static score.
        eval.score = short_fallback_evaluate(
            ctx.evaluator, after_move, ctx.root_color, ctx.evaluator_mutex);
    }
}

[[nodiscard]] std::size_t select_overdue_forcing_replies(
    const MoveMetadata& metadata, const MoveMetadataList& opponent_moves,
    std::array<const MoveMetadata*, 6>& selected_replies) noexcept {
    std::size_t selected_count = 0;
    const auto already_selected = [&](const MoveMetadata& move) noexcept {
        return std::ranges::contains(
            std::span<const MoveMetadata* const>{selected_replies.data(), selected_count},
            &move);
    };
    const auto has_check_from_source = [&](const Square from) noexcept {
        return std::ranges::any_of(
            std::span{selected_replies}.first(selected_count),
            [from](const MoveMetadata* prior) noexcept {
                return prior != nullptr && prior->gives_check &&
                    prior->move.from() == from;
            });
    };
    const auto append_reply = [&](const auto& predicate,
                                  const bool prefer_distinct_source = false) {
        if (selected_count >= selected_replies.size()) {
            return;
        }
        auto selected = std::ranges::find_if(
            opponent_moves,
            [&](const MoveMetadata& move) {
                if (already_selected(move)) {
                    return false;
                }
                if (prefer_distinct_source && has_check_from_source(move.move.from())) {
                    return false;
                }
                return predicate(move);
            });
        if (selected == opponent_moves.end() && prefer_distinct_source) {
            // If all checks come from one source, retain the bounded probe
            // rather than dropping it.
            selected = std::ranges::find_if(
                opponent_moves,
                [&](const MoveMetadata& move) {
                    return !already_selected(move) && predicate(move);
                });
        }
        if (selected != opponent_moves.end()) {
            selected_replies[selected_count++] = &*selected;
        }
    };

    // Probe immediate recaptures on the destination square first, then up to
    // three checking replies (preferring distinct sources), then two valuable
    // non-pawn captures or promotions.
    const auto is_major_capture_or_promo = [](const MoveMetadata& move) noexcept {
        return (move.is_capture() && move.captured_piece != PieceType::pawn) ||
            move.move.promotion() != Promotion::none;
    };
    append_reply([&metadata](const MoveMetadata& move) noexcept {
        return move.is_capture() && move.move.to() == metadata.move.to();
    });
    append_reply([](const MoveMetadata& move) noexcept { return move.gives_check; });
    append_reply([](const MoveMetadata& move) noexcept { return move.gives_check; }, true);
    append_reply([](const MoveMetadata& move) noexcept { return move.gives_check; }, true);
    append_reply(is_major_capture_or_promo);
    append_reply(is_major_capture_or_promo);
    if (selected_count == 0) {
        append_reply(is_forcing_move);
    }
    return selected_count;
}

void scan_overdue_fallback_consequences(
    const FallbackScanContext& ctx, const MoveMetadata& metadata,
    const GameState& after_move, FallbackCandidateEvaluation& eval) {
    // Once the deadline has fired (or deep fallback is explicitly disabled),
    // probe a bounded set of opponent forcing replies and our forcing answers
    // to catch poisoned captures or immediate checks without starting the full
    // recursive reply tree.
    MoveMetadataList opponent_moves;
    after_move.legal_moves_with_metadata(
        opponent_moves, true, true, CheckFlagMode::all_moves);
    if (!(ctx.root_in_check && metadata.moving_piece == PieceType::king) &&
        quiet_move_leaves_safe_capture(metadata, opponent_moves)) {
        eval.rejected = true;
        return;
    }

    std::array<const MoveMetadata*, 6> selected_replies{};
    const std::size_t selected_count =
        select_overdue_forcing_replies(metadata, opponent_moves, selected_replies);
    for (std::size_t reply_index = 0; reply_index < selected_count; ++reply_index) {
        const MoveMetadata& opponent_move = *selected_replies[reply_index];
        ++eval.forcing_reply_count;
        eval.exposes_immediate_check = eval.exposes_immediate_check || opponent_move.gives_check;
        GameState after_reply = after_move;
        if (!after_reply.make_search_move(opponent_move)) {
            continue;
        }
        const int forcing_score = opponent_move.gives_check
            ? overdue_check_reply_fallback_score(
                  after_reply, ctx.root_color, ctx.evaluator, ctx.evaluator_mutex)
            : forcing_reply_fallback_score(
                  after_reply, ctx.root_color, ctx.evaluator, ctx.evaluator_mutex,
                  opponent_move.captured_piece);
        eval.score = std::min(eval.score, forcing_score);
    }
}

struct FallbackCandidateTraits {
    std::optional<int> king_escape_risk;
    bool safe_capture = false;
    bool safe_material_capture = false;
    bool safe_forcing_capture = false;
    bool forcing_check = false;
    bool broad_quiet_check = false;
    bool safe_equal_non_pawn_exchange = false;
    bool safe_non_pawn_capture = false;
};

struct FallbackTieDecision {
    bool promotes_by_tie = false;
    bool blocked_by_incumbent = false;
};

[[nodiscard]] FallbackCandidateTraits classify_fallback_candidate(
    const FallbackScanContext& ctx, const MoveMetadata& metadata,
    const GameState& after_move, const bool after_move_in_check,
    const FallbackCandidateEvaluation& eval) {
    FallbackCandidateTraits traits;
    const std::size_t check_evasion_count =
        after_move_in_check ? after_move.legal_moves_into({}) : std::size_t{0};
    traits.king_escape_risk =
        emergency_king_escape_risk(ctx.root_in_check, ctx.root_color, metadata, after_move);
    traits.safe_capture =
        metadata.is_capture() && metadata.see_computed && metadata.see_score >= 0;
    traits.safe_material_capture = traits.safe_capture &&
        (metadata.captured_piece != PieceType::pawn || eval.forcing_reply_count <= 1);
    traits.safe_forcing_capture = traits.safe_capture && after_move_in_check;
    traits.forcing_check = after_move_in_check &&
        check_evasion_count <= kMaximumEmergencyForcingCheckEvasions;
    traits.broad_quiet_check =
        after_move_in_check && !traits.forcing_check && !metadata.is_capture();
    traits.safe_equal_non_pawn_exchange = is_safe_equal_non_pawn_exchange(metadata);
    traits.safe_non_pawn_capture = traits.safe_capture &&
        (metadata.captured_piece == PieceType::queen ||
         (metadata.moving_piece == PieceType::pawn &&
          (metadata.captured_piece == PieceType::bishop ||
           metadata.captured_piece == PieceType::knight)));
    return traits;
}

// Compute tie-break predicates before any quiet-forcing consequence update so
// relative margins stay anchored to the candidate's base fallback score.
[[nodiscard]] constexpr FallbackTieDecision evaluate_fallback_tie_rules(
    const FallbackScanContext& ctx, const MoveMetadata& metadata,
    const FallbackCandidateTraits& traits, const int base_score,
    const FallbackSelectionState& state) noexcept {
    const bool preserve_king_evasion_tie = ctx.root_in_check &&
        state.best_is_king_evasion && !traits.king_escape_risk.has_value() &&
        base_score <= state.best_score + kEmergencyKingEscapeSafetyMargin;
    const bool prefer_quiet_king_evasion = ctx.root_in_check &&
        state.best_is_king_evasion && state.best_king_evasion_is_capture &&
        traits.king_escape_risk.has_value() && !metadata.is_capture() &&
        base_score >= state.best_score - kEmergencyQuietForcingMargin;
    const bool preserve_quiet_king_evasion = ctx.root_in_check &&
        state.best_is_king_evasion && !state.best_king_evasion_is_capture &&
        !state.best_is_safe_capture && metadata.is_capture() &&
        base_score <= state.best_score + kEmergencyQuietForcingMargin;
    const bool safer_king_evasion = traits.king_escape_risk.has_value() &&
        state.best_is_king_evasion &&
        base_score >= state.best_score - kEmergencyKingEscapeSafetyMargin &&
        *traits.king_escape_risk < state.best_king_escape_risk;
    const int quiet_safety_tie_margin = state.best_is_safe_capture
        ? kEmergencySafeExchangeTieMargin : kEmergencySafeCaptureTieMargin;
    const bool quiet_move_tie = !metadata.is_capture() && !traits.safe_capture &&
        state.best_is_safe_capture &&
        base_score <= state.best_score + quiet_safety_tie_margin;
    const bool quiet_forcing_check_tie = !metadata.is_capture() &&
        !traits.forcing_check && state.best_is_forcing_check &&
        base_score <= state.best_score + kEmergencyQuietForcingMargin;
    const bool safe_capture_tie = traits.safe_forcing_capture &&
        !state.best_is_safe_capture &&
        base_score >= state.best_score - kEmergencySafeCaptureTieMargin;
    const bool safe_capture_safety_tie = traits.safe_capture && traits.safe_material_capture &&
        !traits.safe_forcing_capture && !state.best_is_safe_capture &&
        base_score >= state.best_score - kEmergencySafeExchangeTieMargin;
    const bool forcing_check_tie = traits.forcing_check && !state.best_is_forcing_check &&
        base_score >= state.best_score - kEmergencyQuietForcingMargin;
    const bool preserve_safe_forcing_capture = state.best_is_safe_forcing_capture &&
        !metadata.is_capture() && metadata.gives_check &&
        base_score <= state.best_score + kEmergencyQuietForcingMargin;
    const bool safe_equal_exchange_tie = traits.safe_equal_non_pawn_exchange &&
        !state.best_is_safe_capture && !state.best_is_safe_forcing_capture &&
        !state.best_is_safe_equal_non_pawn_exchange &&
        base_score >= state.best_score - kEmergencySafeExchangeTieMargin;

    return FallbackTieDecision{
        safer_king_evasion || safe_capture_tie || safe_capture_safety_tie ||
            safe_equal_exchange_tie || forcing_check_tie || prefer_quiet_king_evasion,
        (quiet_move_tie && !prefer_quiet_king_evasion) || quiet_forcing_check_tie ||
            preserve_safe_forcing_capture || preserve_king_evasion_tie ||
            preserve_quiet_king_evasion,
    };
}

constexpr void record_deferred_unsafe_candidate(
    const MoveMetadata& metadata, const int base_score,
    FallbackSelectionState& state) noexcept {
    const int unsafe_score = base_score -
        (metadata.moving_piece == PieceType::pawn && !metadata.is_capture()
             ? kEmergencyUnsafePawnQuietPenalty : 0);
    const bool is_quiet_non_promo =
        !metadata.is_capture() && metadata.move.promotion() == Promotion::none;
    if (!state.first_unsafe_quiet_move.has_value() && is_quiet_non_promo) {
        state.first_unsafe_quiet_move = metadata.move;
        state.first_unsafe_quiet_score = unsafe_score;
    }
    if (!state.unsafe_best_move.has_value() || unsafe_score > state.unsafe_best_score) {
        state.unsafe_best_score = unsafe_score;
        state.unsafe_best_move = metadata.move;
        state.unsafe_best_is_quiet = is_quiet_non_promo;
    }
}

void rank_fallback_candidate(
    const FallbackScanContext& ctx, const MoveMetadata& metadata,
    const GameState& after_move, const bool after_move_in_check,
    const bool perform_deep_fallback, FallbackCandidateEvaluation& eval,
    FallbackSelectionState& state) {
    // Keep the emergency fallback conservative on SEE-losing captures unless
    // they deliver check.
    if (metadata.is_capture() && metadata.see_computed &&
        metadata.see_score < 0 && !metadata.gives_check) {
        return;
    }

    const bool unsafe_pawn_capture = metadata.is_capture() &&
        metadata.captured_piece == PieceType::pawn &&
        (eval.forcing_reply_count > 1 || eval.exposes_immediate_check) &&
        !metadata.gives_check;
    if (unsafe_pawn_capture) {
        if (metadata.see_computed && metadata.see_score >= 0 &&
            eval.score > state.best_safe_pawn_capture_score) {
            state.best_safe_pawn_capture = metadata.move;
            state.best_safe_pawn_capture_score = eval.score;
        }
        return;
    }

    const FallbackCandidateTraits traits =
        classify_fallback_candidate(ctx, metadata, after_move, after_move_in_check, eval);
    const FallbackTieDecision tie_decision =
        evaluate_fallback_tie_rules(ctx, metadata, traits, eval.score, state);

    if (traits.broad_quiet_check) {
        // Defer non-hanging major-piece checks with broad evasion sets; ignore
        // broad minor-piece and pawn checks at this shallow horizon.
        const bool major_check = metadata.moving_piece == PieceType::queen ||
            metadata.moving_piece == PieceType::rook;
        if (major_check && !eval.hanging_major_check &&
            (!state.broad_check_fallback_move.has_value() ||
             eval.score > state.broad_check_fallback_score)) {
            state.broad_check_fallback_move = metadata.move;
            state.broad_check_fallback_score = eval.score;
            state.broad_check_fallback_is_major = true;
        }
        return;
    }

    if (eval.exposes_immediate_check && !ctx.root_in_check &&
        !traits.safe_equal_non_pawn_exchange && !traits.safe_non_pawn_capture) {
        record_deferred_unsafe_candidate(metadata, eval.score, state);
        return;
    }

    bool quiet_forcing = false;
    if (perform_deep_fallback && !ctx.root_in_check && is_quiet_non_checking_move(metadata)) {
        QuietForcingAfterView after_view;
        build_quiet_forcing_after_view(after_move, ctx.root_color, after_view);
        quiet_forcing = quiet_move_is_forcing(
            ctx.root_features, after_move, after_view, metadata);
    }
    if (quiet_forcing &&
        state.quiet_forcing_researches < kMaximumEmergencyQuietForcingResearches) {
        ++state.quiet_forcing_researches;
        if (ctx.stats != nullptr) {
            ++ctx.stats->quiet_forcing_extensions;
        }
        const int consequence_score = quiet_forcing_fallback_score(
            after_move, ctx.root_color, ctx.evaluator, ctx.evaluator_mutex, ctx.control);
        if (consequence_score > -kInfinity) {
            eval.score = consequence_score;
        }
    }
    if (quiet_forcing &&
        (!state.best_quiet_forcing_move.has_value() ||
         eval.score > state.best_quiet_forcing_score)) {
        state.best_quiet_forcing_score = eval.score;
        state.best_quiet_forcing_move = metadata.move;
    }

    const bool promotes_candidate = !state.best_move.has_value() ||
        eval.score > state.best_score || tie_decision.promotes_by_tie;
    if (promotes_candidate && !tie_decision.blocked_by_incumbent) {
        state.best_score = eval.score;
        state.best_move = metadata.move;
        state.best_is_king_evasion = traits.king_escape_risk.has_value();
        state.best_king_evasion_is_capture = state.best_is_king_evasion && metadata.is_capture();
        state.best_king_escape_risk = traits.king_escape_risk.value_or(kInfinity);
        state.best_is_safe_capture = traits.safe_material_capture;
        state.best_is_safe_forcing_capture = traits.safe_forcing_capture;
        state.best_is_safe_equal_non_pawn_exchange = traits.safe_equal_non_pawn_exchange;
        state.best_is_forcing_check = traits.forcing_check;
        state.best_is_hanging_major_check = eval.hanging_major_check;
    }
}

} // namespace

std::optional<ShortFallbackChoice> short_search_fallback_move(
    const GameState& root, const MoveMetadataList& legal_moves,
    const Evaluator& evaluator, std::mutex* evaluator_mutex,
    SearchStats* stats,
    bool allow_deep_checked_fallback,
    const FallbackControl* control,
    bool permit_overdue_shallow,
    bool reject_hanging_major_checks) noexcept {
    try {
        if (stats != nullptr) {
            ++stats->short_fallback_invocations;
        }
        const FallbackScanContext ctx{
            root,
            root.side_to_move(),
            root.in_check(),
            root.position_features(),
            evaluator,
            evaluator_mutex,
            stats,
            allow_deep_checked_fallback,
            control,
            permit_overdue_shallow,
            reject_hanging_major_checks};
        MoveMetadataList fallback_moves = legal_moves;
        if (ctx.root_in_check) {
            // Checked roots must compare all king evasions before spending the
            // bounded fallback budget on unrelated interpositions.
            std::stable_partition(
                fallback_moves.begin(), fallback_moves.end(),
                [](const MoveMetadata& metadata) {
                    return metadata.moving_piece == PieceType::king;
                });
        }

        FallbackSelectionState state;
        for (const MoveMetadata& metadata : fallback_moves) {
            const bool deadline_seen = control != nullptr && control->interrupted();
            if (deadline_seen && !permit_overdue_shallow) {
                break;
            }
            if (stats != nullptr) {
                ++stats->short_fallback_candidates;
                if (deadline_seen) {
                    ++stats->short_fallback_overdue_candidates;
                }
            }

            GameState after_move = root;
            if (!after_move.make_search_move(metadata)) {
                continue;
            }
            const bool perform_deep_fallback = allow_deep_checked_fallback && !deadline_seen;
            const bool bounded_shallow_fallback =
                permit_overdue_shallow && !allow_deep_checked_fallback;
            const bool after_move_in_check = after_move.in_check();

            FallbackCandidateEvaluation eval = score_initial_fallback_candidate(
                ctx, metadata, after_move, after_move_in_check, deadline_seen,
                perform_deep_fallback, bounded_shallow_fallback);
            if (eval.rejected) {
                if (eval.interrupted_deadline) {
                    break;
                }
                continue;
            }

            if (!eval.is_terminal && !after_move_in_check) {
                if (perform_deep_fallback &&
                    !(ctx.root_in_check && metadata.moving_piece == PieceType::king)) {
                    scan_deep_fallback_consequences(ctx, metadata, after_move, eval);
                } else if (permit_overdue_shallow &&
                           (deadline_seen || !allow_deep_checked_fallback)) {
                    scan_overdue_fallback_consequences(ctx, metadata, after_move, eval);
                }
                if (eval.rejected) {
                    continue;
                }
            }

            rank_fallback_candidate(
                ctx, metadata, after_move, after_move_in_check, perform_deep_fallback,
                eval, state);
        }
        return state.finalize_choice();
    } catch (...) {
        return std::nullopt;
    }
}

namespace {

bool forcing_fallback_should_replace_current(
    const GameState& root, const MoveMetadata& current_metadata,
    const MoveMetadata& fallback_metadata) {
    if (!current_metadata.gives_check || current_metadata.is_capture() ||
        current_metadata.move.promotion() != Promotion::none) {
        return true;
    }
    GameState after_current = root;
    if (!after_current.make_search_move(current_metadata)) {
        return true;
    }
    if (after_current.legal_moves_into({}) == 0) {
        // Never replace a completed mate with a shallow fallback alternative.
        return false;
    }
    if (fallback_metadata.is_capture()) {
        // A checking capture supersedes a completed non-mating check.
        return true;
    }
    // Keep a completed non-hanging check over another shallow non-capturing check.
    return hanging_major_piece_check(after_current, current_metadata);
}

} // namespace

bool short_fallback_should_replace_completed_root(
    const GameState& root, const MoveMetadataList& legal_moves,
    const std::optional<Move>& current_move, const Move fallback_move) noexcept {
    try {
        const MoveMetadata* fallback_metadata =
            find_legal_move(legal_moves, fallback_move);
        if (fallback_metadata == nullptr) {
            return false;
        }
        if (fallback_metadata->gives_check && !fallback_metadata->is_capture() &&
            (fallback_metadata->moving_piece == PieceType::queen ||
             fallback_metadata->moving_piece == PieceType::rook)) {
            GameState after_fallback = root;
            if (after_fallback.make_search_move(*fallback_metadata) &&
                hanging_major_piece_check(after_fallback, *fallback_metadata)) {
                // Do not let a shallow emergency correction overturn a completed
                // root iteration with a capturable major-piece check.
                return false;
            }
        }
        if (!current_move.has_value()) {
            return true;
        }
        const MoveMetadata* current_metadata =
            find_legal_move(legal_moves, *current_move);
        if (current_metadata == nullptr) {
            return false;
        }
        if (is_forcing_move(*fallback_metadata)) {
            return forcing_fallback_should_replace_current(
                root, *current_metadata, *fallback_metadata);
        }
        const bool root_in_check = root.in_check();
        if (root_in_check &&
            current_metadata->moving_piece == PieceType::king &&
            fallback_metadata->moving_piece == PieceType::king) {
            // Let the complete king-evasion comparison replace a depth-one king escape.
            return fallback_move != *current_move;
        }
        if (current_metadata->is_capture()) {
            if (current_metadata->captured_piece == PieceType::pawn &&
                root_move_exposes_immediate_check(root, *current_metadata)) {
                // A pawn grab exposing an immediate check may only yield to a
                // quiet, non-promoting alternative.
                return is_quiet_non_checking_move(*fallback_metadata);
            }
            return true;
        }
        const bool fallback_is_king_escape = root_in_check &&
            fallback_metadata->moving_piece == PieceType::king;
        return fallback_is_king_escape &&
            root_move_exposes_immediate_check(root, *current_metadata);
    } catch (...) {
        return false;
    }
}

bool short_capture_needs_fallback(const MoveMetadataList& legal_moves,
                                  const std::optional<Move>& candidate) noexcept {
    const MoveMetadata* metadata = find_legal_move(legal_moves, candidate);
    return metadata != nullptr && metadata->is_capture() && !metadata->gives_check;
}

bool short_check_needs_fallback(const MoveMetadataList& legal_moves,
                                const std::optional<Move>& candidate) noexcept {
    const MoveMetadata* metadata = find_legal_move(legal_moves, candidate);
    if (metadata == nullptr || metadata->is_capture() ||
        !metadata->gives_check || metadata->move.promotion() != Promotion::none) {
        return false;
    }
    // A non-capturing queen/rook check can be attractive at depth one while
    // the checked side still has a quiet escape and the checking piece has no
    // immediate material consequence. Reuse the bounded short fallback for
    // this narrow class; minor-piece and pawn checks remain on the ordinary
    // completed-iteration path.
    return metadata->moving_piece == PieceType::queen ||
        metadata->moving_piece == PieceType::rook;
}

bool short_quiet_needs_fallback(
    const GameState& root, const MoveMetadataList& legal_moves,
    const std::optional<Move>& candidate) noexcept {
    const MoveMetadata* candidate_metadata = find_legal_move(legal_moves, candidate);
    if (candidate_metadata == nullptr ||
        !is_quiet_non_checking_move(*candidate_metadata)) {
        return false;
    }

    return std::ranges::any_of(legal_moves,
                               [candidate, &root](const MoveMetadata& move) {
                           return move.move != *candidate &&
                               (is_safe_material_capture(move) ||
                                (move.is_capture() &&
                                 (move.gives_check || root.move_gives_check(move.move))));
                       });
}

bool short_quiet_exposes_immediate_check(
    const GameState& root, const MoveMetadataList& legal_moves,
    const std::optional<Move>& candidate) noexcept {
    const MoveMetadata* metadata = find_legal_move(legal_moves, candidate);
    if (metadata == nullptr || !is_quiet_non_checking_move(*metadata)) {
        return false;
    }
    return root_move_exposes_immediate_check(root, *metadata);
}

bool short_checked_root_king_evasion_needs_fallback(
    const GameState& root, const MoveMetadataList& legal_moves,
    const std::optional<Move>& candidate) noexcept {
    if (!root.in_check()) {
        return false;
    }
    const MoveMetadata* metadata = find_legal_move(legal_moves, candidate);
    return metadata != nullptr && metadata->moving_piece == PieceType::king;
}

} // namespace koi::detail
