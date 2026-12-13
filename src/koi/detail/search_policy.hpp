#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "koi/detail/search_constants.hpp"

namespace koi::detail {

struct NullMoveDecision {
    bool eligible = false;
    int reduction = 0;
};

struct DynamicNullMoveDecision {
    bool eligible = false;
    int reduction = 0;
    bool verify = false;
};

struct LateMoveDecision {
    bool candidate = false;
    bool high_history_exclusion = false;
    int reduction = 0;
    bool reduced = false;
};

// The pre-make part of the late-move decision.  A candidate's reduction also
// needs facts that only exist after the move is made (quiet forcing features,
// child check state), so search queries the gate before the make and the full
// decision after it; keeping the gate in one place stops the two computations
// from drifting apart.
struct LateMoveGate {
    bool candidate = false;
    bool high_history_exclusion = false;
};

struct ProbCutDecision {
    bool eligible = false;
    int beta = 0;
    int depth = 0;
};

struct ReverseFutilityDecision {
    bool eligible = false;
    int margin = 0;
};

enum class QuiescenceCapturePrune : std::uint8_t {
    none,
    static_exchange,
    delta,
};

struct AspirationState {
    int alpha = -kInfinity;
    int beta = kInfinity;
    int delta = kAspirationBaseDelta;
    int failed_high_count = 0;
    int retries = 0;
    bool active = false;
};

[[nodiscard]] constexpr double lmr_constexpr_ln(double x) noexcept {
    constexpr double kLn2 = 0.693147180559945309417;
    int exp2 = 0;
    while (x > 1.4142135623730951) {
        x *= 0.5;
        ++exp2;
    }
    while (x < 0.7071067811865475) {
        x *= 2.0;
        --exp2;
    }
    const double t = (x - 1.0) / (x + 1.0);
    const double t2 = t * t;
    double term = t;
    double sum = t;
    for (int k = 3; k <= 13; k += 2) {
        term *= t2;
        sum += term / static_cast<double>(k);
    }
    return 2.0 * sum + static_cast<double>(exp2) * kLn2;
}

inline constexpr std::array<std::array<std::uint8_t, 64>, 64> kLmrBaseTable = []() constexpr {
    constexpr double kOffset = static_cast<double>(kLmrBaseOffsetHundredths) / 100.0;
    constexpr double kDivisor = static_cast<double>(kLmrBaseDivisorHundredths) / 100.0;
    std::array<std::array<std::uint8_t, 64>, 64> table{};
    for (std::size_t d = 1; d < 64U; ++d) {
        const double ld = lmr_constexpr_ln(static_cast<double>(d));
        for (std::size_t m = 1; m < 64U; ++m) {
            const double lm = lmr_constexpr_ln(static_cast<double>(m));
            const int r = static_cast<int>(kOffset + (ld * lm) / kDivisor);
            table[d][m] = static_cast<std::uint8_t>(std::clamp(r, 0, 16));
        }
    }
    return table;
}();

// SearchPolicy centralizes scalar pruning, reduction, and extension gates.
// It has no position access, mutable state, allocation, or statistics side effects.
class SearchPolicy {
public:
    [[nodiscard]] static constexpr NullMoveDecision null_move(
        const int depth, const int alpha, const int beta,
        const bool checked, const bool allowed) noexcept {
        const bool eligible = allowed && !checked && depth >= 3 &&
            beta < kInfinity && beta > -kInfinity && beta - alpha <= 1;
        return NullMoveDecision{eligible, eligible ? (depth >= 6 ? 3 : 2) : 0};
    }

    // Adaptive null-move pruning: deeper nodes and static scores comfortably
    // above beta increase the reduction, while clamping to `depth - 1` keeps
    // at least one regular ply below every probe so one-move quiet threats
    // stay visible. Deep nodes (>= kNullMoveVerificationMinimumDepth) require
    // a verification re-search before accepting the cutoff.
    [[nodiscard]] static constexpr DynamicNullMoveDecision dynamic_null_move(
        const int depth, const int alpha, const int beta, const int static_eval,
        const bool checked, const bool allowed, const bool pawn_endgame) noexcept {
        const NullMoveDecision base = null_move(depth, alpha, beta, checked, allowed);
        if (!base.eligible || depth < kNullMoveMinDepth || pawn_endgame ||
            beta < kNullMoveBetaFloor || static_eval < beta) {
            return {};
        }

        const int excess = std::max(0, static_eval - beta);
        const int reduction = std::min(
            depth - 1,
            kNullMoveBaseReduction + depth / kNullMoveDepthReductionDivisor +
                std::min(excess / kNullMoveExcessDivisor, kNullMoveMaxExcessReduction));
        const bool verify = depth >= kNullMoveVerificationMinimumDepth;
        return DynamicNullMoveDecision{true, reduction, verify};
    }

    [[nodiscard]] static constexpr bool check_extension(
        const bool checked, const int depth, const bool short_timed_root,
        const int extensions_remaining) noexcept {
        return checked && depth < kMaximumSearchDepth && !short_timed_root &&
            extensions_remaining > 0;
    }

    [[nodiscard]] static constexpr LateMoveGate late_move_gate(
        const int depth, const int move_number, const int history_score,
        [[maybe_unused]] const int capture_history_score, const bool root_pawn_move,
        const bool checked, const bool gives_check, [[maybe_unused]] const bool capture,
        const bool promotion, const bool tt_move, const bool killer) noexcept {
        // Stockfish applies LMR to sufficiently late non-checking captures as
        // well as quiet moves. Captures start one step more conservatively,
        // while their capture history still controls the final reduction.
        const bool candidate = !root_pawn_move && move_number >= 2 && depth >= 3 &&
            !checked && !gives_check && !promotion && !tt_move && !killer;
        const bool high_history_exclusion = candidate &&
            high_history_move_excluded_from_lmr(history_score);
        return LateMoveGate{candidate, high_history_exclusion};
    }

    [[nodiscard]] static constexpr LateMoveDecision dynamic_late_move(
        const int depth, const int move_number, const int full_child_depth,
        const int history_score, const int continuation_score,
        const int capture_history_score, const bool root_pawn_move,
        const bool checked, const bool gives_check, const bool capture,
         const bool promotion, const bool tt_move, const bool killer,
         const bool reducible_quiet, const bool quiet_forcing,
         const bool pv_node, const bool cut_node, const bool improving,
         const bool prior_fail_high, const int next_cutoff_count,
         const bool has_tt_move,
         const bool tt_pv) noexcept {
        const LateMoveGate gate = late_move_gate(
            depth, move_number, history_score, capture_history_score,
            root_pawn_move, checked, gives_check, capture, promotion, tt_move,
            killer);
        const bool candidate = gate.candidate;
        const bool high_history_exclusion = gate.high_history_exclusion;
        if (!candidate) {
            return LateMoveDecision{false, false, 0, false};
        }

        const int clamped_depth = std::clamp(depth, 1, 63);
        const int clamped_move = std::clamp(move_number, 1, 63);
        const int base = static_cast<int>(
            kLmrBaseTable[static_cast<std::size_t>(clamped_depth)]
                         [static_cast<std::size_t>(clamped_move)]);
        int reduction = capture ? std::max(0, base - 1) : base;
        if (cut_node) {
            ++reduction;
        }
        // A TT-PV entry is a stronger ordering signal than an ordinary TT
        // move, so soften the reduction on previously PV nodes.
        if (tt_pv) {
            --reduction;
        }
        if (!improving) {
            ++reduction;
        }
        if (pv_node) {
            --reduction;
        }
        if (!has_tt_move) {
            ++reduction;
        }
        // Multiple fail-highs in the child frame (or a prior sibling fail-high)
        // indicate later continuations are less likely to beat alpha.
        if (next_cutoff_count > 1) {
            ++reduction;
            if (next_cutoff_count > 2) {
                ++reduction;
            }
        } else if (prior_fail_high) {
            ++reduction;
        }
        // Moves with history_score >= kHighHistoryLmrExclusionThreshold (4,096)
        // are excluded from reduction via high_history_exclusion above, so only
        // negative history increases LMR here.
        if (history_score < -kLmrHistoryStepThreshold) {
            ++reduction;
        }
        if (continuation_score > kLmrHistoryStepThreshold) {
            --reduction;
        } else if (continuation_score < -kLmrHistoryStepThreshold) {
            ++reduction;
        }
        if (capture_history_score < -kLmrHistoryStepThreshold) {
            ++reduction;
        } else if (capture && capture_history_score > kLmrHistoryStepThreshold) {
            --reduction;
        }
        // PV nodes still probe reduced late moves, just with the -1 PV easing
        // applied above.
        reduction = std::clamp(
            reduction, 0, std::max(0, full_child_depth));
        return LateMoveDecision{
            candidate, high_history_exclusion, reduction,
            !high_history_exclusion && reducible_quiet && !quiet_forcing && reduction > 0};
    }

    [[nodiscard]] static constexpr ProbCutDecision prob_cut(
        const int depth, const int beta, const int static_eval,
        const bool checked, const bool improving, const bool excluded_move,
        const bool repetition_sensitive) noexcept {
        const bool eligible = !checked && !excluded_move && !repetition_sensitive &&
            depth >= kProbCutMinDepth &&
            beta > -kMateThreshold && beta < kMateThreshold &&
            beta > -kInfinity + 512 && beta < kInfinity - 512 &&
            static_eval >= beta - kProbCutStaticEvalBaseOffset -
                depth * kProbCutStaticEvalDepthOffset;
        if (!eligible) {
            return {};
        }
        const int margin = kProbCutBaseMargin - (improving ? kProbCutImprovingDiscount : 0);
        return ProbCutDecision{
            true, beta + margin,
            std::max(0, depth - (improving ? kProbCutImprovingDepthReduction
                                           : kProbCutBaseDepthReduction))};
    }

    // Reverse futility is a static fail-high shortcut.  It is useful when a
    // quiet scout node is already comfortably above beta, but unlike a TT
    // bound it is an evaluation-based estimate and must remain selective.
    // The live call site supplies the position-sensitive safety envelope;
    // this function keeps the depth and improving-state calibration pure.
    [[nodiscard]] static constexpr ReverseFutilityDecision reverse_futility(
        const int depth, const int beta, const int static_eval,
        const bool checked, const bool pv_node, const bool allowed,
        const bool improving, const bool opponent_worsening) noexcept {
        const bool eligible = allowed && !checked && !pv_node &&
            depth >= kReverseFutilityMinimumDepth &&
            depth <= kReverseFutilityMaximumDepth &&
            beta > -kMateThreshold && beta < kMateThreshold &&
            static_eval > -kMateThreshold && static_eval < kMateThreshold && static_eval >= beta;
        if (!eligible) {
            return {};
        }
        // Both signals indicate the static position has improved for the side
        // to move, so shrink the required fail-high margin accordingly.
        const int margin = std::max(
            0, kReverseFutilityBaseMargin + kReverseFutilityDepthMargin * depth -
                (improving ? kReverseFutilityImprovingDiscount : 0) -
                (opponent_worsening ? kReverseFutilityWorseningSurcharge : 0));
        return ReverseFutilityDecision{static_eval - margin >= beta, margin};
    }

    [[nodiscard]] static constexpr bool quiet_futility_window(
        const int move_number, const int static_eval,
        const int depth, const int alpha) noexcept {
        return move_number > 0 &&
            static_eval + kQuietFutilityBaseMargin + depth * kQuietFutilityDepthMargin <= alpha;
    }

    [[nodiscard]] static constexpr bool quiet_futility(
        const bool phase_rich_quiet_position, const bool capture,
        const bool gives_check, const bool promotion, const int move_number,
        const int static_eval, const int depth, const int alpha) noexcept {
        return phase_rich_quiet_position && !capture && !gives_check && !promotion &&
            quiet_futility_window(move_number, static_eval, depth, alpha);
    }

    [[nodiscard]] static constexpr QuiescenceCapturePrune quiescence_capture(
        const bool checked, const bool capture, const bool gives_check,
        const bool promotion, const int see_score, const int captured_piece_value,
        const int best, const int alpha) noexcept {
        if (checked || !capture || gives_check || promotion) {
            return QuiescenceCapturePrune::none;
        }
        if (see_score < kQuiescenceSeeThreshold) {
            return QuiescenceCapturePrune::static_exchange;
        }
        return best + captured_piece_value + kQuiescenceDeltaMargin < alpha ?
            QuiescenceCapturePrune::delta : QuiescenceCapturePrune::none;
    }

    [[nodiscard]] static constexpr std::int64_t next_aspiration_mean_squared_score(
        const bool has_previous_score, const std::int64_t current_mean_squared,
        const int score_cp) noexcept {
        const std::int64_t squared =
            static_cast<std::int64_t>(score_cp) * static_cast<std::int64_t>(score_cp);
        return has_previous_score ? (current_mean_squared + squared) / 2 : squared;
    }

    [[nodiscard]] static constexpr AspirationState begin_aspiration(
        const int depth, const bool has_previous_score, const int previous_score,
        const std::int64_t mean_squared_score, const int extra_delta = 0) noexcept {
        if (depth < kAspirationMinimumDepth || !has_previous_score) {
            return {};
        }
        const int abs_score = previous_score < 0 ? -previous_score : previous_score;
        if (abs_score >= kMateThreshold - 1'000) {
            return {};
        }
        const std::int64_t clamped_sq = mean_squared_score > 0 ? mean_squared_score : 0;
        const int variance_bonus = static_cast<int>(
            std::min<std::int64_t>(kAspirationMaximumDynamicExtra,
                                   clamped_sq / kAspirationVarianceDivisor));
        const int delta = kAspirationBaseDelta + variance_bonus + std::max(0, extra_delta);
        return AspirationState{
            std::max(-kInfinity, previous_score - delta),
            std::min(kInfinity, previous_score + delta),
            delta,
            0,
            0,
            true,
        };
    }

    [[nodiscard]] static constexpr bool step_aspiration(
        AspirationState& state, const bool failed_low, const bool failed_high,
        const int score, const bool has_scalar_score) noexcept {
        if (!state.active || (!failed_low && !failed_high)) {
            return false;
        }
        if (state.alpha <= -kInfinity && state.beta >= kInfinity) {
            return false;
        }
        ++state.retries;
        if (state.retries > kAspirationMaxRetries ||
            state.delta >= kAspirationMaxDeltaBeforeFullWindow) {
            state.alpha = -kInfinity;
            state.beta = kInfinity;
            state.failed_high_count = 0;
            return true;
        }
        if (failed_low) {
            state.beta = (state.alpha + state.beta) / 2;
            const int anchor = has_scalar_score ? std::min(state.alpha, score) : state.alpha;
            state.alpha = std::max(-kInfinity, anchor - state.delta);
            state.failed_high_count = 0;
        }
        if (failed_high) {
            const int anchor = has_scalar_score ? std::max(state.beta, score) : state.beta;
            state.beta = std::min(kInfinity, anchor + state.delta);
            ++state.failed_high_count;
        }
        state.delta = std::min(
            kInfinity / 4, state.delta + state.delta / 3 + kAspirationBackoffAdditive);
        return true;
    }
};

static_assert([]() constexpr -> bool {
    if (kLmrBaseTable[1][1] != 0U) {
        return false;
    }
    for (std::size_t d = 1; d < 64U; ++d) {
        for (std::size_t m = 1; m < 64U; ++m) {
            if (kLmrBaseTable[d][m] > 16U) {
                return false;
            }
            if (d > 1U && kLmrBaseTable[d][m] < kLmrBaseTable[d - 1U][m]) {
                return false;
            }
            if (m > 1U && kLmrBaseTable[d][m] < kLmrBaseTable[d][m - 1U]) {
                return false;
            }
        }
    }
    const auto nm_pawn_eg = SearchPolicy::dynamic_null_move(6, 0, 1, 200, false, true, true);
    const auto nm_ok = SearchPolicy::dynamic_null_move(6, 0, 1, 200, false, true, false);
    const auto rfp_pv = SearchPolicy::reverse_futility(3, 100, 900, false, true, true, true, false);
    const auto q_see = SearchPolicy::quiescence_capture(
        false, true, false, false, kQuiescenceSeeThreshold - 1, 100, 0, 10);
    const auto q_see_ok = SearchPolicy::quiescence_capture(
        false, true, false, false, kQuiescenceSeeThreshold, 100, 0, 10);
    const auto asp_mate = SearchPolicy::begin_aspiration(6, true, kMateThreshold, 0);
    return !nm_pawn_eg.eligible && nm_ok.eligible && nm_ok.reduction < 6 &&
        !rfp_pv.eligible &&
        q_see == QuiescenceCapturePrune::static_exchange &&
        q_see_ok == QuiescenceCapturePrune::none &&
        !asp_mate.active;
}());

} // namespace koi::detail
