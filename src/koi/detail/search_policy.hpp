#pragma once

#include <algorithm>
#include <cmath>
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

enum class QuiescenceCapturePrune {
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

    // The compatibility null_move() above intentionally retains its small,
    // stable contract. Live search uses this dynamic form, which follows the
    // Stockfish 19 shape: deeper nodes and positions comfortably above beta
    // can afford a larger null reduction. Every eligible fail-high is then
    // verified before Koi accepts the selective cutoff.
    [[nodiscard]] static constexpr DynamicNullMoveDecision dynamic_null_move(
        const int depth, const int alpha, const int beta, const int static_eval,
        const bool checked, const bool allowed, const bool pawn_endgame) noexcept {
        const NullMoveDecision base = null_move(depth, alpha, beta, checked, allowed);
        // Stockfish 19 uses a +365 NNUE-calibrated confidence margin here.
        // Koi's pinned NNUE evaluation has a different positional-score range,
        // so retain the depth-scaled reduction while calibrating the margin to
        // Koi's scale.  A null fail-high is still re-searched before cutoff,
        // while the node-type, repetition, and sparse-material gates prevent
        // zugzwang blindness.
        // Require a static evaluation at least at beta before allowing a
        // null-move cutoff, and clamp the reduction so depth >= 4 probes
        // always search at least one regular ply (preventing 0-ply qsearch
        // blindness to one-move quiet threats).
        if (!base.eligible || depth < kNullMoveMinDepth || pawn_endgame ||
            beta < kNullMoveBetaFloor || static_eval < beta) {
            return {};
        }

        const int excess = std::max(0, static_eval - beta);
        const int reduction = std::min(
            depth - 1,
            kNullMoveBaseReduction + depth / kNullMoveDepthReductionDivisor +
                std::min(excess / kNullMoveExcessDivisor, kNullMoveMaxExcessReduction));
        // Verification is reserved for deep nodes, matching Stockfish 19's
        // depth gate.  At those depths the reduced probe is a substantial
        // search of the null-free position, so an unverified fail-high could
        // overstate the bound; below the threshold the null probe itself must
        // already have reached beta without a selective cutoff, and a second
        // full search would only repeat the same shallow horizon.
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

        int reduction = capture ? 0 : 1;
        if (depth >= kLmrStepOneDepth && move_number >= kLmrStepOneMove) {
            ++reduction;
        }
        if (depth >= kLmrStepTwoDepth && move_number >= kLmrStepTwoMove) {
            ++reduction;
        }
        if (depth >= kLmrStepThreeDepth && move_number >= kLmrStepThreeMove) {
            ++reduction;
        }
        if (cut_node) {
            ++reduction;
        }
        // A TT-PV entry is a stronger ordering signal than an ordinary TT
        // move.  Stockfish's fixed-point LMR formula gives these nodes a
        // compensating reduction decrease after its node-type adjustments;
        // mirror that behavior in the integer-depth policy.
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
        // Stockfish uses the number of fail-high children in the next ply as
        // a direct signal that this move is likely to be a late/less useful
        // continuation. Keep the old one-bit sibling signal as a small
        // compensating hint when that stronger count is unavailable.
        if (next_cutoff_count > 1) {
            ++reduction;
            if (next_cutoff_count > 2) {
                ++reduction;
            }
        } else if (prior_fail_high) {
            // A previous sibling already failed high, so a later move is an
            // even less likely continuation: increase the reduction, matching
            // the reference direction (the old -1 searched deeper instead).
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
        // Stockfish 19 still performs the late-move probe on PV nodes; its
        // PV adjustment makes the probe shallower/less reduced but does not
        // turn it into an unconditional full-depth move. Preserve that
        // distinction in Koi's integer-depth representation.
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
            depth >= kProbCutMinDepth && std::abs(beta) < kMateThreshold &&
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
            std::abs(beta) < kMateThreshold &&
            std::abs(static_eval) < kMateThreshold && static_eval >= beta;
        if (!eligible) {
            return {};
        }
        // Both signals mean the static position is better for us than it was,
        // so they must make the fail-high easier: subtract them from the
        // margin (the worsening term previously added to it, the opposite
        // direction to the reference and to the hindsight compensation).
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

    // A very negative continuation-history score is evidence that this move
    // repeatedly failed in the same predecessor context.  Use that signal
    // only for late quiet moves at interior scout nodes; the call site adds
    // the position-sensitive repetition, material, and special-move guards.
    [[nodiscard]] static constexpr bool negative_continuation_history(
        const int depth, const int move_number, const int continuation_score,
        const bool pv_node, const bool checked, const bool capture,
        const bool gives_check, const bool promotion, const bool tt_move,
        const bool killer, const bool counter_move, const bool allowed) noexcept {
        return allowed && !pv_node && !checked && !capture && !gives_check &&
            !promotion && !tt_move && !killer && !counter_move &&
            depth >= kNegativeContinuationHistoryMinimumDepth &&
            move_number >= kNegativeContinuationHistoryMinimumMove &&
            continuation_score < -kNegativeContinuationHistoryBase * depth;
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

} // namespace koi::detail
