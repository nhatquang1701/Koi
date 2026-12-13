#include <cmath>
#include <string>
#include <string_view>
#include <vector>

#include "koi/detail/search_ordering_tables.hpp"
#include "koi/detail/search_context.hpp"
#include "koi/detail/search_policy.hpp"

#include "koi_test_support.hpp"

namespace {

using koi::test::require;

koi::Move require_move(const std::string_view uci) {
    return koi::test::require_value(koi::Move::parse_uci(uci), "test move must parse");
}

void test_null_move_policy_owns_window_and_reduction_rules() {
    const auto depth_five = koi::detail::SearchPolicy::null_move(5, 20, 21, false, true);
    require(depth_five.eligible && depth_five.reduction == 2,
            "depth-five null move must use the two-ply reduction");

    const auto depth_six = koi::detail::SearchPolicy::null_move(6, 20, 21, false, true);
    require(depth_six.eligible && depth_six.reduction == 3,
            "deep null move must use the three-ply reduction");

    require(!koi::detail::SearchPolicy::null_move(2, 20, 21, false, true).eligible,
            "shallow nodes must reject null move");
    require(!koi::detail::SearchPolicy::null_move(5, 20, 22, false, true).eligible,
            "wide windows must reject null move");
    require(!koi::detail::SearchPolicy::null_move(5, 20, 21, true, true).eligible,
            "checked nodes must reject null move");
    require(!koi::detail::SearchPolicy::null_move(5, 20, 21, false, false).eligible,
            "disabled null pruning must reject null move");
}

void test_dynamic_null_move_owns_reduction_and_verification_depth() {
    using koi::detail::SearchPolicy;

    const auto deep_candidate =
        SearchPolicy::dynamic_null_move(16, 20, 21, 600, false, true, false);
    require(deep_candidate.eligible && deep_candidate.verify,
            "a deep eligible null fail-high must be verified");
    require(deep_candidate.reduction == 3 + 16 / 3 + std::min((600 - 21) / 200, 3),
            "the dynamic null reduction must keep the calibrated depth/excess shape");

    const auto shallow = SearchPolicy::dynamic_null_move(15, 20, 21, 600, false, true, false);
    require(shallow.eligible && !shallow.verify,
            "null verification must stay off below the deep-search threshold");

    const auto min_ply_floor = SearchPolicy::dynamic_null_move(4, 20, 21, 600, false, true, false);
    require(min_ply_floor.eligible && min_ply_floor.reduction <= 3,
            "shallow null move must retain at least one regular reply ply");

    require(!SearchPolicy::dynamic_null_move(3, 20, 21, 600, false, true, false).eligible,
            "dynamic null move must require depth >= 4");
    require(!SearchPolicy::dynamic_null_move(16, 20, 21, 20, false, true, false).eligible,
            "a static evaluation below beta must reject null move");
    require(!SearchPolicy::dynamic_null_move(16, 20, 21, 600, false, true, true).eligible,
            "a pawn endgame must reject null move");
    require(!SearchPolicy::dynamic_null_move(16, 20, 21, 600, true, true, false).eligible,
            "checked nodes must reject null move");
}

void test_reverse_futility_state_signals_ease_the_cutoff() {
    using koi::detail::SearchPolicy;
    const auto neutral =
        SearchPolicy::reverse_futility(8, 100, 1'000, false, false, true, false, false);
    const auto improving =
        SearchPolicy::reverse_futility(8, 100, 1'000, false, false, true, true, false);
    const auto worsening =
        SearchPolicy::reverse_futility(8, 100, 1'000, false, false, true, false, true);
    require(neutral.eligible && improving.eligible && worsening.eligible,
            "the reverse-futility fixtures must be eligible at depth 8");
    require(improving.margin < neutral.margin,
            "an improving static evaluation must lower the reverse-futility margin");
    require(worsening.margin < neutral.margin,
            "an opponent-worsening signal must lower the reverse-futility margin too");

    const auto depth_one =
        SearchPolicy::reverse_futility(1, 100, 400, false, false, true, false, false);
    require(depth_one.eligible,
            "reverse-futility pruning must be eligible at depth one when eval clears beta + margin");
    require(!SearchPolicy::reverse_futility(1, 100, 120, false, false, true, false, false).eligible,
            "depth-one reverse-futility must not prune when eval stays inside the margin");
}

void test_check_extension_policy_owns_timing_and_budget_rules() {
    require(koi::detail::SearchPolicy::check_extension(true, 4, false, 1),
            "checked nodes with budget must extend");
    require(!koi::detail::SearchPolicy::check_extension(false, 4, false, 1),
            "quiet nodes must not receive check extensions");
    require(!koi::detail::SearchPolicy::check_extension(true, 4, true, 1),
            "short timed roots must suppress check extensions");
    require(!koi::detail::SearchPolicy::check_extension(true, 4, false, 0),
            "exhausted check-extension budget must stop extensions");
}

void test_late_move_policy_owns_gating_history_and_reduction() {
    const auto ordinary_gate = koi::detail::SearchPolicy::late_move_gate(
        8, 4, 0, 0, false, false, false, false, false, false, false);
    require(ordinary_gate.candidate && !ordinary_gate.high_history_exclusion,
            "an ordinary late quiet move must pass the late-move gate");

    const auto ordinary = koi::detail::SearchPolicy::dynamic_late_move(
        8, 4, 7, 0, 0, 0, false, false, false, false, false, false, false, true, false,
        false, false, true, false, 0, true, false);
    require(ordinary.candidate && !ordinary.high_history_exclusion && ordinary.reduced,
            "an ordinary late quiet move must be reduced");
    require(ordinary.reduction == 1, "the baseline late move reduction must be one ply");

    const auto deep = koi::detail::SearchPolicy::dynamic_late_move(
        12, 20, 11, 0, 0, 0, false, false, false, false, false, false, false, true, false,
        false, false, true, false, 0, true, false);
    require(deep.candidate && deep.reduction == 3 && deep.reduced,
            "deep late moves must receive the configured depth/move reduction");

    for (std::size_t d = 1; d < 64U; ++d) {
        for (std::size_t m = 1; m < 64U; ++m) {
            const auto entry = koi::detail::kLmrBaseTable[d][m];
            require(entry <= 16U, "LMR base table entries must remain within [0, 16]");
            if (d > 1U) {
                require(entry >= koi::detail::kLmrBaseTable[d - 1U][m],
                        "LMR base table must be non-decreasing in depth");
            }
            if (m > 1U) {
                require(entry >= koi::detail::kLmrBaseTable[d][m - 1U],
                        "LMR base table must be non-decreasing in move number");
            }
        }
    }

    const auto high_history_gate = koi::detail::SearchPolicy::late_move_gate(
        8, 4, koi::detail::kHighHistoryLmrExclusionThreshold, 0,
        false, false, false, false, false, false, false);
    require(high_history_gate.candidate && high_history_gate.high_history_exclusion,
            "high-history moves must remain authoritative instead of being reduced");
    const auto high_history = koi::detail::SearchPolicy::dynamic_late_move(
        8, 4, 7, koi::detail::kHighHistoryLmrExclusionThreshold, 0, 0,
        false, false, false, false, false, false, false, true, false,
        false, false, true, false, 0, true, false);
    require(!high_history.reduced,
            "high-history moves must not be reduced even when they are late");

    require(!koi::detail::SearchPolicy::late_move_gate(
                8, 4, 0, 0, false, false, true, false, false, false, false)
                 .candidate,
            "checking moves must not be LMR candidates");
    const auto poor_capture_gate = koi::detail::SearchPolicy::late_move_gate(
        8, 4, 0, -9'000, false, false, false, true, false, false, false);
    require(poor_capture_gate.candidate && !poor_capture_gate.high_history_exclusion,
            "captures with deeply negative capture history must remain LMR candidates");
    const auto poor_capture = koi::detail::SearchPolicy::dynamic_late_move(
        8, 4, 7, 0, 0, -9'000, false, false, false, true, false, false, false,
        true, false, false, false, true, false, 0, true, false);
    require(poor_capture.reduced && poor_capture.reduction >= 1,
            "captures with deeply negative capture history must receive LMR reduction");
    require(koi::detail::SearchPolicy::late_move_gate(
                8, 4, 0, 0, false, false, false, true, false, false, false)
                .candidate,
            "captures with neutral capture history may be LMR candidates");
    require(koi::detail::SearchPolicy::late_move_gate(
                8, 4, 0, 512, false, false, false, true, false, false, false)
                .candidate,
            "captures with positive capture history may be LMR candidates");
    require(!koi::detail::SearchPolicy::late_move_gate(
                8, 4, 0, 0, false, false, false, false, false, true, false)
                 .candidate,
            "TT moves must not be LMR candidates");
    require(!koi::detail::SearchPolicy::late_move_gate(
                8, 4, 0, 0, false, false, false, false, false, false, true)
                 .candidate,
            "killer moves must not be LMR candidates");
    require(!koi::detail::SearchPolicy::late_move_gate(
                8, 4, 0, 0, false, false, false, false, true, false, false)
                 .candidate,
            "promotions must not be LMR candidates");
    require(!koi::detail::SearchPolicy::late_move_gate(
                8, 4, 0, 0, true, false, false, false, false, false, false)
                 .candidate,
            "root pawn moves must not be LMR candidates");
}

void test_prob_cut_policy_owns_depth_beta_and_improving_margins() {
    using koi::detail::SearchPolicy;

    const auto non_improving = SearchPolicy::prob_cut(6, 120, 100, false, false, false, false);
    require(non_improving.eligible && non_improving.beta == 120 + 241 &&
                non_improving.depth == 3,
            "non-improving ProbCut must use beta+241 and depth-3");

    const auto improving = SearchPolicy::prob_cut(6, 120, 100, false, true, false, false);
    require(improving.eligible && improving.beta == 120 + 177 && improving.depth == 1,
            "improving ProbCut must lower margin by 64 and search at depth-5");

    const auto shallow_improving = SearchPolicy::prob_cut(3, 120, 100, false, true, false, false);
    require(shallow_improving.eligible && shallow_improving.depth == 0,
            "shallow improving ProbCut must clamp reduced depth at zero");

    require(!SearchPolicy::prob_cut(2, 120, 400, false, false, false, false).eligible,
            "ProbCut must require depth >= 3");
    require(!SearchPolicy::prob_cut(6, 120, 400, true, false, false, false).eligible,
            "checked nodes must reject ProbCut");
    require(!SearchPolicy::prob_cut(6, 120, 400, false, false, true, false).eligible,
            "excluded searches must reject ProbCut");
    require(!SearchPolicy::prob_cut(6, 120, 400, false, false, false, true).eligible,
            "repetition-sensitive nodes must reject ProbCut");
    require(!SearchPolicy::prob_cut(6, koi::detail::kMateThreshold, 400,
                                    false, false, false, false).eligible,
            "mate-band beta must reject ProbCut");
    require(!SearchPolicy::prob_cut(6, 120, 120 - 160 - 6 * 16 - 1,
                                    false, false, false, false).eligible,
            "static eval below the ProbCut entry floor must reject ProbCut");
}

void test_quiet_futility_window_boundaries() {
    using koi::detail::SearchPolicy;

    require(SearchPolicy::quiet_futility_window(1, -140, 1, 0),
            "quiet futility window must prune on the exact <= alpha boundary");
    require(!SearchPolicy::quiet_futility_window(1, -139, 1, 0),
            "quiet futility window must not prune one centipawn above alpha");
    require(!SearchPolicy::quiet_futility_window(0, -500, 1, 0),
            "move_number 0 must never pass quiet futility window");
}

void test_quiet_futility_policy_owns_exact_boundary() {
    require(koi::detail::SearchPolicy::quiet_futility(
                true, false, false, false, 1, -200, 1, 0),
            "a quiet phase-rich move below the futility bound must prune");
    require(!koi::detail::SearchPolicy::quiet_futility(
                true, false, false, false, 0, -100, 1, 0),
            "the first move must remain authoritative");
    require(!koi::detail::SearchPolicy::quiet_futility(
                true, true, false, false, 1, -100, 1, 0),
            "captures must not use quiet futility");
    require(!koi::detail::SearchPolicy::quiet_futility(
                false, false, false, false, 1, -100, 1, 0),
            "non-phase-rich nodes must not use this futility gate");
}

void test_quiescence_capture_policy_classifies_see_and_delta_prunes() {
    using Prune = koi::detail::QuiescenceCapturePrune;
    require(koi::detail::SearchPolicy::quiescence_capture(
                false, true, false, false, -75, 500, 0, 0) == Prune::static_exchange,
            "captures below the SEE floor must use SEE pruning");
    require(koi::detail::SearchPolicy::quiescence_capture(
                false, true, false, false, -1, 500, 0, 0) == Prune::none,
            "captures inside the SEE floor band must remain in quiescence");
    require(koi::detail::SearchPolicy::quiescence_capture(
                false, true, false, false, 0, 500, -1000, 0) == Prune::delta,
            "insufficient-gain captures must use delta pruning");
    require(koi::detail::SearchPolicy::quiescence_capture(
                false, true, true, false, -1, 500, 0, 0) == Prune::none,
            "checking captures must remain in quiescence");
    require(koi::detail::SearchPolicy::quiescence_capture(
                true, true, false, false, -1, 500, 0, 0) == Prune::none,
            "evasion captures must remain in quiescence");
}

void test_ordering_tables_own_mutation_and_reset() {
    koi::detail::SearchOrderingTables tables;
    const koi::Move previous = require_move("e2e4");
    const koi::Move killer = require_move("g1f3");
    const koi::Move counter = require_move("g8f6");

    tables.record_quiet_cutoff(koi::Color::white, killer, 0, 4);
    tables.record_quiet_cutoff(koi::Color::black, counter, 4, 8, previous);
    require(tables.is_killer(killer, 0), "cutoff updates must record the killer move");
    require(tables.quiet_history_score(koi::Color::white, killer) > 0,
            "cutoff updates must raise quiet history");
    require(tables.is_proven_counter_move(koi::Color::black, previous, counter),
            "cutoff updates must prove the counter move");

    tables.record_quiet_fail(koi::Color::black, counter, 8, previous);
    require(!tables.is_proven_counter_move(koi::Color::black, previous, counter),
            "an exact counter failure must clear counter confidence");

    tables.clear();
    require(!tables.is_killer(killer, 0) &&
                tables.quiet_history_score(koi::Color::white, killer) == 0,
            "clearing ordering tables must remove adaptive state");
}

void test_dynamic_aspiration_policy_scales_and_widens_cleanly() {
    require(!koi::detail::SearchPolicy::begin_aspiration(3, true, 25, 625).active,
            "shallow iterations below depth 4 must use the full search window");
    require(!koi::detail::SearchPolicy::begin_aspiration(8, true, koi::detail::kMateScore - 10, 0).active,
            "mate-band evaluations must keep full search windows");

    const std::int64_t quiet_sq =
        koi::detail::SearchPolicy::next_aspiration_mean_squared_score(false, 0, 20);
    auto low_state = koi::detail::SearchPolicy::begin_aspiration(6, true, 20, quiet_sq);
    require(low_state.active &&
                low_state.alpha == 20 - koi::detail::kAspirationBaseDelta &&
                low_state.beta == 20 + koi::detail::kAspirationBaseDelta,
            "balanced evaluations must open with a tight initial aspiration window");

    const int orig_alpha = low_state.alpha;
    const int orig_beta = low_state.beta;
    require(koi::detail::SearchPolicy::step_aspiration(low_state, true, false, orig_alpha - 5, true),
            "a fail-low must schedule an aspiration retry");
    require(low_state.beta == (orig_alpha + orig_beta) / 2 &&
                low_state.alpha < orig_alpha - 5 && low_state.failed_high_count == 0,
            "fail-low recovery must halve beta toward alpha and widen downward from the score");

    auto high_state = koi::detail::SearchPolicy::begin_aspiration(8, true, 50, 0);
    const int prev_beta = high_state.beta;
    require(koi::detail::SearchPolicy::step_aspiration(high_state, false, true, prev_beta + 10, true) &&
                high_state.beta > prev_beta + 10 && high_state.failed_high_count == 1,
            "fail-high recovery must widen beta upward and record fail-high depth count");

    // Verify retry exhaustion falls back cleanly to the full (-inf, +inf) window
    // and then stops retrying once already at full infinity bounds.
    int retries = 0;
    while (koi::detail::SearchPolicy::step_aspiration(high_state, false, true, high_state.beta, true)) {
        ++retries;
        require(retries <= 6, "aspiration backoff must converge within bounded retries");
    }
    require(high_state.alpha == -koi::detail::kInfinity &&
                high_state.beta == koi::detail::kInfinity &&
                high_state.failed_high_count == 0,
            "exhausting aspiration retries must widen to the full infinity window");

    // Verify exact in-window score terminates retries immediately.
    auto settled = koi::detail::SearchPolicy::begin_aspiration(6, true, 0, 0);
    require(!koi::detail::SearchPolicy::step_aspiration(settled, false, false, 0, true),
            "an in-window aspiration result must stop retrying");
}

void test_selective_root_mate_estimate_is_not_a_proven_loss() {
    koi::detail::SearchContext::RootVerification verification;
    verification.score = -99'998;
    verification.line_complete = true;
    require(!verification.proves_losing_mate(),
            "a completed selective mate estimate cannot prove an escape is lost");

    verification.authoritative = true;
    require(verification.proves_losing_mate(),
            "an authoritative negative mate score can exclude a lost escape");
    verification.score = -500;
    require(!verification.proves_losing_mate(),
            "an ordinary negative score is not a proven mate loss");
}

void test_lmr_constexpr_ln_and_dynamic_modifier_matrix() {
    using koi::detail::SearchPolicy;

    // 1. lmr_constexpr_ln(1..63) accuracy vs std::log.
    for (int x = 1; x <= 63; ++x) {
        const double approx = koi::detail::lmr_constexpr_ln(static_cast<double>(x));
        const double exact = std::log(static_cast<double>(x));
        require(std::abs(approx - exact) < 1e-6,
                "lmr_constexpr_ln must agree with std::log within 1e-6 for x=" +
                    std::to_string(x));
    }

    // 2. Capture-vs-quiet differential: captures start at max(0, base - 1).
    const auto quiet_base = SearchPolicy::dynamic_late_move(
        10, 10, 9, 0, 0, 0, false, false, false, false, false, false, false, true, false,
        false, false, true, false, 0, true, false);
    const auto cap_base = SearchPolicy::dynamic_late_move(
        10, 10, 9, 0, 0, 0, false, false, false, true, false, false, false, true, false,
        false, false, true, false, 0, true, false);
    require(cap_base.reduction == std::max(0, quiet_base.reduction - 1),
            "capture LMR base must start at max(0, quiet_base - 1)");

    // 3. Out-of-bounds depth/move clamping (>63) matches 63 and caps at full_child_depth.
    const auto at_63 = SearchPolicy::dynamic_late_move(
        63, 63, 62, 0, 0, 0, false, false, false, false, false, false, false, true, false,
        false, false, true, false, 0, true, false);
    const auto over_63 = SearchPolicy::dynamic_late_move(
        96, 128, 62, 0, 0, 0, false, false, false, false, false, false, false, true, false,
        false, false, true, false, 0, true, false);
    require(over_63.reduction == at_63.reduction,
            "depth and move_number above 63 must clamp to table entry [63][63]");
    const auto capped_child = SearchPolicy::dynamic_late_move(
        63, 63, 2, 0, 0, 0, false, false, false, false, false, false, false, true, false,
        false, true, false, true, 3, false, false);
    require(capped_child.reduction == 2,
            "dynamic_late_move reduction must clamp to full_child_depth");

    // 4. Individual modifier matrix against baseline quiet_base (reduction >= 2).
    const int base_r = quiet_base.reduction;
    require(base_r >= 2, "baseline fixture (d=10, m=10) must have base reduction >= 2");
    const auto call = [](bool cut_node, bool tt_pv, bool improving, bool pv_node,
                         bool has_tt_move, int next_cutoffs, bool prior_fail_high,
                         int hist, int cont, int cap_hist, bool capture,
                         bool reducible_quiet, bool quiet_forcing) {
        return SearchPolicy::dynamic_late_move(
            10, 10, 9, hist, cont, cap_hist, false, false, false, capture, false, false, false,
            reducible_quiet, quiet_forcing, pv_node, cut_node, improving, prior_fail_high,
            next_cutoffs, has_tt_move, tt_pv);
    };
    require(call(true, false, true, false, true, 0, false, 0, 0, 0, false, true, false).reduction == base_r + 1,
            "cut_node must add +1 reduction");
    require(call(false, true, true, false, true, 0, false, 0, 0, 0, false, true, false).reduction == base_r - 1,
            "tt_pv must subtract 1 reduction");
    require(call(false, false, false, false, true, 0, false, 0, 0, 0, false, true, false).reduction == base_r + 1,
            "!improving must add +1 reduction");
    require(call(false, false, true, true, true, 0, false, 0, 0, 0, false, true, false).reduction == base_r - 1,
            "pv_node must subtract 1 reduction");
    require(call(false, false, true, false, false, 0, false, 0, 0, 0, false, true, false).reduction == base_r + 1,
            "!has_tt_move must add +1 reduction");
    require(call(false, false, true, false, true, 1, false, 0, 0, 0, false, true, false).reduction == base_r,
            "next_cutoff_count == 1 without prior_fail_high must keep base reduction");
    require(call(false, false, true, false, true, 1, true, 0, 0, 0, false, true, false).reduction == base_r + 1,
            "prior_fail_high must add +1 reduction when next_cutoff_count <= 1");
    require(call(false, false, true, false, true, 2, false, 0, 0, 0, false, true, false).reduction == base_r + 1,
            "next_cutoff_count == 2 must add +1 reduction");
    require(call(false, false, true, false, true, 3, false, 0, 0, 0, false, true, false).reduction == base_r + 2,
            "next_cutoff_count == 3 must add +2 reduction");
    const int step = koi::detail::kLmrHistoryStepThreshold + 1;
    require(call(false, false, true, false, true, 0, false, -step, 0, 0, false, true, false).reduction == base_r + 1,
            "negative history below -threshold must add +1 reduction");
    require(call(false, false, true, false, true, 0, false, 0, step, 0, false, true, false).reduction == base_r - 1,
            "positive continuation history above +threshold must subtract 1 reduction");
    require(call(false, false, true, false, true, 0, false, 0, -step, 0, false, true, false).reduction == base_r + 1,
            "negative continuation history below -threshold must add +1 reduction");
    require(call(false, false, true, false, true, 0, false, 0, 0, -step, true, true, false).reduction == cap_base.reduction + 1,
            "negative capture history below -threshold must add +1 reduction");
    require(call(false, false, true, false, true, 0, false, 0, 0, step, true, true, false).reduction == std::max(0, cap_base.reduction - 1),
            "positive capture history above +threshold on captures must subtract 1 reduction");
    require(!call(false, false, true, false, true, 0, false, 0, 0, 0, false, false, false).reduced,
            "reducible_quiet == false must suppress reduction");
    require(!call(false, false, true, false, true, 0, false, 0, 0, 0, false, true, true).reduced,
            "quiet_forcing == true must suppress reduction");

    // 5. reverse_futility rejection paths and quiescence_capture promotion/boundary checks.
    require(!SearchPolicy::reverse_futility(0, 100, 1'000, false, false, true, false, false).eligible,
            "reverse_futility must reject depth 0");
    require(!SearchPolicy::reverse_futility(
                koi::detail::kReverseFutilityMaximumDepth + 1, 100, 10'000,
                false, false, true, false, false).eligible,
            "reverse_futility must reject depth above maximum");
    require(!SearchPolicy::reverse_futility(4, 100, 1'000, true, false, true, false, false).eligible,
            "reverse_futility must reject checked nodes");
    require(!SearchPolicy::reverse_futility(4, 100, 1'000, false, true, true, false, false).eligible,
            "reverse_futility must reject PV nodes");
    require(!SearchPolicy::reverse_futility(4, 100, 1'000, false, false, false, false, false).eligible,
            "reverse_futility must reject when allowed == false");
    require(!SearchPolicy::reverse_futility(4, koi::detail::kMateThreshold, koi::detail::kMateThreshold + 100,
                                            false, false, true, false, false).eligible,
            "reverse_futility must reject mate-band beta");

    using Prune = koi::detail::QuiescenceCapturePrune;
    require(SearchPolicy::quiescence_capture(false, true, false, true, -900, 100, -1'000, 0) == Prune::none,
            "quiescence_capture must exempt promotions from SEE and delta pruning");
    require(SearchPolicy::quiescence_capture(false, false, false, false, -900, 100, -1'000, 0) == Prune::none,
            "quiescence_capture must not prune non-captures");
    require(SearchPolicy::quiescence_capture(
                false, true, false, false, koi::detail::kQuiescenceSeeThreshold, 500, 0, 0) == Prune::none,
            "quiescence_capture SEE score exactly at threshold must not prune");
    require(SearchPolicy::quiescence_capture(
                false, true, false, false, koi::detail::kQuiescenceSeeThreshold - 1, 500, 0, 0) ==
                Prune::static_exchange,
            "quiescence_capture SEE score 1 cp below threshold must SEE-prune");
    require(SearchPolicy::quiescence_capture(
                false, true, false, false, 0, 300, -300 - koi::detail::kQuiescenceDeltaMargin, 0) ==
                Prune::none,
            "quiescence_capture exactly at delta boundary (== alpha) must not prune");
    require(SearchPolicy::quiescence_capture(
                false, true, false, false, 0, 300, -300 - koi::detail::kQuiescenceDeltaMargin - 1, 0) ==
                Prune::delta,
            "quiescence_capture 1 cp below delta boundary (< alpha) must delta-prune");
}

void test_aspiration_retry_cap_delta_cap_and_full_window_noop() {
    using koi::detail::AspirationState;
    using koi::detail::SearchPolicy;

    // next_aspiration_mean_squared_score seeds then exponentially averages.
    const std::int64_t ms1 = SearchPolicy::next_aspiration_mean_squared_score(false, 999'999, 100);
    require(ms1 == 10'000, "first aspiration mean-squared score must be score^2");
    const std::int64_t ms2 = SearchPolicy::next_aspiration_mean_squared_score(true, ms1, -200);
    require(ms2 == 25'000, "subsequent aspiration mean-squared score must average (prev + s^2)/2");

    // begin_aspiration rejects shallow depth, missing score, and mate-band scores.
    require(!SearchPolicy::begin_aspiration(koi::detail::kAspirationMinimumDepth - 1, true, 50, 0).active,
            "aspiration must stay inactive below minimum depth");
    require(!SearchPolicy::begin_aspiration(koi::detail::kAspirationMinimumDepth, false, 50, 0).active,
            "aspiration must stay inactive without a previous score");
    require(!SearchPolicy::begin_aspiration(koi::detail::kAspirationMinimumDepth, true,
                                            koi::detail::kMateThreshold - 1'000, 0).active,
            "aspiration must stay inactive at positive mate threshold boundary");
    require(!SearchPolicy::begin_aspiration(koi::detail::kAspirationMinimumDepth, true,
                                            -(koi::detail::kMateThreshold - 1'000), 0).active,
            "aspiration must stay inactive at negative mate threshold boundary");

    // Variance bonus clamps at kAspirationMaximumDynamicExtra and honors extra_delta.
    const AspirationState wide_var = SearchPolicy::begin_aspiration(
        koi::detail::kAspirationMinimumDepth, true, 40, 1'000'000'000'000LL, 15);
    require(wide_var.active &&
                wide_var.delta == koi::detail::kAspirationBaseDelta +
                    koi::detail::kAspirationMaximumDynamicExtra + 15,
            "aspiration variance bonus must clamp and add extra_delta");

    // step_aspiration no-ops cleanly on inactive, neutral, and full-window states.
    AspirationState inactive{};
    require(!SearchPolicy::step_aspiration(inactive, true, false, 0, true),
            "step_aspiration must return false when inactive");
    AspirationState state = SearchPolicy::begin_aspiration(
        koi::detail::kAspirationMinimumDepth, true, 100, 0);
    require(!SearchPolicy::step_aspiration(state, false, false, 100, true),
            "step_aspiration must return false when neither bound failed");

    // Fail-high increments failed_high_count; fail-low shrinks beta to midpoint and resets it.
    require(SearchPolicy::step_aspiration(state, false, true, state.beta + 10, true) &&
                state.failed_high_count == 1,
            "fail-high must increment failed_high_count");
    const int expected_mid = (state.alpha + state.beta) / 2;
    require(SearchPolicy::step_aspiration(state, true, false, state.alpha - 10, true) &&
                state.beta == expected_mid && state.failed_high_count == 0,
            "fail-low must contract beta to midpoint and clear failed_high_count");

    // Exceeding kAspirationMaxRetries opens full window, and any further step returns false.
    int guard = 0;
    while (state.alpha > -koi::detail::kInfinity || state.beta < koi::detail::kInfinity) {
        require(SearchPolicy::step_aspiration(state, false, true, state.beta + 5, true),
                "aspiration must keep widening until full window");
        require(++guard <= koi::detail::kAspirationMaxRetries + 4,
                "aspiration widening must reach full window within retry bound");
    }
    require(state.alpha == -koi::detail::kInfinity && state.beta == koi::detail::kInfinity &&
                state.failed_high_count == 0,
            "full-window fallback must set [-kInfinity, kInfinity] and reset failed_high_count");
    require(!SearchPolicy::step_aspiration(state, true, false, 0, true),
            "step_aspiration must return false once already at full window");
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<koi::test::TestCase> tests{
        {"null move policy", test_null_move_policy_owns_window_and_reduction_rules},
        {"dynamic null move policy", test_dynamic_null_move_owns_reduction_and_verification_depth},
        {"reverse futility state signals", test_reverse_futility_state_signals_ease_the_cutoff},
        {"check extension policy", test_check_extension_policy_owns_timing_and_budget_rules},
        {"late move policy", test_late_move_policy_owns_gating_history_and_reduction},
        {"probcut policy", test_prob_cut_policy_owns_depth_beta_and_improving_margins},
        {"quiet futility window policy",
         test_quiet_futility_window_boundaries},
        {"quiet futility policy", test_quiet_futility_policy_owns_exact_boundary},
        {"quiescence capture policy", test_quiescence_capture_policy_classifies_see_and_delta_prunes},
        {"ordering table ownership", test_ordering_tables_own_mutation_and_reset},
        {"root verification mate provenance", test_selective_root_mate_estimate_is_not_a_proven_loss},
        {"dynamic aspiration policy", test_dynamic_aspiration_policy_scales_and_widens_cleanly},
        {"LMR constexpr ln, modifier matrix, RF/qsearch boundaries",
         test_lmr_constexpr_ln_and_dynamic_modifier_matrix},
        {"aspiration retry cap, delta cap, and full-window noop",
         test_aspiration_retry_cap_delta_cap_and_full_window_noop},
    };

    return koi::test::run_tests(tests, argc, argv);
}
