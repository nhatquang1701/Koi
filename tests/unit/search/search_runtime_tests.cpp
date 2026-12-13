#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

#include "koi/detail/root_confirmation.hpp"
#include "koi/detail/search_budget.hpp"
#include "koi/detail/search_context_support.hpp"
#include "koi/detail/search_stack.hpp"
#include "koi/detail/search_stats_support.hpp"
#include "koi/detail/search_table_access.hpp"
#include "koi/detail/search_worker_pools.hpp"
#include "koi/game_state.hpp"
#include "koi/time_manager.hpp"
#include "koi/transposition_table.hpp"

#include "koi_test_support.hpp"
#include "material_evaluator.hpp"

namespace {

using koi::test::require;

koi::Move require_move(std::string_view uci) {
    return koi::test::require_value(koi::Move::parse_uci(uci), "test move must parse");
}

koi::TimeManager node_manager(std::uint64_t limit) {
    koi::SearchLimits limits;
    limits.nodes = limit;
    return koi::TimeManager(limits, koi::Color::white);
}

void test_enabled_table_access_delegates_probe_and_store() {
    koi::TranspositionTable table(1);
    koi::detail::SearchTableAccess access(table);
    const koi::Move move = require_move("e2e4");
    constexpr std::uint64_t key = 0x0123456789abcdefULL;

    require(access.enabled(), "table access must be enabled by default");
    access.store(key, 6, 17, koi::TranspositionBound::exact, move);
    const auto entry = access.probe(key);
    require(entry.has_value(), "enabled table access must expose stored entries");
    require(entry->depth == 6 && entry->score == 17 &&
                entry->bound == koi::TranspositionBound::exact && entry->best_move == move,
            "enabled table access must preserve TT entry values");
}

void test_disabled_table_access_is_a_noop_and_does_not_hide_existing_storage() {
    koi::TranspositionTable table(1);
    koi::detail::SearchTableAccess access(table);
    const koi::Move move = require_move("e2e4");
    constexpr std::uint64_t existing_key = 0x1111ULL;
    constexpr std::uint64_t disabled_key = 0x2222ULL;

    access.store(existing_key, 4, 11, koi::TranspositionBound::exact, move);
    access.set_enabled(false);
    require(!access.enabled(), "table access must report its disabled state");
    require(!access.probe(existing_key).has_value(),
            "disabled table access must not expose TT entries");
    access.store(disabled_key, 4, 22, koi::TranspositionBound::exact, move);

    access.set_enabled(true);
    require(access.enabled(), "table access must be re-enableable");
    require(access.probe(existing_key).has_value(),
            "disabling an access view must not erase shared TT storage");
    require(!access.probe(disabled_key).has_value(),
            "disabled table access must not write to shared TT storage");
}

void test_local_budget_rejects_the_first_node_at_the_limit() {
    auto manager = node_manager(3);
    koi::detail::SearchBudget budget(manager);

    require(!budget.uses_shared_counter(), "local budget must not report shared accounting");
    require(budget.reserve(0), "local budget must reserve its first node");
    require(budget.reserve(1), "local budget must reserve its second node");
    require(budget.reserve(2), "local budget must reserve its final node");
    require(!budget.reserve(3), "local budget must reject a reservation at the hard limit");
    require(budget.visited(3) == 3, "local budget must report the caller's local node count");
}

void test_shared_budget_reservation_is_capped_by_the_global_limit() {
    auto manager = node_manager(3);
    std::atomic<std::uint64_t> shared_nodes = 2;
    koi::detail::SearchBudget budget(manager, &shared_nodes);

    require(budget.uses_shared_counter(), "shared budget must report shared accounting");
    require(budget.reserve(100), "shared budget must reserve the final available node");
    require(shared_nodes.load(std::memory_order_relaxed) == 3,
            "shared budget must increment the shared counter exactly once");
    require(!budget.reserve(100), "shared budget must reject reservations at the hard limit");
    require(shared_nodes.load(std::memory_order_relaxed) == 3,
            "shared budget must never overshoot the hard limit");
    require(budget.visited(0) == 3,
            "shared budget must report the shared counter rather than local nodes");
}

void test_table_access_owns_the_generation_advance() {
    koi::TranspositionTable table(1);
    koi::detail::SearchTableAccess access(table);
    const koi::Move move = require_move("e2e4");
    constexpr std::uint64_t key = 0x3333ULL;

    require(access.size_mb() != 0, "table access must report physical table size");
    access.new_generation();
    access.store(key, 4, 9, koi::TranspositionBound::exact, move);
    require(access.probe(key).has_value() && access.probe(key)->generation_age == 0,
            "an entry stored after a generation advance must be current");

    access.new_generation();
    const auto aged = access.probe(key);
    require(aged.has_value() && aged->generation_age == 1,
            "a generation advance through the view must age stored entries");

    access.set_enabled(false);
    access.new_generation();
    access.set_enabled(true);
    const auto still_aged = access.probe(key);
    require(still_aged.has_value() && still_aged->generation_age == 1,
            "a disabled view must not advance the shared generation");
}

void test_root_worker_pool_single_pv_aspiration_handles_selective_bounds() {
    koi::GameState root = koi::GameState::startpos();
    root.detach_mirror();
    koi::MoveMetadataList root_moves;
    root.legal_search_moves_with_metadata(root_moves);
    require(root_moves.size() >= 2U, "startpos must provide multiple legal root moves");

    std::vector<std::size_t> stable_indices(root_moves.size());
    for (std::size_t index = 0; index < root_moves.size(); ++index) {
        stable_indices[index] = index;
    }
    const std::vector<int> move_previous_scores(root_moves.size(), 0);
    const std::vector<bool> move_has_previous(root_moves.size(), false);

    koi::test::MaterialEvaluator evaluator;
    koi::TranspositionTable table(8);
    koi::SearchLimits limits;
    limits.depth = 5;
    koi::TimeManager time_manager(limits, koi::Color::white);
    std::atomic_bool stop_requested = false;
    koi::detail::RootWorkerPool pool(
        2, evaluator, table, time_manager, stop_requested, nullptr, nullptr, true);

    const auto run_window = [&](const int alpha, const int beta) {
        std::vector<koi::detail::RootLine> lines(root_moves.size());
        koi::SearchStats stats{};
        bool aborted = false;
        bool failed_low = false;
        bool failed_high = false;
        pool.run(root, root_moves, 5, false, stable_indices, lines, true, 0, alpha, beta,
                 stats, aborted, failed_low, failed_high, move_previous_scores,
                 move_has_previous, false);
        require(!aborted, "fixed-depth RootWorkerPool aspiration test must complete");
        return std::tuple{std::move(lines), stats, failed_low, failed_high};
    };

    // Case 1: In-window selective search (depth 5 startpos material eval ~ 0).
    // Must neither fail low nor fail high, and must raise root_alpha for PVS.
    {
        const auto [lines, stats, failed_low, failed_high] = run_window(-50, 50);
        require(!failed_low && !failed_high,
                "selective in-window RootWorkerPool iteration must not trigger spurious aspiration retries");
        const bool has_completed = std::ranges::any_of(
            lines, [](const koi::detail::RootLine& line) {
                return line.completed && line.score > -50 && line.score < 50;
            });
        require(has_completed, "in-window RootWorkerPool run must retain a completed root line");
        require(stats.root_pvs_searches > 0,
                "completed selective root line must advance root_alpha so sibling moves use root PVS");
    }

    // Case 2: Selective fail-high (window well below true ~0 score).
    // Must report window_failed_high without misclassifying as window_failed_low.
    {
        const auto [lines, stats, failed_low, failed_high] = run_window(-200, -100);
        (void)lines;
        (void)stats;
        require(failed_high && !failed_low,
                "selective score >= window_beta must report fail-high rather than fail-low");
    }

    // Case 3: Selective fail-low (window well above true ~0 score).
    {
        const auto [lines, stats, failed_low, failed_high] = run_window(100, 200);
        (void)lines;
        (void)stats;
        require(failed_low && !failed_high,
                "selective scores <= window_alpha must report fail-low");
    }
}

void test_lazy_smp_pool_live_counters_stop_and_exception_containment() {
    koi::GameState root = koi::GameState::startpos();
    root.detach_mirror();
    koi::MoveMetadataList root_moves;
    root.legal_search_moves_with_metadata(root_moves);

    // 1. Normal LazySmpPool execution populates live_nodes, live_seldepth, stats, and stops cleanly.
    {
        koi::test::MaterialEvaluator evaluator;
        koi::TranspositionTable table(4);
        koi::SearchLimits limits;
        limits.infinite = true;
        koi::TimeManager time_manager(limits, koi::Color::white);
        std::atomic_bool stop_requested = false;
        koi::detail::SearchOrderingPool ordering_pool;
        koi::detail::EvaluatorWorkerPool eval_pool;
        // Pre-warm two pooled leases so post-stop accounting checks exact
        // zero-leak reuse regardless of whether the two OS threads overlap or
        // execute sequentially on a busy CI runner.
        {
            const auto seed_a = ordering_pool.acquire();
            const auto seed_b = ordering_pool.acquire();
            (void)seed_a;
            (void)seed_b;
        }
        require(ordering_pool.cached_count() == 2U,
                "pre-warmed ordering pool must hold both seeded leases");

        koi::detail::LazySmpPool pool(
            2, root, root_moves, evaluator, table, time_manager, stop_requested, nullptr,
            true, {}, {}, koi::Color::white, 0, &ordering_pool, &eval_pool);
        pool.publish_depth(3);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (pool.live_nodes() == 0 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        pool.stop();
        const koi::SearchStats merged = pool.stats();
        require(!pool.failed(), "healthy LazySmpPool helpers must not report failure");
        require(pool.live_nodes() > 0 && pool.live_seldepth() > 0,
                "LazySmpPool helpers must publish live_nodes and live_seldepth");
        require(merged.nodes > 0, "LazySmpPool::stats() must merge helper node counts");
        require(ordering_pool.cached_count() == 2U,
                "stopped LazySmpPool must return both ordering leases to the pool");
    }

    // 2. Throwing evaluator inside LazySmpPool helper is contained cleanly via failed().
    {
        class ThrowingEvaluator final : public koi::Evaluator {
        public:
            int evaluate(const koi::GameState&, koi::Color) const override {
                throw std::runtime_error("injected helper failure");
            }
            bool supports_concurrent_evaluation() const noexcept override { return true; }
        };
        ThrowingEvaluator throwing_eval;
        koi::TranspositionTable table(1);
        koi::SearchLimits limits;
        limits.infinite = true;
        koi::TimeManager time_manager(limits, koi::Color::white);
        std::atomic_bool stop_requested = false;

        koi::detail::LazySmpPool pool(
            2, root, root_moves, throwing_eval, table, time_manager, stop_requested, nullptr,
            true, {});
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!pool.failed() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        pool.stop();
        require(pool.failed(),
                "an exception thrown inside a LazySmpPool helper must set failed() without terminating");
    }
}

void test_root_worker_pool_progress_tick_leader_pv_and_exception_containment() {
    koi::GameState root = koi::GameState::startpos();
    root.detach_mirror();
    koi::MoveMetadataList root_moves;
    root.legal_search_moves_with_metadata(root_moves);
    std::vector<std::size_t> stable_indices(root_moves.size());
    for (std::size_t i = 0; i < root_moves.size(); ++i) {
        stable_indices[i] = i;
    }
    const std::vector<int> prev_scores(root_moves.size(), 0);
    const std::vector<bool> has_prev(root_moves.size(), false);

    // 1. Progress tick (even if throwing) + leader_pv_copy + live_visited.
    {
        koi::test::MaterialEvaluator evaluator;
        koi::TranspositionTable table(4);
        koi::SearchLimits limits;
        limits.depth = 5;
        koi::TimeManager time_manager(limits, koi::Color::white);
        std::atomic_bool stop_requested = false;

        koi::detail::RootWorkerPool pool(
            2, evaluator, table, time_manager, stop_requested, nullptr, nullptr, true);
        int tick_calls = 0;
        pool.progress_tick_interval = std::chrono::milliseconds{1};
        pool.progress_tick = [&tick_calls] {
            ++tick_calls;
            throw std::runtime_error("benign tick exception must be swallowed");
        };

        std::vector<koi::detail::RootLine> lines(root_moves.size());
        koi::SearchStats stats{};
        bool aborted = false;
        bool failed_low = false;
        bool failed_high = false;
        pool.run(root, root_moves, 5, false, stable_indices, lines, true, 0,
                 -koi::detail::kInfinity, koi::detail::kInfinity, stats, aborted,
                 failed_low, failed_high, prev_scores, has_prev, false);
        require(!aborted && !pool.failed(),
                "a throwing progress_tick must not abort or fail RootWorkerPool::run");
        require(pool.live_visited() > 0 && pool.live_visited() == stats.nodes + stats.qnodes,
                "RootWorkerPool::live_visited must match merged worker visited nodes");
        const koi::detail::PrincipalVariation leader = pool.leader_pv_copy();
        require(leader.length > 0 && root.is_legal(leader.moves[0]),
                "RootWorkerPool::leader_pv_copy must publish a legal root principal variation");
        (void)tick_calls;
    }

    // 2. Throwing evaluator inside a root worker sets failed() and aborts cleanly.
    {
        class ThrowingEvaluator final : public koi::Evaluator {
        public:
            int evaluate(const koi::GameState&, koi::Color) const override {
                throw std::runtime_error("injected root worker failure");
            }
            bool supports_concurrent_evaluation() const noexcept override { return true; }
        };
        ThrowingEvaluator throwing_eval;
        koi::TranspositionTable table(1);
        koi::SearchLimits limits;
        limits.depth = 3;
        koi::TimeManager time_manager(limits, koi::Color::white);
        std::atomic_bool stop_requested = false;

        koi::detail::RootWorkerPool pool(
            2, throwing_eval, table, time_manager, stop_requested, nullptr, nullptr, true);
        std::vector<koi::detail::RootLine> lines(root_moves.size());
        koi::SearchStats stats{};
        bool aborted = false;
        bool failed_low = false;
        bool failed_high = false;
        pool.run(root, root_moves, 3, false, stable_indices, lines, true, 0,
                 -koi::detail::kInfinity, koi::detail::kInfinity, stats, aborted,
                 failed_low, failed_high, prev_scores, has_prev, false);
        require(pool.failed() && aborted,
                "an exception thrown inside RootWorkerPool must set failed() and aborted");
    }
}

void test_search_transposition_key_boundaries() {
    constexpr std::uint64_t base_key = 0x123456789abcdef0ULL;
    // Halfmove clocks below 80 normalize to the raw position key.
    require(koi::detail::search_transposition_key(base_key, 0, false) == base_key,
            "halfmove 0 must preserve raw position key");
    require(koi::detail::search_transposition_key(base_key, 79, false) == base_key,
            "halfmove 79 must normalize to raw position key");

    // Halfmove clocks >= 80 must separate buckets for 50/75-move accuracy.
    const std::uint64_t key80 = koi::detail::search_transposition_key(base_key, 80, false);
    const std::uint64_t key81 = koi::detail::search_transposition_key(base_key, 81, false);
    const std::uint64_t key100 = koi::detail::search_transposition_key(base_key, 100, false);
    require(key80 != base_key && key80 != key81 && key81 != key100 && key80 != key100,
            "halfmove clocks >= 80 must produce distinct search TT keys");

    // Null-move suppressed repetition domain must be distinct for all clocks.
    require(koi::detail::search_transposition_key(base_key, 0, true) != base_key,
            "null-branch suppression must domain-separate the search TT key");
    require(koi::detail::search_transposition_key(base_key, 80, true) != key80,
            "null-branch suppression must domain-separate high-halfmove keys too");

    const koi::GameState start = koi::GameState::startpos();
    require(koi::detail::search_transposition_key(start) == start.position_key(),
            "startpos GameState overload must match raw position key");
}

void test_table_access_exclusive_pinned_and_resize_refresh() {
    koi::TranspositionTable table(1);
    koi::detail::SearchTableAccess access(table);
    const koi::Move move = require_move("d2d4");
    constexpr std::uint64_t key = 0xdeadbeefcafebabeULL;

    require(!access.is_session_pinned(), "fresh table access must start unpinned");

    // Nested ScopedSessionPin must stay pinned until the outermost guard exits.
    {
        koi::detail::SearchTableAccess::ScopedSessionPin outer(access);
        require(access.is_session_pinned(), "outer ScopedSessionPin must pin the session");
        {
            koi::detail::SearchTableAccess::ScopedSessionPin inner(access);
            require(access.is_session_pinned(), "inner ScopedSessionPin must preserve pin");
        }
        require(access.is_session_pinned(),
                "inner ScopedSessionPin exit must not drop outer session pin");

        access.prefetch(key);
        access.store(key, 5, 42, koi::TranspositionBound::exact, move);
        const auto hit = access.probe(key);
        require(hit.has_value() && hit->score == 42 && hit->best_move == move,
                "pinned SearchTableAccess must store and probe cleanly");

        // Concurrent non-blocking resize while disabled must still refresh pin cleanly.
        access.set_enabled(false);
        const auto resized = table.try_set_size_mb(2);
        require(resized.status == koi::HashResizeStatus::applied && table.size_mb() == 2U,
                "non-blocking TT resize must apply while another view holds a shared pin");
        access.refresh_pin_if_resized();
        access.set_enabled(true);
        require(!access.probe(key).has_value(),
                "refreshed pin must observe the new resized table storage");
        access.store(key, 6, 77, koi::TranspositionBound::lower, move);
        const auto post_resize = access.probe(key);
        require(post_resize.has_value() && post_resize->score == 77,
                "stores after refresh_pin_if_resized must target the new storage");
    }
    require(!access.is_session_pinned(), "exiting outermost ScopedSessionPin must unpin");

    // Exclusive mode pins eagerly, skips locks, and is idempotent.
    access.set_exclusive(true);
    access.set_exclusive(true);
    require(access.is_session_pinned(), "exclusive mode must report session pinned");
    access.prefetch(key + 1ULL);
    access.store(key + 1ULL, 7, -15, koi::TranspositionBound::upper, move);
    const auto exclusive_hit = access.probe(key + 1ULL);
    require(exclusive_hit.has_value() && exclusive_hit->score == -15 &&
                exclusive_hit->bound == koi::TranspositionBound::upper,
            "exclusive SearchTableAccess must round-trip TT entries");
    access.set_exclusive(false);
    require(!access.is_session_pinned(), "disabling exclusive mode must release session pin");
}

void test_accumulate_stats_sums_all_counters_and_takes_max_seldepth() {
    koi::SearchStats total{};
    koi::SearchStats partial{};
    total.nodes = 100;
    partial.nodes = 25;
    total.qnodes = 40;
    partial.qnodes = 15;
    total.qsearch_cache_hits = 1;
    partial.qsearch_cache_hits = 2;
    total.qsearch_tt_cutoffs = 3;
    partial.qsearch_tt_cutoffs = 4;
    total.qsearch_move_generations = 5;
    partial.qsearch_move_generations = 6;
    total.qsearch_stand_pat_cutoffs = 7;
    partial.qsearch_stand_pat_cutoffs = 8;
    total.has_legal_move_calls = 9;
    partial.has_legal_move_calls = 10;
    total.position_feature_extractions = 11;
    partial.position_feature_extractions = 12;
    total.lmr_parent_feature_reuses = 13;
    partial.lmr_parent_feature_reuses = 14;
    total.evaluation_cache_hits = 15;
    partial.evaluation_cache_hits = 16;
    total.evaluation_cache_misses = 17;
    partial.evaluation_cache_misses = 18;
    total.evaluation_feature_cache_misses = 19;
    partial.evaluation_feature_cache_misses = 20;
    total.correction_history_updates = 21;
    partial.correction_history_updates = 22;
    total.tt_hits = 23;
    partial.tt_hits = 24;
    total.pvs_searches = 25;
    partial.pvs_searches = 26;
    total.pvs_researches = 27;
    partial.pvs_researches = 28;
    total.root_pvs_searches = 29;
    partial.root_pvs_searches = 30;
    total.root_pvs_researches = 31;
    partial.root_pvs_researches = 32;
    total.root_selective_candidates = 33;
    partial.root_selective_candidates = 34;
    total.root_selective_researches = 35;
    partial.root_selective_researches = 36;
    total.short_fallback_invocations = 37;
    partial.short_fallback_invocations = 38;
    total.short_fallback_candidates = 39;
    partial.short_fallback_candidates = 40;
    total.short_fallback_overdue_candidates = 41;
    partial.short_fallback_overdue_candidates = 42;
    total.quiet_forcing_extensions = 43;
    partial.quiet_forcing_extensions = 44;
    total.aspiration_researches = 45;
    partial.aspiration_researches = 46;
    total.check_extensions = 47;
    partial.check_extensions = 48;
    total.king_safety_extensions = 49;
    partial.king_safety_extensions = 50;
    total.qchecks = 51;
    partial.qchecks = 52;
    total.see_prunes = 53;
    partial.see_prunes = 54;
    total.delta_prunes = 55;
    partial.delta_prunes = 56;
    total.null_cutoffs = 57;
    partial.null_cutoffs = 58;
    total.null_verifications = 59;
    partial.null_verifications = 60;
    total.null_repetition_skips = 61;
    partial.null_repetition_skips = 62;
    total.lmr_reductions = 63;
    partial.lmr_reductions = 64;
    total.lmr_verifications = 65;
    partial.lmr_verifications = 66;
    total.lmr_king_zone_exclusions = 67;
    partial.lmr_king_zone_exclusions = 68;
    total.lmr_high_history_exclusions = 69;
    partial.lmr_high_history_exclusions = 70;
    total.quiet_futility_prunes = 71;
    partial.quiet_futility_prunes = 72;
    total.reverse_futility_prunes = 73;
    partial.reverse_futility_prunes = 74;
    total.razoring_prunes = 75;
    partial.razoring_prunes = 76;
    total.internal_iterative_deepening = 77;
    partial.internal_iterative_deepening = 78;
    total.probcut_searches = 79;
    partial.probcut_searches = 80;
    total.probcut_cutoffs = 81;
    partial.probcut_cutoffs = 82;
    total.singular_searches = 83;
    partial.singular_searches = 84;
    total.singular_extensions = 85;
    partial.singular_extensions = 86;
    total.multi_cut_prunes = 87;
    partial.multi_cut_prunes = 88;
    total.capture_history_updates = 89;
    partial.capture_history_updates = 90;
    total.quiet_history_updates = 91;
    partial.quiet_history_updates = 92;
    total.continuation_history_updates = 93;
    partial.continuation_history_updates = 94;
    total.tbhits = 95;
    partial.tbhits = 96;
    total.seldepth = 12;
    partial.seldepth = 19;

    koi::detail::accumulate_stats(total, partial);

    require(total.nodes == 125 && total.qnodes == 55 &&
                total.qsearch_cache_hits == 3 && total.qsearch_tt_cutoffs == 7 &&
                total.qsearch_move_generations == 11 && total.qsearch_stand_pat_cutoffs == 15 &&
                total.has_legal_move_calls == 19 && total.position_feature_extractions == 23 &&
                total.lmr_parent_feature_reuses == 27 && total.evaluation_cache_hits == 31 &&
                total.evaluation_cache_misses == 35 &&
                total.evaluation_feature_cache_misses == 39 &&
                total.correction_history_updates == 43 && total.tt_hits == 47 &&
                total.pvs_searches == 51 && total.pvs_researches == 55 &&
                total.root_pvs_searches == 59 && total.root_pvs_researches == 63 &&
                total.root_selective_candidates == 67 && total.root_selective_researches == 71 &&
                total.short_fallback_invocations == 75 && total.short_fallback_candidates == 79 &&
                total.short_fallback_overdue_candidates == 83 &&
                total.quiet_forcing_extensions == 87 && total.aspiration_researches == 91 &&
                total.check_extensions == 95 && total.king_safety_extensions == 99 &&
                total.qchecks == 103 && total.see_prunes == 107 && total.delta_prunes == 111 &&
                total.null_cutoffs == 115 && total.null_verifications == 119 &&
                total.null_repetition_skips == 123 && total.lmr_reductions == 127 &&
                total.lmr_verifications == 131 && total.lmr_king_zone_exclusions == 135 &&
                total.lmr_high_history_exclusions == 139 && total.quiet_futility_prunes == 143 &&
                total.reverse_futility_prunes == 147 && total.razoring_prunes == 151 &&
                total.internal_iterative_deepening == 155 && total.probcut_searches == 159 &&
                total.probcut_cutoffs == 163 && total.singular_searches == 167 &&
                total.singular_extensions == 171 && total.multi_cut_prunes == 175 &&
                total.capture_history_updates == 179 && total.quiet_history_updates == 183 &&
                total.continuation_history_updates == 187 && total.tbhits == 191,
            "accumulate_stats must sum every SearchStats counter");
    require(total.seldepth == 19,
            "accumulate_stats must update seldepth to the larger value");

    koi::SearchStats shallower{};
    shallower.seldepth = 7;
    koi::detail::accumulate_stats(total, shallower);
    require(total.seldepth == 19,
            "accumulate_stats must preserve a deeper existing seldepth");
}

void test_constexpr_search_helpers_stack_and_metadata_list() {
    // Compile-time checks for constexpr search helpers and stack bounds.
    constexpr auto merged = []() constexpr {
        koi::SearchStats a{};
        koi::SearchStats b{};
        a.nodes = 10;
        a.seldepth = 4;
        b.nodes = 5;
        b.seldepth = 9;
        koi::detail::accumulate_stats(a, b);
        return a;
    }();
    static_assert(merged.nodes == 15 && merged.seldepth == 9);

    constexpr auto stack_check = []() constexpr {
        koi::detail::SearchStack stack{};
        stack.frame(0).static_eval = 42;
        stack.frame(koi::detail::SearchStack::kCapacity + 99U).static_eval = -7;
        const int clamped = stack.frame(koi::detail::SearchStack::kCapacity - 1U).static_eval;
        stack.reset();
        return clamped == -7 && stack.frame(0).static_eval == 0 &&
               stack.frame(koi::detail::SearchStack::kCapacity - 1U).static_eval == 0;
    }();
    static_assert(stack_check);

    constexpr koi::MoveMetadata quiet_meta{
        koi::Move(koi::Square::from_index(12), koi::Square::from_index(28)),
        koi::PieceType::pawn, koi::PieceType::none, koi::MoveKind::quiet,
        false, false, 0, 0, 0, 0};
    constexpr koi::MoveMetadata capture_meta{
        koi::Move(koi::Square::from_index(12), koi::Square::from_index(21)),
        koi::PieceType::pawn, koi::PieceType::pawn, koi::MoveKind::capture,
        false, false, 0, 0, 0, 0};
    constexpr koi::MoveMetadata check_meta{
        koi::Move(koi::Square::from_index(3), koi::Square::from_index(39)),
        koi::PieceType::queen, koi::PieceType::none, koi::MoveKind::quiet,
        true, false, 0, 0, 0, 0};
    constexpr koi::MoveMetadata promo_meta{
        koi::Move(koi::Square::from_index(48), koi::Square::from_index(56), koi::Promotion::queen),
        koi::PieceType::pawn, koi::PieceType::none, koi::MoveKind::promotion,
        false, false, 0, 0, 0, 0};
    static_assert(koi::detail::is_quiet_non_checking_move(quiet_meta) &&
                  !koi::detail::is_forcing_move(quiet_meta));
    static_assert(koi::detail::is_forcing_move(capture_meta) &&
                  !koi::detail::is_quiet_non_checking_move(capture_meta));
    static_assert(koi::detail::is_forcing_move(check_meta) &&
                  !koi::detail::is_quiet_non_checking_move(check_meta));
    static_assert(koi::detail::is_forcing_move(promo_meta) &&
                  !koi::detail::is_quiet_non_checking_move(promo_meta));

    static_assert(std::string_view(koi::search_failure_reason_name(
                      koi::SearchFailureReason::none)) == "none");
    static_assert(std::string_view(koi::search_failure_reason_name(
                      koi::SearchFailureReason::setup_failed)) == "setup_failed");
    static_assert(std::string_view(koi::search_failure_reason_name(
                      koi::SearchFailureReason::helper_failed)) == "helper_failed");
    static_assert(std::string_view(koi::search_failure_reason_name(
                      koi::SearchFailureReason::internal_error)) == "internal_error");
    static_assert(std::string_view(koi::search_failure_reason_name(
                      static_cast<koi::SearchFailureReason>(255))) == "unknown");

    // Runtime check for MoveMetadataList copy/move prefix preservation.
    koi::MoveMetadataList source;
    require(source.push_back(quiet_meta) && source.push_back(capture_meta) &&
                source.push_back(check_meta),
            "MoveMetadataList::push_back must accept entries within capacity");
    koi::MoveMetadataList copy_ctor(source);
    require(copy_ctor.size() == 3U && copy_ctor[0].move == quiet_meta.move &&
                copy_ctor[1].move == capture_meta.move && copy_ctor[2].move == check_meta.move,
            "MoveMetadataList copy constructor must copy live prefix verbatim");
    koi::MoveMetadataList assigned;
    assigned = copy_ctor;
    koi::MoveMetadataList& alias = assigned;
    assigned = alias;  // self-assignment guard
    require(assigned.size() == 3U && assigned.back().move == check_meta.move,
            "MoveMetadataList copy/self-assignment must preserve live prefix");
    koi::MoveMetadataList moved(std::move(assigned));
    require(moved.size() == 3U && moved.front().move == quiet_meta.move &&
                moved.back().move == check_meta.move,
            "MoveMetadataList move constructor must preserve live prefix");
}

void test_quiet_forcing_view_and_direct_target_parity() {
    constexpr std::array<std::string_view, 6> kFixtures{{
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "4rrk1/1pp2pp1/p1np1n1p/4p3/2B1P3/2NP1N1P/PPP2PP1/R2Q1RK1 b - - 0 12",
        "6k1/5ppp/8/4P3/3P4/8/P4PPP/6K1 w - - 0 1",
        "r2q1rk1/pp2bppp/2n1bn2/3pp3/8/1BP2NP1/PP1P1PBP/RNBQ1RK1 b - - 0 8",
    }};

    std::size_t forcing_true = 0;
    std::size_t forcing_false = 0;
    std::size_t direct_true = 0;
    std::size_t direct_false = 0;
    std::size_t ring_true = 0;
    std::size_t ring_false = 0;
    std::size_t break_true = 0;
    std::size_t break_false = 0;

    for (const std::string_view fen : kFixtures) {
        koi::GameState root = koi::test::require_value(koi::GameState::from_fen(fen), "fixture");
        root.detach_mirror();
        const koi::PositionFeatures before = root.position_features();
        koi::PositionFeatures before_board_only = before;
        before_board_only.occupied = 0;

        koi::MoveMetadataList legal_moves;
        root.legal_moves_with_metadata(legal_moves, true, false);
        const koi::Color mover = root.side_to_move();
        const std::size_t own = mover == koi::Color::white ? 0U : 1U;
        const std::size_t enemy = 1U - own;

        for (const koi::MoveMetadata& meta : legal_moves) {
            // Direct-target and king-ring helpers: bitboard path must match board-scan path.
            const bool direct_bb = koi::detail::quiet_move_has_direct_forcing_target(before, meta);
            const bool direct_scan =
                koi::detail::quiet_move_has_direct_forcing_target(before_board_only, meta);
            require(direct_bb == direct_scan,
                    "quiet_move_has_direct_forcing_target bitboard and board-scan paths must agree");
            if (direct_bb) {
                ++direct_true;
            } else {
                ++direct_false;
            }

            const bool ring_bb = koi::detail::quiet_move_has_king_ring_target(before, meta);
            const bool ring_scan =
                koi::detail::quiet_move_has_king_ring_target(before_board_only, meta);
            require(ring_bb == ring_scan,
                    "quiet_move_has_king_ring_target bitboard and board-scan paths must agree");
            if (ring_bb) {
                ++ring_true;
            } else {
                ++ring_false;
            }

            if (koi::detail::quiet_move_has_pawn_break_target(meta)) {
                ++break_true;
            } else {
                ++break_false;
            }

            koi::GameState child = root;
            require(child.make_search_move(meta), "legal move must apply");
            const koi::PositionFeatures after_features = child.position_features();
            koi::PositionFeatures after_board_only = after_features;
            after_board_only.occupied = 0;

            koi::detail::QuietForcingAfterView view{};
            koi::detail::build_quiet_forcing_after_view(child, mover, view);
            require(view.occupied == after_features.occupied &&
                        view.enemy_pieces == after_features.colors[enemy] &&
                        view.enemy_pawns == after_features.pawns[enemy] &&
                        view.own_attacked_squares == after_features.attacked_squares[own] &&
                        view.enemy_king_zone_attacks == after_features.king_zone_attacks[enemy],
                    "QuietForcingAfterView must match PositionFeatures bit for bit");

            const bool full_bb = koi::detail::quiet_move_is_forcing(before, after_features, meta);
            const bool full_scan =
                koi::detail::quiet_move_is_forcing(before, after_board_only, meta);
            const bool compact = koi::detail::quiet_move_is_forcing(before, child, view, meta);
            const koi::detail::QuietForcingAfterView empty_view{};
            const bool empty_fallback =
                koi::detail::quiet_move_is_forcing(before, child, empty_view, meta);
            require(full_bb == full_scan && full_bb == compact && full_bb == empty_fallback,
                    "quiet_move_is_forcing bitboard, compact view, board-scan, and unbuilt-view paths must match");
            if (koi::detail::is_forcing_move(meta)) {
                require(!full_bb, "non-quiet moves must never be marked quiet-forcing");
            }
            if (full_bb) {
                ++forcing_true;
            } else {
                ++forcing_false;
            }
        }
    }

    require(forcing_true > 0 && forcing_false > 0 && direct_true > 0 && direct_false > 0 &&
                ring_true > 0 && ring_false > 0 && break_true > 0 && break_false > 0,
            "quiet forcing parity fixtures must exercise both true and false outcomes for every predicate");
}

void test_narrow_quiet_check_and_exposed_immediate_check_oracles() {
    // 1. Narrow quiet check candidates: knight check always true, corner rook check (<= 3 evasions)
    //    true, open-board queen check (>= 4 evasions) false, capture check false.
    {
        koi::GameState knight_pos = koi::test::require_value(
            koi::GameState::from_fen("4k3/8/8/8/4N3/8/8/4K3 w - - 0 1"), "knight check pos");
        const auto knight_meta = koi::test::require_value(
            knight_pos.describe_move(require_move("e4d6")), "Ne4-d6+ metadata");
        const std::uint64_t key_before = knight_pos.position_key();
        require(koi::detail::narrow_deep_quiet_check_candidate(knight_pos, knight_meta) &&
                    knight_pos.position_key() == key_before,
                "quiet knight check must be accepted without mutating state");

        // Rook e1-e8 checks black king on h8 (evasions: Kh7, Kg7 = 2 <= 3).
        koi::GameState narrow_rook = koi::test::require_value(
            koi::GameState::from_fen("7k/8/8/8/8/8/8/4RK2 w - - 0 1"), "narrow rook pos");
        const auto rook_meta = koi::test::require_value(
            narrow_rook.describe_move(require_move("e1e8")), "Re1-e8 metadata");
        const std::uint64_t rook_key = narrow_rook.position_key();
        require(koi::detail::narrow_deep_quiet_check_candidate(narrow_rook, rook_meta) &&
                    narrow_rook.position_key() == rook_key,
                "quiet rook check with <= 3 evasions must be accepted");

        // Queen a1-a5 checks black king on e5 in center (6 king evasions >= 4 -> false).
        koi::GameState wide_queen = koi::test::require_value(
            koi::GameState::from_fen("8/8/8/4k3/8/8/8/Q3K3 w - - 0 1"), "wide queen pos");
        const auto queen_meta = koi::test::require_value(
            wide_queen.describe_move(require_move("a1a5")), "Qa1-a5 metadata");
        const std::uint64_t queen_key = wide_queen.position_key();
        require(!koi::detail::narrow_deep_quiet_check_candidate(wide_queen, queen_meta) &&
                    wide_queen.position_key() == queen_key,
                "quiet queen check with >= 4 evasions must be rejected");

        // Capturing check must be rejected.
        koi::GameState cap_check = koi::test::require_value(
            koi::GameState::from_fen("4k3/8/4n3/8/8/8/8/4RK2 w - - 0 1"), "capture check pos");
        const auto cap_meta = koi::test::require_value(
            cap_check.describe_move(require_move("e1e6")), "Re1xe6 metadata");
        require(!koi::detail::narrow_deep_quiet_check_candidate(cap_check, cap_meta),
                "capture check must not qualify as a quiet check candidate");
    }

    // 2. Differential check of root_move_exposes_immediate_check against full legal reply scan.
    constexpr std::array<std::string_view, 4> kCheckFixtures{{
        "4k2r/8/8/8/8/8/4P3/4K3 w k - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "7k/8/8/3Pp3/8/8/1B5q/4K3 w - e6 0 1",
        "k7/8/8/8/8/8/4R2q/4K3 w - - 0 1",
    }};
    std::size_t exposed_true = 0;
    std::size_t exposed_false = 0;
    for (const std::string_view fen : kCheckFixtures) {
        koi::GameState root = koi::test::require_value(koi::GameState::from_fen(fen), "check fixture");
        root.detach_mirror();
        koi::MoveMetadataList root_moves;
        root.legal_moves_with_metadata(root_moves, true, false);
        for (const koi::MoveMetadata& meta : root_moves) {
            const bool actual = koi::detail::root_move_exposes_immediate_check(root, meta);
            koi::GameState child = root;
            require(child.make_search_move(meta), "root move must apply");
            bool expected = false;
            if (!child.in_check()) {
                koi::MoveMetadataList replies;
                child.legal_moves_with_metadata(replies, true, false);
                expected = std::ranges::any_of(
                    replies, [](const koi::MoveMetadata& reply) { return reply.gives_check; });
            }
            require(actual == expected,
                    "root_move_exposes_immediate_check must match full legal reply check scan");
            if (actual) {
                ++exposed_true;
            } else {
                ++exposed_false;
            }
        }
    }
    require(exposed_true > 0 && exposed_false > 0,
            "root_move_exposes_immediate_check fixtures must cover both exposed and safe moves");
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<koi::test::TestCase> tests{
        {"enabled table access", test_enabled_table_access_delegates_probe_and_store},
        {"disabled table access", test_disabled_table_access_is_a_noop_and_does_not_hide_existing_storage},
        {"table access generation", test_table_access_owns_the_generation_advance},
        {"search transposition key boundaries", test_search_transposition_key_boundaries},
        {"table access exclusive, pinned, and resize refresh",
         test_table_access_exclusive_pinned_and_resize_refresh},
        {"accumulate_stats merges all counters and max seldepth",
         test_accumulate_stats_sums_all_counters_and_takes_max_seldepth},
        {"constexpr search helpers, stack, and metadata list",
         test_constexpr_search_helpers_stack_and_metadata_list},
        {"local node budget", test_local_budget_rejects_the_first_node_at_the_limit},
        {"shared node budget", test_shared_budget_reservation_is_capped_by_the_global_limit},
        {"RootWorkerPool selective single-PV aspiration",
         test_root_worker_pool_single_pv_aspiration_handles_selective_bounds},
        {"LazySmpPool live counters, stop, and exception containment",
         test_lazy_smp_pool_live_counters_stop_and_exception_containment},
        {"RootWorkerPool progress_tick, leader_pv, and exception containment",
         test_root_worker_pool_progress_tick_leader_pv_and_exception_containment},
        {"QuietForcingAfterView and direct target bitboard/board-scan parity",
         test_quiet_forcing_view_and_direct_target_parity},
        {"narrow quiet check and root_move_exposes_immediate_check oracles",
         test_narrow_quiet_check_and_exposed_immediate_check_oracles},
    };
    return koi::test::run_tests(tests, argc, argv);
}
