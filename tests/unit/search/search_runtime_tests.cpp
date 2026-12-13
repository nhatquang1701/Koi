#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

#include "koi/detail/search_budget.hpp"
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
        const bool has_completed = std::any_of(
            lines.begin(), lines.end(), [](const koi::detail::RootLine& line) {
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

} // namespace

int main(int argc, char** argv) {
    const std::vector<koi::test::TestCase> tests{
        {"enabled table access", test_enabled_table_access_delegates_probe_and_store},
        {"disabled table access", test_disabled_table_access_is_a_noop_and_does_not_hide_existing_storage},
        {"table access generation", test_table_access_owns_the_generation_advance},
        {"local node budget", test_local_budget_rejects_the_first_node_at_the_limit},
        {"shared node budget", test_shared_budget_reservation_is_capped_by_the_global_limit},
        {"RootWorkerPool selective single-PV aspiration",
         test_root_worker_pool_single_pv_aspiration_handles_selective_bounds},
        {"LazySmpPool live counters, stop, and exception containment",
         test_lazy_smp_pool_live_counters_stop_and_exception_containment},
        {"RootWorkerPool progress_tick, leader_pv, and exception containment",
         test_root_worker_pool_progress_tick_leader_pv_and_exception_containment},
    };
    return koi::test::run_tests(tests, argc, argv);
}
