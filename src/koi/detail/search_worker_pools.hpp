#pragma once

// Worker pools for the search drivers:
//  * LazySmpPool  -- Threads > 1, Lazy SMP helpers that only deposit into the
//                    shared transposition table and report statistics;
//  * RootWorkerPool -- root-parallel workers that evaluate one root move each.
//
// They are private implementation, kept out of search_runner.cpp so the driver
// owns flow/publication and the pools own worker lifetime and error capture.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <optional>
#include <mutex>
#include <utility>
#include <vector>

#include "koi/detail/root_coordinator.hpp"
#include "koi/detail/search_constants.hpp"
#include "koi/detail/search_context.hpp"
#include "koi/detail/search_stats_support.hpp"
#include "koi/detail/thread_stack.hpp"
#include "koi/search_types.hpp"

namespace koi::detail {

// Lazy SMP helper pool. The main thread keeps running the authoritative
// iterative deepening; each helper searches the same root with a depth offset
// so it can deposit lines into the shared transposition table that the main
// thread has not reached yet. Helper results are never published -- only their
// statistics are merged once the search finishes. The pool only exists for
// Threads > 1 without a node limit, so the single-threaded path stays
// bit-for-bit deterministic.
class LazySmpPool {
public:
    LazySmpPool(std::size_t helper_count, const GameState& root, MoveMetadataList root_moves,
                const Evaluator& evaluator, TranspositionTable& table, TimeManager& time_manager,
                std::atomic_bool& stop_requested, std::mutex* evaluator_mutex,
                bool use_transposition_table,
                SearchOptions::QuietHistorySideHook quiet_history_side_hook,
                TablebaseSearchBinding tablebase_binding = {},
                Color root_color = Color::white, int contempt_cp = 0,
                SearchOrderingPool* ordering_pool = nullptr,
                EvaluatorWorkerPool* eval_worker_pool = nullptr)
        : root_(root), root_moves_(std::move(root_moves)), evaluator_(evaluator), table_(table),
          time_manager_(time_manager), stop_requested_(stop_requested),
          evaluator_mutex_(evaluator_mutex), use_transposition_table_(use_transposition_table),
          quiet_history_side_hook_(std::move(quiet_history_side_hook)),
          tablebase_binding_(std::move(tablebase_binding)), root_color_(root_color),
          contempt_cp_(contempt_cp), ordering_pool_(ordering_pool),
          eval_worker_pool_(eval_worker_pool),
          helper_stats_(std::max<std::size_t>(1, helper_count)) {
        helpers_.reserve(helper_stats_.size());
        try {
            for (std::size_t index = 0; index < helper_stats_.size(); ++index) {
                helpers_.emplace_back(spawn_worker_thread([this, index] {
                    helper_loop(index);
                }));
            }
        } catch (...) {
            stop();
            throw;
        }
    }

    LazySmpPool(const LazySmpPool&) = delete;
    LazySmpPool& operator=(const LazySmpPool&) = delete;

    ~LazySmpPool() {
        stop();
    }

    void stop() noexcept {
        stopping_.store(true, std::memory_order_relaxed);
        helper_abort_.store(true, std::memory_order_relaxed);
        for (WorkerThread& helper : helpers_) {
            if (helper.joinable()) {
                helper.join();
            }
        }
    }

    [[nodiscard]] SearchStats stats() const noexcept {
        SearchStats total{};
        for (const SearchStats& helper : helper_stats_) {
            accumulate_stats(total, helper);
        }
        return total;
    }

    // Live totals for the `info` stream. The search reports node counts while
    // helpers are still working, so the published NPS must include the traffic
    // helpers already generated; otherwise a threaded search under-reports its
    // own speed by the helper share. Each helper publishes the counters of the
    // iteration it just finished, so the totals are monotonic and never
    // double-count. `seldepth` keeps the maximum rather than a sum.
    [[nodiscard]] std::uint64_t live_nodes() const noexcept {
        return live_nodes_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] std::uint64_t live_qnodes() const noexcept {
        return live_qnodes_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] std::uint64_t live_tt_hits() const noexcept {
        return live_tt_hits_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] std::uint64_t live_tbhits() const noexcept {
        return live_tbhits_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] int live_seldepth() const noexcept {
        return live_seldepth_.load(std::memory_order_relaxed);
    }

    // The main driver publishes the depth it is about to search so helpers can
    // keep pace with it instead of re-walking the shallow iterations the main
    // thread has already finished. Depositing deeper lines into the shared
    // table is the only way a helper can pay for itself.
    void publish_depth(int depth) noexcept {
        main_depth_.store(depth, std::memory_order_relaxed);
    }

    // A helper that throws (bad_alloc under memory pressure, an evaluator
    // failure) must not let the exception cross the thread entry point, which
    // would call std::terminate and take the whole engine down. The failure is
    // recorded here and surfaced to the driver, which stops deepening and
    // publishes the best completed iteration (or the abort-safe fallback).
    [[nodiscard]] bool failed() const noexcept {
        return failed_.load(std::memory_order_relaxed);
    }

private:
    // A helper's counters are appended to the live totals once the batch or
    // iteration returns; the helper is the only writer of its own counters, so
    // the relaxed read-modify-write cannot double-count.
    void publish_live_deltas(const std::uint64_t nodes, const std::uint64_t qnodes,
                             const std::uint64_t tt_hits, const std::uint64_t tbhits,
                             const int seldepth) noexcept {
        if (nodes != 0) {
            live_nodes_.fetch_add(nodes, std::memory_order_relaxed);
        }
        if (qnodes != 0) {
            live_qnodes_.fetch_add(qnodes, std::memory_order_relaxed);
        }
        if (tt_hits != 0) {
            live_tt_hits_.fetch_add(tt_hits, std::memory_order_relaxed);
        }
        if (tbhits != 0) {
            live_tbhits_.fetch_add(tbhits, std::memory_order_relaxed);
        }
        int current = live_seldepth_.load(std::memory_order_relaxed);
        while (seldepth > current &&
               !live_seldepth_.compare_exchange_weak(current, seldepth,
                                                     std::memory_order_relaxed)) {
        }
    }

    void record_failure() noexcept {
        failed_.store(true, std::memory_order_relaxed);
        helper_abort_.store(true, std::memory_order_relaxed);
    }

    void helper_loop(std::size_t helper_index) noexcept {
        try {
            helper_body(helper_index);
        } catch (...) {
            record_failure();
        }
    }

    [[nodiscard]] static constexpr int next_helper_depth(
        int depth, const int published, const std::size_t helper_index) noexcept {
        // Stagger depths across helpers so threads diversify across d, d+1, and
        // d+2 instead of colliding at full bounds in lockstep.
        static constexpr std::array<int, 20> kSkipSize{
            1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4};
        static constexpr std::array<int, 20> kSkipPhase{
            0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7};
        const std::size_t skip_slot = helper_index % kSkipSize.size();
        const int skip_size = kSkipSize[skip_slot];
        const int skip_phase = kSkipPhase[skip_slot];

        if (depth < published) {
            depth = published;
        }
        while (depth <= published + 2 && depth < kMaximumSearchDepth &&
               (((depth + skip_phase) / skip_size) % 2) != 0) {
            ++depth;
        }
        if (depth == published && (helper_index % 2) == 0 && depth < kMaximumSearchDepth) {
            ++depth;
        }
        return depth;
    }

    [[nodiscard]] static constexpr AspirationState build_helper_aspiration(
        const int depth, const std::size_t helper_index,
        const std::optional<int>& previous_score,
        const std::int64_t mean_squared_score) noexcept {
        AspirationState aspiration = SearchPolicy::begin_aspiration(
            depth, previous_score.has_value(), previous_score.value_or(0),
            mean_squared_score, static_cast<int>((helper_index % 3) * 3));
        if (aspiration.active) {
            const int asymmetry = (helper_index & 1U) != 0U ? 2 : -2;
            aspiration.alpha = std::max(-kInfinity, aspiration.alpha - std::max(0, -asymmetry));
            aspiration.beta = std::min(kInfinity, aspiration.beta + std::max(0, asymmetry));
        }
        return aspiration;
    }

    [[nodiscard]] bool run_helper_iteration(
        const std::size_t helper_index, SearchContext& context, GameState& state,
        const int depth, AspirationState& aspiration, int& final_score,
        PrincipalVariation& best_pv) {
        for (;;) {
            PrincipalVariation pv;
            context.begin_iteration(&helper_abort_);
            std::uint64_t flushed_nodes = 0;
            std::uint64_t flushed_qnodes = 0;
            std::uint64_t flushed_tt_hits = 0;
            std::uint64_t flushed_tbhits = 0;
            context.progress_probe = [this, &context, &flushed_nodes, &flushed_qnodes,
                                      &flushed_tt_hits, &flushed_tbhits]() noexcept {
                const std::uint64_t delta_nodes = context.stats.nodes - flushed_nodes;
                const std::uint64_t delta_qnodes = context.stats.qnodes - flushed_qnodes;
                if (delta_nodes + delta_qnodes < 4096ULL) {
                    return;
                }
                const std::uint64_t delta_tt_hits = context.stats.tt_hits - flushed_tt_hits;
                const std::uint64_t delta_tbhits = context.stats.tbhits - flushed_tbhits;
                flushed_nodes = context.stats.nodes;
                flushed_qnodes = context.stats.qnodes;
                flushed_tt_hits = context.stats.tt_hits;
                flushed_tbhits = context.stats.tbhits;
                publish_live_deltas(delta_nodes, delta_qnodes, delta_tt_hits,
                                    delta_tbhits, context.stats.seldepth);
            };

            const int attempt_depth = depth >= 8 ?
                std::max(7, depth - std::min(2, aspiration.failed_high_count)) : depth;
            const int score = context.negamax(
                state, attempt_depth, aspiration.alpha, aspiration.beta, 0, pv);
            publish_live_deltas(
                context.stats.nodes - flushed_nodes,
                context.stats.qnodes - flushed_qnodes,
                context.stats.tt_hits - flushed_tt_hits,
                context.stats.tbhits - flushed_tbhits,
                context.stats.seldepth);
            context.progress_probe = {};
            accumulate_stats(helper_stats_[helper_index], context.stats);

            if (stopping_.load(std::memory_order_relaxed) ||
                stop_requested_.load(std::memory_order_relaxed) ||
                context.aborted) {
                return false;
            }
            if (pv.length > 0) {
                best_pv = pv;
            }
            final_score = score;
            const bool failed_low = aspiration.active &&
                score <= aspiration.alpha && aspiration.alpha > -kInfinity;
            const bool failed_high = aspiration.active &&
                score >= aspiration.beta && aspiration.beta < kInfinity;
            if (!SearchPolicy::step_aspiration(
                    aspiration, failed_low, failed_high, score, true)) {
                return true;
            }
            if (failed_high && pv.length > 0) {
                context.root_move_hint = pv.moves[0];
            }
        }
    }

    void helper_body(std::size_t helper_index) {
        static_assert(next_helper_depth(1, 5, 0) >= 5 &&
                          next_helper_depth(1, 5, 1) >= 5 &&
                          next_helper_depth(kMaximumSearchDepth, kMaximumSearchDepth, 0) ==
                              kMaximumSearchDepth &&
                          !build_helper_aspiration(kAspirationMinimumDepth - 1, 0, 50, 0).active &&
                          !build_helper_aspiration(kAspirationMinimumDepth, 0, std::nullopt, 0).active &&
                          build_helper_aspiration(kAspirationMinimumDepth, 0, 50, 0).active &&
                          build_helper_aspiration(kAspirationMinimumDepth, 0, 50, 0).alpha <
                              build_helper_aspiration(kAspirationMinimumDepth, 3, 50, 0).alpha &&
                          build_helper_aspiration(kAspirationMinimumDepth, 3, 50, 0).beta >
                              build_helper_aspiration(kAspirationMinimumDepth, 0, 50, 0).beta,
                      "LazySmpPool depth-stagger and asymmetric aspiration invariants failed");
        // A helper owns its own position copy, ordering tables and evaluator
        // worker; only the transposition table and the time budget are shared.
        // The published depth is re-read at the top of every iteration so a
        // late-starting helper skips shallow plies already finished by the main
        // thread while a helper already ahead keeps its own progress.
        GameState state = root_;
        // Declare leases before context_storage so SearchContext is destroyed
        // before pooled tables and evaluator workers return to their pools.
        SearchOrderingPool::Lease ordering_lease;
        if (ordering_pool_ != nullptr) {
            ordering_lease = ordering_pool_->acquire();
        }
        EvaluatorWorkerPool::Lease eval_worker_lease;
        if (eval_worker_pool_ != nullptr) {
            eval_worker_lease = eval_worker_pool_->acquire(evaluator_);
        }
        auto context_storage = std::make_unique<SearchContext>(
            evaluator_, table_, time_manager_, stop_requested_, nullptr, evaluator_mutex_,
            &root_moves_, use_transposition_table_, quiet_history_side_hook_, tablebase_binding_,
            root_color_, contempt_cp_, ordering_lease.tables.get(), eval_worker_lease.worker.get());
        SearchContext& context = *context_storage;
        const std::uint64_t root_tt_key = detail::search_transposition_key(state);

        std::optional<int> previous_score;
        std::int64_t mean_squared_score = 0;
        std::optional<Move> previous_best_move;
        int last_completed_depth = 0;
        int depth = 1;
        SearchTableAccess::ScopedSessionPin tt_pin(context.table_access);
        while (!stopping_.load(std::memory_order_relaxed) &&
               !stop_requested_.load(std::memory_order_relaxed) &&
               !time_manager_.should_stop(0) && depth <= kMaximumSearchDepth) {
            context.refresh_budget_tuning();
            context.table_access.refresh_pin_if_resized();
            const int published = std::max(1, main_depth_.load(std::memory_order_relaxed));
            depth = next_helper_depth(depth, published, helper_index);

            const bool jumped_depths = (depth - last_completed_depth) > 1;
            if (jumped_depths) {
                // Let the shared TT supply the freshest main-thread best move
                // rather than overwriting it with a stale helper guess.
                context.root_move_hint.reset();
                if (const std::optional<TranspositionEntry> tt_root =
                        context.table_access.probe(root_tt_key, 0);
                    tt_root.has_value() && std::abs(tt_root->score) < (kMateThreshold - 1'000)) {
                    previous_score = tt_root->score;
                }
            } else {
                context.root_move_hint = previous_best_move;
            }

            AspirationState aspiration = build_helper_aspiration(
                depth, helper_index, previous_score, mean_squared_score);
            int final_score = 0;
            PrincipalVariation best_pv;
            const bool iteration_completed = run_helper_iteration(
                helper_index, context, state, depth, aspiration, final_score, best_pv);
            if (stopping_.load(std::memory_order_relaxed) ||
                stop_requested_.load(std::memory_order_relaxed) ||
                !iteration_completed) {
                break;
            }
            mean_squared_score = SearchPolicy::next_aspiration_mean_squared_score(
                previous_score.has_value(), mean_squared_score, final_score);
            previous_score = final_score;
            last_completed_depth = depth;
            if (best_pv.length > 0) {
                previous_best_move = best_pv.moves[0];
            }
            ++depth;
        }
    }

    GameState root_;
    MoveMetadataList root_moves_;
    const Evaluator& evaluator_;
    TranspositionTable& table_;
    TimeManager& time_manager_;
    std::atomic_bool& stop_requested_;
    std::mutex* evaluator_mutex_ = nullptr;
    bool use_transposition_table_ = true;
    SearchOptions::QuietHistorySideHook quiet_history_side_hook_;
    TablebaseSearchBinding tablebase_binding_;
    Color root_color_ = Color::white;
    int contempt_cp_ = 0;
    SearchOrderingPool* ordering_pool_ = nullptr;
    EvaluatorWorkerPool* eval_worker_pool_ = nullptr;
    std::vector<WorkerThread> helpers_;
    std::vector<SearchStats> helper_stats_;
    std::atomic<int> main_depth_{1};
    std::atomic_bool stopping_{false};
    std::atomic_bool helper_abort_{false};
    std::atomic_bool failed_{false};
    // Keep read-mostly control atomics (checked every 256 nodes by every
    // worker) on a separate cache line from write-heavy helper telemetry
    // counters on both 64-byte x86-64 and 128-byte Apple Silicon lines.
    [[maybe_unused]] std::array<std::uint8_t, 128> control_counter_pad_{};
    std::atomic<std::uint64_t> live_nodes_{0};
    std::atomic<std::uint64_t> live_qnodes_{0};
    std::atomic<std::uint64_t> live_tt_hits_{0};
    std::atomic<std::uint64_t> live_tbhits_{0};
    std::atomic<int> live_seldepth_{0};
};

class RootWorkerPool {
public:
    RootWorkerPool(std::size_t worker_count, const Evaluator& evaluator, TranspositionTable& table,
                   TimeManager& time_manager, std::atomic_bool& stop_requested,
                   std::atomic<std::uint64_t>* global_nodes, std::mutex* evaluator_mutex,
                   bool use_transposition_table,
                   SearchOptions::QuietHistorySideHook quiet_history_side_hook = {},
                   TablebaseSearchBinding tablebase_binding = {},
                   Color root_color = Color::white, int contempt_cp = 0,
                   SearchOrderingPool* ordering_pool = nullptr,
                   EvaluatorWorkerPool* eval_worker_pool = nullptr)
        : worker_count_(std::max<std::size_t>(1, worker_count)), evaluator_(evaluator), table_(table),
          time_manager_(time_manager), stop_requested_(stop_requested), global_nodes_(global_nodes),
          evaluator_mutex_(evaluator_mutex), use_transposition_table_(use_transposition_table),
          quiet_history_side_hook_(std::move(quiet_history_side_hook)),
          tablebase_binding_(std::move(tablebase_binding)), root_color_(root_color),
          contempt_cp_(contempt_cp), ordering_pool_(ordering_pool),
          eval_worker_pool_(eval_worker_pool), worker_stats_(worker_count_),
          live_visited_(worker_count_) {
        workers_.reserve(worker_count_);
        try {
            for (std::size_t index = 0; index < worker_count_; ++index) {
                workers_.emplace_back(spawn_worker_thread([this, index] {
                    worker_loop(index);
                }));
            }
        } catch (...) {
            shutdown();
            throw;
        }
    }

    RootWorkerPool(const RootWorkerPool&) = delete;
    RootWorkerPool& operator=(const RootWorkerPool&) = delete;

    ~RootWorkerPool() {
        shutdown();
    }

    void run(const GameState& root, const MoveMetadataList& root_moves, int depth,
             bool root_check_extension, const std::vector<std::size_t>& stable_root_indices,
             std::vector<RootLine>& lines, bool use_root_pvs, int root_static_eval,
             int window_alpha, int window_beta, SearchStats& stats, bool& aborted,
             bool& window_failed_low, bool& window_failed_high,
             const std::vector<int>& move_previous_scores,
             const std::vector<bool>& move_has_previous, bool multi_pv) {
        auto job = std::make_shared<Job>();
        job->root = &root;
        job->root_moves = &root_moves;
        job->depth = depth;
        job->root_check_extension = root_check_extension;
        job->stable_root_indices = &stable_root_indices;
        job->lines = &lines;
        job->worker_stats = &worker_stats_;
        job->use_root_pvs = use_root_pvs;
        job->root_static_eval = root_static_eval;
        job->window_alpha = window_alpha;
        job->window_beta = window_beta;
        job->move_previous_scores = &move_previous_scores;
        job->move_has_previous = &move_has_previous;
        job->multi_pv = multi_pv;
        job->root_alpha.store(window_alpha, std::memory_order_relaxed);
        job->root_in_check = root.in_check();
        if (depth == 1) {
            job->root_features = root.position_features();
        }

        {
            std::lock_guard lock(mutex_);
            ++sequence_;
            job->sequence = sequence_;
            finished_workers_ = 0;
            job_ = job;
        }
        work_available_.notify_all();

        {
            std::unique_lock lock(mutex_);
            while (finished_workers_ != worker_count_ &&
                   !failed_.load(std::memory_order_relaxed)) {
                if (!progress_tick) {
                    // No interim tick configured: the original predicate wait.
                    work_finished_.wait(lock, [this] {
                        return finished_workers_ == worker_count_ ||
                            failed_.load(std::memory_order_relaxed);
                    });
                    continue;
                }
                const std::chrono::milliseconds interval =
                    std::max(std::chrono::milliseconds{1}, progress_tick_interval);
                work_finished_.wait_for(lock, interval, [this] {
                    return finished_workers_ == worker_count_ ||
                        failed_.load(std::memory_order_relaxed);
                });
                if (finished_workers_ == worker_count_ ||
                    failed_.load(std::memory_order_relaxed)) {
                    break;
                }
                // A tick publishes interim progress from the runner thread
                // only. It runs outside the job mutex and its failure cannot
                // affect the search or the completion accounting.
                const std::function<void()> tick = progress_tick;
                lock.unlock();
                try {
                    tick();
                } catch (...) {
                }
                lock.lock();
            }
        }

        if (failed_.load(std::memory_order_relaxed)) {
            // A failed worker exits without advancing finished_workers_.  Abort
            // and join every worker here so survivors cannot touch caller-owned
            // root buffers after run() returns.
            shutdown();
        }

        stats = {};
        for (const SearchStats& worker_stats : worker_stats_) {
            accumulate_stats(stats, worker_stats);
        }
        aborted = failed_.load(std::memory_order_relaxed) ||
            job->aborted.load(std::memory_order_relaxed) ||
            stop_requested_.load(std::memory_order_relaxed);
        window_failed_high = job->window_failed_high.load(std::memory_order_relaxed);
        window_failed_low = false;
        if (!aborted && !window_failed_high && window_alpha > -kInfinity) {
            const bool has_completed_score_above_alpha = std::ranges::any_of(
                lines, [window_alpha](const RootLine& line) {
                    return line.completed && line.score > window_alpha;
                });
            // Match the serial and Lazy SMP drivers: any completed in-window
            // root line satisfies the aspiration floor even when selective
            // pruning ran inside the subtree. Requiring `!child_selective_bound`
            // forced six spurious fail-low retries on every depth >= 4
            // single-PV RootWorkerPool search.
            window_failed_low = !has_completed_score_above_alpha;
        }
    }

    // Runner-thread interim-progress hook. While the pool runs, `run` wakes
    // every `progress_tick_interval` and calls the tick outside the job mutex
    // so the runner can publish refreshed info lines. An empty tick keeps the
    // plain predicate wait. Both members are set by the runner before run().
    std::function<void()> progress_tick;
    std::chrono::milliseconds progress_tick_interval{250};

    // Sum of the per-worker visited-node high-water marks. Monotonic for the
    // pool lifetime and read by the runner thread only.
    [[nodiscard]] std::uint64_t live_visited() const noexcept {
        std::uint64_t total = 0;
        for (const std::atomic<std::uint64_t>& slot : live_visited_) {
            total += slot.load(std::memory_order_relaxed);
        }
        return total;
    }

    [[nodiscard]] bool failed() const noexcept {
        return failed_.load(std::memory_order_relaxed);
    }

    // The freshest published root-line PV for the rank-one interim in-flight
    // line. Read under `mutex_`; persists across per-attempt line resets.
    [[nodiscard]] PrincipalVariation leader_pv_copy() {
        std::lock_guard lock(mutex_);
        return has_leader_pv_ ? leader_pv_ : PrincipalVariation{};
    }

private:
    struct Job {
        const GameState* root = nullptr;
        const MoveMetadataList* root_moves = nullptr;
        int depth = 0;
        bool root_check_extension = false;
        const std::vector<std::size_t>* stable_root_indices = nullptr;
        std::vector<RootLine>* lines = nullptr;
        std::vector<SearchStats>* worker_stats = nullptr;
        std::optional<PositionFeatures> root_features;
        int root_static_eval = 0;
        std::atomic<std::size_t> next_move = 0;
        std::atomic<int> root_alpha = -kInfinity;
        int window_alpha = -kInfinity;
        int window_beta = kInfinity;
        std::atomic_bool window_failed_high = false;
        std::atomic_bool aborted = false;
        bool use_root_pvs = false;
        std::uint64_t sequence = 0;
        // Per-move aspiration hints for the MultiPV path: the previous
        // completed score of each parallel root move, used to narrow the
        // search window around it.  Non-owning pointers remain valid while run() waits.
        const std::vector<int>* move_previous_scores = nullptr;
        const std::vector<bool>* move_has_previous = nullptr;
        bool multi_pv = false;
        bool root_in_check = false;
        // Protected by `RootWorkerPool::mutex_`; tracks the best ranked root
        // line finished so far in this job so interim reports publish the
        // actual leader PV instead of whichever bad move finished last.
        bool has_move_zero = false;
        std::optional<std::size_t> best_line_index;
    };

    void worker_loop(std::size_t worker_index) noexcept {
        // Mirror LazySmpPool: a throwing root worker (bad_alloc under memory
        // pressure, condition-variable/system_error) must not cross the thread
        // entry point, which would call std::terminate and take the engine down.
        try {
            worker_body(worker_index);
        } catch (...) {
            failed_.store(true, std::memory_order_relaxed);
            std::lock_guard lock(mutex_);
            if (job_) {
                job_->aborted.store(true, std::memory_order_relaxed);
            }
            stopping_ = true;
            work_available_.notify_all();
            work_finished_.notify_all();
        }
    }

    struct RootMoveOutcome {
        PrincipalVariation child_pv;
        int score = 0;
        int score_alpha = -kInfinity;
        bool completed = false;
        bool exact = false;
        bool child_selective_bound = false;
        bool child_lower_bound = false;
    };

    static void seed_worker_root_frame(SearchContext& context, const Job& job) noexcept {
        // The serial root search initializes ply zero before descending into
        // its children. Root-parallel workers start directly at ply one, so
        // seed the same parent snapshot from the already computed root
        // evaluation; this keeps improving/opponent-worsening and reduction
        // hindsight identical without an extra evaluator call.
        detail::SearchFrame& root_frame = context.stack.frame(0);
        root_frame.static_eval = job.root_static_eval;
        root_frame.static_eval_valid = true;
        root_frame.in_check = job.root_in_check;
        root_frame.previous_move = Move::no_move();
        root_frame.current_move = Move::no_move();
        root_frame.move_count = 0;
        root_frame.reduction = 0;
        root_frame.cutoff_count = 0;
        root_frame.tt_pv = true;
    }

    [[nodiscard]] int compute_child_depth(
        const Job& job, const MoveMetadata& root_move, GameState& child,
        SearchContext& context) const {
        int child_depth = job.depth - 1 + (job.root_check_extension ? 1 : 0);
        if (job.depth == 1 && job.root_features.has_value() &&
            !root_move.is_capture() && !root_move.gives_check &&
            root_move.move.promotion() == Promotion::none &&
            quiet_move_has_direct_forcing_target(*job.root_features, root_move)) {
            QuietForcingAfterView after_view;
            build_quiet_forcing_after_view(child, root_color_, after_view);
            if (quiet_move_is_forcing(*job.root_features, child, after_view, root_move)) {
                ++context.stats.quiet_forcing_extensions;
                ++child_depth;
            }
        }
        return child_depth;
    }

    static void compute_move_window(
        const Job& job, const std::size_t move_index,
        int& move_alpha, int& move_beta) noexcept {
        move_alpha = job.window_alpha;
        move_beta = job.window_beta;
        // MultiPV per-move aspiration: narrow the window around this move's
        // previous completed score when one exists. The full job window
        // remains the outer bound so a failed aspiration widens in-place.
        if (job.multi_pv &&
            job.move_has_previous != nullptr &&
            job.move_previous_scores != nullptr &&
            move_index < job.move_has_previous->size() &&
            move_index < job.move_previous_scores->size() &&
            (*job.move_has_previous)[move_index]) {
            const int aspiration_span =
                kAspirationWindow + std::min(32, job.depth * 2);
            move_alpha = std::max(
                job.window_alpha, (*job.move_previous_scores)[move_index] - aspiration_span);
            move_beta = std::min(
                job.window_beta, (*job.move_previous_scores)[move_index] + aspiration_span);
        }
    }

    [[nodiscard]] static RootMoveOutcome search_root_move_window(
        SearchContext& context, const Job& job, GameState& child,
        const MoveMetadata& root_move, const std::size_t move_index,
        const int child_depth, const int check_extensions_remaining,
        int move_alpha, int move_beta) {
        RootMoveOutcome outcome;
        outcome.score_alpha = move_alpha;
        const int shared_alpha = job.root_alpha.load(std::memory_order_relaxed);
        const bool scout =
            job.use_root_pvs && move_index != 0 && shared_alpha > job.window_alpha;

        if (scout) {
            ++context.stats.root_pvs_searches;
            outcome.score_alpha = shared_alpha;
            bool scout_selective_bound = false;
            outcome.score = -context.negamax(
                child, child_depth, -shared_alpha - 1, -shared_alpha, 1,
                outcome.child_pv, root_move.move, true, check_extensions_remaining,
                Move::no_move(), nullptr, &scout_selective_bound, nullptr,
                &outcome.child_lower_bound);
            outcome.child_selective_bound = scout_selective_bound;
            if (!context.aborted && outcome.score >= shared_alpha) {
                ++context.stats.root_pvs_researches;
                outcome.child_pv = {};
                // A scout returning exactly root alpha may be an upper-bound
                // hit rather than an exact tie. Re-search equality from the
                // full aspiration floor so deterministic stable-index ranking
                // sees every genuinely equal line.
                const int research_alpha = outcome.score > shared_alpha ?
                    shared_alpha : job.window_alpha;
                outcome.score_alpha = research_alpha;
                bool research_selective_bound = false;
                outcome.score = -context.negamax(
                    child, child_depth, -move_beta, -research_alpha, 1,
                    outcome.child_pv, root_move.move, true, check_extensions_remaining,
                    Move::no_move(), nullptr, &research_selective_bound, nullptr,
                    &outcome.child_lower_bound);
                outcome.child_selective_bound = research_selective_bound;
                outcome.completed = !context.aborted &&
                    outcome.score > research_alpha && outcome.score < move_beta;
                outcome.exact = outcome.score > research_alpha &&
                    outcome.score < move_beta && !outcome.child_selective_bound;
            }
            return outcome;
        }

        outcome.score = -context.negamax(
            child, child_depth, -move_beta, -move_alpha, 1,
            outcome.child_pv, root_move.move, true, check_extensions_remaining,
            Move::no_move(), nullptr, &outcome.child_selective_bound, nullptr,
            &outcome.child_lower_bound);
        // A narrowed MultiPV per-move window that fails must widen inside the
        // worker because the runner's aspiration retry does not rerun MultiPV
        // iterations.
        if (!context.aborted &&
            (move_alpha > job.window_alpha || move_beta < job.window_beta) &&
            (outcome.score <= move_alpha || outcome.score >= move_beta)) {
            ++context.stats.root_pvs_researches;
            outcome.child_pv = {};
            bool widen_selective_bound = false;
            outcome.score = -context.negamax(
                child, child_depth, -job.window_beta, -job.window_alpha, 1,
                outcome.child_pv, root_move.move, true, check_extensions_remaining,
                Move::no_move(), nullptr, &widen_selective_bound, nullptr,
                &outcome.child_lower_bound);
            outcome.child_selective_bound = widen_selective_bound;
            outcome.score_alpha = job.window_alpha;
            move_alpha = job.window_alpha;
            move_beta = job.window_beta;
        }
        outcome.completed =
            !context.aborted && outcome.score > move_alpha && outcome.score < move_beta;
        outcome.exact = outcome.score > move_alpha &&
            outcome.score < move_beta && !outcome.child_selective_bound;
        return outcome;
    }

    [[nodiscard]] static constexpr bool root_line_outranks(
        const RootLine& candidate, const RootLine& incumbent) noexcept {
        if (candidate.completed != incumbent.completed) {
            return candidate.completed;
        }
        if (candidate.score != incumbent.score) {
            return candidate.score > incumbent.score;
        }
        if (candidate.exact != incumbent.exact) {
            return candidate.exact;
        }
        return candidate.stable_index < incumbent.stable_index;
    }

    void publish_root_line(
        Job& job, const std::size_t move_index, const Move root_move,
        const RootMoveOutcome& outcome) {
        std::lock_guard line_lock(mutex_);
        RootLine& line = (*job.lines)[move_index];
        line.searched = true;
        line.score = outcome.score;
        line.stable_index = (*job.stable_root_indices)[move_index];
        line.pv.prepend(root_move, outcome.child_pv);
        line.completed = outcome.completed;
        line.exact = outcome.exact;
        line.selective_bound = outcome.child_selective_bound;
        // A non-selective fail-low is an upper bound for this root move at the
        // alpha used by its final search. A selective fail-low is safe only
        // when the child explicitly proved a lower bound before negation.
        line.safe_upper_bound = !outcome.exact && outcome.score <= outcome.score_alpha &&
            (!outcome.child_selective_bound || outcome.child_lower_bound);
        line.selective_upper_bound =
            outcome.child_selective_bound && outcome.child_lower_bound;
        if (move_index == 0) {
            job.has_move_zero = true;
        }
        if (line.pv.length > 0) {
            if (!job.best_line_index.has_value() ||
                root_line_outranks(line, (*job.lines)[*job.best_line_index])) {
                job.best_line_index = move_index;
            }
            const RootLine& job_best = (*job.lines)[*job.best_line_index];
            if (!has_leader_pv_ || job.has_move_zero ||
                (job_best.completed && job_best.score >= leader_score_)) {
                leader_pv_ = job_best.pv;
                leader_score_ = job_best.score;
                has_leader_pv_ = true;
            }
        }
    }

    void search_root_move(
        SearchContext& context, Job& job, const std::size_t move_index) {
        const MoveMetadata& root_move = (*job.root_moves)[move_index];
        try {
            GameState child = *job.root;
            if (!child.make_search_move(root_move)) {
                // Root metadata is generated from the unchanged job position;
                // a failed application signals a broken root contract.
                context.request_abort();
                job.aborted.store(true, std::memory_order_relaxed);
                return;
            }

            const int child_depth = compute_child_depth(job, root_move, child, context);
            const int check_extensions_remaining = job.root_check_extension ?
                kMaximumCheckExtensionsPerPath - 1 : kMaximumCheckExtensionsPerPath;
            int move_alpha = job.window_alpha;
            int move_beta = job.window_beta;
            compute_move_window(job, move_index, move_alpha, move_beta);

            const RootMoveOutcome outcome = search_root_move_window(
                context, job, child, root_move, move_index, child_depth,
                check_extensions_remaining, move_alpha, move_beta);
            // Match the serial and Lazy SMP drivers: any root move reaching
            // the single-PV aspiration ceiling fails high and widens beta.
            if (job.window_beta < kInfinity && outcome.score >= job.window_beta) {
                job.window_failed_high.store(true, std::memory_order_relaxed);
            }
            if (context.aborted) {
                job.aborted.store(true, std::memory_order_relaxed);
                return;
            }
            if (!child.native_shadow_consistent()) {
                context.request_abort();
                job.aborted.store(true, std::memory_order_relaxed);
                return;
            }

            int observed_alpha = job.root_alpha.load(std::memory_order_relaxed);
            while (outcome.completed && outcome.score > observed_alpha &&
                   !job.root_alpha.compare_exchange_weak(
                       observed_alpha, outcome.score, std::memory_order_relaxed,
                       std::memory_order_relaxed)) {
            }

            publish_root_line(job, move_index, root_move.move, outcome);
        } catch (...) {
            failed_.store(true, std::memory_order_relaxed);
            context.request_abort();
            job.aborted.store(true, std::memory_order_relaxed);
        }
    }

    void worker_body(std::size_t worker_index) {
        // Root jobs are authoritative. The striped table keeps concurrent
        // probe/store activity safe without requiring a serial confirmation.
        // Declare leases before context_storage so SearchContext is destroyed
        // before pooled tables and evaluator workers return to their pools.
        SearchOrderingPool::Lease ordering_lease;
        if (ordering_pool_ != nullptr) {
            ordering_lease = ordering_pool_->acquire();
        }
        EvaluatorWorkerPool::Lease eval_worker_lease;
        if (eval_worker_pool_ != nullptr) {
            eval_worker_lease = eval_worker_pool_->acquire(evaluator_);
        }
        auto context_storage = std::make_unique<SearchContext>(
            evaluator_, table_, time_manager_, stop_requested_, global_nodes_,
            evaluator_mutex_, nullptr, use_transposition_table_, quiet_history_side_hook_,
            tablebase_binding_, root_color_, contempt_cp_, ordering_lease.tables.get(),
            eval_worker_lease.worker.get());
        SearchContext& context = *context_storage;
        std::uint64_t seen_sequence = 0;
        std::uint64_t cumulative_visited = 0;

        for (;;) {
            std::shared_ptr<Job> job;
            {
                std::unique_lock lock(mutex_);
                work_available_.wait(lock, [this, seen_sequence] {
                    return stopping_ || (job_ != nullptr && job_->sequence != seen_sequence);
                });
                if (stopping_) {
                    return;
                }
                job = job_;
            }

            SearchTableAccess::ScopedSessionPin tt_pin(context.table_access);
            seen_sequence = job->sequence;
            // Cumulative visited nodes completed before this job. The per-job
            // stats reset in begin_iteration(), so adding running job counters
            // yields a monotonic high-water mark for interim progress lines.
            const std::uint64_t job_base = cumulative_visited;
            context.begin_iteration(&job->aborted);
            seed_worker_root_frame(context, *job);

            while (!job->aborted.load(std::memory_order_relaxed) &&
                   !stop_requested_.load(std::memory_order_relaxed)) {
                const std::size_t move_index =
                    job->next_move.fetch_add(1, std::memory_order_relaxed);
                if (move_index >= job->root_moves->size()) {
                    break;
                }
                search_root_move(context, *job, move_index);
                // Refresh this worker's high-water mark so the runner's
                // interim tick can sum live traffic without touching the
                // worker-local context.
                live_visited_[worker_index].store(
                    job_base + context.stats.nodes + context.stats.qnodes,
                    std::memory_order_relaxed);
            }

            cumulative_visited = job_base + context.stats.nodes + context.stats.qnodes;
            live_visited_[worker_index].store(cumulative_visited, std::memory_order_relaxed);
            (*job->worker_stats)[worker_index] = context.stats;
            {
                std::lock_guard lock(mutex_);
                ++finished_workers_;
            }
            work_finished_.notify_one();
        }
    }

    void shutdown() noexcept {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
            if (job_) {
                job_->aborted.store(true, std::memory_order_relaxed);
            }
        }
        work_available_.notify_all();
        for (WorkerThread& worker : workers_) {
            if (worker.joinable()) {
                worker.join();
            }
        }
    }

    const std::size_t worker_count_;
    const Evaluator& evaluator_;
    TranspositionTable& table_;
    TimeManager& time_manager_;
    std::atomic_bool& stop_requested_;
    std::atomic<std::uint64_t>* global_nodes_;
    std::mutex* evaluator_mutex_;
    bool use_transposition_table_;
    SearchOptions::QuietHistorySideHook quiet_history_side_hook_;
    TablebaseSearchBinding tablebase_binding_;
    Color root_color_ = Color::white;
    int contempt_cp_ = 0;
    SearchOrderingPool* ordering_pool_ = nullptr;
    EvaluatorWorkerPool* eval_worker_pool_ = nullptr;
    std::vector<WorkerThread> workers_;
    std::vector<SearchStats> worker_stats_;
    // Per-worker visited-node high-water marks, cumulative across jobs. Each
    // worker is the only writer of its own slot; the runner thread sums them
    // for interim `info` lines while the job is still running.
    std::vector<std::atomic<std::uint64_t>> live_visited_;
    std::mutex mutex_;
    // The freshest published root-line PV, guarded by `mutex_`. Interim
    // reports use it for the rank-one in-flight line; it persists across
    // the per-attempt line resets so even a slow instrumented build has a
    // live PV to report.
    PrincipalVariation leader_pv_{};
    bool has_leader_pv_ = false;
    int leader_score_ = -kInfinity;
    std::condition_variable work_available_;
    std::condition_variable work_finished_;
    std::shared_ptr<Job> job_;
    std::atomic_bool failed_{false};
    std::size_t finished_workers_ = 0;
    std::uint64_t sequence_ = 0;
    bool stopping_ = false;
};

inline void safely_report_info(const SearchEventSink& sink, const SearchInfo& info) {
    if (!sink.on_info) {
        return;
    }
    try {
        sink.on_info(info);
    } catch (...) {
    }
}

// Snapshot of the most recently published completed iteration. Interim
// progress lines clone this state so a repeated depth keeps the completed
// score, PV, and bound while only the live counters are refreshed. The state
// is touched by the runner thread only; every sink call stays there.
struct InterimReportState {
    std::vector<SearchInfo> lines;
    // Elapsed-time origin for refreshed `time`/`nps` values.
    std::chrono::steady_clock::time_point started{};
    std::chrono::steady_clock::time_point last_publish{};
};

// Publishes a completed iteration (one line for single-PV, one per MultiPV
// rank) through the sink and remembers it for interim refresh.
inline void publish_iteration_lines(const SearchEventSink& sink, InterimReportState& state,
                             std::vector<SearchInfo> lines) {
    for (const SearchInfo& info : lines) {
        safely_report_info(sink, info);
    }
    state.lines = std::move(lines);
    state.last_publish = std::chrono::steady_clock::now();
}

// Republishes the stored iteration snapshot with refreshed node counters when
// a long iteration has run past the configured cadence. The score, bound, and
// tbhits stay those of the completed iteration while the reported depth and
// the principal variation track the in-flight iteration; `nodes` is clamped
// against the live total so the GUI readout never goes backwards.
inline void maybe_publish_interim(const SearchEventSink& sink, InterimReportState& state,
                           const std::uint64_t live_nodes, const int live_depth,
                           const PrincipalVariation* live_pv,
                           const std::chrono::milliseconds interval) {
    if (interval.count() <= 0 || state.lines.empty() || state.lines.front().depth < 1) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - state.last_publish < interval) {
        return;
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        now - state.started);
    bool first_line = true;
    for (const SearchInfo& stored : state.lines) {
        SearchInfo info = stored;
        info.depth = std::max(stored.depth, live_depth);
        info.seldepth = std::max(stored.seldepth, info.depth);
        const bool use_live_pv = first_line && live_pv != nullptr && live_pv->length > 0;
        first_line = false;
        if (use_live_pv) {
            info.pv = live_pv->to_vector();
            // Report the root move of the in-flight principal variation as the
            // current move so interval lines show live progress instead of
            // repeating only the completed iteration.  The PV can still be
            // empty at the very first interim tick, so guard the access.
            if (!info.pv.empty()) {
                info.currmove = info.pv.front();
                info.currmovenumber = 1;
            }
        } else if (info.currmove.is_no_move() && !info.pv.empty()) {
            // The in-flight PV is not published yet on this path; still report
            // the root move of the line being shown so GUIs get live progress.
            info.currmove = info.pv.front();
            info.currmovenumber = 1;
        }
        info.nodes = std::max(stored.nodes, live_nodes);
        info.nps = elapsed.count() > 0 ? info.nodes * 1000 /
            static_cast<std::uint64_t>(elapsed.count()) : info.nodes;
        info.elapsed = elapsed;
        safely_report_info(sink, info);
    }
    state.last_publish = now;
}

} // namespace koi::detail
