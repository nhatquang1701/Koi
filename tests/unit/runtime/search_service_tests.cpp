// Focused unit coverage for SearchService/SearchHandle lifecycle: start/join,
// stop of unbounded searches, ponderhit conversion, evaluator replacement and
// hash controls.  The heavy search correctness remains in koi_search_tests;
// this suite pins the service boundary itself.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "../../support/material_evaluator.hpp"
#include "koi/detail/debug_log.hpp"
#include "koi/detail/search_budget.hpp"
#include "koi/detail/search_constants.hpp"
#include "koi/detail/search_session.hpp"
#include "koi/search_service.hpp"
#include "koi/search_types.hpp"
#include "koi/time_manager.hpp"
#include "koi_test_support.hpp"

namespace {

using namespace std::chrono_literals;

using koi::Color;
using koi::Evaluator;
using koi::GameState;
using koi::SearchEventSink;
using koi::SearchInfo;
using koi::SearchLimits;
using koi::SearchResult;
using koi::SearchService;
using koi::SearchOptions;
using koi::TablebaseProbeResult;
using koi::test::require;

// Sharing a SearchService would share its transposition table and evaluator
// configuration; the ownership rule is move-only.
static_assert(!std::is_copy_constructible_v<SearchService>,
              "SearchService must not be copy-constructible");
static_assert(!std::is_copy_assignable_v<SearchService>,
              "SearchService must not be copy-assignable");
static_assert(std::is_move_constructible_v<SearchService>,
              "SearchService must remain move-constructible");

// Counts evaluations so the service-level evaluator swap can be observed from
// the test without running a long search.
class CountingEvaluator final : public Evaluator {
public:
    int evaluate(const GameState&, Color) const override {
        evaluations_.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }

    [[nodiscard]] bool supports_concurrent_evaluation() const noexcept override { return true; }

    [[nodiscard]] std::uint64_t evaluations() const noexcept {
        return evaluations_.load(std::memory_order_relaxed);
    }

private:
    mutable std::atomic<std::uint64_t> evaluations_{0};
};

// Records the advisory make/unmake notifications the search forwards to each
// private evaluation worker so hook wiring can be asserted end to end.
struct HookCounters {
    std::atomic<int> workers_created{0};
    std::atomic<int> prepares{0};
    std::atomic<int> makes{0};
    std::atomic<int> unmakes{0};
    std::atomic<int> null_makes{0};
    std::atomic<int> null_unmakes{0};
};

class HookCountingWorker final : public koi::EvaluatorWorker {
public:
    explicit HookCountingWorker(std::shared_ptr<HookCounters> counters)
        : counters_(std::move(counters)) {}

    int evaluate(const GameState&, Color) override {
        return 0;
    }

    void prepare_new_search() noexcept override {
        counters_->prepares.fetch_add(1, std::memory_order_relaxed);
    }

    void on_make_move(const GameState&, const koi::MoveMetadata&, int, std::uint64_t) override {
        counters_->makes.fetch_add(1, std::memory_order_relaxed);
    }

    void on_unmake_move(int) override {
        counters_->unmakes.fetch_add(1, std::memory_order_relaxed);
    }

    void on_make_null_move(const GameState&, int, std::uint64_t) override {
        counters_->null_makes.fetch_add(1, std::memory_order_relaxed);
    }

    void on_unmake_null_move(int) override {
        counters_->null_unmakes.fetch_add(1, std::memory_order_relaxed);
    }

private:
    std::shared_ptr<HookCounters> counters_;
};

class HookCountingEvaluator final : public Evaluator {
public:
    int evaluate(const GameState&, Color) const override {
        return 0;
    }

    std::unique_ptr<koi::EvaluatorWorker> create_worker() const override {
        counters_->workers_created.fetch_add(1, std::memory_order_relaxed);
        return std::make_unique<HookCountingWorker>(counters_);
    }

    [[nodiscard]] bool supports_concurrent_evaluation() const noexcept override { return true; }

    std::shared_ptr<HookCounters> counters_ = std::make_shared<HookCounters>();
};

[[nodiscard]] bool wait_for(const std::function<bool()>& predicate,
                            const std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        if (predicate()) {
            return true;
        }
        std::this_thread::sleep_for(1ms);
    }
    return predicate();
}

void test_depth_limited_search_completes_once() {
    SearchService service(std::make_shared<koi::test::MaterialEvaluator>(), {}, 16);
    GameState root = GameState::startpos();

    std::atomic<int> completions{0};
    std::optional<SearchResult> result;
    SearchEventSink sink;
    sink.on_complete = [&completions, &result](const SearchResult& completed) {
        result = completed;
        completions.fetch_add(1, std::memory_order_relaxed);
    };

    SearchLimits limits;
    limits.depth = 2;
    auto handle = service.start(root, limits, sink);
    handle.wait();

    require(!handle.running(), "a joined handle must not report running");
    require(completions.load() == 1, "a depth-limited search must complete exactly once");
    require(result.has_value() && result->completed, "the search must complete authoritatively");
    require(result->best_move.has_value(), "a completed search must return a best move");
    require(root.is_legal(*result->best_move), "the returned move must be legal in the root");
}

void test_stop_ends_an_infinite_search() {
    SearchService service(std::make_shared<koi::test::MaterialEvaluator>(), {}, 16);
    GameState root = GameState::startpos();

    std::atomic<int> info_count{0};
    std::atomic<int> completions{0};
    SearchEventSink sink;
    sink.on_info = [&info_count](const SearchInfo&) {
        info_count.fetch_add(1, std::memory_order_relaxed);
    };
    sink.on_complete = [&completions](const SearchResult&) {
        completions.fetch_add(1, std::memory_order_relaxed);
    };

    SearchLimits limits;
    limits.infinite = true;
    auto handle = service.start(root, limits, sink);

    require(wait_for([&info_count] { return info_count.load() > 0; }, 10s),
            "an infinite search must emit at least one info report");
    handle.stop();
    handle.wait();

    require(!handle.running(), "a stopped handle must join");
    require(completions.load() == 1, "a stopped search must still publish exactly one completion");
}

void test_set_evaluator_applies_to_the_next_search() {
    auto first = std::make_shared<CountingEvaluator>();
    SearchService service(first, {}, 16);
    GameState root = GameState::startpos();

    std::atomic<int> completions{0};
    SearchEventSink sink;
    sink.on_complete = [&completions](const SearchResult&) {
        completions.fetch_add(1, std::memory_order_relaxed);
    };

    SearchLimits limits;
    limits.depth = 1;
    auto first_handle = service.start(root, limits, sink);
    first_handle.wait();
    require(first->evaluations() > 0, "the initial evaluator must serve the first search");

    auto second = std::make_shared<CountingEvaluator>();
    service.set_evaluator(second);
    auto second_handle = service.start(root, limits, sink);
    second_handle.wait();

    require(second->evaluations() > 0, "the replacement evaluator must serve the next search");
    require(completions.load() == 2, "both searches must complete exactly once");
}

void test_running_search_keeps_its_evaluator() {
    auto first = std::make_shared<CountingEvaluator>();
    SearchService service(first, {}, 16);
    GameState root = GameState::startpos();

    std::atomic<int> info_count{0};
    SearchEventSink sink;
    sink.on_info = [&info_count](const SearchInfo&) {
        info_count.fetch_add(1, std::memory_order_relaxed);
    };

    SearchLimits limits;
    limits.infinite = true;
    auto handle = service.start(root, limits, sink);
    require(wait_for([&info_count] { return info_count.load() > 0; }, 10s),
            "the search must start evaluating before the swap");

    auto replacement = std::make_shared<CountingEvaluator>();
    service.set_evaluator(replacement);
    handle.stop();
    handle.wait();

    require(replacement->evaluations() == 0,
            "a running search must keep the evaluator it started with");
}

void test_concurrent_evaluator_swap_is_safe() {
    auto first = std::make_shared<CountingEvaluator>();
    auto second = std::make_shared<CountingEvaluator>();
    SearchService service(first, {}, 16);
    const GameState root = GameState::startpos();

    std::atomic<int> completions{0};
    SearchEventSink sink;
    sink.on_complete = [&completions](const SearchResult&) {
        completions.fetch_add(1, std::memory_order_relaxed);
    };
    SearchLimits limits;
    limits.depth = 3;

    // set_evaluator() is an embedder-facing configuration operation; it must
    // be safe while start() snapshots the evaluator on another thread.  The
    // searches themselves remain single-threaded and tiny.
    std::thread swapper([&service, &first, &second] {
        for (int i = 0; i < 16; ++i) {
            service.set_evaluator((i % 2 == 0) ? second : first);
        }
    });
    for (int i = 0; i < 16; ++i) {
        auto handle = service.start(root, limits, sink);
        handle.wait();
    }
    swapper.join();

    require(completions.load() == 16, "concurrent evaluator swaps must not lose completions");
    require(first->evaluations() + second->evaluations() > 0,
            "concurrent evaluator swaps must still evaluate through a snapshot");
}

void test_hash_controls_are_observable() {
    SearchService service(std::make_shared<koi::test::MaterialEvaluator>(), {}, 16);
    require(service.hash_size_mb() == 16, "the service must report the configured hash size");
    require(service.hashfull_permill() <= 1000, "hashfull must be a permill value");

    service.clear_hash();
    (void)service.set_hash_size_mb(4);
    require(service.hash_size_mb() == 4, "hash resizing must be observable");

    (void)service.set_hash_size_mb(0);
    require(service.hash_size_mb() == 1, "hash requests below the minimum must clamp to one megabyte");
}

void test_search_without_a_sink_still_completes() {
    SearchService service(std::make_shared<koi::test::MaterialEvaluator>(), {}, 8);
    SearchLimits limits;
    limits.depth = 1;

    auto handle = service.start(GameState::startpos(), limits);
    handle.wait();
    require(!handle.running(), "a search with no event sink must still finish");
}

void test_request_ponderhit_converts_a_running_ponder_search() {
    SearchService service(std::make_shared<koi::test::MaterialEvaluator>(), {}, 16);
    GameState root = GameState::startpos();

    std::atomic<int> completions{0};
    SearchEventSink sink;
    sink.on_complete = [&completions](const SearchResult&) {
        completions.fetch_add(1, std::memory_order_relaxed);
    };

    SearchLimits limits;
    limits.ponder = true;
    limits.depth = 2;
    auto handle = service.start(root, limits, sink);
    require(handle.running(), "a ponder search must be running before the hit");

    SearchLimits converted = limits;
    converted.ponder = false;
    handle.request_ponderhit(converted);

    const bool finished = wait_for([&handle] { return !handle.running(); }, 20s);
    if (!finished) {
        handle.stop();
    }
    handle.wait();

    require(finished, "a ponderhit request must let the bounded search finish without a stop");
    require(completions.load() == 1, "the converted search must publish exactly one completion");
}

class ThrottleableMaterialEvaluator final : public Evaluator {
public:
    int evaluate(const GameState& state, Color perspective) const override {
        if (throttled_.load(std::memory_order_acquire)) {
            throttled_calls_.fetch_add(1, std::memory_order_release);
            std::this_thread::sleep_for(5ms);
        }
        return inner_.evaluate(state, perspective);
    }

    [[nodiscard]] bool supports_concurrent_evaluation() const noexcept override { return true; }

    void set_throttled(bool enabled) noexcept {
        throttled_.store(enabled, std::memory_order_release);
    }

    [[nodiscard]] std::uint64_t throttled_calls() const noexcept {
        return throttled_calls_.load(std::memory_order_acquire);
    }

private:
    koi::test::MaterialEvaluator inner_;
    std::atomic_bool throttled_{false};
    mutable std::atomic<std::uint64_t> throttled_calls_{0};
};

void test_ponderhit_aborts_surplus_ponder_depth_immediately() {
    for (const bool multi_pv : {false, true}) {
        auto evaluator = std::make_shared<ThrottleableMaterialEvaluator>();
        SearchService service(evaluator, {}, 16);
        const GameState root = GameState::startpos();

        std::atomic_bool reached_surplus_depth{false};
        std::atomic<int> completions{0};
        std::optional<SearchResult> result;
        SearchEventSink sink;
        sink.on_info = [&evaluator, &reached_surplus_depth](const SearchInfo& info) {
            if (info.depth >= 3 && !reached_surplus_depth.exchange(true, std::memory_order_acq_rel)) {
                evaluator->set_throttled(true);
            }
        };
        sink.on_complete = [&completions, &result](const SearchResult& completed) {
            result = completed;
            completions.fetch_add(1, std::memory_order_release);
        };

        SearchLimits limits;
        limits.ponder = true;
        limits.depth = 2;
        SearchOptions options;
        if (multi_pv) {
            options.threads = 2;
            options.multi_pv = 2;
        }
        auto handle = service.start(root, limits, sink, options);
        const bool entered_deeper_ply = wait_for(
            [&] {
                return reached_surplus_depth.load(std::memory_order_acquire) &&
                    evaluator->throttled_calls() > 0;
            },
            15s);
        if (!entered_deeper_ply) {
            evaluator->set_throttled(false);
            handle.stop();
            handle.wait();
        }
        require(entered_deeper_ply,
                "ponder search must advance past its target depth into a deeper ply");

        SearchLimits converted = limits;
        converted.ponder = false;
        handle.request_ponderhit(converted);

        const bool finished_promptly = wait_for([&handle] { return !handle.running(); }, 2s);
        evaluator->set_throttled(false);
        if (!finished_promptly) {
            handle.stop();
        }
        handle.wait();

        require(finished_promptly,
                "ponderhit must abort a surplus deeper ply immediately once target depth is met");
        require(completions.load(std::memory_order_acquire) == 1 && result.has_value(),
                "aborted surplus ponder search must publish one completion");
        require(result->completed_depth == 3,
                "aborted surplus ponder search must preserve the completed depth-3 result");
        require(result->best_move.has_value() && root.is_legal(*result->best_move),
                "aborted surplus ponder search must return a legal best move");
    }
}

void test_search_forwards_advisory_incremental_hooks() {
    auto evaluator = std::make_shared<HookCountingEvaluator>();
    SearchService service(evaluator, {}, 16);
    GameState root = GameState::startpos();

    SearchEventSink sink;
    SearchLimits limits;
    limits.depth = 4;
    auto handle = service.start(root, limits, sink);
    handle.wait();

    require(evaluator->counters_->makes.load(std::memory_order_relaxed) > 0,
            "a search must notify move makes to the private worker: makes=" +
                std::to_string(evaluator->counters_->makes.load(std::memory_order_relaxed)) +
                " unmakes=" +
                std::to_string(evaluator->counters_->unmakes.load(std::memory_order_relaxed)) +
                " nulls=" +
                std::to_string(evaluator->counters_->null_makes.load(std::memory_order_relaxed)));
    require(evaluator->counters_->makes.load(std::memory_order_relaxed) ==
                evaluator->counters_->unmakes.load(std::memory_order_relaxed),
            "search make and unmake notifications must balance");
    require(evaluator->counters_->null_makes.load(std::memory_order_relaxed) ==
                evaluator->counters_->null_unmakes.load(std::memory_order_relaxed),
            "search null-move notifications must balance");
}

// Phase B interior tablebase plumbing: a diagnostic hook stands in for a real
// tablebase so the cutoff, provenance and gating can be asserted without any
// tablebase assets on disk.  SyzygyInteriorDepth = 0 must stay byte-identical.
[[nodiscard]] std::optional<koi::TablebaseProbeResult> decisive_loss_hook(
    std::atomic<int>* calls, const GameState&, int) {
    calls->fetch_add(1, std::memory_order_relaxed);
    return std::optional<koi::TablebaseProbeResult>{
        koi::TablebaseProbeResult{0, -1}};
}

void test_interior_tablebase_hook_cuts_off_a_decisive_score() {
    SearchService service(std::make_shared<koi::test::MaterialEvaluator>(), {}, 16);
    const GameState root = koi::test::require_value(
        GameState::from_fen("8/8/8/4k3/8/8/4P3/4K3 w - - 0 1"),
        "the interior tablebase hook fixture must parse");

    std::atomic<int> calls{0};
    SearchOptions options;
    options.syzygy_interior_depth = 1;
    options.tablebase_probe_hook = [&calls](const GameState& state, int depth) {
        return decisive_loss_hook(&calls, state, depth);
    };

    SearchLimits limits;
    limits.depth = 3;
    std::optional<SearchResult> result;
    SearchEventSink sink;
    sink.on_complete = [&result](const SearchResult& completed) { result = completed; };
    auto handle = service.start(root, limits, sink, options);
    handle.wait();

    require(result.has_value() && result->completed, "the hooked search must complete");
    require(calls.load() > 0, "the interior hook must be consulted inside the tree");
    require(result->stats.tbhits > 0,
            "a decisive hook cutoff must record a tablebase hit [calls=" +
                std::to_string(calls.load()) + " tbhits=" +
                std::to_string(result->stats.tbhits) + " score=" +
                std::to_string(result->score_cp) + " depth=" +
                std::to_string(result->completed_depth) + "]");
    require(result->score_cp == koi::detail::kTablebaseInteriorWinScore,
            "a decisive hook cutoff must publish the tablebase win score");
    require(!result->mate.has_value(),
            "an interior tablebase score below the mate threshold must not advertise mate");
}

void test_interior_tablebase_hook_ignores_non_decisive_results() {
    SearchService service(std::make_shared<koi::test::MaterialEvaluator>(), {}, 16);
    const GameState root = koi::test::require_value(
        GameState::from_fen("8/8/8/4k3/8/8/4P3/4K3 w - - 0 1"),
        "the interior tablebase hook fixture must parse");

    std::atomic<int> calls{0};
    SearchOptions options;
    options.syzygy_interior_depth = 1;
    options.tablebase_probe_hook = [&calls](const GameState&, int) {
        calls.fetch_add(1, std::memory_order_relaxed);
        return std::optional<koi::TablebaseProbeResult>{
            koi::TablebaseProbeResult{1234, std::nullopt}};
    };

    SearchLimits limits;
    limits.depth = 3;
    std::optional<SearchResult> result;
    SearchEventSink sink;
    sink.on_complete = [&result](const SearchResult& completed) { result = completed; };
    auto handle = service.start(root, limits, sink, options);
    handle.wait();

    require(result.has_value() && result->completed, "the hooked search must complete");
    require(calls.load() > 0, "the interior hook must be consulted inside the tree");
    require(result->stats.tbhits == 0,
            "a non-decisive hook result must not record a tablebase hit");
    require(result->score_cp > -koi::detail::kTablebaseInteriorWinScore,
            "a non-decisive hook result must not replace the search score");
}

void test_interior_tablebase_hook_ignores_zero_mate_draws() {
    SearchService service(std::make_shared<koi::test::MaterialEvaluator>(), {}, 16);
    const GameState root = koi::test::require_value(
        GameState::from_fen("8/8/8/4k3/8/8/4P3/4K3 w - - 0 1"),
        "the interior tablebase hook fixture must parse");

    std::atomic<int> calls{0};
    SearchOptions options;
    options.syzygy_interior_depth = 1;
    options.tablebase_probe_hook = [&calls](const GameState&, int) {
        calls.fetch_add(1, std::memory_order_relaxed);
        return std::optional<koi::TablebaseProbeResult>{
            koi::TablebaseProbeResult{0, 0}};
    };

    SearchLimits limits;
    limits.depth = 3;
    std::optional<SearchResult> result;
    SearchEventSink sink;
    sink.on_complete = [&result](const SearchResult& completed) { result = completed; };
    auto handle = service.start(root, limits, sink, options);
    handle.wait();

    require(result.has_value() && result->completed, "the hooked search must complete");
    require(calls.load() > 0, "the interior hook must be consulted inside the tree");
    require(result->stats.tbhits == 0,
            "draw-class hook results must not record a tablebase hit");
    require(result->score_cp > -koi::detail::kTablebaseInteriorWinScore,
            "draw-class hook results must not replace the search score");
}

void test_interior_tablebase_hook_respects_the_fifty_move_rule() {
    SearchService service(std::make_shared<koi::test::MaterialEvaluator>(), {}, 16);
    const GameState root = koi::test::require_value(
        GameState::from_fen("8/8/8/4k3/8/8/8/4K2R w - - 20 40"),
        "the fifty-move hook fixture must parse");

    std::atomic<int> calls{0};
    SearchOptions options;
    options.syzygy_interior_depth = 1;
    options.tablebase_probe_hook = [&calls](const GameState& state, int depth) {
        return decisive_loss_hook(&calls, state, depth);
    };

    SearchLimits limits;
    limits.depth = 3;
    std::optional<SearchResult> result;
    SearchEventSink sink;
    sink.on_complete = [&result](const SearchResult& completed) { result = completed; };
    auto handle = service.start(root, limits, sink, options);
    handle.wait();

    require(result.has_value() && result->completed, "the hooked search must complete");
    require(calls.load() == 0,
            "a nonzero halfmove clock must suppress the fifty-move-rule probe [calls=" +
                std::to_string(calls.load()) + " tbhits=" +
                std::to_string(result->stats.tbhits) + "]");
    require(result->stats.tbhits == 0,
            "a suppressed probe must not record a tablebase hit");
}

void test_interior_tablebase_hook_exceptions_are_swallowed() {
    SearchService service(std::make_shared<koi::test::MaterialEvaluator>(), {}, 16);
    const GameState root = koi::test::require_value(
        GameState::from_fen("8/8/8/4k3/8/8/4P3/4K3 w - - 0 1"),
        "the interior tablebase hook fixture must parse");

    SearchOptions options;
    options.syzygy_interior_depth = 1;
    options.tablebase_probe_hook = [](const GameState&, int) -> std::optional<koi::TablebaseProbeResult> {
        throw std::runtime_error("diagnostic hook failure");
    };

    SearchLimits limits;
    limits.depth = 2;
    std::optional<SearchResult> result;
    SearchEventSink sink;
    sink.on_complete = [&result](const SearchResult& completed) { result = completed; };
    auto handle = service.start(root, limits, sink, options);
    handle.wait();

    require(result.has_value() && result->completed && result->best_move.has_value(),
            "a thrown hook error must not abort the search");
    require(result->stats.tbhits == 0,
            "a thrown hook error must not record a tablebase hit");
}

void test_interior_tablebase_default_off_is_byte_identical() {
    const GameState root = GameState::startpos();
    SearchLimits limits;
    limits.depth = 4;

    std::optional<SearchResult> reference;
    SearchEventSink reference_sink;
    reference_sink.on_complete = [&reference](const SearchResult& completed) {
        reference = completed;
    };
    SearchService reference_service(std::make_shared<koi::test::MaterialEvaluator>(), {}, 16);
    auto reference_handle = reference_service.start(root, limits, reference_sink);
    reference_handle.wait();
    require(reference.has_value(), "the reference search must complete");

    std::atomic<int> calls{0};
    SearchOptions options;
    options.tablebase_probe_hook = [&calls](const GameState& state, int depth) {
        return decisive_loss_hook(&calls, state, depth);
    };
    std::optional<SearchResult> hooked;
    SearchEventSink hooked_sink;
    hooked_sink.on_complete = [&hooked](const SearchResult& completed) { hooked = completed; };
    SearchService hooked_service(std::make_shared<koi::test::MaterialEvaluator>(), {}, 16);
    auto hooked_handle = hooked_service.start(root, limits, hooked_sink, options);
    hooked_handle.wait();
    require(hooked.has_value(), "the hooked search must complete");

    require(calls.load() == 0,
            "an interior hook without a configured interior depth must never run");
    require(hooked->stats.nodes == reference->stats.nodes &&
                hooked->stats.qnodes == reference->stats.qnodes,
            "the default SyzygyInteriorDepth = 0 must preserve the node counts");
    require(hooked->score_cp == reference->score_cp &&
                hooked->best_move == reference->best_move,
            "the default SyzygyInteriorDepth = 0 must preserve the result");
}

void test_stop_after_extreme_duration_does_not_overflow() {
    SearchService service(std::make_shared<koi::test::MaterialEvaluator>(), {}, 16);
    const GameState root = GameState::startpos();

    std::atomic<int> info_count{0};
    std::atomic<int> completions{0};
    SearchEventSink sink;
    sink.on_info = [&info_count](const SearchInfo&) {
        info_count.fetch_add(1, std::memory_order_relaxed);
    };
    sink.on_complete = [&completions](const SearchResult&) {
        completions.fetch_add(1, std::memory_order_relaxed);
    };

    SearchLimits limits;
    limits.infinite = true;
    auto handle = service.start(root, limits, sink);
    require(wait_for([&info_count] { return info_count.load() > 0; }, 10s),
            "the infinite search must emit info before testing stop_after");

    handle.stop_after(std::chrono::milliseconds::max());
    std::this_thread::sleep_for(50ms);
    require(handle.running() && completions.load() == 0,
            "an extreme stop_after duration must not overflow into an immediate stop");

    // Re-arming and cancelling the long-horizon timer must wake immediately.
    handle.stop_after(std::chrono::hours{1});
    handle.stop_after(40ms);
    const bool finished = wait_for([&handle] { return !handle.running(); }, 10s);
    if (!finished) {
        handle.stop();
    }
    handle.wait();

    require(finished, "the re-armed short stop_after must stop the search");
    require(completions.load() == 1, "the stopped search must publish one completion");
}

void test_stop_after_and_ponderhit_races_complete_cleanly() {
    SearchService service(std::make_shared<koi::test::MaterialEvaluator>(), {}, 16);
    const GameState root = GameState::startpos();

    for (int round = 0; round < 16; ++round) {
        std::atomic<int> completions{0};
        std::optional<SearchResult> result;
        SearchEventSink sink;
        sink.on_complete = [&completions, &result](const SearchResult& completed) {
            result = completed;
            completions.fetch_add(1, std::memory_order_relaxed);
        };

        SearchLimits limits;
        limits.ponder = true;
        limits.infinite = true;
        auto handle = service.start(root, limits, sink);

        SearchLimits converted;
        converted.infinite = true;
        if ((round % 2) == 0) {
            handle.stop_after(1ms);
            handle.request_ponderhit(converted);
        } else {
            handle.stop_after(std::chrono::milliseconds::max());
            handle.request_ponderhit(converted);
            handle.stop_after(5ms);
        }

        const bool finished = wait_for([&handle] { return !handle.running(); }, 10s);
        if (!finished) {
            handle.stop();
        }
        handle.wait();

        require(finished, "stop_after racing ponderhit must never stall search completion");
        require(completions.load() == 1 && result.has_value() && result->best_move.has_value(),
                "each stop_after/ponderhit race must yield one completion with a legal move");
        require(root.is_legal(*result->best_move),
                "the best move produced during stop_after/ponderhit races must be legal");
    }
}

void test_concurrent_stop_after_rearm_is_race_free() {
    SearchService service(std::make_shared<koi::test::MaterialEvaluator>(), {}, 16);
    const GameState root = GameState::startpos();

    for (int round = 0; round < 24; ++round) {
        std::atomic<int> completions{0};
        std::optional<SearchResult> result;
        SearchEventSink sink;
        sink.on_complete = [&completions, &result](const SearchResult& completed) {
            result = completed;
            completions.fetch_add(1, std::memory_order_relaxed);
        };

        SearchLimits limits;
        limits.movetime = 120ms;
        auto handle = service.start(root, limits, sink);

        std::thread rearm_a([&handle] {
            handle.stop_after(std::chrono::hours{1});
            handle.stop_after(15ms);
        });
        std::thread rearm_b([&handle] {
            handle.stop_after(60ms);
            handle.stop_after(5ms);
        });
        rearm_a.join();
        rearm_b.join();

        const bool finished = wait_for([&handle] { return !handle.running(); }, 10s);
        if (!finished) {
            handle.stop();
        }
        handle.wait();

        require(finished, "concurrent stop_after re-arming must never stall search completion");
        require(completions.load() == 1 && result.has_value() && result->best_move.has_value(),
                "each concurrent stop_after race must produce one completed legal result");
        require(root.is_legal(*result->best_move),
                "the best move produced under concurrent stop_after must be legal");
    }
}

void test_root_worker_pool_exception_reports_helper_failure() {
    class DelayedThrowingEvaluator final : public Evaluator {
    public:
        int evaluate(const GameState& state, Color perspective) const override {
            if (calls_.fetch_add(1, std::memory_order_relaxed) >= 1) {
                throw std::runtime_error("simulated worker evaluation failure");
            }
            return fallback_.evaluate(state, perspective);
        }

        bool supports_concurrent_evaluation() const noexcept override { return true; }

    private:
        mutable std::atomic<int> calls_{0};
        koi::test::MaterialEvaluator fallback_;
    };

    SearchService service(std::make_shared<DelayedThrowingEvaluator>(), {}, 1);
    const GameState root = GameState::startpos();
    std::optional<SearchResult> result;
    SearchEventSink sink;
    sink.on_complete = [&result](const SearchResult& completed) { result = completed; };

    SearchLimits limits;
    limits.depth = 3;
    SearchOptions options;
    options.threads = 2;
    options.multi_pv = 2;
    auto handle = service.start(root, limits, sink, options);
    handle.wait();

    require(result.has_value(), "a failing MultiPV RootWorkerPool search must still complete");
    require(result->failed && result->failure_reason == koi::SearchFailureReason::helper_failed,
            "a throwing RootWorkerPool worker must surface SearchFailureReason::helper_failed");
    require(result->best_move.has_value() && root.is_legal(*result->best_move),
            "a failing RootWorkerPool search must still return a legal fallback move");
}

void test_terminal_ponder_infinite_waits_for_stop_after_ponderhit() {
    SearchService service(std::make_shared<koi::test::MaterialEvaluator>(), {}, 1);
    const auto parsed = GameState::from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1");
    require(parsed.has_value(), "checkmate test FEN must parse");
    const GameState root = *parsed;

    std::atomic<int> completions{0};
    std::optional<SearchResult> result;
    SearchEventSink sink;
    sink.on_complete = [&completions, &result](const SearchResult& completed) {
        result = completed;
        completions.fetch_add(1, std::memory_order_release);
    };

    SearchLimits limits;
    limits.ponder = true;
    limits.infinite = true;
    auto handle = service.start(root, limits, sink);

    // Give the worker a moment to park in wait_until_stopped_or_ponderhit().
    std::this_thread::sleep_for(20ms);
    require(handle.running() && completions.load(std::memory_order_acquire) == 0,
            "terminal ponder infinite search must stay parked before ponderhit");

    SearchLimits converted;
    converted.infinite = true;
    handle.request_ponderhit(converted);

    const bool finished_early = wait_for(
        [&completions] { return completions.load(std::memory_order_acquire) > 0; }, 80ms);
    require(!finished_early && handle.running(),
            "terminal ponder infinite converted via ponderhit must wait for explicit stop");

    handle.stop();
    handle.wait();
    require(completions.load(std::memory_order_acquire) == 1 && result.has_value() &&
                !result->best_move.has_value(),
            "terminal ponder infinite must emit exactly one no-move completion after stop");
}

void test_evaluator_worker_pool_reuses_and_resets_across_moves() {
    auto eval_a = std::make_shared<HookCountingEvaluator>();
    auto eval_b = std::make_shared<HookCountingEvaluator>();
    SearchService service(eval_a, {}, 1);

    SearchLimits limits;
    limits.depth = 2;
    SearchOptions options;
    options.threads = 1;

    service.start(GameState::startpos(), limits, {}, options).wait();
    require(eval_a->counters_->workers_created.load(std::memory_order_relaxed) == 1 &&
                eval_a->counters_->prepares.load(std::memory_order_relaxed) == 0,
            "first search must create one pooled worker without prepare_new_search");

    // Second search on the same evaluator reuses the cached worker.
    service.start(GameState::startpos(), limits, {}, options).wait();
    require(eval_a->counters_->workers_created.load(std::memory_order_relaxed) == 1 &&
                eval_a->counters_->prepares.load(std::memory_order_relaxed) == 1,
            "consecutive search must reuse the pooled evaluator worker via prepare_new_search");

    // clear_hash() drops the cached worker so the next game starts fresh.
    service.clear_hash();
    service.start(GameState::startpos(), limits, {}, options).wait();
    require(eval_a->counters_->workers_created.load(std::memory_order_relaxed) == 2 &&
                eval_a->counters_->prepares.load(std::memory_order_relaxed) == 1,
            "clear_hash must invalidate the pooled evaluator worker");

    // set_evaluator() must invalidate the cached worker and create one for the new evaluator.
    service.set_evaluator(eval_b);
    service.start(GameState::startpos(), limits, {}, options).wait();
    require(eval_b->counters_->workers_created.load(std::memory_order_relaxed) == 1 &&
                eval_b->counters_->prepares.load(std::memory_order_relaxed) == 0 &&
                eval_a->counters_->prepares.load(std::memory_order_relaxed) == 1,
            "set_evaluator must never reuse a worker belonging to the previous evaluator");

    // Consecutive search on eval_b reuses eval_b's pooled worker.
    service.start(GameState::startpos(), limits, {}, options).wait();
    require(eval_b->counters_->workers_created.load(std::memory_order_relaxed) == 1 &&
                eval_b->counters_->prepares.load(std::memory_order_relaxed) == 1,
            "subsequent search on swapped evaluator must reuse its own pooled worker");
}

void test_evaluator_worker_pool_reuses_and_trims_multi_thread_workers() {
    auto eval = std::make_shared<HookCountingEvaluator>();
    SearchService service(eval, {}, 1);

    // MultiPV > 1 uses RootWorkerPool (deterministic barrier across all workers)
    // plus one root context (3 workers + 1 root context = 4 leases total).
    SearchLimits mpv_limits;
    mpv_limits.depth = 2;
    SearchOptions mpv_options;
    mpv_options.threads = 3;
    mpv_options.multi_pv = 2;

    service.start(GameState::startpos(), mpv_limits, {}, mpv_options).wait();
    require(eval->counters_->workers_created.load(std::memory_order_relaxed) == 4 &&
                eval->counters_->prepares.load(std::memory_order_relaxed) == 0,
            "first 3-thread MultiPV search must create 3 pool workers + 1 root context");

    service.start(GameState::startpos(), mpv_limits, {}, mpv_options).wait();
    require(eval->counters_->workers_created.load(std::memory_order_relaxed) == 4 &&
                eval->counters_->prepares.load(std::memory_order_relaxed) == 4,
            "second 3-thread MultiPV search must reuse all 4 pooled workers");

    // Lazy SMP (Threads = 3, MultiPV = 1) reuses cached workers and trims back to 3.
    SearchLimits smp_limits;
    smp_limits.depth = 3;
    SearchOptions smp_options;
    smp_options.threads = 3;
    smp_options.multi_pv = 1;

    service.start(GameState::startpos(), smp_limits, {}, smp_options).wait();
    const int created_after_smp1 = eval->counters_->workers_created.load(std::memory_order_relaxed);
    const int prepares_after_smp1 = eval->counters_->prepares.load(std::memory_order_relaxed);
    require(created_after_smp1 == 4 && prepares_after_smp1 >= 5,
            "Lazy SMP search must reuse workers already pooled from the same game");

    service.start(GameState::startpos(), smp_limits, {}, smp_options).wait();
    require(eval->counters_->workers_created.load(std::memory_order_relaxed) == 4 &&
                eval->counters_->prepares.load(std::memory_order_relaxed) > prepares_after_smp1,
            "consecutive Lazy SMP search must reuse pooled workers without extra allocations");

    // Dropping to Threads = 1 trims the pool to 1 entry; returning to 3-thread
    // MultiPV (4 contexts) then allocates exactly 3 replacement workers.
    SearchOptions single_options;
    single_options.threads = 1;
    single_options.multi_pv = 1;
    service.start(GameState::startpos(), mpv_limits, {}, single_options).wait();
    const int prepares_after_single = eval->counters_->prepares.load(std::memory_order_relaxed);
    service.start(GameState::startpos(), mpv_limits, {}, mpv_options).wait();
    require(eval->counters_->workers_created.load(std::memory_order_relaxed) == 7 &&
                eval->counters_->prepares.load(std::memory_order_relaxed) ==
                    prepares_after_single + 1,
            "shrinking to Threads=1 must trim excess idle workers down to 1");

    // clear_hash() drops all pooled multi-thread workers cleanly.
    service.clear_hash();
    const int prepares_before_reset = eval->counters_->prepares.load(std::memory_order_relaxed);
    service.start(GameState::startpos(), mpv_limits, {}, mpv_options).wait();
    require(eval->counters_->workers_created.load(std::memory_order_relaxed) == 11 &&
                eval->counters_->prepares.load(std::memory_order_relaxed) == prepares_before_reset,
            "clear_hash must invalidate all multi-thread pooled workers");
}

void test_search_service_move_operations_and_impossible_searchmoves() {
    auto eval = std::make_shared<koi::test::MaterialEvaluator>();
    SearchService original(eval, {}, 4);
    SearchLimits depth2;
    depth2.depth = 2;
    SearchOptions opts;
    opts.threads = 1;

    // Warm original service before moving it.
    std::optional<SearchResult> first;
    SearchEventSink sink1;
    sink1.on_complete = [&](const SearchResult& res) { first = res; };
    original.start(GameState::startpos(), depth2, sink1, opts).wait();
    require(first.has_value() && first->best_move.has_value(),
            "original service must complete before move");

    // Move construction transfers hash size and live search capability.
    SearchService moved_ctor(std::move(original));
    require(moved_ctor.hash_size_mb() == 4,
            "move-constructed SearchService must retain configured hash size");
    std::optional<SearchResult> second;
    SearchEventSink sink2;
    sink2.on_complete = [&](const SearchResult& res) { second = res; };
    moved_ctor.start(GameState::startpos(), depth2, sink2, opts).wait();
    require(second.has_value() && second->best_move.has_value() &&
                GameState::startpos().is_legal(*second->best_move),
            "move-constructed SearchService must execute searches cleanly");

    // Move assignment transfers ownership into an existing service.
    SearchService target(eval, {}, 1);
    target = std::move(moved_ctor);
    require(target.hash_size_mb() == 4,
            "move-assigned SearchService must adopt source hash size");

    // Impossible searchmoves filter must complete cleanly with no best_move.
    SearchLimits impossible;
    impossible.depth = 2;
    impossible.search_moves_specified = true;
    impossible.search_moves = {koi::test::require_value(koi::Move::parse_uci("e1e8"), "e1e8")};
    int completions = 0;
    std::optional<SearchResult> third;
    SearchEventSink sink3;
    sink3.on_complete = [&](const SearchResult& res) {
        ++completions;
        third = res;
    };
    target.start(GameState::startpos(), impossible, sink3, opts).wait();
    require(completions == 1 && third.has_value() && !third->best_move.has_value(),
            "impossible searchmoves must complete exactly once with no best_move");
}

void test_null_evaluator_rejection_empty_handle_and_option_clamping() {
    // 1. Null evaluator must throw std::invalid_argument on construct and set_evaluator.
    {
        bool ctor_threw = false;
        try {
            SearchService invalid(nullptr);
            (void)invalid;
        } catch (const std::invalid_argument&) {
            ctor_threw = true;
        }
        require(ctor_threw, "SearchService(nullptr) must throw std::invalid_argument");

        auto eval = std::make_shared<koi::test::MaterialEvaluator>();
        SearchService service(eval, {}, 1);
        bool swap_threw = false;
        try {
            service.set_evaluator(nullptr);
        } catch (const std::invalid_argument&) {
            swap_threw = true;
        }
        require(swap_threw && service.evaluator() == eval,
                "set_evaluator(nullptr) must throw and retain the previous evaluator");
    }

    // 2. Moved-from SearchHandle operations must be safe no-ops.
    {
        auto eval = std::make_shared<koi::test::MaterialEvaluator>();
        SearchService service(eval, {}, 1);
        SearchLimits depth1;
        depth1.depth = 1;
        koi::SearchHandle original = service.start(GameState::startpos(), depth1, {}, {});
        koi::SearchHandle moved = std::move(original);
        require(!original.running(), "moved-from SearchHandle must not be running");
        original.stop();
        original.wait();
        original.stop_after(5ms);
        original.request_ponderhit(SearchLimits{}, 10U);
        require(!original.running(), "no-op calls on moved-from SearchHandle must leave it idle");
        moved.wait();
    }

    // 3. Move-assigning over an active infinite SearchHandle stops and joins the prior search.
    {
        auto eval = std::make_shared<koi::test::MaterialEvaluator>();
        SearchService service(eval, {}, 1);
        std::atomic<int> first_completions{0};
        std::atomic<int> second_completions{0};
        SearchLimits infinite;
        infinite.infinite = true;
        SearchEventSink sink_first;
        sink_first.on_complete = [&](const SearchResult&) { ++first_completions; };
        SearchLimits depth1;
        depth1.depth = 1;
        SearchEventSink sink_second;
        sink_second.on_complete = [&](const SearchResult&) { ++second_completions; };

        koi::SearchHandle handle = service.start(GameState::startpos(), infinite, sink_first, {});
        handle = service.start(GameState::startpos(), depth1, sink_second, {});
        handle.wait();
        require(first_completions.load() == 1 && second_completions.load() == 1,
                "move-assigning SearchHandle must cleanly stop and complete the superseded search");
    }

    // 4. Out-of-range SearchOptions normalize safely without crashing or failing.
    {
        auto eval = std::make_shared<koi::test::MaterialEvaluator>();
        SearchService service(eval, {}, 1);
        SearchLimits depth1;
        depth1.depth = 1;
        SearchOptions extreme;
        extreme.threads = 0;
        extreme.multi_pv = 0;
        extreme.move_overhead_ms = 999'999;
        extreme.slow_mover_percent = 0;
        std::optional<SearchResult> done;
        SearchEventSink sink;
        sink.on_complete = [&](const SearchResult& res) { done = res; };
        service.start(GameState::startpos(), depth1, sink, extreme).wait();
        require(done.has_value() && done->completed && done->best_move.has_value() &&
                    GameState::startpos().is_legal(*done->best_move),
                "out-of-range SearchOptions must clamp cleanly and produce a legal move");
    }
}

void test_search_budget_local_and_concurrent_shared_limits() {
    // 1. Local budget without a node limit always reserves and mirrors local_nodes.
    {
        koi::TimeManager unlimited(SearchLimits{}, Color::white, {});
        koi::detail::SearchBudget budget(unlimited, nullptr);
        require(!budget.uses_shared_counter(), "null shared counter must use local mode");
        require(budget.reserve(0) && budget.reserve(1'000'000) && budget.visited(42) == 42,
                "unbounded local SearchBudget must always admit and echo local count");
    }

    // 2. Local budget with a node limit enforces strict < limit.
    {
        SearchLimits limits;
        limits.nodes = 3;
        koi::TimeManager tm(limits, Color::white, {});
        koi::detail::SearchBudget budget(tm, nullptr);
        require(budget.reserve(0) && budget.reserve(2) && !budget.reserve(3) && !budget.reserve(4),
                "local SearchBudget must refuse reservations once local_nodes reaches limit");
    }

    // 3. Shared budget without limit increments shared counter atomically.
    {
        koi::TimeManager unlimited(SearchLimits{}, Color::white, {});
        std::atomic<std::uint64_t> shared{0};
        koi::detail::SearchBudget budget(unlimited, &shared);
        require(budget.uses_shared_counter(), "shared counter must enable shared mode");
        require(budget.reserve(999) && budget.reserve(999) && budget.visited(0) == 2,
                "unbounded shared SearchBudget must advance and report the shared atomic counter");
    }

    // 4. Multi-threaded shared budget with exact cap must never over-admit (TSan/ASan).
    {
        constexpr std::uint64_t kCap = 500;
        SearchLimits limits;
        limits.nodes = kCap;
        koi::TimeManager tm(limits, Color::white, {});
        std::atomic<std::uint64_t> shared{0};
        koi::detail::SearchBudget budget(tm, &shared);

        std::atomic<std::uint64_t> granted{0};
        std::vector<std::thread> workers;
        for (int t = 0; t < 8; ++t) {
            workers.emplace_back([&]() {
                std::uint64_t local_granted = 0;
                for (int i = 0; i < 300; ++i) {
                    if (budget.reserve(0)) {
                        ++local_granted;
                    }
                }
                granted.fetch_add(local_granted, std::memory_order_relaxed);
            });
        }
        for (std::thread& worker : workers) {
            worker.join();
        }
        require(granted.load(std::memory_order_relaxed) == kCap &&
                    shared.load(std::memory_order_relaxed) == kCap &&
                    budget.visited(0) == kCap &&
                    !budget.reserve(0),
                "concurrent shared SearchBudget must admit exactly the configured node cap");
    }
}

void test_search_session_lifecycle_guards_ponderhit_and_once_completion() {
    // 1. Empty launch and double launch must throw std::logic_error.
    {
        SearchOptions opts;
        opts.generation = 77;
        koi::detail::SearchSession session(GameState::startpos(), SearchLimits{}, opts);
        require(session.generation() == 77 && !session.running(),
                "fresh SearchSession must preserve generation and start idle");

        bool empty_threw = false;
        try {
            session.launch({});
        } catch (const std::logic_error&) {
            empty_threw = true;
        }
        require(empty_threw, "launch({}) must throw std::logic_error");

        std::atomic<bool> release{false};
        session.launch([&]() {
            while (!release.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(1ms);
            }
        });
        bool double_threw = false;
        try {
            session.launch([]() {});
        } catch (const std::logic_error&) {
            double_threw = true;
        }
        release.store(true, std::memory_order_release);
        session.wait();
        require(double_threw && !session.running(),
                "second launch on an already-launched SearchSession must throw std::logic_error");
    }

    // 2. Worker exception still marks session finished cleanly.
    {
        koi::detail::SearchSession session(GameState::startpos(), SearchLimits{}, {});
        session.launch([]() { throw std::runtime_error("synthetic worker failure"); });
        session.wait();
        require(!session.running(),
                "SearchSession must clear running state even when the worker throws");
    }

    // 3. publish_completion fires exactly once concurrently and swallows callback exceptions.
    {
        koi::detail::SearchSession session(GameState::startpos(), SearchLimits{}, {});
        std::atomic<int> callbacks{0};
        std::atomic<int> winners{0};
        SearchEventSink sink;
        sink.on_complete = [&](const SearchResult&) {
            callbacks.fetch_add(1, std::memory_order_relaxed);
            throw std::runtime_error("sink error must be swallowed");
        };
        SearchResult res;
        res.completed = true;

        std::vector<std::thread> racers;
        for (int t = 0; t < 6; ++t) {
            racers.emplace_back([&]() {
                if (session.publish_completion(sink, res)) {
                    winners.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (std::thread& racer : racers) {
            racer.join();
        }
        require(winners.load(std::memory_order_relaxed) == 1 &&
                    callbacks.load(std::memory_order_relaxed) == 1 &&
                    !session.publish_completion(sink, res),
                "SearchSession::publish_completion must deliver at most once and swallow throws");
    }

    // 4. Ponderhit wakes wait_until_stopped_or_ponderhit and take_ponderhit consumes once;
    //    request_stop_after(<=0) is a no-op and positive delay stops cleanly.
    {
        SearchLimits ponder;
        ponder.ponder = true;
        koi::detail::SearchSession session(GameState::startpos(), ponder, {});
        session.request_stop_after(0ms);
        session.request_stop_after(-5ms);
        require(!session.stop_requested().load(std::memory_order_acquire) &&
                    !session.take_ponderhit().has_value(),
                "non-positive request_stop_after must be a no-op");

        std::atomic<bool> woke{false};
        session.launch([&]() {
            session.wait_until_stopped_or_ponderhit();
            woke.store(true, std::memory_order_release);
            session.wait_until_stopped();
        });
        SearchLimits converted;
        converted.depth = 12;
        session.request_ponderhit(converted, 15U);
        require(wait_for([&]() { return woke.load(std::memory_order_acquire); }, 1000ms),
                "request_ponderhit must wake wait_until_stopped_or_ponderhit");
        const auto taken = session.take_ponderhit();
        require(taken.has_value() && taken->limits.depth == std::optional<int>(12) &&
                    taken->observed_overhead_ms == std::optional<std::uint32_t>(15U) &&
                    !session.take_ponderhit().has_value(),
                "take_ponderhit must deliver the conversion exactly once");
        session.request_stop_after(5000ms);
        session.request_stop_after(15ms);
        session.wait();
        require(session.stop_requested().load(std::memory_order_acquire) && !session.running(),
                "re-arming request_stop_after with a shorter delay must stop the session promptly");
    }
}

void test_debug_log_formatting_directory_rejection_rotation_and_concurrency() {
    koi::test::TempDirectory scratch;
    const std::filesystem::path log_dir = scratch.path() / "logs";
    std::filesystem::create_directories(log_dir);

    // 1. Disabled log creates no file; relative path resolves under executable_directory.
    {
        koi::detail::DebugLog log;
        log.set_executable_directory(log_dir);
        log.set_requested_path("trace.jsonl");
        require(!log.enabled() && log.requested_path() == std::filesystem::path("trace.jsonl"),
                "DebugLog must start disabled and retain requested path");
        log.write_event("ignored", "\"k\":1");
        require(!std::filesystem::exists(log_dir / "trace.jsonl"),
                "disabled DebugLog must not create any file");

        log.set_enabled(true);
        log.configure();
        log.write_event("boot", "");
        log.write_event("go\"quote", "\"depth\":4");
    }
    {
        std::ifstream in(log_dir / "trace.jsonl", std::ios::binary);
        std::string line1;
        std::string line2;
        require(std::getline(in, line1) && std::getline(in, line2),
                "enabled DebugLog must flush both JSON lines");
        require(line1 == "{\"event\":\"boot\"}" &&
                    line2 == "{\"event\":\"go\\\"quote\",\"depth\":4}",
                "DebugLog must quote event names and append optional fields cleanly");
    }

    // 2. Pointing DebugLog at an existing directory must fail closed without throwing.
    {
        koi::detail::DebugLog log;
        log.set_requested_path(log_dir);
        log.set_enabled(true);
        log.configure();
        log.write_event("dir_target", "\"ok\":false");
        require(std::filesystem::is_directory(log_dir),
                "directory target must remain intact and fail closed");
    }

    // 3. Rotation across 8 MiB boundary shifts .1 -> .2 -> .3 and drops older backups.
    {
        const std::filesystem::path rot_path = scratch.path() / "rotate.log";
        const std::string payload(8U * 1024U * 1024U, 'A');
        koi::detail::DebugLog log;
        log.set_requested_path(rot_path);
        log.set_enabled(true);

        for (int cycle = 0; cycle < 4; ++cycle) {
            {
                std::ofstream fill(rot_path, std::ios::binary | std::ios::trunc);
                fill.write(payload.data(), static_cast<std::streamsize>(payload.size()));
            }
            log.configure();
            log.write_event("after_rotate", "\"cycle\":" + std::to_string(cycle));
            // Close before overwriting for next rotation cycle.
            log.set_enabled(false);
            log.configure();
            log.set_enabled(true);
        }
        const auto backup = [&](const int n) {
            std::filesystem::path p = rot_path;
            p += ".";
            p += std::to_string(n);
            return p;
        };
        require(std::filesystem::exists(rot_path) &&
                    std::filesystem::exists(backup(1)) &&
                    std::filesystem::exists(backup(2)) &&
                    std::filesystem::exists(backup(3)) &&
                    !std::filesystem::exists(backup(4)),
                "DebugLog rotation must keep exactly .1, .2, and .3 backups");
    }

    // 4. Multi-threaded write_event / set_enabled / configure stress (TSan/ASan).
    {
        const std::filesystem::path conc_path = scratch.path() / "concurrent.log";
        koi::detail::DebugLog log;
        log.set_requested_path(conc_path);
        log.set_enabled(true);
        log.configure();

        std::vector<std::thread> writers;
        for (int t = 0; t < 4; ++t) {
            writers.emplace_back([&, t]() {
                for (int i = 0; i < 40; ++i) {
                    log.write_event("tick", "\"t\":" + std::to_string(t) + ",\"i\":" +
                                                std::to_string(i));
                    if (t == 0 && (i % 10) == 0) {
                        log.set_enabled((i % 20) == 0);
                        log.configure();
                        log.set_enabled(true);
                    }
                }
            });
        }
        for (std::thread& writer : writers) {
            writer.join();
        }
        require(std::filesystem::exists(conc_path) &&
                    std::filesystem::file_size(conc_path) > 0,
                "concurrent DebugLog writes must complete cleanly without races");
    }
}

void test_overlapping_single_thread_handles_share_service_cleanly() {
    auto eval = std::make_shared<koi::test::MaterialEvaluator>();
    SearchService service(eval, {}, 1);

    SearchLimits infinite;
    infinite.infinite = true;
    SearchLimits depth2;
    depth2.depth = 2;
    SearchOptions serial_opts;
    serial_opts.threads = 1;

    std::atomic<int> first_infos{0};
    std::atomic<int> first_done{0};
    SearchEventSink first_sink;
    first_sink.on_info = [&](const SearchInfo&) { first_infos.fetch_add(1, std::memory_order_release); };
    first_sink.on_complete = [&](const SearchResult&) { first_done.fetch_add(1, std::memory_order_release); };

    // Hold an active Threads=1 infinite search so its runner thread definitely
    // owns the TT exclusive session before starting overlapping Threads=1
    // searches on the same SearchService.
    koi::SearchHandle active = service.start(GameState::startpos(), infinite, first_sink, serial_opts);
    require(wait_for([&]() { return first_infos.load(std::memory_order_acquire) >= 1; }, 2000ms),
            "first overlapping search must enter search loop");

    std::atomic<int> second_done{0};
    std::optional<SearchResult> second_result;
    SearchEventSink second_sink;
    second_sink.on_complete = [&](const SearchResult& res) {
        second_result = res;
        second_done.fetch_add(1, std::memory_order_release);
    };
    koi::SearchHandle overlapping =
        service.start(GameState::startpos(), depth2, second_sink, serial_opts);
    overlapping.wait();
    require(second_done.load(std::memory_order_acquire) == 1 && second_result.has_value() &&
                second_result->best_move.has_value() &&
                GameState::startpos().is_legal(*second_result->best_move),
            "overlapping Threads=1 SearchHandle must complete cleanly without TT claim collision");

    active.stop();
    active.wait();
    require(first_done.load(std::memory_order_acquire) == 1,
            "original Threads=1 SearchHandle must complete cleanly after overlap");
}

void test_clock_ponderhit_aborts_surplus_ponder_iteration_promptly() {
    auto evaluator = std::make_shared<ThrottleableMaterialEvaluator>();
    SearchService service(evaluator, {}, 16);
    // Single legal evasion (Kg1 only: g2 is defended by f3 and h2 is covered by Rh7)
    // stays live after Kg1 so depth 5 hits the throttled evaluator while ponderhit
    // converts mid-iteration and exits immediately using completed depth 4.
    const auto single_reply = GameState::from_fen("6k1/7r/8/8/8/5p2/6p1/7K w - - 0 1");
    require(single_reply.has_value(), "single-reply test position must parse");

    std::atomic_bool reached_depth_four{false};
    std::atomic<int> completions{0};
    std::optional<SearchResult> result;
    SearchEventSink sink;
    sink.on_info = [&evaluator, &reached_depth_four](const SearchInfo& info) {
        if (info.depth >= 4 && !reached_depth_four.exchange(true, std::memory_order_acq_rel)) {
            evaluator->set_throttled(true);
        }
    };
    sink.on_complete = [&completions, &result](const SearchResult& completed) {
        result = completed;
        completions.fetch_add(1, std::memory_order_release);
    };

    SearchLimits ponder_limits;
    ponder_limits.ponder = true;
    ponder_limits.white_clock = koi::ClockLimit{std::chrono::milliseconds{60'000}, std::chrono::milliseconds{0}};
    ponder_limits.black_clock = koi::ClockLimit{std::chrono::milliseconds{60'000}, std::chrono::milliseconds{0}};
    SearchOptions options;
    options.move_overhead_ms = 250;
    options.observed_overhead_ms = 300;
    auto handle = service.start(*single_reply, ponder_limits, sink, options);
    const bool entered_throttled_ply = wait_for(
        [&] {
            return reached_depth_four.load(std::memory_order_acquire) &&
                evaluator->throttled_calls() > 0;
        },
        15s);
    if (!entered_throttled_ply) {
        evaluator->set_throttled(false);
        handle.stop();
        handle.wait();
    }
    require(entered_throttled_ply,
            "clock ponder search must complete depth 4 and enter a throttled surplus ply");

    SearchLimits converted = ponder_limits;
    converted.ponder = false;
    const auto hit_sent = std::chrono::steady_clock::now();
    handle.request_ponderhit(converted, 300U);

    const bool finished_promptly = wait_for([&handle] { return !handle.running(); }, 1s);
    const auto hit_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - hit_sent);
    evaluator->set_throttled(false);
    if (!finished_promptly) {
        handle.stop();
    }
    handle.wait();

    require(finished_promptly && hit_elapsed < std::chrono::milliseconds{600},
            "clock ponderhit must convert mid-iteration and abort surplus ply far before hard_budget");
    require(completions.load(std::memory_order_acquire) == 1 && result.has_value() &&
                result->completed_depth >= 4 && result->best_move.has_value() &&
                single_reply->is_legal(*result->best_move),
            "mid-iteration clock ponderhit must publish one legal completed result");
}

// Pauses once at a chosen interior side-to-move after a target depth has been
// completed so mid-iteration ponderhit conversion can be exercised
// deterministically on both even and odd plies.
class SideGatedMaterialEvaluator final : public Evaluator {
public:
    explicit SideGatedMaterialEvaluator(const Color gate_side) noexcept
        : gate_side_(gate_side) {}

    int evaluate(const GameState& state, Color perspective) const override {
        if (armed_.load(std::memory_order_acquire) &&
            state.side_to_move() == gate_side_ &&
            !triggered_.exchange(true, std::memory_order_acq_rel)) {
            const auto deadline = std::chrono::steady_clock::now() + 5s;
            while (!released_.load(std::memory_order_acquire) &&
                   std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(1ms);
            }
        }
        return inner_.evaluate(state, perspective);
    }

    [[nodiscard]] bool supports_concurrent_evaluation() const noexcept override { return true; }

    void arm() noexcept { armed_.store(true, std::memory_order_release); }
    void release() noexcept { released_.store(true, std::memory_order_release); }
    [[nodiscard]] bool triggered() const noexcept {
        return triggered_.load(std::memory_order_acquire);
    }

private:
    Color gate_side_;
    koi::test::MaterialEvaluator inner_;
    std::atomic_bool armed_{false};
    mutable std::atomic_bool triggered_{false};
    std::atomic_bool released_{false};
};

void test_mid_iteration_ponderhit_uses_root_side_clock_on_odd_plies() {
    struct Case {
        const char* fen;
        Color root_side;
        Color gate_side;
        bool omit_opponent_clock;
    };
    const std::array<Case, 6> cases{{
        {"4k3/8/4bPP1/2B3K1/8/7P/8/8 w - - 7 77", Color::white, Color::white, false},
        {"4k3/8/4bPP1/2B3K1/8/7P/8/8 w - - 7 77", Color::white, Color::black, false},
        {"4k3/8/4bPP1/2B3K1/8/7P/8/8 w - - 7 77", Color::white, Color::white, true},
        {"R7/8/6k1/4B1p1/6bp/4K3/6r1/8 b - - 11 127", Color::black, Color::black, false},
        {"R7/8/6k1/4B1p1/6bp/4K3/6r1/8 b - - 11 127", Color::black, Color::white, false},
        {"R7/8/6k1/4B1p1/6bp/4K3/6r1/8 b - - 11 127", Color::black, Color::black, true},
    }};

    constexpr auto kOwnClock = std::chrono::milliseconds{2'000};
    constexpr auto kOpponentClock = std::chrono::milliseconds{3'000'000};
    for (const Case& test_case : cases) {
        const auto root = GameState::from_fen(test_case.fen);
        require(root.has_value() && root->side_to_move() == test_case.root_side,
                "asymmetric ponderhit test position must parse with expected side to move");

        auto evaluator = std::make_shared<SideGatedMaterialEvaluator>(test_case.gate_side);
        SearchService service(evaluator, {}, 16);

        std::atomic<int> completions{0};
        std::optional<SearchResult> result;
        SearchEventSink sink;
        sink.on_info = [&evaluator](const SearchInfo& info) {
            if (info.depth >= 3) {
                evaluator->arm();
            }
        };
        sink.on_complete = [&completions, &result](const SearchResult& completed) {
            result = completed;
            completions.fetch_add(1, std::memory_order_release);
        };

        SearchLimits ponder_limits;
        ponder_limits.ponder = true;
        if (test_case.root_side == Color::white) {
            ponder_limits.white_clock = koi::ClockLimit{kOwnClock, std::chrono::milliseconds{0}};
            if (!test_case.omit_opponent_clock) {
                ponder_limits.black_clock =
                    koi::ClockLimit{kOpponentClock, std::chrono::milliseconds{0}};
            }
        } else {
            ponder_limits.black_clock = koi::ClockLimit{kOwnClock, std::chrono::milliseconds{0}};
            if (!test_case.omit_opponent_clock) {
                ponder_limits.white_clock =
                    koi::ClockLimit{kOpponentClock, std::chrono::milliseconds{0}};
            }
        }

        SearchOptions options;
        options.move_overhead_ms = 250;
        auto handle = service.start(*root, ponder_limits, sink, options);
        const bool paused_mid_search = wait_for([&evaluator] { return evaluator->triggered(); }, 10s);
        if (!paused_mid_search) {
            evaluator->release();
            handle.stop();
            handle.wait();
        }
        require(paused_mid_search,
                "ponder search must enter an interior evaluation before ponderhit");

        SearchLimits converted = ponder_limits;
        converted.ponder = false;
        const auto hit_sent = std::chrono::steady_clock::now();
        handle.request_ponderhit(converted, 0U);
        evaluator->release();

        const bool finished = wait_for([&handle] { return !handle.running(); }, 2s);
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - hit_sent);
        if (!finished) {
            handle.stop();
        }
        handle.wait();

        require(finished && elapsed < std::chrono::milliseconds{1'500},
                "mid-iteration ponderhit with asymmetric clocks must never adopt the opponent's clock");
        require(completions.load(std::memory_order_acquire) == 1 && result.has_value() &&
                    result->best_move.has_value() && root->is_legal(*result->best_move),
                "asymmetric mid-iteration ponderhit must publish one legal move");
        require(result->timing.usable > std::chrono::milliseconds::zero() &&
                    result->timing.usable <= kOwnClock,
                "reconfigured ponderhit usable clock must reflect the root side's clock");
        require(result->timing.hard_budget > std::chrono::milliseconds::zero() &&
                    result->timing.hard_budget <= kOwnClock / 4,
                "reconfigured ponderhit hard budget must stay within the root side's ceiling");
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<koi::test::TestCase> tests = {
        {"search service depth search", test_depth_limited_search_completes_once},
        {"search service stop", test_stop_ends_an_infinite_search},
        {"search service evaluator swap", test_set_evaluator_applies_to_the_next_search},
        {"search service evaluator pinning", test_running_search_keeps_its_evaluator},
        {"search service concurrent evaluator swap", test_concurrent_evaluator_swap_is_safe},
        {"search service hash controls", test_hash_controls_are_observable},
        {"search service sinkless search", test_search_without_a_sink_still_completes},
        {"search service ponderhit conversion", test_request_ponderhit_converts_a_running_ponder_search},
        {"search service ponderhit surplus depth abort", test_ponderhit_aborts_surplus_ponder_depth_immediately},
        {"search service incremental hooks", test_search_forwards_advisory_incremental_hooks},
        {"interior tablebase hook cutoff", test_interior_tablebase_hook_cuts_off_a_decisive_score},
        {"interior tablebase hook non-decisive", test_interior_tablebase_hook_ignores_non_decisive_results},
        {"interior tablebase hook zero mate", test_interior_tablebase_hook_ignores_zero_mate_draws},
        {"interior tablebase hook fifty move", test_interior_tablebase_hook_respects_the_fifty_move_rule},
        {"interior tablebase hook exception", test_interior_tablebase_hook_exceptions_are_swallowed},
        {"interior tablebase default off", test_interior_tablebase_default_off_is_byte_identical},
        {"search service stop_after overflow", test_stop_after_extreme_duration_does_not_overflow},
        {"search service stop_after ponderhit races", test_stop_after_and_ponderhit_races_complete_cleanly},
        {"search service concurrent stop_after race-free", test_concurrent_stop_after_rearm_is_race_free},
        {"root worker pool failure propagation", test_root_worker_pool_exception_reports_helper_failure},
        {"terminal ponder infinite waits after ponderhit",
         test_terminal_ponder_infinite_waits_for_stop_after_ponderhit},
        {"search service evaluator worker pool reuse and reset",
         test_evaluator_worker_pool_reuses_and_resets_across_moves},
        {"search service multi-thread worker pool reuse and trim",
         test_evaluator_worker_pool_reuses_and_trims_multi_thread_workers},
        {"search service move operations and impossible searchmoves",
         test_search_service_move_operations_and_impossible_searchmoves},
        {"search service null evaluator, empty handle, and option clamping",
         test_null_evaluator_rejection_empty_handle_and_option_clamping},
        {"search budget local and concurrent shared limits",
         test_search_budget_local_and_concurrent_shared_limits},
        {"search session lifecycle guards, ponderhit, and once completion",
         test_search_session_lifecycle_guards_ponderhit_and_once_completion},
        {"debug log formatting, directory rejection, rotation, and concurrency",
         test_debug_log_formatting_directory_rejection_rotation_and_concurrency},
        {"overlapping single-thread handles share service cleanly",
         test_overlapping_single_thread_handles_share_service_cleanly},
        {"clock ponderhit aborts surplus ponder iteration mid-ply",
         test_clock_ponderhit_aborts_surplus_ponder_iteration_promptly},
        {"mid-iteration ponderhit uses root side clock on odd plies",
         test_mid_iteration_ponderhit_uses_root_side_clock_on_odd_plies},
    };
    return koi::test::run_tests(tests, argc, argv);
}
