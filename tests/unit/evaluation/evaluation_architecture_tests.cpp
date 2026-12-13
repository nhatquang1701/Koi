#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "koi/detail/evaluation_context.hpp"
#include "koi/detail/search_context.hpp"
#include "koi/evaluator.hpp"
#include "koi/move.hpp"

#include "koi_test_support.hpp"

namespace {

using koi::test::require;

class CountingWorker final : public koi::EvaluatorWorker {
public:
    explicit CountingWorker(const int value) : value_(value) {}

    int evaluate(const koi::GameState&, const koi::Color) override {
        return value_;
    }

    void on_make_move(const koi::GameState&, const koi::MoveMetadata&, const int,
                      const std::uint64_t) override {
        ++make_moves;
    }

    void on_make_move_with_key(const koi::GameState&, const koi::MoveMetadata&, const int,
                               const std::uint64_t, const koi::PositionKeyAndSide) override {
        ++make_moves_with_key;
    }

    void on_unmake_move(const int) override {
        ++unmake_moves;
    }

    void on_make_null_move(const koi::GameState&, const int, const std::uint64_t) override {
        ++make_nulls;
    }

    void on_make_null_move_with_key(const koi::GameState&, const int, const std::uint64_t,
                                    const std::uint64_t) override {
        ++make_nulls_with_key;
    }

    void on_unmake_null_move(const int) override {
        ++unmake_nulls;
    }

    void prepare_new_search() noexcept override {
        ++prepare_calls;
    }

    int make_moves = 0;
    int make_moves_with_key = 0;
    int unmake_moves = 0;
    int make_nulls = 0;
    int make_nulls_with_key = 0;
    int unmake_nulls = 0;
    int prepare_calls = 0;

private:
    int value_;
};

class WorkerEvaluator final : public koi::Evaluator {
public:
    int evaluate(const koi::GameState&, const koi::Color) const override {
        return 3;
    }

    std::unique_ptr<koi::EvaluatorWorker> create_worker() const override {
        ++worker_creations;
        auto worker = std::make_unique<CountingWorker>(17);
        last_worker.store(worker.get(), std::memory_order_relaxed);
        return worker;
    }

    mutable std::atomic<int> worker_creations{0};
    mutable std::atomic<CountingWorker*> last_worker{nullptr};
};

class BaseOnlyEvaluator final : public koi::Evaluator {
public:
    int evaluate(const koi::GameState&, const koi::Color) const override {
        return 9;
    }
};

void test_worker_context_owns_one_private_worker_per_search_context() {
    WorkerEvaluator evaluator;
    koi::detail::EvaluationContext first(evaluator, nullptr);
    koi::detail::EvaluationContext second(evaluator, nullptr);
    const koi::GameState root = koi::GameState::startpos();

    require(first.has_private_worker() && second.has_private_worker(),
            "worker-capable evaluators must create private evaluation workers");
    require(evaluator.worker_creations == 2,
            "each evaluation context must create exactly one worker");
    require(first.evaluate(root, koi::Color::white) == 17 &&
                second.evaluate(root, koi::Color::black) == 17,
            "evaluation contexts must call their private workers");
}

void test_worker_context_preserves_base_evaluator_fallback() {
    BaseOnlyEvaluator evaluator;
    koi::detail::EvaluationContext context(evaluator, nullptr);
    require(!context.has_private_worker(),
            "evaluators without a worker capability must use the base path");
    require(context.evaluate(koi::GameState::startpos(), koi::Color::white) == 9,
            "the base evaluator must remain authoritative without a worker");
}

void test_search_context_owns_evaluation_execution_boundary() {
    require(koi::detail::SearchContext::has_evaluation_context(),
            "search context must expose a private evaluation-context boundary");
}

void test_evaluation_context_forwards_advisory_notifications() {
    WorkerEvaluator evaluator;
    koi::detail::EvaluationContext context(evaluator, nullptr);
    CountingWorker* worker = evaluator.last_worker.load(std::memory_order_relaxed);
    require(worker != nullptr,
            "notification forwarding requires a private worker");

    koi::GameState state = koi::GameState::startpos();
    const auto move = koi::Move::parse_uci("e2e4");
    require(move.has_value(), "notification fixture move must parse");
    const auto metadata = state.describe_move(*move);
    require(metadata.has_value(), "notification fixture move must describe");

    context.notify_make_move(state, *metadata, 0, state.position_key());
    context.notify_unmake_move(1);
    context.notify_make_null_move(state, 1, state.position_key());
    context.notify_unmake_null_move(2);
    require(worker->make_moves == 1 &&
                worker->unmake_moves == 1 &&
                worker->make_nulls == 1 &&
                worker->unmake_nulls == 1,
            "evaluation context must forward every advisory notification");

    BaseOnlyEvaluator base_only;
    koi::detail::EvaluationContext base_context(base_only, nullptr);
    base_context.notify_make_move(state, *metadata, 0, state.position_key());
    base_context.notify_unmake_move(1);
    base_context.notify_make_null_move(state, 1, state.position_key());
    base_context.notify_unmake_null_move(2);
}

void test_evaluator_worker_pool_lifecycle_caps_and_concurrency() {
    koi::detail::EvaluatorWorkerPool pool;
    WorkerEvaluator eval_a;
    WorkerEvaluator eval_b;
    BaseOnlyEvaluator base_only;

    // 1. Reuse across consecutive leases calls prepare_new_search() and avoids recreation.
    koi::EvaluatorWorker* first_ptr = nullptr;
    {
        auto lease = pool.acquire(eval_a);
        require(lease.worker != nullptr, "worker-capable evaluator must lease a worker");
        first_ptr = lease.worker.get();
    }
    require(pool.cached_count() == 1U, "releasing a lease must cache the worker");
    {
        auto reused = pool.acquire(eval_a);
        require(reused.worker.get() == first_ptr && eval_a.worker_creations == 1,
                "subsequent acquire for the same owner must reuse the pooled worker");
        auto* counting = static_cast<CountingWorker*>(reused.worker.get());
        require(counting->prepare_calls == 1,
                "reused worker must invoke prepare_new_search()");

        // Move constructor and move assignment transfer ownership cleanly.
        koi::detail::EvaluatorWorkerPool::Lease moved_ctor(std::move(reused));
        require(reused.worker == nullptr && moved_ctor.worker.get() == first_ptr,
                "Lease move constructor must transfer worker ownership");
        koi::detail::EvaluatorWorkerPool::Lease moved_assign = pool.acquire(eval_a);
        require(eval_a.worker_creations == 2,
                "concurrent acquire while cached worker is leased must create a fresh worker");
        moved_assign = std::move(moved_ctor);
        require(moved_ctor.worker == nullptr && moved_assign.worker.get() == first_ptr &&
                    pool.cached_count() == 1U,
                "Lease move assignment must release previous worker and adopt the moved one");
    }
    require(pool.cached_count() == 2U, "both leases must return to the pool");

    // 2. Owner mismatch discards workers owned by another evaluator.
    {
        auto b_lease = pool.acquire(eval_b);
        require(b_lease.worker != nullptr && eval_b.worker_creations == 1 &&
                    pool.cached_count() == 0U,
                "acquiring for a different evaluator must discard mismatched pooled workers");
    }
    require(pool.cached_count() == 1U, "eval_b worker must now be cached");

    // 3. Base-only evaluator (create_worker() == nullptr) leases safely without polluting pool.
    {
        auto null_lease = pool.acquire(base_only);
        require(null_lease.worker == nullptr,
                "base-only evaluator must return an empty worker lease");
    }
    require(pool.cached_count() == 0U, "releasing null worker must not inflate cached_count");

    // 4. reset() invalidates in-flight epoch so stale leases are discarded on release.
    {
        auto stale = pool.acquire(eval_a);
        pool.reset();
        require(pool.cached_count() == 0U, "reset() must clear cached entries immediately");
    }
    require(pool.cached_count() == 0U,
            "releasing a lease from a pre-reset epoch must discard it");

    // 5. Capacity saturation (kMaxPooled == 64) and trim().
    {
        std::vector<koi::detail::EvaluatorWorkerPool::Lease> many;
        many.reserve(koi::detail::EvaluatorWorkerPool::kMaxPooled + 4U);
        for (std::size_t i = 0; i < koi::detail::EvaluatorWorkerPool::kMaxPooled + 4U; ++i) {
            many.push_back(pool.acquire(eval_a));
        }
    }
    require(pool.cached_count() == koi::detail::EvaluatorWorkerPool::kMaxPooled,
            "pool must cap cached workers at kMaxPooled");
    pool.trim(4U);
    require(pool.cached_count() == 4U, "trim(4) must reduce cached_count to 4");
    pool.trim(0U);
    require(pool.cached_count() == 0U, "trim(0) must empty the pool");

    // 6. Multi-threaded acquire/release/trim/reset stress (TSan surface).
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&pool, &eval_a, t] {
            const koi::GameState start = koi::GameState::startpos();
            for (int iter = 0; iter < 64; ++iter) {
                auto lease = pool.acquire(eval_a);
                require(lease.worker != nullptr &&
                            lease.worker->evaluate(start, koi::Color::white) == 17,
                        "concurrently leased worker must remain valid");
                if (t == 0 && (iter % 16) == 0) {
                    pool.trim(2U);
                } else if (t == 1 && (iter % 23) == 0) {
                    pool.reset();
                }
            }
        });
    }
    for (std::thread& th : threads) {
        th.join();
    }
    require(pool.cached_count() <= koi::detail::EvaluatorWorkerPool::kMaxPooled,
            "pool count must remain bounded after concurrent stress");
}

void test_external_borrowed_worker_and_mutex_guarded_base_evaluator() {
    WorkerEvaluator evaluator;
    CountingWorker borrowed(42);
    koi::GameState state = koi::GameState::startpos();
    const koi::Move move = koi::test::require_value(koi::Move::parse_uci("e2e4"), "e2e4");
    const koi::MoveMetadata metadata =
        koi::test::require_value(state.describe_move(move), "e2e4 metadata");

    {
        koi::detail::EvaluationContext ctx(evaluator, nullptr, &borrowed);
        require(ctx.has_private_worker(),
                "borrowed external worker must report has_private_worker()");
        require(evaluator.worker_creations.load(std::memory_order_relaxed) == 0,
                "external worker seam must not allocate a duplicate worker");
        require(ctx.evaluate(state, koi::Color::white) == 42,
                "borrowed external worker must serve evaluate()");
        require(ctx.evaluate_with_key(state, koi::Color::white, state.side_to_move(),
                                      state.position_key()) == 42,
                "borrowed external worker must serve evaluate_with_key()");
        ctx.notify_make_move(state, metadata, 0, state.position_key(),
                             state.position_key_and_side());
        ctx.notify_unmake_move(1);
        ctx.notify_make_null_move(state, 1, state.position_key(), state.position_key() ^ 1ULL);
        ctx.notify_unmake_null_move(2);
    }
    require(borrowed.make_moves_with_key == 1 && borrowed.unmake_moves == 1 &&
                borrowed.make_nulls_with_key == 1 && borrowed.unmake_nulls == 1,
            "borrowed worker must survive EvaluationContext teardown and receive keyed hooks");

    // Base-only evaluator shared across threads through an explicit mutex.
    BaseOnlyEvaluator base_only;
    std::mutex eval_mutex;
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&] {
            koi::detail::EvaluationContext ctx(base_only, &eval_mutex);
            const koi::GameState start = koi::GameState::startpos();
            for (int iter = 0; iter < 32; ++iter) {
                require(ctx.evaluate(start, koi::Color::white) == 9 &&
                            ctx.evaluate_with_key(start, koi::Color::black, start.side_to_move(),
                                                  start.position_key()) == 9,
                        "mutex-guarded base evaluator must return stable scores concurrently");
            }
        });
    }
    for (std::thread& th : threads) {
        th.join();
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<koi::test::TestCase> tests{
        {"worker ownership", test_worker_context_owns_one_private_worker_per_search_context},
        {"base fallback", test_worker_context_preserves_base_evaluator_fallback},
        {"search evaluation boundary", test_search_context_owns_evaluation_execution_boundary},
        {"advisory notification forwarding",
         test_evaluation_context_forwards_advisory_notifications},
        {"evaluator worker pool lifecycle, caps, and concurrency",
         test_evaluator_worker_pool_lifecycle_caps_and_concurrency},
        {"external borrowed worker and mutex-guarded base evaluator",
         test_external_borrowed_worker_and_mutex_guarded_base_evaluator},
    };

    return koi::test::run_tests(tests, argc, argv);
}
