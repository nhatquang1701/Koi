#include "koi/search_service.hpp"
#include "koi/transposition_table.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "koi/detail/evaluation_context.hpp"
#include "koi/detail/search_constants.hpp"
#include "koi/detail/search_ordering_tables.hpp"
#include "koi/detail/search_runner.hpp"
#include "koi/detail/search_session.hpp"

namespace koi {

namespace detail {

std::size_t normalized_threads(std::size_t threads) noexcept {
    return std::clamp(threads, std::size_t{1}, maximum_search_threads());
}

constexpr std::size_t normalized_multi_pv(std::size_t multi_pv) noexcept {
    return std::clamp(multi_pv, kMinimumMultiPv, kMaximumMultiPv);
}

constexpr std::uint32_t normalized_move_overhead(std::uint32_t move_overhead_ms) noexcept {
    return std::min(move_overhead_ms, kMaximumMoveOverheadMs);
}

constexpr std::uint32_t normalized_slow_mover(std::uint32_t slow_mover_percent) noexcept {
    return std::clamp(slow_mover_percent, kMinimumSlowMoverPercent, kMaximumSlowMoverPercent);
}

static_assert(normalized_multi_pv(0) == kMinimumMultiPv &&
                  normalized_multi_pv(kMaximumMultiPv + 10) == kMaximumMultiPv &&
                  normalized_move_overhead(0) == 0 &&
                  normalized_move_overhead(kMaximumMoveOverheadMs + 100) ==
                      kMaximumMoveOverheadMs &&
                  normalized_slow_mover(0) == kMinimumSlowMoverPercent &&
                  normalized_slow_mover(kMaximumSlowMoverPercent + 100) ==
                      kMaximumSlowMoverPercent,
              "SearchService option normalizers must clamp to shared search_constants bounds");

} // namespace detail

struct SearchService::Impl {
    explicit Impl(std::shared_ptr<const Evaluator> evaluator, HashMemoryPolicy hash_memory_policy,
                  std::size_t initial_hash_mb)
        : evaluator(std::move(evaluator)),
          table(std::make_shared<TranspositionTable>(initial_hash_mb, std::move(hash_memory_policy))),
          evaluator_mutex(std::make_shared<std::mutex>()),
          ordering_pool(std::make_shared<detail::SearchOrderingPool>()),
          eval_worker_pool(std::make_shared<detail::EvaluatorWorkerPool>()) {}

    // Guards the evaluator pointer against concurrent start()/set_evaluator()
    // calls.  evaluator_mutex is unrelated: it serializes evaluation work on
    // evaluators that cannot run concurrently, never configuration.
    mutable std::mutex config_mutex;
    std::shared_ptr<const Evaluator> evaluator;
    std::shared_ptr<TranspositionTable> table;
    std::shared_ptr<std::mutex> evaluator_mutex;
    std::shared_ptr<detail::SearchOrderingPool> ordering_pool;
    std::shared_ptr<detail::EvaluatorWorkerPool> eval_worker_pool;
};

SearchHandle::SearchHandle(std::shared_ptr<detail::SearchSession> state) noexcept
    : state_(std::move(state)) {}

SearchHandle::SearchHandle(SearchHandle&&) noexcept = default;

SearchHandle& SearchHandle::operator=(SearchHandle&& other) noexcept {
    if (this != &other) {
        stop();
        wait();
        state_ = std::move(other.state_);
    }
    return *this;
}

SearchHandle::~SearchHandle() {
    stop();
    wait();
}

void SearchHandle::stop() noexcept {
    if (state_) {
        state_->stop();
    }
}

void SearchHandle::wait() {
    if (state_) {
        state_->wait();
    }
}

bool SearchHandle::running() const noexcept {
    return state_ && state_->running();
}

void SearchHandle::stop_after(std::chrono::milliseconds delay) {
    if (state_ != nullptr) {
        state_->request_stop_after(delay);
    }
}

void SearchHandle::request_ponderhit(
    SearchLimits limits, const std::optional<std::uint32_t> observed_overhead_ms) {
    if (state_) {
        state_->request_ponderhit(std::move(limits), observed_overhead_ms);
    }
}

SearchService::SearchService(std::shared_ptr<const Evaluator> evaluator,
                             HashMemoryPolicy hash_memory_policy,
                             std::size_t initial_hash_mb) {
    if (!evaluator) {
        throw std::invalid_argument("SearchService requires an evaluator");
    }
    impl_ = std::make_shared<Impl>(std::move(evaluator), std::move(hash_memory_policy),
                                   initial_hash_mb);
}

SearchHandle SearchService::start(GameState root, SearchLimits limits, SearchEventSink sink,
                                  SearchOptions options) {
    // The default SearchOptions hash value means "use the service configuration".
    // A non-default value explicitly reconfigures the shared service table.
    if (options.hash_mb != 0) {
        (void)impl_->table->try_set_size_mb(options.hash_mb);
    }

    options.threads = detail::normalized_threads(options.threads);
    options.multi_pv = detail::normalized_multi_pv(options.multi_pv);
    options.move_overhead_ms = detail::normalized_move_overhead(options.move_overhead_ms);
    options.slow_mover_percent = detail::normalized_slow_mover(options.slow_mover_percent);

    std::shared_ptr<const Evaluator> evaluator;
    {
        std::lock_guard lock(impl_->config_mutex);
        evaluator = impl_->evaluator;
    }

    auto session = std::make_shared<detail::SearchSession>(
        std::move(root), std::move(limits), options);
    detail::SearchRunner runner(session, std::move(evaluator), impl_->table,
                                impl_->evaluator_mutex, std::move(sink),
                                impl_->ordering_pool, impl_->eval_worker_pool);
    session->launch([runner = std::move(runner)]() mutable { runner.run(); });
    return SearchHandle(std::move(session));
}

void SearchService::set_evaluator(std::shared_ptr<const Evaluator> evaluator) {
    if (!evaluator) {
        throw std::invalid_argument("SearchService requires a non-null evaluator");
    }
    {
        std::lock_guard lock(impl_->config_mutex);
        impl_->evaluator = std::move(evaluator);
    }
    impl_->eval_worker_pool->reset();
}

std::shared_ptr<const Evaluator> SearchService::evaluator() const {
    std::lock_guard lock(impl_->config_mutex);
    return impl_->evaluator;
}

HashResizeResult SearchService::set_hash_size_mb(std::size_t megabytes) {
    return impl_->table->set_size_mb(megabytes);
}

std::size_t SearchService::hash_size_mb() const noexcept {
    return impl_->table->size_mb();
}

std::size_t SearchService::hashfull_permill() const noexcept {
    return impl_->table->hashfull_permill();
}

void SearchService::clear_hash() noexcept {
    impl_->ordering_pool->reset();
    impl_->eval_worker_pool->reset();
    impl_->table->clear();
}

} // namespace koi
