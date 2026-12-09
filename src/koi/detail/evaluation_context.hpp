#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>

#include "koi/evaluator.hpp"

namespace koi::detail {

// Thread-safe per-SearchService lease pool for reusing stateful EvaluatorWorker
// instances (such as NnueWorker with its allocated arenas and Finny caches)
// across consecutive moves in a game (for the main worker as well as Lazy SMP
// and root-parallel workers).  reset() bumps an epoch so any in-flight worker
// created before set_evaluator() / clear_hash() is discarded instead of
// returned; owner pointer matching additionally prevents cross-evaluator reuse.
class EvaluatorWorkerPool {
public:
    static constexpr std::size_t kMaxPooled = 64;

    struct Lease {
        EvaluatorWorkerPool* pool = nullptr;
        std::unique_ptr<EvaluatorWorker> worker;
        const Evaluator* owner = nullptr;
        std::uint64_t epoch = 0;

        Lease() noexcept = default;
        Lease(EvaluatorWorkerPool* parent,
              std::unique_ptr<EvaluatorWorker> leased_worker,
              const Evaluator* leased_owner,
              const std::uint64_t leased_epoch) noexcept
            : pool(parent), worker(std::move(leased_worker)),
              owner(leased_owner), epoch(leased_epoch) {}
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Lease(Lease&& other) noexcept
            : pool(std::exchange(other.pool, nullptr)),
              worker(std::move(other.worker)),
              owner(std::exchange(other.owner, nullptr)),
              epoch(other.epoch) {}
        Lease& operator=(Lease&& other) noexcept {
            if (this != &other) {
                release();
                pool = std::exchange(other.pool, nullptr);
                worker = std::move(other.worker);
                owner = std::exchange(other.owner, nullptr);
                epoch = other.epoch;
            }
            return *this;
        }
        ~Lease() noexcept { release(); }

        void release() noexcept {
            if (pool != nullptr && worker != nullptr) {
                pool->release(std::move(worker), owner, epoch);
                pool = nullptr;
                owner = nullptr;
            }
        }
    };

    [[nodiscard]] Lease acquire(const Evaluator& evaluator) {
        std::unique_ptr<EvaluatorWorker> leased;
        std::array<std::unique_ptr<EvaluatorWorker>, kMaxPooled> discarded{};
        std::size_t discard_count = 0;
        std::uint64_t leased_epoch = 0;
        {
            std::lock_guard lock(mutex_);
            leased_epoch = epoch_;
            while (cached_count_ > 0) {
                Entry entry = std::move(cached_[--cached_count_]);
                cached_[cached_count_].owner = nullptr;
                if (entry.worker != nullptr && entry.owner == &evaluator) {
                    leased = std::move(entry.worker);
                    break;
                }
                discarded[discard_count++] = std::move(entry.worker);
            }
        }
        if (leased != nullptr) {
            leased->prepare_new_search();
        } else {
            leased = evaluator.create_worker();
        }
        return Lease(this, std::move(leased), &evaluator, leased_epoch);
    }

    void reset() noexcept {
        std::array<std::unique_ptr<EvaluatorWorker>, kMaxPooled> discarded{};
        {
            std::lock_guard lock(mutex_);
            ++epoch_;
            for (std::size_t i = 0; i < cached_count_; ++i) {
                discarded[i] = std::move(cached_[i].worker);
                cached_[i].owner = nullptr;
            }
            cached_count_ = 0;
        }
    }

    void trim(const std::size_t max_entries) noexcept {
        const std::size_t keep = std::min(max_entries, kMaxPooled);
        std::array<std::unique_ptr<EvaluatorWorker>, kMaxPooled> discarded{};
        std::size_t discard_count = 0;
        {
            std::lock_guard lock(mutex_);
            while (cached_count_ > keep) {
                --cached_count_;
                discarded[discard_count++] = std::move(cached_[cached_count_].worker);
                cached_[cached_count_].owner = nullptr;
            }
        }
    }

    [[nodiscard]] std::size_t cached_count() const noexcept {
        std::lock_guard lock(mutex_);
        return cached_count_;
    }

private:
    struct Entry {
        std::unique_ptr<EvaluatorWorker> worker;
        const Evaluator* owner = nullptr;
    };

    void release(std::unique_ptr<EvaluatorWorker> worker,
                 const Evaluator* owner,
                 const std::uint64_t leased_epoch) noexcept {
        std::unique_ptr<EvaluatorWorker> discarded;
        {
            std::lock_guard lock(mutex_);
            if (epoch_ == leased_epoch && cached_count_ < kMaxPooled) {
                cached_[cached_count_++] = Entry{std::move(worker), owner};
            } else {
                discarded = std::move(worker);
            }
        }
    }

    mutable std::mutex mutex_;
    std::array<Entry, kMaxPooled> cached_{};
    std::size_t cached_count_ = 0;
    std::uint64_t epoch_ = 0;
};

// Owns evaluation execution state for one search context. Stateful evaluator
// workers stay local (or borrow an externally leased worker); stateless
// evaluators retain the existing guarded path.
class EvaluationContext final {
public:
    EvaluationContext(const Evaluator& evaluator, std::mutex* evaluator_mutex,
                      EvaluatorWorker* external_worker = nullptr);
    EvaluationContext(const EvaluationContext&) = delete;
    EvaluationContext& operator=(const EvaluationContext&) = delete;
    EvaluationContext(EvaluationContext&&) = delete;
    EvaluationContext& operator=(EvaluationContext&&) = delete;
    ~EvaluationContext();

    [[nodiscard]] int evaluate(const GameState&, Color perspective);
    [[nodiscard]] int evaluate_with_key(const GameState&, Color perspective,
                                        Color side_to_move, std::uint64_t position_key);
    [[nodiscard]] bool has_private_worker() const noexcept {
        return worker_ != nullptr;
    }

    // Advisory lifecycle notifications forwarded to the private worker, if any.
    void notify_make_move(const GameState& state, const MoveMetadata& metadata,
                          int ply, std::uint64_t parent_key) {
        if (worker_ != nullptr) {
            worker_->on_make_move(state, metadata, ply, parent_key);
        }
    }
    void notify_make_move(const GameState& state, const MoveMetadata& metadata,
                          int ply, std::uint64_t parent_key,
                          PositionKeyAndSide child_ks) {
        if (worker_ != nullptr) {
            worker_->on_make_move_with_key(state, metadata, ply, parent_key, child_ks);
        }
    }
    void notify_unmake_move(int child_ply) {
        if (worker_ != nullptr) {
            worker_->on_unmake_move(child_ply);
        }
    }
    void notify_make_null_move(const GameState& state, int ply,
                               std::uint64_t parent_key) {
        if (worker_ != nullptr) {
            worker_->on_make_null_move(state, ply, parent_key);
        }
    }
    void notify_make_null_move(const GameState& state, int ply,
                               std::uint64_t parent_key, std::uint64_t child_key) {
        if (worker_ != nullptr) {
            worker_->on_make_null_move_with_key(state, ply, parent_key, child_key);
        }
    }
    void notify_unmake_null_move(int child_ply) {
        if (worker_ != nullptr) {
            worker_->on_unmake_null_move(child_ply);
        }
    }

private:
    const Evaluator& evaluator_;
    std::mutex* evaluator_mutex_ = nullptr;
    std::unique_ptr<EvaluatorWorker> owned_worker_;
    EvaluatorWorker* worker_ = nullptr;
};

} // namespace koi::detail
