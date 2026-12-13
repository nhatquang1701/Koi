#include "koi/detail/feature_state.hpp"

#include <algorithm>
#include <mutex>

namespace koi::detail {

FeatureState::FeatureState() {
    for (std::size_t index = 0; index < kMaximumGameStateHistory; ++index) {
        published_[index].store(nullptr, std::memory_order_relaxed);
        published_valid_[index].store(false, std::memory_order_relaxed);
        keys_[index].store(0, std::memory_order_relaxed);
    }
}

FeatureState::FeatureState(const FeatureState& other)
    : FeatureState(other, kMaximumGameStateHistory - 1) {}

FeatureState::FeatureState(const FeatureState& other,
                           const std::size_t source_history_size) {
    for (std::size_t index = 0; index < kMaximumGameStateHistory; ++index) {
        published_[index].store(nullptr, std::memory_order_relaxed);
        published_valid_[index].store(false, std::memory_order_relaxed);
        keys_[index].store(0, std::memory_order_relaxed);
    }

    std::shared_lock lock(other.mutex_);
    const std::size_t copy_count = std::min(
        source_history_size + 1, kMaximumGameStateHistory);
    for (std::size_t index = 0; index < copy_count; ++index) {
        if (other.valid_[index] && other.slots_[index] != nullptr) {
            slots_[index] = std::make_unique<Entry>(*other.slots_[index]);
        }
        valid_[index] = other.valid_[index];
        const std::uint64_t key = valid_[index] ?
            other.keys_[index].load(std::memory_order_acquire) : 0;
        if (valid_[index] && slots_[index] != nullptr) {
            slots_[index]->position_key = key;
            published_[index].store(slots_[index].get(), std::memory_order_release);
            keys_[index].store(key, std::memory_order_release);
            published_valid_[index].store(true, std::memory_order_release);
        }
    }
    cache_misses_.store(other.cache_misses_.load(std::memory_order_relaxed),
                        std::memory_order_relaxed);
}

PositionFeatures FeatureState::get_or_compute(const std::size_t cache_index,
                                              const std::uint64_t position_key,
                                              const Position& position,
                                              const FeatureBuilder builder) const noexcept {
    PositionFeatures features;
    (void)get_or_compute_into(cache_index, position_key, position, builder, features);
    // NRVO constructs the return object in place, so this wrapper keeps the
    // by-value API's copy count: one slot copy on a hit, one slot copy on a
    // miss, with the same snapshot contents as the former direct returns.
    return features;
}

bool FeatureState::get_or_compute_into(const std::size_t cache_index,
                                       const std::uint64_t position_key,
                                       const Position& position,
                                       const FeatureBuilder builder,
                                       PositionFeatures& out) const noexcept {
    if (builder == nullptr) {
        out = {};
        return false;
    }

    if (cache_index < kMaximumGameStateHistory) {
        // The published pointer is only stable while the shared lock is held: a
        // concurrent writer replaces the slot entry in place, so reading
        // `entry->features` without the lock could observe a torn struct.
        std::shared_lock shared_lock(mutex_);
        if (published_valid_[cache_index].load(std::memory_order_acquire)) {
            const Entry* entry = published_[cache_index].load(std::memory_order_acquire);
            if (entry != nullptr && keys_[cache_index].load(std::memory_order_acquire) == position_key) {
                out = entry->features;
                return false;
            }
        }
    }

    std::unique_lock lock(mutex_);
    if (cache_index < kMaximumGameStateHistory) {
        const auto& entry = slots_[cache_index];
        if (valid_[cache_index] && entry != nullptr && entry->position_key == position_key) {
            out = entry->features;
            return false;
        }
    }

    cache_misses_.fetch_add(1, std::memory_order_relaxed);
    // Fill the caller's snapshot in place, then mirror it into the slot: the
    // miss path pays only the slot copy, and a caller keeps the builder result
    // even when allocating or storing the entry throws.  Value-initialize
    // first because the former builder return carried PositionFeatures
    // defaults for every field the builder itself did not write.
    out = {};
    builder(position, out);
    if (cache_index < kMaximumGameStateHistory) {
        try {
            if (slots_[cache_index] == nullptr) {
                slots_[cache_index] = std::make_unique<Entry>();
            }
            slots_[cache_index]->position_key = position_key;
            slots_[cache_index]->features = out;
            valid_[cache_index] = true;
            published_[cache_index].store(slots_[cache_index].get(), std::memory_order_release);
            keys_[cache_index].store(position_key, std::memory_order_release);
            published_valid_[cache_index].store(true, std::memory_order_release);
        } catch (...) {
            valid_[cache_index] = false;
            published_valid_[cache_index].store(false, std::memory_order_release);
            keys_[cache_index].store(0, std::memory_order_release);
        }
    }
    return true;
}

void FeatureState::invalidate(const std::size_t cache_index) noexcept {
    std::unique_lock lock(mutex_);
    if (cache_index >= kMaximumGameStateHistory) {
        return;
    }
    valid_[cache_index] = false;
    published_valid_[cache_index].store(false, std::memory_order_release);
    keys_[cache_index].store(0, std::memory_order_release);
}

std::uint64_t FeatureState::cache_misses() const noexcept {
    return cache_misses_.load(std::memory_order_relaxed);
}

} // namespace koi::detail
