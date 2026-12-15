#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>

#include "koi/completion_gate.hpp"
#include "koi/detail/thread_stack.hpp"

namespace koi::detail {

struct PonderhitConversion {
    SearchLimits limits;
    std::chrono::steady_clock::time_point received_at{};
    std::optional<std::uint32_t> observed_overhead_ms;
};

// Owns the lifecycle of exactly one search request. The request snapshots are
// immutable after construction; the working search context is owned by the
// worker launched for this session.
class SearchSession {
public:
    SearchSession(GameState root, SearchLimits limits, SearchOptions options);
    SearchSession(const SearchSession&) = delete;
    SearchSession& operator=(const SearchSession&) = delete;
    ~SearchSession();

    [[nodiscard]] const GameState& root() const noexcept { return root_; }
    [[nodiscard]] const SearchLimits& limits() const noexcept { return limits_; }
    [[nodiscard]] const SearchOptions& options() const noexcept { return options_; }
    [[nodiscard]] const SearchRequestIdentity& identity() const noexcept { return identity_; }
    [[nodiscard]] std::uint64_t generation() const noexcept { return identity_.generation; }
    [[nodiscard]] std::atomic_bool& stop_requested() noexcept { return stop_requested_; }

    void launch(std::function<void()> work);
    void stop() noexcept;
    void wait();
    void wait_until_stopped();
    void wait_until_stopped_or_ponderhit();
    [[nodiscard]] bool running() const noexcept {
        return running_.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool publish_completion(const SearchEventSink& sink,
                                          const SearchResult& result) noexcept;

    // Records a UCI ponderhit conversion for the running worker. The worker
    // consumes it at the top of the next iteration and re-arms timing from
    // `received_at`. If the converted search already satisfied its depth cap
    // during pondering, an in-flight deeper iteration is aborted immediately.
    void request_ponderhit(SearchLimits limits,
                           std::optional<std::uint32_t> observed_overhead_ms = std::nullopt);
    void note_completed_depth(int depth) noexcept {
        completed_depth_.store(depth, std::memory_order_release);
    }
    // Arms a bounded fallback deadline: the search is stopped after `delay`
    // unless it completed or was stopped earlier.  A jthread timer owned by the
    // session; re-arming joins the previous timer.
    void request_stop_after(std::chrono::milliseconds delay);
    [[nodiscard]] const std::atomic_bool& ponderhit_requested() const noexcept {
        return ponderhit_requested_;
    }
    [[nodiscard]] bool ponderhit_pending() const noexcept {
        return ponderhit_requested_.load(std::memory_order_acquire);
    }
    [[nodiscard]] std::optional<PonderhitConversion> take_ponderhit();

private:
    void mark_finished() noexcept;
    void stop_internal(bool cancel_timer) noexcept;

    GameState root_;
    SearchLimits limits_;
    SearchOptions options_;
    SearchRequestIdentity identity_;
    std::atomic_bool stop_requested_ = false;
    std::atomic_bool running_ = false;
    std::atomic_bool ponderhit_requested_ = false;
    std::atomic<int> completed_depth_{0};
    CompletionOnce completion_once_;
    std::mutex stop_mutex_;
    std::condition_variable stop_condition_;
    std::mutex ponderhit_mutex_;
    std::optional<PonderhitConversion> ponderhit_conversion_;
    WorkerThread worker_;
    std::mutex stop_timer_mutex_;
    bool finished_ = false;
    std::jthread stop_timer_;
};

} // namespace koi::detail
