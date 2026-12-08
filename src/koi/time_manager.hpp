#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>

#include "koi/search_types.hpp"

namespace koi {

using TimePointProvider = std::function<std::chrono::steady_clock::time_point()>;

class TimeManager {
public:
    TimeManager(SearchLimits limits, Color side_to_move, std::uint8_t speed_percent = 100,
                std::uint32_t move_overhead_ms = 30,
                std::uint32_t slow_mover_percent = 100,
                bool dynamic_move_overhead = false);
    TimeManager(SearchLimits limits, Color side_to_move, std::uint8_t speed_percent,
                std::uint32_t move_overhead_ms, std::uint32_t slow_mover_percent,
                RootTimingContext root_context, TimePointProvider now = {},
                bool dynamic_move_overhead = false,
                std::chrono::steady_clock::time_point search_started = {},
                std::uint32_t observed_overhead_ms = 0);

    [[nodiscard]] std::optional<std::chrono::milliseconds> time_budget() const noexcept;
    [[nodiscard]] std::optional<std::uint64_t> node_limit() const noexcept;
    [[nodiscard]] bool should_stop(std::uint64_t nodes) const noexcept;
    void observe_iteration(const SearchIterationObservation& observation) noexcept;
    [[nodiscard]] bool should_stop_after_iteration() const noexcept;
    [[nodiscard]] bool should_start_next_iteration(
        std::chrono::milliseconds estimated_next_iteration) const noexcept;
    [[nodiscard]] TimeManagementStats diagnostics() const noexcept;

    // Re-arms the manager for a search that keeps running but changes limits
    // mid-flight (UCI ponderhit). The elapsed clock restarts at the moment of
    // the conversion so the new budget is fully available.
    void reconfigure(const SearchLimits& limits, Color side_to_move, std::uint8_t speed_percent,
                     std::uint32_t move_overhead_ms, std::uint32_t slow_mover_percent,
                     const RootTimingContext& root_context,
                     bool dynamic_move_overhead = false,
                     std::chrono::steady_clock::time_point search_started = {},
                     std::uint32_t observed_overhead_ms = 0);

private:
    [[nodiscard]] std::chrono::steady_clock::time_point now() const noexcept;
    [[nodiscard]] std::int64_t now_nanoseconds() const noexcept;
    [[nodiscard]] std::int64_t resolve_start_ns(
        std::chrono::steady_clock::time_point search_started) const noexcept;
    [[nodiscard]] static int initial_hardness(const RootTimingContext& context) noexcept;
    // A hard position may run past the soft budget only while the clock can
    // still pay for several more hard moves; near the end the soft budget wins.
    [[nodiscard]] bool hard_extension_affordable() const noexcept;
    [[nodiscard]] bool is_subsecond_sudden_death() const noexcept;
    [[nodiscard]] bool is_sudden_death_scramble() const noexcept;
    [[nodiscard]] std::chrono::milliseconds effective_soft_budget() const noexcept;
    [[nodiscard]] bool clock_early_stop_reached(
        std::chrono::milliseconds elapsed,
        std::chrono::milliseconds budget,
        std::chrono::milliseconds soft_target) const noexcept;
    void observe_iteration_timing(const SearchIterationObservation& observation) noexcept;
    [[nodiscard]] bool observe_score_trend(
        const SearchIterationObservation& observation, long long& delta) noexcept;
    void observe_best_move_effort(const SearchIterationObservation& observation) noexcept;
    void observe_position_hardness(
        const SearchIterationObservation& observation, bool score_swing,
        long long delta) noexcept;
    void apply_stability_and_effort_scaling(std::uint64_t& scale_permille) const noexcept;
    void apply_score_and_aspiration_scaling(std::uint64_t& scale_permille) const noexcept;
    void apply_conversion_and_savings_scaling(std::uint64_t& scale_permille) const noexcept;
    void update_optimum_budget() noexcept;
    void reset_observations() noexcept;
    void publish_controls(std::int64_t start_ns, std::int64_t next_budget_ms) noexcept;
    void configure_movetime_budget(std::uint8_t speed_percent, std::uint32_t move_overhead_ms,
                                   std::int64_t start_ns) noexcept;
    void configure_clock_budget(Color side_to_move, const ClockLimit& clock,
                                std::uint8_t speed_percent, std::uint32_t move_overhead_ms,
                                std::uint32_t slow_mover_percent,
                                std::uint32_t observed_overhead_ms, std::int64_t start_ns,
                                bool preserve_observations) noexcept;
    void initialize(Color side_to_move, std::uint8_t speed_percent, std::uint32_t move_overhead_ms,
                    std::uint32_t slow_mover_percent, bool dynamic_move_overhead,
                    std::uint32_t observed_overhead_ms, std::int64_t start_ns,
                    bool preserve_observations = false);

    SearchLimits limits_;
    RootTimingContext root_context_;
    TimePointProvider now_;
    TimeManagementStats timing_;
    std::optional<int> previous_score_;
    std::optional<int> average_score_;
    std::uint32_t stable_observations_ = 0;
    std::uint32_t best_move_stability_ = 0;
    std::uint32_t instability_permille_ = 0;
    std::uint32_t mate_stable_observations_ = 0;
    int last_mate_sign_ = 0;
    int last_observed_depth_ = 0;
    int score_drop_cp_ = 0;
    int score_gain_cp_ = 0;
    std::uint32_t best_move_effort_permille_ = 0;
    std::uint32_t branching_permille_ = 1500;
    std::chrono::milliseconds last_iteration_elapsed_{0};
    std::chrono::milliseconds remaining_clock_{0};
    std::chrono::milliseconds net_increment_clock_{0};
    bool has_effort_sample_ = false;
    bool last_aspiration_researched_ = false;
    bool hard_position_ = false;
    bool clock_mode_ = false;
    bool dynamic_move_overhead_ = false;
    bool emergency_pacing_ = false;
    bool ponderhit_converted_ = false;
    mutable std::atomic_bool hard_deadline_reached_ = false;

    // The stop checks run per node (SearchContext::interrupted) and from Lazy
    // SMP helper threads while the main thread may reconfigure the manager on a
    // ponderhit, so every value they read is a plain atomic. `limits_`,
    // `timing_`, and the pacing members above stay main-thread-only.
    std::atomic<std::uint64_t> node_limit_{0};
    std::atomic_bool has_node_limit_{false};
    // Budget in milliseconds; negative means "no deadline". Milliseconds keep
    // very large requests (movetime or clocks near the int64 limit) exactly
    // representable, which a nanosecond budget would overflow.
    std::atomic<std::int64_t> budget_ms_{-1};
    std::atomic<std::int64_t> started_ns_{0};
    std::atomic_bool unbounded_{false};
};

} // namespace koi
