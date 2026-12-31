#include "koi/time_manager.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <limits>

#include "koi/detail/search_constants.hpp"

namespace koi {
namespace {

constexpr std::chrono::milliseconds with_safety_margin(std::chrono::milliseconds duration) noexcept {
    if (duration <= std::chrono::milliseconds::zero()) {
        return std::chrono::milliseconds::zero();
    }

    const auto base_margin = std::clamp(
        duration / 20, std::chrono::milliseconds{1}, std::chrono::milliseconds{50});
    // Longer explicit requests (such as 1000 ms GUI moves) reserve up to an
    // extra 50 ms for thread-pool teardown, validation, and pipe round-trip
    // jitter without altering short <= 500 ms allocations.
    const auto extra_teardown_margin = duration > std::chrono::milliseconds{500}
        ? std::min(std::chrono::milliseconds{50},
                   (duration - std::chrono::milliseconds{500}) / 10)
        : std::chrono::milliseconds::zero();
    const auto margin = base_margin + extra_teardown_margin;
    return duration > margin ? duration - margin : std::chrono::milliseconds{1};
}

constexpr std::chrono::milliseconds scale_duration(std::chrono::milliseconds duration,
                                                   std::uint32_t percent,
                                                   std::uint32_t denominator = 100) noexcept {
    if (duration <= std::chrono::milliseconds::zero()) {
        return duration;
    }

    const std::uint64_t scale = std::max<std::uint32_t>(1, percent);
    using Rep = std::chrono::milliseconds::rep;
    const std::uint64_t count = static_cast<std::uint64_t>(duration.count());
    const std::uint64_t quotient = count / denominator;
    const std::uint64_t remainder = count % denominator;
    const std::uint64_t maximum = static_cast<std::uint64_t>(std::numeric_limits<Rep>::max());
    if (quotient > maximum / scale) {
        return std::chrono::milliseconds{std::numeric_limits<Rep>::max()};
    }
    const std::uint64_t whole = quotient * scale;
    const std::uint64_t fractional = (remainder * scale) / denominator;
    const std::uint64_t scaled = whole > maximum - fractional ? maximum : whole + fractional;
    return std::chrono::milliseconds{static_cast<Rep>(scaled)};
}

constexpr std::chrono::milliseconds scale_fraction(std::chrono::milliseconds duration,
                                                   std::uint64_t numerator,
                                                   std::uint64_t denominator) noexcept {
    if (duration <= std::chrono::milliseconds::zero() || numerator == 0) {
        return std::chrono::milliseconds::zero();
    }
    using Rep = std::chrono::milliseconds::rep;
    const std::uint64_t count = static_cast<std::uint64_t>(duration.count());
    const std::uint64_t maximum = static_cast<std::uint64_t>(std::numeric_limits<Rep>::max());
    if (count > maximum / numerator) {
        return std::chrono::milliseconds{std::numeric_limits<Rep>::max()};
    }
    return std::chrono::milliseconds{static_cast<Rep>((count * numerator) / denominator)};
}

constexpr std::chrono::milliseconds three_quarters(std::chrono::milliseconds duration) noexcept {
    return scale_fraction(duration, 3, 4);
}

constexpr std::chrono::milliseconds saturating_add(std::chrono::milliseconds left,
                                                   std::chrono::milliseconds right) noexcept {
    using Rep = std::chrono::milliseconds::rep;
    const Rep left_count = left.count();
    const Rep right_count = right.count();
    const Rep maximum = std::numeric_limits<Rep>::max();
    const Rep minimum = std::numeric_limits<Rep>::lowest();

    if (right_count > 0 && left_count > maximum - right_count) {
        return std::chrono::milliseconds{maximum};
    }
    if (right_count < 0 && left_count < minimum - right_count) {
        return std::chrono::milliseconds{minimum};
    }
    return std::chrono::milliseconds{left_count + right_count};
}

constexpr std::chrono::milliseconds nonnegative_difference(std::chrono::milliseconds left,
                                                           std::chrono::milliseconds right) noexcept {
    return left > right ? left - right : std::chrono::milliseconds::zero();
}

constexpr std::chrono::milliseconds kSingleMoveOptimumCap{150};
constexpr std::chrono::milliseconds kConfirmedMateOptimumCap{250};

enum class PacingRegime : std::uint8_t {
    normal,
    scramble,
    emergency,
};

[[nodiscard]] constexpr PacingRegime classify_regime(
    const bool emergency_pacing, const bool sudden_death_scramble) noexcept {
    if (emergency_pacing) {
        return PacingRegime::emergency;
    }
    return sudden_death_scramble ? PacingRegime::scramble : PacingRegime::normal;
}

template <typename T>
[[nodiscard]] constexpr T pick_by_regime(
    const PacingRegime regime, const T emergency_val,
    const T scramble_val, const T normal_val) noexcept {
    switch (regime) {
        case PacingRegime::emergency: return emergency_val;
        case PacingRegime::scramble: return scramble_val;
        case PacingRegime::normal: return normal_val;
    }
    return normal_val;
}

constexpr void scale_permille_by(std::uint64_t& scale_permille,
                                 const std::uint64_t factor_permille) noexcept {
    scale_permille = (scale_permille * factor_permille) / 1000ULL;
}

[[nodiscard]] constexpr std::chrono::milliseconds single_move_optimum_budget(
    const std::chrono::milliseconds soft_budget) noexcept {
    return std::min(
        soft_budget,
        std::clamp(soft_budget / 8, std::chrono::milliseconds{2}, kSingleMoveOptimumCap));
}

[[nodiscard]] constexpr std::chrono::milliseconds predicted_next_iteration(
    const std::chrono::milliseconds last_iteration_elapsed,
    const std::uint32_t branching_permille) noexcept {
    return scale_fraction(last_iteration_elapsed, branching_permille, 1000);
}

[[nodiscard]] constexpr std::chrono::milliseconds compute_effective_overhead(
    const std::chrono::milliseconds remaining,
    const std::uint32_t move_overhead_ms,
    const std::uint32_t observed_overhead_ms,
    const bool dynamic_move_overhead) noexcept {
    std::uint32_t effective_overhead_ms =
        std::max(move_overhead_ms, observed_overhead_ms);
    if (dynamic_move_overhead) {
        // Scale proportionally on bullet clocks (2% of the remaining clock,
        // 10..100 ms), while never undercutting observed GUI/network latency
        // or an explicit Move Overhead configured above the 30 ms default.
        const std::int64_t derived =
            std::clamp<std::int64_t>(remaining.count() / 50, 10, 100);
        const std::uint32_t floor_ms = std::max<std::uint32_t>(
            observed_overhead_ms, move_overhead_ms > 30U ? move_overhead_ms : 0U);
        effective_overhead_ms =
            std::max(static_cast<std::uint32_t>(derived), floor_ms);
    }
    return std::chrono::milliseconds{
        static_cast<std::chrono::milliseconds::rep>(std::min<std::uint64_t>(
            effective_overhead_ms,
            static_cast<std::uint64_t>(
                std::numeric_limits<std::chrono::milliseconds::rep>::max())))};
}

[[nodiscard]] constexpr std::chrono::milliseconds compute_clock_reserve(
    const std::chrono::milliseconds remaining,
    const std::chrono::milliseconds overhead) noexcept {
    // Always protect at least two effective move overheads (unbounded by the
    // 750 ms proportional reserve cap) so high-latency network links keep a
    // real buffer before flagging.
    const auto two_overheads = saturating_add(overhead, overhead);
    const auto proportional_reserve = std::clamp(
        scale_duration(remaining, 3), std::chrono::milliseconds{50},
        std::chrono::milliseconds{750});
    return std::min(remaining, std::max(proportional_reserve, two_overheads));
}

// Smoothly discounts a per-move clock slice when unavoidable per-move overhead
// exceeds the increment (`net_overhead = max(0, overhead - inc)`). Every future
// move consumes `think + net_overhead` ms of real clock: local links (<= 100 ms)
// use `slice^2 / (slice + lag)`, while high-latency WAN sudden-death links
// (> 100 ms) smoothly weight excess lag (`lag + 4 * (lag - 100)`) so long
// 1+0 games preserve enough RTT runway across 115+ moves instead of flagging.
[[nodiscard]] constexpr std::chrono::milliseconds discount_slice_for_net_overhead(
    const std::chrono::milliseconds total_slice,
    const std::chrono::milliseconds net_overhead) noexcept {
    if (total_slice <= std::chrono::milliseconds::zero() ||
        net_overhead <= std::chrono::milliseconds::zero()) {
        return total_slice;
    }
    const std::uint64_t slice = static_cast<std::uint64_t>(total_slice.count());
    const std::uint64_t raw_lag = static_cast<std::uint64_t>(net_overhead.count());
    constexpr std::uint64_t kWanLagKneeMs = 100ULL;
    constexpr std::uint64_t kMaxLagForWeight =
        std::numeric_limits<std::uint64_t>::max() / 5ULL;
    const std::uint64_t lag = raw_lag <= kWanLagKneeMs
        ? raw_lag
        : (raw_lag >= kMaxLagForWeight
               ? std::numeric_limits<std::uint64_t>::max()
               : raw_lag + 4ULL * (raw_lag - kWanLagKneeMs));
    std::uint64_t num = slice;
    std::uint64_t den = lag;
    while (num > (1ULL << 31) || den > (1ULL << 31)) {
        num >>= 1U;
        den >>= 1U;
    }
    const std::uint64_t sum = num + den;
    if (sum == 0ULL) {
        return total_slice;
    }
    const std::uint64_t discounted = (num == slice && den == lag)
        ? (slice * slice) / sum
        : slice - ((slice / sum) * den + ((slice % sum) * den) / sum);
    return std::chrono::milliseconds{
        static_cast<std::chrono::milliseconds::rep>(discounted)};
}

[[nodiscard]] constexpr std::chrono::milliseconds compute_discounted_base_allocation(
    const std::chrono::milliseconds usable,
    const std::uint32_t horizon,
    const std::chrono::milliseconds net_overhead) noexcept {
    if (usable <= std::chrono::milliseconds::zero()) {
        return std::chrono::milliseconds::zero();
    }
    const auto raw_slice = usable / std::max<std::uint32_t>(1U, horizon);
    const auto discounted = discount_slice_for_net_overhead(raw_slice, net_overhead);
    // Keep a tiny monotonic tactical floor (up to 3 ms, <= 0.29% of usable clock)
    // whenever healthy usable time remains above the `2 * overhead` reserve, so
    // a transient WAN latency spike does not crush search time to 1 ms while
    // over a second of usable clock remains.
    const auto tactical_floor = std::min({
        raw_slice,
        usable / 350,
        std::chrono::milliseconds{3}});
    return std::max(discounted, tactical_floor);
}

static_assert([]() constexpr -> bool {
    using ms = std::chrono::milliseconds;
    using Rep = ms::rep;
    constexpr Rep kMaxRep = std::numeric_limits<Rep>::max();
    return with_safety_margin(ms{0}) == ms{0} &&
        with_safety_margin(ms{200}) == ms{190} &&
        with_safety_margin(ms{500}) == ms{475} &&
        with_safety_margin(ms{1000}) == ms{900} &&
        saturating_add(ms{kMaxRep}, ms{10}) == ms{kMaxRep} &&
        scale_duration(ms{kMaxRep}, 200) == ms{kMaxRep} &&
        compute_effective_overhead(ms{1000}, 30, 0, true) == ms{20} &&
        compute_effective_overhead(ms{1000}, 30, 75, true) == ms{75} &&
        compute_effective_overhead(ms{1000}, 120, 0, true) == ms{120} &&
        compute_clock_reserve(ms{10'000}, ms{500}) == ms{1000} &&
        compute_clock_reserve(ms{300}, ms{500}) == ms{300} &&
        discount_slice_for_net_overhead(ms{1000}, ms{0}) == ms{1000} &&
        discount_slice_for_net_overhead(ms{300}, ms{100}) == ms{225} &&
        discount_slice_for_net_overhead(ms{300}, ms{300}) == ms{64} &&
        discount_slice_for_net_overhead(ms{50}, ms{300}) == ms{2} &&
        discount_slice_for_net_overhead(ms{kMaxRep}, ms{300}) <= ms{kMaxRep};
}());

constexpr std::uint32_t continuous_horizon(const bool has_increment, const int game_phase,
                                             const std::uint16_t fullmove) noexcept {
    if (game_phase < 0 || fullmove == 0) {
        return has_increment ? 28U : 50U;
    }
    const int phase = std::clamp(game_phase, 0, 24);
    if (has_increment) {
        const std::uint32_t mid_horizon = static_cast<std::uint32_t>(
            28 + ((12 - std::min(phase, 12)) * 5 + 6) / 12);
        const std::uint32_t end_horizon = phase <= 6 ? 34U : 32U;
        if (fullmove <= 8) {
            return 36U;
        }
        if (fullmove < 14) {
            return 36U - ((36U - mid_horizon) * (fullmove - 8U) + 3U) / 6U;
        }
        if (fullmove <= 30) {
            return mid_horizon;
        }
        if (fullmove < 42) {
            const std::uint32_t delta = end_horizon >= mid_horizon
                ? end_horizon - mid_horizon : 0U;
            return mid_horizon + (delta * (fullmove - 30U) + 6U) / 12U;
        }
        return end_horizon;
    }

    const std::uint32_t mid_horizon = static_cast<std::uint32_t>(
        46 + ((12 - std::clamp(phase, 6, 12)) * 4 + 3) / 6);
    const std::uint32_t end_horizon = phase <= 6 ? 42U : 48U;
    if (fullmove <= 8) {
        return 56U;
    }
    if (fullmove < 14) {
        return 56U - ((56U - mid_horizon) * (fullmove - 8U) + 3U) / 6U;
    }
    if (fullmove <= 32) {
        return mid_horizon;
    }
    if (fullmove < 44) {
        if (end_horizon >= mid_horizon) {
            return mid_horizon + ((end_horizon - mid_horizon) * (fullmove - 32U) + 6U) / 12U;
        }
        return mid_horizon - ((mid_horizon - end_horizon) * (fullmove - 32U) + 6U) / 12U;
    }
    return end_horizon;
}

[[nodiscard]] std::uint32_t compute_clock_horizon(
    const SearchLimits& limits, const Color side_to_move,
    const ClockLimit& clock, const RootTimingContext& root_context,
    const std::chrono::milliseconds remaining,
    const std::chrono::milliseconds usable,
    const std::chrono::milliseconds net_overhead) noexcept {
    if (limits.moves_to_go.has_value()) {
        return std::max<std::uint32_t>(1, *limits.moves_to_go);
    }
    // Only treat the control as incremental when the increment at least covers
    // per-move overhead; when `overhead > increment` (`net_overhead > 0`), the
    // clock bleeds on every move even at 0 ms think time, so it is effectively
    // sudden death and must use the sudden-death horizon and low-clock ramp.
    const bool has_increment =
        clock.increment > std::chrono::milliseconds::zero() &&
        net_overhead <= std::chrono::milliseconds::zero();
    std::uint32_t default_horizon = continuous_horizon(
        has_increment, root_context.game_phase, root_context.fullmove_number);
    const auto ramp_clock = std::min(
        remaining, saturating_add(usable, std::chrono::milliseconds{750}));
    if (!has_increment && ramp_clock < std::chrono::milliseconds{15'000}) {
        // Sudden-death low-clock ramp (<= 15 s): smoothly stretch the horizon
        // up to +12% by 3 s and hold the full stretch below 3 s so emergency
        // pacing never snaps back to a shorter horizon right before flagging.
        const auto clamped_ramp = std::max(ramp_clock, std::chrono::milliseconds{3'000});
        const std::uint64_t deficit_ms =
            static_cast<std::uint64_t>(15'000 - clamped_ramp.count());
        const std::uint64_t stretch_permille =
            1000ULL + (deficit_ms * 120ULL) / 12'000ULL;
        default_horizon = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(default_horizon) * stretch_permille + 500ULL) /
            1000ULL);
    }

    const std::optional<ClockLimit>& opponent_clock = side_to_move == Color::white ?
        limits.black_clock : limits.white_clock;
    if (opponent_clock.has_value()) {
        const auto opp_remaining = std::max(
            opponent_clock->remaining, std::chrono::milliseconds::zero());
        if (!has_increment &&
            opp_remaining > std::chrono::milliseconds::zero() &&
            opp_remaining <= std::chrono::milliseconds{5'000} &&
            remaining >= std::chrono::milliseconds{15'000} &&
            remaining >= scale_fraction(opp_remaining, 3, 1)) {
            default_horizon = (default_horizon * 120U + 50U) / 100U;
        } else if (opp_remaining >= std::chrono::milliseconds{10'000} &&
                   clock.increment <= std::chrono::milliseconds{2'000} &&
                   !has_increment && remaining < opp_remaining / 3) {
            default_horizon = (default_horizon * 135U + 50U) / 100U;
        } else if (remaining < opp_remaining / 2 &&
                   opp_remaining >= std::chrono::milliseconds{10'000} &&
                   clock.increment <= std::chrono::milliseconds{2'000}) {
            default_horizon = (default_horizon * 120U + 50U) / 100U;
        } else if (!has_increment &&
                   opp_remaining >= std::chrono::milliseconds{10'000} &&
                   scale_fraction(remaining, 3, 1) < scale_fraction(opp_remaining, 2, 1)) {
            default_horizon = (default_horizon * 110U + 50U) / 100U;
        } else if (opp_remaining > std::chrono::milliseconds::zero() &&
                   remaining > saturating_add(opp_remaining, opp_remaining) &&
                   remaining >= std::chrono::milliseconds{30'000} &&
                   (net_overhead <= std::chrono::milliseconds::zero() ||
                    remaining > scale_fraction(net_overhead, 30, 1))) {
            const std::uint32_t floor_h = has_increment ? 22U : 38U;
            default_horizon = std::max(
                floor_h, (default_horizon * 92U + 50U) / 100U);
        }
    }
    return std::max<std::uint32_t>(1, default_horizon);
}

struct IncrementCredit {
    std::chrono::milliseconds net_increment{0};
    std::chrono::milliseconds credit{0};
};

[[nodiscard]] IncrementCredit compute_increment_credit(
    const ClockLimit& clock, const std::chrono::milliseconds overhead,
    const std::chrono::milliseconds remaining,
    const std::chrono::milliseconds usable,
    const bool has_moves_to_go) noexcept {
    // The increment credit only spends net post-overhead increment when low on
    // time (<= 15 increments remaining) or on high-latency links, and is
    // capped at a quarter of usable time to prevent bleeding past zero.
    const bool has_increment = clock.increment > std::chrono::milliseconds::zero();
    const auto net_increment = nonnegative_difference(clock.increment, overhead);
    const auto low_inc_threshold = scale_fraction(clock.increment, 15, 1);
    const bool use_net_increment_credit = has_increment &&
        (overhead > std::chrono::milliseconds{100} ||
         (!has_moves_to_go && remaining <= low_inc_threshold));
    const auto raw_inc_credit = use_net_increment_credit
        ? three_quarters(net_increment)
        : three_quarters(clock.increment);
    return IncrementCredit{
        net_increment,
        std::min(raw_inc_credit, scale_fraction(usable, 1, 4))};
}

void apply_emergency_budget_cap(
    const SearchLimits& limits, TimeManagementStats& timing,
    const std::chrono::milliseconds remaining,
    const std::chrono::milliseconds net_overhead,
    const std::chrono::milliseconds increment_credit,
    const bool hard_position) noexcept {
    // Never shorten the planned horizon under emergency pacing: halving it
    // doubled per-move spend right when sudden-death clocks dropped below 3 s.
    const std::uint32_t emergency_horizon = limits.moves_to_go.has_value()
        ? std::max<std::uint32_t>(2U, timing.horizon)
        : timing.horizon;
    const auto emergency_base = compute_discounted_base_allocation(
        timing.usable, emergency_horizon, net_overhead);
    const auto emergency_soft = std::min(
        timing.usable, saturating_add(emergency_base, increment_credit));
    const bool critical_rtt_runway =
        net_overhead > std::chrono::milliseconds::zero() &&
        remaining <= scale_fraction(net_overhead, 10, 1);
    const auto emergency_extension = critical_rtt_runway
        ? (hard_position ? emergency_base : emergency_base / 2)
        : (hard_position
               ? std::max(std::chrono::milliseconds{5}, emergency_base)
               : std::max(std::chrono::milliseconds{2}, emergency_base));
    const auto emergency_hard = std::min(
        timing.usable, saturating_add(emergency_soft, emergency_extension));
    timing.soft_budget = std::min(timing.soft_budget, emergency_soft);
    timing.hard_budget = std::min(timing.hard_budget, emergency_hard);
    timing.hard_budget = std::max(timing.hard_budget, timing.soft_budget);
}

void apply_flag_proof_ceiling(
    const SearchLimits& limits, const std::chrono::milliseconds remaining,
    const std::chrono::milliseconds overhead,
    TimeManagementStats& timing) noexcept {
    // Applied last so no upstream heuristic can spend the whole usable clock:
    // a single move may only ever spend its maximum fraction ceiling and must
    // leave a teardown safety margin. Because `timing.reserve` already deducts
    // at least `2 * overhead` from `remaining`, cap the extra overhead margin
    // deducted from `timing.usable` at 150 ms so high-latency WAN clocks do not
    // double-subtract `4 * overhead` and collapse to 1 ms with > 2 s remaining.
    const auto extra_overhead_safety = std::min(
        std::chrono::milliseconds{150},
        saturating_add(overhead, saturating_add(overhead, std::chrono::milliseconds{15})));
    const auto hard_safety = std::max(
        extra_overhead_safety,
        std::min(std::chrono::milliseconds{50}, remaining / 20));
    const auto usable_ceiling = nonnegative_difference(timing.usable, hard_safety);
    const std::uint64_t max_fraction_den =
        (limits.moves_to_go.has_value() && *limits.moves_to_go <= 3U)
            ? (*limits.moves_to_go == 1U ? 4ULL : (*limits.moves_to_go == 2U ? 2ULL : 3ULL))
            : 4ULL;
    const std::uint64_t max_fraction_num =
        (limits.moves_to_go.has_value() && *limits.moves_to_go == 1U) ? 3ULL : 1ULL;
    const auto fraction_ceiling = std::max(
        std::chrono::milliseconds{5},
        scale_fraction(timing.usable, max_fraction_num, max_fraction_den));
    const auto capped_hard = std::min({timing.hard_budget, fraction_ceiling, usable_ceiling});
    // A one-millisecond floor keeps the deadline comparable and still fires on
    // the first stop check rather than never.
    timing.hard_budget = std::max(std::chrono::milliseconds{1}, capped_hard);
    timing.soft_budget = std::min(timing.soft_budget, timing.hard_budget);
}

} // namespace

TimeManager::TimeManager(SearchLimits limits, Color side_to_move,
                         std::uint32_t move_overhead_ms, std::uint32_t slow_mover_percent,
                         bool dynamic_move_overhead)
    : TimeManager(std::move(limits), side_to_move, move_overhead_ms,
                  slow_mover_percent, {}, {}, dynamic_move_overhead) {}

TimeManager::TimeManager(SearchLimits limits, Color side_to_move,
                         std::uint32_t move_overhead_ms, std::uint32_t slow_mover_percent,
                         RootTimingContext root_context,
                         TimePointProvider now, bool dynamic_move_overhead,
                         std::chrono::steady_clock::time_point search_started,
                         std::uint32_t observed_overhead_ms)
    : limits_(std::move(limits)), root_context_(root_context), now_(std::move(now)) {
    initialize(side_to_move, move_overhead_ms, slow_mover_percent,
               dynamic_move_overhead, observed_overhead_ms, resolve_start_ns(search_started));
}

void TimeManager::reconfigure(const SearchLimits& limits, Color side_to_move,
                              std::uint32_t move_overhead_ms,
                              std::uint32_t slow_mover_percent,
                              const RootTimingContext& root_context,
                              bool dynamic_move_overhead,
                              std::chrono::steady_clock::time_point search_started,
                              std::uint32_t observed_overhead_ms) {
    const bool preserve_ponder_observations =
        limits_.ponder && !limits.ponder && !limits.infinite;
    limits_ = limits;
    root_context_ = root_context;
    initialize(side_to_move, move_overhead_ms, slow_mover_percent,
               dynamic_move_overhead, observed_overhead_ms, resolve_start_ns(search_started),
               preserve_ponder_observations);
}

std::int64_t TimeManager::resolve_start_ns(
    const std::chrono::steady_clock::time_point search_started) const noexcept {
    std::int64_t start_ns = now_nanoseconds();
    if (!now_ && search_started != std::chrono::steady_clock::time_point{}) {
        const std::int64_t supplied_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                search_started.time_since_epoch())
                .count();
        start_ns = std::min(start_ns, supplied_ns);
    }
    return start_ns;
}

void TimeManager::reset_observations() noexcept {
    previous_score_.reset();
    average_score_.reset();
    stable_observations_ = 0;
    best_move_stability_ = 0;
    instability_permille_ = 0;
    mate_stable_observations_ = 0;
    last_mate_sign_ = 0;
    last_observed_depth_ = 0;
    score_drop_cp_ = 0;
    score_gain_cp_ = 0;
    best_move_effort_permille_ = 0;
    branching_permille_ = 1500;
    last_iteration_elapsed_ = std::chrono::milliseconds::zero();
    has_effort_sample_ = false;
    last_aspiration_researched_ = false;
    hard_position_ = false;
}

void TimeManager::publish_controls(const std::int64_t start_ns,
                                   const std::int64_t next_budget_ms) noexcept {
    // Publish computed limits in release order before flipping unbounded_
    // off so concurrent SMP helper checks never see a transient -1 budget
    // or stale start timestamp during ponderhit reconfiguration.
    if (!limits_.nodes.has_value()) {
        has_node_limit_.store(false, std::memory_order_release);
    }
    node_limit_.store(limits_.nodes.value_or(0), std::memory_order_relaxed);
    has_node_limit_.store(limits_.nodes.has_value(), std::memory_order_release);
    hard_deadline_reached_.store(false, std::memory_order_relaxed);
    started_ns_.store(start_ns, std::memory_order_relaxed);
    budget_ms_.store(next_budget_ms, std::memory_order_release);
    unbounded_.store(limits_.infinite || limits_.ponder, std::memory_order_release);
}

void TimeManager::configure_movetime_budget(const std::uint32_t move_overhead_ms,
                                            const std::int64_t start_ns) noexcept {
    // Slow Mover tunes how much of a game clock the engine spends per move;
    // an explicit movetime is a direct request from the GUI, so the final
    // budget never exceeds the request. Move Overhead exists to keep a late
    // move from flagging a game clock; a movetime search has no clock to
    // protect, so subtracting it only wastes the requested analysis time.
    // Keep the safety margin (it covers teardown/transmission), not the GUI
    // overhead.
    const auto movetime_budget = std::min(*limits_.movetime, with_safety_margin(*limits_.movetime));
    timing_.usable = movetime_budget;
    timing_.soft_budget = movetime_budget;
    timing_.optimum_budget = movetime_budget;
    timing_.hard_budget = movetime_budget;
    timing_.overhead = std::chrono::milliseconds{
        static_cast<std::chrono::milliseconds::rep>(move_overhead_ms)};
    publish_controls(start_ns, movetime_budget.count());
}

void TimeManager::configure_clock_budget(const Color side_to_move, const ClockLimit& clock,
                                         const std::uint32_t move_overhead_ms,
                                         const std::uint32_t slow_mover_percent,
                                         const std::uint32_t observed_overhead_ms,
                                         const std::int64_t start_ns,
                                         const bool preserve_observations) noexcept {
    clock_mode_ = true;
    const auto remaining = std::max(clock.remaining, std::chrono::milliseconds::zero());
    remaining_clock_ = remaining;
    const auto overhead = compute_effective_overhead(
        remaining, move_overhead_ms, observed_overhead_ms, dynamic_move_overhead_);
    const auto net_overhead = nonnegative_difference(overhead, clock.increment);
    net_overhead_clock_ = net_overhead;
    timing_.overhead = overhead;
    timing_.reserve = compute_clock_reserve(remaining, overhead);
    timing_.usable = nonnegative_difference(remaining, timing_.reserve);
    emergency_pacing_ = remaining <= std::chrono::milliseconds{3000} ||
        timing_.usable <= std::chrono::milliseconds{2000};
    timing_.emergency_pacing = emergency_pacing_;
    timing_.horizon = compute_clock_horizon(
        limits_, side_to_move, clock, root_context_, remaining, timing_.usable,
        net_overhead);

    const auto base_allocation = compute_discounted_base_allocation(
        timing_.usable, timing_.horizon, net_overhead);
    const IncrementCredit inc = compute_increment_credit(
        clock, overhead, remaining, timing_.usable, limits_.moves_to_go.has_value());
    net_increment_clock_ = inc.net_increment;
    const auto raw_soft = saturating_add(base_allocation, inc.credit);
    // Keep the hard budget capped at two base units even under emergency pacing
    // so crossing below 3 s never expands per-move spend.
    const auto raw_hard = saturating_add(
        scale_fraction(base_allocation, 2, 1),
        scale_fraction(inc.credit, 3, 2));
    const auto scale_budget = [slow_mover_percent, this](
                                  std::chrono::milliseconds duration) {
        return std::min(timing_.usable, scale_duration(duration, slow_mover_percent));
    };
    timing_.soft_budget = scale_budget(std::min(raw_soft, timing_.usable));
    timing_.hard_budget = scale_budget(std::min(raw_hard, timing_.usable));
    timing_.soft_budget = std::min(timing_.soft_budget, timing_.hard_budget);

    if (emergency_pacing_) {
        apply_emergency_budget_cap(
            limits_, timing_, remaining, net_overhead, inc.credit, hard_position_);
    }
    apply_flag_proof_ceiling(limits_, remaining, overhead, timing_);
    if (timing_.usable > std::chrono::milliseconds::zero() &&
        timing_.soft_budget <= std::chrono::milliseconds::zero()) {
        timing_.soft_budget = std::min(std::chrono::milliseconds{1}, timing_.hard_budget);
    }
    timing_.optimum_budget = root_context_.legal_move_count == 1
        ? single_move_optimum_budget(timing_.soft_budget)
        : timing_.soft_budget;
    if (preserve_observations && last_observed_depth_ > 0) {
        update_optimum_budget();
    }
    publish_controls(start_ns, timing_.hard_budget.count());
}

void TimeManager::initialize(Color side_to_move,
                             std::uint32_t move_overhead_ms, std::uint32_t slow_mover_percent,
                             bool dynamic_move_overhead,
                             std::uint32_t observed_overhead_ms, std::int64_t start_ns,
                             const bool preserve_observations) {
    dynamic_move_overhead_ = dynamic_move_overhead;
    timing_ = TimeManagementStats{};
    ponderhit_converted_ = preserve_observations && last_observed_depth_ > 0;
    if (!preserve_observations) {
        reset_observations();
    }
    remaining_clock_ = std::chrono::milliseconds::zero();
    net_increment_clock_ = std::chrono::milliseconds::zero();
    net_overhead_clock_ = std::chrono::milliseconds::zero();
    clock_mode_ = false;
    emergency_pacing_ = false;

    timing_.initial_hardness = initial_hardness(root_context_);
    timing_.observed_hardness = timing_.initial_hardness;
    if (!preserve_observations || last_observed_depth_ == 0) {
        hard_position_ = timing_.initial_hardness >= 35;
    } else if (hard_position_) {
        timing_.observed_hardness = std::max(timing_.observed_hardness, 100);
    }
    timing_.extended_for_hard_position = hard_position_;
    timing_.horizon = std::max<std::uint32_t>(1, limits_.moves_to_go.value_or(20));

    // Explicit depth and node limits are strict upper bounds, but they must not
    // disable the clock guard: a GUI may send `go depth N wtime ...` (or mix a
    // node budget with clocks) and still expect the engine to answer inside the
    // remaining clock. Only an unbounded search has no deadline. A bare
    // `go depth N` / `go nodes N` remains untimed because it carries neither a
    // movetime nor a clock and returns at the clock check below.
    if (limits_.infinite || limits_.ponder) {
        publish_controls(start_ns, -1);
        return;
    }
    if (limits_.movetime.has_value()) {
        configure_movetime_budget(move_overhead_ms, start_ns);
        return;
    }

    const std::optional<ClockLimit>& clock = side_to_move == Color::white ?
        limits_.white_clock : limits_.black_clock;
    if (!clock.has_value()) {
        publish_controls(start_ns, -1);
        return;
    }
    configure_clock_budget(side_to_move, *clock, move_overhead_ms,
                           slow_mover_percent, observed_overhead_ms, start_ns,
                           preserve_observations);
}

std::chrono::steady_clock::time_point TimeManager::now() const noexcept {
    if (!now_) {
        return std::chrono::steady_clock::now();
    }
    try {
        return now_();
    } catch (...) {
        return std::chrono::steady_clock::now();
    }
}

std::int64_t TimeManager::now_nanoseconds() const noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(now().time_since_epoch()).count();
}

int TimeManager::initial_hardness(const RootTimingContext& context) noexcept {
    if (context.legal_move_count == 1) {
        return 0;
    }
    int hardness = 0;
    // A cold TT means "new position", not "hard position".  The old weights
    // summed to 80 for a plain root TT miss, which latched every normal move
    // into the hard class and made the soft budget unreachable.
    if (!context.table_available || !context.tt_hit) {
        hardness += 5;
    }
    if (!context.tt_exact) {
        hardness += 5;
    }
    if (context.tt_depth < 6) {
        hardness += 5;
    }
    if (context.tt_generation_age > 2) {
        hardness += 5;
    }
    if (!context.tt_has_best_move) {
        hardness += 5;
    }
    if (context.in_check) {
        hardness += 15;
    }
    if (context.forcing_move_count > 0 &&
        context.forcing_move_count * 2 >= context.legal_move_count) {
        hardness += 10;
    }
    if (context.legal_move_count >= 30) {
        hardness += 5;
    }
    if (context.tt_hit && context.tt_exact && context.tt_depth >= 8 &&
        context.tt_generation_age <= 1) {
        hardness -= 25;
    }
    return std::clamp(hardness, 0, 100);
}

std::optional<std::chrono::milliseconds> TimeManager::time_budget() const noexcept {
    const std::int64_t budget_ms = budget_ms_.load(std::memory_order_relaxed);
    if (budget_ms < 0) {
        return std::nullopt;
    }
    return std::chrono::milliseconds{budget_ms};
}

std::optional<std::uint64_t> TimeManager::node_limit() const noexcept {
    if (!has_node_limit_.load(std::memory_order_relaxed)) {
        return std::nullopt;
    }
    return node_limit_.load(std::memory_order_relaxed);
}

bool TimeManager::should_stop(std::uint64_t nodes) const noexcept {
    if (has_node_limit_.load(std::memory_order_acquire) &&
        nodes >= node_limit_.load(std::memory_order_relaxed)) {
        return true;
    }
    if (unbounded_.load(std::memory_order_acquire)) {
        return false;
    }
    const std::int64_t budget_ms = budget_ms_.load(std::memory_order_acquire);
    if (budget_ms < 0) {
        return false;
    }
    const std::int64_t elapsed_ms =
        (now_nanoseconds() - started_ns_.load(std::memory_order_relaxed)) / 1'000'000;
    if (elapsed_ms >= budget_ms) {
        hard_deadline_reached_.store(true, std::memory_order_relaxed);
        return true;
    }
    return false;
}

void TimeManager::observe_iteration_timing(
    const SearchIterationObservation& observation) noexcept {
    const PacingRegime regime = classify_regime(emergency_pacing_, is_sudden_death_scramble());

    if (observation.iteration_elapsed > std::chrono::milliseconds::zero()) {
        const auto min_branch_ms = pick_by_regime(
            regime, std::chrono::milliseconds{4}, std::chrono::milliseconds{6},
            std::chrono::milliseconds{10});
        const int min_branch_depth = pick_by_regime(regime, 4, 4, 5);
        if (observation.depth >= min_branch_depth &&
            last_iteration_elapsed_ >= min_branch_ms &&
            observation.iteration_elapsed >= min_branch_ms) {
            const std::uint64_t prev_ms =
                static_cast<std::uint64_t>(last_iteration_elapsed_.count());
            const std::uint64_t curr_ms =
                static_cast<std::uint64_t>(observation.iteration_elapsed.count());
            const std::uint32_t sample = static_cast<std::uint32_t>(
                std::clamp<std::uint64_t>((curr_ms * 1000ULL) / prev_ms, 1300ULL, 3200ULL));
            branching_permille_ = (branching_permille_ + sample * 2U) / 3U;
        }
        last_iteration_elapsed_ = observation.iteration_elapsed;
    }

    if (observation.depth >= 4) {
        instability_permille_ /= 2U;
        if (observation.best_move_changed) {
            instability_permille_ = std::min<std::uint32_t>(4000U, instability_permille_ + 1000U);
        }
    }

    if (std::abs(observation.score_cp) >= detail::kMateThreshold) {
        const int sign = observation.score_cp > 0 ? 1 : -1;
        if (sign == last_mate_sign_ && !observation.best_move_changed) {
            mate_stable_observations_ = std::min<std::uint32_t>(8U, mate_stable_observations_ + 1U);
        } else {
            last_mate_sign_ = sign;
            mate_stable_observations_ = 1U;
        }
    } else {
        last_mate_sign_ = 0;
        mate_stable_observations_ = 0U;
    }
}

bool TimeManager::observe_score_trend(
    const SearchIterationObservation& observation, long long& delta) noexcept {
    bool score_swing = false;
    delta = 0;
    if (previous_score_.has_value()) {
        delta = static_cast<long long>(observation.score_cp) -
            static_cast<long long>(*previous_score_);
        score_swing = std::llabs(delta) >= 75;
    }

    best_move_stability_ = observation.best_move_changed
        ? 0U
        : std::min<std::uint32_t>(8U, best_move_stability_ + 1U);

    const long long drop_from_prev_move =
        (observation.depth >= 4 && root_context_.previous_search_score.has_value())
            ? std::max<long long>(
                  0, static_cast<long long>(*root_context_.previous_search_score) -
                         static_cast<long long>(observation.score_cp)) / 2
            : 0;

    if (!average_score_.has_value()) {
        average_score_ = observation.score_cp;
        score_drop_cp_ = static_cast<int>(std::clamp<long long>(drop_from_prev_move, 0, 400));
        score_gain_cp_ = 0;
    } else {
        const long long drop_from_prev = previous_score_.has_value() ?
            std::max<long long>(0, static_cast<long long>(*previous_score_) -
                                    static_cast<long long>(observation.score_cp)) : 0;
        const long long drop_from_avg = std::max<long long>(
            0, static_cast<long long>(*average_score_) -
               static_cast<long long>(observation.score_cp));
        score_drop_cp_ = static_cast<int>(std::clamp<long long>(
            std::max({drop_from_prev, drop_from_avg, drop_from_prev_move}), 0, 400));
        score_gain_cp_ = static_cast<int>(std::clamp<long long>(
            std::max<long long>(0, delta), 0, 400));
        average_score_ = static_cast<int>(
            (static_cast<long long>(*average_score_) * 2 +
             static_cast<long long>(observation.score_cp)) / 3);
    }
    return score_swing;
}

void TimeManager::observe_best_move_effort(
    const SearchIterationObservation& observation) noexcept {
    const PacingRegime regime = classify_regime(emergency_pacing_, is_sudden_death_scramble());
    const int min_effort_depth = pick_by_regime(regime, 4, 4, 5);
    if (observation.depth >= min_effort_depth && observation.nodes > 0 &&
        observation.best_move_nodes > 0 &&
        observation.best_move_nodes <= observation.nodes) {
        const std::uint32_t permille = static_cast<std::uint32_t>(
            std::clamp<std::uint64_t>(
                (observation.best_move_nodes * 1000ULL) / observation.nodes, 0ULL, 1000ULL));
        best_move_effort_permille_ = has_effort_sample_
            ? (best_move_effort_permille_ + permille * 2U) / 3U
            : permille;
        has_effort_sample_ = true;
    }
}

void TimeManager::observe_position_hardness(
    const SearchIterationObservation& observation, const bool score_swing,
    const long long delta) noexcept {
    // PV growth is expected on every deeper iteration; treating the full-vector
    // inequality as instability made `stable_observations_` unable to reach 2.
    const bool hard_evidence = observation.best_move_changed || score_swing ||
        observation.aspiration_researched;
    if (hard_evidence) {
        // The stop deadline is fixed when the search starts and the safety
        // ceilings were applied there. Hard evidence only feeds diagnostics
        // and iteration pacing.
        stable_observations_ = 0;
        timing_.extended_for_hard_position = true;
        timing_.observed_hardness = std::max(timing_.observed_hardness, 100);
        // Shallow depths (<= 3) routinely swap best moves and re-search narrow
        // windows while move ordering warms up. Only treat deep instability or
        // a genuine score drop as latching hard-position evidence.
        const bool still_decided_eval =
            (observation.score_cp >= 600 || observation.score_cp <= -900) &&
            !observation.best_move_changed;
        if (observation.depth >= 4 && !still_decided_eval &&
            (observation.best_move_changed || score_drop_cp_ >= 50 ||
             (observation.aspiration_researched && score_drop_cp_ >= 25))) {
            hard_position_ = true;
        }
    } else if (previous_score_.has_value()) {
        if (!observation.best_move_changed && std::llabs(delta) <= 25 &&
            !observation.aspiration_researched) {
            ++stable_observations_;
            if (stable_observations_ >= 2) {
                hard_position_ = false;
            }
        } else {
            stable_observations_ = 0;
        }
    } else {
        stable_observations_ = 1;
    }
}

void TimeManager::observe_iteration(const SearchIterationObservation& observation) noexcept {
    last_observed_depth_ = std::max(last_observed_depth_, observation.depth);
    last_aspiration_researched_ = observation.aspiration_researched;

    observe_iteration_timing(observation);
    long long delta = 0;
    const bool score_swing = observe_score_trend(observation, delta);
    observe_best_move_effort(observation);
    observe_position_hardness(observation, score_swing, delta);

    previous_score_ = observation.score_cp;
    update_optimum_budget();
}

void TimeManager::apply_stability_and_effort_scaling(
    std::uint64_t& scale_permille) const noexcept {
    const PacingRegime regime = classify_regime(emergency_pacing_, is_sudden_death_scramble());
    if (last_observed_depth_ >= 4) {
        static constexpr std::array<std::uint32_t, 6> kStabilityPermille{
            1200, 1040, 960, 880, 800, 720
        };
        const std::size_t stability_idx =
            std::min<std::size_t>(best_move_stability_, 5);
        scale_permille_by(scale_permille, kStabilityPermille[stability_idx]);
        if (instability_permille_ > 0) {
            const std::uint64_t instability_bonus =
                1000ULL + (instability_permille_ * 200ULL) / 1000ULL;
            scale_permille_by(scale_permille, instability_bonus);
        }
    }

    const int min_effort_depth = pick_by_regime(regime, 4, 4, 5);
    if (has_effort_sample_ && last_observed_depth_ >= min_effort_depth) {
        // High effort on the best move means sibling root moves failed low
        // quickly -> scale down; low effort means heavy competition -> scale up.
        const std::uint64_t effort_factor = static_cast<std::uint64_t>(
            std::clamp<int>(1480 - static_cast<int>(best_move_effort_permille_ * 82 / 100),
                            660, 1380));
        scale_permille_by(scale_permille, effort_factor);
    } else if (stable_observations_ >= 2 && score_drop_cp_ <= 15 &&
               !last_aspiration_researched_) {
        // Without a node-effort sample, cap stable quiet iterations at 1.00x
        // soft_budget so synthetic unit tests stop cleanly at soft_budget.
        scale_permille = std::min<std::uint64_t>(scale_permille, 1000);
    }
}

void TimeManager::apply_score_and_aspiration_scaling(
    std::uint64_t& scale_permille) const noexcept {
    const bool stable_decided_eval =
        previous_score_.has_value() &&
        (*previous_score_ >= 600 || *previous_score_ <= -900) &&
        best_move_stability_ >= 2 && !last_aspiration_researched_;
    if (score_drop_cp_ > 15 && !stable_decided_eval) {
        // Falling evaluation demands extra defensive verification time, whereas
        // a rising score only needs a modest check if the jump was tactical.
        const std::uint64_t drop_bonus = static_cast<std::uint64_t>(
            std::min(550, (score_drop_cp_ - 15) * 4));
        scale_permille_by(scale_permille, 1000 + drop_bonus);
    } else if (score_gain_cp_ >= 80) {
        scale_permille_by(scale_permille, 1060);
    }

    if (last_aspiration_researched_) {
        scale_permille_by(scale_permille, 1120);
    }
}

void TimeManager::apply_conversion_and_savings_scaling(
    std::uint64_t& scale_permille) const noexcept {
    const PacingRegime regime = classify_regime(emergency_pacing_, is_sudden_death_scramble());

    // Asymmetric conversion speedup: clearly winning (>= +500 cp) and hopeless
    // (<= -700 cp) positions with a stable deep best move move faster so won
    // games never flag, while -500..-699 cp keeps full defensive time.
    const int min_conversion_depth = pick_by_regime(regime, 5, 6, 8);
    if (previous_score_.has_value() && last_observed_depth_ >= min_conversion_depth &&
        best_move_stability_ >= 2 && score_drop_cp_ <= 25 &&
        !last_aspiration_researched_) {
        std::uint64_t conversion_scale = 1000ULL;
        if (*previous_score_ >= 500) {
            conversion_scale =
                remaining_clock_ <= std::chrono::milliseconds{20'000} ? 580ULL : 760ULL;
        } else if (*previous_score_ <= -700) {
            conversion_scale =
                remaining_clock_ <= std::chrono::milliseconds{20'000} ? 620ULL : 800ULL;
        }
        if (conversion_scale != 1000ULL) {
            scale_permille_by(scale_permille, conversion_scale);
        }
    }

    // Dead-drawn simplified endgames (phase <= 4, |score| <= 15 cp) that have
    // reached a calm, stable line save 22% to bank clock for sudden death.
    if (!hard_position_ &&
        root_context_.game_phase >= 0 && root_context_.game_phase <= 4 &&
        previous_score_.has_value() && std::abs(*previous_score_) <= 15 &&
        last_observed_depth_ >= pick_by_regime(regime, 6, 7, 10) &&
        best_move_stability_ >= pick_by_regime(regime, 2U, 3U, 4U) &&
        score_drop_cp_ <= 10 && !last_aspiration_researched_) {
        scale_permille_by(scale_permille, 780ULL);
    }

    // Pondering already banked opponent think time: calm, stable converted
    // ponder lines save 20% on optimum_budget.
    if (ponderhit_converted_ && !hard_position_ &&
        last_observed_depth_ >= pick_by_regime(regime, 5, 5, 6) &&
        best_move_stability_ >= pick_by_regime(regime, 2U, 2U, 3U) &&
        score_drop_cp_ <= 15 && !last_aspiration_researched_) {
        scale_permille_by(scale_permille, 800ULL);
    }
}

void TimeManager::update_optimum_budget() noexcept {
    if (!clock_mode_) {
        timing_.optimum_budget = timing_.soft_budget;
        return;
    }
    if (root_context_.legal_move_count == 1) {
        timing_.optimum_budget = single_move_optimum_budget(timing_.soft_budget);
        return;
    }
    const bool sudden_death_scramble = is_sudden_death_scramble();
    const PacingRegime regime = classify_regime(emergency_pacing_, sudden_death_scramble);
    if (last_mate_sign_ > 0 && mate_stable_observations_ >= 2 && last_observed_depth_ >= 4) {
        const auto min_mate_budget = pick_by_regime(
            regime, std::chrono::milliseconds{5}, std::chrono::milliseconds{10},
            std::chrono::milliseconds{20});
        timing_.optimum_budget = std::min(
            timing_.soft_budget,
            std::clamp(timing_.soft_budget / 6, min_mate_budget, kConfirmedMateOptimumCap));
        return;
    }

    // Dynamic soft-budget scaling (in permille, 1000 = 1.00x soft_budget).
    std::uint64_t scale_permille = 1000;
    apply_stability_and_effort_scaling(scale_permille);
    apply_score_and_aspiration_scaling(scale_permille);
    apply_conversion_and_savings_scaling(scale_permille);

    const std::uint64_t max_scale_permille =
        is_subsecond_sudden_death() ? 1000ULL : (sudden_death_scramble ? 1350ULL : 1850ULL);
    scale_permille = std::clamp<std::uint64_t>(scale_permille, 380, max_scale_permille);
    const auto scaled = scale_fraction(timing_.soft_budget, scale_permille, 1000);
    const auto floor_budget = std::min(
        timing_.soft_budget,
        std::max(std::chrono::milliseconds{1}, timing_.soft_budget / 3));
    timing_.optimum_budget = std::clamp(scaled, floor_budget, timing_.hard_budget);
}

bool TimeManager::is_subsecond_sudden_death() const noexcept {
    return clock_mode_ &&
        net_increment_clock_ <= std::chrono::milliseconds::zero() &&
        limits_.moves_to_go.value_or(2U) >= 2U &&
        (remaining_clock_ <= std::chrono::milliseconds{1'000} ||
         timing_.usable <= std::chrono::milliseconds{1'000} ||
         (net_overhead_clock_ > std::chrono::milliseconds::zero() &&
          remaining_clock_ <= scale_fraction(net_overhead_clock_, 10, 1)));
}

bool TimeManager::is_sudden_death_scramble() const noexcept {
    return clock_mode_ &&
        net_increment_clock_ <= std::chrono::milliseconds::zero() &&
        !limits_.moves_to_go.has_value() &&
        (remaining_clock_ <= std::chrono::milliseconds{10'000} ||
         timing_.usable <= std::chrono::milliseconds{9'000} ||
         (net_overhead_clock_ > std::chrono::milliseconds::zero() &&
          remaining_clock_ <= scale_fraction(net_overhead_clock_, 25, 1)));
}

std::chrono::milliseconds TimeManager::effective_soft_budget() const noexcept {
    return timing_.optimum_budget > std::chrono::milliseconds::zero() ?
        timing_.optimum_budget : timing_.soft_budget;
}

bool TimeManager::hard_extension_affordable() const noexcept {
    if (is_subsecond_sudden_death()) {
        return false;
    }
    if (timing_.overhead > std::chrono::milliseconds::zero() &&
        remaining_clock_ <= scale_fraction(timing_.overhead, 5, 1)) {
        return false;
    }
    if (net_overhead_clock_ > std::chrono::milliseconds::zero() &&
        remaining_clock_ <= scale_fraction(net_overhead_clock_, 10, 1)) {
        return false;
    }
    const auto elapsed = std::chrono::milliseconds{
        (now_nanoseconds() - started_ns_.load(std::memory_order_relaxed)) / 1'000'000};
    const auto remaining = nonnegative_difference(timing_.usable, elapsed);
    // Compare the *current* clock against two soft budgets plus the teardown
    // overhead: the earlier `remaining >= 4*hard` form was scale-invariant
    // because both sides shrank with the same construction-time `usable`
    // snapshot, so it stayed true for the whole move and the taper never fired.
    const auto required = saturating_add(scale_fraction(timing_.soft_budget, 2, 1),
                                         timing_.overhead);
    return remaining >= required;
}

bool TimeManager::clock_early_stop_reached(
    const std::chrono::milliseconds elapsed,
    const std::chrono::milliseconds budget,
    const std::chrono::milliseconds soft_target) const noexcept {
    const PacingRegime regime = classify_regime(emergency_pacing_, is_sudden_death_scramble());
    const int min_single_move_depth = pick_by_regime(regime, 2, 3, 4);
    const bool single_move_verified =
        root_context_.legal_move_count == 1 && last_observed_depth_ >= min_single_move_depth;
    const bool confirmed_winning_mate =
        last_mate_sign_ > 0 && mate_stable_observations_ >= 2;

    if (ponderhit_converted_ &&
        (single_move_verified ||
         (confirmed_winning_mate && last_observed_depth_ >= pick_by_regime(regime, 4, 5, 6)))) {
        return true;
    }
    if ((single_move_verified || (confirmed_winning_mate && last_observed_depth_ >= 4)) &&
        elapsed >= soft_target) {
        return true;
    }
    if (stable_observations_ >= 2 && (!hard_position_ || !hard_extension_affordable()) &&
        elapsed >= soft_target) {
        return true;
    }

    if (!hard_position_ && score_drop_cp_ <= 15 && !last_aspiration_researched_) {
        const auto min_ponderhit_doomed_sample = pick_by_regime(
            regime, std::chrono::milliseconds{5}, std::chrono::milliseconds{10},
            std::chrono::milliseconds{20});
        if (ponderhit_converted_ &&
            last_observed_depth_ >= pick_by_regime(regime, 6, 7, 8) &&
            best_move_stability_ >= pick_by_regime(regime, 2U, 3U, 3U) &&
            last_iteration_elapsed_ >= min_ponderhit_doomed_sample) {
            const auto predicted_next =
                predicted_next_iteration(last_iteration_elapsed_, branching_permille_);
            if (saturating_add(elapsed, predicted_next) > saturating_add(budget, budget)) {
                return true;
            }
        }
        if (stable_observations_ >= 2) {
            if (ponderhit_converted_ && has_effort_sample_ &&
                best_move_effort_permille_ >= 900U &&
                last_observed_depth_ >= pick_by_regime(regime, 6, 8, 10) &&
                best_move_stability_ >= pick_by_regime(regime, 2U, 3U, 4U) &&
                elapsed >= scale_fraction(soft_target, 25, 100)) {
                return true;
            }
            if (has_effort_sample_ && best_move_effort_permille_ >= 900U &&
                last_observed_depth_ >= pick_by_regime(regime, 5, 5, 6) &&
                best_move_stability_ >= 2 &&
                elapsed >= scale_fraction(soft_target, 60, 100)) {
                return true;
            }
            if (last_observed_depth_ >= 6 && best_move_stability_ >= 3 &&
                elapsed >= scale_fraction(soft_target, 75, 100)) {
                return true;
            }
            if (regime != PacingRegime::normal &&
                last_observed_depth_ >= 5 && best_move_stability_ >= 2 &&
                elapsed >= scale_fraction(soft_target, 70, 100)) {
                return true;
            }
        }
    }

    // Even if shallow iterations had a best-move change or score jump, stop a
    // non-collapsing position once it reaches a reasonable depth and passes its
    // scaled optimum target, unless the last iteration needed an aspiration retry.
    return last_observed_depth_ >= pick_by_regime(regime, 4, 4, 5) &&
        best_move_stability_ >= 1 && score_drop_cp_ < 40 &&
        !last_aspiration_researched_ && elapsed >= soft_target;
}

bool TimeManager::should_stop_after_iteration() const noexcept {
    const std::int64_t budget_ms = budget_ms_.load(std::memory_order_relaxed);
    if (unbounded_.load(std::memory_order_relaxed) || budget_ms < 0) {
        return false;
    }
    const auto elapsed = std::chrono::milliseconds{
        (now_nanoseconds() - started_ns_.load(std::memory_order_relaxed)) / 1'000'000};
    const auto budget = std::chrono::milliseconds{budget_ms};
    if (elapsed >= budget) {
        hard_deadline_reached_.store(true, std::memory_order_relaxed);
        return true;
    }
    const auto soft_target = effective_soft_budget();
    // At a low clock the cold-TT "hard" classification is intentionally not
    // trusted; stop at soft only when the clock can no longer afford the
    // extension (a root forcing extension / worker startup needs the hard
    // budget even in a quiet-looking position).
    if (emergency_pacing_ && !hard_extension_affordable() &&
        elapsed >= soft_target) {
        return true;
    }
    if (!clock_mode_) {
        return false;
    }
    return clock_early_stop_reached(elapsed, budget, soft_target);
}

bool TimeManager::should_start_next_iteration(std::chrono::milliseconds estimated_next_iteration) const noexcept {
    const std::int64_t budget_ms = budget_ms_.load(std::memory_order_relaxed);
    if (unbounded_.load(std::memory_order_relaxed) || budget_ms < 0) {
        return true;
    }
    const auto elapsed = std::chrono::milliseconds{
        (now_nanoseconds() - started_ns_.load(std::memory_order_relaxed)) / 1'000'000};
    const auto soft_target = effective_soft_budget();
    if (emergency_pacing_ && !hard_extension_affordable() &&
        elapsed >= soft_target) {
        return false;
    }
    const auto budget = std::chrono::milliseconds{budget_ms};
    const PacingRegime regime = classify_regime(emergency_pacing_, is_sudden_death_scramble());
    if (clock_mode_) {
        if (clock_early_stop_reached(elapsed, budget, soft_target)) {
            return false;
        }
        const auto predicted_next =
            predicted_next_iteration(last_iteration_elapsed_, branching_permille_);
        // Pre-iteration lookahead for stable clock searches: skip starting a
        // ply predicted to push past 1.2x soft_target after 55% elapsed.
        if (!hard_position_ &&
            last_observed_depth_ >= pick_by_regime(regime, 4, 4, 5) &&
            best_move_stability_ >= 2 && score_drop_cp_ <= 20 &&
            !last_aspiration_researched_ &&
            last_iteration_elapsed_ > std::chrono::milliseconds::zero() &&
            elapsed >= scale_fraction(soft_target, 55, 100) &&
            saturating_add(elapsed, predicted_next) >
                scale_fraction(soft_target, 120, 100)) {
            return false;
        }
        const auto min_doomed_sample = pick_by_regime(
            regime, std::chrono::milliseconds{5}, std::chrono::milliseconds{10},
            std::chrono::milliseconds{20});
        if (last_observed_depth_ >= pick_by_regime(regime, 5, 5, 6) &&
            score_drop_cp_ < 60 && last_iteration_elapsed_ >= min_doomed_sample &&
            elapsed >= soft_target &&
            saturating_add(elapsed, predicted_next) > budget) {
            return false;
        }
        // Hard positions whose optimum_budget expanded up to hard_budget can
        // still bank up to 35% of the move's clock when the next ply is
        // predicted to overrun hard_budget by > 40% on a stable non-collapsing line.
        if (last_observed_depth_ >= pick_by_regime(regime, 5, 6, 7) &&
            best_move_stability_ >= 1 && score_drop_cp_ < 40 &&
            !last_aspiration_researched_ &&
            last_iteration_elapsed_ >= min_doomed_sample &&
            elapsed >= scale_fraction(budget, 65, 100) &&
            saturating_add(elapsed, predicted_next) >
                scale_fraction(budget, 140, 100)) {
            return false;
        }
    }
    const auto needed = std::max(estimated_next_iteration, std::chrono::milliseconds{1});
    return elapsed < budget && saturating_add(elapsed, needed) < budget;
}

TimeManagementStats TimeManager::diagnostics() const noexcept {
    TimeManagementStats result = timing_;
    result.hard_deadline_reached = hard_deadline_reached_.load(std::memory_order_relaxed);
    return result;
}

} // namespace koi
