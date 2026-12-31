#include "koi/detail/search_runner.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "koi/detail/root_confirmation.hpp"
#include "koi/detail/root_coordinator.hpp"
#include "koi/detail/search_context.hpp"
#include "koi/detail/search_stats_support.hpp"
#include "koi/detail/search_worker_pools.hpp"
#include "koi/detail/search_ordering.hpp"
#include "koi/detail/root_fallback.hpp"
#include "koi/detail/search_session.hpp"
#include "koi/detail/search_stack.hpp"
#include "koi/detail/search_table_access.hpp"
#include "koi/evaluator.hpp"
#include "koi/evaluation_features.hpp"
#include "koi/game_state.hpp"
#include "koi/syzygy_tablebase.hpp"
#include "koi/time_manager.hpp"
#include "koi/transposition_table.hpp"

namespace koi::detail {

namespace {

struct RootScheduleRecord {
    Move move = Move::no_move();
    std::size_t stable_index = 0;
    int previous_score = -kInfinity;
    bool has_previous_score = false;
    bool previous_exact = false;
};

[[nodiscard]] bool completed_root_needs_short_fallback(
    const GameState& root, const MoveMetadataList& legal_moves,
    const std::optional<Move>& best_move) noexcept {
    return short_capture_needs_fallback(legal_moves, best_move) ||
        short_quiet_needs_fallback(root, legal_moves, best_move) ||
        short_quiet_exposes_immediate_check(root, legal_moves, best_move) ||
        short_check_needs_fallback(legal_moves, best_move) ||
        short_checked_root_king_evasion_needs_fallback(
            root, legal_moves, best_move);
}

template <typename ResolveOverdueFn>
[[nodiscard]] std::optional<ShortFallbackChoice> resolve_completed_root_fallback(
    const GameState& root, const MoveMetadataList& legal_moves,
    const std::optional<Move>& current_best, ResolveOverdueFn&& resolve_overdue,
    SearchStats* stats, const Evaluator& evaluator, std::mutex* evaluator_mutex,
    const bool allow_deep_checked_fallback,
    const FallbackControl& fallback_control) noexcept {
    std::optional<ShortFallbackChoice> choice = resolve_overdue(legal_moves, stats);
    const MoveMetadata* current_metadata = current_best.has_value()
        ? find_legal_move(legal_moves, *current_best)
        : nullptr;
    if (current_metadata != nullptr &&
        is_quiet_non_checking_move(*current_metadata) &&
        (!choice.has_value() || choice->move == current_metadata->move)) {
        choice = scored_safe_checking_capture(
            root, legal_moves, evaluator, evaluator_mutex,
            allow_deep_checked_fallback, &fallback_control);
    }
    if (!choice.has_value() ||
        !short_fallback_should_replace_completed_root(
            root, legal_moves, current_best, choice->move)) {
        return std::nullopt;
    }
    return choice;
}

struct ShortSearchBudgetPolicy {
    bool requested_short_timed_fallback = false;
    bool ultra_short_nonchecked_fallback = false;
    bool ultra_short_checked_fallback = false;
    bool clock_short_timed_fallback = false;
    bool ultra_short_nonchecked_forcing_root = false;
    bool short_search_fallback = false;
    bool short_tactical_fallback = false;
    bool short_tactical_budget = false;
    bool allow_deep_checked_fallback = true;
    bool defer_expensive_short_fallback = false;
    bool defer_nonchecking_short_fallback = false;
    bool ultra_short_nonchecking_parallel = false;
    bool ultra_short_smp_skip = false;
};

[[nodiscard]] ShortSearchBudgetPolicy classify_short_search_budget(
    const GameState& root, const SearchLimits& limits, const bool root_in_check,
    const RootTimingContext& timing_context,
    const MoveMetadataList& legal_moves,
    const std::optional<MoveMetadataList>& unfiltered_legal_moves,
    const std::optional<std::chrono::milliseconds>& effective_time_budget) {
    ShortSearchBudgetPolicy policy;
    const std::optional<std::chrono::milliseconds> active_budget =
        limits.movetime.has_value() ? limits.movetime : effective_time_budget;

    policy.requested_short_timed_fallback = limits.movetime.has_value() &&
        *limits.movetime >= kShortTimedFallbackMinimum &&
        *limits.movetime <= kShortTimedFallbackThreshold;
    policy.ultra_short_nonchecked_fallback = limits.movetime.has_value() &&
        *limits.movetime < kShortTimedFallbackMinimum &&
        !root_in_check && timing_context.forcing_move_count != 0;
    policy.ultra_short_checked_fallback = limits.movetime.has_value() &&
        *limits.movetime < kShortTimedFallbackMinimum && root_in_check;
    policy.clock_short_timed_fallback = !limits.movetime.has_value() &&
        effective_time_budget.has_value() &&
        *effective_time_budget <= kShortTimedFallbackThreshold;

    if (limits.movetime.has_value() &&
        *limits.movetime < kShortTimedFallbackMinimum && !root_in_check) {
        const PositionFeatures root_features = root.position_features();
        const MoveMetadataList& forcing_root_moves =
            unfiltered_legal_moves.has_value() ? *unfiltered_legal_moves : legal_moves;
        policy.ultra_short_nonchecked_forcing_root = std::ranges::any_of(
            forcing_root_moves,
            [&root_features](const MoveMetadata& metadata) {
                return quiet_move_has_direct_forcing_target(root_features, metadata);
            });
    }

    const bool has_tactical_root_pressure = root_in_check ||
        timing_context.forcing_move_count != 0 ||
        policy.ultra_short_nonchecked_forcing_root;
    policy.short_search_fallback = policy.requested_short_timed_fallback ||
        policy.ultra_short_nonchecked_fallback ||
        policy.ultra_short_nonchecked_forcing_root ||
        policy.ultra_short_checked_fallback ||
        policy.clock_short_timed_fallback;
    policy.short_tactical_fallback =
        policy.short_search_fallback && has_tactical_root_pressure;
    policy.short_tactical_budget = has_tactical_root_pressure &&
        active_budget.has_value() && *active_budget <= kShortTimedSerialThreshold;
    // A checked root has no time for the full emergency evasion/reply scan
    // when the hard budget is below 150 ms. Keep the fallback to one static
    // post-evasion evaluation in that band so the authoritative first root
    // iteration still gets a chance to complete. Normal timed and fixed-depth
    // paths retain the deeper checking fallback.
    const bool shallow_checked_fallback = root_in_check &&
        active_budget.has_value() && *active_budget < kShortTimedFallbackMinimum;
    policy.allow_deep_checked_fallback = !shallow_checked_fallback;
    policy.defer_expensive_short_fallback = policy.clock_short_timed_fallback;
    policy.defer_nonchecking_short_fallback =
        policy.ultra_short_nonchecked_fallback ||
        policy.ultra_short_nonchecked_forcing_root;
    policy.ultra_short_nonchecking_parallel = limits.movetime.has_value() &&
        *limits.movetime < kShortTimedFallbackMinimum && !root_in_check;
    policy.ultra_short_smp_skip =
        active_budget.has_value() && *active_budget < std::chrono::milliseconds{25};
    return policy;
}

// Caching the uninterrupted overdue fallback scan avoids repeating an
// expensive static/two-ply root pass across depths 1 and 2 on short time
// budgets (~30 ms saved on tactical roots).
class OverdueFallbackCache {
public:
    OverdueFallbackCache(const GameState& root, const Evaluator& evaluator,
                         std::mutex* evaluator_mutex,
                         const bool allow_deep_checked_fallback,
                         const FallbackControl& fallback_control) noexcept
        : root_(root),
          evaluator_(evaluator),
          evaluator_mutex_(evaluator_mutex),
          allow_deep_checked_fallback_(allow_deep_checked_fallback),
          fallback_control_(fallback_control) {}

    [[nodiscard]] std::optional<ShortFallbackChoice> operator()(
        const MoveMetadataList& candidate_moves, SearchStats* stats,
        const bool permit_overdue_shallow = true,
        const bool reject_hanging_major_checks = true) {
        if (valid_) {
            return choice_;
        }
        auto fallback = short_search_fallback_move(
            root_, candidate_moves, evaluator_, evaluator_mutex_, stats,
            allow_deep_checked_fallback_, &fallback_control_,
            permit_overdue_shallow, reject_hanging_major_checks);
        if (!fallback_control_.interrupted()) {
            valid_ = true;
            choice_ = fallback;
        }
        return fallback;
    }

private:
    const GameState& root_;
    const Evaluator& evaluator_;
    std::mutex* evaluator_mutex_ = nullptr;
    bool allow_deep_checked_fallback_ = true;
    const FallbackControl& fallback_control_;
    bool valid_ = false;
    std::optional<ShortFallbackChoice> choice_;
};

struct LiveHelperCounters {
    std::uint64_t nodes = 0;
    std::uint64_t qnodes = 0;
    std::uint64_t tt_hits = 0;
    std::uint64_t tbhits = 0;
    int seldepth = 0;
};

[[nodiscard]] LiveHelperCounters sample_live_helpers(
    const LazySmpPool* const lazy_pool) noexcept {
    if (lazy_pool == nullptr) {
        return {};
    }
    return LiveHelperCounters{
        lazy_pool->live_nodes(),
        lazy_pool->live_qnodes(),
        lazy_pool->live_tt_hits(),
        lazy_pool->live_tbhits(),
        lazy_pool->live_seldepth()};
}

void populate_search_info_stats(SearchInfo& info, const SearchStats& stats,
                                const LiveHelperCounters& helpers) noexcept {
    info.seldepth = std::max(stats.seldepth, helpers.seldepth);
    info.qnodes = stats.qnodes + helpers.qnodes;
    info.tt_hits = stats.tt_hits + helpers.tt_hits;
    info.tbhits = stats.tbhits + helpers.tbhits;
}

[[nodiscard]] std::uint64_t compute_nps(
    const std::uint64_t visited, const std::chrono::milliseconds elapsed) noexcept {
    return elapsed.count() > 0 ?
        visited * 1000 / static_cast<std::uint64_t>(elapsed.count()) : visited;
}

[[nodiscard]] int initial_maximum_depth(const SearchLimits& limits) noexcept {
    if (limits.ponder && limits.depth.has_value()) {
        // While pondering, a depth limit only says how deep the GUI wanted the
        // search before it started pondering; the engine must keep deepening
        // instead of re-searching the same final depth until stop/ponderhit.
        // A ponderhit conversion reinstates the converted depth/time budget.
        return kMaximumSearchDepth;
    }
    return std::min(
        kMaximumSearchDepth,
        std::max(1, limits.depth.value_or(kMaximumSearchDepth)));
}

void update_aspiration_history(std::optional<int>& previous_score,
                               std::int64_t& aspiration_mean_squared_score,
                               const int observation_score,
                               const bool bounded_fallback_result,
                               const bool root_is_forced_draw) noexcept {
    // Keep aspiration centered on the completed search evaluation across
    // selective depths as well as authoritative ones; reset only when
    // forced-draw, mate, or static fallback overrides it.
    if (!bounded_fallback_result && !root_is_forced_draw &&
        std::abs(observation_score) < (kMateThreshold - 1'000)) {
        aspiration_mean_squared_score =
            SearchPolicy::next_aspiration_mean_squared_score(
                previous_score.has_value(),
                aspiration_mean_squared_score,
                observation_score);
        previous_score = observation_score;
    } else {
        previous_score.reset();
        aspiration_mean_squared_score = 0;
    }
}

void apply_fallback_choice(SearchResult& result, const ShortFallbackChoice& fallback,
                           const int normalized_score) {
    result.best_move = fallback.move;
    result.pv = {fallback.move};
    result.score_cp = normalized_score;
    result.mate = mate_from_score(normalized_score);
}

void apply_verified_root_line(
    RootLine& line, const SearchContext::RootVerification& verification) noexcept {
    line.score = verification.score;
    line.pv = verification.pv;
    line.completed = true;
    line.exact = true;
    line.selective_bound = false;
    line.safe_upper_bound = false;
    line.selective_upper_bound = false;
}

void arm_session_watchdog(
    const std::shared_ptr<SearchSession>& session,
    const TimeManager& time_manager, const SearchLimits& active_limits,
    const std::chrono::steady_clock::time_point anchor) {
    if (active_limits.infinite || active_limits.ponder) {
        return;
    }
    if (const auto time_budget = time_manager.time_budget(); time_budget.has_value()) {
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - anchor);
        if (elapsed >= *time_budget) {
            session->stop();
        } else if (*time_budget >= std::chrono::milliseconds{10}) {
            session->request_stop_after(*time_budget - elapsed);
        }
    }
}

struct RunnerContext {
    const std::shared_ptr<SearchSession>& session;
    const std::shared_ptr<const Evaluator>& evaluator;
    const std::shared_ptr<TranspositionTable>& table;
    SearchTableAccess& table_access;
    std::mutex* evaluator_mutex = nullptr;
    const std::shared_ptr<SearchOrderingPool>& ordering_pool;
    const std::shared_ptr<EvaluatorWorkerPool>& eval_worker_pool;
    const SearchEventSink& sink;
    std::chrono::steady_clock::time_point started;
    InterimReportState& interim_state;
    GameState& root;
    std::uint64_t root_tt_key = 0;
    Color root_side = Color::white;
    bool root_in_check = false;
    bool root_is_claimable_draw = false;
    bool root_is_forced_draw = false;
    int root_static_eval = 0;
    SearchLimits& limits;
    const SearchOptions& options;
    const RootTimingContext& timing_context;
    TimeManager& time_manager;
    const FallbackControl& fallback_control;
    const TablebaseSearchBinding& tablebase_binding;
    MoveMetadataList& legal_moves;
    const ShortSearchBudgetPolicy& budget;
    OverdueFallbackCache& overdue_fallback;
    std::unique_ptr<LazySmpPool>& lazy_pool;
    SearchResult& result;

    [[nodiscard]] int normalize_root_fallback_score(const int score) const noexcept {
        if (root_is_forced_draw) {
            return -options.contempt_cp;
        }
        return root_is_claimable_draw ? std::max(-options.contempt_cp, score) : score;
    }

    void apply_ponderhit_conversion(SearchContext& search_context,
                                    int& maximum_depth, bool& unbounded) {
        auto conversion = session->take_ponderhit();
        if (!conversion.has_value()) {
            return;
        }
        limits = std::move(conversion->limits);
        // Use the immutable root side rather than `root.side_to_move()`:
        // mid-iteration ponderhit conversions fire from inside recursive
        // search where `root` is mutated in place, so odd plies carry the
        // opponent's side to move and would budget from the opponent's clock.
        time_manager.reconfigure(
            limits, root_side,
            options.move_overhead_ms, options.slow_mover_percent,
            timing_context, options.dynamic_move_overhead,
            conversion->received_at,
            conversion->observed_overhead_ms.value_or(options.observed_overhead_ms));
        search_context.refresh_budget_tuning();
        result.timing = time_manager.diagnostics();
        maximum_depth = std::min(
            kMaximumSearchDepth,
            std::max(1, limits.depth.value_or(kMaximumSearchDepth)));
        unbounded = limits.infinite || limits.ponder;
        arm_session_watchdog(session, time_manager, limits, conversion->received_at);
    }
};

[[nodiscard]] RootTimingContext prepare_root_timing_context(
    const GameState& root, const std::uint64_t root_tt_key,
    SearchTableAccess& table_access, const SearchOptions& options,
    MoveMetadataList& legal_moves) {
    RootTimingContext timing_context;
    timing_context.table_available = table_access.size_mb() != 0;
    if (const auto entry = table_access.probe(root_tt_key, 0); entry.has_value()) {
        timing_context.tt_hit = true;
        timing_context.tt_exact = entry->bound == TranspositionBound::exact;
        timing_context.tt_has_best_move = !entry->best_move.is_no_move();
        timing_context.tt_depth = entry->depth;
        timing_context.tt_generation_age = entry->generation_age;
    }

    root.legal_moves_with_metadata(
        legal_moves, true, true, CheckFlagMode::quiet_moves_only);
    timing_context.legal_move_count = static_cast<std::uint32_t>(legal_moves.size());
    timing_context.forcing_move_count = static_cast<std::uint32_t>(
        std::ranges::count_if(legal_moves, is_forcing_move));
    timing_context.in_check = root.in_check();
    timing_context.game_phase = root.game_phase();
    timing_context.fullmove_number = root.fullmove_number();
    timing_context.previous_search_score = options.previous_search_score;
    return timing_context;
}

[[nodiscard]] std::optional<MoveMetadataList> filter_root_search_moves(
    const SearchLimits& limits, const bool root_in_check,
    MoveMetadataList& legal_moves, RootTimingContext& timing_context) {
    std::optional<MoveMetadataList> unfiltered_legal_moves;
    if (!limits.search_moves_specified) {
        return unfiltered_legal_moves;
    }
    if (limits.movetime.has_value() &&
        *limits.movetime < kShortTimedFallbackMinimum && !root_in_check) {
        unfiltered_legal_moves.emplace(legal_moves);
    }
    std::size_t write_index = 0;
    const std::size_t total = legal_moves.size();
    for (std::size_t read_index = 0; read_index < total; ++read_index) {
        if (std::ranges::contains(limits.search_moves, legal_moves[read_index].move)) {
            if (write_index != read_index) {
                legal_moves[write_index] = legal_moves[read_index];
            }
            ++write_index;
        }
    }
    legal_moves.resize(write_index);
    timing_context.legal_move_count = static_cast<std::uint32_t>(legal_moves.size());
    return unfiltered_legal_moves;
}

[[nodiscard]] int evaluate_root_static(
    const GameState& root, const Color root_side,
    const bool root_is_claimable_draw, const bool root_is_forced_draw,
    const Evaluator& evaluator, std::mutex* const evaluator_mutex,
    SearchResult& result) {
    if (evaluator_mutex != nullptr) {
        std::lock_guard lock(*evaluator_mutex);
        result.score_cp = evaluator.evaluate(root, root_side);
    } else {
        result.score_cp = evaluator.evaluate(root, root_side);
    }
    const int root_static_eval = result.score_cp;
    if (root_is_claimable_draw || root_is_forced_draw) {
        result.score_cp = std::max(0, result.score_cp);
        if (root_is_forced_draw) {
            result.score_cp = 0;
        }
        result.mate.reset();
    }
    return root_static_eval;
}

[[nodiscard]] TablebaseSearchBinding build_tablebase_binding(
    const SearchOptions& options, const SearchLimits& limits,
    const bool root_is_claimable_draw, const bool root_is_forced_draw) noexcept {
    // Interior tablebase probing is opt-in, off by default, and mirrors the
    // root probe restrictions except for ponder: a pondering search is
    // converted in place on ponderhit, so the binding must already be in force
    // when the conversion happens. The diagnostic hook may stand in for a real
    // tablebase so the plumbing can be verified without assets.
    TablebaseSearchBinding binding;
    if (options.syzygy_interior_depth > 0 &&
        (options.syzygy != nullptr || options.tablebase_probe_hook) &&
        options.multi_pv == 1 && !options.analyse_mode &&
        !limits.search_moves_specified && !root_is_claimable_draw &&
        !root_is_forced_draw) {
        binding.table = options.syzygy ? options.syzygy.get() : nullptr;
        binding.interior_depth = options.syzygy_interior_depth;
        binding.fifty_move_rule =
            options.syzygy == nullptr || options.syzygy->fifty_move_rule();
        binding.probe_hook = options.tablebase_probe_hook;
    }
    return binding;
}

[[nodiscard]] std::optional<SyzygyRootResult> probe_tablebase_root(
    const GameState& root, const MoveMetadataList& legal_moves,
    const SearchOptions& options, const SearchLimits& limits,
    const bool root_is_claimable_draw, const bool root_is_forced_draw) {
    // SyzygyProbeDepth is a minimum search depth. A declared depth limit is
    // compared against it directly; a time or node search has no declared
    // limit, so it is treated as unbounded and may probe (the search will pass
    // any requested probe depth it is given time for).
    const int probe_gate_depth = limits.depth.has_value() ? *limits.depth :
        std::numeric_limits<int>::max();
    // A ponder search cannot take the root fast path because it must not emit a
    // bestmove before stop/ponderhit. After an in-place conversion the search
    // continues from its warmed state without a fresh root probe; interior
    // probing, when enabled, is already active.
    if (!options.syzygy || options.multi_pv != 1 || options.analyse_mode ||
        limits.infinite || limits.ponder || limits.search_moves_specified ||
        root_is_claimable_draw || root_is_forced_draw ||
        !options.syzygy->allows_depth(probe_gate_depth)) {
        return std::nullopt;
    }
    std::vector<Move> allowed_moves;
    allowed_moves.reserve(legal_moves.size());
    for (const MoveMetadata& metadata : legal_moves) {
        allowed_moves.push_back(metadata.move);
    }
    return options.syzygy->probe_root(root, allowed_moves);
}

void publish_tablebase_root_result(RunnerContext& ctx,
                                   const SyzygyRootResult& tablebase_result) {
    ctx.result.best_move = tablebase_result.moves.front();
    ctx.result.pv = {*ctx.result.best_move};
    ctx.result.score_cp = tablebase_result.score.score_cp;
    ctx.result.mate = tablebase_result.score.mate;
    ctx.result.completed_depth = 1;
    ctx.result.stats.tbhits = 1;
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - ctx.started);
    SearchInfo info{1, ctx.result.score_cp, ctx.result.mate, 0, 0, elapsed,
                    {ctx.result.best_move.value()}, 0, 0, 0, 1, 1,
                    SearchInfo::Bound::exact, std::nullopt, Move::no_move(), 0};
    info.exact_wdl = syzygy_wdl_permill(tablebase_result.wdl);
    safely_report_info(ctx.sink, info);
}

[[nodiscard]] bool should_run_serial_driver(
    const SearchOptions& options, const TimeManager& time_manager,
    const MoveMetadataList& legal_moves, const bool root_is_claimable_draw,
    const bool root_is_forced_draw, const bool use_lazy_smp,
    const ShortSearchBudgetPolicy& budget) noexcept {
    if (use_lazy_smp || legal_moves.size() < 2) {
        return true;
    }
    if (options.multi_pv != 1) {
        return false;
    }
    return root_is_claimable_draw || root_is_forced_draw ||
        options.threads == 1 || time_manager.node_limit().has_value() ||
        (budget.short_tactical_budget && !budget.ultra_short_nonchecking_parallel);
}

class IterationProfiler {
public:
    IterationProfiler(const SearchContext& context, const SearchEventSink& sink,
                      const std::chrono::steady_clock::time_point started,
                      const std::chrono::milliseconds interval) noexcept
        : context_(context),
          sink_(sink),
          started_(started),
          interval_(interval),
          last_publish_(started) {}

    void publish(const bool completed, const bool force) {
        if (!sink_.on_profile || context_.profile_depth <= 0) {
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        if (!force && now - last_publish_ < interval_) {
            return;
        }
        try {
            SearchIterationProfile profile;
            profile.depth = context_.profile_depth;
            profile.completed = completed;
            profile.elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                now - started_);
            profile.iteration_nodes =
                context_.stats.nodes - context_.profile_iteration_start_nodes;
            profile.iteration_qnodes =
                context_.stats.qnodes - context_.profile_iteration_start_qnodes;
            profile.stats = context_.stats;
            profile.stats.elapsed = profile.elapsed;
            profile.qnodes_by_depth = context_.profile_qnodes_by_depth;
            profile.root_moves = context_.profile_root_moves;
            profile.current_root_move = context_.profile_current_root_move;
            profile.current_root_move_number = context_.profile_current_root_move_number;
            if (!profile.current_root_move.is_no_move()) {
                profile.current_root_move_nodes =
                    context_.stats.nodes - context_.profile_current_root_move_nodes;
                profile.current_root_move_qnodes =
                    context_.stats.qnodes - context_.profile_current_root_move_qnodes;
                profile.current_root_move_tt_hits =
                    context_.stats.tt_hits - context_.profile_current_root_move_tt_hits;
                profile.current_root_move_elapsed =
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        now - context_.profile_current_root_move_started);
                SearchRootMoveProfile partial;
                partial.pass = context_.profile_root_pass;
                partial.move_number = profile.current_root_move_number;
                partial.move = profile.current_root_move;
                partial.nodes = profile.current_root_move_nodes;
                partial.qnodes = profile.current_root_move_qnodes;
                partial.tt_hits = profile.current_root_move_tt_hits;
                partial.elapsed = profile.current_root_move_elapsed;
                partial.completed = false;
                profile.root_moves.push_back(partial);
            }
            sink_.on_profile(profile);
            last_publish_ = now;
            last_depth_ = profile.depth;
            last_completed_ = completed;
        } catch (...) {
            // Profile allocation and observers never alter search behavior.
        }
    }

    void flush_after_loop(const int completed_depth) {
        if (sink_.on_profile && context_.profile_depth > 0 &&
            (last_depth_ != context_.profile_depth ||
             (!last_completed_ && completed_depth >= context_.profile_depth))) {
            publish(completed_depth >= context_.profile_depth, true);
        }
    }

private:
    const SearchContext& context_;
    const SearchEventSink& sink_;
    std::chrono::steady_clock::time_point started_;
    std::chrono::milliseconds interval_;
    std::chrono::steady_clock::time_point last_publish_;
    int last_depth_ = 0;
    bool last_completed_ = false;
};

[[nodiscard]] bool apply_serial_pre_search_fallback(
    RunnerContext& ctx, SearchContext& context) {
    // Do not spend an ultra-short non-checking movetime in the emergency
    // evaluator before the first authoritative root iteration. The ordered
    // legal move remains the safety value if the clock expires, while a
    // completed iteration remains authoritative when it fits.
    if (ctx.budget.defer_nonchecking_short_fallback ||
        ctx.budget.ultra_short_checked_fallback) {
        return false;
    }
    if (ctx.budget.short_tactical_fallback && !ctx.budget.defer_expensive_short_fallback) {
        if (const auto fallback = ctx.overdue_fallback(
                ctx.legal_moves, &context.stats, false, true);
            fallback.has_value()) {
            apply_fallback_choice(
                ctx.result, *fallback, ctx.normalize_root_fallback_score(fallback->score));
            return true;
        }
        return false;
    }
    if (ctx.budget.short_search_fallback) {
        if (const auto fallback = first_safe_short_search_move(ctx.root, ctx.legal_moves);
            fallback.has_value()) {
            ctx.result.best_move = *fallback;
            ctx.result.pv = {*fallback};
            return true;
        }
    }
    return false;
}

void apply_serial_abort_fallback(RunnerContext& ctx, SearchContext& context,
                                 bool& used_short_fallback) {
    if (ctx.result.completed_depth != 0 || used_short_fallback) {
        return;
    }
    if (ctx.budget.defer_nonchecking_short_fallback) {
        if (const auto fallback = short_search_fallback_move(
                ctx.root, ctx.legal_moves, *ctx.evaluator, ctx.evaluator_mutex,
                &context.stats, ctx.budget.allow_deep_checked_fallback,
                &ctx.fallback_control, true, true);
            fallback.has_value()) {
            apply_fallback_choice(
                ctx.result, *fallback, ctx.normalize_root_fallback_score(fallback->score));
            used_short_fallback = true;
            return;
        }
    }
    if (ctx.budget.ultra_short_checked_fallback) {
        if (const auto fallback = short_search_fallback_move(
                ctx.root, ctx.legal_moves, *ctx.evaluator, ctx.evaluator_mutex,
                &context.stats, false, &ctx.fallback_control, true);
            fallback.has_value()) {
            apply_fallback_choice(
                ctx.result, *fallback, ctx.normalize_root_fallback_score(fallback->score));
            used_short_fallback = true;
            return;
        }
    }
    // An interrupted first iteration is never an authoritative tactical
    // result. Reject a partial root move that exposes an immediate checking
    // reply or broad checking horizon even when the root move list did not
    // contain a capture or direct check.
    const auto partial = context.best_completed_root_move(ctx.root, true);
    const MoveMetadata* const partial_metadata = partial.has_value() ?
        find_legal_move(ctx.legal_moves, partial->move) : nullptr;
    if (partial.has_value() && ctx.root.is_legal(partial->move) &&
        partial_metadata != nullptr &&
        !root_move_is_broad_quiet_check(ctx.root, *partial_metadata) &&
        !root_move_hangs_piece_in_one_ply(ctx.root, *partial_metadata)) {
        ctx.result.best_move = partial->move;
        ctx.result.pv = {partial->move};
        ctx.result.score_cp = partial->score;
    } else if (const auto fallback = first_safe_short_search_move(
                   ctx.root, ctx.legal_moves);
               fallback.has_value()) {
        ctx.result.best_move = *fallback;
        ctx.result.pv = {*fallback};
    }
}

[[nodiscard]] bool apply_serial_post_iteration_fallback(
    RunnerContext& ctx, SearchContext& context, int& score,
    PrincipalVariation& pv) {
    // The correction must also cover depth-two blind iterations in the timed
    // band: a cheaper fallback scan can flip should_start_next_iteration's
    // estimated-next-iteration guard and let a blind depth two publish a
    // poisoned capture.
    if ((!ctx.budget.short_tactical_fallback && !ctx.budget.defer_nonchecking_short_fallback) ||
        ctx.budget.defer_expensive_short_fallback ||
        ctx.result.completed_depth > 2 ||
        !completed_root_needs_short_fallback(
            ctx.root, ctx.legal_moves, ctx.result.best_move)) {
        return false;
    }
    // The iteration is complete, so preserve a bounded shallow safety
    // correction even if the hard clock has just fired. Do not re-enter the
    // recursive emergency scan after the deadline.
    const auto fallback = resolve_completed_root_fallback(
        ctx.root, ctx.legal_moves, ctx.result.best_move,
        ctx.overdue_fallback, &context.stats, *ctx.evaluator,
        ctx.evaluator_mutex, ctx.budget.allow_deep_checked_fallback,
        ctx.fallback_control);
    if (!fallback.has_value()) {
        return false;
    }
    const int fallback_score = ctx.normalize_root_fallback_score(fallback->score);
    apply_fallback_choice(ctx.result, *fallback, fallback_score);
    score = fallback_score;
    // Keep the protocol PV in lockstep with the corrected authoritative root
    // move so the following bestmove agrees with the final info line.
    pv = {};
    pv.moves[0] = fallback->move;
    pv.length = 1;
    return true;
}

void publish_serial_iteration_info(
    RunnerContext& ctx, const SearchContext& context, const int depth,
    const int score, const PrincipalVariation& pv, const bool root_authoritative,
    const std::chrono::milliseconds elapsed) {
    // Helpers run in parallel with the main thread, so the `info` stream
    // reports their live node traffic too; otherwise a threaded search looks
    // slower than it is.
    const LiveHelperCounters helpers = sample_live_helpers(ctx.lazy_pool.get());
    const std::uint64_t visited =
        context.stats.nodes + context.stats.qnodes + helpers.nodes + helpers.qnodes;
    SearchInfo info{depth, score, ctx.result.mate, visited,
                    compute_nps(visited, elapsed), elapsed, pv.to_vector(),
                    0, 0, 0, 1, 0, SearchInfo::Bound::exact, std::nullopt,
                    Move::no_move(), 0};
    populate_search_info_stats(info, context.stats, helpers);
    if (!root_authoritative) {
        // Selective root iterations carry a usable evaluation and PV without a
        // strict alpha-beta proof. Publish this iteration's own score as an
        // estimate (unmarked in UCI, no WDL) instead of carrying forward an
        // earlier depth's proven score, which freezes shallow scores across
        // deeper plies and can hide forced mates discovered later.
        info.bound = SearchInfo::Bound::estimate;
    }
    ctx.session->note_completed_depth(depth);
    publish_iteration_lines(ctx.sink, ctx.interim_state, std::vector<SearchInfo>{info});
}

struct DriverIterationTracker {
    std::optional<int> previous_score;
    std::int64_t aspiration_mean_squared_score = 0;
    std::chrono::milliseconds previous_report_elapsed{0};
    std::uint64_t previous_report_visited = 0;

    void observe_completed_iteration(
        RunnerContext& ctx,
        const int depth,
        const std::chrono::milliseconds elapsed,
        const std::uint64_t total_visited,
        const std::uint64_t best_move_iteration_nodes,
        const int searched_iteration_score,
        const int current_score,
        const bool searched_best_move_changed,
        const bool had_completed_iteration,
        const std::optional<Move> previous_best_move,
        const bool bounded_fallback_result,
        const bool aspiration_researched) noexcept {
        const int observation_score =
            bounded_fallback_result ? searched_iteration_score : current_score;
        const std::uint64_t iteration_visited =
            total_visited >= previous_report_visited ?
                total_visited - previous_report_visited : total_visited;
        previous_report_visited = total_visited;
        const auto iteration_elapsed = std::max(
            std::chrono::milliseconds{1}, elapsed - previous_report_elapsed);
        ctx.time_manager.observe_iteration(SearchIterationObservation{
            depth,
            observation_score,
            bounded_fallback_result ? searched_best_move_changed :
                (had_completed_iteration && previous_best_move != ctx.result.best_move),
            false,
            aspiration_researched,
            iteration_visited,
            best_move_iteration_nodes,
            iteration_elapsed});
        ctx.result.timing = ctx.time_manager.diagnostics();
        update_aspiration_history(
            previous_score, aspiration_mean_squared_score,
            observation_score, bounded_fallback_result,
            ctx.root_is_forced_draw);
        previous_report_elapsed = elapsed;
    }
};

struct SerialIterationOutcome {
    int score = 0;
    bool root_authoritative = false;
    bool aspiration_researched = false;
};

[[nodiscard]] SerialIterationOutcome run_serial_aspiration_loop(
    RunnerContext& ctx, SearchContext& context, const int depth,
    const DriverIterationTracker& tracker, PrincipalVariation& pv) {
    SerialIterationOutcome outcome;
    AspirationState aspiration = SearchPolicy::begin_aspiration(
        depth, tracker.previous_score.has_value(),
        tracker.previous_score.value_or(0), tracker.aspiration_mean_squared_score);
    const bool adjust_fail_high_depth =
        !ctx.limits.depth.has_value() && depth >= 8;
    for (;;) {
        const int attempt_depth = adjust_fail_high_depth ?
            std::max(7, depth - std::min(2, aspiration.failed_high_count)) : depth;
        outcome.score = context.negamax(
            ctx.root, attempt_depth, aspiration.alpha, aspiration.beta, 0, pv,
            std::nullopt, true, kMaximumCheckExtensionsPerPath,
            Move::no_move(), nullptr, nullptr, &outcome.root_authoritative);
        if (context.aborted) {
            break;
        }
        const bool failed_low = aspiration.active &&
            outcome.score <= aspiration.alpha && aspiration.alpha > -kInfinity;
        const bool failed_high = aspiration.active &&
            outcome.score >= aspiration.beta && aspiration.beta < kInfinity;
        if (!SearchPolicy::step_aspiration(
                aspiration, failed_low, failed_high, outcome.score, true)) {
            break;
        }
        outcome.aspiration_researched = true;
        ++context.stats.aspiration_researches;
        if (failed_high && pv.length > 0) {
            context.root_move_hint = pv.moves[0];
        }
        pv = {};
    }
    return outcome;
}

[[nodiscard]] std::uint64_t lookup_root_move_visited_nodes(
    const SearchContext& context, const std::optional<Move> best_move) noexcept {
    if (!best_move.has_value()) {
        return 0;
    }
    for (std::size_t index = 0; index < context.root_move_score_count; ++index) {
        if (context.root_move_scores[index].move == *best_move) {
            return context.root_move_scores[index].visited_nodes;
        }
    }
    return 0;
}

[[nodiscard]] bool should_begin_driver_iteration(
    RunnerContext& ctx, SearchContext& context, const int depth,
    int& maximum_depth, bool& unbounded) noexcept {
    ctx.apply_ponderhit_conversion(context, maximum_depth, unbounded);
    if (!unbounded && depth > maximum_depth) {
        return false;
    }
    // Always allow depth 1 to start on a positive budget (including 1 ms clock
    // emergencies): `should_start_next_iteration(1 ms)` uses strict `<`
    // (`0 + 1 < 1 == false`), which previously skipped depth 1 with 0 nodes
    // searched and fell back to unsearched move ordering.
    if (depth == 1 && ctx.result.completed_depth == 0) {
        const auto budget = ctx.time_manager.time_budget();
        if (!budget.has_value() || *budget > std::chrono::milliseconds::zero()) {
            return true;
        }
    }
    // Let the deadline trim the last iteration instead of a 2x cost
    // estimate: a partially searched deeper root can already contain a
    // better move, which is adopted on interruption below.
    if (!unbounded && !ctx.time_manager.should_start_next_iteration(
            std::chrono::milliseconds{1})) {
        return false;
    }
    return true;
}

void configure_serial_context(RunnerContext& ctx, SearchContext& context,
                              int& in_flight_depth, PrincipalVariation& pv,
                              IterationProfiler& profiler) {
    context.profile_enabled = static_cast<bool>(ctx.sink.on_profile);
    if (ctx.options.interim_report_interval.count() > 0) {
        // Interim progress publisher for long iterations. Only this
        // runner-thread context gets the probe; LazySMP helpers and
        // root-parallel workers never publish protocol output.
        context.progress_probe = [&context, &ctx, &in_flight_depth, &pv, &profiler,
                                  interval = ctx.options.interim_report_interval] {
            std::uint64_t live = context.stats.nodes + context.stats.qnodes;
            if (ctx.lazy_pool != nullptr) {
                live += ctx.lazy_pool->live_nodes() + ctx.lazy_pool->live_qnodes();
            }
            maybe_publish_interim(
                ctx.sink, ctx.interim_state, live, in_flight_depth, &pv, interval);
            if (ctx.sink.on_profile) {
                profiler.publish(false, false);
            }
        };
    }

    if (ctx.lazy_pool == nullptr) {
        // Prefer the exclusive session pin when no other search is live on the
        // same SearchService; if an overlapping SearchHandle already holds the
        // debug exclusive claim (e.g., SearchHandle move-assignment or
        // simultaneous handles), fall back cleanly to the shared lockless
        // session pin.
        if (!context.table_access.try_set_exclusive()) {
            context.table_access.set_session_pin(true);
        }
    } else {
        // Shared LazySMP session: pin a hazard slot once and refresh on resize
        // inside poll_clock_slow() so the main thread avoids per-node seq_cst
        // hazard-slot fences while helpers share TT.
        context.table_access.set_session_pin(true);
    }

    context.allow_root_forcing_extension =
        (ctx.limits.depth.has_value() && *ctx.limits.depth == 1) ||
        ctx.budget.requested_short_timed_fallback ||
        (ctx.limits.movetime.has_value() &&
         *ctx.limits.movetime < kShortTimedFallbackMinimum && !ctx.root.in_check());
}

void run_serial_driver(RunnerContext& ctx) {
    SearchOrderingPool::Lease ordering_lease;
    if (ctx.ordering_pool != nullptr) {
        ordering_lease = ctx.ordering_pool->acquire();
    }
    EvaluatorWorkerPool::Lease eval_worker_lease;
    if (ctx.eval_worker_pool != nullptr) {
        eval_worker_lease = ctx.eval_worker_pool->acquire(*ctx.evaluator);
    }
    auto context_storage = std::make_unique<SearchContext>(
        *ctx.evaluator, *ctx.table, ctx.time_manager, ctx.session->stop_requested(),
        nullptr, ctx.evaluator_mutex, &ctx.legal_moves, true,
        ctx.options.quiet_history_side_hook, ctx.tablebase_binding, ctx.root_side,
        ctx.options.contempt_cp, ordering_lease.tables.get(), eval_worker_lease.worker.get());
    SearchContext& context = *context_storage;

    // The loop below records the depth and principal variation being searched
    // so interim publications can report the in-flight iteration instead of
    // only the last completed one.
    int in_flight_depth = 0;
    PrincipalVariation pv;
    IterationProfiler profiler(
        context, ctx.sink, ctx.started, ctx.options.interim_report_interval);
    configure_serial_context(ctx, context, in_flight_depth, pv, profiler);

    context.ordering.order(ctx.root, ctx.legal_moves, std::nullopt, 0);
    ctx.result.best_move = ctx.legal_moves.front().move;
    bool used_short_fallback = apply_serial_pre_search_fallback(ctx, context);

    int maximum_depth = initial_maximum_depth(ctx.limits);
    bool unbounded = ctx.limits.infinite || ctx.limits.ponder;
    DriverIterationTracker tracker;

    if (ctx.limits.ponder) {
        context.ponderhit_signal = &ctx.session->ponderhit_requested();
        context.ponderhit_probe = [&ctx, &context, &maximum_depth, &unbounded]() -> bool {
            if (!ctx.limits.ponder || !ctx.session->ponderhit_pending()) {
                return false;
            }
            ctx.apply_ponderhit_conversion(context, maximum_depth, unbounded);
            if (!unbounded && ctx.result.completed_depth > 0) {
                if (ctx.result.completed_depth >= maximum_depth ||
                    ctx.time_manager.should_stop_after_iteration() ||
                    !ctx.time_manager.should_start_next_iteration(
                        std::chrono::milliseconds{1})) {
                    return true;
                }
            }
            return ctx.time_manager.should_stop(context.visited_nodes());
        };
    }

    for (int depth = 1;; depth = depth < maximum_depth ? depth + 1 : maximum_depth) {
        in_flight_depth = depth;
        pv.clear();
        if (!should_begin_driver_iteration(ctx, context, depth, maximum_depth, unbounded) ||
            context.interrupted()) {
            apply_serial_abort_fallback(ctx, context, used_short_fallback);
            break;
        }
        if (ctx.lazy_pool) {
            ctx.lazy_pool->publish_depth(depth);
        }

        context.begin_profile_iteration(depth);
        const std::optional<Move> previous_best_move = ctx.result.best_move;
        const bool had_completed_iteration = ctx.result.completed_depth > 0;
        context.root_move_hint =
            had_completed_iteration ? ctx.result.best_move : std::nullopt;
        if (ctx.result.best_move.has_value()) {
            // Retain the previous principal move explicitly even when the TT
            // entry was displaced by a shallow verification or a hash resize.
            context.ordering.order(ctx.root, ctx.legal_moves, ctx.result.best_move, 0);
        }

        SerialIterationOutcome outcome =
            run_serial_aspiration_loop(ctx, context, depth, tracker, pv);
        int score = outcome.score;
        bool root_authoritative = outcome.root_authoritative;

        const bool helper_failed = ctx.lazy_pool != nullptr && ctx.lazy_pool->failed();
        if (context.aborted || helper_failed) {
            if (helper_failed) {
                ctx.result.failed = true;
                ctx.result.failure_reason = SearchFailureReason::helper_failed;
            }
            apply_serial_abort_fallback(ctx, context, used_short_fallback);
            profiler.publish(false, true);
            break;
        }

        // Publication requires a complete root-score coverage plus a valid PV.
        // Strict provenance is tracked separately through `root_authoritative`
        // and only gates aspiration seeding and proof-sensitive metadata.
        if (!context.root_result_complete(pv)) {
            profiler.publish(false, true);
            if (depth >= maximum_depth || ctx.root_is_forced_draw ||
                ctx.time_manager.should_stop_after_iteration()) {
                break;
            }
            continue;
        }

        ctx.result.completed_depth = depth;
        ctx.result.score_cp = score;
        ctx.result.mate = mate_from_score(score);
        if (pv.length > 0) {
            ctx.result.best_move = pv.moves[0];
            ctx.result.pv = pv.to_vector();
        }
        const int searched_iteration_score = score;
        const bool searched_best_move_changed = had_completed_iteration &&
            previous_best_move != ctx.result.best_move;
        bool bounded_fallback_result =
            apply_serial_post_iteration_fallback(ctx, context, score, pv);
        const std::uint64_t best_move_iteration_nodes =
            lookup_root_move_visited_nodes(context, ctx.result.best_move);

        // Selective root checks below may run another negamax call, refreshing
        // the context's root-score scratch buffer. Preserve the completed
        // full-width scores before any such check.
        std::vector<SearchContext::RootMoveScore> root_score_snapshot;
        if (ctx.limits.depth.has_value() &&
            (depth == kRootShallowConfirmationDepth || depth == kRootSelectiveDepth) &&
            context.root_move_score_count != 0) {
            root_score_snapshot.assign(
                context.root_move_scores.begin(),
                context.root_move_scores.begin() + context.root_move_score_count);
        }
        SerialRootConfirmationState confirmation_state{
            ctx.limits, ctx.root, ctx.legal_moves, root_score_snapshot, depth,
            context, ctx.result, score, pv, bounded_fallback_result,
            root_authoritative};
        run_shallow_root_confirmations(confirmation_state);

        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - ctx.started);
        publish_serial_iteration_info(
            ctx, context, depth, score, pv, root_authoritative, elapsed);
        profiler.publish(true, true);

        tracker.observe_completed_iteration(
            ctx, depth, elapsed, context.stats.nodes + context.stats.qnodes,
            best_move_iteration_nodes, searched_iteration_score, score,
            searched_best_move_changed, had_completed_iteration, previous_best_move,
            bounded_fallback_result, outcome.aspiration_researched);

        if (depth >= maximum_depth || ctx.time_manager.should_stop_after_iteration()) {
            break;
        }
    }

    ctx.result.stats = context.stats;
    profiler.flush_after_loop(ctx.result.completed_depth);
}

[[nodiscard]] RootScheduleRecord* find_schedule_record(
    std::vector<RootScheduleRecord>& schedule, const Move move) noexcept {
    const auto it = std::ranges::find(schedule, move, &RootScheduleRecord::move);
    return it == schedule.end() ? nullptr : &*it;
}

struct ParallelRootProvenance {
    bool authoritative = false;
    bool publishable = false;
};

[[nodiscard]] ParallelRootProvenance evaluate_parallel_root_provenance(
    const std::vector<RootLine>& lines,
    const std::vector<std::size_t>& ranked_indices) noexcept {
    const bool complete_root_coverage = std::ranges::all_of(
        lines, [](const RootLine& line) { return line.searched; });
    const bool has_exact_incumbent =
        !ranked_indices.empty() && lines[ranked_indices.front()].exact;
    const int exact_incumbent_score =
        has_exact_incumbent ? lines[ranked_indices.front()].score : -kInfinity;
    const bool root_lines_have_safe_provenance = complete_root_coverage &&
        std::ranges::all_of(lines,
                            [has_exact_incumbent, exact_incumbent_score](const RootLine& line) {
            return line.exact || line.safe_upper_bound ||
                (has_exact_incumbent && line.selective_bound &&
                 line.selective_upper_bound && line.score <= exact_incumbent_score);
        });
    // Publication mirrors the serial path: any complete root pass with a valid
    // ranked PV advances the published iteration. Strict provenance is reserved
    // for `authoritative`, which alone gates proof-sensitive metadata.
    const bool publishable = complete_root_coverage && !ranked_indices.empty() &&
        lines[ranked_indices.front()].completed &&
        lines[ranked_indices.front()].pv.length > 0;
    return ParallelRootProvenance{
        root_lines_have_safe_provenance && has_exact_incumbent, publishable};
}

[[nodiscard]] bool apply_parallel_pre_search_fallback(
    RunnerContext& ctx, SearchContext& root_context,
    const MoveMetadataList& parallel_moves) {
    if (ctx.budget.defer_nonchecking_short_fallback) {
        return false;
    }
    if (ctx.budget.short_tactical_fallback && !ctx.budget.defer_expensive_short_fallback) {
        if (const auto fallback = ctx.overdue_fallback(
                parallel_moves, &root_context.stats, false, true);
            fallback.has_value()) {
            apply_fallback_choice(
                ctx.result, *fallback, ctx.normalize_root_fallback_score(fallback->score));
            return true;
        }
        return false;
    }
    if (ctx.budget.short_search_fallback) {
        if (const auto fallback = first_safe_short_search_move(ctx.root, parallel_moves);
            fallback.has_value()) {
            ctx.result.best_move = *fallback;
            ctx.result.pv = {*fallback};
            return true;
        }
    }
    return false;
}

void schedule_parallel_root_moves(
    RunnerContext& ctx, SearchContext& root_context,
    detail::SearchMoveOrdering& root_ordering, const int depth,
    const bool used_short_fallback, MoveMetadataList& parallel_moves,
    std::vector<RootScheduleRecord>& root_schedule,
    std::vector<const RootScheduleRecord*>& move_records,
    std::vector<std::size_t>& schedule_indices,
    std::vector<std::size_t>& stable_root_indices,
    std::vector<int>& move_previous_scores,
    std::vector<bool>& move_has_previous) {
    std::optional<Move> tt_move;
    if (const auto entry = ctx.table_access.probe(ctx.root_tt_key, 0);
        entry.has_value()) {
        ++root_context.stats.tt_hits;
        if (!entry->best_move.is_no_move()) {
            tt_move = entry->best_move;
        }
    }
    // The previous completed root PV is the authoritative iterative-deepening
    // hint. A TT move can come from a displaced/partial worker and must not
    // displace the completed result at the root.
    if (ctx.result.completed_depth > 0 && ctx.result.best_move.has_value()) {
        tt_move = ctx.result.best_move;
    }
    root_ordering.order(ctx.root, parallel_moves, tt_move, 0);
    // Keep the abort-safe fallback in step with the ordering: an interrupted
    // first iteration must answer with the best-ordered move, never with the
    // generation-order head, while already completed iterations keep their
    // published move untouched.
    if (ctx.result.completed_depth == 0 && !used_short_fallback &&
        !parallel_moves.empty()) {
        ctx.result.best_move = parallel_moves.front().move;
        ctx.result.pv = {*ctx.result.best_move};
    }

    move_records.resize(parallel_moves.size());
    for (std::size_t index = 0; index < parallel_moves.size(); ++index) {
        move_records[index] = find_schedule_record(root_schedule, parallel_moves[index].move);
    }
    if (depth > 1) {
        schedule_indices.resize(parallel_moves.size());
        for (std::size_t index = 0; index < parallel_moves.size(); ++index) {
            schedule_indices[index] = index;
        }
        std::ranges::stable_sort(
            schedule_indices,
            [&parallel_moves, &tt_move, &move_records](
                const std::size_t left, const std::size_t right) {
                const bool left_tt =
                    tt_move.has_value() && parallel_moves[left].move == *tt_move;
                const bool right_tt =
                    tt_move.has_value() && parallel_moves[right].move == *tt_move;
                if (left_tt != right_tt) {
                    return left_tt;
                }
                const RootScheduleRecord* left_record = move_records[left];
                const RootScheduleRecord* right_record = move_records[right];
                const bool left_scored =
                    left_record != nullptr && left_record->has_previous_score;
                const bool right_scored =
                    right_record != nullptr && right_record->has_previous_score;
                if (left_scored != right_scored) {
                    return left_scored;
                }
                const bool left_exact = left_scored && left_record->previous_exact;
                const bool right_exact = right_scored && right_record->previous_exact;
                if (left_exact != right_exact) {
                    return left_exact;
                }
                if (left_scored && right_scored &&
                    left_record->previous_score != right_record->previous_score) {
                    return left_record->previous_score > right_record->previous_score;
                }
                const std::size_t left_stable =
                    left_record != nullptr ? left_record->stable_index : left;
                const std::size_t right_stable =
                    right_record != nullptr ? right_record->stable_index : right;
                return left_stable < right_stable;
            });

        MoveMetadataList scheduled_moves;
        for (const std::size_t index : schedule_indices) {
            (void)scheduled_moves.push_back(parallel_moves[index]);
        }
        parallel_moves = scheduled_moves;
        for (std::size_t index = 0; index < parallel_moves.size(); ++index) {
            move_records[index] =
                find_schedule_record(root_schedule, parallel_moves[index].move);
        }
    }

    stable_root_indices.resize(parallel_moves.size());
    move_previous_scores.assign(parallel_moves.size(), 0);
    move_has_previous.assign(parallel_moves.size(), false);
    for (std::size_t index = 0; index < parallel_moves.size(); ++index) {
        const RootScheduleRecord* record = move_records[index];
        stable_root_indices[index] =
            record != nullptr ? record->stable_index : index;
        if (record != nullptr && record->has_previous_score) {
            move_previous_scores[index] = record->previous_score;
            move_has_previous[index] = true;
        }
    }
}

void apply_parallel_abort_fallback(
    RunnerContext& ctx, SearchContext& root_context,
    const MoveMetadataList& parallel_moves, const std::vector<RootLine>& lines,
    SearchStats& iteration_stats, SearchStats& total_stats,
    bool& used_short_fallback) {
    if (ctx.result.completed_depth == 0 && !used_short_fallback &&
        ctx.budget.defer_nonchecking_short_fallback) {
        if (const auto fallback =
                ctx.overdue_fallback(parallel_moves, &root_context.stats);
            fallback.has_value()) {
            apply_fallback_choice(
                ctx.result, *fallback, ctx.normalize_root_fallback_score(fallback->score));
            used_short_fallback = true;
        }
    }
    accumulate_stats(iteration_stats, root_context.stats);
    accumulate_stats(total_stats, iteration_stats);

    const std::vector<std::size_t> partial_ranked_indices =
        RootCoordinator::rank(lines);
    const auto safe_partial = used_short_fallback ?
        partial_ranked_indices.end() :
        std::ranges::find_if(
            partial_ranked_indices,
            [&lines, &parallel_moves, &ctx](const std::size_t index) {
                return index < parallel_moves.size() && lines[index].exact &&
                    !root_move_exposes_immediate_check(ctx.root, parallel_moves[index]) &&
                    !root_move_is_broad_quiet_check(ctx.root, parallel_moves[index]) &&
                    !root_move_hangs_piece_in_one_ply(ctx.root, parallel_moves[index]);
            });
    if (ctx.result.completed_depth == 0 &&
        safe_partial != partial_ranked_indices.end()) {
        const RootLine& partial_best = lines[*safe_partial];
        ctx.result.score_cp = partial_best.score;
        ctx.result.mate = mate_from_score(partial_best.score);
        if (partial_best.pv.length > 0) {
            ctx.result.best_move = partial_best.pv.moves[0];
            ctx.result.pv = partial_best.pv.to_vector();
        }
    } else if (ctx.result.completed_depth == 0 && !used_short_fallback) {
        // An interrupted first iteration is never an authoritative tactical
        // result, and the root lines did not produce a safe exact one either.
        // Fall back to the same last-resort safety scan the serial driver uses.
        if (const auto fallback = first_safe_short_search_move(ctx.root, parallel_moves);
            fallback.has_value()) {
            ctx.result.best_move = *fallback;
            ctx.result.pv = {*fallback};
        }
    }
}

struct ParallelSelectiveState {
    std::optional<std::vector<RootLine>> pre_selective_lines;
    bool needs_nominal_root_refresh = false;

    void snapshot(const std::vector<RootLine>& lines) {
        if (!pre_selective_lines.has_value()) {
            pre_selective_lines = lines;
        }
    }
};

void confirm_parallel_quiet_forcing(
    RunnerContext& ctx, SearchContext& root_context, const int depth,
    const MoveMetadataList& parallel_moves, std::vector<RootLine>& lines,
    std::vector<std::size_t>& ranked_indices, ParallelSelectiveState& selective) {
    const bool diagnostic_fixed_depth_selective =
        ctx.limits.depth.has_value() && depth == kRootSelectiveDepth;
    const bool short_timed_selective =
        ctx.limits.movetime.has_value() &&
        ((*ctx.limits.movetime >= kShortTimedFallbackMinimum &&
          *ctx.limits.movetime <= kShortTimedSerialThreshold) ||
         (*ctx.limits.movetime < kShortTimedFallbackMinimum && !ctx.root.in_check())) &&
        depth + 1 == kRootSelectiveDepth;
    if ((!diagnostic_fixed_depth_selective && !short_timed_selective) ||
        ctx.time_manager.should_stop(root_context.visited_nodes()) ||
        ranked_indices.empty()) {
        return;
    }

    const std::size_t best_candidate_index = ranked_indices.front();
    const RootLine& shallow_best = lines[best_candidate_index];
    const MoveMetadata& best_metadata = parallel_moves[best_candidate_index];
    if (!is_quiet_non_checking_move(best_metadata) ||
        mate_from_score(shallow_best.score).has_value()) {
        return;
    }

    const PositionFeatures root_features = ctx.root.position_features();
    std::array<std::pair<std::size_t, MoveMetadata>, 3> candidates{};
    std::size_t candidate_count = 0;
    for (const std::size_t candidate_index : ranked_indices) {
        if (candidate_index == best_candidate_index ||
            lines[candidate_index].score < shallow_best.score - kRootSelectiveMargin ||
            !lines[candidate_index].completed) {
            continue;
        }
        const MoveMetadata& metadata = parallel_moves[candidate_index];
        if (!is_quiet_non_checking_move(metadata) ||
            !ctx.root.make_search_move(metadata)) {
            continue;
        }
        QuietForcingAfterView after_view;
        build_quiet_forcing_after_view(ctx.root, root_features.side_to_move, after_view);
        const bool forcing = quiet_move_is_forcing(
            root_features, ctx.root, after_view, metadata);
        (void)ctx.root.unmake_move();
        if (!forcing) {
            continue;
        }
        candidates[candidate_count++] = {candidate_index, metadata};
        if (candidate_count == candidates.size()) {
            break;
        }
    }

    for (std::size_t idx = 0; idx < candidate_count; ++idx) {
        const auto& [candidate_index, metadata] = candidates[idx];
        if (ctx.time_manager.should_stop(root_context.visited_nodes())) {
            break;
        }
        ++root_context.stats.root_selective_candidates;
        const SearchContext::RootVerification verification =
            root_context.selectively_research_root_move(ctx.root, metadata, depth + 1);
        if (root_context.aborted) {
            break;
        }
        if (verification.authoritative &&
            verification.score > shallow_best.score + kRootSelectiveImprovement) {
            ++root_context.stats.root_selective_researches;
            selective.snapshot(lines);
            apply_verified_root_line(lines[candidate_index], verification);
            selective.needs_nominal_root_refresh = true;
            ranked_indices = RootCoordinator::rank(lines);
            break;
        }
    }
}

void confirm_parallel_depth_one_forcing(
    RunnerContext& ctx, SearchContext& root_context, const int depth,
    const MoveMetadataList& parallel_moves, std::vector<RootLine>& lines,
    std::vector<std::size_t>& ranked_indices, ParallelSelectiveState& selective) {
    if (!ctx.limits.depth.has_value() || depth != 1 || root_context.aborted ||
        ctx.time_manager.should_stop(root_context.visited_nodes()) ||
        ranked_indices.empty()) {
        return;
    }

    const std::size_t best_candidate_index = ranked_indices.front();
    const RootLine& shallow_best = lines[best_candidate_index];
    const MoveMetadata& best_metadata = parallel_moves[best_candidate_index];
    if (!is_quiet_non_checking_move(best_metadata) ||
        mate_from_score(shallow_best.score).has_value()) {
        return;
    }

    std::array<std::pair<std::size_t, MoveMetadata>, 3> candidates{};
    std::size_t candidate_count = 0;
    for (const std::size_t candidate_index : ranked_indices) {
        if (candidate_index == best_candidate_index ||
            lines[candidate_index].score < shallow_best.score - kRootSelectiveMargin ||
            !lines[candidate_index].completed ||
            !is_forcing_move(parallel_moves[candidate_index])) {
            continue;
        }
        candidates[candidate_count++] = {candidate_index, parallel_moves[candidate_index]};
        if (candidate_count == candidates.size()) {
            break;
        }
    }
    if (candidate_count == 0) {
        return;
    }

    ++root_context.stats.root_selective_candidates;
    const SearchContext::RootVerification incumbent_verification =
        root_context.selectively_research_root_move(ctx.root, best_metadata, depth + 1);
    if (root_context.aborted || !incumbent_verification.authoritative) {
        return;
    }

    const int shallow_best_score = shallow_best.score;
    int confirmed_score = incumbent_verification.score;
    std::size_t confirmed_index = best_candidate_index;
    selective.snapshot(lines);
    apply_verified_root_line(lines[best_candidate_index], incumbent_verification);
    selective.needs_nominal_root_refresh = true;

    for (std::size_t idx = 0; idx < candidate_count; ++idx) {
        const auto& [candidate_index, metadata] = candidates[idx];
        ++root_context.stats.root_selective_candidates;
        const SearchContext::RootVerification verification =
            root_context.selectively_research_root_move(ctx.root, metadata, depth + 1);
        if (root_context.aborted) {
            break;
        }
        if (!verification.authoritative) {
            continue;
        }
        apply_verified_root_line(lines[candidate_index], verification);
        if (verification.score > confirmed_score) {
            confirmed_score = verification.score;
            confirmed_index = candidate_index;
        }
    }
    if (!root_context.aborted) {
        if (confirmed_index != best_candidate_index ||
            confirmed_score != shallow_best_score) {
            ++root_context.stats.root_selective_researches;
        }
        ranked_indices = RootCoordinator::rank(lines);
    }
}

void refresh_parallel_nominal_root(
    RunnerContext& ctx, SearchContext& root_context, const int depth,
    const MoveMetadataList& parallel_moves, std::vector<RootLine>& lines,
    std::vector<std::size_t>& ranked_indices, const ParallelSelectiveState& selective) {
    if (!selective.needs_nominal_root_refresh) {
        return;
    }
    bool nominal_refresh_completed = false;
    if (!root_context.aborted &&
        !ctx.time_manager.should_stop(root_context.visited_nodes()) &&
        !ranked_indices.empty()) {
        const std::size_t selected_index = ranked_indices.front();
        if (selected_index < parallel_moves.size()) {
            ++root_context.stats.root_selective_candidates;
            const SearchContext::RootVerification verification =
                root_context.selectively_research_root_move(
                    ctx.root, parallel_moves[selected_index], depth);
            if (!root_context.aborted && verification.authoritative) {
                apply_verified_root_line(lines[selected_index], verification);
                nominal_refresh_completed = true;
                if (selective.pre_selective_lines.has_value()) {
                    // Keep only the selected candidate's nominal-depth refresh;
                    // restoring the other lines prevents mixed-horizon scores
                    // from entering ranking, MultiPV publication, or scheduling.
                    const RootLine nominal_line = lines[selected_index];
                    lines = *selective.pre_selective_lines;
                    lines[selected_index] = nominal_line;
                    ranked_indices = RootCoordinator::rank(lines);
                }
            }
        }
    }
    if (!nominal_refresh_completed && selective.pre_selective_lines.has_value()) {
        lines = *selective.pre_selective_lines;
        ranked_indices = RootCoordinator::rank(lines);
    }
}

void run_parallel_selective_confirmations(
    RunnerContext& ctx, SearchContext& root_context, const int depth,
    const bool multi_pv, const MoveMetadataList& parallel_moves,
    std::vector<RootLine>& lines, std::vector<std::size_t>& ranked_indices) {
    if (multi_pv || ctx.limits.search_moves_specified || root_context.aborted) {
        return;
    }
    // Fixed-depth threaded confirmations deliberately look one or two plies
    // deeper to choose a candidate. Retain the ordinary root lines until the
    // selected move is refreshed at the requested horizon so deeper scores are
    // never published under a shallower completed depth.
    ParallelSelectiveState selective;
    confirm_parallel_quiet_forcing(
        ctx, root_context, depth, parallel_moves, lines, ranked_indices, selective);
    confirm_parallel_depth_one_forcing(
        ctx, root_context, depth, parallel_moves, lines, ranked_indices, selective);
    refresh_parallel_nominal_root(
        ctx, root_context, depth, parallel_moves, lines, ranked_indices, selective);
}

[[nodiscard]] bool apply_parallel_post_iteration_fallback(
    RunnerContext& ctx, SearchContext& root_context,
    const bool authoritative_root_iteration, const bool multi_pv,
    const MoveMetadataList& parallel_moves, std::vector<RootLine>& lines,
    const std::vector<std::size_t>& ranked_indices,
    std::vector<RootScheduleRecord>& root_schedule) {
    if (!authoritative_root_iteration || multi_pv ||
        (!ctx.budget.short_tactical_fallback && !ctx.budget.defer_nonchecking_short_fallback) ||
        ctx.budget.defer_expensive_short_fallback ||
        ctx.result.completed_depth > 2 ||
        !completed_root_needs_short_fallback(
            ctx.root, parallel_moves, ctx.result.best_move)) {
        return false;
    }
    const auto fallback = resolve_completed_root_fallback(
        ctx.root, parallel_moves, ctx.result.best_move,
        ctx.overdue_fallback, &root_context.stats, *ctx.evaluator,
        ctx.evaluator_mutex, ctx.budget.allow_deep_checked_fallback,
        ctx.fallback_control);
    if (!fallback.has_value()) {
        return false;
    }

    const int fallback_score = ctx.normalize_root_fallback_score(fallback->score);
    const std::optional<Move> superseded_move = ctx.result.best_move;
    apply_fallback_choice(ctx.result, *fallback, fallback_score);

    // Replace the ranked root line as well so the info stream cannot publish a
    // PV for the superseded move before bestmove.
    if (!ranked_indices.empty()) {
        RootLine& corrected_line = lines[ranked_indices.front()];
        corrected_line.score = fallback_score;
        corrected_line.exact = false;
        corrected_line.selective_bound = false;
        corrected_line.safe_upper_bound = false;
        corrected_line.selective_upper_bound = false;
        corrected_line.pv = {};
        corrected_line.pv.moves[0] = fallback->move;
        corrected_line.pv.length = 1;
    }
    if (RootScheduleRecord* record = find_schedule_record(root_schedule, fallback->move);
        record != nullptr) {
        record->previous_score = fallback_score;
        record->has_previous_score = true;
        record->previous_exact = false;
    }
    if (superseded_move.has_value() && *superseded_move != fallback->move) {
        if (RootScheduleRecord* record =
                find_schedule_record(root_schedule, *superseded_move);
            record != nullptr) {
            record->previous_score = -kInfinity;
            record->has_previous_score = false;
            record->previous_exact = false;
        }
    }
    return true;
}

[[nodiscard]] std::uint64_t publish_parallel_iteration_lines(
    RunnerContext& ctx, const int depth, const bool multi_pv,
    const bool authoritative_root_iteration, const SearchStats& total_stats,
    const std::vector<RootLine>& lines,
    const std::vector<std::size_t>& ranked_indices,
    const std::chrono::milliseconds elapsed) {
    const LiveHelperCounters helpers = sample_live_helpers(ctx.lazy_pool.get());
    const std::uint64_t visited =
        total_stats.nodes + total_stats.qnodes + helpers.nodes + helpers.qnodes;
    const std::uint64_t nps = compute_nps(visited, elapsed);
    const std::size_t line_count = multi_pv ?
        std::min(ctx.options.multi_pv, ranked_indices.size()) : std::size_t{1};
    std::vector<SearchInfo> iteration_lines;
    iteration_lines.reserve(line_count);
    for (std::size_t rank = 0; rank < line_count; ++rank) {
        const RootLine& line = lines[ranked_indices[rank]];
        SearchInfo info{depth, line.score, mate_from_score(line.score), visited,
                        nps, elapsed, line.pv.to_vector(), 0, 0, 0, 1, 0,
                        SearchInfo::Bound::exact, std::nullopt, Move::no_move(), 0};
        populate_search_info_stats(info, total_stats, helpers);
        info.multipv = static_cast<int>(rank + 1);
        if (!authoritative_root_iteration) {
            // Mirror the serial path: publish each ranked move's current-depth
            // score as an estimate so MultiPV ranks stay monotonically ordered
            // and never carry forward stale shallow scores.
            info.bound = SearchInfo::Bound::estimate;
        }
        iteration_lines.push_back(info);
    }
    ctx.session->note_completed_depth(depth);
    publish_iteration_lines(ctx.sink, ctx.interim_state, std::move(iteration_lines));
    return visited;
}

struct ParallelAspirationOutcome {
    bool aborted = false;
    bool aspiration_researched = false;
};

[[nodiscard]] ParallelAspirationOutcome run_parallel_aspiration_loop(
    RunnerContext& ctx,
    RootWorkerPool& pool,
    const MoveMetadataList& parallel_moves,
    const int depth,
    const bool root_check_extension,
    const std::size_t worker_count,
    const bool multi_pv,
    const DriverIterationTracker& tracker,
    const std::vector<std::size_t>& stable_root_indices,
    const std::vector<int>& move_previous_scores,
    const std::vector<bool>& move_has_previous,
    std::vector<RootLine>& lines,
    SearchStats& iteration_stats) {
    ParallelAspirationOutcome outcome;
    AspirationState aspiration = !multi_pv ?
        SearchPolicy::begin_aspiration(
            depth, tracker.previous_score.has_value(),
            tracker.previous_score.value_or(0), tracker.aspiration_mean_squared_score) :
        AspirationState{};
    const bool use_aspiration = aspiration.active;
    // Keep shared root PVS on non-checked roots for timed searches and small
    // fixed-depth worker counts. Checked roots have a small evasion set where
    // full windows prevent concurrent equal evasions from leaving the
    // stable-order line as an incomplete scout.
    const bool use_root_pvs = !multi_pv && !ctx.root.in_check() &&
        (!ctx.limits.depth.has_value() || worker_count < 4);
    for (;;) {
        SearchStats attempt_stats;
        bool attempt_aborted = false;
        bool window_failed_low = false;
        bool window_failed_high = false;
        std::ranges::fill(lines, RootLine{});
        pool.run(ctx.root, parallel_moves, depth, root_check_extension,
                 stable_root_indices, lines, use_root_pvs, ctx.root_static_eval,
                 aspiration.alpha, aspiration.beta, attempt_stats, attempt_aborted,
                 window_failed_low, window_failed_high,
                 move_previous_scores, move_has_previous, multi_pv);
        accumulate_stats(iteration_stats, attempt_stats);
        if (attempt_aborted) {
            outcome.aborted = true;
            break;
        }
        int aspiration_anchor = 0;
        bool has_aspiration_anchor = false;
        if (window_failed_low || window_failed_high) {
            for (const RootLine& line : lines) {
                if (line.searched &&
                    (!has_aspiration_anchor || line.score > aspiration_anchor)) {
                    aspiration_anchor = line.score;
                    has_aspiration_anchor = true;
                }
            }
        }
        if (!use_aspiration ||
            !SearchPolicy::step_aspiration(
                aspiration, window_failed_low, window_failed_high,
                aspiration_anchor, has_aspiration_anchor)) {
            break;
        }
        outcome.aspiration_researched = true;
        ++iteration_stats.aspiration_researches;
    }
    return outcome;
}

void update_parallel_schedule_and_result(
    RunnerContext& ctx,
    const int depth,
    const bool multi_pv,
    const bool had_completed_iteration,
    const ParallelRootProvenance provenance,
    const MoveMetadataList& parallel_moves,
    const std::vector<RootLine>& lines,
    const std::vector<std::size_t>& ranked_indices,
    std::vector<RootScheduleRecord>& root_schedule) {
    // Remember completed lines for the next root schedule on every publishable
    // iteration so deeper root ordering and per-move windows track depth d-1.
    for (std::size_t index = 0; index < lines.size(); ++index) {
        if (!lines[index].completed ||
            (!provenance.publishable && (multi_pv || had_completed_iteration))) {
            continue;
        }
        if (RootScheduleRecord* record =
                find_schedule_record(root_schedule, parallel_moves[index].move);
            record != nullptr) {
            record->previous_score = lines[index].score;
            record->has_previous_score = true;
            record->previous_exact = lines[index].exact;
        }
    }

    const RootLine& best_line = lines[ranked_indices.front()];
    if (provenance.publishable) {
        ctx.result.completed_depth = depth;
        ctx.result.score_cp = best_line.score;
        ctx.result.mate = mate_from_score(best_line.score);
        ctx.result.best_move = best_line.pv.length > 0 ?
            std::optional<Move>{best_line.pv.moves[0]} : ctx.result.best_move;
        if (best_line.pv.length > 0) {
            ctx.result.pv = best_line.pv.to_vector();
        } else if (ctx.result.best_move.has_value()) {
            ctx.result.pv = {*ctx.result.best_move};
        }
    } else if (!had_completed_iteration && best_line.completed) {
        // Keep a fully returned selective line as a depth-zero fallback when
        // no authoritative iteration exists yet.
        ctx.result.score_cp = best_line.score;
        ctx.result.mate = mate_from_score(best_line.score);
        if (best_line.pv.length > 0) {
            ctx.result.best_move = best_line.pv.moves[0];
            ctx.result.pv = best_line.pv.to_vector();
        }
    }
}

void run_parallel_driver(RunnerContext& ctx) {
    std::atomic<std::uint64_t> global_nodes = 0;
    std::atomic<std::uint64_t>* global_nodes_ptr =
        ctx.time_manager.node_limit().has_value() ? &global_nodes : nullptr;
    const std::size_t worker_count = std::min(ctx.options.threads, ctx.legal_moves.size());
    const bool multi_pv = ctx.options.multi_pv > 1;
    RootWorkerPool pool(
        worker_count, *ctx.evaluator, *ctx.table, ctx.time_manager,
        ctx.session->stop_requested(), global_nodes_ptr, ctx.evaluator_mutex, true,
        ctx.options.quiet_history_side_hook, ctx.tablebase_binding,
        ctx.root_side, ctx.options.contempt_cp,
        ctx.ordering_pool.get(), ctx.eval_worker_pool.get());
    SearchStats total_stats;
    SearchOrderingPool::Lease root_ordering_lease;
    if (ctx.ordering_pool != nullptr) {
        root_ordering_lease = ctx.ordering_pool->acquire();
    }
    EvaluatorWorkerPool::Lease root_eval_worker_lease;
    if (ctx.eval_worker_pool != nullptr) {
        root_eval_worker_lease = ctx.eval_worker_pool->acquire(*ctx.evaluator);
    }
    auto root_context_storage = std::make_unique<SearchContext>(
        *ctx.evaluator, *ctx.table, ctx.time_manager, ctx.session->stop_requested(),
        global_nodes_ptr, ctx.evaluator_mutex, nullptr, true,
        ctx.options.quiet_history_side_hook, ctx.tablebase_binding,
        ctx.root_side, ctx.options.contempt_cp,
        root_ordering_lease.tables.get(), root_eval_worker_lease.worker.get());
    SearchContext& root_context = *root_context_storage;

    int in_flight_depth = 0;
    std::vector<RootLine> lines;
    if (ctx.options.interim_report_interval.count() > 0) {
        pool.progress_tick_interval = ctx.options.interim_report_interval;
        pool.progress_tick = [&root_context, &pool, &ctx, &in_flight_depth,
                              interval = ctx.options.interim_report_interval] {
            const std::uint64_t live = root_context.stats.nodes +
                root_context.stats.qnodes + pool.live_visited();
            const PrincipalVariation leader = pool.leader_pv_copy();
            const PrincipalVariation* live_pv = leader.length > 0 ? &leader : nullptr;
            maybe_publish_interim(
                ctx.sink, ctx.interim_state, live, in_flight_depth, live_pv, interval);
        };
    }

    MoveMetadataList parallel_moves = ctx.legal_moves;
    detail::SearchMoveOrdering root_ordering;
    root_ordering.order(ctx.root, parallel_moves, std::nullopt, 0);
    std::vector<RootScheduleRecord> root_schedule;
    root_schedule.reserve(parallel_moves.size());
    for (std::size_t index = 0; index < parallel_moves.size(); ++index) {
        root_schedule.push_back(
            RootScheduleRecord{parallel_moves[index].move, index, -kInfinity, false, false});
    }
    bool used_short_fallback =
        apply_parallel_pre_search_fallback(ctx, root_context, parallel_moves);

    int maximum_depth = initial_maximum_depth(ctx.limits);
    bool unbounded = ctx.limits.infinite || ctx.limits.ponder;
    DriverIterationTracker tracker;

    std::vector<const RootScheduleRecord*> move_records;
    std::vector<std::size_t> schedule_indices;
    std::vector<std::size_t> stable_root_indices;
    std::vector<int> move_previous_scores;
    std::vector<bool> move_has_previous;
    move_records.reserve(parallel_moves.size());
    schedule_indices.reserve(parallel_moves.size());
    stable_root_indices.reserve(parallel_moves.size());
    move_previous_scores.reserve(parallel_moves.size());
    move_has_previous.reserve(parallel_moves.size());

    for (int depth = 1;; depth = depth < maximum_depth ? depth + 1 : maximum_depth) {
        in_flight_depth = depth;
        if (!should_begin_driver_iteration(ctx, root_context, depth, maximum_depth, unbounded) ||
            ctx.session->stop_requested().load(std::memory_order_relaxed) ||
            ctx.time_manager.should_stop(root_context.visited_nodes())) {
            if (ctx.result.completed_depth == 0 && !used_short_fallback) {
                SearchStats empty_iteration_stats;
                apply_parallel_abort_fallback(
                    ctx, root_context, parallel_moves, lines,
                    empty_iteration_stats, total_stats, used_short_fallback);
            }
            break;
        }

        root_context.begin_iteration(nullptr);
        if (!root_context.count_node(false)) {
            accumulate_stats(total_stats, root_context.stats);
            break;
        }
        const bool root_check_extension = ctx.root_in_check &&
            depth < kMaximumSearchDepth &&
            !(ctx.time_manager.time_budget().has_value() &&
              *ctx.time_manager.time_budget() < kShortTimedFallbackMinimum);
        if (root_check_extension) {
            ++root_context.stats.check_extensions;
        }

        schedule_parallel_root_moves(
            ctx, root_context, root_ordering, depth, used_short_fallback,
            parallel_moves, root_schedule, move_records, schedule_indices,
            stable_root_indices, move_previous_scores, move_has_previous);
        lines.assign(parallel_moves.size(), RootLine{});

        SearchStats iteration_stats;
        const ParallelAspirationOutcome aspiration_outcome =
            run_parallel_aspiration_loop(
                ctx, pool, parallel_moves, depth, root_check_extension,
                worker_count, multi_pv, tracker, stable_root_indices,
                move_previous_scores, move_has_previous, lines, iteration_stats);
        if (aspiration_outcome.aborted) {
            if (pool.failed()) {
                ctx.result.failed = true;
                ctx.result.failure_reason = SearchFailureReason::helper_failed;
            }
            apply_parallel_abort_fallback(
                ctx, root_context, parallel_moves, lines, iteration_stats,
                total_stats, used_short_fallback);
            break;
        }

        std::vector<std::size_t> ranked_indices = RootCoordinator::rank(lines);
        if (ranked_indices.empty()) {
            if (ctx.result.completed_depth == 0 && !used_short_fallback &&
                ctx.budget.defer_nonchecking_short_fallback) {
                if (const auto fallback = short_search_fallback_move(
                        ctx.root, parallel_moves, *ctx.evaluator, ctx.evaluator_mutex,
                        &root_context.stats, ctx.budget.allow_deep_checked_fallback,
                        &ctx.fallback_control);
                    fallback.has_value()) {
                    apply_fallback_choice(
                        ctx.result, *fallback,
                        ctx.normalize_root_fallback_score(fallback->score));
                    used_short_fallback = true;
                }
            }
            accumulate_stats(iteration_stats, root_context.stats);
            accumulate_stats(total_stats, iteration_stats);
            break;
        }

        run_parallel_selective_confirmations(
            ctx, root_context, depth, multi_pv, parallel_moves, lines, ranked_indices);

        const std::optional<Move> previous_best_move = ctx.result.best_move;
        const bool had_completed_iteration = ctx.result.completed_depth > 0;
        const ParallelRootProvenance provenance =
            evaluate_parallel_root_provenance(lines, ranked_indices);
        update_parallel_schedule_and_result(
            ctx, depth, multi_pv, had_completed_iteration, provenance,
            parallel_moves, lines, ranked_indices, root_schedule);

        const int searched_iteration_score = ctx.result.score_cp;
        const bool searched_best_move_changed = had_completed_iteration &&
            previous_best_move != ctx.result.best_move;
        const bool bounded_fallback_result = apply_parallel_post_iteration_fallback(
            ctx, root_context, provenance.authoritative, multi_pv, parallel_moves,
            lines, ranked_indices, root_schedule);

        accumulate_stats(iteration_stats, root_context.stats);
        accumulate_stats(total_stats, iteration_stats);
        if (root_context.aborted) {
            break;
        }

        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - ctx.started);
        if (!provenance.publishable) {
            if (depth >= maximum_depth || ctx.time_manager.should_stop_after_iteration()) {
                break;
            }
            continue;
        }

        const std::uint64_t visited = publish_parallel_iteration_lines(
            ctx, depth, multi_pv, provenance.authoritative, total_stats, lines,
            ranked_indices, elapsed);
        tracker.observe_completed_iteration(
            ctx, depth, elapsed, visited, 0,
            searched_iteration_score, ctx.result.score_cp,
            searched_best_move_changed, had_completed_iteration, previous_best_move,
            bounded_fallback_result, aspiration_outcome.aspiration_researched);

        if (depth >= maximum_depth || ctx.time_manager.should_stop_after_iteration()) {
            break;
        }
    }

    ctx.result.stats = total_stats;
}

void stop_lazy_pool(std::unique_ptr<LazySmpPool>& lazy_pool,
                    SearchResult& result) {
    if (lazy_pool == nullptr) {
        return;
    }
    // Stop helper workers before parking on a completed ponder/infinite root
    // so idle waits do not spin helper cores, and merge their counts before
    // any fallback info publication.
    lazy_pool->stop();
    accumulate_stats(result.stats, lazy_pool->stats());
    if (lazy_pool->failed()) {
        // The main iteration may have finished before the flag was observed;
        // keep the diagnostic honest either way.
        result.failed = true;
        result.failure_reason = SearchFailureReason::helper_failed;
    }
    lazy_pool.reset();
}

void park_unbounded_search(const std::shared_ptr<SearchSession>& session,
                           SearchLimits& limits) {
    if (limits.ponder) {
        // A pondering search must never publish a bestmove on its own: UCI
        // requires one answer only after `stop` or `ponderhit`. Adopt any
        // converted limits so `go ponder infinite` converted via `ponderhit`
        // still waits for explicit `stop`.
        session->wait_until_stopped_or_ponderhit();
        if (auto conversion = session->take_ponderhit(); conversion.has_value()) {
            limits = std::move(conversion->limits);
        }
    }
    if (limits.infinite && !limits.nodes.has_value() &&
        !session->stop_requested().load(std::memory_order_relaxed)) {
        // Pure infinite search (without a node cap) must wait for explicit
        // cancellation once deepening stops at kMaximumSearchDepth or a
        // terminal/forced-draw root rather than spinning or exiting early.
        session->wait_until_stopped();
    }
}

void publish_depth_zero_fallback(const RunnerContext& ctx) {
    if (ctx.result.completed_depth != 0 || !ctx.result.best_move.has_value()) {
        return;
    }
    // Retain the emergency line for non-UCI search consumers that use the
    // final info callback to keep the published PV in sync with bestmove. The
    // UCI controller filters this depth-zero diagnostic because UCI info
    // depths are positive iterations.
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - ctx.started);
    const std::uint64_t visited = ctx.result.stats.nodes + ctx.result.stats.qnodes;
    ctx.result.pv = {*ctx.result.best_move};
    SearchInfo info{0, ctx.result.score_cp, mate_from_score(ctx.result.score_cp),
                    visited, compute_nps(visited, elapsed), elapsed, ctx.result.pv,
                    0, 0, 0, 1, 0, SearchInfo::Bound::estimate, std::nullopt,
                    Move::no_move(), 0};
    populate_search_info_stats(info, ctx.result.stats, {});
    safely_report_info(ctx.sink, info);
}

void populate_exception_fallback(const GameState& root,
                                 const SearchLimits& limits,
                                 SearchResult& result) {
    if (result.best_move.has_value()) {
        return;
    }
    std::array<Move, kMaximumLegalMoves> legal{};
    const std::size_t legal_count =
        std::min(root.legal_moves_into(legal), legal.size());
    for (std::size_t index = 0; index < legal_count; ++index) {
        const Move& move = legal[index];
        if (!limits.search_moves_specified ||
            std::ranges::contains(limits.search_moves, move)) {
            result.best_move = move;
            result.pv = {move};
            return;
        }
    }
}

} // namespace

SearchRunner::SearchRunner(std::shared_ptr<SearchSession> session,
                           std::shared_ptr<const Evaluator> evaluator,
                           std::shared_ptr<TranspositionTable> table,
                           std::shared_ptr<std::mutex> evaluator_mutex,
                           SearchEventSink sink,
                           std::shared_ptr<SearchOrderingPool> ordering_pool,
                           std::shared_ptr<EvaluatorWorkerPool> eval_worker_pool)
    : session_(std::move(session)),
      evaluator_(std::move(evaluator)),
      table_(std::move(table)),
      evaluator_mutex_(std::move(evaluator_mutex)),
      sink_(std::move(sink)),
      ordering_pool_(std::move(ordering_pool)),
      eval_worker_pool_(std::move(eval_worker_pool)) {}

void SearchRunner::run() {
    try {
        run_impl();
    } catch (...) {
        // A failure in the setup prefix (root/limits/identity copies allocate
        // before run_impl's internal try) must still deliver exactly one
        // completion; otherwise the GUI waits forever for a bestmove.
        SearchResult failed;
        // A setup-prefix failure still has to answer the request that created
        // this session. The completion gate suppresses completions whose
        // identity does not match the live root, so a default identity here
        // would silently swallow the only bestmove the GUI will ever get.
        failed.identity = session_->identity();
        failed.failed = true;
        failed.failure_reason = SearchFailureReason::setup_failed;
        failed.completed = true;
        if (session_->limits().ponder) {
            try {
                session_->wait_until_stopped_or_ponderhit();
                (void)session_->take_ponderhit();
            } catch (...) {
            }
        }
        try {
            (void)session_->publish_completion(sink_, failed);
        } catch (...) {
        }
    }
}

void SearchRunner::run_impl() {
    const auto started = std::chrono::steady_clock::now();
    // Interim progress publication state, owned by the runner thread. Normal
    // publications deposit the completed iteration here; long iterations
    // refresh it through the context probe (serial/LazySMP) or the root-pool
    // tick (root-parallel). Results never read this state.
    InterimReportState interim_state;
    interim_state.started = started;
    GameState root = session_->root();
    // Search never reads the vendored compatibility board. Detaching it keeps
    // interior make/unmake from copying a second board on every node; native
    // legality and keys remain the sole authority. Public GameState consumers
    // (UCI book probing, diagnostics) keep mirror tracking enabled.
    root.detach_mirror();
    // Mutable copy: a UCI ponderhit converts the running search in place and
    // re-arms timing at the top of the next iteration.
    SearchLimits limits = session_->limits();
    const SearchOptions& options = session_->options();
    SearchResult result;
    result.identity = session_->identity();
    // The orchestrator uses the same table seam as the recursive search layer;
    // nothing below reaches TranspositionTable directly.
    SearchTableAccess table_access(*table_);

    try {
        const std::uint64_t root_tt_key = search_transposition_key(root);
        std::mutex* const evaluator_mutex_ptr =
            evaluator_->supports_concurrent_evaluation() ? nullptr : evaluator_mutex_.get();

        MoveMetadataList legal_moves;
        RootTimingContext timing_context = prepare_root_timing_context(
            root, root_tt_key, table_access, options, legal_moves);
        const Color root_side = root.side_to_move();
        const bool root_in_check = timing_context.in_check;
        const std::optional<MoveMetadataList> unfiltered_legal_moves =
            filter_root_search_moves(limits, root_in_check, legal_moves, timing_context);

        table_access.new_generation();
        TimeManager time_manager(
            limits, root_side, options.move_overhead_ms,
            options.slow_mover_percent, timing_context, {},
            options.dynamic_move_overhead, options.search_started,
            options.observed_overhead_ms);
        const FallbackControl fallback_control{&time_manager, &session_->stop_requested()};
        result.timing = time_manager.diagnostics();
        arm_session_watchdog(
            session_, time_manager, limits,
            options.search_started != std::chrono::steady_clock::time_point{} ?
                options.search_started : started);
        result.best_move = legal_moves.empty() ? std::nullopt :
            std::optional<Move>{legal_moves.front().move};
        if (result.best_move.has_value()) {
            result.pv = {*result.best_move};
        }

        const bool root_is_claimable_draw = root.is_claimable_draw();
        const bool root_is_forced_draw = root.is_forced_draw();
        const int root_static_eval = evaluate_root_static(
            root, root_side, root_is_claimable_draw, root_is_forced_draw,
            *evaluator_, evaluator_mutex_ptr, result);
        const TablebaseSearchBinding tablebase_binding = build_tablebase_binding(
            options, limits, root_is_claimable_draw, root_is_forced_draw);
        const std::optional<SyzygyRootResult> tablebase_result = probe_tablebase_root(
            root, legal_moves, options, limits,
            root_is_claimable_draw, root_is_forced_draw);
        const ShortSearchBudgetPolicy budget = classify_short_search_budget(
            root, limits, root_in_check, timing_context, legal_moves,
            unfiltered_legal_moves, time_manager.time_budget());
        OverdueFallbackCache overdue_fallback(
            root, *evaluator_, evaluator_mutex_ptr,
            budget.allow_deep_checked_fallback, fallback_control);

        // Lazy SMP replaces the root-splitting pool for the common Threads > 1
        // configuration. Unlike RootWorkerPool, Lazy SMP has minimal startup
        // overhead and runs the serial main-thread loop directly; only
        // node-limited, MultiPV, draw, or ultra-short (< 25 ms) searches bypass it.
        const bool use_lazy_smp = options.threads > 1 && options.multi_pv == 1 &&
            !time_manager.node_limit().has_value() && !budget.ultra_short_smp_skip &&
            !root_is_claimable_draw && !root_is_forced_draw && legal_moves.size() >= 2;
        std::unique_ptr<LazySmpPool> lazy_pool;
        if (use_lazy_smp) {
            lazy_pool = std::make_unique<LazySmpPool>(
                options.threads - 1, root, legal_moves, *evaluator_, *table_,
                time_manager, session_->stop_requested(), evaluator_mutex_ptr, true,
                options.quiet_history_side_hook, tablebase_binding, root_side,
                options.contempt_cp, ordering_pool_.get(), eval_worker_pool_.get());
        }

        RunnerContext ctx{
            session_, evaluator_, table_, table_access, evaluator_mutex_ptr,
            ordering_pool_, eval_worker_pool_, sink_,
            started, interim_state, root, root_tt_key, root_side, root_in_check,
            root_is_claimable_draw, root_is_forced_draw, root_static_eval, limits,
            options, timing_context, time_manager, fallback_control,
            tablebase_binding, legal_moves, budget, overdue_fallback, lazy_pool,
            result};

        if (legal_moves.empty()) {
            result.score_cp = root_in_check ? -kMateScore : 0;
            result.mate = mate_from_score(result.score_cp);
        } else if (tablebase_result.has_value()) {
            publish_tablebase_root_result(ctx, *tablebase_result);
        } else if (should_run_serial_driver(
                       options, time_manager, legal_moves,
                       root_is_claimable_draw, root_is_forced_draw,
                       use_lazy_smp, budget)) {
            run_serial_driver(ctx);
        } else {
            run_parallel_driver(ctx);
        }

        stop_lazy_pool(lazy_pool, result);
        const std::size_t keep_pooled = std::max<std::size_t>(1, options.threads) +
            (options.multi_pv > 1 ? 1U : 0U);
        if (ordering_pool_ != nullptr) {
            ordering_pool_->trim(keep_pooled);
        }
        if (eval_worker_pool_ != nullptr) {
            eval_worker_pool_->trim(keep_pooled);
        }
        park_unbounded_search(session_, limits);
        publish_depth_zero_fallback(ctx);
        result.timing = time_manager.diagnostics();
    } catch (...) {
        result.failed = true;
        result.failure_reason = SearchFailureReason::internal_error;
        try {
            populate_exception_fallback(root, limits, result);
        } catch (...) {
        }
        if (limits.ponder) {
            // A failed ponder search must keep the protocol contract: UCI allows
            // exactly one bestmove, and only after stop/ponderhit. Without this
            // gate the catch path publishes an unsolicited bestmove and a later
            // ponderhit answers a second time.
            try {
                session_->wait_until_stopped_or_ponderhit();
                (void)session_->take_ponderhit();
            } catch (...) {
            }
        }
    }

    result.stats.elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started);
    result.mate = mate_from_score(result.score_cp);
    result.completed = true;
    result.cancelled = session_->stop_requested().load(std::memory_order_relaxed);
    (void)session_->publish_completion(sink_, result);
}

} // namespace koi::detail
