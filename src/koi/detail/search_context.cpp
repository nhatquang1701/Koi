#include "koi/detail/search_context.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <vector>

#include "koi/detail/no_init_array.hpp"
#include "koi/syzygy_tablebase.hpp"

namespace koi::detail {

namespace {

// The shared table stores quiescence results with a negative depth so a probe
// can tell the quiescence horizon that produced them apart from a regular
// search entry (whose depth is at least zero).  The tactical frontier depends
// on qdepth, so a value searched under one horizon is not reusable under
// another; regular entries stay usable at any frontier because they were
// searched with the full move generator.
[[nodiscard]] constexpr int qsearch_table_depth(const int qdepth) noexcept {
    return -1 - qdepth;
}

[[nodiscard]] constexpr bool is_claimable_draw_status(
    const DrawStatus status) noexcept {
    return status == DrawStatus::claimable_threefold ||
        status == DrawStatus::claimable_fifty_move;
}

[[nodiscard]] constexpr bool is_forced_draw_status(
    const DrawStatus status) noexcept {
    return status == DrawStatus::dead_position ||
        status == DrawStatus::automatic_fivefold ||
        status == DrawStatus::automatic_seventy_five_move;
}

#if defined(__clang__) || defined(__GNUC__)
#define KOI_CTX_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define KOI_CTX_NOINLINE __declspec(noinline)
#else
#define KOI_CTX_NOINLINE
#endif

} // namespace

struct SearchContext::FrameScratch {
    struct Slot {
        Slot() noexcept {}
        MoveMetadataList moves;
        NoInitArray<DeferredHistoryMove, kMaximumLegalMoves> failed_moves;
        NoInitArray<PositionFeatures, 1> features_pool;
        PrincipalVariation child_pv;
        std::unique_ptr<MoveMetadataList> aux_moves;
        alignas(SearchMovePicker) std::array<std::byte, sizeof(SearchMovePicker)> picker_storage;
    };

    static constexpr std::size_t kInlineSlotCount = 16;
    static constexpr std::size_t kSlotArrayCapacity = kSearchStackCapacity * 2U;
    std::array<Slot, kInlineSlotCount> inline_slots;
    std::array<std::unique_ptr<Slot>, kSlotArrayCapacity> slots{};
    std::vector<std::unique_ptr<Slot>> overflow_slots;
    std::size_t depth = 0;

    [[nodiscard]] Slot& slot_at(const std::size_t index) {
        if (index < kInlineSlotCount) [[likely]] {
            return inline_slots[index];
        }
        const std::size_t heap_index = index - kInlineSlotCount;
        if (heap_index < slots.size() && slots[heap_index] != nullptr) [[likely]] {
            return *slots[heap_index];
        }
        return alloc_slot_at(heap_index);
    }

    KOI_CTX_NOINLINE Slot& alloc_slot_at(const std::size_t heap_index) {
        if (heap_index < slots.size()) {
            if (slots[heap_index] == nullptr) {
                slots[heap_index] = std::make_unique<Slot>();
            }
            return *slots[heap_index];
        }
        const std::size_t overflow_index = heap_index - slots.size();
        if (overflow_index >= overflow_slots.size()) {
            overflow_slots.resize(overflow_index + 1U);
        }
        if (overflow_slots[overflow_index] == nullptr) {
            overflow_slots[overflow_index] = std::make_unique<Slot>();
        }
        return *overflow_slots[overflow_index];
    }
};

namespace {

class FrameScratchLease {
public:
    explicit FrameScratchLease(SearchContext::FrameScratch& scratch) noexcept
        : scratch_(scratch) {}

    FrameScratchLease(const FrameScratchLease&) = delete;
    FrameScratchLease& operator=(const FrameScratchLease&) = delete;

    ~FrameScratchLease() noexcept {
        if (picker_ != nullptr) {
            std::destroy_at(picker_);
        }
        if (slot_ != nullptr) {
            --scratch_.depth;
        }
    }

    [[nodiscard]] SearchContext::FrameScratch::Slot& slot() {
        if (slot_ == nullptr) [[unlikely]] {
            slot_ = &scratch_.slot_at(scratch_.depth++);
        }
        return *slot_;
    }

    template <typename... Args>
    SearchMovePicker& emplace_picker(Args&&... args) {
        SearchContext::FrameScratch::Slot& target = slot();
        if (picker_ != nullptr) {
            std::destroy_at(picker_);
            picker_ = nullptr;
        }
        picker_ = std::construct_at(
            reinterpret_cast<SearchMovePicker*>(target.picker_storage.data()),
            std::forward<Args>(args)...);
        return *picker_;
    }

private:
    SearchContext::FrameScratch& scratch_;
    SearchContext::FrameScratch::Slot* slot_ = nullptr;
    SearchMovePicker* picker_ = nullptr;
};

} // namespace

KOI_CTX_NOINLINE bool SearchContext::poll_clock_slow() noexcept {
    table_access.refresh_pin_if_resized();
    if (time_manager.should_stop(visited_nodes())) {
        request_abort();
        return true;
    }
    if (progress_probe) {
        try {
            progress_probe();
        } catch (...) {
        }
    }
    return false;
}

KOI_CTX_NOINLINE Color SearchContext::history_side_slow(
    const Color candidate, const bool after_unmake) const noexcept {
    try {
        return quiet_history_side_hook(candidate, after_unmake);
    } catch (...) {
        return candidate;
    }
}

KOI_CTX_NOINLINE void SearchContext::reinforce_tt_lower_quiet(
    const GameState& state, const Move tt_best_move, const int depth, const int ply,
    const std::optional<Move> previous_move, const Color side_to_move,
    const MoveMetadataList* const moves,
    bool& history_ready, SearchHistoryContext& history_out,
    const SearchNodeInfo& node_info) noexcept {
    MoveMetadata quiet_metadata{};
    const MoveMetadata* target = nullptr;
    if (moves != nullptr) {
        const auto tt_metadata = std::find_if(
            moves->begin(), moves->end(), [tt_best_move](const MoveMetadata& metadata) {
                return metadata.move == tt_best_move;
            });
        if (tt_metadata != moves->end() && !tt_metadata->is_capture() &&
            tt_metadata->move.promotion() == Promotion::none) {
            target = &*tt_metadata;
        }
    } else if (PieceType moving_piece = PieceType::none;
               state.try_legal_quiet_move_piece(tt_best_move, moving_piece)) {
        quiet_metadata.move = tt_best_move;
        quiet_metadata.moving_piece = moving_piece;
        quiet_metadata.captured_piece = PieceType::none;
        quiet_metadata.kind = MoveKind::quiet;
        target = &quiet_metadata;
    }
    if (target == nullptr) {
        return;
    }
    if (!history_ready) {
        history_ready = true;
        init_history_context(history_out, ply, previous_move, node_info.pawn_key());
    }
    const Color moving_side = history_side(side_to_move, false);
    ordering.record_quiet_cutoff(
        history_side(moving_side, true), *target,
        std::max(1, depth / 2), history_out);
    ++stats.quiet_history_updates;
    if (history_out.count > 0) {
        ++stats.continuation_history_updates;
    }
}

KOI_CTX_NOINLINE void SearchContext::compute_root_authoritative(
    const std::size_t legal_move_count, const Move best_move, const int best_score,
    const bool best_metadata_valid, const bool best_score_authoritative,
    const bool best_score_safe_lower_bound, const bool claimable_draw,
    bool& root_authoritative_path) noexcept {
    const bool complete_root_coverage = root_move_score_count == legal_move_count;
    const auto root_score_is_safe = [](const RootMoveScore& root_score,
                                       const int incumbent_score,
                                       const bool incumbent_has_lower_bound) {
        if (root_score.exact || root_score.safe_upper_bound) {
            return true;
        }
        return root_score.selective_upper_bound && incumbent_has_lower_bound &&
            root_score.score <= incumbent_score;
    };
    bool claim_option_authoritative = claimable_draw && best_score == -contempt_cp &&
        best_metadata_valid && complete_root_coverage;
    if (claim_option_authoritative) {
        for (std::size_t index = 0; index < root_move_score_count; ++index) {
            const RootMoveScore& root_score = root_move_scores[index];
            if (root_score.score > -contempt_cp ||
                !root_score_is_safe(root_score, -contempt_cp, true)) {
                claim_option_authoritative = false;
                break;
            }
        }
    }
    bool root_authoritative = claim_option_authoritative ||
        (best_metadata_valid && best_score_authoritative && complete_root_coverage);
    if (root_authoritative) {
        bool exact_incumbent = false;
        for (std::size_t index = 0; index < root_move_score_count; ++index) {
            const RootMoveScore& root_score = root_move_scores[index];
            if (root_score.move == best_move) {
                exact_incumbent = root_score.exact;
            }
            if (!root_score_is_safe(root_score, best_score,
                                    best_score_safe_lower_bound)) {
                root_authoritative = false;
                break;
            }
        }
        root_authoritative = root_authoritative &&
            (exact_incumbent || claim_option_authoritative);
    }
    root_authoritative_path = root_authoritative;
}

std::unique_ptr<SearchContext::FrameScratch, SearchContext::FrameScratchDeleter>
SearchContext::create_frame_scratch() {
    return std::unique_ptr<FrameScratch, FrameScratchDeleter>(new FrameScratch());
}

void SearchContext::FrameScratchDeleter::operator()(FrameScratch* ptr) const noexcept {
    delete ptr;
}

SearchContext::~SearchContext() = default;

KOI_CTX_NOINLINE int SearchContext::run_null_verification(
    GameState& state, const int null_depth, const int beta, const int ply,
    SearchFrame& frame, PrincipalVariation& verification_pv,
    const std::optional<Move> previous_move, const int child_check_extensions_remaining,
    bool& path_repetition_sensitive, const bool expected_cut) {
    ++stats.null_verifications;
    verification_pv.clear();
    const bool saved_table_state = table_access.enabled();
    const int saved_null_verification_min_ply = null_verification_min_ply;
    const SearchFrame saved_frame = frame;
    const bool has_probe_child_frame =
        ply + 1 < static_cast<int>(SearchStack::kCapacity);
    const SearchFrame saved_probe_child_frame = has_probe_child_frame ?
        stack.frame(static_cast<std::size_t>(ply + 1)) : SearchFrame{};
    null_verification_min_ply = ply + 3 * null_depth / 4;
    int verified_score = 0;
    try {
        bool verification_repetition_sensitive = false;
        bool verification_selective_bound = false;
        verified_score = negamax(
            state, null_depth, beta - 1, beta, ply, verification_pv,
            previous_move, false, child_check_extensions_remaining,
            Move::no_move(), &verification_repetition_sensitive,
            &verification_selective_bound, nullptr, nullptr,
            kMaximumSingularExtensionsPerPath, expected_cut);
        path_repetition_sensitive = path_repetition_sensitive ||
            verification_repetition_sensitive;
    } catch (...) {
        frame = saved_frame;
        if (has_probe_child_frame) {
            stack.frame(static_cast<std::size_t>(ply + 1)) =
                saved_probe_child_frame;
        }
        table_access.set_enabled(saved_table_state);
        null_verification_min_ply = saved_null_verification_min_ply;
        throw;
    }
    frame = saved_frame;
    if (has_probe_child_frame) {
        stack.frame(static_cast<std::size_t>(ply + 1)) =
            saved_probe_child_frame;
    }
    table_access.set_enabled(saved_table_state);
    null_verification_min_ply = saved_null_verification_min_ply;
    return verified_score;
}

KOI_CTX_NOINLINE bool SearchContext::run_probcut(
    GameState& state, const int ply, const int beta, const int probcut_beta,
    const int probcut_depth, const int static_eval, const int raw_static_eval,
    const std::uint64_t position_key, const std::uint64_t transposition_key,
    const MoveMetadataList* existing_moves,
    const Move excluded_move, const std::optional<Move> tt_move,
    PrincipalVariation& probcut_pv,
    MoveMetadataList& probcut_moves, const int child_check_extensions_remaining,
    bool& path_repetition_sensitive, bool& path_selective_bound,
    bool& path_lower_bound, int& cutoff_score, const bool child_expected_cut) {
    if (existing_moves != nullptr) {
        probcut_moves.clear();
        for (const MoveMetadata& candidate : *existing_moves) {
            if ((candidate.is_capture() || candidate.move.promotion() != Promotion::none) &&
                candidate.move != excluded_move) {
                (void)probcut_moves.push_back(candidate);
            }
        }
    } else {
        const bool tactical_only = state.legal_tactical_only_search_moves_with_metadata(probcut_moves);
        if (!tactical_only || !excluded_move.is_no_move()) {
            std::size_t write_index = 0;
            const std::size_t count = probcut_moves.size();
            for (std::size_t read_index = 0; read_index < count; ++read_index) {
                const MoveMetadata& candidate = probcut_moves[read_index];
                if ((candidate.is_capture() || candidate.move.promotion() != Promotion::none) &&
                    candidate.move != excluded_move) {
                    if (write_index != read_index) {
                        probcut_moves[write_index] = candidate;
                    }
                    ++write_index;
                }
            }
            probcut_moves.resize(write_index);
        }
    }
    if (probcut_moves.empty()) {
        return false;
    }
    std::optional<ExchangeContext> exchange_context;
    ordering.order_tactical(state, probcut_moves, tt_move, exchange_context);
    for (const MoveMetadata& candidate : probcut_moves) {
        if (interrupted()) {
            cutoff_score = 0;
            return true;
        }
        ++stats.probcut_searches;
        if (candidate.is_capture() &&
            candidate.see_score < probcut_beta - static_eval &&
            !candidate.gives_check) {
            if (!exchange_context.has_value()) {
                exchange_context = exchange_context_from(state);
            }
            bool gives_check = false;
            if (!try_exchange_move_gives_check(*exchange_context, candidate, gives_check)) {
                gives_check = state.move_gives_check(candidate.move);
            }
            if (!gives_check) {
                continue;
            }
        }
        if (!make_observed(state, candidate, ply, position_key)) {
            continue;
        }
        probcut_pv.clear();
        bool probcut_repetition_sensitive = false;
        int probcut_score = -quiescence(
            state, -probcut_beta, -probcut_beta + 1, ply + 1, 0,
            candidate.move, &probcut_repetition_sensitive, nullptr);
        path_repetition_sensitive = path_repetition_sensitive ||
            probcut_repetition_sensitive;
        if (!aborted && probcut_score >= probcut_beta && probcut_depth > 0) {
            probcut_pv.clear();
            bool probcut_search_repetition_sensitive = false;
            probcut_score = -negamax(
                state, probcut_depth, -probcut_beta, -probcut_beta + 1,
                ply + 1, probcut_pv, candidate.move, false,
                child_check_extensions_remaining, Move::no_move(),
                &probcut_search_repetition_sensitive, nullptr, nullptr, nullptr,
                kMaximumSingularExtensionsPerPath, child_expected_cut);
            path_repetition_sensitive = path_repetition_sensitive ||
                probcut_search_repetition_sensitive;
        }
        unmake_observed(state, ply + 1);
        if (aborted) {
            cutoff_score = 0;
            return true;
        }
        if (probcut_score >= probcut_beta) {
            path_selective_bound = true;
            path_lower_bound = false;
            ++stats.probcut_cutoffs;
            if (std::abs(probcut_score) < kMateThreshold) {
                if (probcut_depth > 0 && !path_repetition_sensitive &&
                    table_access.enabled()) {
                    table_access.store(
                        transposition_key, probcut_depth + 1,
                        probcut_score, TranspositionBound::lower,
                        candidate.move, ply, false, raw_static_eval);
                }
                cutoff_score = probcut_score - (probcut_beta - beta);
                return true;
            }
        }
    }
    return false;
}

KOI_CTX_NOINLINE std::optional<Move> SearchContext::run_true_iid(
    GameState& state, const int probe_depth, const int alpha, const int ply,
    SearchFrame& frame, PrincipalVariation& probe_pv,
    const std::optional<Move> previous_move, const int check_extensions_remaining,
    const std::uint64_t transposition_key, bool& path_selective_bound) {
    probe_pv.clear();
    const bool saved_selective_bound = path_selective_bound;
    const SearchFrame saved_frame = frame;
    const bool has_probe_child_frame =
        ply + 1 < static_cast<int>(SearchStack::kCapacity);
    const int saved_child_cutoff_count = has_probe_child_frame ?
        stack.frame(static_cast<std::size_t>(ply + 1)).cutoff_count : 0;
    const std::size_t saved_root_move_score_count = root_move_score_count;
    const auto restore_probe_state = [&]() noexcept {
        frame = saved_frame;
        if (has_probe_child_frame) {
            stack.frame(static_cast<std::size_t>(ply + 1)).cutoff_count =
                saved_child_cutoff_count;
        }
        path_selective_bound = saved_selective_bound;
        root_move_score_count = saved_root_move_score_count;
    };
    try {
        (void)negamax(state, probe_depth, alpha, alpha + 1, ply, probe_pv, previous_move,
                      false, check_extensions_remaining, Move::no_move(), nullptr, nullptr);
    } catch (...) {
        restore_probe_state();
        throw;
    }
    restore_probe_state();
    if (aborted) {
        return std::nullopt;
    }
    ++stats.internal_iterative_deepening;
    const std::optional<TranspositionEntry> probe_entry =
        table_access.probe(transposition_key, ply);
    if (probe_entry.has_value() && probe_entry->best_move != Move::no_move()) {
        return probe_entry->best_move;
    }
    return std::nullopt;
}

KOI_CTX_NOINLINE int SearchContext::run_singular_search(
    GameState& state, const int singular_depth, const int singular_beta, const int ply,
    SearchFrame& frame, PrincipalVariation& singular_pv,
    const std::optional<Move> previous_move, const int child_check_extensions_remaining,
    const Move excluded_move, bool& excluded_repetition_sensitive,
    bool& excluded_selective_bound, const bool expected_cut) {
    singular_pv.clear();
    const SearchFrame saved_frame = frame;
    const bool has_probe_child_frame =
        ply + 1 < static_cast<int>(SearchStack::kCapacity);
    const SearchFrame saved_probe_child_frame = has_probe_child_frame ?
        stack.frame(static_cast<std::size_t>(ply + 1)) : SearchFrame{};
    int excluded_score = 0;
    try {
        excluded_score = negamax(
            state, singular_depth, singular_beta - 1, singular_beta, ply,
            singular_pv, previous_move, false,
            child_check_extensions_remaining, excluded_move,
            &excluded_repetition_sensitive, &excluded_selective_bound,
            nullptr, nullptr, kMaximumSingularExtensionsPerPath, expected_cut);
    } catch (...) {
        frame = saved_frame;
        if (has_probe_child_frame) {
            stack.frame(static_cast<std::size_t>(ply + 1)) =
                saved_probe_child_frame;
        }
        throw;
    }
    frame = saved_frame;
    if (has_probe_child_frame) {
        stack.frame(static_cast<std::size_t>(ply + 1)) =
            saved_probe_child_frame;
    }
    return excluded_score;
}

static_assert(SearchContext::stack_capacity() == SearchStack::kCapacity);

std::optional<int> SearchContext::probe_tablebase(const GameState& state, const int depth) {
    const auto decisive_score = [](const std::optional<int> mate) -> std::optional<int> {
        if (!mate.has_value() || *mate == 0) {
            // Draws, cursed wins, and blessed losses never cut off.
            return std::nullopt;
        }
        return *mate > 0 ? std::optional<int>{kTablebaseInteriorWinScore} :
            std::optional<int>{kTablebaseInteriorLossScore};
    };

    if (tablebase.probe_hook) {
        if (tablebase.fifty_move_rule && state.halfmove_clock() != 0) {
            // A win that the 50-move counter can dilute is not decisive.  Skip
            // the hook entirely so the diagnostic seam has no false side effects.
            return std::nullopt;
        }
        // The hook is a test/diagnostic seam and must never terminate a search.
        try {
            const std::optional<TablebaseProbeResult> result =
                tablebase.probe_hook(state, depth);
            if (!result.has_value()) {
                return std::nullopt;
            }
            return decisive_score(result->mate);
        } catch (...) {
            return std::nullopt;
        }
    }

    if (tablebase.table == nullptr || !tablebase.table->probe_eligible(state)) {
        return std::nullopt;
    }
    if (tablebase.table->fifty_move_rule() && state.halfmove_clock() != 0) {
        return std::nullopt;
    }
    const std::optional<SyzygyWdl> wdl = tablebase.table->probe_wdl(state.tablebase_snapshot());
    if (!wdl.has_value()) {
        return std::nullopt;
    }
    return decisive_score(syzygy_score(*wdl).mate);
}

int SearchContext::quiescence(GameState& state, int alpha, int beta, int ply,
                              int qdepth,
                              std::optional<Move> previous_move,
                              bool* repetition_sensitive_path,
                              bool* selective_bound_path,
                              bool* lower_bound_path) {
        if (profile_enabled) {
            const std::size_t qdepth_bucket = static_cast<std::size_t>(
                std::clamp(qdepth, 0, 16));
            // Increment before count_node(true) because count_node may invoke
            // progress_probe() and snapshot profile_qnodes_by_depth mid-entry;
            // roll back if the node was rejected before stats.qnodes incremented.
            ++profile_qnodes_by_depth[qdepth_bucket];
            if (!count_node(true)) {
                --profile_qnodes_by_depth[qdepth_bucket];
                return 0;
            }
        } else if (!count_node(true)) {
            return 0;
        }
        record_ply(ply);

        const QuiescenceNodeInfo node_info = state.quiescence_node_info();
        const bool checked = node_info.in_check;
        const Color side_to_move = node_info.side_to_move;
        const int halfmove_clock = node_info.halfmove_clock;
        const std::uint64_t position_key = node_info.position_key;
        const DrawStatus draw_status = node_info.draw_status;
        const bool repetition_sensitive = node_info.repetition_sensitive;
        bool path_repetition_sensitive = repetition_sensitive;
        bool path_selective_bound = false;
        if (repetition_sensitive_path != nullptr) {
            *repetition_sensitive_path = path_repetition_sensitive;
        }
        if (selective_bound_path != nullptr) {
            *selective_bound_path = false;
        }
        bool path_lower_bound = false;
        if (lower_bound_path != nullptr) {
            *lower_bound_path = false;
        }
        const PathFlagGuard lower_bound_path_guard{
            lower_bound_path, &path_lower_bound};
        const PathFlagGuard selective_path_guard{
            selective_bound_path, &path_selective_bound};
        // A regular search near the fixed-stack boundary may enter qsearch
        // with only the final frame available.  Do not let qsearch clamp a
        // deeper recursive ply onto that same frame: terminal and draw
        // handling still has to run before the static horizon fallback.
        if (ply >= static_cast<int>(SearchStack::kCapacity) - 1) {
            ++stats.qsearch_move_generations;
            if (!state.has_legal_move()) {
                return terminal_score(checked, side_to_move, ply);
            }
            if (is_forced_draw_status(draw_status) ||
                (ply > 0 && is_claimable_draw_status(draw_status))) {
                return draw_value(side_to_move);
            }
            // There are legal moves, but the fixed stack boundary prevents
            // this qsearch node from examining its tactical frontier.
            path_selective_bound = true;
            if (checked) {
                return terminal_score(state, 1, ply);
            }
            const int static_score = evaluate(state, side_to_move);
            return is_claimable_draw_status(draw_status) ?
                std::max(draw_value(side_to_move), static_score) : static_score;
        }
        // Qsearch can be entered before regular negamax initializes the frame
        // at this ply, and its recursive children enter the same way.  Reset
        // the frame before consulting the cache as well: a cache hit must not
        // leave a prior path's cutoff metadata for a later LMR decision.
        SearchFrame& qframe = stack.frame(static_cast<std::size_t>(std::max(ply, 0)));
        qframe.previous_move = previous_move.value_or(Move::no_move());
        qframe.in_check = checked;
        qframe.move_count = 0;
        qframe.reduction = 0;
        // cutoff_count belongs to the parent's move loop: qsearch never
        // increments it, and clearing it here destroyed the accumulated
        // fail-high count that LMR reads for later siblings.
        const bool use_qsearch_cache = !repetition_sensitive && halfmove_clock == 0 &&
            !(checked && qdepth >= kMaximumQuiescenceSafetyDepth);
        const std::uint64_t qsearch_key = use_qsearch_cache ?
            qsearch_cache_key(position_key, halfmove_clock, ply, qdepth, previous_move,
                              quiescence_check_depth_limit) : 0;
        if (use_qsearch_cache) {
            const QSearchCacheEntry& entry = *qsearch_cache_entry(qsearch_key);
            if (entry.valid && entry.key == qsearch_key &&
                (!entry.lower_bound || entry.score >= beta)) {
                ++stats.qsearch_cache_hits;
                if (repetition_sensitive_path != nullptr) {
                    // Only history-independent results are stored, so a hit
                    // never carries a repeated descendant into its caller.
                    *repetition_sensitive_path = false;
                }
                // A cached lower bound is usable for a matching fail-high
                // window, but it is not an exact qsearch result for the
                // nominal regular-search parent.
                path_selective_bound = entry.lower_bound;
                path_lower_bound = entry.lower_bound;
                return entry.score;
            }
        }
        // The transposition key is stable for the whole node lifetime.  Hoist
        // it above the terminal checks so this cluster prefetch can overlap
        // them; the probe below reuses the same key without recomputing it.
        const std::uint64_t qsearch_transposition_key = search_transposition_key(
            position_key, halfmove_clock, node_info.repetition_history_suppressed);
        table_access.prefetch(qsearch_transposition_key);

        // A checked qsearch node has no stand-pat value.  At the native
        // recursion safety boundary, use the heap-backed public move list only
        // to distinguish mate from a position with legal evasions, then stop
        // without constructing another large fixed metadata buffer or making
        // another recursive call.  This keeps the safety check ahead of both
        // the qsearch move list and TT bookkeeping.
        if (checked && qdepth >= kMaximumQuiescenceSafetyDepth) {
            ++stats.qsearch_move_generations;
            if (!state.has_legal_move()) {
                return terminal_score(checked, side_to_move, ply);
            }
            if (is_forced_draw_status(draw_status) ||
                (ply > 0 && is_claimable_draw_status(draw_status))) {
                return draw_value(side_to_move);
            }
            // A checked qsearch node with legal evasions has no stand-pat
            // fallback. Returning a neutral value at this hard safety
            // horizon is therefore a bounded frontier result, not a proof
            // at the regular node's nominal depth.
            path_selective_bound = true;
            return terminal_score(state, 1, ply);
        }

        // Consume the probe result in place so the normalized entry is not
        // copied a second time after probe() already built it.
        std::optional<TranspositionEntry> tt_entry =
            table_access.probe(qsearch_transposition_key, ply);
        if (tt_entry.has_value()) {
            ++stats.tt_hits;
        }

        // A non-checked forced draw has the same zero score as stalemate and
        // can be returned without generating the tactical frontier. Checked
        // positions still need legal evasions first so checkmate keeps
        // precedence over automatic draw rules.
        const bool claimable_draw = is_claimable_draw_status(draw_status);
        if (!checked &&
            (is_forced_draw_status(draw_status) || (ply > 0 && claimable_draw))) {
            return draw_value(side_to_move);
        }

        // A depth-valid TT entry can short-circuit the tactical frontier.
        // Check terminal/rule state before accepting it, and keep checked,
        // claimable-draw, and repetition-sensitive positions on the full path.
        // A qsearch entry is stored at depth zero, and any deeper regular
        // entry is at least as strong for this horizon. Exact values are
        // authoritative; a proven lower bound may cut a fail-high only for a
        // null window.
        if (!checked && !claimable_draw && !repetition_sensitive && tt_entry.has_value()) {
            const TranspositionEntry& entry = *tt_entry;
            const bool horizon_matches = entry.depth >= 0 ||
                entry.depth == qsearch_table_depth(qdepth);
            if (horizon_matches && entry.bound == TranspositionBound::exact) {
                ++stats.qsearch_tt_cutoffs;
                return entry.score;
            }
            if (horizon_matches && beta - alpha <= 1 &&
                entry.bound == TranspositionBound::lower && entry.score >= beta) {
                ++stats.qsearch_tt_cutoffs;
                path_selective_bound = true;
                path_lower_bound = true;
                return entry.score;
            }
            if (horizon_matches && beta - alpha <= 1 &&
                entry.bound == TranspositionBound::upper && entry.score <= alpha) {
                ++stats.qsearch_tt_cutoffs;
                path_selective_bound = true;
                path_lower_bound = false;
                return entry.score;
            }
        }

        int best = claimable_draw ? draw_value(side_to_move) : -kInfinity;
        const int original_alpha = alpha;
        bool best_lower_bound = false;
        bool unknown_selective_child = false;
        int selective_upper_bound = -kInfinity;
        Move best_move = Move::no_move();
        int qsearch_eval = kNoEvaluation;
        // The raw evaluation and the stand-pat test are independent of the
        // tactical frontier, so a non-checked fail-high can return before
        // paying for move generation.  A position without a legal move is
        // stalemate, not a stand-pat cutoff, so the fail-high return first
        // verifies move existence with the same predicate the generation-based
        // terminal check below uses.
        if (!checked) {
            // Reuse the unadjusted evaluation from a transposition hit when
            // one is available; the stored eval is perspective-raw exactly
            // like the evaluator's own return value.
            const int raw_eval = (tt_entry.has_value() && tt_entry->eval != kNoEvaluation) ?
                tt_entry->eval : evaluate_with_key(state, side_to_move, position_key);
            qsearch_eval = raw_eval;
            best = claimable_draw ? std::max(draw_value(side_to_move), raw_eval) : raw_eval;
            // Stand-pat is a legal null continuation in qsearch terms, so it
            // provides a safe lower bound for the tactical frontier.  This
            // direction remains useful to a parent even when later pruning
            // makes the qsearch result selective.
            best_lower_bound = true;
            if (best >= beta) {
                ++stats.has_legal_move_calls;
                if (!node_info.has_quick_legal_move && !state.has_legal_move()) {
                    // Stand-pat is not a legal continuation without a legal
                    // move: this is the terminal position the generation-first
                    // order detected before the cutoff, cached the same way.
                    const int score = terminal_score(checked, side_to_move, ply);
                    if (use_qsearch_cache) {
                        store_qsearch_cache(qsearch_key, score, false);
                    }
                    return score;
                }
                ++stats.qsearch_stand_pat_cutoffs;
                path_selective_bound = true;
                path_lower_bound = true;
                if (use_qsearch_cache) {
                    store_qsearch_cache(qsearch_key, best, true);
                }
                if (!path_repetition_sensitive) {
                    // Stand-pat is a legal continuation, so it is a proven
                    // lower bound for the tactical frontier.
                    table_access.store(qsearch_transposition_key, qsearch_table_depth(qdepth), best,
                                       TranspositionBound::lower, Move::no_move(), ply, false,
                                       qsearch_eval);
                }
                return best;
            }
        }

        FrameScratchLease lease(*frame_scratch);
        MoveMetadataList& moves = lease.slot().moves;
        moves.clear();
        ++stats.qsearch_move_generations;
        const bool has_legal_move = checked ?
            (state.legal_search_moves_with_metadata(moves, true), !moves.empty()) :
            state.legal_tactical_search_moves_with_metadata(
                moves, qdepth < quiescence_check_depth_limit, node_info.has_quick_legal_move);
        if (!has_legal_move) {
            const int score = terminal_score(checked, side_to_move, ply);
            if (use_qsearch_cache) {
                store_qsearch_cache(qsearch_key, score, false);
            }
            return score;
        }
        if (is_forced_draw_status(draw_status) || (ply > 0 && claimable_draw)) {
            return draw_value(side_to_move);
        }

        // At this boundary the tactical generator deliberately stops probing
        // quiet checks.  Even when no capture remains, the stand-pat value is
        // therefore only a bounded lower estimate rather than a complete
        // qsearch frontier.  Preserve that provenance before the empty-list
        // cache path below; terminal and forced-draw returns above remain exact.
        const bool quiet_check_horizon_reached = !checked &&
            qdepth >= quiescence_check_depth_limit;
        if (quiet_check_horizon_reached) {
            path_selective_bound = true;
        }
        if (!checked) {
            alpha = std::max(alpha, best);
            if (qdepth >= kMaximumQuiescenceDepth) {
                if (!moves.empty()) {
                    path_selective_bound = true;
                }
                path_lower_bound = best_lower_bound;
                if (use_qsearch_cache) {
                    // The stand-pat score is a valid lower bound, but it is
                    // not exact when the tactical frontier still contains
                    // captures or checks that the safety horizon prevents us
                    // from searching.  Reusing it is safe only as a proven
                    // fail-high for a later window.
                    store_qsearch_cache(qsearch_key, best, true);
                }
                return best;
            }
            if (moves.empty()) {
                path_lower_bound = best_lower_bound;
                if (use_qsearch_cache) {
                    store_qsearch_cache(qsearch_key, best, quiet_check_horizon_reached);
                }
                return best;
            }
        }

        // Qsearch move generation and pruning depend on qdepth and on the
        // move that led into the node. The shared TT key contains the board
        // and rule-clock identity but not these qsearch-only dimensions, so
        // the worker-local cache below includes them.

        // Pawn history is read only when a quiet move is ranked.  For checked
        // evasion searches initialize eagerly; for normal qsearch nodes pass
        // nullptr and let score_quiescence_quiet_checks() materialize the
        // context lazily only if Stage::quiet_checks is actually reached.
        NoInitArray<SearchHistoryContext, 1> history_storage;
        std::optional<Move> tt_move;
        if (tt_entry.has_value() && !tt_entry->best_move.is_no_move()) {
            tt_move = tt_entry->best_move;
        }

        if (checked) {
            init_history_context(history_storage[0], ply, previous_move, state.pawn_key());
        }
#ifndef NDEBUG
        else {
            // Poison the unreachable context in debug builds until lazy
            // Stage::quiet_checks initialization overwrites it.
            std::memset(history_storage.data(), 0xAA, sizeof(SearchHistoryContext));
        }
#endif
        struct LazyQHistoryCtx {
            SearchContext* self;
            const GameState* state;
            SearchHistoryContext* storage;
            int ply;
            std::optional<Move> previous_move;
        } lazy_history_ctx{this, &state, &history_storage[0], ply, previous_move};
        SearchMovePicker& picker = lease.emplace_picker(
            ordering, state, moves, tt_move,
            checked ? &history_storage[0] : nullptr,
            checked ? SearchMovePicker::Mode::evasion : SearchMovePicker::Mode::quiescence,
            Move::no_move(), nullptr, side_to_move);
        if (!checked) {
            picker.set_lazy_history(
                [](void* raw) noexcept -> const SearchHistoryContext* {
                    auto* ctx = static_cast<LazyQHistoryCtx*>(raw);
                    ctx->self->init_history_context(
                        *ctx->storage, ctx->ply, ctx->previous_move, ctx->state->pawn_key());
                    return ctx->storage;
                },
                &lazy_history_ctx);
        }
        const Square previous_destination = previous_move.has_value() ?
            previous_move->to() : Square::from_index(Square::kInvalid);
        const int futility_base = !checked && best > -kMateThreshold ?
            best + kQuiescenceFutilityMargin : -kInfinity;
        int move_count = 0;
        while (const MoveMetadata* candidate =
                   checked ? picker.next_evasion() : picker.next_quiescence()) {
            const MoveMetadata& metadata = *candidate;
            // The stop flags are already sampled once per node entry
            // (count_node above), so no per-candidate interrupt check is
            // needed here: an external stop only widens abort latency by the
            // remainder of this node's candidate-prune tail, and no candidate
            // can recurse without passing a child node-entry sample.
            if (!checked &&
                qdepth >= quiescence_check_depth_limit - 1 &&
                metadata.gives_check &&
                !metadata.is_capture() &&
                metadata.move.promotion() == Promotion::none &&
                !narrow_deep_quiet_check_candidate(state, metadata)) {
                // The bounded quiet-check continuation deliberately omits
                // this candidate at the edge of the qsearch check horizon.
                // Do not let the remaining stand-pat score masquerade as an
                // exact regular-search leaf.
                path_selective_bound = true;
                continue;
            }
            const Move move = metadata.move;
            const bool capture = metadata.is_capture();
            const bool promotion = move.promotion() != Promotion::none;
            const bool protects_previous_destination = previous_move.has_value() &&
                metadata.move.to() == previous_destination;
            ++move_count;

            // Follow Stockfish 19's qsearch ordering of cheap pruning: the
            // previous move's destination is protected from futility, the
            // first two tactical candidates get a futility/SEE test, and a
            // final SEE floor keeps poisoned captures out of the frontier.
            // Checked nodes have no stand-pat bound and therefore search all
            // generated evasions.
            if (!checked && best > -kMateThreshold) {
                if (!metadata.gives_check && !protects_previous_destination &&
                    futility_base > -kMateThreshold && !promotion) {
                    const bool materially_interesting = metadata.see_score >= 0 ||
                        piece_value(metadata.captured_piece) >= piece_value(PieceType::rook);
                    if (move_count > kQuiescenceFutilityMoveLimit &&
                        !materially_interesting) {
                        path_selective_bound = true;
                        ++stats.delta_prunes;
                        continue;
                    }
                    const int futility_value =
                        futility_base + piece_value(metadata.captured_piece);
                    if (futility_value <= alpha) {
                        path_selective_bound = true;
                        if (futility_value > best) {
                            // This margin-based estimate is not a searched
                            // continuation, so it cannot remain the node's
                            // lower-bound certificate if it raises best.
                            best = futility_value;
                            best_lower_bound = false;
                        }
                        ++stats.delta_prunes;
                        continue;
                    }
                    if (capture && metadata.see_score < alpha - futility_base) {
                        path_selective_bound = true;
                        const int see_floor = std::min(alpha, futility_base);
                        if (see_floor > best) {
                            // The SEE floor is a pruning estimate rather than
                            // a proven child score; do not expose it as a
                            // lower bound after negation.
                            best = see_floor;
                            best_lower_bound = false;
                        }
                        ++stats.see_prunes;
                        continue;
                    }
                }

                // Quiet checks remain part of Koi's bounded qsearch
                // extension; ordinary quiet moves are not in the tactical
                // generator and are rejected defensively here.
                if (!capture && !metadata.gives_check && !promotion) {
                    path_selective_bound = true;
                    continue;
                }
                const QuiescenceCapturePrune capture_prune =
                    SearchPolicy::quiescence_capture(
                        checked, capture, metadata.gives_check, promotion,
                        metadata.see_score, piece_value(metadata.captured_piece), best, alpha);
                if (capture_prune == QuiescenceCapturePrune::static_exchange) {
                    path_selective_bound = true;
                    ++stats.see_prunes;
                    continue;
                }
                if (capture_prune == QuiescenceCapturePrune::delta) {
                    path_selective_bound = true;
                    ++stats.delta_prunes;
                    continue;
                }
            }
            if (metadata.gives_check &&
                (checked || qdepth < quiescence_check_depth_limit)) {
                ++stats.qchecks;
            }
            if (!make_observed(state, metadata, ply, position_key)) {
                // A current-position metadata record should always apply. If
                // the defensive make path rejects it, the generated frontier
                // was not searched completely and cannot be reported as an
                // exact qsearch result.
                path_selective_bound = true;
                continue;
            }
            bool child_repetition_sensitive = false;
            bool child_selective_bound = false;
            bool child_lower_bound = false;
            const int score = -quiescence(state, -beta, -alpha, ply + 1, qdepth + 1,
                                          metadata.move, &child_repetition_sensitive,
                                          &child_selective_bound, &child_lower_bound);
            unmake_observed(state, ply + 1);
            if (aborted) {
                return 0;
            }
            path_repetition_sensitive = path_repetition_sensitive ||
                child_repetition_sensitive;
            const bool child_score_is_selective_upper =
                child_selective_bound && child_lower_bound;
            if (child_selective_bound) {
                if (child_score_is_selective_upper) {
                    // The child proved a lower bound from its own side to
                    // move. Negation turns that into an upper bound for this
                    // qsearch node. Retain the strongest such challenger and
                    // decide whether it matters only after the final best
                    // lower bound is known.
                    selective_upper_bound = std::max(selective_upper_bound, score);
                } else {
                    // A selective result without a directional certificate
                    // may hide a stronger continuation even when its scout
                    // score failed low.
                    unknown_selective_child = true;
                }
            }
            // A known child lower bound becomes a safe upper bound after
            // negation. If it is already no better than the parent's current
            // best score, it cannot affect this node's result. An unknown
            // selective direction, however, may hide a stronger continuation
            // even when its returned score failed low, so it always taints the
            // parent provenance.
            path_selective_bound = path_selective_bound ||
                (child_selective_bound && !child_score_is_selective_upper);
            const bool child_score_lower_bound = !child_selective_bound &&
                !child_score_is_selective_upper && score > alpha;
            if (score > best) {
                best_lower_bound = child_score_lower_bound;
                best_move = metadata.move;
            } else if (score == best && child_score_lower_bound) {
                best_lower_bound = true;
            }
            best = std::max(best, score);
            // Tighten the window for every child so later siblings can still
            // produce a fail-high cutoff. Provenance is tracked separately
            // through path_selective_bound / best_lower_bound; freezing the
            // window for selective children suppresses pruning entirely and
            // makes a wide tactical frontier explode.
            alpha = std::max(alpha, score);
            if (alpha >= beta) {
                path_selective_bound = true;
                path_lower_bound = best_lower_bound;
                // A selective child result is a lower bound from the child's
                // point of view.  After negation it is an upper bound here,
                // so this cutoff is not proof that the current qsearch node
                // reaches beta.  Do not cache it as a lower bound; a later
                // probe could otherwise turn an unproven upper estimate into
                // a false fail-high.
                if (use_qsearch_cache && !path_repetition_sensitive &&
                    !child_selective_bound) {
                    store_qsearch_cache(qsearch_key, best, true);
                }
                if (best_lower_bound && !path_repetition_sensitive) {
                    // The best score is a proven floor from a non-selective
                    // child, so the shared table may keep it.
                    table_access.store(qsearch_transposition_key, qsearch_table_depth(qdepth), best,
                                       TranspositionBound::lower, best_move, ply, false,
                                       qsearch_eval);
                }
                break;
            }
        }
        // A non-cutoff qsearch result can still be an upper bound because a
        // child was searched through a null window. Keep the cache conservative:
        // only terminal/stand-pat values and proven lower cutoffs are stored.
        // This avoids turning a selective qsearch estimate into an exact TT
        // value while still making repeated fail-high frontiers cheap.
        // A selective child whose direction is known can be harmless once a
        // later candidate has a higher lower bound. Keep its upper bound until
        // the final best score is known instead of permanently tainting the
        // whole qsearch node merely because it was searched first.
        path_selective_bound = path_selective_bound ||
            unknown_selective_child ||
            (selective_upper_bound > -kInfinity &&
             (selective_upper_bound > best ||
              (selective_upper_bound == best && !best_lower_bound)));
        if (repetition_sensitive_path != nullptr) {
            *repetition_sensitive_path = path_repetition_sensitive;
        }
        path_lower_bound = best_lower_bound;
        if (!path_repetition_sensitive) {
            // Without a selective cutoff and with a raised alpha every
            // generated tactical candidate was searched, so the fail-soft
            // result is exact at this horizon.  A proven floor is still
            // useful when pruning touched the frontier, but it must stay a
            // lower bound.
            if (!path_selective_bound && best > original_alpha) {
                table_access.store(qsearch_transposition_key, qsearch_table_depth(qdepth), best,
                                   TranspositionBound::exact, best_move, ply, false,
                                   qsearch_eval);
            } else if (best_lower_bound && best > original_alpha) {
                table_access.store(qsearch_transposition_key, qsearch_table_depth(qdepth), best,
                                   TranspositionBound::lower, best_move, ply, false,
                                   qsearch_eval);
            } else if (best <= original_alpha) {
                table_access.store(qsearch_transposition_key, qsearch_table_depth(qdepth), best,
                                   TranspositionBound::upper, best_move, ply, false,
                                   qsearch_eval);
            }
        }
        return best;
    }

int SearchContext::negamax(GameState& state, int depth, int alpha, int beta, int ply,
                           PrincipalVariation& pv,
                           std::optional<Move> previous_move,
                           bool allow_null_pruning,
                           int check_extensions_remaining,
                           Move excluded_move,
                           bool* repetition_sensitive_path,
                           bool* selective_bound_path,
                           bool* root_authoritative_path,
                           bool* lower_bound_path,
                           int singular_extensions_remaining,
                           const bool expected_cut) {
        bool path_repetition_sensitive = false;
        const PathFlagGuard repetition_path_guard{
            repetition_sensitive_path, &path_repetition_sensitive};
        bool path_selective_bound = false;
        if (selective_bound_path != nullptr) {
            *selective_bound_path = false;
        }
        if (root_authoritative_path != nullptr) {
            *root_authoritative_path = false;
        }
        bool path_lower_bound = false;
        if (lower_bound_path != nullptr) {
            *lower_bound_path = false;
        }
        const PathFlagGuard lower_bound_path_guard{
            lower_bound_path, &path_lower_bound};
        const PathFlagGuard selective_bound_path_guard{
            selective_bound_path, &path_selective_bound};
        const bool excluded_search = !excluded_move.is_no_move();
        SearchFrame& parent_frame = ply > 0 ?
            stack.frame(static_cast<std::size_t>(ply - 1)) : stack.frame(0);
        const int prior_reduction = (!excluded_search && ply > 0) ?
            parent_frame.reduction : 0;
        // A reduction belongs to exactly one real child. Consume it before
        // depth-boundary returns too, because a reduced child can enter
        // qsearch without reaching the normal frame setup below. Excluded
        // singular probes run at the parent ply and must not consume the
        // parent's pending reduction.
        if (!excluded_search && ply > 0) {
            parent_frame.reduction = 0;
        }
        if (ply == 0 && !excluded_search) {
            root_move_score_count = 0;
            begin_profile_root_pass();
        }
        if (depth <= 0) {
            return quiescence(state, alpha, beta, ply, 0, previous_move,
                              &path_repetition_sensitive, &path_selective_bound,
                              &path_lower_bound);
        }
        if (ply >= static_cast<int>(SearchStack::kCapacity) - 2) {
            // The fixed stack guard is a last-resort horizon, not a license
            // to ignore terminal rules.  Let qsearch perform its compact
            // legal/terminal/draw handling for either side to move; a direct
            // static evaluation here would mis-score stalemate and a
            // rule-drawn position reached at the defensive boundary.
            const int score = quiescence(
                state, alpha, beta, ply, 0, previous_move,
                &path_repetition_sensitive, &path_selective_bound,
                &path_lower_bound);
            // A quiet nonterminal position can have an empty qsearch
            // frontier, in which case qsearch quite correctly returns its
            // stand-pat evaluation without setting a selective flag.  At
            // this regular-search stack boundary that value is still only a
            // safety horizon, not a nominal-depth proof. Terminal and
            // forced-draw positions remain authoritative; a claimable draw is
            // an option and therefore remains a nonterminal safety horizon.
            if (!state.is_terminal()) {
                path_selective_bound = true;
            }
            return score;
        }
        if (!count_node(false)) {
            return 0;
        }
        record_ply(ply);
        // Fetch node-entry state in one cross-TU call instead of seven separate
        // PIMPL queries, and run draw_status / repetition detection once.
        const SearchNodeInfo node_info = state.search_node_info();
        path_repetition_sensitive = node_info.repetition_sensitive;
        const std::uint64_t position_key = node_info.position_key;
        const int halfmove_clock = node_info.halfmove_clock;
        const std::uint64_t transposition_key = search_transposition_key(
            position_key, halfmove_clock, node_info.repetition_history_suppressed);
        table_access.prefetch(transposition_key);

        // Quiescence performs its own terminal-aware tactical/evasion move
        // generation. Do not build and annotate the full legal move list here
        // only to discard it immediately at the depth boundary.
        const bool checked = node_info.in_check;
        const bool repetition_sensitive = path_repetition_sensitive;
        const Color side_to_move = node_info.side_to_move;
        const std::size_t node_piece_count = node_info.piece_count;
        SearchFrame& frame = stack.frame(static_cast<std::size_t>(std::max(ply, 0)));
        // Singular probes recurse at the same ply while temporarily excluding
        // the current TT move.  Stockfish 19 keeps the parent node's
        // static-evaluation and TT-PV snapshot for that probe; preserve it
        // before the ordinary node initialization below so the reduced
        // alternative search does not change its own reference point.  The
        // snapshot is read only by excluded probes, so ordinary nodes skip
        // the copy.
        std::optional<SearchFrame> inherited_frame;
        if (excluded_search) {
            inherited_frame = frame;
        }
        frame.previous_move = previous_move.value_or(Move::no_move());
        frame.in_check = checked;
        frame.move_count = 0;
        frame.reduction = 0;
        // cutoff_count is intentionally not cleared here: the parent owns this
        // slot and clears it once before its first candidate, so fail-high
        // counts accumulate across siblings for the LMR late-move signal.
        // Re-zeroing it at every child entry made that signal a permanent 0/1.
        frame.static_eval = excluded_search ? inherited_frame->static_eval : 0;
        frame.static_eval_valid = excluded_search ? inherited_frame->static_eval_valid : false;
        frame.tt_pv = excluded_search ? inherited_frame->tt_pv : false;
        frame.had_tt_move = false;
        if (ply + 1 < static_cast<int>(SearchStack::kCapacity)) {
            // The current node reads the cutoff count owned by its immediate
            // child while deciding later-sibling LMR. Clear that slot before
            // the first candidate so an early make/prune failure cannot make
            // a stale cutoff from a prior path look like live feedback.  Each
            // searched child then increments the slot on its fail-high and the
            // count accumulates for the rest of this node's move loop.
            stack.frame(static_cast<std::size_t>(ply + 1)).cutoff_count = 0;
        }
        FrameScratchLease lease(*frame_scratch);
        MoveMetadataList* moves_ptr = nullptr;
        bool moves_generated = false;
        const auto ensure_moves = [&]() -> const MoveMetadataList& {
            if (!moves_generated) {
                moves_generated = true;
                MoveMetadataList& moves = lease.slot().moves;
                moves_ptr = &moves;
                moves.clear();
                if (ply == 0 && root_moves != nullptr) {
                    moves = *root_moves;
                } else {
                    state.legal_search_moves_with_metadata(
                        moves, true, CheckFlagMode::quiet_moves_only);
                }
                if (excluded_search) {
                    // MoveMetadataList is a fixed container; compact the excluded move
                    // without allocating and without exposing an alternate generator.
                    std::size_t write_index = 0;
                    const std::size_t original_move_count = moves.size();
                    for (std::size_t read_index = 0; read_index < original_move_count; ++read_index) {
                        if (moves[read_index].move != excluded_move) {
                            moves[write_index++] = moves[read_index];
                        }
                    }
                    moves.resize(write_index);
                }
            }
            return *moves_ptr;
        };
        const DrawStatus draw_status = node_info.draw_status;
        const bool claimable_draw = is_claimable_draw_status(draw_status);
        if (ply == 0 || excluded_search) {
            const MoveMetadataList& moves = ensure_moves();
            if (moves.empty() && !excluded_search) {
                return terminal_score(checked, side_to_move, ply);
            }
            // Automatic/dead draws are properties of the current position, not
            // of the remaining move subset. A claimable draw is different: it is
            // a legal zero-valued option for the side to move, so the move loop
            // must still be allowed to discover a better continuation.
            if (is_forced_draw_status(draw_status)) {
                return draw_value(side_to_move);
            }
            if (moves.empty()) {
                return claimable_draw ? draw_value(side_to_move) :
                    (excluded_search ? alpha : terminal_score(checked, side_to_move, ply));
            }
        } else {
            if (!checked) {
                if (is_forced_draw_status(draw_status) || claimable_draw) {
                    // Without check, even a zero-move stalemate returns draw_value,
                    // so a forced or claimable draw at ply > 0 needs neither
                    // has_legal_move() nor movegen.
                    return draw_value(side_to_move);
                }
            } else {
                if (!state.has_legal_move()) {
                    return terminal_score(true, side_to_move, ply);
                }
                if (is_forced_draw_status(draw_status) || claimable_draw) {
                    return draw_value(side_to_move);
                }
            }
        }
        if (claimable_draw) {
            // At root (ply == 0), a claim is an available floor, not a forced terminal result.
            // Raise the lower edge before node-type selection so a null
            // window with beta <= 0 can use the claim as a valid cutoff.
            alpha = std::max(alpha, draw_value(side_to_move));
            if (alpha >= beta) {
                path_selective_bound = true;
                path_lower_bound = true;
                return alpha;
            }
        }
        const bool short_timed_root = ply == 0 && checked &&
            time_manager.time_budget().has_value() &&
            *time_manager.time_budget() < kShortTimedFallbackMinimum;
        int child_check_extensions_remaining = check_extensions_remaining;
        int child_singular_extensions_remaining = singular_extensions_remaining;
        const bool check_extension_applied = SearchPolicy::check_extension(
            checked, depth, short_timed_root, check_extensions_remaining);
            if (check_extension_applied) {
                ++stats.check_extensions;
                ++depth;
                --child_check_extensions_remaining;
            }
        // Mate-distance pruning keeps a delayed mate from displacing a mate
        // already found nearer to the root. A checked node with an available
        // extension gets the tactical horizon first; otherwise the tightened
        // mate window can discard the very checking line the extension is
        // meant to inspect.
        if (!excluded_search && ply > 0) {
            if (!checked && !node_info.has_quick_legal_move && !state.has_legal_move()) {
                return terminal_score(checked, side_to_move, ply);
            }
            alpha = std::max(alpha, -kMateScore + ply);
            beta = std::min(beta, kMateScore - ply - 1);
            if (alpha >= beta) {
                // The tightened mate window avoided searching this node, so
                // the collapsed boundary is a bound rather than a
                // nominal-depth exact result for the parent.
                path_selective_bound = true;
                return alpha;
            }
        }

        bool features_ready = false;
        const auto ensure_features = [&]() -> const PositionFeatures& {
            PositionFeatures& cached_features = lease.slot().features_pool[0];
            if (!features_ready) {
                features_ready = true;
                if (state.position_features_into(cached_features)) {
                    ++stats.position_feature_extractions;
                }
            }
            return cached_features;
        };
        // The tactic flag is consumed only by pruning gates that run after the
        // transposition probe, and several early-return paths never reach one.
        // Defer the scan of the move list to the first use and memoize it.
        // The value depends only on the node-entry `checked` snapshot and on
        // the legal move list, and `moves` is no longer modified after the
        // excluded-move compaction above, so every use observes the same
        // boolean the eager scan produced at node entry.
        std::optional<bool> tactical_position_value;
        const auto tactical_position = [&]() -> bool {
            if (!tactical_position_value.has_value()) {
                if (checked) {
                    tactical_position_value = true;
                } else {
                    const MoveMetadataList& current_moves = ensure_moves();
                    tactical_position_value = std::any_of(
                        current_moves.begin(), current_moves.end(),
                        [](const MoveMetadata& metadata) {
                            return metadata.is_capture() || metadata.gives_check ||
                                metadata.move.promotion() != Promotion::none;
                        });
                }
            }
            return *tactical_position_value;
        };
        // The transposition probe runs before the static evaluation: a hit can
        // carry the unadjusted evaluation from an earlier visit, and an early
        // cutoff should not pay for evaluate().  This mirrors the reference
        // engine, where the TT lookup precedes both eval and razoring.  The
        // original window is captured first so a TT floor cannot change how
        // this node's bound is classified at the store site.
        const bool pv_node = beta - alpha > 1;
        const bool cut_node = !pv_node && expected_cut;
        const int original_alpha = alpha;
        const int original_beta = beta;
        NoInitArray<SearchHistoryContext, 1> history_storage;
        bool pawn_key_ready = false;
        std::uint64_t cached_pawn_key = 0;
        const auto ensure_pawn_key = [&]() noexcept -> std::uint64_t {
            if (!pawn_key_ready) {
                pawn_key_ready = true;
                cached_pawn_key = node_info.pawn_key();
            }
            return cached_pawn_key;
        };
        bool history_ready = false;
        const auto ensure_history = [&]() -> const SearchHistoryContext& {
            if (!history_ready) {
                history_ready = true;
                init_history_context(history_storage[0], ply, previous_move, ensure_pawn_key());
            }
            return history_storage[0];
        };
        std::optional<Move> tt_move;
        // Consume the probe result in place so the normalized entry is not
        // copied a second time after probe() already built it.
        std::optional<TranspositionEntry> tt_entry = table_access.probe(transposition_key, ply);
        int tt_lower_bound_floor = -kInfinity;
        if (tt_entry.has_value()) {
            ++stats.tt_hits;
            if (!tt_entry->best_move.is_no_move() && tt_entry->best_move != excluded_move) {
                tt_move = tt_entry->best_move;
            }
            if (!claimable_draw && !excluded_search && !repetition_sensitive && !pv_node && ply > 0 &&
                tt_entry->depth >= depth) {
                if (tt_entry->bound == TranspositionBound::exact) {
                    return tt_entry->score;
                }
                if (tt_entry->bound == TranspositionBound::lower) {
                    // Every depth-valid lower bound is a floor, including a
                    // bound that is already below the current alpha.  A later
                    // selective path must not contradict it merely because
                    // alpha was tightened before the floor was recorded.
                    tt_lower_bound_floor = tt_entry->score;
                    alpha = std::max(alpha, tt_entry->score);
                } else {
                    beta = std::min(beta, tt_entry->score);
                }
                if (alpha >= beta) {
                    // A depth-valid quiet TT lower bound is a proven cut, but
                    // it bypasses the normal move loop and would otherwise
                    // never reinforce the worker-local ordering state.  Use
                    // a half-depth update so a stale/colliding entry cannot
                    // dominate a move that was searched at full depth.  The
                    // generated metadata check keeps this limited to a legal
                    // quiet move in the current position.
                    if (tt_entry->bound == TranspositionBound::lower &&
                        !tt_entry->best_move.is_no_move()) {
                        reinforce_tt_lower_quiet(
                            state, tt_entry->best_move, depth, ply, previous_move,
                            side_to_move, moves_ptr, history_ready,
                            history_storage[0], node_info);
                    }
                    // A bound-only TT cutoff is a valid window result, but
                    // it is not an exact nominal-depth score for the caller.
                    // Propagate that distinction so a parent PVS/root line
                    // re-searches before promoting the value to exact data.
                    path_selective_bound = true;
                    path_lower_bound = tt_entry->bound == TranspositionBound::lower;
                    return tt_entry->score;
                }
            }
        }
        if (ply == 0 && !excluded_search && root_move_hint.has_value() &&
            std::find_if(moves_ptr->begin(), moves_ptr->end(), [this](const MoveMetadata& metadata) {
                return metadata.move == *root_move_hint;
            }) != moves_ptr->end()) {
            tt_move = root_move_hint;
        }
        // The child uses this to tell whether the first searched move here was
        // the transposition move, so refutation feedback only punishes an
        // early non-TT quiet move.
        frame.had_tt_move = tt_move.has_value();
        if (!excluded_search) {
            // PV provenance survives transposition; bound type alone cannot
            // recover it, so an entry marked PV keeps the stronger gates.
            frame.tt_pv = pv_node || (tt_entry.has_value() && tt_entry->pv);
        }

        int static_eval = 0;
        bool static_eval_valid = false;
        int raw_static_eval = kNoEvaluation;
        CorrectionKeys correction_keys;
        bool correction_keys_valid = false;
        if (checked) {
            const int previous_ply = ply - 2;
            if (previous_ply >= 0 && stack.frame(static_cast<std::size_t>(previous_ply))
                    .static_eval_valid) {
                static_eval = stack.frame(static_cast<std::size_t>(previous_ply)).static_eval;
                static_eval_valid = true;
            }
        } else if (excluded_search) {
            static_eval = inherited_frame->static_eval;
            static_eval_valid = inherited_frame->static_eval_valid;
        } else {
            // The raw evaluator score is cached; the bounded correction is
            // applied on top of it so the cache stays perspective-raw.  A
            // transposition hit may already carry the unadjusted evaluation
            // from an earlier visit, in which case evaluate() is skipped.
            const int raw_eval = (tt_entry.has_value() && tt_entry->eval != kNoEvaluation) ?
                tt_entry->eval : evaluate_with_key(state, side_to_move, position_key);
            raw_static_eval = raw_eval;
            if (ply == 0) {
                frame.material_signature_valid = false;
            }
            const Move two_ply_ago_move = ply >= 2 ?
                stack.frame(static_cast<std::size_t>(ply - 1)).previous_move :
                Move::no_move();
            init_correction_keys(*node_info.piece_bitboards, side_to_move, ensure_pawn_key(),
                                 correction_keys, &frame, two_ply_ago_move);
            correction_keys_valid = true;
            static_eval = raw_eval + ordering.correction_value(
                correction_keys.pawn, correction_keys.material, correction_keys.king,
                correction_keys.minor, correction_keys.major,
                correction_keys.continuation, correction_keys.has_continuation);
            static_eval_valid = true;
        }
        frame.static_eval = static_eval;
        frame.static_eval_valid = static_eval_valid;
        const SearchFrame& grandparent_frame = ply > 1 ?
            stack.frame(static_cast<std::size_t>(ply - 2)) : frame;
        bool improving = static_eval_valid && grandparent_frame.static_eval_valid &&
            static_eval > grandparent_frame.static_eval;
        const bool opponent_worsening = static_eval_valid && parent_frame.static_eval_valid &&
            static_eval > -parent_frame.static_eval;
        // Hindsight compensation is one of Stockfish 19's safeguards around
        // LMR: a reduced child that makes the static position worse deserves
        // a little extra depth, while a reduced child that improves the
        // evaluation need not be paid back.  Keep it outside excluded
        // singular probes, whose depth is intentionally controlled by the
        // singular gate itself.
        if (!excluded_search && static_eval_valid && parent_frame.static_eval_valid) {
            if (prior_reduction >= kHindsightExtendMinReduction && !opponent_worsening &&
                depth < kMaximumSearchDepth) {
                ++depth;
            }
            if (prior_reduction >= kHindsightReduceMinReduction && depth >= 2 &&
                static_eval + parent_frame.static_eval > kHindsightReduceEvalSumThreshold) {
                --depth;
            }
        }
        // game_phase() is a pure function of the maintained piece bitboards.
        // Nothing between this point and the move loop can change piece
        // counts: the null probe restores the position, and the move loop
        // restores it between candidates (make/unmake), with captures and
        // promotions never observed by the quiet-only gates below.  Compute
        // it once for all three consumers instead of once per use.
        int cached_node_game_phase = -1;
        const auto node_game_phase = [&]() noexcept -> int {
            if (cached_node_game_phase < 0) {
                const auto& node_bitboards = *node_info.piece_bitboards;
                constexpr std::size_t kPhaseKnightIdx = static_cast<std::size_t>(PieceType::knight);
                constexpr std::size_t kPhaseBishopIdx = static_cast<std::size_t>(PieceType::bishop);
                constexpr std::size_t kPhaseRookIdx = static_cast<std::size_t>(PieceType::rook);
                constexpr std::size_t kPhaseQueenIdx = static_cast<std::size_t>(PieceType::queen);
                cached_node_game_phase = std::min(
                    static_cast<int>(std::popcount(
                        node_bitboards[0][kPhaseKnightIdx] | node_bitboards[1][kPhaseKnightIdx] |
                        node_bitboards[0][kPhaseBishopIdx] | node_bitboards[1][kPhaseBishopIdx])) +
                        2 * static_cast<int>(std::popcount(
                            node_bitboards[0][kPhaseRookIdx] | node_bitboards[1][kPhaseRookIdx])) +
                        4 * static_cast<int>(std::popcount(
                            node_bitboards[0][kPhaseQueenIdx] | node_bitboards[1][kPhaseQueenIdx])),
                    24);
            }
            return cached_node_game_phase;
        };
        const bool depth_one_quiet_candidate = !claimable_draw && !checked && depth == 1;
        std::optional<bool> phase_rich_quiet_position_value;
        const auto phase_rich_quiet_position = [&]() -> bool {
            if (!phase_rich_quiet_position_value.has_value()) {
                phase_rich_quiet_position_value =
                    depth_one_quiet_candidate && node_game_phase() >= 8 && !tactical_position();
            }
            return *phase_rich_quiet_position_value;
        };
        const bool check_ply1_quiet_forcing = !checked && depth == 1 && ply == 1;
        const bool check_root_direct_forcing =
            !checked && depth == 1 && ply == 0 && allow_root_forcing_extension;
        const bool defer_depth_one_quiet_futility =
            check_ply1_quiet_forcing || check_root_direct_forcing;
        if (depth_one_quiet_candidate && !pv_node) {
            if (depth <= 1 && alpha > -kInfinity &&
                static_eval + kRazorMarginPerDepthSquared * depth * depth <= alpha &&
                phase_rich_quiet_position()) {
                bool razor_selective_bound = false;
                bool razor_lower_bound = false;
                const int razor_score = quiescence(state, alpha, beta, ply, 0,
                                                   previous_move,
                                                   &path_repetition_sensitive,
                                                   &razor_selective_bound,
                                                   &razor_lower_bound);
                if (!aborted && razor_score <= alpha) {
                    // Razoring replaces the nominal regular horizon with a
                    // qsearch upper-bound probe. It can safely prune this
                    // node, but its score must not be promoted through the
                    // recursive boundary as a full-depth child result.
                    path_selective_bound = true;
                    path_lower_bound = razor_lower_bound;
                    ++stats.razoring_prunes;
                    return razor_score;
                }
            }
        }

        // The transposition probe, the original-window capture, and the
        // PV/TT-move bookkeeping now run before the static evaluation so a
        // TT hit can supply the unadjusted eval; see the block above.

        // Interior Syzygy WDL probe.  Opt-in and off by default; the root probe
        // keeps its own gate.  Only quiet, non-repetition-sensitive interior
        // nodes at or below the configured remaining depth may cut off, and a
        // decisive result is a proven bound rather than a nominal-depth exact
        // score for this node.
        if (tablebase.interior_depth >= kMinimumSyzygyInteriorDepth && ply > 0 &&
            !excluded_search && !claimable_draw && !repetition_sensitive &&
            depth >= tablebase.interior_depth) {
            if (const std::optional<int> tablebase_score = probe_tablebase(state, depth);
                tablebase_score.has_value()) {
                ++stats.tbhits;
                path_selective_bound = true;
                path_lower_bound = *tablebase_score > 0;
                return *tablebase_score;
            }
        }

        // Null move is a cut-node probe.  Applying it at the root or on a PV
        // node lets a reduced, non-PV result masquerade as the authoritative
        // root score (especially during aspiration), and can also corrupt the
        // principal variation's first move.  Keep the compatibility policy
        // unchanged, but enforce the node-type boundary at its live call site.
        const bool null_move_shape_allowed = allow_null_pruning && !claimable_draw &&
            !excluded_search && ply >= null_verification_min_ply &&
            ply > 0 && !pv_node;
        const bool null_move_allowed = null_move_shape_allowed && !repetition_sensitive;
        if (repetition_sensitive &&
            SearchPolicy::null_move(
                depth, alpha, beta, checked, null_move_shape_allowed).eligible) {
            ++stats.null_repetition_skips;
        }
        const bool parent_has_non_pawn_material = node_info.has_non_pawn_material(side_to_move);
        const bool opponent_has_non_pawn_material =
            node_info.has_non_pawn_material(opposite(side_to_move));
        const bool pawn_endgame = !parent_has_non_pawn_material ||
            !opponent_has_non_pawn_material;
        const DynamicNullMoveDecision null_move_decision = SearchPolicy::dynamic_null_move(
            depth, alpha, beta, static_eval, checked,
            null_move_allowed, pawn_endgame);
        if (null_move_decision.eligible && halfmove_clock < kNullMoveRuleSafetyHalfmoves) {
            if (make_null_observed(state, ply, position_key)) {
                PrincipalVariation& null_pv = lease.slot().child_pv;
                null_pv.clear();
                const int null_depth = std::max(
                    0, depth - null_move_decision.reduction);
                bool null_repetition_sensitive = false;
                bool null_selective_bound = false;
                const int null_score = -negamax(
                    state, null_depth, -beta, -beta + 1, ply + 1, null_pv,
                    std::optional<Move>{Move::no_move()}, false,
                    child_check_extensions_remaining, Move::no_move(),
                    &null_repetition_sensitive, &null_selective_bound,
                    nullptr, nullptr, kMaximumSingularExtensionsPerPath,
                    !cut_node);
                path_repetition_sensitive = path_repetition_sensitive ||
                    null_repetition_sensitive;
                unmake_null_observed(state, ply + 1);
                if (aborted) {
                    return 0;
                }
                if (null_score >= beta) {
                    int verified_score = null_score;
                    // NMP requires static_eval >= beta and retains >= 1 regular
                    // ply below the probe, so a fail-high is safe even when
                    // the reduced null subtree pruned selectively (LMR, RFP,
                    // qsearch stand-pat); still track path_selective_bound so
                    // root provenance remains conservative.
                    bool null_cutoff_proven = true;
                    const bool verify_null = null_move_decision.verify ||
                        node_piece_count <= kNullMoveSparsePieceLimit ||
                        node_game_phase() < 8;
                    // A verification search may not start another nested
                    // verification (Stockfish's nmpMinPly guard).
                    if (verify_null && null_verification_min_ply == 0) {
                        verified_score = run_null_verification(
                            state, null_depth, beta, ply, frame, lease.slot().child_pv,
                            previous_move, child_check_extensions_remaining,
                            path_repetition_sensitive, cut_node);
                        if (aborted) {
                            return 0;
                        }
                        null_cutoff_proven = verified_score >= beta;
                    }
                    // A null probe may report a spurious score at its reduced
                    // horizon (for example after the side to move passes in
                    // a zugzwang-like checking position).  Once verification
                    // runs, only its score is a proven lower bound at the
                    // verification horizon; returning/storing the original
                    // null score could overstate that bound even when the
                    // verification still reaches beta.
                    const int cutoff_score = verify_null ?
                        verified_score : null_score;
                    if (null_cutoff_proven && cutoff_score >= beta &&
                        cutoff_score < kMateThreshold) {
                        path_selective_bound = true;
                        // Verification removes the reduced-probe uncertainty,
                        // but null-move pruning is still a selective heuristic
                        // rather than a nominal-depth proof. Do not expose its
                        // score as a lower-bound direction: after negation a
                        // parent would otherwise treat it as a safe upper
                        // bound for an incompletely searched move.
                        path_lower_bound = false;
                        ++stats.null_cutoffs;
                        return cutoff_score;
                    }
                }
            }
        }

        // Stockfish 19 folds a static fail-high into the current-side
        // improving state after the null-move probe. That state feeds IIR,
        // ProbCut, and LMR; keeping the update after verification avoids
        // making the null gate itself more permissive. The separate
        // opponent-worsening signal remains reserved for hindsight depth
        // compensation, where it has a different meaning.
        improving = improving || (static_eval_valid && static_eval >= beta);

        // Reverse futility is useful at quiet scout nodes whose static score
        // is already comfortably above beta.  Keep the live envelope narrow:
        // no root/PV/check/tactical/excluded/repetition-sensitive or sparse
        // material position may turn this evaluation estimate into a cutoff.
        // The result is explicitly selective, so neither this node nor a
        // parent may promote it to nominal-depth exact information.
        const bool reverse_futility_allowed = !claimable_draw && !excluded_search && ply > 0 &&
            !frame.tt_pv && !repetition_sensitive &&
            !pawn_endgame &&
            static_eval_valid;
        const ReverseFutilityDecision reverse_futility =
            SearchPolicy::reverse_futility(
                depth, beta, static_eval, checked, pv_node,
                reverse_futility_allowed, improving, opponent_worsening);
        if (reverse_futility.eligible) {
            path_selective_bound = true;
            // The static margin is a pruning estimate, not a proof that the
            // position reaches beta at this node's requested horizon. Its
            // direction is therefore unknown to a parent after negation.
            path_lower_bound = false;
            ++stats.reverse_futility_prunes;
            return (kReverseFutilityBetaBlendWeight * beta +
                    kReverseFutilityEvalBlendWeight * static_eval) /
                kReverseFutilityBlendDenominator;
        }

        // Internal iterative reduction trims one ply when move ordering lacks a
        // fresh non-PV hint: missing TT moves reduce from depth 4 in dense,
        // non-TT-PV, non-pawn-endgame positions (keeping the depth-6 threshold
        // on `tt_pv`, pawn endgames, and <= 8-piece sparse positions), and
        // non-TT-PV, non-pawn-endgame, > 8-piece cut nodes also reduce from
        // depth 4 when the TT entry is at least 4 plies stale (`<= depth - 4`).
        // PV nodes, checked nodes, claimable draws, excluded searches, and
        // repetition-sensitive branches stay unreduced so a one-ply shift
        // cannot obscure a forcing continuation.
        if (!claimable_draw && !excluded_search && ply > 0 && !pv_node && !checked &&
            !repetition_sensitive &&
            ((!tt_move.has_value() &&
              depth >= ((frame.tt_pv || pawn_endgame ||
                         node_piece_count <= kNullMoveSparsePieceLimit)
                        ? kInternalIterativeReductionMinimumDepth
                        : kInternalIterativeReductionDenseMinimumDepth)) ||
             (cut_node && !frame.tt_pv && !pawn_endgame &&
              node_piece_count > kNullMoveSparsePieceLimit &&
              depth >= kInternalIterativeReductionDenseMinimumDepth &&
              tt_entry.has_value() && tt_entry->depth <= depth - 4))) {
            path_selective_bound = true;
            --depth;
        }

        // ProbCut is deliberately confined to scout/cut nodes and to
        // positions with a reliable static margin. A capture must first hold
        // in qsearch and then hold in a reduced regular search; this mirrors
        // Stockfish 19's two-stage tactical verification and avoids turning a
        // speculative capture into a PV score.
        const ProbCutDecision probcut = SearchPolicy::prob_cut(
            depth, beta, static_eval, checked, improving,
            excluded_search, repetition_sensitive);
        if (!claimable_draw && probcut.eligible && !pv_node && !repetition_sensitive &&
            !pawn_endgame &&
            !(tt_entry.has_value() && tt_entry->depth >= probcut.depth &&
              tt_entry->score < probcut.beta)) {
            if (lease.slot().aux_moves == nullptr) {
                lease.slot().aux_moves = std::make_unique<MoveMetadataList>();
            }
            int cutoff_score = 0;
            if (run_probcut(state, ply, beta, probcut.beta, probcut.depth, static_eval,
                            raw_static_eval, position_key, transposition_key,
                            moves_ptr,
                            excluded_move, tt_move, lease.slot().child_pv,
                            *lease.slot().aux_moves, child_check_extensions_remaining,
                            path_repetition_sensitive, path_selective_bound,
                            path_lower_bound, cutoff_score, !cut_node)) {
                return cutoff_score;
            }
        }

        // A sufficiently deep lower TT bound can act as Stockfish 19's
        // second, deliberately soft ProbCut. The returned value is kept at a
        // bounded margin above beta rather than exposing a stale TT score as
        // exact, and mate/repetition-sensitive positions remain on the full
        // move loop.
        const bool tt_probcut = !claimable_draw && !excluded_search && !pv_node && !checked &&
            !pawn_endgame &&
            !repetition_sensitive && tt_entry.has_value() &&
            tt_entry->bound == TranspositionBound::lower &&
            depth >= 4 && tt_entry->depth >= std::max(1, depth - 4) &&
            tt_entry->score >= beta + kTranspositionProbCutMargin &&
            std::abs(beta) < kMateThreshold &&
            std::abs(tt_entry->score) < kMateThreshold;
        if (tt_probcut) {
            path_selective_bound = true;
            // A TT lower bound is useful evidence for this selective probe,
            // but the soft margin still does not establish the current
            // nominal-depth node's lower-bound direction.
            path_lower_bound = false;
            return beta + kTranspositionProbCutMargin;
        }

        // True internal iterative deepening: when the transposition move is
        // missing, or the stored entry is too weak to order this depth (it
        // failed low before, or it was searched at less than half the current
        // depth), re-search this node at depth - 2 with a null window so the
        // reduced search can seed the table with a move for the full-depth
        // ordering. The probe score is discarded, and the probe re-enters this
        // node's stack slot, so the frame fields the move loop still reads are
        // restored afterwards.
        const bool ordering_source_needs_probe = !tt_move.has_value() ||
            (tt_entry.has_value() &&
             (tt_entry->bound == TranspositionBound::upper ||
              tt_entry->depth * 2 < depth));
        const bool true_iid = !claimable_draw && !excluded_search && pv_node && !checked &&
            !repetition_sensitive &&
            ordering_source_needs_probe &&
            depth >= kTrueInternalIterativeDeepeningMinimumDepth;
        if (true_iid) {
            const int probe_depth = std::max(1, depth - 4);
            const std::optional<Move> probe_move = run_true_iid(
                state, probe_depth, alpha, ply, frame, lease.slot().child_pv,
                previous_move, check_extensions_remaining, transposition_key,
                path_selective_bound);
            if (aborted) {
                return 0;
            }
            if (probe_move.has_value()) {
                tt_move = probe_move;
            }
        }

        MoveMetadata pre_tt_metadata;
        bool pre_tt_pending = false;
        bool defer_skip_quiets = false;
        if (!moves_generated && tt_move.has_value() && ply > 0 && !excluded_search &&
            state.try_legal_search_move_metadata(*tt_move, pre_tt_metadata)) {
            pre_tt_metadata.ordering_score = kTtMovePriority;
            pre_tt_pending = true;
        }
        SearchMovePicker* picker = nullptr;
        const auto emplace_picker = [&](std::optional<Move> picker_tt,
                                        const Move picker_excluded) {
            if (!moves_generated && !checked) {
                moves_generated = true;
                MoveMetadataList& moves = lease.slot().moves;
                moves_ptr = &moves;
                moves.clear();
                const bool tactical_only_deferred =
                    state.legal_tactical_only_search_moves_with_metadata(moves);
                picker = &lease.emplace_picker(
                    ordering, state, moves,
                    tactical_only_deferred ? std::nullopt : picker_tt,
                    &ensure_history(), SearchMovePicker::Mode::main,
                    picker_excluded,
                    tactical_only_deferred ? &moves : nullptr, side_to_move);
                return;
            }
            const MoveMetadataList& moves = ensure_moves();
            picker = &lease.emplace_picker(
                ordering, state, moves, picker_tt, &ensure_history(),
                checked ? SearchMovePicker::Mode::evasion : SearchMovePicker::Mode::main,
                picker_excluded, nullptr, side_to_move);
        };
        // Every path past the pre-loop cutoffs enters the move loop and needs
        // this node's scratch slot (at minimum for `child_pv` on move 0).
        // Acquiring it once here preserves lazy skipping on all early exits
        // while removing repeated `slot_ == nullptr` checks inside the loop.
        SearchContext::FrameScratch::Slot& move_loop_slot = lease.slot();
        if (!pre_tt_pending) {
            emplace_picker(tt_move, excluded_move);
        }
        const auto next_candidate = [&]() -> const MoveMetadata* {
            if (pre_tt_pending) {
                pre_tt_pending = false;
                return &pre_tt_metadata;
            }
            if (picker == nullptr) {
                // Pre-TT runs only when excluded_search is false, so passing
                // tt_move = nullopt and excluded_move = *tt_move skips sorting
                // or emitting the already-searched TT move a second time.
                emplace_picker(std::nullopt, *tt_move);
                if (defer_skip_quiets) {
                    picker->skip_quiet_moves();
                }
            }
            return checked ? picker->next_evasion() : picker->next_main();
        };
        // A claimable draw is an implicit zero-valued option for the side to
        // move. Keep it as the initial floor while still searching every
        // legal move for a positive continuation.
        int best_score = claimable_draw ? draw_value(side_to_move) : -kInfinity;
        bool best_score_safe_lower_bound = claimable_draw;
        Move best_move = Move::no_move();
        int move_number = 0;
        bool prior_child_fail_high = false;
        bool singular_probe_done = false;
        std::size_t failed_move_count = 0;
        MoveMetadata best_metadata{};
        Color best_history_side = side_to_move;
        bool best_metadata_valid = false;
        // A selected score is nominally authoritative only when the child
        // that established it actually searched the requested horizon without
        // a selective bound. Reduced children are re-searched before they can
        // challenge alpha; a negative singular extension is deliberately below
        // the nominal horizon and must not by itself create full-depth data.
        bool best_score_authoritative = false;
        // Keep lower-bound authority distinct from the nominal-depth/exact
        // status used for PV promotion. A full-depth cutoff remains useful
        // even when another sibling was only an inexact scout.
        bool best_score_lower_bound_authoritative = false;
        bool best_move_cutoff = false;
        bool selective_pruning = false;
        // A reduced child that failed low was not searched at the node's
        // authoritative horizon. It can still contribute to move ordering,
        // but its result must not justify an exact/upper TT entry at this
        // node. A later full-depth fail-high remains a valid lower bound.
        bool inexact_child_search = false;
        bool unknown_selective_child = false;
        int selective_upper_bound = -kInfinity;
        // An exact TT score is also a valid singularity reference.  Koi keeps
        // exact and lower bounds as separate enum values, whereas the
        // reference search represents an exact value as a bound containing
        // the lower bit.  Restrict this to PV nodes that reach the singular
        // path (non-PV exact hits return earlier), and retain the same depth,
        // mate, repetition, and material guards as lower-bound entries.
        const bool singular_tt_bound = tt_entry.has_value() &&
            (tt_entry->bound == TranspositionBound::lower ||
             tt_entry->bound == TranspositionBound::exact);
        const bool singular_candidate = !claimable_draw && !excluded_search && !checked &&
            !pawn_endgame && ply > 0 &&
            depth >= kSingularMinimumDepth && !repetition_sensitive &&
            tt_move.has_value() && singular_tt_bound &&
            tt_entry->depth >= depth - kSingularTtDepthSlack &&
            std::abs(tt_entry->score) < kMateThreshold;
        bool lmr_parent_features_ready = false;
        const Color moving_side = history_side(side_to_move, false);
        // The denominator is 1 when `improving` and 2 otherwise, and the
        // numerator kQuietSkipBaseMoves + depth^2 is always positive, so the
        // integer division is replaced by the equivalent branch/shift.
        const int quiet_skip_numerator = kQuietSkipBaseMoves + depth * depth;
        const int quiet_skip_threshold = improving ? quiet_skip_numerator :
            (quiet_skip_numerator >> 1);
        const int full_child_depth = depth - 1;
        const bool shallow_checked_root = ply == 1 && depth <= 3 &&
            stack.frame(0).in_check;
        while (const MoveMetadata* candidate = next_candidate()) {
            const MoveMetadata& metadata = *candidate;
            // The stop flags are already sampled once per node entry
            // (count_node above), so no per-candidate interrupt check is
            // needed here: an external stop only widens abort latency by the
            // remainder of this node's candidate-prune tail, and no candidate
            // can recurse without passing a child node-entry sample.
            const Move move = metadata.move;
            const int next_move_number = move_number + 1;
            const bool is_tt_move = tt_move.has_value() && move == *tt_move;
            // The killer probe is consumed only by gates that require
            // depth >= 3, move_number >= 2, and a non-TT, non-checked,
            // non-checking, non-promoting move (captures can share from/to
            // squares with quiet killers, so is_capture() cannot skip it).
            const bool is_killer_move = depth >= 3 && next_move_number >= 2 &&
                !is_tt_move && !checked && !metadata.gives_check &&
                move.promotion() == Promotion::none &&
                ordering.is_killer(move, ply);
            const int capture_history =
                (next_move_number >= 2 && !is_tt_move && metadata.is_capture()) ?
                ordering.capture_history_score(metadata) : 0;
            // Once a cut node has already examined enough candidates, keep
            // Stockfish's staged-picker behavior: tactical moves and the
            // strongest quiet history are still available, while the tail of
            // unpromising quiets is deferred out of this node. Root and PV
            // nodes retain every candidate so a partial ordering decision can
            // never replace an authoritative principal variation.
            if (!claimable_draw && !excluded_search && ply > 0 && !pv_node && !checked &&
                !parent_frame.in_check &&
                parent_has_non_pawn_material &&
                best_score > -kMateThreshold && next_move_number >= quiet_skip_threshold) {
                if (picker != nullptr) {
                    picker->skip_quiet_moves();
                } else {
                    defer_skip_quiets = true;
                }
                selective_pruning = true;
            }
            const bool root_pawn_move = ply == 0 && metadata.moving_piece == PieceType::pawn;
            // Both history reads feed only gates that require depth >= 3,
            // move_number >= 2, and a non-TT, non-killer, non-checking,
            // non-promoting candidate.
            const bool need_lmr_history = depth >= 3 && next_move_number >= 2 &&
                !excluded_search && !claimable_draw && !root_pawn_move &&
                !checked && !metadata.gives_check &&
                move.promotion() == Promotion::none &&
                !is_tt_move && !is_killer_move;
            int history_score = 0;
            int continuation_score = 0;
            if (need_lmr_history) {
                const QuietAndContinuationScores history_scores =
                    ordering.quiet_and_continuation_scores(moving_side, metadata, ensure_history());
                history_score = history_scores.quiet;
                continuation_score = history_scores.continuation;
            }
            // The proven-counter-move probe has a single consumer,
            // negative_continuation_history, whose own preconditions only pass
            // when all scalar gates hold; check it lazily only after those
            // scalar checks succeed so ordinary non-pruned moves avoid the
            // counter-move table lookup.
            const bool negative_continuation_allowed = !claimable_draw &&
                !excluded_search && ply > 0 && !repetition_sensitive &&
                !pawn_endgame && !parent_frame.in_check &&
                !frame.tt_pv && best_score > -kMateThreshold;
            if (SearchPolicy::negative_continuation_history(
                    depth, next_move_number, continuation_score, pv_node, checked,
                    metadata.is_capture(), metadata.gives_check,
                    move.promotion() != Promotion::none, is_tt_move,
                    is_killer_move, false,
                    negative_continuation_allowed) &&
                [&]() noexcept {
                    const SearchHistoryContext& history = ensure_history();
                    const Move previous_history_move = history.count > 0 ?
                        history.continuation_moves[0] : Move::no_move();
                    return previous_history_move.is_no_move() ||
                        !ordering.is_proven_counter_move(
                            moving_side, previous_history_move, move);
                }()) {
                selective_pruning = true;
                ++stats.continuation_history_prunes;
                ++move_number;
                frame.move_count = move_number;
                continue;
            }
            const LateMoveGate lmr_gate = excluded_search || claimable_draw ?
                LateMoveGate{} :
                SearchPolicy::late_move_gate(
                    depth, next_move_number, history_score,
                    capture_history, root_pawn_move,
                    checked, metadata.gives_check, metadata.is_capture(),
                    move.promotion() != Promotion::none, is_tt_move,
                    is_killer_move);
            if (lmr_gate.high_history_exclusion) {
                ++stats.lmr_high_history_exclusions;
            }
            const bool phase_rich_shallow_node = lmr_gate.candidate &&
                !metadata.is_capture() && depth == 3 && node_game_phase() >= 8;
            const bool lmr_candidate = lmr_gate.candidate &&
                !lmr_gate.high_history_exclusion && !shallow_checked_root &&
                !phase_rich_shallow_node;
            int singular_extension = 0;
            if (singular_candidate && move == *tt_move && !singular_probe_done) {
                singular_probe_done = true;
                ++stats.singular_searches;
                const int singular_margin =
                    (kSingularMarginBase +
                     kSingularMarginTtPvBonus * (frame.tt_pv && !pv_node)) *
                    depth / kSingularMarginDivisor;
                const int singular_beta = tt_entry->score - singular_margin;
                const int singular_depth = std::max(1, (depth - 1) / 2);
                bool excluded_repetition_sensitive = false;
                bool excluded_selective_bound = false;
                const int excluded_score = run_singular_search(
                    state, singular_depth, singular_beta, ply, frame,
                    move_loop_slot.child_pv, previous_move,
                    child_check_extensions_remaining, move,
                    excluded_repetition_sensitive, excluded_selective_bound, cut_node);
                if (aborted) {
                    return 0;
                }
                path_repetition_sensitive = path_repetition_sensitive ||
                    excluded_repetition_sensitive;
                if (excluded_score < singular_beta && singular_extensions_remaining > 0) {
                    singular_extension = 1;
                    ++stats.singular_extensions;
                    --child_singular_extensions_remaining;
                } else if (!pv_node && depth >= 8 &&
                           excluded_score >= beta &&
                           excluded_score < kMateThreshold) {
                    path_selective_bound = true;
                    // Multi-cut is another selective probe: an alternative
                    // meeting beta does not prove the current node at its
                    // nominal horizon. Keep its direction unknown so a
                    // parent cannot convert it into a safe root upper bound.
                    path_lower_bound = false;
                    ++stats.multi_cut_prunes;
                    return excluded_score;
                }
            }
            const int capture_history_score = capture_history;
            const bool capture_pruning_candidate = !claimable_draw && !excluded_search && ply > 0 &&
                !pv_node && !checked && !metadata.gives_check &&
                !repetition_sensitive && move_number > 0 &&
                best_score > -kMateThreshold && parent_has_non_pawn_material &&
                metadata.is_capture() && !is_tt_move;
            std::optional<LateMoveDecision> pre_lmr_decision;
            if (capture_pruning_candidate) {
                const LateMoveDecision pre_lmr = !lmr_candidate ?
                    LateMoveDecision{} :
                    SearchPolicy::dynamic_late_move(
                        depth, next_move_number, full_child_depth, history_score,
                        continuation_score,
                        capture_history, root_pawn_move,
                        checked, metadata.gives_check, true,
                        move.promotion() != Promotion::none, is_tt_move,
                        is_killer_move, true, false,
                        pv_node, cut_node, improving, prior_child_fail_high,
                        ply + 1 < static_cast<int>(SearchStack::kCapacity) ?
                            stack.frame(static_cast<std::size_t>(ply + 1)).cutoff_count : 0,
                        tt_move.has_value(), frame.tt_pv);
                const int pre_lmr_depth = std::max(
                    0, full_child_depth - (pre_lmr.reduced ? pre_lmr.reduction : 0));
                const bool capture_futility = pre_lmr_depth < kCaptureFutilityMaxLmrDepth &&
                    static_eval + kCaptureFutilityBaseMargin +
                        kCaptureFutilityDepthMargin * pre_lmr_depth +
                        piece_value(metadata.captured_piece) +
                        capture_history_score / kCaptureFutilityHistoryDivisor <= alpha;
                const int see_margin = std::max(
                    0, kCaptureSeeDepthMargin * depth +
                        capture_history_score / kCaptureSeeHistoryDivisor);
                const bool capture_see = alpha >= 0 && metadata.see_score < -see_margin;
                if (capture_futility || capture_see) {
                    if (pre_lmr.reduced) {
                        ++stats.lmr_reductions;
                    }
                    selective_pruning = true;
                    if (capture_see) {
                        ++stats.see_prunes;
                    }
                    ++move_number;
                    frame.move_count = move_number;
                    continue;
                }
                pre_lmr_decision = pre_lmr;
            }
            if (!claimable_draw && ply > 0 && !pv_node && !checked &&
                !defer_depth_one_quiet_futility &&
                move_number > 0 && !metadata.is_capture() && !metadata.gives_check &&
                move.promotion() == Promotion::none && !is_tt_move) {
                // Interior non-checking quiets have exact check flags before
                // make and skip attack-map forcing guards, so the final LMR
                // depth is known here and futile moves avoid make/unmake.
                const LateMoveDecision pre_lmr = (excluded_search || !lmr_candidate) ?
                    LateMoveDecision{} :
                    SearchPolicy::dynamic_late_move(
                        depth, next_move_number, full_child_depth, history_score,
                        continuation_score, capture_history, root_pawn_move,
                        checked, false, false, false, false, is_killer_move,
                        true, false, pv_node, cut_node, improving, prior_child_fail_high,
                        ply + 1 < static_cast<int>(SearchStack::kCapacity) ?
                            stack.frame(static_cast<std::size_t>(ply + 1)).cutoff_count : 0,
                        tt_move.has_value(), frame.tt_pv);
                const int pre_lmr_depth = std::max(
                    0, full_child_depth - (pre_lmr.reduced ? pre_lmr.reduction : 0));
                if (pre_lmr_depth < kChildFutilityMaximumLmrDepth &&
                    static_eval + kChildFutilityBaseMargin +
                        kChildFutilityDepthMargin * pre_lmr_depth <= alpha) {
                    if (pre_lmr.reduced) {
                        ++stats.lmr_reductions;
                    }
                    selective_pruning = true;
                    ++stats.quiet_futility_prunes;
                    ++move_number;
                    frame.move_count = move_number;
                    continue;
                }
                pre_lmr_decision = pre_lmr;
            }
            if (depth_one_quiet_candidate && !pv_node &&
                !defer_depth_one_quiet_futility &&
                SearchPolicy::quiet_futility_window(
                    move_number, static_eval, depth, alpha) &&
                !metadata.is_capture() && !metadata.gives_check &&
                move.promotion() == Promotion::none &&
                SearchPolicy::quiet_futility(
                    phase_rich_quiet_position(), metadata.is_capture(),
                    metadata.gives_check, move.promotion() != Promotion::none,
                    move_number, static_eval, depth, alpha)) {
                selective_pruning = true;
                ++stats.quiet_futility_prunes;
                ++move_number;
                frame.move_count = move_number;
                continue;
            }
            if (lmr_candidate && !metadata.is_capture() && ply == 0) {
                if (!lmr_parent_features_ready) {
                    lmr_parent_features_ready = true;
                    (void)ensure_features();
                } else {
                    ++stats.lmr_parent_feature_reuses;
                }
            }
            const PositionFeatures* forcing_parent_features_ptr =
                (defer_depth_one_quiet_futility && !metadata.is_capture() &&
                 !metadata.gives_check && metadata.move.promotion() == Promotion::none)
                ? &ensure_features()
                : nullptr;
            const std::uint64_t root_move_start_visited =
                ply == 0 ? (stats.nodes + stats.qnodes) : 0;
            if (profile_enabled && ply == 0) {
                begin_profile_root_move(move, next_move_number);
            }
            bool child_in_check = false;
            if (!make_observed(state, metadata, ply, position_key,
                               lmr_candidate ? &child_in_check : nullptr)) {
                if (profile_enabled && ply == 0) {
                    finish_profile_root_move(false);
                }
                // A failed metadata application should be impossible for a
                // generator-owned candidate, but it still consumed one move
                // slot. Keep move-number-dependent pruning deterministic if a
                // defensive validation check rejects it.
                selective_pruning = true;
                ++move_number;
                frame.move_count = move_number;
                continue;
            }

            // Regular move generation intentionally omits capture check flags
            // to avoid probing the compatibility board for every tactical
            // candidate. Once the move is made, the native state is the
            // authoritative source of check state, returned directly through
            // `child_ks.in_check` inside `make_observed()` for LMR candidates
            // without an extra cross-TU PIMPL call.
            bool king_zone_pressure = false;
            bool reducible_quiet = false;
            QuietForcingAfterView after_forced_view;
            bool after_forced_view_ready = false;
            if (lmr_candidate) {
                if (metadata.is_capture() || ply > 0) {
                    // Captures and interior (ply > 0) quiet moves rely on
                    // check state, history, continuation, and node context
                    // for LMR rather than rebuilding per-move attack maps;
                    // root (ply == 0) keeps the explicit king-zone and
                    // forcing-quiet guard.
                    reducible_quiet = !child_in_check;
                } else if (lmr_parent_features_ready) {
                    const PositionFeatures& lmr_parent_features =
                        move_loop_slot.features_pool[0];
                    // The diagnostic count is charged exactly as the
                    // full-snapshot path charged it, keeping the
                    // position_feature_extractions < nodes contract and the
                    // counter's previous shape; the snapshot itself is no
                    // longer built here.
                    ++stats.position_feature_extractions;
                    // Compact after-move view: only the fields the forcing
                    // probe and the king-zone comparison read are rebuilt,
                    // directly from the native bitboards.  It is bit-identical
                    // to a full snapshot of `state` (same attack tables, same
                    // post-move occupancy refreshed by apply_unchecked at
                    // position.cpp:1705; enemy_king_zone_attacks equals
                    // popcount(attacks_after[own] & king_zone_mask(enemy
                    // king))).  The parent snapshot stays the source of the
                    // before/after comparison.
                    build_quiet_forcing_after_view(
                        state, lmr_parent_features.side_to_move, after_forced_view);
                    after_forced_view_ready = true;
                    const std::size_t enemy =
                        lmr_parent_features.side_to_move == Color::white ? 1U : 0U;
                    king_zone_pressure = after_forced_view.enemy_king_zone_attacks >
                        lmr_parent_features.king_zone_attacks[enemy];
                    reducible_quiet = !child_in_check && !king_zone_pressure &&
                        !quiet_move_is_forcing(
                            lmr_parent_features, state, after_forced_view, metadata);
                }
            }
            if (king_zone_pressure) {
                ++stats.lmr_king_zone_exclusions;
            }
            bool quiet_forcing_extension = false;
            if (forcing_parent_features_ptr != nullptr) {
                const PositionFeatures& forcing_parent_features = *forcing_parent_features_ptr;
                const bool direct_forcing_target =
                    quiet_move_has_direct_forcing_target(forcing_parent_features, metadata);
                const bool near_root_forcing_target = check_ply1_quiet_forcing &&
                    (quiet_move_has_king_ring_target(forcing_parent_features, metadata) ||
                     quiet_move_has_pawn_break_target(metadata));
                if (direct_forcing_target || near_root_forcing_target) {
                    if (!after_forced_view_ready) {
                        ++stats.position_feature_extractions;
                        build_quiet_forcing_after_view(
                            state, forcing_parent_features.side_to_move, after_forced_view);
                        after_forced_view_ready = true;
                    }
                    quiet_forcing_extension = quiet_move_is_forcing(
                        forcing_parent_features, state, after_forced_view, metadata);
                    if (quiet_forcing_extension) {
                        ++stats.quiet_forcing_extensions;
                    }
                }
            }
            const int child_extension_budget = child_check_extensions_remaining;
            const LateMoveDecision lmr_decision = pre_lmr_decision.has_value() ?
                *pre_lmr_decision :
                (excluded_search || claimable_draw || !lmr_candidate ?
                LateMoveDecision{} :
                SearchPolicy::dynamic_late_move(
                    depth, next_move_number, full_child_depth, history_score,
                    continuation_score,
                    capture_history, root_pawn_move,
                    checked, metadata.gives_check, metadata.is_capture(),
                    move.promotion() != Promotion::none, is_tt_move,
                    is_killer_move, reducible_quiet, quiet_forcing_extension,
                    pv_node, cut_node, improving, prior_child_fail_high,
                    ply + 1 < static_cast<int>(SearchStack::kCapacity) ?
                        stack.frame(static_cast<std::size_t>(ply + 1)).cutoff_count : 0,
                    tt_move.has_value(), frame.tt_pv));
            const bool reduced = lmr_decision.reduced;
            const int reduction = lmr_decision.reduction;
            const int extension_depth = singular_extension + (quiet_forcing_extension ? 1 : 0);
            // Keep the documented +2/+3 singular-extension ladder; clamping at
            // the parent depth silently truncated it to +1.
            const int authoritative_child_depth = std::clamp(
                full_child_depth + extension_depth, 0,
                std::min(depth + 3, kMaximumSearchDepth - 1));
            const int child_depth = reduced ?
                std::max(0, authoritative_child_depth - reduction) : authoritative_child_depth;
            const bool child_depth_reduced_by_extension = extension_depth < 0;
            if (reduced) {
                ++stats.lmr_reductions;
            }
            const int lmr_depth = std::max(0, full_child_depth - (reduced ? reduction : 0));
            // Child futility is a narrow scout-node optimisation. It is
            // intentionally unavailable to the first move, PV nodes,
            // forcing moves, and TT moves, so a quiet move that is the only
            // plausible continuation still receives an authoritative search.
            // The reference envelope is keyed to the reduced depth, so late
            // reduced moves at deeper nodes are also covered.
            const bool child_futility = (ply == 0 || defer_depth_one_quiet_futility) &&
                !claimable_draw && !pv_node && !checked &&
                move_number > 0 && !metadata.is_capture() &&
                !metadata.gives_check &&
                move.promotion() == Promotion::none && !is_tt_move &&
                lmr_depth < kChildFutilityMaximumLmrDepth &&
                static_eval + kChildFutilityBaseMargin +
                    kChildFutilityDepthMargin * lmr_depth <= alpha;
            if (child_futility) {
                selective_pruning = true;
                ++stats.quiet_futility_prunes;
                unmake_observed(state, ply + 1);
                ++move_number;
                frame.move_count = move_number;
                continue;
            }

            if (depth_one_quiet_candidate && !pv_node &&
                defer_depth_one_quiet_futility &&
                SearchPolicy::quiet_futility_window(
                    move_number, static_eval, depth, alpha) &&
                !metadata.is_capture() && !metadata.gives_check &&
                move.promotion() == Promotion::none &&
                SearchPolicy::quiet_futility(
                    phase_rich_quiet_position(), metadata.is_capture(),
                    metadata.gives_check, move.promotion() != Promotion::none,
                    move_number, static_eval, depth, alpha)) {
                selective_pruning = true;
                ++stats.quiet_futility_prunes;
                unmake_observed(state, ply + 1);
                ++move_number;
                frame.move_count = move_number;
                continue;
            }

            // Publish the reduction only while an actual child is about to
            // consume it. Pruned candidates never enter negamax/qsearch and
            // therefore must not leak their reduction into the next sibling.
            frame.reduction = reduced ? reduction : 0;
            if (child_depth_reduced_by_extension) {
                // A negative singular extension deliberately searches this
                // move below the node's nominal child depth. It remains a
                // useful ordering probe, but an exact/upper TT result for the
                // parent would overstate the depth unless every child was
                // searched authoritatively.
                inexact_child_search = true;
            }
            PrincipalVariation& child_pv = move_loop_slot.child_pv;
            child_pv.clear();
            int score = 0;
            bool reduced_child_verified = !reduced;
            bool exact_root_score = false;
            bool safe_upper_bound = false;
            bool child_repetition_sensitive = false;
            bool child_selective_bound = false;
            bool child_lower_bound = false;
            const bool root_forcing_move = allow_root_forcing_extension &&
                ply == 0 && quiet_forcing_extension;
            if (move_number == 0) {
                score = -negamax(
                    state, child_depth, -beta, -alpha, ply + 1, child_pv,
                    move, allow_null_pruning, child_extension_budget,
                    Move::no_move(), &child_repetition_sensitive,
                    &child_selective_bound, nullptr, &child_lower_bound,
                    child_singular_extensions_remaining, !(pv_node || cut_node));
                exact_root_score = (ply != 0 || (score > alpha && score < beta)) &&
                    !child_selective_bound;
            } else if (root_forcing_move) {
                score = -negamax(
                    state, child_depth, -kInfinity, kInfinity, ply + 1, child_pv,
                    move, allow_null_pruning, child_extension_budget,
                    Move::no_move(), &child_repetition_sensitive,
                    &child_selective_bound, nullptr, &child_lower_bound,
                    child_singular_extensions_remaining, false);
                exact_root_score = !child_selective_bound;
            } else {
                ++stats.pvs_searches;
                bool scout_selective_bound = false;
                score = -negamax(
                    state, child_depth, -alpha - 1, -alpha, ply + 1, child_pv,
                    move, allow_null_pruning, child_extension_budget,
                    Move::no_move(), &child_repetition_sensitive,
                    &scout_selective_bound, nullptr, &child_lower_bound,
                    child_singular_extensions_remaining, true);
                path_repetition_sensitive = path_repetition_sensitive ||
                    child_repetition_sensitive;
                child_selective_bound = scout_selective_bound;
                if (!aborted && reduced && score > alpha) {
                    ++stats.lmr_verifications;
                    child_pv.clear();
                    bool verification_repetition_sensitive = false;
                    bool verification_selective_bound = false;
                    score = -negamax(
                        state, authoritative_child_depth, -beta, -alpha, ply + 1, child_pv,
                        move, allow_null_pruning, child_extension_budget,
                        Move::no_move(), &verification_repetition_sensitive,
                        &verification_selective_bound, nullptr, &child_lower_bound,
                        child_singular_extensions_remaining, !(pv_node || cut_node));
                    path_repetition_sensitive = path_repetition_sensitive ||
                        verification_repetition_sensitive;
                    child_selective_bound = verification_selective_bound;
                    reduced_child_verified = true;
                    exact_root_score = score > alpha && score < beta &&
                        !child_selective_bound;
                } else if (!aborted && !reduced && score > alpha && score < beta) {
                    ++stats.pvs_researches;
                    child_pv.clear();
                    bool verification_repetition_sensitive = false;
                    bool verification_selective_bound = false;
                    score = -negamax(
                        state, authoritative_child_depth, -beta, -alpha, ply + 1, child_pv,
                        move, allow_null_pruning, child_extension_budget,
                        Move::no_move(), &verification_repetition_sensitive,
                        &verification_selective_bound, nullptr, &child_lower_bound,
                        child_singular_extensions_remaining, false);
                    path_repetition_sensitive = path_repetition_sensitive ||
                        verification_repetition_sensitive;
                    child_selective_bound = verification_selective_bound;
                    exact_root_score =
                        (ply != 0 || (score > alpha && score < beta)) &&
                        !child_selective_bound;
                }
            }
            // Any searched child can make the node's result depend on the
            // reversible ancestor set, even when that child is not the
            // current best move. Keep the provenance conservative across the
            // whole move loop so a later TT reuse cannot erase a
            // repetition-sensitive alternative from the path contract.
            path_repetition_sensitive = path_repetition_sensitive ||
                child_repetition_sensitive;
            unmake_observed(state, ply + 1);
            if (profile_enabled && ply == 0) {
                finish_profile_root_move(!aborted);
            }
            if (aborted) {
                return 0;
            }
            if (reduced && !reduced_child_verified) {
                inexact_child_search = true;
            }
            const bool child_nominal_depth_complete = !child_depth_reduced_by_extension &&
                (!reduced || reduced_child_verified);
            const bool child_selective_upper = child_nominal_depth_complete &&
                child_selective_bound && child_lower_bound;
            if (child_selective_bound) {
                if (child_selective_upper) {
                    // The child proved a lower bound from its own side to
                    // move. Negation turns it into an upper bound for this
                    // node. Keep the strongest challenger until the final
                    // lower bound is known; a later exact sibling can make
                    // this selective line harmless.
                    selective_upper_bound = std::max(selective_upper_bound, score);
                } else {
                    // A selective result with no trusted direction may hide
                    // a stronger move and must remain an unresolved source of
                    // inexactness for this node and its callers.
                    unknown_selective_child = true;
                    inexact_child_search = true;
                }
            }
            const bool child_score_nominally_authoritative =
                child_nominal_depth_complete && !child_selective_bound;
            const bool root_score_inexact = child_selective_bound ||
                !child_nominal_depth_complete;
            // A selective child is a safe upper bound for this candidate
            // after negation only when the child itself proved a lower bound.
            // The broad selective flag also covers unresolved/upper-bound
            // paths, so score-versus-alpha alone is not enough to certify
            // those lines. Ordinary non-selective fail-lows remain safe
            // upper bounds through the normal window contract.
            safe_upper_bound = !exact_root_score && child_nominal_depth_complete &&
                score <= alpha && (!child_selective_bound || child_lower_bound);
            const bool allow_selective_lower_bound =
                ply > 1 || depth >= 6 || !child_selective_bound || !child_lower_bound;
            const bool child_score_safe_lower_bound = child_nominal_depth_complete &&
                allow_selective_lower_bound &&
                score > alpha;
            const bool child_lower_bound_authoritative =
                child_nominal_depth_complete &&
                allow_selective_lower_bound &&
                score >= original_beta;
            const bool child_raises_alpha = child_score_safe_lower_bound;
            prior_child_fail_high = child_raises_alpha;
            const bool quiet_history_move = !metadata.is_capture() &&
                move.promotion() == Promotion::none;
            const Color history_side_after_unmake = quiet_history_move ?
                history_side(moving_side, true) : moving_side;

            if (score > best_score) {
                if (best_metadata_valid && failed_move_count < kMaximumLegalMoves) {
                    move_loop_slot.failed_moves[failed_move_count++] =
                        DeferredHistoryMove::from(
                            best_metadata, best_history_side, best_score_authoritative);
                }
                best_score = score;
                best_move = move;
                best_metadata = metadata;
                best_metadata_valid = true;
                best_history_side = history_side_after_unmake;
                best_score_authoritative = child_score_nominally_authoritative;
                best_score_lower_bound_authoritative = child_lower_bound_authoritative;
                best_score_safe_lower_bound = child_score_safe_lower_bound;
                pv.prepend(move, child_pv);
            } else {
                bool promoted_equal_authoritative = false;
                if (score == best_score && child_score_nominally_authoritative) {
                    // Preserve deterministic move ties when the incumbent is
                    // already authoritative.  If the incumbent came from an
                    // inexact/selective child, however, an equal full-depth
                    // child must become the selected move as well: otherwise
                    // the node would publish a proven score with an
                    // unproven PV/TT move.
                    if (!best_score_authoritative && best_metadata_valid) {
                        if (failed_move_count < kMaximumLegalMoves) {
                            move_loop_slot.failed_moves[failed_move_count++] =
                                DeferredHistoryMove::from(
                                    best_metadata, best_history_side,
                                    best_score_authoritative);
                        }
                        best_move = move;
                        best_metadata = metadata;
                        best_history_side = history_side_after_unmake;
                        best_metadata_valid = true;
                        pv.prepend(move, child_pv);
                        promoted_equal_authoritative = true;
                    }
                    best_score_authoritative = true;
                    best_score_lower_bound_authoritative =
                        best_score_lower_bound_authoritative ||
                        child_lower_bound_authoritative;
                    best_score_safe_lower_bound = best_score_safe_lower_bound ||
                        child_score_safe_lower_bound;
                }
                if (!promoted_equal_authoritative && failed_move_count < kMaximumLegalMoves) {
                    move_loop_slot.failed_moves[failed_move_count++] =
                        DeferredHistoryMove::from(
                            metadata, history_side_after_unmake,
                            child_score_nominally_authoritative);
                }
            }
            if (ply == 0 && root_move_score_count < root_move_scores.size()) {
                const std::uint64_t root_move_visited =
                    (stats.nodes + stats.qnodes) >= root_move_start_visited ?
                        (stats.nodes + stats.qnodes) - root_move_start_visited : 0;
                root_move_scores[root_move_score_count++] =
                    RootMoveScore{move, score, exact_root_score && child_nominal_depth_complete,
                                  root_score_inexact, safe_upper_bound,
                                  child_selective_upper, root_move_visited};
            }
            // Advance the PVS window for every child so later siblings are
            // searched with a narrow window, but only allow a fail-high cutoff
            // when the incumbent is a proven lower bound. Selective scores are
            // useful for ordering and window narrowing yet must not terminate
            // the node on an unproven result.
            if (score > alpha) {
                alpha = score;
            }
            if (best_score_safe_lower_bound && alpha >= beta) {
                frame.cutoff_count++;
                best_move_cutoff = true;
                break;
            }
            ++move_number;
            frame.move_count = move_number;
        }

        if (ply == 0 && claimable_draw && !best_metadata_valid &&
            root_move_score_count != 0) {
            // The claim option can be the root score even when every legal
            // move is below zero. Keep the UCI contract of returning a legal
            // move and choose the least-losing searched continuation as its
            // PV placeholder; the reported score remains the exact claim
            // value of the contempt draw bias.
            const RootMoveScore* fallback = &root_move_scores[0];
            for (std::size_t index = 1; index < root_move_score_count; ++index) {
                if (root_move_scores[index].score > fallback->score) {
                    fallback = &root_move_scores[index];
                }
            }
            const auto metadata = std::find_if(
                moves_ptr->begin(), moves_ptr->end(), [&fallback](const MoveMetadata& candidate) {
                    return candidate.move == fallback->move;
                });
            if (metadata != moves_ptr->end()) {
                best_move = fallback->move;
                best_metadata = *metadata;
                best_metadata_valid = true;
                best_history_side = history_side(side_to_move, false);
                pv.clear();
                pv.prepend(best_move, PrincipalVariation{});
            }
        }

        // Stockfish updates the selected move and all searched alternatives
        // after the node is known to be complete. Deferring the updates is
        // important here: a move that was temporarily best must receive a
        // failure malus if a later move overtakes it, rather than retaining a
        // positive best-move update from the same node.
        // A best move that came only from a reduced/selective child is not a
        // reliable ordering sample: its score may be an upper bound from the
        // reduced window, and skipped siblings were never compared against it
        // at the nominal horizon.  Keep all history feedback tied to a move
        // whose own child reached that horizon.  A verified fail-high remains
        // authoritative even when the cut node used quiet/SEE pruning, since
        // the cutoff itself is a valid lower-bound observation.
        static const SearchHistoryContext kUnusedHistoryContext{};
        const bool complete_history_comparison = best_metadata_valid;
        const bool best_history_feedback =
            (best_move_cutoff && best_score_safe_lower_bound) ||
            (!best_move_cutoff && best_score > original_alpha);
        if (ply > 0 && best_metadata_valid && best_history_feedback) {
            if (best_metadata.is_capture()) {
                if (best_move_cutoff) {
                    ordering.record_capture_cutoff(best_metadata, depth, ensure_history());
                } else {
                    ordering.record_capture_best(best_metadata, depth, kUnusedHistoryContext);
                }
                ++stats.capture_history_updates;
            } else if (best_metadata.move.promotion() == Promotion::none) {
                const SearchHistoryContext& history = ensure_history();
                if (best_move_cutoff) {
                    ordering.record_quiet_cutoff(best_history_side, best_metadata, depth, history);
                } else {
                    ordering.record_quiet_best(best_history_side, best_metadata, depth, history);
                }
                ++stats.quiet_history_updates;
                if (history.count > 0) {
                    ++stats.continuation_history_updates;
                }
            }
        }
        // Apply failure maluses whenever the node raised alpha or cut off, so
        // earlier searched moves that failed to beat alpha are penalized even
        // when later siblings were reduced or pruned.
        if (ply > 0 && best_history_feedback && failed_move_count > 0) {
            const auto& failed_moves = move_loop_slot.failed_moves;
            for (std::size_t index = 0; index < failed_move_count; ++index) {
                const DeferredHistoryMove& failed = failed_moves[index];
                const MoveMetadata failed_metadata = failed.metadata();
                if (failed_metadata.is_capture()) {
                    ordering.record_capture_fail(failed_metadata, depth, kUnusedHistoryContext);
                    ++stats.capture_history_updates;
                } else if (failed_metadata.move.promotion() == Promotion::none) {
                    const SearchHistoryContext& history = ensure_history();
                    ordering.record_quiet_fail(
                        failed.history_side, failed_metadata, depth, history);
                    ++stats.quiet_history_updates;
                    if (history.count > 0) {
                        ++stats.continuation_history_updates;
                    }
                }
            }
        }

        // Stockfish-style parent-move feedback.  A node that fails low is
        // evidence that the quiet move leading here was good; a node that
        // finds a refutation says the parent's first non-TT quiet move was
        // bad.  Only complete comparisons contribute, and the parent capture
        // case is skipped because its captured piece is no longer visible.
        if (ply > 0 && !excluded_search && complete_history_comparison) {
            const bool parent_fail_low = best_score <= original_alpha;
            const int first_non_tt_move = parent_frame.had_tt_move ? 2 : 1;
            // parent_frame.move_count holds the number of earlier candidates
            // (0-based) while this child is searched; compare against the
            // 1-based index of the parent's first non-TT move.
            const bool parent_refuted = !parent_fail_low &&
                parent_frame.move_count + 1 == first_non_tt_move;
            if (parent_fail_low || parent_refuted) {
                const SearchHistoryContext& history = ensure_history();
                if (history.count > 0 && !history.continuation_moves[0].is_no_move()) {
                    const Move parent_move = history.continuation_moves[0];
                    if (parent_move.promotion() == Promotion::none) {
                        const Piece parent_piece = state.piece_at(parent_move.to());
                        const Color parent_side = opposite(side_to_move);
                        if (!parent_piece.empty() && parent_piece.color == parent_side) {
                            if (parent_fail_low) {
                                ordering.record_parent_fail_low(
                                    parent_side, parent_move, parent_piece.type,
                                    ply - 1, history, depth);
                            } else {
                                ordering.record_parent_refuted(
                                    parent_side, parent_move, parent_piece.type,
                                    ply - 1, history, depth);
                            }
                            ++stats.quiet_history_updates;
                        }
                    }
                }
            }
        }

        if (best_score == -kInfinity) {
            best_score = static_eval_valid ? static_eval : 0;
        }
        // A depth-valid lower TT entry is a proven floor. If selective
        // pruning or a narrow child path later produces a smaller value, do
        // not let that contradiction turn the node into an exact or upper
        // result. Preserve the known floor and expose the inconsistency as
        // non-authoritative provenance; the legal PV remains the searched
        // move, while this path is barred from becoming a fresh TT proof.
        if (tt_lower_bound_floor > -kInfinity && best_score < tt_lower_bound_floor) {
            best_score = tt_lower_bound_floor;
            best_score_authoritative = false;
            best_score_lower_bound_authoritative = false;
            best_score_safe_lower_bound = true;
            inexact_child_search = true;
            path_selective_bound = true;
        }
        // A node that skipped candidates or relied on an inexact reduced
        // child can still return a useful bound, but that result is not a
        // nominal-depth proof for its caller. Propagate the same provenance
        // used by null/ProbCut/razor cutoffs so a parent cannot promote it to
        // exact or authoritative full-depth metadata.
        const bool unresolved_selective_child = unknown_selective_child ||
            (selective_upper_bound > -kInfinity &&
             (!best_score_safe_lower_bound || selective_upper_bound > best_score));
        path_selective_bound = path_selective_bound || selective_pruning ||
            inexact_child_search || unresolved_selective_child;
        path_lower_bound = best_score_safe_lower_bound;
        const TranspositionBound bound = best_score <= original_alpha ? TranspositionBound::upper
            : best_score >= original_beta ? TranspositionBound::lower : TranspositionBound::exact;
        // Feed the bounded correction history only when the node's result is
        // not a capture/promotion tactic and agrees with the returned bound,
        // keeping tactical swings out of positional residual correction.
        if (correction_keys_valid && !claimable_draw && best_metadata_valid &&
            !best_metadata.is_capture() &&
            best_metadata.move.promotion() == Promotion::none &&
            !(bound == TranspositionBound::upper && best_score >= static_eval) &&
            !(bound == TranspositionBound::lower && best_score <= static_eval) &&
            std::abs(best_score) < kMateThreshold) {
            const int scaled_depth = std::min(depth, kCorrectionUpdateMaxDepth);
            const int bonus = std::clamp(
                (best_score - static_eval) * scaled_depth / kCorrectionUpdateMaxDepth,
                -kCorrectionUpdateMaxBonus, kCorrectionUpdateMaxBonus);
            if (bonus != 0) {
                ordering.update_correction(correction_keys.pawn, correction_keys.material,
                                           correction_keys.king, correction_keys.minor,
                                           correction_keys.major, bonus,
                                           correction_keys.continuation,
                                           correction_keys.has_continuation);
                ++stats.correction_history_updates;
            }
        }
        // An exact bound requires at least one authoritative child and no
        // candidate removed by selective pruning. A node that searched no
        // child must not turn its static fallback into an exact TT answer;
        // that value is only a heuristic estimate for the current node.
        const bool safe_to_store = best_metadata_valid &&
            ((ply > 1 && bound != TranspositionBound::exact) ||
             (bound == TranspositionBound::lower &&
              best_score_lower_bound_authoritative) ||
             (!selective_pruning && !inexact_child_search &&
              !unresolved_selective_child));
        if (!excluded_search && !claimable_draw && !path_repetition_sensitive && safe_to_store) {
            table_access.store(transposition_key, depth, best_score, bound, best_move, ply,
                               frame.tt_pv, raw_static_eval);
        }
        if (root_authoritative_path != nullptr && ply == 0 && !excluded_search) {
            compute_root_authoritative(
                moves_ptr->size(), best_move, best_score, best_metadata_valid,
                best_score_authoritative, best_score_safe_lower_bound,
                claimable_draw, *root_authoritative_path);
        }
        return best_score;
    }

} // namespace koi::detail
