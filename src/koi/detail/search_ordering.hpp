#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "koi/detail/search_ordering_tables.hpp"
#include "koi/detail/static_exchange.hpp"
#include "koi/game_state.hpp"

namespace koi::detail {

inline constexpr int kTtMovePriority = 1'000'000;

[[nodiscard]] std::uint32_t move_tie_break_key(Move move) noexcept;

class SearchMovePicker;

// SearchMoveOrdering is deliberately private to the search implementation.
// It does not change the rules or UCI interfaces.
class SearchMoveOrdering {
public:
    explicit SearchMoveOrdering(SearchOrderingTables* external_tables = nullptr)
        : owned_tables_(external_tables == nullptr ?
                            std::make_unique<SearchOrderingTables>() : nullptr),
          tables_(external_tables != nullptr ? *external_tables : *owned_tables_) {}
    SearchMoveOrdering(const SearchMoveOrdering&) = delete;
    SearchMoveOrdering& operator=(const SearchMoveOrdering&) = delete;

    void clear() noexcept;
    void order(const GameState& state, std::vector<Move>& moves,
               std::optional<Move> tt_move, int ply,
               std::optional<Move> previous_move = std::nullopt) const;
    void order(const GameState& state, MoveMetadataList& moves,
               std::optional<Move> tt_move, int ply,
               std::optional<Move> previous_move = std::nullopt) const;
    void order(const GameState& state, MoveMetadataList& moves,
               std::optional<Move> tt_move,
               const SearchHistoryContext& history_context) const;
    void order_tactical(const GameState& state, MoveMetadataList& moves,
                        std::optional<Move> tt_move,
                        std::optional<ExchangeContext>& exchange_context) const;
    void order(const GameState& state, std::vector<MoveMetadata>& moves,
               std::optional<Move> tt_move, int ply,
               std::optional<Move> previous_move = std::nullopt) const;
    void record_quiet_cutoff(Color side, Move move, int ply, int depth,
                             std::optional<Move> previous_move = std::nullopt) noexcept;
    void record_quiet_fail(Color side, Move move, int depth,
                           std::optional<Move> previous_move = std::nullopt) noexcept;
    void record_quiet_cutoff(Color side, const MoveMetadata& metadata, int depth,
                             const SearchHistoryContext& history_context) noexcept;
    void record_quiet_best(Color side, const MoveMetadata& metadata, int depth,
                           const SearchHistoryContext& history_context) noexcept;
    void record_quiet_fail(Color side, const MoveMetadata& metadata, int depth,
                           const SearchHistoryContext& history_context) noexcept;
    void record_capture_cutoff(const MoveMetadata& metadata, int depth,
                               const SearchHistoryContext& history_context) noexcept;
    void record_capture_best(const MoveMetadata& metadata, int depth,
                             const SearchHistoryContext& history_context) noexcept;
    void record_capture_fail(const MoveMetadata& metadata, int depth,
                             const SearchHistoryContext& history_context) noexcept;
    void record_parent_fail_low(Color side, Move move, PieceType piece, int parent_ply,
                                const SearchHistoryContext& history_context, int depth) noexcept;
    void record_parent_refuted(Color side, Move move, PieceType piece, int parent_ply,
                               const SearchHistoryContext& history_context, int depth) noexcept;
    [[nodiscard]] bool is_killer(const Move move, const int ply) const noexcept {
        return tables_.is_killer(move, ply);
    }
    [[nodiscard]] int quiet_history_score(
        const Color side, const Move move,
        const std::optional<Move> previous_move = std::nullopt) const noexcept {
        return tables_.quiet_history_score(side, move, previous_move);
    }
    [[nodiscard]] int quiet_history_score(
        const Color side, const MoveMetadata& metadata,
        const SearchHistoryContext& history_context) const noexcept {
        return tables_.quiet_history_score(side, metadata, history_context);
    }
    [[nodiscard]] int continuation_history_score(
        const MoveMetadata& metadata,
        const SearchHistoryContext& history_context) const noexcept {
        return tables_.continuation_history_score(metadata, history_context);
    }
    [[nodiscard]] QuietAndContinuationScores quiet_and_continuation_scores(
        const Color side, const MoveMetadata& metadata,
        const SearchHistoryContext& history_context) const noexcept {
        return tables_.quiet_and_continuation_scores(side, metadata, history_context);
    }
    [[nodiscard]] int capture_history_score(const MoveMetadata& metadata) const noexcept {
        return tables_.capture_history_score(metadata);
    }
    [[nodiscard]] bool is_proven_counter_move(
        const Color side, const Move previous_move, const Move move) const noexcept {
        return tables_.is_proven_counter_move(side, previous_move, move);
    }
#if defined(__clang__) || defined(__GNUC__)
#define KOI_ORD_CORR_INLINE __attribute__((always_inline)) inline
#elif defined(_MSC_VER)
#define KOI_ORD_CORR_INLINE __forceinline
#else
#define KOI_ORD_CORR_INLINE inline
#endif

    [[nodiscard]] KOI_ORD_CORR_INLINE int correction_value(
        std::uint64_t pawn_key, std::uint64_t material_key,
        std::uint64_t king_key) const noexcept {
        return tables_.correction_value(pawn_key, material_key, king_key);
    }
    [[nodiscard]] KOI_ORD_CORR_INLINE int correction_value(
        std::uint64_t pawn_key, std::uint64_t material_key,
        std::uint64_t king_key, std::uint64_t minor_key,
        std::uint64_t major_key, std::uint64_t continuation_key = 0,
        bool has_continuation = false) const noexcept {
        return tables_.correction_value(pawn_key, material_key, king_key, minor_key,
                                        major_key, continuation_key, has_continuation);
    }

#undef KOI_ORD_CORR_INLINE
    void update_correction(std::uint64_t pawn_key, std::uint64_t material_key,
                           std::uint64_t king_key, int bonus) noexcept;
    void update_correction(std::uint64_t pawn_key, std::uint64_t material_key,
                           std::uint64_t king_key, std::uint64_t minor_key,
                           std::uint64_t major_key, int bonus,
                           std::uint64_t continuation_key = 0,
                           bool has_continuation = false) noexcept;

private:
    friend class SearchMovePicker;

    [[nodiscard]] int priority(const GameState& state, const MoveMetadata& metadata,
                               std::optional<Move> tt_move, int ply,
                               std::optional<Move> previous_move) const;
    [[nodiscard]] int priority(const GameState& state, const MoveMetadata& metadata,
                               std::optional<Move> tt_move,
                               const SearchHistoryContext& history_context) const;

    template <typename PriorityFn>
    void order_with_priority(const GameState& state, std::span<MoveMetadata> moves,
                             PriorityFn&& priority_fn) const;

    struct ScoredMove {
        MoveMetadata metadata{};
        int priority = 0;
        std::uint32_t tie_break = 0;
    };

    std::unique_ptr<SearchOrderingTables> owned_tables_;
    SearchOrderingTables& tables_;
};

// SearchMovePicker mirrors Stockfish's staged MovePicker while retaining
// Koi's fixed metadata container and deterministic tie-breaking. It owns only
// bounded stack storage; all history state remains in the parent ordering
// object and all move legality remains authoritative in GameState metadata.
class SearchMovePicker {
public:
    enum class Mode : std::uint8_t { main, quiescence, evasion };

    using HistoryInitFn = const SearchHistoryContext* (*)(void*) noexcept;

    SearchMovePicker(const SearchMoveOrdering& ordering, const GameState& state,
                     const MoveMetadataList& moves, std::optional<Move> tt_move,
                     const SearchHistoryContext* history_context, Mode mode,
                     Move excluded_move = Move::no_move(),
                     MoveMetadataList* mutable_moves = nullptr,
                     std::optional<Color> side_to_move_hint = std::nullopt) noexcept
        : ordering_(ordering), state_(state), moves_(moves),
          history_context_(history_context), tt_move_(tt_move),
          excluded_move_(excluded_move), mode_(mode), stage_(first_stage()),
          mutable_moves_(mutable_moves), defer_quiets_(mutable_moves != nullptr),
          side_to_move_(side_to_move_hint.value_or(Color::white)),
          side_to_move_ready_(side_to_move_hint.has_value()) {}

    void set_lazy_history(const HistoryInitFn fn, void* const ctx) noexcept {
        history_init_fn_ = fn;
        history_init_ctx_ = ctx;
    }

    // Mode-specialized inline entry points used by quiescence() and negamax()
    // where the picker mode is statically known at the call site. Keeping the
    // hot stage checks and short incremental pick inline eliminates cross-TU
    // dispatch overhead on every move while keeping cold preparation out of line.
    // Hot search callers pass ComputeOrderingScore=false because search never
    // reads `ordering_score` and single-candidate quiet-check/evasion stages do
    // not need history table lookups just to emit their sole remaining move.
    template <bool ComputeOrderingScore = true>
    [[nodiscard]] const MoveMetadata* next_quiescence() {
        for (;;) {
            if (stage_ == Stage::good_captures) {
                if (!captures_prepared_) [[unlikely]] {
                    prepare_quiescence_candidates();
                }
                constexpr std::size_t rank = static_cast<std::size_t>(Stage::good_captures);
                if (stage_cursor_[rank] < stage_end_[rank]) {
                    const Candidate candidate = staged_[pick_next_in_stage(rank)];
                    const std::size_t source_index = candidate_source_index(candidate);
                    emitted_metadata_ = moves_[source_index];
                    if (emitted_metadata_.is_capture()) {
                        emitted_metadata_.see_score = see_scores_[source_index];
                        emitted_metadata_.see_computed = true;
                    }
                    emitted_metadata_.ordering_score = candidate_priority(candidate);
                    return &emitted_metadata_;
                }
                stage_ = Stage::quiet_checks;
                continue;
            }
            if (stage_ == Stage::quiet_checks) {
                constexpr std::size_t rank = static_cast<std::size_t>(Stage::quiet_checks);
                if (stage_cursor_[rank] < stage_end_[rank]) {
                    if constexpr (!ComputeOrderingScore) {
                        if (!quiet_checks_scored_ &&
                            stage_end_[rank] - stage_cursor_[rank] == 1U) {
                            const std::size_t source_index =
                                candidate_source_index(staged_[stage_cursor_[rank]++]);
                            emitted_metadata_ = moves_[source_index];
                            emitted_metadata_.ordering_score = 0;
                            return &emitted_metadata_;
                        }
                    }
                    if (!quiet_checks_scored_) [[unlikely]] {
                        score_quiescence_quiet_checks();
                    }
                    const Candidate candidate = staged_[pick_next_in_stage(rank)];
                    const std::size_t source_index = candidate_source_index(candidate);
                    emitted_metadata_ = moves_[source_index];
                    emitted_metadata_.ordering_score = candidate_priority(candidate);
                    return &emitted_metadata_;
                }
                stage_ = Stage::done;
                return nullptr;
            }
            if (stage_ == Stage::tt) {
                if (const MoveMetadata* tt = emit_tt(); tt != nullptr) {
                    stage_ = Stage::good_captures;
                    return tt;
                }
                stage_ = Stage::good_captures;
                continue;
            }
            return nullptr;
        }
    }

    template <bool ComputeOrderingScore = true>
    [[nodiscard]] const MoveMetadata* next_evasion() {
        for (;;) {
            if (stage_ == Stage::evasions) {
                if (!captures_prepared_) [[unlikely]] {
                    if constexpr (!ComputeOrderingScore) {
                        if (moves_.size() == 1U ||
                            (moves_.size() == 2U && tt_emitted_index_ < 2U)) {
                            captures_prepared_ = true;
                            stage_ = Stage::done;
                            const std::size_t only = moves_.size() == 1U
                                ? 0U
                                : (1U - static_cast<std::size_t>(tt_emitted_index_));
                            if (only != tt_emitted_index_ &&
                                moves_[only].move != excluded_move_) {
                                emitted_metadata_ = moves_[only];
                                emitted_metadata_.ordering_score = 0;
                                return &emitted_metadata_;
                            }
                            return nullptr;
                        }
                    }
                    prepare_evasion_candidates();
                }
                constexpr std::size_t rank = static_cast<std::size_t>(Stage::evasions);
                if (stage_cursor_[rank] < stage_end_[rank]) {
                    const Candidate candidate = staged_[pick_next_in_stage(rank)];
                    emitted_metadata_ = moves_[candidate_source_index(candidate)];
                    emitted_metadata_.ordering_score = candidate_priority(candidate);
                    return &emitted_metadata_;
                }
                stage_ = Stage::done;
                return nullptr;
            }
            if (stage_ == Stage::tt) {
                if (const MoveMetadata* tt = emit_tt(); tt != nullptr) {
                    stage_ = Stage::evasions;
                    return tt;
                }
                stage_ = Stage::evasions;
                continue;
            }
            return nullptr;
        }
    }

    // Kept out of line to avoid inflating negamax()'s register pressure while
    // keeping quiescence() and evasion() hot paths inline.
    [[nodiscard]] const MoveMetadata* next_main();

    // Emits the next candidate, or nullptr when no stage remains.  The
    // returned record lives in the picker's emission scratch and is valid
    // only until the following next() call overwrites it: callers bind it per
    // iteration and finish with it before advancing the picker.  A picker
    // instance is driven from one place at a time, and recursive nodes use
    // their own picker objects, so live records never share scratch.
    [[nodiscard]] const MoveMetadata* next() {
        switch (mode_) {
        case Mode::main:
            return next_main();
        case Mode::quiescence:
            return next_quiescence();
        case Mode::evasion:
            return next_evasion();
        }
        return nullptr;
    }

    // Called by a cut node after enough forcing moves have been searched. The
    // current candidate is preserved, while later quiet stages are skipped in
    // the same direction as Stockfish's skip_quiet_moves().
    void skip_quiet_moves() noexcept { skip_quiets_ = true; }

private:
    enum class Stage : std::uint8_t {
        tt,
        good_captures,
        good_quiets,
        bad_captures,
        bad_quiets,
        quiet_checks,
        evasions,
        done,
    };

    // Deliberately without default member initializers: `staged_` is written
    // for every candidate before any entry is read, and a picker is built once
    // per node, so zeroing 256 records here would be pure per-node overhead.
    // Bits [63..32] carry the inverted signed priority, bits [31..9] carry the
    // tie-break key, and bits [8..0] carry the source index into `moves_`.
    using Candidate = std::uint64_t;
    static_assert(kMaximumLegalMoves <= 512U,
                  "Candidate source_index packing requires <= 512 legal moves");

    static constexpr std::size_t kStageRankCount =
        static_cast<std::size_t>(Stage::done) + 1U;
    static_assert(kStageRankCount <= 8U, "Stage sorted bitmask requires <= 8 stages");

#if defined(__clang__) || defined(__GNUC__)
#define KOI_PICKER_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define KOI_PICKER_NOINLINE __declspec(noinline)
#else
#define KOI_PICKER_NOINLINE
#endif

    static constexpr std::size_t kIncrementalPickPrefix = 6U;

    // Ascending 64-bit packed candidate record:
    // - bits [63..32]: inverted sign-flipped priority (priority descending)
    // - bits [31..9]:  inj. move_tie_break_key (max 20,804 < 2^15, fits in 23 bits)
    // - bits [8..0]:   source_index in `moves_` (< 512)
    static_assert(((64U * 64U + 64U) * 5U + 4U) < (1ULL << 23U),
                  "tie_break key must fit in bits [31..9]");

    [[nodiscard]] static constexpr Candidate pack_candidate(
        const int priority, const std::uint32_t tie_break, const std::size_t index) noexcept {
        const std::uint32_t inverted = ~(static_cast<std::uint32_t>(priority) ^ 0x80000000U);
        return (static_cast<std::uint64_t>(inverted) << 32U) |
            (static_cast<std::uint64_t>(tie_break) << 9U) |
            static_cast<std::uint64_t>(index);
    }

    [[nodiscard]] static constexpr std::size_t candidate_source_index(
        const Candidate candidate) noexcept {
        return static_cast<std::size_t>(candidate & 0x1FFU);
    }

    [[nodiscard]] static constexpr int candidate_priority(const Candidate candidate) noexcept {
        return static_cast<int>(static_cast<std::int32_t>(
            ~static_cast<std::uint32_t>(candidate >> 32U) ^ 0x80000000U));
    }

    [[nodiscard]] bool is_good_capture(const MoveMetadata& metadata) const noexcept;
    [[nodiscard]] Stage first_stage() const noexcept {
        if (tt_move_.has_value()) {
            return Stage::tt;
        }
        return mode_ == Mode::evasion ? Stage::evasions : Stage::good_captures;
    }
    [[nodiscard]] MoveMetadata materialize(std::size_t index);
    KOI_PICKER_NOINLINE void prepare_quiescence_candidates();
    KOI_PICKER_NOINLINE void prepare_evasion_candidates();
    KOI_PICKER_NOINLINE void prepare_main_captures();
    KOI_PICKER_NOINLINE void prepare_main_quiets_deferred();
    KOI_PICKER_NOINLINE void prepare_main_quiets();
    template <SearchOrderingTables::QuietHistoryBatch::ContMode Mode, bool SkipLowPly>
    void prepare_main_quiets_impl(Color side, const SearchOrderingTables::QuietHistoryBatch& quiet_batch);
    KOI_PICKER_NOINLINE void score_quiescence_quiet_checks();
    KOI_PICKER_NOINLINE void sort_stage_tail(std::size_t rank) noexcept;
    [[nodiscard]] std::size_t pick_next_in_stage(const std::size_t rank) noexcept {
        const std::size_t begin = stage_begin_[rank];
        const std::size_t end = stage_end_[rank];
        const std::size_t cursor = stage_cursor_[rank];
        const std::uint8_t rank_bit = static_cast<std::uint8_t>(1U << rank);
        if ((stage_sorted_mask_ & rank_bit) == 0U) {
            const std::size_t remaining = end - cursor;
            if (remaining <= 1U) {
                stage_sorted_mask_ |= rank_bit;
            } else if (cursor - begin < kIncrementalPickPrefix) {
                std::size_t best_slot = cursor;
                Candidate best_key = staged_[cursor];
                for (std::size_t probe = cursor + 1U; probe < end; ++probe) {
                    if (staged_[probe] < best_key) {
                        best_key = staged_[probe];
                        best_slot = probe;
                    }
                }
                if (best_slot != cursor) {
                    std::swap(staged_[cursor], staged_[best_slot]);
                }
            } else {
                sort_stage_tail(rank);
            }
        }
        stage_cursor_[rank] = static_cast<std::uint16_t>(cursor + 1U);
        return cursor;
    }
#undef KOI_PICKER_NOINLINE
    [[nodiscard]] const MoveMetadata* emit_tt();
    [[nodiscard]] int resolved_capture_priority(std::size_t source_index,
                                                std::uint64_t candidate) const;
    [[nodiscard]] Color side_to_move() const noexcept {
        if (!side_to_move_ready_) {
            side_to_move_ = state_.side_to_move();
            side_to_move_ready_ = true;
        }
        return side_to_move_;
    }

    const SearchMoveOrdering& ordering_;
    const GameState& state_;
    const MoveMetadataList& moves_;
    // Borrowed, not owned: the constructor pointer must refer to a context the
    // caller keeps alive through the picker loop, so the picker never carries
    // a copy of the 96-byte record.
    const SearchHistoryContext* history_context_;
    HistoryInitFn history_init_fn_ = nullptr;
    void* history_init_ctx_ = nullptr;
    std::optional<Move> tt_move_;
    Move excluded_move_;
    Mode mode_ = Mode::main;
    Stage stage_ = Stage::done;
    std::array<std::int16_t, kMaximumLegalMoves> see_scores_;
    // Exchange baseline for this picker, built lazily on the first capture
    // whose SEE is not already available and reused for every later capture.
    // It cannot go stale: `state_` is only mutated by the search's
    // transactional make/unmake, which completes between next() calls
    // (position.cpp restores the pre-move snapshot on unmake and rolls a
    // rejected make back), so the baseline still describes the position the
    // picker was built for.
    std::optional<ExchangeContext> see_context_;
    std::array<Candidate, kMaximumLegalMoves> staged_;
    // Candidates are grouped into disjoint stage ranges and selected
    // incrementally (or sorted lazily past a small prefix), so stages and late
    // moves skipped by cutoffs never pay for full-list scoring or introsort.
    std::array<std::uint16_t, kStageRankCount> stage_begin_;
    std::array<std::uint16_t, kStageRankCount> stage_end_;
    std::array<std::uint16_t, kStageRankCount> stage_cursor_;
    std::uint8_t stage_sorted_mask_ = 0;
    // Emission scratch for next(): every return path writes it before the
    // pointer is handed out, and the following emitted record overwrites it.
    // Deliberately uninitialized: MoveMetadata has no meaningful empty value
    // here and the record is always assigned before it can be read.
    MoveMetadata emitted_metadata_;
    MoveMetadataList* mutable_moves_ = nullptr;
    std::uint16_t tt_emitted_index_ = static_cast<std::uint16_t>(kMaximumLegalMoves);
    std::size_t main_quiet_start_ = 0;
    std::size_t main_captures_end_ = 0;
    std::size_t deferred_bad_capture_count_ = 0;
    std::size_t deferred_bad_capture_index_ = 0;
    bool captures_prepared_ = false;
    bool quiets_prepared_ = false;
    bool quiet_checks_scored_ = false;
    bool tt_emitted_ = false;
    bool skip_quiets_ = false;
    bool defer_quiets_ = false;
    mutable Color side_to_move_ = Color::white;
    mutable bool side_to_move_ready_ = false;
};

} // namespace koi::detail
