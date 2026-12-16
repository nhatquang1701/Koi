#include "koi/detail/search_ordering_tables.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace koi::detail {
namespace {

// All history tables share Stockfish's fixed-point scale so the LMR bands in
// search_policy (|history| > 512, and the >= 4,096 high-history exclusion) and the
// ordering tiers stay meaningful.  The main table once clamped at the
// counter-move priority (~300k), which made gravity negligible: scores rapidly
// saturated in the thousands, most good quiet moves were excluded from LMR, and
// quiet ordering was distorted.  Keep every table on the same 16,384 scale.
constexpr int kHistoryTableMaximum = 16'384;
constexpr int kMaximumHistoryScore = kHistoryTableMaximum;
constexpr int kCaptureHistoryMaximum = 16'384;

// These priors match Stockfish 19's initial history bias and seed capture,
// piece-to, low-ply, continuation, and pawn histories on worker construction
// so unvisited moves carry that calibrated baseline (unlike `clear()`, which
// resets tables to zero for diagnostics). Score helpers return the sums
// directly without subtracting the priors.
constexpr int kInitialCaptureHistory = -742;
constexpr int kInitialPieceToHistory = -586;
constexpr int kInitialContinuationHistory = -586;
constexpr int kInitialPawnHistory = -1338;
constexpr int kInitialLowPlyHistory = 102;

constexpr int color_index(const Color color) noexcept {
    return color == Color::white ? 0 : 1;
}

constexpr int clamp_history(const std::int64_t value, const int maximum) noexcept {
    return static_cast<int>(std::clamp<std::int64_t>(value, -maximum, maximum));
}

constexpr int clamp_history_i32(const std::int32_t value, const int maximum) noexcept {
    return static_cast<int>(std::clamp<std::int32_t>(value, -maximum, maximum));
}


constexpr std::uint64_t mix64(const std::uint64_t value) noexcept {
    return ordering_mix64(value);
}

constexpr std::size_t continuation_slot(const SearchHistoryContext& context,
                                        const std::size_t distance,
                                        const std::size_t scaled_move) noexcept {
    constexpr std::size_t kSize = SearchOrderingTables::QuietHistoryBatch::kContSize;
    constexpr std::size_t kMask = SearchOrderingTables::QuietHistoryBatch::kContMask;
    const std::uint32_t cached = context.continuation_previous_scaled[distance];
    if (cached != 0U) {
        return (static_cast<std::size_t>(cached) + scaled_move) & kMask;
    }
    const Move previous = context.continuation_moves[distance];
    return previous.is_no_move()
        ? kSize
        : ((table_move_index(previous) * 131U + scaled_move) & kMask);
}

template <typename Entry>
constexpr void update_gravity_entry(Entry& score, const int delta, const int maximum) noexcept {
    const std::int64_t wide_score = score;
    const std::int64_t wide_delta = delta;
    const std::int64_t wide_abs_delta = wide_delta < 0 ? -wide_delta : wide_delta;
    const std::int64_t updated = wide_score + wide_delta -
        (wide_score * wide_abs_delta) / std::max(1, maximum);
    score = static_cast<Entry>(clamp_history(updated, maximum));
}

constexpr int stat_bonus(const int depth) noexcept {
    const int d = std::clamp(depth, 1, 64);
    return std::min(140 * d - 80, 1'600);
}

static_assert([]() constexpr -> bool {
    std::int16_t score = 0;
    update_gravity_entry(score, 1000, kHistoryTableMaximum);
    const bool grew = score == 1000;
    std::int16_t saturated = static_cast<std::int16_t>(kHistoryTableMaximum);
    update_gravity_entry(saturated, 2000, kHistoryTableMaximum);
    std::int16_t negative = static_cast<std::int16_t>(-kHistoryTableMaximum);
    update_gravity_entry(negative, -2000, kHistoryTableMaximum);
    return grew &&
        saturated == kHistoryTableMaximum &&
        negative == -kHistoryTableMaximum &&
        clamp_history(50'000, kHistoryTableMaximum) == kHistoryTableMaximum &&
        clamp_history(-50'000, kHistoryTableMaximum) == -kHistoryTableMaximum &&
        stat_bonus(0) == 60 &&
        stat_bonus(1) == 60 &&
        stat_bonus(64) == 1'600;
}());

} // namespace

SearchOrderingTables::SearchOrderingTables()
    : large_(std::make_unique<LargeTables>()) {
    // `clear()` intentionally retains its historical zeroed-reset contract
    // for diagnostics.  A newly created worker, however, should begin with
    // the calibrated Stockfish-style priors rather than indeterminate heap
    // contents.
    capture_history_.fill(kInitialCaptureHistory);
    piece_to_history_.fill(kInitialPieceToHistory);
    low_ply_history_.fill(kInitialLowPlyHistory);
    continuation_history_.fill(kInitialContinuationHistory);
    // Zero-initialize exact piece-to continuation tables so unvisited pairs
    // stay neutral instead of triggering Koi's <-512 LMR reduction step.
    for (auto& side_arr : large_->piece_to_continuation_history) {
        for (auto& parity_arr : side_arr) {
            parity_arr.fill(0);
        }
    }
    large_->multi_ply_continuation_history.fill(kInitialContinuationHistory);
    large_->pawn_history.fill(kInitialPawnHistory);
    // Correction tables start neutral: the first visit to a key sees the raw
    // evaluator score until the search itself supplies evidence.
    large_->pawn_correction.fill(0);
    large_->material_correction.fill(0);
    large_->king_correction.fill(0);
    large_->minor_correction.fill(0);
    large_->major_correction.fill(0);
    large_->continuation_correction.fill(0);
}

SearchOrderingTables::~SearchOrderingTables() = default;

std::size_t SearchOrderingTables::move_index(const Move move) noexcept {
    return table_move_index(move);
}

std::size_t SearchOrderingTables::piece_to_index(const PieceType piece,
                                                 const Square to) noexcept {
    const std::size_t square = to.index() < Square::kInvalid ?
        static_cast<std::size_t>(to.index()) : 0U;
    return static_cast<std::size_t>(piece_index(piece)) * 64U + square;
}

std::size_t SearchOrderingTables::continuation_index(const Move previous_move,
                                                     const Move move) noexcept {
    // Keep the original hash shape.  A few diagnostics intentionally exercise
    // its collisions, while the exact counter table below remains collision-free.
    constexpr std::size_t mask = kContinuationHistorySize - 1;
    return (move_index(previous_move) * 131U + move_index(move) * 17U) & mask;
}

std::size_t SearchOrderingTables::pawn_index(const SearchHistoryContext& context,
                                             const PieceType piece,
                                             const Square to) noexcept {
    const std::uint64_t dimensions =
        (static_cast<std::uint64_t>(piece_index(piece)) << 8U) |
        static_cast<std::uint64_t>(to.index() < Square::kInvalid ? to.index() : 0U);
    return static_cast<std::size_t>(mix64(context.pawn_key ^ dimensions) &
                                    (kPawnHistorySize - 1));
}

void SearchOrderingTables::update_history(int& score, const int delta,
                                           const int maximum) noexcept {
    update_gravity_entry(score, delta, maximum);
}

void SearchOrderingTables::update_history(std::int16_t& score, const int delta,
                                           const int maximum) noexcept {
    update_gravity_entry(score, delta, maximum);
}

void SearchOrderingTables::clear() noexcept {
    killers_ = {};
    history_ = {};
    counter_moves_ = {};
    counter_confidence_ = {};
    capture_history_ = {};
    piece_to_history_ = {};
    low_ply_history_ = {};
    continuation_history_ = {};
    if (large_ != nullptr) {
        for (auto& side_arr : large_->piece_to_continuation_history) {
            for (auto& parity_arr : side_arr) {
                parity_arr.fill(0);
            }
        }
        large_->multi_ply_continuation_history.fill(0);
        large_->pawn_history.fill(0);
        large_->pawn_correction.fill(0);
        large_->material_correction.fill(0);
        large_->king_correction.fill(0);
        large_->minor_correction.fill(0);
        large_->major_correction.fill(0);
        large_->continuation_correction.fill(0);
    }
}

void SearchOrderingTables::prepare_new_search() noexcept {
    killers_ = {};
    low_ply_history_.fill(kInitialLowPlyHistory);
}

int SearchOrderingTables::quiet_history_score(
    const Color side, const Move move, const std::optional<Move> previous_move) const noexcept {
    if (move.is_no_move()) {
        return 0;
    }
    int score = history_[static_cast<std::size_t>(color_index(side))][move_index(move)];
    if (previous_move.has_value() && !previous_move->is_no_move()) {
        score += continuation_history_[continuation_index(*previous_move, move)];
    }
    return std::clamp(score, -kMaximumHistoryScore, kMaximumHistoryScore);
}

std::int32_t SearchOrderingTables::continuation_history_raw(
    const Color side, const MoveMetadata& metadata,
    const std::size_t move_idx, const SearchHistoryContext& context) const noexcept {
    const std::size_t move_count = std::min(context.count, kSearchContinuationPlies);
    if (move_count == 0) {
        return 0;
    }
    const int piece_i = piece_index(metadata.moving_piece);
    const bool has_cur_pt = piece_i >= 1 && metadata.move.to().index() < Square::kInvalid;
    const bool has_any_pt = has_cur_pt &&
        ((context.continuation_piece_to[0] >= 64U && context.continuation_piece_to[0] < 448U) ||
         (move_count > 1 && context.continuation_piece_to[1] >= 64U && context.continuation_piece_to[1] < 448U) ||
         (move_count > 3 && context.continuation_piece_to[3] >= 64U && context.continuation_piece_to[3] < 448U) ||
         (move_count > 5 && context.continuation_piece_to[5] >= 64U && context.continuation_piece_to[5] < 448U));
    if (has_any_pt) [[likely]] {
        const std::size_t side_index = static_cast<std::size_t>(color_index(side));
        const std::size_t cur_pt = static_cast<std::size_t>(piece_i - 1) * 64U +
            static_cast<std::size_t>(metadata.move.to().index());
        const auto& pt_tables = large_->piece_to_continuation_history[side_index];
        std::int32_t cont_score = 0;
        if (const std::uint16_t e0 = context.continuation_piece_to[0]; e0 >= 64U && e0 < 448U) {
            cont_score += pt_tables[0][static_cast<std::size_t>(e0 - 64U) * kPieceToContDim + cur_pt];
        }
        if (move_count > 1) {
            if (const std::uint16_t e1 = context.continuation_piece_to[1]; e1 >= 64U && e1 < 448U) {
                cont_score += pt_tables[1][static_cast<std::size_t>(e1 - 64U) * kPieceToContDim + cur_pt];
            }
        }
        if (move_count > 3) {
            if (const std::uint16_t e3 = context.continuation_piece_to[3]; e3 >= 64U && e3 < 448U) {
                cont_score += static_cast<std::int32_t>(
                    pt_tables[1][static_cast<std::size_t>(e3 - 64U) * kPieceToContDim + cur_pt]) / 2;
            }
        }
        if (move_count > 5) {
            if (const std::uint16_t e5 = context.continuation_piece_to[5]; e5 >= 64U && e5 < 448U) {
                cont_score += static_cast<std::int32_t>(
                    pt_tables[1][static_cast<std::size_t>(e5 - 64U) * kPieceToContDim + cur_pt]) / 4;
            }
        }
        return cont_score;
    }
    const std::size_t scaled_move = move_idx * 17U;
    std::int32_t cont_score = 0;
    if (const std::size_t pair0 = continuation_slot(context, 0U, scaled_move);
        pair0 < kContinuationHistorySize) {
        cont_score += continuation_history_[pair0];
    }
    const std::int16_t* const multi = large_->multi_ply_continuation_history.data();
    auto add_ply = [&]<std::size_t Distance, int Divisor>() noexcept {
        if (const std::size_t pair = continuation_slot(context, Distance, scaled_move);
            pair < kContinuationHistorySize) {
            cont_score += static_cast<std::int32_t>(
                multi[(Distance - 1U) * kContinuationHistorySize + pair]) / Divisor;
        }
    };
    if (move_count <= 1) return cont_score;
    add_ply.template operator()<1U, 2>();
    if (move_count <= 2) return cont_score;
    add_ply.template operator()<2U, 3>();
    if (move_count <= 3) return cont_score;
    add_ply.template operator()<3U, 4>();
    if (move_count <= 4) return cont_score;
    add_ply.template operator()<4U, 5>();
    if (move_count <= 5) return cont_score;
    add_ply.template operator()<5U, 6>();
    return cont_score;
}

std::int32_t SearchOrderingTables::quiet_history_raw(
    const Color side, const MoveMetadata& metadata,
    const SearchHistoryContext& context, const std::size_t move_idx,
    const std::int32_t cont_score) const noexcept {
    const std::size_t side_index = static_cast<std::size_t>(color_index(side));
    const std::size_t piece_idx = static_cast<std::size_t>(piece_index(metadata.moving_piece));
    const std::size_t to_sq = metadata.move.to().index() < Square::kInvalid ?
        static_cast<std::size_t>(metadata.move.to().index()) : 0U;
    std::int32_t score = history_[side_index][move_idx];
    score += piece_to_history_[piece_idx * 64U + to_sq];
    if (context.ply >= 0 && context.ply < static_cast<int>(kLowPlyHistoryPlies)) {
        score += low_ply_history_[static_cast<std::size_t>(context.ply) * kMoveTableSize +
                                  move_idx];
    }
    score += cont_score;
    const std::uint64_t dims = (static_cast<std::uint64_t>(piece_idx) << 8U) | to_sq;
    score += static_cast<std::int32_t>(
        large_->pawn_history[static_cast<std::size_t>(
            mix64(context.pawn_key ^ dims) & (kPawnHistorySize - 1))]) / 2;
    return score;
}

QuietAndContinuationScores SearchOrderingTables::quiet_and_continuation_scores(
    const Color side, const MoveMetadata& metadata,
    const SearchHistoryContext& context) const noexcept {
    if (metadata.move.is_no_move()) {
        return {};
    }

    const std::size_t move_idx = move_index(metadata.move);
    const std::int32_t cont_score = continuation_history_raw(side, metadata, move_idx, context);

    const int continuation = clamp_history_i32(cont_score, kMaximumHistoryScore);
    if (metadata.is_capture()) {
        return QuietAndContinuationScores{0, continuation};
    }

    return QuietAndContinuationScores{
        clamp_history_i32(quiet_history_raw(side, metadata, context, move_idx, cont_score),
                          kMaximumHistoryScore),
        continuation};
}

int SearchOrderingTables::quiet_history_score(
    const Color side, const MoveMetadata& metadata,
    const SearchHistoryContext& context) const noexcept {
    if (metadata.move.is_no_move()) {
        return 0;
    }
    const std::size_t move_idx = move_index(metadata.move);
    const std::int32_t cont_score = continuation_history_raw(side, metadata, move_idx, context);
    return clamp_history_i32(quiet_history_raw(side, metadata, context, move_idx, cont_score),
                             kMaximumHistoryScore);
}

int SearchOrderingTables::continuation_history_score(
    const MoveMetadata& metadata, const SearchHistoryContext& context) const noexcept {
    if (metadata.move.is_no_move()) {
        return 0;
    }
    return clamp_history_i32(continuation_history_raw(context.side, metadata, move_index(metadata.move), context),
                             kMaximumHistoryScore);
}

SearchOrderingTables::QuietHistoryBatch SearchOrderingTables::prepare_quiet_history_batch(
    const Color side, const SearchHistoryContext& context) const noexcept {
    static_assert(QuietHistoryBatch::kContSize == kContinuationHistorySize);
    static_assert(QuietHistoryBatch::kPawnMask == kPawnHistorySize - 1U);
    static_assert(QuietHistoryBatch::kHistoryMax == kMaximumHistoryScore);
    QuietHistoryBatch batch;
    batch.history_row = history_[static_cast<std::size_t>(color_index(side))].data();
    batch.piece_to_row = piece_to_history_.data();
    batch.low_ply_row = (context.ply >= 0 && context.ply < static_cast<int>(kLowPlyHistoryPlies)) ?
        low_ply_history_.data() + static_cast<std::size_t>(context.ply) * kMoveTableSize :
        nullptr;
    batch.pawn_row = large_->pawn_history.data();
    batch.cont0 = continuation_history_.data();
    batch.multi_cont = large_->multi_ply_continuation_history.data();
    batch.pawn_key = context.pawn_key;
    batch.cont_prev.fill(QuietHistoryBatch::kInvalidOffset);
    batch.cont_pt_rows.fill(nullptr);
    const std::size_t side_index = static_cast<std::size_t>(color_index(side));
    const auto& pt_tables = large_->piece_to_continuation_history[side_index];
    const std::size_t move_count = std::min(context.count, kSearchContinuationPlies);
    std::uint8_t pt_mask = 0U;
    constexpr std::array<std::size_t, 4> kPtDistances{0U, 1U, 3U, 5U};
    for (std::size_t slot = 0; slot < 4U; ++slot) {
        const std::size_t d = kPtDistances[slot];
        if (d < move_count) {
            const std::uint16_t enc = context.continuation_piece_to[d];
            if (enc >= 64U && enc < 448U) {
                batch.cont_pt_rows[slot] =
                    pt_tables[slot == 0U ? 0U : 1U].data() +
                    static_cast<std::size_t>(enc - 64U) * kPieceToContDim;
                pt_mask |= static_cast<std::uint8_t>(1U << slot);
            }
        }
    }
    batch.use_pt_cont = pt_mask != 0U;
    batch.all_pt_cont = pt_mask == 0x0FU;
    std::uint8_t cont_mask = 0U;
    if (!batch.use_pt_cont) {
        for (std::size_t distance = 0; distance < move_count; ++distance) {
            const std::uint32_t cached = context.continuation_previous_scaled[distance];
            if (cached != 0U) {
                batch.cont_prev[distance] =
                    static_cast<std::uint16_t>(cached & (kContinuationHistorySize - 1U));
                cont_mask |= static_cast<std::uint8_t>(1U << distance);
            } else if (!context.continuation_moves[distance].is_no_move()) {
                batch.cont_prev[distance] = static_cast<std::uint16_t>(
                    (table_move_index(context.continuation_moves[distance]) * 131U) &
                    (kContinuationHistorySize - 1U));
                cont_mask |= static_cast<std::uint8_t>(1U << distance);
            }
        }
    }
    batch.all_cont = cont_mask == 0x3FU;
    return batch;
}

Move SearchOrderingTables::proven_counter_move(
    const Color side, const Move previous_move) const noexcept {
    if (previous_move.is_no_move()) {
        return Move::no_move();
    }
    const std::size_t side_index = static_cast<std::size_t>(color_index(side));
    const std::size_t previous_index = move_index(previous_move);
    if (counter_confidence_[side_index][previous_index] < kCounterMoveMinimumConfidence) {
        return Move::no_move();
    }
    return counter_moves_[side_index][previous_index];
}

void SearchOrderingTables::update_correction(const std::uint64_t pawn_key,
                                             const std::uint64_t material_key,
                                             const std::uint64_t king_key,
                                             const int bonus) noexcept {
    if (bonus == 0) {
        return;
    }
    update_history(large_->pawn_correction[correction_slot(pawn_key, kPawnCorrectionHistorySize)],
                   bonus, kCorrectionEntryLimit);
    update_history(large_->material_correction[correction_slot(material_key, kMaterialCorrectionHistorySize)],
                   bonus, kCorrectionEntryLimit);
    update_history(large_->king_correction[correction_slot(king_key, kKingCorrectionHistorySize)],
                   bonus, kCorrectionEntryLimit);
}

void SearchOrderingTables::update_correction(const std::uint64_t pawn_key,
                                             const std::uint64_t material_key,
                                             const std::uint64_t king_key,
                                             const std::uint64_t minor_key,
                                             const std::uint64_t major_key,
                                             const int bonus,
                                             const std::uint64_t continuation_key,
                                             const bool has_continuation) noexcept {
    if (bonus == 0) {
        return;
    }
    update_correction(pawn_key, material_key, king_key, bonus);
    update_history(large_->minor_correction[correction_slot(minor_key, kMinorCorrectionHistorySize)],
                   bonus, kCorrectionEntryLimit);
    update_history(large_->major_correction[correction_slot(major_key, kMajorCorrectionHistorySize)],
                   bonus, kCorrectionEntryLimit);
    if (has_continuation) {
        update_history(
            large_->continuation_correction[correction_slot(
                continuation_key, kContinuationCorrectionHistorySize)],
            bonus, kCorrectionEntryLimit);
    }
}

void SearchOrderingTables::record_quiet_cutoff(
    const Color side, const Move move, const int ply, const int depth,
    const std::optional<Move> previous_move) noexcept {
    if (move.is_no_move() || move.promotion() != Promotion::none) {
        return;
    }

    auto& killers = killers_[static_cast<std::size_t>(normalized_ply(ply))];
    if (killers[0] != move) {
        killers[1] = killers[0];
        killers[0] = move;
    }

    const int depth_bonus = std::clamp(depth, 1, kMaximumPly);
    const int counter_bonus = depth_bonus * depth_bonus;
    const int bonus = stat_bonus(depth);
    std::int16_t& history = history_[static_cast<std::size_t>(color_index(side))][move_index(move)];
    update_history(history, bonus, kMaximumHistoryScore);
    if (previous_move.has_value() && !previous_move->is_no_move()) {
        const std::size_t side_index = static_cast<std::size_t>(color_index(side));
        const std::size_t previous_index = move_index(*previous_move);
        Move& counter_move = counter_moves_[side_index][previous_index];
        std::int16_t& counter_confidence = counter_confidence_[side_index][previous_index];
        if (counter_move != move) {
            counter_move = move;
            counter_confidence = 0;
        }
        update_history(counter_confidence, counter_bonus, kMaximumHistoryScore);
        update_history(continuation_history_[continuation_index(*previous_move, move)],
                       std::min(bonus * 2, 2'400), kHistoryTableMaximum);
    }
}

void SearchOrderingTables::record_quiet_cutoff(
    const Color side, const MoveMetadata& metadata, const int depth,
    const SearchHistoryContext& context) noexcept {
    if (metadata.move.is_no_move() || metadata.is_capture() ||
        metadata.move.promotion() != Promotion::none) {
        return;
    }

    auto& killers = killers_[static_cast<std::size_t>(normalized_ply(context.ply))];
    if (killers[0] != metadata.move) {
        killers[1] = killers[0];
        killers[0] = metadata.move;
    }

    const std::size_t side_index = static_cast<std::size_t>(color_index(side));
    const std::size_t move_idx = move_index(metadata.move);
    const std::size_t scaled_move = move_idx * 17U;
    const int bonus = stat_bonus(depth);
    update_history(history_[side_index][move_idx], bonus, kMaximumHistoryScore);
    if (context.count > 0 && !context.continuation_moves[0].is_no_move()) {
        const int depth_bonus = std::clamp(depth, 1, kMaximumPly);
        const int counter_bonus = depth_bonus * depth_bonus;
        const std::size_t previous_index = move_index(context.continuation_moves[0]);
        Move& counter_move = counter_moves_[side_index][previous_index];
        std::int16_t& counter_confidence = counter_confidence_[side_index][previous_index];
        if (counter_move != metadata.move) {
            counter_move = metadata.move;
            counter_confidence = 0;
        }
        update_history(counter_confidence, counter_bonus, kMaximumHistoryScore);
        const int piece_i = piece_index(metadata.moving_piece);
        const std::uint16_t prev0 = context.continuation_piece_to[0];
        if (piece_i >= 1 && metadata.move.to().index() < Square::kInvalid &&
            prev0 >= 64U && prev0 < 448U) {
            const std::size_t cur_pt = static_cast<std::size_t>(piece_i - 1) * 64U +
                metadata.move.to().index();
            update_history(
                large_->piece_to_continuation_history[side_index][0]
                    [static_cast<std::size_t>(prev0 - 64U) * kPieceToContDim + cur_pt],
                bonus, kHistoryTableMaximum);
        } else if (const std::size_t pair0 = continuation_slot(context, 0U, scaled_move);
                   pair0 < kContinuationHistorySize) {
            update_history(continuation_history_[pair0],
                           std::min(bonus * 2, 2'400), kHistoryTableMaximum);
        }
    }
    update_history(piece_to_history_[piece_to_index(metadata.moving_piece, metadata.move.to())],
                   bonus, kHistoryTableMaximum);
    if (context.ply >= 0 && context.ply < static_cast<int>(kLowPlyHistoryPlies)) {
        update_history(low_ply_history_[static_cast<std::size_t>(context.ply) * kMoveTableSize +
                                        move_idx],
                       bonus, kHistoryTableMaximum);
    }

    const std::size_t move_count = std::min(context.count, kSearchContinuationPlies);
    const int piece_i = piece_index(metadata.moving_piece);
    const bool has_cur_pt = piece_i >= 1 && metadata.move.to().index() < Square::kInvalid;
    const std::size_t cur_pt = has_cur_pt ?
        (static_cast<std::size_t>(piece_i - 1) * 64U + metadata.move.to().index()) : 0U;
    bool updated_pt = false;
    if (has_cur_pt) {
        for (const std::size_t d : {1U, 3U, 5U}) {
            if (d < move_count) {
                const std::uint16_t enc = context.continuation_piece_to[d];
                if (enc >= 64U && enc < 448U) {
                    update_history(
                        large_->piece_to_continuation_history[side_index][1]
                            [static_cast<std::size_t>(enc - 64U) * kPieceToContDim + cur_pt],
                        bonus, kHistoryTableMaximum);
                    updated_pt = true;
                }
            }
        }
    }
    if (!updated_pt) {
        for (std::size_t distance = 1; distance < move_count; ++distance) {
            if (const std::size_t pair = continuation_slot(context, distance, scaled_move);
                pair < kContinuationHistorySize) {
                update_history(
                    large_->multi_ply_continuation_history[
                        (distance - 1U) * kContinuationHistorySize + pair],
                    bonus, kHistoryTableMaximum);
            }
        }
    }
    update_history(large_->pawn_history[pawn_index(context, metadata.moving_piece, metadata.move.to())],
                   bonus, kHistoryTableMaximum);
}

void SearchOrderingTables::record_scaled_multi_ply_continuation(
    const Color side, const MoveMetadata& metadata,
    const std::size_t scaled_move, const SearchHistoryContext& context,
    const int base_bonus) noexcept {
    const std::size_t move_count = std::min(context.count, kSearchContinuationPlies);
    const int piece_i = piece_index(metadata.moving_piece);
    if (piece_i >= 1 && metadata.move.to().index() < Square::kInvalid) {
        const std::size_t side_index = static_cast<std::size_t>(color_index(side));
        const std::size_t cur_pt = static_cast<std::size_t>(piece_i - 1) * 64U +
            metadata.move.to().index();
        bool any_pt = false;
        for (const auto& [d, div] : {std::pair{std::size_t{1}, 1},
                                     std::pair{std::size_t{3}, 2},
                                     std::pair{std::size_t{5}, 4}}) {
            if (d < move_count) {
                const std::uint16_t enc = context.continuation_piece_to[d];
                if (enc >= 64U && enc < 448U) {
                    update_history(
                        large_->piece_to_continuation_history[side_index][1]
                            [static_cast<std::size_t>(enc - 64U) * kPieceToContDim + cur_pt],
                        std::max(1, base_bonus / div), kHistoryTableMaximum);
                    any_pt = true;
                }
            }
        }
        if (any_pt) return;
    }
    auto update_at = [&](const std::size_t distance, const int divisor) noexcept {
        if (const std::size_t pair = continuation_slot(context, distance, scaled_move);
            pair < kContinuationHistorySize) {
            update_history(
                large_->multi_ply_continuation_history[
                    (distance - 1U) * kContinuationHistorySize + pair],
                std::max(1, base_bonus / divisor), kHistoryTableMaximum);
        }
    };
    // Constant divisors keep compiler strength-reduction bit-identical to a loop.
    if (move_count <= 1) {
        return;
    }
    update_at(1, 2);
    if (move_count <= 2) {
        return;
    }
    update_at(2, 3);
    if (move_count <= 3) {
        return;
    }
    update_at(3, 4);
    if (move_count <= 4) {
        return;
    }
    update_at(4, 5);
    if (move_count <= 5) {
        return;
    }
    update_at(5, 6);
}

void SearchOrderingTables::record_quiet_best(
    const Color side, const MoveMetadata& metadata, const int depth,
    const SearchHistoryContext& context) noexcept {
    // A best move that did not cut off still deserves a small positive update;
    // this is the quiet analogue of Stockfish's quiet-best history.
    if (metadata.move.is_no_move() || metadata.is_capture() ||
        metadata.move.promotion() != Promotion::none) {
        return;
    }
    const std::size_t move_idx = move_index(metadata.move);
    const std::size_t scaled_move = move_idx * 17U;
    const int bonus = std::max(1, stat_bonus(depth) / 8);
    std::int16_t& history = history_[static_cast<std::size_t>(color_index(side))][move_idx];
    update_history(history, bonus, kMaximumHistoryScore);
    update_history(piece_to_history_[piece_to_index(metadata.moving_piece, metadata.move.to())],
                   bonus, kHistoryTableMaximum);
    if (context.ply >= 0 && context.ply < static_cast<int>(kLowPlyHistoryPlies)) {
        update_history(low_ply_history_[static_cast<std::size_t>(context.ply) * kMoveTableSize +
                                        move_idx],
                       std::max(1, bonus * 3 / 4), kHistoryTableMaximum);
    }
    if (context.count > 0) {
        const int piece_i = piece_index(metadata.moving_piece);
        const std::uint16_t prev0 = context.continuation_piece_to[0];
        if (piece_i >= 1 && metadata.move.to().index() < Square::kInvalid &&
            prev0 >= 64U && prev0 < 448U) {
            const std::size_t cur_pt = static_cast<std::size_t>(piece_i - 1) * 64U +
                metadata.move.to().index();
            update_history(
                large_->piece_to_continuation_history[static_cast<std::size_t>(color_index(side))][0]
                    [static_cast<std::size_t>(prev0 - 64U) * kPieceToContDim + cur_pt],
                std::max(1, bonus * 3 / 4), kHistoryTableMaximum);
        } else if (const std::size_t pair0 = continuation_slot(context, 0U, scaled_move);
                   pair0 < kContinuationHistorySize) {
            update_history(continuation_history_[pair0],
                           std::max(1, bonus * 3 / 4), kHistoryTableMaximum);
        }
    }
    record_scaled_multi_ply_continuation(side, metadata, scaled_move, context, bonus);
    update_history(large_->pawn_history[pawn_index(context, metadata.moving_piece, metadata.move.to())],
                   bonus, kHistoryTableMaximum);
}

void SearchOrderingTables::record_quiet_fail(
    const Color side, const Move move, const int depth,
    const std::optional<Move> previous_move) noexcept {
    if (move.is_no_move() || move.promotion() != Promotion::none) {
        return;
    }
    const std::size_t move_idx = move_index(move);
    const int malus = -stat_bonus(depth);
    update_history(history_[static_cast<std::size_t>(color_index(side))][move_idx],
                   malus, kMaximumHistoryScore);
    if (previous_move.has_value() && !previous_move->is_no_move()) {
        const std::size_t side_index = static_cast<std::size_t>(color_index(side));
        const std::size_t previous_index = move_index(*previous_move);
        if (counter_moves_[side_index][previous_index] == move) {
            counter_confidence_[side_index][previous_index] = 0;
        }
        update_history(continuation_history_[continuation_index(*previous_move, move)],
                       malus, kHistoryTableMaximum);
    }
}

void SearchOrderingTables::record_quiet_fail(
    const Color side, const MoveMetadata& metadata, const int depth,
    const SearchHistoryContext& context) noexcept {
    if (metadata.move.is_no_move() || metadata.is_capture() ||
        metadata.move.promotion() != Promotion::none) {
        return;
    }
    const std::size_t side_index = static_cast<std::size_t>(color_index(side));
    const std::size_t move_idx = move_index(metadata.move);
    const std::size_t scaled_move = move_idx * 17U;
    const int malus = -stat_bonus(depth);
    update_history(history_[side_index][move_idx], malus, kMaximumHistoryScore);
    if (context.count > 0 && !context.continuation_moves[0].is_no_move()) {
        const std::size_t previous_index = move_index(context.continuation_moves[0]);
        if (counter_moves_[side_index][previous_index] == metadata.move) {
            counter_confidence_[side_index][previous_index] = 0;
        }
        const int piece_i = piece_index(metadata.moving_piece);
        const std::uint16_t prev0 = context.continuation_piece_to[0];
        if (piece_i >= 1 && metadata.move.to().index() < Square::kInvalid &&
            prev0 >= 64U && prev0 < 448U) {
            const std::size_t cur_pt = static_cast<std::size_t>(piece_i - 1) * 64U +
                metadata.move.to().index();
            update_history(
                large_->piece_to_continuation_history[side_index][0]
                    [static_cast<std::size_t>(prev0 - 64U) * kPieceToContDim + cur_pt],
                malus, kHistoryTableMaximum);
        } else if (const std::size_t pair0 = continuation_slot(context, 0U, scaled_move);
                   pair0 < kContinuationHistorySize) {
            update_history(continuation_history_[pair0], malus, kHistoryTableMaximum);
        }
    }
    update_history(piece_to_history_[piece_to_index(metadata.moving_piece, metadata.move.to())],
                   malus, kHistoryTableMaximum);
    if (context.ply >= 0 && context.ply < static_cast<int>(kLowPlyHistoryPlies)) {
        update_history(low_ply_history_[static_cast<std::size_t>(context.ply) * kMoveTableSize +
                                        move_idx],
                       malus, kHistoryTableMaximum);
    }

    const std::size_t move_count = std::min(context.count, kSearchContinuationPlies);
    const int piece_i = piece_index(metadata.moving_piece);
    const bool has_cur_pt = piece_i >= 1 && metadata.move.to().index() < Square::kInvalid;
    const std::size_t cur_pt = has_cur_pt ?
        (static_cast<std::size_t>(piece_i - 1) * 64U + metadata.move.to().index()) : 0U;
    bool updated_pt = false;
    if (has_cur_pt) {
        for (const std::size_t d : {1U, 3U, 5U}) {
            if (d < move_count) {
                const std::uint16_t enc = context.continuation_piece_to[d];
                if (enc >= 64U && enc < 448U) {
                    update_history(
                        large_->piece_to_continuation_history[side_index][1]
                            [static_cast<std::size_t>(enc - 64U) * kPieceToContDim + cur_pt],
                        malus, kHistoryTableMaximum);
                    updated_pt = true;
                }
            }
        }
    }
    if (!updated_pt) {
        for (std::size_t distance = 1; distance < move_count; ++distance) {
            if (const std::size_t pair = continuation_slot(context, distance, scaled_move);
                pair < kContinuationHistorySize) {
                update_history(
                    large_->multi_ply_continuation_history[
                        (distance - 1U) * kContinuationHistorySize + pair],
                    malus, kHistoryTableMaximum);
            }
        }
    }
    update_history(large_->pawn_history[pawn_index(context, metadata.moving_piece, metadata.move.to())],
                   malus, kHistoryTableMaximum);
}

void SearchOrderingTables::record_capture_cutoff(
    const MoveMetadata& metadata, const int depth,
    const SearchHistoryContext& context) noexcept {
    if (!metadata.is_capture()) {
        return;
    }
    const std::size_t scaled_move = move_index(metadata.move) * 17U;
    const int bonus = stat_bonus(depth);
    const int cont_bonus = std::max(1, bonus / 4);
    update_history(capture_history_[capture_index(metadata)], bonus,
                   kCaptureHistoryMaximum);
    // Captures also provide useful continuation information, but keep this
    // update weaker than the quiet history updates so tactical noise cannot
    // permanently dominate a quiet move ordering table.
    if (context.count > 0) {
        const int piece_i = piece_index(metadata.moving_piece);
        const std::uint16_t prev0 = context.continuation_piece_to[0];
        if (piece_i >= 1 && metadata.move.to().index() < Square::kInvalid &&
            prev0 >= 64U && prev0 < 448U) {
            const std::size_t cur_pt = static_cast<std::size_t>(piece_i - 1) * 64U +
                metadata.move.to().index();
            update_history(
                large_->piece_to_continuation_history[static_cast<std::size_t>(color_index(context.side))][0]
                    [static_cast<std::size_t>(prev0 - 64U) * kPieceToContDim + cur_pt],
                cont_bonus, kHistoryTableMaximum);
        } else if (const std::size_t pair0 = continuation_slot(context, 0U, scaled_move);
                   pair0 < kContinuationHistorySize) {
            update_history(continuation_history_[pair0], cont_bonus, kHistoryTableMaximum);
        }
    }
    record_scaled_multi_ply_continuation(context.side, metadata, scaled_move, context, cont_bonus);
}

void SearchOrderingTables::record_capture_best(
    const MoveMetadata& metadata, const int depth,
    const SearchHistoryContext& /*context*/) noexcept {
    if (!metadata.is_capture()) {
        return;
    }
    update_history(capture_history_[capture_index(metadata)],
                   std::max(1, stat_bonus(depth) / 8),
                   kCaptureHistoryMaximum);
}

void SearchOrderingTables::record_capture_fail(
    const MoveMetadata& metadata, const int depth,
    const SearchHistoryContext& /*context*/) noexcept {
    if (!metadata.is_capture()) {
        return;
    }
    update_history(capture_history_[capture_index(metadata)], -stat_bonus(depth),
                   kCaptureHistoryMaximum);
}

void SearchOrderingTables::update_parent_histories(
    const Color side, const Move move, const PieceType piece, const int parent_ply,
    const SearchHistoryContext& context, const int bonus, const bool continuation_only) noexcept {
    if (move.is_no_move() || move.promotion() != Promotion::none || bonus == 0) {
        return;
    }
    const std::size_t move_idx = move_index(move);
    const std::size_t scaled_move = move_idx * 17U;
    if (!continuation_only) {
        update_history(history_[static_cast<std::size_t>(color_index(side))][move_idx],
                       bonus, kMaximumHistoryScore);
        update_history(piece_to_history_[piece_to_index(piece, move.to())], bonus,
                       kHistoryTableMaximum);
        if (parent_ply >= 0 && parent_ply < static_cast<int>(kLowPlyHistoryPlies)) {
            update_history(low_ply_history_[static_cast<std::size_t>(parent_ply) * kMoveTableSize +
                                            move_idx],
                           bonus, kHistoryTableMaximum);
        }
    }

    // The move being updated is the immediate predecessor of the node that
    // supplied `context`, so its own continuation pairs are one ply older than
    // the current node's context. Mirror the weights used by
    // record_quiet_cutoff(): the distance-zero pair is the compact table above,
    // and the multi-ply table starts at the second predecessor.
    const std::size_t side_index = static_cast<std::size_t>(color_index(side));
    const int piece_i = piece_index(piece);
    const bool has_cur_pt = piece_i >= 1 && move.to().index() < Square::kInvalid;
    const std::size_t cur_pt = has_cur_pt ?
        (static_cast<std::size_t>(piece_i - 1) * 64U + move.to().index()) : 0U;
    const std::size_t move_count = std::min(context.count, kSearchContinuationPlies);
    bool any_pt = false;
    if (has_cur_pt && move_count > 1) {
        if (const std::uint16_t prev1 = context.continuation_piece_to[1]; prev1 >= 64U && prev1 < 448U) {
            update_history(
                large_->piece_to_continuation_history[side_index][0]
                    [static_cast<std::size_t>(prev1 - 64U) * kPieceToContDim + cur_pt],
                bonus, kHistoryTableMaximum);
            any_pt = true;
        }
        for (const std::size_t d : {2U, 4U}) {
            if (d < move_count) {
                const std::uint16_t enc = context.continuation_piece_to[d];
                if (enc >= 64U && enc < 448U) {
                    update_history(
                        large_->piece_to_continuation_history[side_index][1]
                            [static_cast<std::size_t>(enc - 64U) * kPieceToContDim + cur_pt],
                        bonus, kHistoryTableMaximum);
                    any_pt = true;
                }
            }
        }
    }
    if (!any_pt) {
        if (move_count > 1) {
            if (const std::size_t pair1 = continuation_slot(context, 1U, scaled_move);
                pair1 < kContinuationHistorySize) {
                update_history(continuation_history_[pair1], bonus * 2, kHistoryTableMaximum);
            }
        }
        for (std::size_t distance = 1; distance + 1 < move_count; ++distance) {
            if (const std::size_t pair = continuation_slot(context, distance + 1U, scaled_move);
                pair < kContinuationHistorySize) {
                update_history(
                    large_->multi_ply_continuation_history[
                        (distance - 1U) * kContinuationHistorySize + pair],
                    bonus, kHistoryTableMaximum);
            }
        }
    }
}

void SearchOrderingTables::record_parent_fail_low(
    const Color side, const Move move, const PieceType piece, const int parent_ply,
    const SearchHistoryContext& context, const int depth) noexcept {
    // Indirect evidence, so half the weight of a direct cutoff at this depth.
    update_parent_histories(side, move, piece, parent_ply, context,
                            std::max(1, stat_bonus(depth) / 2), false);
}

void SearchOrderingTables::record_parent_refuted(
    const Color side, const Move move, const PieceType piece, const int parent_ply,
    const SearchHistoryContext& context, const int depth) noexcept {
    // Stockfish penalizes only the continuation histories of a refuted early
    // quiet move; the move's own failure malus is recorded at its parent node.
    update_parent_histories(side, move, piece, parent_ply, context,
                            -std::max(1, stat_bonus(depth) / 2), true);
}

} // namespace koi::detail
