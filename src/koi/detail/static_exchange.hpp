#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

#include "koi/detail/attack_tables.hpp"
#include "koi/game_state.hpp"
#include "koi/piece_values.hpp"
#include "koi/position.hpp"

namespace koi::detail {

// Returns the conservative material gain of a legal capture sequence on the
// destination square, from the moving side's perspective. Non-captures return
// zero.
[[nodiscard]] int static_exchange_gain(const GameState&, Move) noexcept;
[[nodiscard]] int static_exchange_gain(const GameState&, const MoveMetadata&) noexcept;

constexpr int exchange_piece_value(PieceType type) noexcept {
    return piece_material_value(type);
}

constexpr PieceType promotion_piece_type(Promotion promotion) noexcept {
    switch (promotion) {
    case Promotion::knight:
        return PieceType::knight;
    case Promotion::bishop:
        return PieceType::bishop;
    case Promotion::rook:
        return PieceType::rook;
    case Promotion::queen:
        return PieceType::queen;
    case Promotion::none:
        return PieceType::pawn;
    }
    return PieceType::pawn;
}

constexpr int promotion_exchange_gain(Promotion promotion) noexcept {
    return exchange_piece_value(promotion_piece_type(promotion)) - exchange_piece_value(PieceType::pawn);
}

constexpr bool exchange_square_valid(int square) noexcept {
    return square >= 0 && square < 64;
}

constexpr std::size_t exchange_color_index(Color color) noexcept {
    return color == Color::white ? 0U : 1U;
}

constexpr std::uint64_t exchange_square_bit(int square) noexcept {
    return std::uint64_t{1} << square;
}

static_assert(promotion_piece_type(Promotion::none) == PieceType::pawn &&
                  promotion_piece_type(Promotion::knight) == PieceType::knight &&
                  promotion_piece_type(Promotion::bishop) == PieceType::bishop &&
                  promotion_piece_type(Promotion::rook) == PieceType::rook &&
                  promotion_piece_type(Promotion::queen) == PieceType::queen &&
                  promotion_exchange_gain(Promotion::none) == 0 &&
                  promotion_exchange_gain(Promotion::knight) > 0 &&
                  promotion_exchange_gain(Promotion::knight) <
                      promotion_exchange_gain(Promotion::bishop) &&
                  promotion_exchange_gain(Promotion::bishop) <
                      promotion_exchange_gain(Promotion::rook) &&
                  promotion_exchange_gain(Promotion::rook) <
                      promotion_exchange_gain(Promotion::queen) &&
                  !exchange_square_valid(-1) && exchange_square_valid(0) &&
                  exchange_square_valid(63) && !exchange_square_valid(64) &&
                  exchange_color_index(Color::white) == 0U &&
                  exchange_color_index(Color::black) == 1U &&
                  exchange_square_bit(0) == 1ULL && exchange_square_bit(63) == (1ULL << 63),
              "Static exchange promotion and coordinate helpers must satisfy bounds");

// Lightweight bitboard view for static exchange evaluation.  Exchange evaluation
// only needs the maintained piece bitboards, combined occupancy, the king
// squares, and the side to move — avoiding both the 128-byte mailbox copy
// and full evaluation feature extraction.
//
// `piece_bitboards` follows the native layout: one mask per color and piece
// type, indexed by static_cast<std::size_t>(PieceType), with slot 0
// (PieceType::none) unused.
struct ExchangeContext {
    const std::array<std::array<std::uint64_t, 7>, 2>* piece_bitboards = nullptr;
    std::uint64_t occupied = 0;
    std::array<int, 2> king_squares{-1, -1};
    Color side_to_move = Color::white;
};

template <typename Snapshot>
[[nodiscard]] inline ExchangeContext exchange_context_from_snapshot(const Snapshot& snap) noexcept {
    ExchangeContext context;
    context.piece_bitboards = snap.piece_bitboards;
    context.occupied = snap.occupied;
    context.side_to_move = snap.side_to_move;
    if (context.piece_bitboards != nullptr) {
        const auto& bitboards = *context.piece_bitboards;
        for (std::size_t color_index = 0; color_index < 2; ++color_index) {
            const std::uint64_t king =
                bitboards[color_index][static_cast<std::size_t>(PieceType::king)];
            if (king != 0) {
                context.king_squares[color_index] = static_cast<int>(std::countr_zero(king));
            }
        }
    }
    return context;
}

// Builds the exchange baseline directly from the native position bitboards.
inline ExchangeContext exchange_context_from(const Position& position) noexcept {
    return exchange_context_from_snapshot(position.exchange_snapshot());
}

// Same baseline through the public GameState surface, for search code that
// only holds a GameState.
inline ExchangeContext exchange_context_from(const GameState& state) noexcept {
    return exchange_context_from_snapshot(state.exchange_snapshot());
}

// True when `attacker` attacks `target` in the trial state.
inline bool exchange_square_attacked_by_masked(
    const std::array<std::uint64_t, 7>& enemy_pieces,
    std::uint64_t occupied,
    int target,
    Color attacker,
    std::uint64_t alive_mask) noexcept {
    if (!exchange_square_valid(target)) {
        return false;
    }
    const std::uint64_t pawns =
        enemy_pieces[static_cast<std::size_t>(PieceType::pawn)] & alive_mask;
    if ((pawn_attackers_of(target, attacker == Color::white) & pawns) != 0) {
        return true;
    }
    if ((knight_attacks(target) &
         (enemy_pieces[static_cast<std::size_t>(PieceType::knight)] & alive_mask)) != 0) {
        return true;
    }
    if ((king_attacks(target) &
         (enemy_pieces[static_cast<std::size_t>(PieceType::king)] & alive_mask)) != 0) {
        return true;
    }
    const std::uint64_t queens =
        enemy_pieces[static_cast<std::size_t>(PieceType::queen)] & alive_mask;
    const std::uint64_t bishops =
        (enemy_pieces[static_cast<std::size_t>(PieceType::bishop)] & alive_mask) | queens;
    if (bishops != 0 && (bishop_pseudo_attacks(target) & bishops) != 0 &&
        (bishop_attacks(target, occupied) & bishops) != 0) {
        return true;
    }
    const std::uint64_t rooks =
        (enemy_pieces[static_cast<std::size_t>(PieceType::rook)] & alive_mask) | queens;
    if (rooks != 0 && (rook_pseudo_attacks(target) & rooks) != 0 &&
        (rook_attacks(target, occupied) & rooks) != 0) {
        return true;
    }
    return false;
}

#if defined(__clang__) || defined(__GNUC__)
#define KOI_SEE_ALWAYS_INLINE __attribute__((always_inline)) inline
#elif defined(_MSC_VER)
#define KOI_SEE_ALWAYS_INLINE __forceinline
#else
#define KOI_SEE_ALWAYS_INLINE inline
#endif

struct ExchangeLegalityState {
    const std::array<std::uint64_t, 7>& enemy_pieces;
    std::uint64_t occupied;
    std::uint64_t target_bit;
    std::uint64_t alive_enemy_mask;
    int own_king_sq;
    Color enemy;
    bool ready = false;
    bool always_in_check = false;
    std::uint64_t pinned = 0;

    [[nodiscard]] KOI_SEE_ALWAYS_INLINE bool is_legal_non_king(int source) noexcept {
        if (!ready) {
            ready = true;
            if (!exchange_square_valid(own_king_sq)) {
                return true;
            }
            const std::uint64_t enemy_pawns =
                enemy_pieces[static_cast<std::size_t>(PieceType::pawn)] & alive_enemy_mask;
            if ((pawn_attackers_of(own_king_sq, enemy == Color::white) & enemy_pawns) != 0) {
                always_in_check = true;
                return false;
            }
            const std::uint64_t enemy_knights =
                enemy_pieces[static_cast<std::size_t>(PieceType::knight)] & alive_enemy_mask;
            if ((knight_attacks(own_king_sq) & enemy_knights) != 0) {
                always_in_check = true;
                return false;
            }
            const std::uint64_t enemy_kings =
                enemy_pieces[static_cast<std::size_t>(PieceType::king)] & alive_enemy_mask;
            if ((king_attacks(own_king_sq) & enemy_kings) != 0) {
                always_in_check = true;
                return false;
            }
            const std::uint64_t enemy_queens =
                enemy_pieces[static_cast<std::size_t>(PieceType::queen)];
            const std::uint64_t enemy_bq =
                (enemy_pieces[static_cast<std::size_t>(PieceType::bishop)] | enemy_queens) &
                alive_enemy_mask;
            const std::uint64_t enemy_rq =
                (enemy_pieces[static_cast<std::size_t>(PieceType::rook)] | enemy_queens) &
                alive_enemy_mask;
            std::uint64_t snipers =
                (enemy_bq != 0 ? (bishop_pseudo_attacks(own_king_sq) & enemy_bq) : 0ULL) |
                (enemy_rq != 0 ? (rook_pseudo_attacks(own_king_sq) & enemy_rq) : 0ULL);
            if (snipers != 0) {
                // Every aligned alive enemy slider `s` checks `own_king_sq` after
                // removing `source` iff `between_mask(king, s) & (occupied | target_bit)`
                // is either empty (already in check) or equals `{source}` (pinned).
                const std::uint64_t base_occ = occupied | target_bit;
                std::uint64_t pin_mask = 0;
                while (snipers != 0) {
                    const int sniper = static_cast<int>(std::countr_zero(snipers));
                    snipers &= snipers - 1;
                    const std::uint64_t blockers =
                        detail::between_mask(own_king_sq, sniper) & base_occ;
                    if (blockers == 0) {
                        always_in_check = true;
                        return false;
                    }
                    if ((blockers & (blockers - 1)) == 0) {
                        pin_mask |= blockers;
                    }
                }
                pinned = pin_mask;
            }
        }
        if (always_in_check) {
            return false;
        }
        return (pinned & exchange_square_bit(source)) == 0;
    }
};

template <PieceType Type, bool Promotes>
[[nodiscard]] KOI_SEE_ALWAYS_INLINE int try_exchange_bucket(
    std::uint64_t candidates,
    Color side,
    ExchangeLegalityState& legality,
    Piece& recapturing_piece,
    int& promotion_gain) noexcept {
    while (candidates != 0) {
        const int source = static_cast<int>(std::countr_zero(candidates));
        candidates &= candidates - 1;
        if (legality.is_legal_non_king(source)) {
            recapturing_piece = Piece{Promotes ? PieceType::queen : Type, side};
            promotion_gain = Promotes
                ? (exchange_piece_value(PieceType::queen) -
                   exchange_piece_value(PieceType::pawn))
                : 0;
            return source;
        }
    }
    return -1;
}

#undef KOI_SEE_ALWAYS_INLINE

// Finds the least-valuable legal recapture square for `side` on `target` (with
// lowest square index breaking any equal-type ties), stopping as soon as the
// cheapest piece bucket yields a legal move. Piece material values are strictly
// ordered: pawn < knight < bishop < rook < queen < king.
[[nodiscard]] inline int find_least_valuable_legal_attacker(
    const std::array<std::array<std::uint64_t, 7>, 2>& piece_bitboards,
    const std::uint64_t occupied,
    const std::array<int, 2>& king_squares,
    int target,
    Color side,
    Piece& recapturing_piece,
    int& promotion_gain) noexcept {
    static_assert(piece_material_value(PieceType::pawn) < piece_material_value(PieceType::knight) &&
                  piece_material_value(PieceType::knight) < piece_material_value(PieceType::bishop) &&
                  piece_material_value(PieceType::bishop) < piece_material_value(PieceType::rook) &&
                  piece_material_value(PieceType::rook) < piece_material_value(PieceType::queen) &&
                  piece_material_value(PieceType::queen) < piece_material_value(PieceType::king));
    if (!exchange_square_valid(target)) {
        return -1;
    }
    const std::size_t side_index = exchange_color_index(side);
    const std::size_t opp_index = 1U - side_index;
    const auto& own_pieces = piece_bitboards[side_index];
    const auto& enemy_pieces = piece_bitboards[opp_index];
    const Color enemy = opposite(side);
    const std::uint64_t target_bit = exchange_square_bit(target);
    const std::uint64_t alive_mask = occupied & ~target_bit;
    const int own_king_sq = king_squares[side_index];
    const bool pawn_promotes = (target >> 3 == 0 || target >> 3 == 7);

    // Lazily precompute aligned enemy sliders and non-slider checks on `own_king_sq`
    // once per attacker search: since `occ_after = (occupied | target_bit) & ~src_bit`
    // only clears `src_bit`, non-aligned attackers cannot expose a slider pin, and
    // non-slider checks depend only on `own_king_sq` and `alive_mask`.
    ExchangeLegalityState legality{
        enemy_pieces, occupied, target_bit, alive_mask, own_king_sq, enemy};

    if (const std::uint64_t pawns =
            pawn_attackers_of(target, side == Color::white) &
            (own_pieces[static_cast<std::size_t>(PieceType::pawn)] & alive_mask);
        pawns != 0) {
        const int sq = pawn_promotes
            ? try_exchange_bucket<PieceType::pawn, true>(
                  pawns, side, legality, recapturing_piece, promotion_gain)
            : try_exchange_bucket<PieceType::pawn, false>(
                  pawns, side, legality, recapturing_piece, promotion_gain);
        if (sq >= 0) {
            return sq;
        }
    }
    if (!legality.always_in_check) {
        if (const std::uint64_t knights =
                knight_attacks(target) &
                (own_pieces[static_cast<std::size_t>(PieceType::knight)] & alive_mask);
            knights != 0) {
            if (const int sq = try_exchange_bucket<PieceType::knight, false>(
                    knights, side, legality, recapturing_piece, promotion_gain);
                sq >= 0) {
                return sq;
            }
        }

        const std::uint64_t own_bishops =
            own_pieces[static_cast<std::size_t>(PieceType::bishop)] & alive_mask;
        const std::uint64_t own_rooks =
            own_pieces[static_cast<std::size_t>(PieceType::rook)] & alive_mask;
        const std::uint64_t own_queens =
            own_pieces[static_cast<std::size_t>(PieceType::queen)] & alive_mask;
        std::uint64_t diag_attacks = 0;
        bool diag_computed = false;
        if (own_bishops != 0 && !legality.always_in_check &&
            (bishop_pseudo_attacks(target) & own_bishops) != 0) {
            diag_attacks = bishop_attacks(target, occupied);
            diag_computed = true;
            if (const std::uint64_t bishops = diag_attacks & own_bishops; bishops != 0) {
                if (const int sq = try_exchange_bucket<PieceType::bishop, false>(
                        bishops, side, legality, recapturing_piece, promotion_gain);
                    sq >= 0) {
                    return sq;
                }
            }
        }
        std::uint64_t orth_attacks = 0;
        bool orth_computed = false;
        if (own_rooks != 0 && !legality.always_in_check &&
            (rook_pseudo_attacks(target) & own_rooks) != 0) {
            orth_attacks = rook_attacks(target, occupied);
            orth_computed = true;
            if (const std::uint64_t rooks = orth_attacks & own_rooks; rooks != 0) {
                if (const int sq = try_exchange_bucket<PieceType::rook, false>(
                        rooks, side, legality, recapturing_piece, promotion_gain);
                    sq >= 0) {
                    return sq;
                }
            }
        }
        if (own_queens != 0 && !legality.always_in_check) {
            if (!diag_computed && (bishop_pseudo_attacks(target) & own_queens) != 0) {
                diag_attacks = bishop_attacks(target, occupied);
            }
            if (!orth_computed && (rook_pseudo_attacks(target) & own_queens) != 0) {
                orth_attacks = rook_attacks(target, occupied);
            }
            if (const std::uint64_t queens = (diag_attacks | orth_attacks) & own_queens;
                queens != 0) {
                if (const int sq = try_exchange_bucket<PieceType::queen, false>(
                        queens, side, legality, recapturing_piece, promotion_gain);
                    sq >= 0) {
                    return sq;
                }
            }
        }
    }
    if (std::uint64_t kings =
            king_attacks(target) &
            (own_pieces[static_cast<std::size_t>(PieceType::king)] & alive_mask);
        kings != 0) {
        while (kings != 0) {
            const int source = static_cast<int>(std::countr_zero(kings));
            kings &= kings - 1;
            const std::uint64_t occ_after =
                (occupied & ~exchange_square_bit(source)) | target_bit;
            if (!exchange_square_attacked_by_masked(
                    enemy_pieces, occ_after, target, enemy, alive_mask)) {
                recapturing_piece = Piece{PieceType::king, side};
                promotion_gain = 0;
                return source;
            }
        }
    }
    return -1;
}

inline int static_exchange_gain_from_features(const ExchangeContext& context,
                                              const MoveMetadata& initial) noexcept {
    const Move move = initial.move;
    if (context.piece_bitboards == nullptr || move.is_no_move() ||
        move.from().index() == Square::kInvalid ||
        move.to().index() == Square::kInvalid ||
        (!initial.is_capture() && initial.captured_piece == PieceType::none)) {
        return 0;
    }

    const auto& piece_bitboards = *context.piece_bitboards;
    std::uint64_t occupied = context.occupied;
    std::array<int, 2> king_squares = context.king_squares;
    const int source = move.from().index();
    const int target = move.to().index();
    if (!exchange_square_valid(source) || !exchange_square_valid(target)) {
        return 0;
    }

    const Color moving_color = context.side_to_move;
    const std::size_t moving_color_index = exchange_color_index(moving_color);
    const std::size_t moving_type_index = static_cast<std::size_t>(initial.moving_piece);
    const std::uint64_t source_bit = exchange_square_bit(source);
    if (moving_type_index == 0 ||
        (piece_bitboards[moving_color_index][moving_type_index] & source_bit) == 0 ||
        king_squares[0] < 0 || king_squares[1] < 0) {
        return 0;
    }

    int captured_square = target;
    if (initial.kind == MoveKind::en_passant) {
        captured_square += moving_color == Color::white ? -8 : 8;
    }
    if (!exchange_square_valid(captured_square)) {
        return 0;
    }

    constexpr std::size_t kMaximumExchangeDepth = 32;
    // Deliberately not zero-initialized: every read below touches only entries
    // 0..depth, and each entry is written before its first read (gains[0]
    // just below, gains[depth] right after ++depth), so clearing 32 slots per
    // capture was dead work.
    std::array<int, kMaximumExchangeDepth> gains;
    const std::uint64_t target_bit = exchange_square_bit(target);
    const std::uint64_t captured_bit = exchange_square_bit(captured_square);
    const std::size_t opp_color_index = 1U - moving_color_index;
    PieceType captured_type = PieceType::none;
    const std::size_t hint_captured_index = static_cast<std::size_t>(initial.captured_piece);
    if (hint_captured_index != 0 &&
        (piece_bitboards[opp_color_index][hint_captured_index] & captured_bit) != 0) {
        captured_type = initial.captured_piece;
        occupied &= ~captured_bit;
    } else {
        for (std::size_t c = 0; c < 2 && captured_type == PieceType::none; ++c) {
            for (std::size_t t = 1; t <= 6; ++t) {
                if ((piece_bitboards[c][t] & captured_bit) != 0) {
                    captured_type = static_cast<PieceType>(t);
                    occupied &= ~captured_bit;
                    break;
                }
            }
        }
    }
    gains[0] = exchange_piece_value(captured_type) + promotion_exchange_gain(move.promotion());

    PieceType placed_type = initial.moving_piece;
    if (move.promotion() != Promotion::none) {
        placed_type = promotion_piece_type(move.promotion());
    }
    occupied = (occupied & ~source_bit) | target_bit;
    if (initial.moving_piece == PieceType::king) {
        king_squares[moving_color_index] = target;
    }

    Color side = opposite(moving_color);
    PieceType target_type = placed_type;
    std::size_t depth = 0;
    for (;;) {
        Piece recapturing_piece{};
        int recapture_promotion_gain = 0;
        const int attacker_square = find_least_valuable_legal_attacker(
            piece_bitboards, occupied, king_squares, target, side,
            recapturing_piece, recapture_promotion_gain);

        if (attacker_square < 0 || depth + 1 >= kMaximumExchangeDepth) {
            break;
        }

        ++depth;
        gains[depth] = exchange_piece_value(target_type) - gains[depth - 1] +
            recapture_promotion_gain;

        const std::size_t cur_index = exchange_color_index(side);
        const PieceType departing_type =
            recapture_promotion_gain != 0 ? PieceType::pawn : recapturing_piece.type;
        const std::uint64_t attacker_bit = exchange_square_bit(attacker_square);
        occupied &= ~attacker_bit;
        if (departing_type == PieceType::king) {
            king_squares[cur_index] = target;
        }
        target_type = recapturing_piece.type;
        side = opposite(side);
    }

    while (depth > 0) {
        gains[depth - 1] = -std::max(-gains[depth - 1], gains[depth]);
        --depth;
    }
    return gains[0];
}

// Fast pin-free thresholded SEE for quiet non-castling moves (`SEE(move) >= threshold`
// with `threshold <= 0`). Operates directly on the native piece bitboards with
// zero legal-pin scans, zero king-square searches, and early exits on material
// bounds, enemy pawn attacks, and unattacked destination squares.
[[nodiscard]] inline bool quiet_see_ge(
    const std::array<std::array<std::uint64_t, 7>, 2>& piece_bitboards,
    const std::uint64_t color_occ0,
    const std::uint64_t color_occ1,
    const Color moving_color,
    const MoveMetadata& metadata,
    const int threshold) noexcept {
    if (metadata.moving_piece == PieceType::none ||
        metadata.moving_piece == PieceType::king ||
        metadata.kind == MoveKind::castling) {
        return true;
    }
    int swap = -threshold;
    if (swap < 0) {
        return true;
    }
    swap = exchange_piece_value(metadata.moving_piece) - swap;
    if (swap <= 0) {
        return true;
    }
    const int from = metadata.move.from().index();
    const int to = metadata.move.to().index();
    if (from >= Square::kInvalid || to >= Square::kInvalid) {
        return true;
    }

    const std::size_t own_idx = exchange_color_index(moving_color);
    const std::size_t opp_idx = 1U - own_idx;
    const auto& opp = piece_bitboards[opp_idx];
    const std::uint64_t opp_pawns_hit =
        pawn_attackers_of(to, opp_idx == 0U) & opp[static_cast<std::size_t>(PieceType::pawn)];
    if (opp_pawns_hit != 0ULL && exchange_piece_value(PieceType::pawn) < swap) {
        return false;
    }

    const std::uint64_t opp_queens = opp[static_cast<std::size_t>(PieceType::queen)];
    const std::uint64_t opp_diag =
        opp[static_cast<std::size_t>(PieceType::bishop)] | opp_queens;
    const std::uint64_t opp_orth =
        opp[static_cast<std::size_t>(PieceType::rook)] | opp_queens;
    const std::uint64_t opp_non_sliders =
        opp_pawns_hit |
        (knight_attacks(to) & opp[static_cast<std::size_t>(PieceType::knight)]) |
        (king_attacks(to) & opp[static_cast<std::size_t>(PieceType::king)]);
    const bool opp_may_diag = (bishop_pseudo_attacks(to) & opp_diag) != 0ULL;
    const bool opp_may_orth = (rook_pseudo_attacks(to) & opp_orth) != 0ULL;
    if (opp_non_sliders == 0ULL && !opp_may_diag && !opp_may_orth) {
        return true;
    }

    const std::array<std::uint64_t, 2> color_occ{color_occ0, color_occ1};
    std::uint64_t occ = (color_occ0 | color_occ1) ^ (std::uint64_t{1} << from);

    const std::uint64_t diag_sliders =
        opp_diag |
        piece_bitboards[own_idx][static_cast<std::size_t>(PieceType::bishop)] |
        piece_bitboards[own_idx][static_cast<std::size_t>(PieceType::queen)];
    const std::uint64_t orth_sliders =
        opp_orth |
        piece_bitboards[own_idx][static_cast<std::size_t>(PieceType::rook)] |
        piece_bitboards[own_idx][static_cast<std::size_t>(PieceType::queen)];

    const std::uint64_t diag_hits =
        (bishop_pseudo_attacks(to) & diag_sliders) != 0ULL ?
            (bishop_attacks(to, occ) & diag_sliders) : 0ULL;
    const std::uint64_t orth_hits =
        (rook_pseudo_attacks(to) & orth_sliders) != 0ULL ?
            (rook_attacks(to, occ) & orth_sliders) : 0ULL;

    if (((opp_non_sliders | diag_hits | orth_hits) & color_occ[opp_idx] & occ) == 0ULL) {
        return true;
    }

    const auto& own = piece_bitboards[own_idx];
    std::uint64_t attackers =
        opp_non_sliders |
        (pawn_attackers_of(to, own_idx == 0U) & own[static_cast<std::size_t>(PieceType::pawn)]) |
        (knight_attacks(to) & own[static_cast<std::size_t>(PieceType::knight)]) |
        (king_attacks(to) & own[static_cast<std::size_t>(PieceType::king)]) |
        diag_hits | orth_hits;
    attackers &= occ;

    int res = 1;
    std::size_t stm = opp_idx;
    while (true) {
        const std::uint64_t stm_attackers = attackers & color_occ[stm];
        if (stm_attackers == 0ULL) {
            break;
        }
        res ^= 1;
        std::uint64_t bb = 0ULL;
        const auto& stm_pieces = piece_bitboards[stm];
        if ((bb = stm_attackers & stm_pieces[static_cast<std::size_t>(PieceType::pawn)]) != 0ULL) {
            if ((swap = exchange_piece_value(PieceType::pawn) - swap) < res) {
                break;
            }
            occ ^= bb & (~bb + 1ULL);
            if ((bishop_pseudo_attacks(to) & diag_sliders & occ) != 0ULL) {
                attackers |= bishop_attacks(to, occ) & diag_sliders;
            }
        } else if ((bb = stm_attackers & stm_pieces[static_cast<std::size_t>(PieceType::knight)]) != 0ULL) {
            if ((swap = exchange_piece_value(PieceType::knight) - swap) < res) {
                break;
            }
            occ ^= bb & (~bb + 1ULL);
        } else if ((bb = stm_attackers & stm_pieces[static_cast<std::size_t>(PieceType::bishop)]) != 0ULL) {
            if ((swap = exchange_piece_value(PieceType::bishop) - swap) < res) {
                break;
            }
            occ ^= bb & (~bb + 1ULL);
            if ((bishop_pseudo_attacks(to) & diag_sliders & occ) != 0ULL) {
                attackers |= bishop_attacks(to, occ) & diag_sliders;
            }
        } else if ((bb = stm_attackers & stm_pieces[static_cast<std::size_t>(PieceType::rook)]) != 0ULL) {
            if ((swap = exchange_piece_value(PieceType::rook) - swap) < res) {
                break;
            }
            occ ^= bb & (~bb + 1ULL);
            if ((rook_pseudo_attacks(to) & orth_sliders & occ) != 0ULL) {
                attackers |= rook_attacks(to, occ) & orth_sliders;
            }
        } else if ((bb = stm_attackers & stm_pieces[static_cast<std::size_t>(PieceType::queen)]) != 0ULL) {
            if ((swap = exchange_piece_value(PieceType::queen) - swap) < res) {
                break;
            }
            occ ^= bb & (~bb + 1ULL);
            if ((bishop_pseudo_attacks(to) & diag_sliders & occ) != 0ULL) {
                attackers |= bishop_attacks(to, occ) & diag_sliders;
            }
            if ((rook_pseudo_attacks(to) & orth_sliders & occ) != 0ULL) {
                attackers |= rook_attacks(to, occ) & orth_sliders;
            }
        } else {
            return (attackers & ~color_occ[stm]) != 0ULL ? (res ^ 1) != 0 : res != 0;
        }
        attackers &= occ;
        stm ^= 1U;
    }
    return res != 0;
}

// Evaluates one move against an already-built position baseline.  Callers that
// evaluate several moves of the same position (GameState::finalize_metadata,
// SearchMoveOrdering::order, SearchMovePicker) build the context once instead
// of rebuilding the mailbox and piece masks per capture; the score itself is
// identical to static_exchange_gain(GameState, MoveMetadata).
[[nodiscard]] inline int static_exchange_gain(const ExchangeContext& context,
                                              const MoveMetadata& initial) noexcept {
    return static_exchange_gain_from_features(context, initial);
}

// Fast zero-magic check probe using an already-built ExchangeContext and legal
// MoveMetadata.  Handles every single-enemy-king non-castling move (captures,
// promotions, en passant, quiets) without rebuilding NativeCheckProbe or
// calling Position::move_facts; returns false only for castling or synthetic
// multi-king positions so callers can fall back to GameState::move_gives_check.
[[nodiscard]] inline bool try_exchange_move_gives_check(
    const ExchangeContext& context, const MoveMetadata& initial,
    bool& gives_check_out) noexcept {
    if (context.piece_bitboards == nullptr || initial.kind == MoveKind::castling) {
        return false;
    }
    const Move move = initial.move;
    const int source = move.from().index();
    const int target = move.to().index();
    if (move.is_no_move() || !exchange_square_valid(source) ||
        !exchange_square_valid(target)) {
        gives_check_out = false;
        return true;
    }

    const auto& piece_bitboards = *context.piece_bitboards;
    const std::size_t side_index = exchange_color_index(context.side_to_move);
    const std::size_t opp_index = 1U - side_index;
    const std::uint64_t enemy_king =
        piece_bitboards[opp_index][static_cast<std::size_t>(PieceType::king)];
    if (enemy_king == 0) {
        gives_check_out = false;
        return true;
    }
    if ((enemy_king & (enemy_king - 1U)) != 0U) {
        return false;
    }

    const int king_sq = context.king_squares[opp_index];
    if (!exchange_square_valid(king_sq)) {
        return false;
    }

    const std::uint64_t source_bit = exchange_square_bit(source);
    const std::uint64_t target_bit = exchange_square_bit(target);
    std::uint64_t ep_victim_bit = 0;
    if (initial.kind == MoveKind::en_passant) {
        const int captured_sq = target + (context.side_to_move == Color::white ? -8 : 8);
        if (exchange_square_valid(captured_sq)) {
            ep_victim_bit = exchange_square_bit(captured_sq);
        }
    }
    const std::uint64_t occ_after =
        (context.occupied & ~source_bit & ~ep_victim_bit) | target_bit;

    const PieceType moved_type = move.promotion() == Promotion::none
        ? initial.moving_piece
        : promotion_piece_type(move.promotion());

    bool direct_check = false;
    switch (moved_type) {
    case PieceType::pawn:
        direct_check =
            (target_bit & pawn_attackers_of(king_sq, context.side_to_move == Color::white)) != 0;
        break;
    case PieceType::knight:
        direct_check = (target_bit & knight_attacks(king_sq)) != 0;
        break;
    case PieceType::king:
        direct_check = (target_bit & king_attacks(king_sq)) != 0;
        break;
    case PieceType::bishop:
        if ((bishop_pseudo_attacks(king_sq) & target_bit) != 0) {
            direct_check = (between_mask(king_sq, target) & occ_after) == 0;
        }
        break;
    case PieceType::rook:
        if ((rook_pseudo_attacks(king_sq) & target_bit) != 0) {
            direct_check = (between_mask(king_sq, target) & occ_after) == 0;
        }
        break;
    case PieceType::queen:
        if (((bishop_pseudo_attacks(king_sq) | rook_pseudo_attacks(king_sq)) & target_bit) != 0) {
            direct_check = (between_mask(king_sq, target) & occ_after) == 0;
        }
        break;
    case PieceType::none:
        break;
    }
    if (direct_check) {
        gives_check_out = true;
        return true;
    }

    const std::uint64_t rook_pseudo = rook_pseudo_attacks(king_sq);
    const std::uint64_t bishop_pseudo = bishop_pseudo_attacks(king_sq);
    const std::uint64_t vacated = source_bit | ep_victim_bit;
    if ((vacated & (rook_pseudo | bishop_pseudo)) != 0) {
        const auto& own_pieces = piece_bitboards[side_index];
        const std::uint64_t queens = own_pieces[static_cast<std::size_t>(PieceType::queen)];
        const std::uint64_t rq =
            (own_pieces[static_cast<std::size_t>(PieceType::rook)] | queens) & ~source_bit;
        const std::uint64_t bq =
            (own_pieces[static_cast<std::size_t>(PieceType::bishop)] | queens) & ~source_bit;
        std::uint64_t snipers =
            (rq != 0 ? (rook_pseudo & rq) : 0ULL) |
            (bq != 0 ? (bishop_pseudo & bq) : 0ULL);
        while (snipers != 0) {
            const int sniper = static_cast<int>(std::countr_zero(snipers));
            snipers &= snipers - 1;
            if ((between_mask(king_sq, sniper) & occ_after) == 0) {
                gives_check_out = true;
                return true;
            }
        }
    }

    gives_check_out = false;
    return true;
}

} // namespace koi::detail
