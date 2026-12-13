#include "koi/classical_evaluator.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

#include "koi/detail/attack_tables.hpp"
#include "koi/detail/classical_eval_tables.hpp"
#include "koi/detail/env_var.hpp"
#include "koi/detail/search_constants.hpp"

namespace koi {
namespace {

using namespace detail::hce;

// Internal development/tuning seam: term-group scales in percent.  The
// production defaults are 100 and are used unless KOI_HCE_* is set, so normal
// engine behavior is unaffected; tuners can screen variants by launching the
// same binary with different environments.
struct HceTuning {
    int passed = 100;
    int mobility = 100;
    int king_safety = 100;
    int pawn_structure = 100;
    int tempo = 100;
    int evaluation = 100;
    int threats = 100;
    int piece_terms = 100;
    int eg_component = 100;
    int passed_rank = 100;
    int mobility_knight = 100;
    int mobility_bishop = 100;
    int mobility_rook = 100;
    int mobility_queen = 100;
};

[[nodiscard]] int tuning_percent(const char* name, int fallback) noexcept {
    const std::optional<std::string> value = detail::read_env_var(name);
    if (!value.has_value()) {
        return fallback;
    }
    const std::string_view text{*value};
    int parsed = 0;
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), parsed);
    if (ec != std::errc{} || end != text.data() + text.size() || parsed < 0 || parsed > 400) {
        return fallback;
    }
    return parsed;
}

[[nodiscard]] const HceTuning& hce_tuning() noexcept {
    static const HceTuning tuning{
        tuning_percent("KOI_HCE_PASSED_SCALE", 100),
        tuning_percent("KOI_HCE_MOBILITY_SCALE", 100),
        tuning_percent("KOI_HCE_KING_SAFETY_SCALE", 100),
        tuning_percent("KOI_HCE_PAWN_SCALE", 100),
        tuning_percent("KOI_HCE_TEMPO_SCALE", 100),
        tuning_percent("KOI_HCE_EVAL_SCALE", 100),
        tuning_percent("KOI_HCE_THREAT_SCALE", 100),
        tuning_percent("KOI_HCE_PIECE_TERM_SCALE", 100),
        tuning_percent("KOI_HCE_EG_SCALE", 100),
        tuning_percent("KOI_HCE_PASSED_RANK_SCALE", 100),
        tuning_percent("KOI_HCE_MOB_N", 100),
        tuning_percent("KOI_HCE_MOB_B", 100),
        tuning_percent("KOI_HCE_MOB_R", 100),
        tuning_percent("KOI_HCE_MOB_Q", 100)};
    return tuning;
}

struct EvalBoard {
    std::array<std::uint64_t, 2> colors{};
    std::array<std::array<std::uint64_t, 7>, 2> pieces{};
    std::uint64_t occupied = 0;
    std::array<int, 2> kings{-1, -1};
    std::array<std::uint64_t, 2> pawn_attacks{};
    std::array<std::array<Score, 4>, 2> mobility_scores{};
    std::uint8_t phase = 0;
    Color side_to_move = Color::white;
    std::array<std::uint8_t, 2> development{};
    std::array<std::uint8_t, 2> center_control{};
    std::array<std::uint64_t, 2> king_ring{};
    std::array<std::uint64_t, 2> attacked_squares{};
    std::array<std::uint64_t, 2> attacked_by2{};
    std::array<std::array<std::uint64_t, 7>, 2> attacks_by{};
    std::array<std::array<std::uint8_t, 4>, 2> king_ring_attackers{};
};

void populate_color_occupancy_and_king_rings(
    EvalBoard& eval, std::array<std::uint64_t, 2>& ext_ring) noexcept {
    for (std::size_t color = 0; color < 2; ++color) {
        std::uint64_t occ_color = 0;
        for (std::size_t pt = 1; pt <= 6; ++pt) {
            occ_color |= eval.pieces[color][pt];
        }
        eval.colors[color] = occ_color;
        const std::uint64_t king_bb = eval.pieces[color][type_index(PieceType::king)];
        eval.kings[color] = king_bb != 0 ? std::countr_zero(king_bb) : -1;
        if (eval.kings[color] >= 0) {
            const std::uint64_t kr =
                detail::king_attacks(eval.kings[color]) | bit_of(eval.kings[color]);
            eval.king_ring[color] = kr;
            ext_ring[color] = kr | (color == kWhite ? (kr << 8) : (kr >> 8));
        }
    }
}

[[nodiscard]] constexpr std::uint8_t compute_board_phase(const EvalBoard& eval) noexcept {
    const int phase =
        std::popcount(eval.pieces[kWhite][type_index(PieceType::knight)] |
                      eval.pieces[kBlack][type_index(PieceType::knight)] |
                      eval.pieces[kWhite][type_index(PieceType::bishop)] |
                      eval.pieces[kBlack][type_index(PieceType::bishop)]) +
        2 * std::popcount(eval.pieces[kWhite][type_index(PieceType::rook)] |
                          eval.pieces[kBlack][type_index(PieceType::rook)]) +
        4 * std::popcount(eval.pieces[kWhite][type_index(PieceType::queen)] |
                          eval.pieces[kBlack][type_index(PieceType::queen)]);
    return static_cast<std::uint8_t>(std::min(phase, kPhaseMaximum));
}

constexpr void populate_minor_development(EvalBoard& eval) noexcept {
    constexpr std::array<std::uint64_t, 2> kHomeMinors{
        0x0000000000000066ULL,   // b1/c1/f1/g1
        0x6600000000000000ULL};  // b8/c8/f8/g8
    for (std::size_t color = 0; color < 2; ++color) {
        const std::uint64_t minors =
            eval.pieces[color][type_index(PieceType::knight)] |
            eval.pieces[color][type_index(PieceType::bishop)];
        eval.development[color] = static_cast<std::uint8_t>(
            std::popcount(minors & ~kHomeMinors[color]));
    }
}

constexpr void populate_pawn_attacks(EvalBoard& eval) noexcept {
    constexpr std::uint64_t kNotFileA = 0xFEFEFEFEFEFEFEFEULL;
    constexpr std::uint64_t kNotFileH = 0x7F7F7F7F7F7F7F7FULL;
    const std::uint64_t white_pawns = eval.pieces[kWhite][type_index(PieceType::pawn)];
    const std::uint64_t black_pawns = eval.pieces[kBlack][type_index(PieceType::pawn)];
    eval.pawn_attacks[kWhite] =
        ((white_pawns & kNotFileA) << 7) | ((white_pawns & kNotFileH) << 9);
    eval.pawn_attacks[kBlack] =
        ((black_pawns & kNotFileA) >> 9) | ((black_pawns & kNotFileH) >> 7);
}

void populate_side_attacks_and_mobility(
    EvalBoard& eval, const std::size_t color,
    const std::array<std::uint64_t, 2>& ext_ring) noexcept {
    constexpr std::uint64_t kNotFileA = 0xFEFEFEFEFEFEFEFEULL;
    constexpr std::uint64_t kNotFileH = 0x7F7F7F7F7F7F7F7FULL;
    const bool white = color == kWhite;
    const std::size_t enemy = 1 - color;
    const std::uint64_t own_pawns = eval.pieces[color][type_index(PieceType::pawn)];
    const std::uint64_t low_ranks = white ? 0x0000000000FFFF00ULL : 0x00FFFF0000000000ULL;
    const std::uint64_t blocked_pawns =
        white ? (own_pawns & (eval.occupied >> 8)) : (own_pawns & (eval.occupied << 8));
    const std::uint64_t excluded_pawns = own_pawns & (low_ranks | blocked_pawns);
    const std::uint64_t mob_area = ~(
        eval.pieces[color][type_index(PieceType::king)] |
        eval.pieces[color][type_index(PieceType::queen)] |
        excluded_pawns |
        eval.pawn_attacks[enemy]);

    const std::uint64_t double_pawn_att = white
        ? (((own_pawns & kNotFileA) << 7) & ((own_pawns & kNotFileH) << 9))
        : (((own_pawns & kNotFileA) >> 9) & ((own_pawns & kNotFileH) >> 7));
    std::uint64_t attacks = eval.pawn_attacks[color];
    std::uint64_t by2 = double_pawn_att;
    eval.attacks_by[color][type_index(PieceType::pawn)] = eval.pawn_attacks[color];

    const auto scan_piece_group = [&](const PieceType piece_type,
                                      const std::size_t slot,
                                      const int max_mobility,
                                      const auto& mobility_table,
                                      const auto& attack_fn,
                                      const auto& mobility_fn) noexcept {
        for (std::uint64_t bb = eval.pieces[color][type_index(piece_type)]; bb != 0;) {
            const int sq = std::countr_zero(bb);
            bb &= bb - 1;
            const std::uint64_t piece_attacks = attack_fn(sq);
            by2 |= attacks & piece_attacks;
            attacks |= piece_attacks;
            eval.attacks_by[color][type_index(piece_type)] |= piece_attacks;
            if ((piece_attacks & ext_ring[enemy]) != 0) {
                ++eval.king_ring_attackers[enemy][slot];
            }
            const int mob = std::min(max_mobility, std::popcount(mobility_fn(sq, piece_attacks) & mob_area));
            eval.mobility_scores[color][slot] += mobility_table[static_cast<std::size_t>(mob)];
        }
    };

    scan_piece_group(
        PieceType::knight, 0, 8, kKnightMobility,
        [](const int sq) noexcept { return detail::knight_attacks(sq); },
        [](int, const std::uint64_t pa) noexcept { return pa; });

    const std::uint64_t bishop_xray_occ =
        eval.occupied ^ eval.pieces[color][type_index(PieceType::queen)];
    scan_piece_group(
        PieceType::bishop, 1, 13, kBishopMobility,
        [&](const int sq) noexcept { return detail::bishop_attacks(sq, eval.occupied); },
        [&](const int sq, std::uint64_t) noexcept {
            return detail::bishop_attacks(sq, bishop_xray_occ);
        });

    const std::uint64_t rook_xray_occ =
        bishop_xray_occ ^ eval.pieces[color][type_index(PieceType::rook)];
    scan_piece_group(
        PieceType::rook, 2, 14, kRookMobility,
        [&](const int sq) noexcept { return detail::rook_attacks(sq, eval.occupied); },
        [&](const int sq, std::uint64_t) noexcept {
            return detail::rook_attacks(sq, rook_xray_occ);
        });

    scan_piece_group(
        PieceType::queen, 3, 27, kQueenMobility,
        [&](const int sq) noexcept { return detail::queen_attacks(sq, eval.occupied); },
        [](int, const std::uint64_t pa) noexcept { return pa; });

    if (eval.kings[color] >= 0) {
        const std::uint64_t ka = detail::king_attacks(eval.kings[color]);
        by2 |= attacks & ka;
        attacks |= ka;
        eval.attacks_by[color][type_index(PieceType::king)] = ka;
    }
    eval.attacked_squares[color] = attacks;
    eval.attacked_by2[color] = by2;
    eval.center_control[color] =
        static_cast<std::uint8_t>(std::popcount(attacks & kCenterMask));
}

[[nodiscard]] EvalBoard make_eval_board(const GameState& state) noexcept {
    EvalBoard eval;
    const ExchangeSnapshot snap = state.exchange_snapshot();
    eval.pieces = *snap.piece_bitboards;
    eval.occupied = snap.occupied;
    eval.side_to_move = snap.side_to_move;

    std::array<std::uint64_t, 2> ext_ring{};
    populate_color_occupancy_and_king_rings(eval, ext_ring);
    eval.phase = compute_board_phase(eval);
    populate_minor_development(eval);
    populate_pawn_attacks(eval);
    for (std::size_t color = 0; color < 2; ++color) {
        populate_side_attacks_and_mobility(eval, color, ext_ring);
    }
    return eval;
}

[[nodiscard]] Score passed_pawn_bonus(
    const EvalBoard& eval, const std::size_t color, const std::size_t enemy,
    const int square, const int file, const int own_rank,
    const std::uint64_t fwd, const std::uint64_t ahead_bit,
    const std::uint64_t passed_bb, const bool enemy_no_pieces,
    const HceTuning& tuning) noexcept {
    static constexpr std::array<int, 8> kPassedRankFactor{{0, 0, 0, 1, 3, 6, 10, 0}};
    const bool white = color == kWhite;
    const int rank_factor = kPassedRankFactor[static_cast<std::size_t>(own_rank)];
    Score bonus = percent_of(
        kPassedPawnRankBonus[static_cast<std::size_t>(own_rank)],
        tuning.passed_rank);
    if (eval.kings[color] >= 0 && eval.kings[enemy] >= 0) {
        const int own_king_distance = square_distance(eval.kings[color], square);
        const int enemy_king_distance = square_distance(eval.kings[enemy], square);
        bonus += scaled(kPassedOwnKingDist, own_king_distance, own_king_distance);
        bonus += scaled(kPassedEnemyKingDist, enemy_king_distance, enemy_king_distance);
        if (rank_factor > 0) {
            const int own_rank_dist = rank_factor * own_king_distance;
            const int enemy_rank_dist = rank_factor * enemy_king_distance;
            bonus += scaled(kPassedOwnKingRankDist, own_rank_dist, own_rank_dist);
            bonus += scaled(kPassedEnemyKingRankDist, enemy_rank_dist, enemy_rank_dist);
        }
    }
    if ((eval.occupied & ahead_bit) != 0) {
        bonus += kPassedBlockedBonus;
    } else {
        bonus += (eval.attacked_squares[enemy] & ahead_bit) != 0
            ? kPassedUnsafeAdvanceBonus
            : kPassedSafeAdvanceBonus;
        if ((eval.occupied & fwd) == 0 && (eval.attacked_squares[enemy] & fwd) == 0) {
            bonus += kPassedFreeSafePathBonus;
        }
    }
    if ((passed_bb & kConnectedPawnMask[color][static_cast<std::size_t>(square)]) != 0) {
        bonus += kConnectedPasserBonus;
    }
    const std::uint64_t behind_file =
        kForwardFileMask[enemy][static_cast<std::size_t>(square)];
    if ((eval.pieces[color][type_index(PieceType::rook)] & behind_file) != 0) {
        bonus += kRookBehindOwnPasser;
    }
    if ((eval.pieces[enemy][type_index(PieceType::rook)] & behind_file) != 0) {
        bonus += kRookBehindEnemyPasser;
    }
    if (enemy_no_pieces && (eval.colors[color] & fwd) == 0 && eval.kings[enemy] >= 0) {
        const int promo_square = (white ? 56 : 0) + file;
        const int steps = 7 - own_rank - (own_rank == 1 ? 1 : 0);
        const int tempo_adj =
            eval.side_to_move == (white ? Color::white : Color::black) ? 0 : 1;
        if (steps + tempo_adj < square_distance(eval.kings[enemy], promo_square)) {
            bonus += kUnstoppablePasserBonus;
        }
    }
    return percent_of(bonus, tuning.passed);
}

[[nodiscard]] Score pawn_structure(const EvalBoard& eval, const std::size_t color,
                                   const HceTuning& tuning) noexcept {
    Score score{};
    const std::size_t enemy = 1 - color;
    const std::uint64_t own_pawns = eval.pieces[color][type_index(PieceType::pawn)];
    const std::uint64_t enemy_pawns = eval.pieces[enemy][type_index(PieceType::pawn)];
    const std::uint64_t own_pawn_att = eval.pawn_attacks[color];
    const std::uint64_t enemy_pawn_att = eval.pawn_attacks[enemy];
    const bool white = color == kWhite;

    std::array<int, 8> own_file_count{};
    std::uint64_t passed_bb = 0;
    for (std::uint64_t pawns = own_pawns; pawns != 0;) {
        const int square = std::countr_zero(pawns);
        pawns &= pawns - 1;
        ++own_file_count[static_cast<std::size_t>(file_of(square))];
        if ((enemy_pawns & kPassedPawnMask[color][static_cast<std::size_t>(square)]) == 0) {
            passed_bb |= bit_of(square);
        }
    }

    for (int file = 0; file < 8; ++file) {
        if (own_file_count[static_cast<std::size_t>(file)] > 1) {
            const int extra = own_file_count[static_cast<std::size_t>(file)] - 1;
            score += scaled(kDoubledPawnPenalty, extra, extra);
        }
    }

    const bool enemy_no_pieces =
        (eval.colors[enemy] & ~(eval.pieces[enemy][type_index(PieceType::king)] | enemy_pawns)) ==
        0;

    for (std::uint64_t pawns = own_pawns; pawns != 0;) {
        const int square = std::countr_zero(pawns);
        pawns &= pawns - 1;
        const int file = file_of(square);
        const int rank = rank_of(square);
        const int own_rank = std::clamp(white ? rank : 7 - rank, 1, 6);
        const std::uint64_t square_bit = bit_of(square);
        const std::uint64_t fwd = kForwardFileMask[color][static_cast<std::size_t>(square)];
        const bool opposed = (enemy_pawns & fwd) != 0;
        const bool isolated =
            (own_pawns & kAdjacentFileMask[static_cast<std::size_t>(file)]) == 0;
        const bool phalanx = (own_pawns & kPhalanxMask[static_cast<std::size_t>(square)]) != 0;
        const bool supported = (own_pawn_att & square_bit) != 0;
        const bool passed = (passed_bb & square_bit) != 0;
        const int ahead_square = white ? (square + 8) : (square - 8);
        const std::uint64_t ahead_bit = bit_of(ahead_square);

        if (isolated) {
            score += opposed ? kIsolatedClosedPenalty : kIsolatedOpenPenalty;
        } else if (!passed &&
                   (own_pawns & kBehindAdjacentMask[color][static_cast<std::size_t>(square)]) ==
                       0 &&
                   (((enemy_pawns | enemy_pawn_att) & ahead_bit) != 0)) {
            score += opposed ? kBackwardClosedPenalty : kBackwardOpenPenalty;
        }
        if (phalanx) {
            score += kPhalanxPawnRankBonus[static_cast<std::size_t>(own_rank - 1)];
        }
        if (supported) {
            score += kSupportedPawnRankBonus[static_cast<std::size_t>(own_rank - 1)];
        }

        if (passed) {
            score += passed_pawn_bonus(
                eval, color, enemy, square, file, own_rank, fwd, ahead_bit,
                passed_bb, enemy_no_pieces, tuning);
        } else if (!opposed) {
            if (phalanx || supported ||
                std::popcount(own_pawns &
                              kBehindAdjacentMask[color][static_cast<std::size_t>(square)]) >=
                    std::popcount(enemy_pawns &
                                  kPassedPawnMask[color][static_cast<std::size_t>(square)])) {
                score += kCandidatePasserRankBonus[static_cast<std::size_t>(own_rank - 1)];
            }
        }
    }
    return score;
}

[[nodiscard]] Score king_safety(const EvalBoard& eval, const std::size_t color) noexcept {
    const int king = eval.kings[color];
    if (king < 0) {
        return {};
    }
    Score score{};
    const int king_file = file_of(king);
    const int king_rank = rank_of(king);
    const bool white = color == kWhite;
    const std::size_t enemy = 1 - color;
    const std::uint64_t own_pawns = eval.pieces[color][type_index(PieceType::pawn)];
    const std::uint64_t enemy_pawns = eval.pieces[enemy][type_index(PieceType::pawn)];

    const bool enemy_has_pieces =
        (eval.pieces[enemy][type_index(PieceType::knight)] |
         eval.pieces[enemy][type_index(PieceType::bishop)] |
         eval.pieces[enemy][type_index(PieceType::rook)] |
         eval.pieces[enemy][type_index(PieceType::queen)]) != 0;
    if (enemy_has_pieces) {
        const std::uint64_t def_non_king =
            eval.attacks_by[color][type_index(PieceType::pawn)] |
            eval.attacks_by[color][type_index(PieceType::knight)] |
            eval.attacks_by[color][type_index(PieceType::bishop)] |
            eval.attacks_by[color][type_index(PieceType::rook)] |
            eval.attacks_by[color][type_index(PieceType::queen)];
        const std::uint64_t weak =
            eval.king_ring[color] & eval.attacked_squares[enemy] & ~def_non_king;
        const std::uint64_t king_only_def =
            eval.attacks_by[color][type_index(PieceType::king)] & ~def_non_king;
        const std::uint64_t safe_sq = ~eval.colors[enemy] &
            (~eval.attacked_squares[color] | (king_only_def & eval.attacked_by2[enemy]));
        const std::uint64_t b_chk = detail::bishop_attacks(king, eval.occupied);
        const std::uint64_t r_chk = detail::rook_attacks(king, eval.occupied);
        const std::uint64_t n_chk = detail::knight_attacks(king);
        const std::uint64_t q_chk = b_chk | r_chk;

        int danger = kKingDangerBase;
        for (std::size_t idx = 0; idx < 4; ++idx) {
            danger += kKingDangerRingWeight[idx] * eval.king_ring_attackers[color][idx];
        }
        danger += kKingDangerSafeCheckWeight[0] *
            std::popcount(n_chk & eval.attacks_by[enemy][type_index(PieceType::knight)] & safe_sq);
        danger += kKingDangerSafeCheckWeight[1] *
            std::popcount(b_chk & eval.attacks_by[enemy][type_index(PieceType::bishop)] & safe_sq);
        danger += kKingDangerSafeCheckWeight[2] *
            std::popcount(r_chk & eval.attacks_by[enemy][type_index(PieceType::rook)] & safe_sq);
        danger += kKingDangerSafeCheckWeight[3] *
            std::popcount(q_chk & eval.attacks_by[enemy][type_index(PieceType::queen)] & safe_sq);
        danger += kKingDangerWeakRingWeight * std::popcount(weak);
        if (eval.pieces[enemy][type_index(PieceType::queen)] == 0) {
            danger += kKingDangerNoQueenWeight;
        }
        if (danger > 0) {
            score.mg -= (danger * danger) / 1024;
            score.eg -= danger / 16;
        }
    }

    const int king_own_rank = white ? king_rank : 7 - king_rank;
    const int center_file = std::clamp(king_file, 1, 6);
    for (int file = center_file - 1; file <= center_file + 1; ++file) {
        const std::uint64_t file_mask = 0x0101010101010101ULL << static_cast<unsigned>(file);
        const std::uint64_t own_on = own_pawns & file_mask;
        const std::uint64_t enemy_on = enemy_pawns & file_mask;
        if (own_on == 0) {
            score += enemy_on == 0 ? kKingOpenFilePenalty : kKingSemiOpenFilePenalty;
        }

        int best_delta = 99;
        for (std::uint64_t bb = own_on; bb != 0;) {
            const int sq = std::countr_zero(bb);
            bb &= bb - 1;
            const int pr = white ? rank_of(sq) : 7 - rank_of(sq);
            if (pr >= king_own_rank && pr - king_own_rank < best_delta) {
                best_delta = pr - king_own_rank;
            }
        }
        const int own_d = best_delta < 99 ? (std::min(3, best_delta) + 1) : 0;
        const auto& shelter_table =
            file == king_file ? kKingShelterOwnFile : kKingShelterAdjFile;
        score += shelter_table[static_cast<std::size_t>(own_d)];

        int best_er = 99;
        int best_esq = -1;
        for (std::uint64_t bb = enemy_on; bb != 0;) {
            const int sq = std::countr_zero(bb);
            bb &= bb - 1;
            const int pr = white ? rank_of(sq) : 7 - rank_of(sq);
            if (pr > king_own_rank && pr <= 5 && pr < best_er) {
                best_er = pr;
                best_esq = sq;
            }
        }
        if (best_er <= 5) {
            const int front_sq = best_esq + (white ? -8 : 8);
            const bool blocked =
                front_sq >= 0 && front_sq < 64 && ((own_pawns & bit_of(front_sq)) != 0);
            const auto& storm_table = blocked ? kKingStormBlocked : kKingStormUnblocked;
            score += storm_table[static_cast<std::size_t>(best_er - 1)];
        }
    }
    return score;
}

[[nodiscard]] Score threats(const EvalBoard& eval, const std::size_t color) noexcept {
    Score score{};
    const std::size_t enemy = 1 - color;
    const std::uint64_t own_attacks = eval.attacked_squares[color];
    const std::uint64_t enemy_defended = eval.attacked_squares[enemy];

    for (std::size_t pt = type_index(PieceType::knight);
         pt <= type_index(PieceType::queen); ++pt) {
        std::uint64_t attacked = eval.pieces[enemy][pt] & own_attacks;
        while (attacked != 0) {
            const int square = std::countr_zero(attacked);
            attacked &= attacked - 1;
            const std::uint64_t square_bit = bit_of(square);
            if ((enemy_defended & square_bit) == 0) {
                score += kHangingBonus[pt - type_index(PieceType::knight)];
            } else if ((eval.pawn_attacks[color] & square_bit) != 0) {
                score += kPawnAttackDefendedBonus;
            }
        }
    }
    return score;
}

[[nodiscard]] bool is_outpost_square(
    const std::size_t color, const int square, const std::uint64_t enemy_pawns) noexcept {
    constexpr std::array<std::uint64_t, 2> kOutpostRanks{
        0x0000FFFFFF000000ULL,   // ranks 4..6 for White
        0x000000FFFFFF0000ULL};  // ranks 3..5 for Black
    const std::uint64_t square_bit = bit_of(square);
    const std::uint64_t ahead_adj =
        kPassedPawnMask[color][static_cast<std::size_t>(square)] &
        ~kForwardFileMask[color][static_cast<std::size_t>(square)];
    return (kOutpostRanks[color] & square_bit) != 0 && (enemy_pawns & ahead_adj) == 0;
}

[[nodiscard]] Score rook_features(
    const EvalBoard& eval, const std::size_t color, const std::size_t enemy,
    const std::uint64_t own_pawns, const std::uint64_t all_pawns,
    const std::uint64_t own_rooks) noexcept {
    Score score{};
    const bool white = color == kWhite;
    const std::uint64_t enemy_pawns = eval.pieces[enemy][type_index(PieceType::pawn)];
    const std::uint64_t seventh_enemy_mask =
        white ? 0x00FF000000000000ULL : 0x000000000000FF00ULL;
    const bool enemy_king_back_rank = eval.kings[enemy] >= 0 &&
        (white ? rank_of(eval.kings[enemy]) == 7 : rank_of(eval.kings[enemy]) == 0);
    const bool seventh_valid = enemy_king_back_rank || ((enemy_pawns & seventh_enemy_mask) != 0);

    const int k_norm = eval.kings[color] >= 0
        ? (white ? eval.kings[color] : (eval.kings[color] ^ 56))
        : -1;
    const int king_rank_norm = k_norm >= 0 ? rank_of(k_norm) : -1;
    const int king_file_norm = k_norm >= 0 ? file_of(k_norm) : -1;

    for (std::uint64_t bb = own_rooks; bb != 0;) {
        const int square = std::countr_zero(bb);
        bb &= bb - 1;
        const int file = file_of(square);
        const std::uint64_t file_mask = 0x0101010101010101ULL << static_cast<unsigned>(file);
        if ((all_pawns & file_mask) == 0) {
            score += kRookOpenFileBonus;
        } else if ((own_pawns & file_mask) == 0) {
            score += kRookSemiOpenFileBonus;
        }
        if ((eval.pieces[enemy][type_index(PieceType::queen)] & file_mask) != 0) {
            score += kRookOnQueenFileBonus;
        }
        const int own_rank = white ? rank_of(square) : 7 - rank_of(square);
        if (own_rank == 6 && seventh_valid) {
            score += kRookSeventhBonus;
        }
        if ((detail::rook_attacks(square, eval.occupied) & (own_rooks ^ bit_of(square))) != 0) {
            score += kRookConnectedBonus;
        }
        if (king_rank_norm == 0) {
            const int r_norm = white ? square : (square ^ 56);
            const int rr = rank_of(r_norm);
            const int rf = file_of(r_norm);
            if (rr <= 1 &&
                (((king_file_norm == 5 || king_file_norm == 6) && rf >= 6 &&
                  rf > king_file_norm) ||
                 ((king_file_norm >= 1 && king_file_norm <= 3) && rf <= 1 &&
                  rf < king_file_norm))) {
                score += kTrappedRookPenalty;
            }
        }
    }
    return score;
}

[[nodiscard]] Score piece_features(const EvalBoard& eval, const std::size_t color) noexcept {
    constexpr std::uint64_t kDarkSquares = 0xAA55AA55AA55AA55ULL;
    constexpr std::uint64_t kLightSquares = ~kDarkSquares;

    Score score{};
    const bool white = color == kWhite;
    const std::size_t enemy = 1 - color;
    const std::uint64_t own_pawns = eval.pieces[color][type_index(PieceType::pawn)];
    const std::uint64_t enemy_pawns = eval.pieces[enemy][type_index(PieceType::pawn)];
    const std::uint64_t all_pawns = own_pawns | enemy_pawns;
    const std::uint64_t own_pawn_attacks = eval.pawn_attacks[color];
    const int own_pawn_count = std::popcount(own_pawns);

    if (std::popcount(eval.pieces[color][type_index(PieceType::bishop)]) >= 2) {
        score += kBishopPairBonus;
    }

    const std::uint64_t knights = eval.pieces[color][type_index(PieceType::knight)];
    for (std::uint64_t bb = knights; bb != 0;) {
        const int square = std::countr_zero(bb);
        bb &= bb - 1;
        if (is_outpost_square(color, square, enemy_pawns)) {
            score += (own_pawn_attacks & bit_of(square)) != 0
                ? kKnightOutpostSupported
                : kKnightOutpostUnsupported;
        }
    }

    const std::uint64_t bishops = eval.pieces[color][type_index(PieceType::bishop)];
    for (std::uint64_t bb = bishops; bb != 0;) {
        const int square = std::countr_zero(bb);
        bb &= bb - 1;
        const std::uint64_t square_bit = bit_of(square);
        if (is_outpost_square(color, square, enemy_pawns)) {
            score += (own_pawn_attacks & square_bit) != 0
                ? kBishopOutpostSupported
                : kBishopOutpostUnsupported;
        }
        const std::uint64_t color_mask =
            (square_bit & kDarkSquares) != 0 ? kDarkSquares : kLightSquares;
        const int same_color_pawns = std::popcount(own_pawns & color_mask);
        score += scaled(kBishopSameColorPawn, same_color_pawns, same_color_pawns);
        if (std::popcount(detail::bishop_attacks(square, all_pawns) & kCenterMask) >= 2) {
            score += kBishopLongDiagonal;
        }
    }

    const std::uint64_t minors = knights | bishops;
    const std::uint64_t behind_mask = white ? (own_pawns >> 8) : (own_pawns << 8);
    const int minor_behind_count = std::popcount(behind_mask & minors);
    score += scaled(kMinorBehindPawn, minor_behind_count, minor_behind_count);

    const std::uint64_t own_rooks = eval.pieces[color][type_index(PieceType::rook)];
    score += rook_features(eval, color, enemy, own_pawns, all_pawns, own_rooks);

    const int knight_pawn_term = std::popcount(knights) * own_pawn_count;
    const int rook_pawn_term = std::popcount(own_rooks) * own_pawn_count;
    score += scaled(kKnightPerOwnPawn, knight_pawn_term, knight_pawn_term);
    score += scaled(kRookPerOwnPawn, rook_pawn_term, rook_pawn_term);
    return score;
}

[[nodiscard]] bool insufficient_material(const EvalBoard& eval) noexcept {
    constexpr std::uint64_t kDarkSquares = 0xAA55AA55AA55AA55ULL;
    if ((eval.pieces[kWhite][type_index(PieceType::pawn)] |
         eval.pieces[kBlack][type_index(PieceType::pawn)] |
         eval.pieces[kWhite][type_index(PieceType::rook)] |
         eval.pieces[kBlack][type_index(PieceType::rook)] |
         eval.pieces[kWhite][type_index(PieceType::queen)] |
         eval.pieces[kBlack][type_index(PieceType::queen)]) != 0) {
        return false;
    }
    const std::uint64_t knights =
        eval.pieces[kWhite][type_index(PieceType::knight)] |
        eval.pieces[kBlack][type_index(PieceType::knight)];
    const std::uint64_t bishops =
        eval.pieces[kWhite][type_index(PieceType::bishop)] |
        eval.pieces[kBlack][type_index(PieceType::bishop)];
    if (std::popcount(knights | bishops) <= 1) {
        return true;
    }
    if (knights != 0) {
        return false;
    }
    return (bishops & kDarkSquares) == 0 || (bishops & ~kDarkSquares) == 0;
}

[[nodiscard]] bool opposite_bishop_draw(const EvalBoard& eval) noexcept {
    for (std::size_t color = 0; color < 2; ++color) {
        const std::uint64_t non_king = eval.colors[color] &
            ~eval.pieces[color][type_index(PieceType::king)];
        const int minors = std::popcount(non_king);
        if (minors > 1) {
            return false;
        }
    }
    std::array<int, 2> bishop_square{-1, -1};
    for (std::size_t color = 0; color < 2; ++color) {
        const std::uint64_t bishops = eval.pieces[color][type_index(PieceType::bishop)];
        const std::uint64_t others = eval.colors[color] &
            ~eval.pieces[color][type_index(PieceType::king)] & ~bishops;
        if (others != 0) {
            return false;
        }
        if (bishops != 0) {
            if (std::popcount(bishops) != 1) {
                return false;
            }
            bishop_square[color] = std::countr_zero(bishops);
        }
    }
    if (bishop_square[0] < 0 || bishop_square[1] < 0) {
        return false;
    }
    const bool white_square_bishop_0 =
        (file_of(bishop_square[0]) + rank_of(bishop_square[0])) % 2 == 0;
    const bool white_square_bishop_1 =
        (file_of(bishop_square[1]) + rank_of(bishop_square[1])) % 2 == 0;
    return white_square_bishop_0 != white_square_bishop_1;
}

[[nodiscard]] int tapered(const Score score, int phase) noexcept {
    phase = std::clamp(phase, 0, kPhaseMaximum);
    return (score.mg * phase + score.eg * (kPhaseMaximum - phase)) / kPhaseMaximum;
}

constexpr void add_trace_scaled(ClassicalScore& dst, const Score value, const int sign) noexcept {
    dst.mg += value.mg * sign;
    dst.eg += value.eg * sign;
}

template <bool CollectTrace>
auto evaluate_classical_impl(const GameState& state, const Color perspective) {
    const EvalBoard eval = make_eval_board(state);
    [[maybe_unused]] ClassicalEvalTrace tr{};
    if constexpr (CollectTrace) {
        tr.phase = eval.phase;
    }
    if (insufficient_material(eval)) {
        if constexpr (CollectTrace) {
            tr.insufficient_material = true;
            return tr;
        } else {
            return 0;
        }
    }

    const HceTuning& tuning = hce_tuning();
    Score total{};

    for (std::size_t color = 0; color < 2; ++color) {
        const int sign = sign_of(color);
        Score mat_side{};
        Score pst_side{};

        for (std::size_t pt = type_index(PieceType::pawn);
             pt <= type_index(PieceType::king); ++pt) {
            std::uint64_t bb = eval.pieces[color][pt];
            if (bb == 0) {
                continue;
            }
            const int count = std::popcount(bb);
            mat_side += scaled(kMaterialWeights[pt], count, count);
            const auto& table = piece_square_table(static_cast<PieceType>(pt));
            while (bb != 0) {
                const int square = std::countr_zero(bb);
                bb &= bb - 1;
                const int normalized = color == kWhite ? square : (square ^ 56);
                pst_side += table[static_cast<std::size_t>(normalized)];
            }
        }

        if constexpr (CollectTrace) {
            add_trace_scaled(tr.material, mat_side, sign);
            add_trace_scaled(tr.pst, pst_side, sign);
        }
        total += scaled(mat_side + pst_side, sign, sign);

        Score side{};
        const std::array<int, 4> mob_piece_scales{{
            tuning.mobility_knight,
            tuning.mobility_bishop,
            tuning.mobility_rook,
            tuning.mobility_queen,
        }};
        for (std::size_t mob_idx = 0; mob_idx < 4; ++mob_idx) {
            const Score mob_raw = eval.mobility_scores[color][mob_idx];
            if (mob_raw.mg == 0 && mob_raw.eg == 0) {
                continue;
            }
            const Score mob_term = percent_of(
                mob_raw, tuning.mobility * mob_piece_scales[mob_idx] / 100);
            side += mob_term;
            if constexpr (CollectTrace) {
                add_trace_scaled(tr.mobility, mob_term, sign);
            }
        }

        const Score pawns_term =
            percent_of(pawn_structure(eval, color, tuning), tuning.pawn_structure);
        const Score king_term = percent_of(king_safety(eval, color), tuning.king_safety);
        const Score threats_term = percent_of(threats(eval, color), tuning.threats);
        const Score piece_term = percent_of(piece_features(eval, color), tuning.piece_terms);
        const Score center_term =
            scaled(kCenterControlBonus, eval.center_control[color], eval.center_control[color]);
        const Score dev_term =
            scaled(kDevelopmentBonus, eval.development[color], eval.development[color]);

        side += pawns_term;
        side += king_term;
        side += threats_term;
        side += piece_term;
        side += center_term;
        side += dev_term;

        if constexpr (CollectTrace) {
            add_trace_scaled(tr.pawns, pawns_term, sign);
            add_trace_scaled(tr.king_safety, king_term, sign);
            add_trace_scaled(tr.threats, threats_term, sign);
            add_trace_scaled(tr.piece_terms, piece_term, sign);
            add_trace_scaled(tr.space_dev, center_term + dev_term, sign);
        }

        total += scaled(side, sign, sign);
    }

    const Score tempo = eval.side_to_move == Color::white
        ? kTempoBonus
        : Score{-kTempoBonus.mg, -kTempoBonus.eg};
    const Score tempo_term = percent_of(tempo, tuning.tempo);
    total += tempo_term;

    total.eg = total.eg * tuning.eg_component / 100;
    int score = tapered(total, eval.phase);
    // Opposite bishops with no other material is drawish, but not a strict
    // rule draw; damp rather than zero it so small residual imbalances survive.
    if (opposite_bishop_draw(eval)) {
        if constexpr (CollectTrace) {
            tr.opposite_bishop_draw = true;
        }
        score = score / 4;
    }
    score = score * tuning.evaluation / 100;
    score = std::clamp(score, -detail::kMateThreshold + 1, detail::kMateThreshold - 1);

    if constexpr (CollectTrace) {
        tr.tempo = {tempo_term.mg, tempo_term.eg};
        tr.total = {total.mg, total.eg};
        tr.total_white_cp = score;
        return tr;
    } else {
        return perspective == Color::white ? score : -score;
    }
}

} // namespace

int ClassicalEvaluator::evaluate(const GameState& state, Color perspective) const {
    return evaluate_classical_impl<false>(state, perspective);
}

ClassicalEvalTrace ClassicalEvaluator::trace(const GameState& state) const {
    return evaluate_classical_impl<true>(state, Color::white);
}

} // namespace koi
