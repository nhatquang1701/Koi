#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

#include "koi/move.hpp"

namespace koi::detail::hce {

// Tapered evaluation unit: midgame and endgame components in centipawns.
struct Score {
    int mg = 0;
    int eg = 0;

    constexpr Score& operator+=(const Score& other) noexcept {
        mg += other.mg;
        eg += other.eg;
        return *this;
    }
};

[[nodiscard]] constexpr Score operator+(Score left, const Score right) noexcept {
    left += right;
    return left;
}

[[nodiscard]] constexpr Score scaled(const Score score, const int mg, const int eg) noexcept {
    return Score{score.mg * mg, score.eg * eg};
}

[[nodiscard]] constexpr Score percent_of(Score score, int percent) noexcept {
    return Score{score.mg * percent / 100, score.eg * percent / 100};
}

constexpr int kPhaseMaximum = 24;
constexpr std::size_t kWhite = 0;
constexpr std::size_t kBlack = 1;
constexpr std::uint64_t kCenterMask =
    (std::uint64_t{1} << 27) | (std::uint64_t{1} << 28) |
    (std::uint64_t{1} << 35) | (std::uint64_t{1} << 36);  // d4/e4/d5/e5

[[nodiscard]] constexpr std::size_t type_index(const PieceType type) noexcept {
    return static_cast<std::size_t>(type);
}

[[nodiscard]] constexpr int sign_of(const std::size_t index) noexcept {
    return index == kWhite ? 1 : -1;
}

[[nodiscard]] constexpr int file_of(const int square) noexcept { return square & 7; }
[[nodiscard]] constexpr int rank_of(const int square) noexcept { return square >> 3; }
[[nodiscard]] constexpr std::uint64_t bit_of(const int square) noexcept {
    return std::uint64_t{1} << static_cast<unsigned>(square);
}

[[nodiscard]] constexpr int square_distance(const int first, const int second) noexcept {
    const int df = file_of(first) - file_of(second);
    const int dr = rank_of(first) - rank_of(second);
    return std::max(df < 0 ? -df : df, dr < 0 ? -dr : dr);
}

// Texel-tuned tapered material, piece-square, safe-mobility, and feature tables
// (rank 1 first, White perspective; Black mirrored via square ^ 56).
inline constexpr std::array<Score, 7> kMaterialWeights{{
    {0, 0}, {27, 182}, {414, 420}, {563, 475}, {517, 836}, {1525, 1407}, {0, 0}
}};

inline constexpr std::array<Score, 64> kPawnPst{{
    {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0},
    {-36, 2}, {-20, -3}, {-25, -7}, {-33, -16}, {-29, 9}, {-5, -5}, {20, -13}, {-24, -18},
    {-36, -11}, {-40, -15}, {-20, -27}, {-22, -29}, {-9, -26}, {-18, -26}, {4, -30}, {-23, -28},
    {-28, -6}, {-26, -10}, {-13, -30}, {8, -36}, {11, -38}, {-4, -30}, {-7, -17}, {-17, -26},
    {-12, 3}, {-4, -3}, {2, -17}, {6, -33}, {29, -34}, {12, -19}, {12, -10}, {6, -12},
    {-2, 22}, {19, 22}, {28, 22}, {49, 9}, {48, 27}, {71, 29}, {38, 44}, {23, 20},
    {6, 13}, {25, 43}, {22, 76}, {47, 86}, {40, 74}, {26, 79}, {-32, 62}, {-32, 58},
    {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}
}};

inline constexpr std::array<Score, 64> kKnightPst{{
    {-26, -12}, {-24, -36}, {-27, 15}, {-13, 9}, {0, 5}, {-12, -7}, {-24, -23}, {-24, -17},
    {-49, 3}, {-20, -6}, {-10, 8}, {-6, 8}, {4, 5}, {1, -1}, {-7, 0}, {-11, 2},
    {-43, -3}, {-8, 4}, {-2, 14}, {14, 20}, {34, 16}, {9, 4}, {24, 2}, {-28, 2},
    {-12, -3}, {-11, 5}, {17, 22}, {13, 35}, {22, 27}, {20, 11}, {7, 10}, {4, -4},
    {11, 5}, {4, 9}, {17, 30}, {57, 22}, {20, 23}, {55, 19}, {5, 14}, {23, -2},
    {-5, -15}, {23, -4}, {4, 32}, {49, 10}, {83, -7}, {34, 8}, {35, -13}, {4, -15},
    {-12, -22}, {-28, -2}, {31, 10}, {21, 23}, {12, 4}, {66, -5}, {-2, -25}, {22, -26},
    {-137, -74}, {-9, -9}, {-15, 0}, {-23, -1}, {-20, -13}, {-31, -9}, {-11, -19}, {-97, -63}
}};

inline constexpr std::array<Score, 64> kBishopPst{{
    {-22, -16}, {30, -10}, {-8, -9}, {-5, -1}, {-11, -3}, {-31, 5}, {1, 3}, {-31, -24},
    {12, -4}, {5, -26}, {27, 0}, {-5, 9}, {2, 5}, {23, -8}, {22, -24}, {22, -31},
    {-2, -4}, {26, 15}, {-5, 10}, {3, 21}, {13, 25}, {0, -3}, {31, -2}, {1, 0},
    {-12, -4}, {3, 8}, {-15, 30}, {32, 16}, {18, 17}, {1, 21}, {-8, 2}, {31, -30},
    {-8, -4}, {8, 14}, {18, 13}, {21, 19}, {34, 18}, {20, 3}, {14, 7}, {-22, -4},
    {-20, 3}, {9, 1}, {-14, -4}, {31, -2}, {23, 9}, {19, 8}, {31, 5}, {19, -5},
    {-13, -9}, {-1, -11}, {-4, 17}, {-18, -5}, {-23, 11}, {-18, -1}, {-3, -13}, {-22, -16},
    {-46, -15}, {-18, 7}, {-22, 1}, {-24, -7}, {-17, -6}, {-33, -3}, {-19, -10}, {-48, -8}
}};

inline constexpr std::array<Score, 64> kRookPst{{
    {-26, -5}, {-22, -8}, {-23, -2}, {-23, -4}, {0, -21}, {-12, -17}, {4, -20}, {-13, -14},
    {-36, -6}, {-30, -6}, {-29, 1}, {-25, -6}, {-15, -12}, {-14, -23}, {-8, -31}, {-29, -25},
    {-32, 2}, {-11, -7}, {-8, -4}, {-28, -6}, {-21, -12}, {-13, -11}, {24, -32}, {3, -29},
    {-21, 11}, {-16, 8}, {-17, 9}, {-12, 1}, {-13, -7}, {-16, -9}, {9, -16}, {-16, -12},
    {-8, 23}, {-14, 18}, {-5, 26}, {6, 8}, {12, -2}, {10, 4}, {15, -1}, {25, -7},
    {0, 21}, {7, 21}, {16, 18}, {17, 8}, {35, -3}, {35, 5}, {33, 10}, {29, 5},
    {4, -1}, {-24, 14}, {0, 17}, {23, 7}, {22, 1}, {45, -1}, {38, 1}, {33, 3},
    {9, 11}, {7, 19}, {6, 21}, {7, 19}, {43, 6}, {21, 10}, {14, 14}, {25, 19}
}};

inline constexpr std::array<Score, 64> kQueenPst{{
    {-36, -38}, {-31, -43}, {-12, -45}, {10, -69}, {6, -53}, {-42, -44}, {-25, -35}, {-15, -22},
    {-16, -29}, {-15, -30}, {15, -55}, {18, -58}, {21, -40}, {12, -52}, {13, -77}, {5, -33},
    {-15, -10}, {-3, -4}, {-18, 5}, {-11, 8}, {-6, 10}, {-9, 15}, {4, -16}, {-10, -15},
    {14, -11}, {-30, 16}, {-27, 30}, {-29, 40}, {-17, 24}, {-18, 33}, {-14, 11}, {4, 1},
    {-11, 1}, {-16, 32}, {-5, 27}, {-14, 38}, {-28, 63}, {4, 46}, {-4, 42}, {7, 28},
    {-7, -6}, {-1, 7}, {-2, 18}, {30, 23}, {42, 32}, {63, 49}, {55, 21}, {52, 18},
    {-15, -7}, {-40, 14}, {-9, 27}, {1, 25}, {2, 26}, {50, 45}, {10, 25}, {29, 28},
    {-31, -19}, {-11, -24}, {9, -1}, {34, 9}, {38, 20}, {36, 20}, {10, -26}, {1, -17}
}};

inline constexpr std::array<Score, 64> kKingPst{{
    {-1, -60}, {93, -77}, {75, -53}, {-13, -31}, {50, -56}, {-12, -36}, {81, -77}, {73, -104},
    {16, -45}, {36, -42}, {4, -14}, {-9, -10}, {-19, -4}, {-1, -17}, {46, -40}, {50, -67},
    {-19, -42}, {3, -33}, {-21, -4}, {-44, 9}, {-31, 8}, {-31, -3}, {-9, -26}, {-46, -44},
    {-22, -32}, {-29, -8}, {-26, 12}, {-29, 31}, {-51, 30}, {-35, 15}, {-46, -8}, {-43, -33},
    {-1, -13}, {-3, 15}, {-8, 49}, {-18, 54}, {-26, 52}, {-29, 51}, {-15, 20}, {-21, -6},
    {3, 3}, {10, 39}, {13, 61}, {7, 67}, {9, 68}, {8, 60}, {9, 41}, {-4, 9},
    {0, -5}, {14, 41}, {8, 59}, {10, 50}, {12, 58}, {-1, 53}, {-3, 53}, {3, 12},
    {4, -17}, {4, -9}, {7, 2}, {0, 11}, {6, 3}, {3, -6}, {3, 13}, {5, -25}
}};

inline constexpr std::array<Score, 9> kKnightMobility{{
    {-32, -7}, {-32, -17}, {-20, -8}, {-10, -5}, {1, 2}, {13, 11}, {26, 11},
    {34, 12}, {20, 0}
}};

inline constexpr std::array<Score, 14> kBishopMobility{{
    {-53, -16}, {-37, -16}, {-14, -18}, {-5, -5}, {5, 2}, {13, 7}, {17, 11},
    {20, 13}, {22, 11}, {18, 9}, {10, 6}, {4, 1}, {0, 0}, {0, -2}
}};

inline constexpr std::array<Score, 15> kRookMobility{{
    {-10, -5}, {-35, -22}, {-16, -18}, {-11, -11}, {-14, -4}, {-9, -3}, {-5, 1},
    {0, 2}, {8, 6}, {15, 9}, {17, 9}, {17, 12}, {19, 13}, {14, 13},
    {10, -3}
}};

inline constexpr std::array<Score, 28> kQueenMobility{{
    {0, 0}, {-3, 0}, {-8, -1}, {-9, -2}, {-9, -4}, {-11, -5}, {-9, -8},
    {-7, -7}, {-5, -4}, {-2, -3}, {1, 2}, {3, 0}, {3, 7}, {4, 5},
    {7, 5}, {7, 9}, {9, 5}, {6, 6}, {6, 4}, {8, 3}, {5, 1},
    {3, -3}, {2, -2}, {1, -2}, {0, -2}, {0, -2}, {0, 0}, {0, -1}
}};

inline constexpr Score kDoubledPawnPenalty{-8, -32};
inline constexpr Score kIsolatedOpenPenalty{-22, -12};
inline constexpr Score kIsolatedClosedPenalty{-11, -3};
inline constexpr Score kBackwardOpenPenalty{-18, -14};
inline constexpr Score kBackwardClosedPenalty{-1, 0};
inline constexpr std::array<Score, 6> kPhalanxPawnRankBonus{{
    {4, 0}, {14, 4}, {17, 9}, {23, 26}, {6, 23}, {2, 6}
}};
inline constexpr std::array<Score, 6> kSupportedPawnRankBonus{{
    {0, 0}, {20, 11}, {16, 8}, {33, 18}, {26, 30}, {4, 14}
}};
inline constexpr std::array<Score, 6> kCandidatePasserRankBonus{{
    {6, -10}, {9, 0}, {9, 16}, {2, 24}, {1, 5}, {0, 0}
}};
inline constexpr std::array<Score, 8> kPassedPawnRankBonus{{
    {0, 0}, {-1, -17}, {-1, -3}, {-9, 13}, {-2, 22}, {1, 28}, {5, 25}, {0, 0}
}};
inline constexpr Score kPassedOwnKingDist{5, -8};
inline constexpr Score kPassedEnemyKingDist{0, -2};
inline constexpr Score kPassedOwnKingRankDist{2, -3};
inline constexpr Score kPassedEnemyKingRankDist{-2, 10};
inline constexpr Score kPassedBlockedBonus{-5, 3};
inline constexpr Score kPassedSafeAdvanceBonus{-3, 37};
inline constexpr Score kPassedUnsafeAdvanceBonus{1, 29};
inline constexpr Score kPassedFreeSafePathBonus{-33, 53};
inline constexpr Score kConnectedPasserBonus{7, -4};
inline constexpr Score kRookBehindOwnPasser{5, 14};
inline constexpr Score kRookBehindEnemyPasser{-12, -51};
inline constexpr Score kUnstoppablePasserBonus{-1, 92};
inline constexpr int kKingDangerBase = 90;
inline constexpr std::array<int, 4> kKingDangerRingWeight{{68, 43, 49, 64}};
inline constexpr std::array<int, 4> kKingDangerSafeCheckWeight{{108, 56, 115, 108}};
inline constexpr int kKingDangerWeakRingWeight = 43;
inline constexpr int kKingDangerNoQueenWeight = -26;
inline constexpr Score kKingOpenFilePenalty{-27, -32};
inline constexpr Score kKingSemiOpenFilePenalty{6, -18};
inline constexpr std::array<Score, 5> kKingShelterOwnFile{{
    {-40, 25}, {0, 0}, {30, -6}, {19, -6}, {-9, -12}
}};
inline constexpr std::array<Score, 5> kKingShelterAdjFile{{
    {-33, 26}, {11, 5}, {18, -8}, {6, -8}, {-2, -16}
}};
inline constexpr std::array<Score, 5> kKingStormBlocked{{
    {0, 0}, {-11, -4}, {-6, -14}, {15, -19}, {13, -13}
}};
inline constexpr std::array<Score, 5> kKingStormUnblocked{{
    {10, 14}, {0, 19}, {-22, 6}, {-6, -4}, {9, -11}
}};
inline constexpr std::array<Score, 4> kHangingBonus{{
    {42, 32}, {51, 33}, {40, 30}, {38, -3}
}};
inline constexpr Score kPawnAttackDefendedBonus{73, 24};
inline constexpr Score kBishopPairBonus{49, 40};
inline constexpr Score kKnightOutpostSupported{44, 15};
inline constexpr Score kKnightOutpostUnsupported{29, 1};
inline constexpr Score kBishopOutpostSupported{27, 4};
inline constexpr Score kBishopOutpostUnsupported{23, 2};
inline constexpr Score kMinorBehindPawn{11, 3};
inline constexpr Score kBishopSameColorPawn{-1, -9};
inline constexpr Score kBishopLongDiagonal{30, 12};
inline constexpr Score kRookOpenFileBonus{65, -1};
inline constexpr Score kRookSemiOpenFileBonus{27, 10};
inline constexpr Score kRookOnQueenFileBonus{18, 5};
inline constexpr Score kRookSeventhBonus{12, 27};
inline constexpr Score kRookConnectedBonus{2, 0};
inline constexpr Score kTrappedRookPenalty{-16, -12};
inline constexpr Score kKnightPerOwnPawn{17, 5};
inline constexpr Score kRookPerOwnPawn{32, -2};
inline constexpr Score kCenterControlBonus{4, 2};
inline constexpr Score kDevelopmentBonus{7, 4};
inline constexpr Score kTempoBonus{56, 33};

[[nodiscard]] constexpr const std::array<Score, 64>& piece_square_table(
    const PieceType type) noexcept {
    switch (type) {
    case PieceType::pawn: return kPawnPst;
    case PieceType::knight: return kKnightPst;
    case PieceType::bishop: return kBishopPst;
    case PieceType::rook: return kRookPst;
    case PieceType::queen: return kQueenPst;
    case PieceType::king:
    case PieceType::none: return kKingPst;
    }
    return kKingPst;
}

using PawnMaskTable = std::array<std::array<std::uint64_t, 64>, 2>;

[[nodiscard]] constexpr PawnMaskTable make_passed_pawn_masks() noexcept {
    PawnMaskTable masks{};
    for (std::size_t color = 0; color < 2; ++color) {
        const bool white = color == kWhite;
        for (int square = 0; square < 64; ++square) {
            const int file = file_of(square);
            const int rank = rank_of(square);
            std::uint64_t mask = 0;
            for (int ff = std::max(0, file - 1); ff <= std::min(7, file + 1); ++ff) {
                for (int fr = white ? rank + 1 : rank - 1; fr >= 0 && fr < 8;
                     fr += white ? 1 : -1) {
                    mask |= bit_of(fr * 8 + ff);
                }
            }
            masks[color][static_cast<std::size_t>(square)] = mask;
        }
    }
    return masks;
}

[[nodiscard]] constexpr PawnMaskTable make_forward_file_masks() noexcept {
    PawnMaskTable masks{};
    for (std::size_t color = 0; color < 2; ++color) {
        const bool white = color == kWhite;
        for (int square = 0; square < 64; ++square) {
            const int file = file_of(square);
            const int rank = rank_of(square);
            std::uint64_t mask = 0;
            for (int fr = white ? rank + 1 : rank - 1; fr >= 0 && fr < 8;
                 fr += white ? 1 : -1) {
                mask |= bit_of(fr * 8 + file);
            }
            masks[color][static_cast<std::size_t>(square)] = mask;
        }
    }
    return masks;
}

[[nodiscard]] constexpr PawnMaskTable make_connected_pawn_masks() noexcept {
    PawnMaskTable masks{};
    for (std::size_t color = 0; color < 2; ++color) {
        const bool white = color == kWhite;
        for (int square = 0; square < 64; ++square) {
            const int file = file_of(square);
            const int rank = rank_of(square);
            std::uint64_t mask = 0;
            for (int neighbor_file : {file - 1, file + 1}) {
                if (neighbor_file < 0 || neighbor_file > 7) {
                    continue;
                }
                for (int neighbor_rank : {rank, white ? rank - 1 : rank + 1}) {
                    if (neighbor_rank < 0 || neighbor_rank > 7) {
                        continue;
                    }
                    mask |= bit_of(neighbor_rank * 8 + neighbor_file);
                }
            }
            masks[color][static_cast<std::size_t>(square)] = mask;
        }
    }
    return masks;
}

[[nodiscard]] constexpr std::array<std::uint64_t, 8> make_adjacent_file_masks() noexcept {
    std::array<std::uint64_t, 8> masks{};
    for (int file = 0; file < 8; ++file) {
        std::uint64_t mask = 0;
        if (file > 0) {
            mask |= 0x0101010101010101ULL << static_cast<unsigned>(file - 1);
        }
        if (file < 7) {
            mask |= 0x0101010101010101ULL << static_cast<unsigned>(file + 1);
        }
        masks[static_cast<std::size_t>(file)] = mask;
    }
    return masks;
}

[[nodiscard]] constexpr std::array<std::uint64_t, 64> make_phalanx_masks() noexcept {
    std::array<std::uint64_t, 64> masks{};
    for (int square = 0; square < 64; ++square) {
        const int file = file_of(square);
        const int rank = rank_of(square);
        std::uint64_t mask = 0;
        if (file > 0) {
            mask |= bit_of(rank * 8 + (file - 1));
        }
        if (file < 7) {
            mask |= bit_of(rank * 8 + (file + 1));
        }
        masks[static_cast<std::size_t>(square)] = mask;
    }
    return masks;
}

[[nodiscard]] constexpr PawnMaskTable make_behind_adjacent_masks() noexcept {
    PawnMaskTable masks{};
    for (std::size_t color = 0; color < 2; ++color) {
        const bool white = color == kWhite;
        for (int square = 0; square < 64; ++square) {
            const int file = file_of(square);
            const int rank = rank_of(square);
            std::uint64_t mask = 0;
            for (const int neighbor_file : {file - 1, file + 1}) {
                if (neighbor_file < 0 || neighbor_file > 7) {
                    continue;
                }
                for (int fr = rank; white ? (fr >= 0) : (fr < 8); fr += white ? -1 : 1) {
                    mask |= bit_of(fr * 8 + neighbor_file);
                }
            }
            masks[color][static_cast<std::size_t>(square)] = mask;
        }
    }
    return masks;
}

inline constexpr PawnMaskTable kPassedPawnMask = make_passed_pawn_masks();
inline constexpr PawnMaskTable kForwardFileMask = make_forward_file_masks();
inline constexpr PawnMaskTable kConnectedPawnMask = make_connected_pawn_masks();
inline constexpr std::array<std::uint64_t, 8> kAdjacentFileMask = make_adjacent_file_masks();
inline constexpr std::array<std::uint64_t, 64> kPhalanxMask = make_phalanx_masks();
inline constexpr PawnMaskTable kBehindAdjacentMask = make_behind_adjacent_masks();

static_assert([]() constexpr {
    // Score arithmetic and Chebyshev square distance invariants.
    const Score sum = Score{10, -5} + Score{4, 15};
    if (sum.mg != 14 || sum.eg != 10 || percent_of(Score{200, -100}, 50).mg != 100 ||
        percent_of(Score{200, -100}, 50).eg != -50 || square_distance(0, 63) != 7 ||
        square_distance(28, 28) != 0) {
        return false;
    }
    // Pawn mask geometry: empty past promotion rank, exact bit counts on e2/a-file/e4,
    // and White/Black vertical symmetry across rank mirroring (sq ^ 56).
    for (int file = 0; file < 8; ++file) {
        if (kPassedPawnMask[kWhite][static_cast<std::size_t>(56 + file)] != 0ULL ||
            kPassedPawnMask[kBlack][static_cast<std::size_t>(file)] != 0ULL ||
            kForwardFileMask[kWhite][static_cast<std::size_t>(56 + file)] != 0ULL ||
            kForwardFileMask[kBlack][static_cast<std::size_t>(file)] != 0ULL) {
            return false;
        }
    }
    if (std::popcount(kPassedPawnMask[kWhite][12]) != 18 ||
        std::popcount(kForwardFileMask[kWhite][12]) != 6 ||
        std::popcount(kAdjacentFileMask[0]) != 8 ||
        std::popcount(kAdjacentFileMask[4]) != 16 ||
        kPhalanxMask[28] != (bit_of(27) | bit_of(29)) ||
        std::popcount(kPhalanxMask[0]) != 1) {
        return false;
    }
    for (std::size_t sq = 0; sq < 64; ++sq) {
        if (std::popcount(kPassedPawnMask[kWhite][sq]) !=
                std::popcount(kPassedPawnMask[kBlack][sq ^ 56U]) ||
            std::popcount(kForwardFileMask[kWhite][sq]) !=
                std::popcount(kForwardFileMask[kBlack][sq ^ 56U]) ||
            std::popcount(kConnectedPawnMask[kWhite][sq]) !=
                std::popcount(kConnectedPawnMask[kBlack][sq ^ 56U]) ||
            std::popcount(kBehindAdjacentMask[kWhite][sq]) !=
                std::popcount(kBehindAdjacentMask[kBlack][sq ^ 56U])) {
            return false;
        }
    }
    return true;
}());

} // namespace koi::detail::hce
