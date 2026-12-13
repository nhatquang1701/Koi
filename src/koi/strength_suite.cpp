#include "koi/strength_suite.hpp"

#include <array>
#include <cstddef>
#include <string_view>

namespace koi {
namespace {

constexpr std::array<StrengthPosition, 64> kStrengthPositions{{
    {"mate_in_one", "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", "f7e8", 2, {"f7e8", "f7g7", {}}, "mate", {}, 1},
    {"mate_02", "r6k/5Q2/6K1/8/8/8/8/R7 w - - 0 1", "f7g7", 2, {"f7g7", "a1a8", {}}, "mate", {}, 2},
    {"mate_03", "2b4k/8/6K1/5Q2/8/8/8/2B5 w - - 0 1", "f5f8", 2, {"f5f8", "f5c8", {}}, "mate", {}, 3},
    {"mate_04", "1n5k/8/6K1/8/8/8/4Q3/1N6 w - - 0 1", "e2e8", 2, {"e2e8", {}, {}}, "mate", {}, 4},
    {"mate_05", "k7/4Q2p/2K5/8/8/8/8/7R w - - 0 1", "e7b7", 2, {"e7b7", {}, {}}, "mate", {}, 5},
    {"mate_06", "7k/p7/6K1/8/8/8/1P6/B4Q2 w - - 0 1", "f1f8", 2, {"f1f8", {}, {}}, "mate", {}, 6},
    {"black_mate", "8/8/8/8/8/1k6/2q5/K7 b - - 0 1", "c2a2", 2, {"c2a2", {}, {}}, "mate", {}, 7},

    {"check_01", "4k3/4q3/8/8/8/8/P3Q3/4R1K1 w - - 0 1", "e2e7", 2, {"e2e7", {}, {}}, "check", {}, 8},
    {"check_02", "4k3/3q4/8/8/8/8/3Q4/3R2K1 w - - 0 1", "d2d7", 2, {"d2d7", {}, {}}, "check", {}, 9},
    {"check_03", "4k3/5q2/8/8/8/8/5Q2/4B1K1 w - - 0 1", "f2f7", 2, {"f2f7", "f2e2", "f2e3"}, "check", {}, 10},
    {"check_04", "3k4/3r4/8/8/8/8/3R4/3Q2K1 w - - 0 1", "d2d7", 2, {"d2d7", {}, {}}, "check", {}, 11},
    {"check_05", "2k5/2q5/8/8/8/8/2R3B1/4K3 w - - 0 1", "c2c7", 2, {"c2c7", {}, {}}, "check", {}, 12},
    {"check_06", "7k/6b1/8/8/8/8/1B2P3/4K3 w - - 0 1", "b2g7", 2, {"b2g7", {}, {}}, "check", {}, 13},
    {"check_07", "4k3/8/5q2/3N4/8/8/8/4K3 w - - 0 1", "d5f6", 2, {"d5f6", {}, {}}, "check", {}, 14},

    {"evasion_01", "k3r3/8/8/8/8/8/P7/4K3 w - - 0 1", "e1d2", 2, {"e1d2", "e1f2", {}}, "evasion", {}, 15},
    {"evasion_02", "4k2r/8/8/8/8/8/P7/1N5K w - - 0 1", "h1g2", 2, {"h1g2", "h1g1", {}}, "evasion", {}, 16},
    {"evasion_03", "4k3/8/8/8/1b6/8/P7/4K3 w - - 0 1", "e1f2", 2, {"e1f2", "e1d1", "e1e2"}, "evasion", {}, 17},
    {"evasion_04", "kn2q3/8/8/8/8/8/P7/4K3 w - - 0 1", "e1d1", 2, {"e1d1", "e1f1", "e1d2"}, "evasion", {}, 18},
    {"evasion_05", "r6k/8/8/8/8/8/8/K1B5 w - - 0 1", "a1b2", 2, {"a1b2", "a1b1", {}}, "evasion", {}, 19},
    {"evasion_06", "7k/7b/8/8/4K3/8/8/6N1 w - - 0 1", "e4f3", 2, {"e4f3", "e4d4", "e4f4"}, "evasion", {}, 20},
    {"evasion_07", "3rk3/8/8/8/8/8/8/3K4 w - - 0 1", "d1c2", 2, {"d1c2", "d1e2", {}}, "evasion", {}, 21},

    {"fork", "8/2k1q3/8/8/8/2N5/8/K7 w - - 0 1", "c3d5", 3, {"c3d5", {}, {}}, "fork", {}, 22},
    {"fork_02", "2r1k3/5q1b/8/8/4N3/8/8/K7 w - - 0 1", "e4d6", 3, {"e4d6", {}, {}}, "fork", {}, 23},
    {"fork_03", "8/3q1r2/2k5/8/8/5N2/8/K1B5 w - - 0 1", "f3e5", 3, {"f3e5", {}, {}}, "fork", {}, 24},
    {"fork_04", "8/8/2r5/1q3k2/8/1N6/8/K6R w - - 0 1", "b3d4", 3, {"b3d4", {}, {}}, "fork", {}, 25},
    {"fork_05", "b7/8/3q3k/8/7r/6N1/8/K7 w - - 0 1", "g3f5", 3, {"g3f5", {}, {}}, "fork", {}, 26},
    {"fork_06", "k7/4r3/5q2/3p4/4P3/2N5/8/7K w - - 0 1", "c3d5", 3, {"c3d5", {}, {}}, "fork", {}, 27},
    {"fork_07", "8/8/4r1q1/7k/8/7N/P7/K7 w - - 0 1", "h3f4", 3, {"h3f4", {}, {}}, "fork", {}, 28},

    {"pinned_queen", "4k3/4q3/8/8/1B6/8/8/K3R3 w - - 0 1", "e1e7", 2, {"e1e7", {}, {}}, "pin", {}, 29},
    {"pin_02", "k7/r7/8/8/8/8/8/R6K w - - 0 1", "a1a7", 2, {"a1a7", {}, {}}, "pin", {}, 30},
    {"pin_03", "8/7k/6r1/8/8/8/8/1B2K3 w - - 0 1", "b1g6", 2, {"b1g6", {}, {}}, "pin", {}, 31},
    {"pin_04", "k7/1r6/8/8/8/8/8/4K2B w - - 0 1", "h1b7", 2, {"h1b7", {}, {}}, "pin", {}, 32},
    {"pin_05", "3k4/3r4/8/8/6B1/8/8/3Q2K1 w - - 0 1", "d1d7", 2, {"d1d7", {}, {}}, "pin", {}, 33},
    {"pin_06", "7k/7q/8/8/8/8/8/4K2R w - - 0 1", "h1h7", 2, {"h1h7", {}, {}}, "pin", {}, 34},
    {"pin_07", "k7/r7/8/2B5/8/8/8/Q6K w - - 0 1", "a1a7", 2, {"a1a7", {}, {}}, "pin", {}, 35},

    {"poisoned_capture_01", "4k3/4n3/8/3q4/2Q5/8/8/4R1K1 w - - 0 1", "c4d5", 2, {"c4d5", {}, {}}, "poisoned_capture", {}, 36},
    {"poisoned_capture_02", "4k3/p3n3/8/3q4/2Q5/8/8/4R1K1 w - - 0 1", "c4d5", 2, {"c4d5", {}, {}}, "poisoned_capture", {}, 37},
    {"poisoned_capture_03", "2k5/2q5/8/8/8/8/8/2R3K1 w - - 0 1", "c1c7", 2, {"c1c7", {}, {}}, "poisoned_capture", {}, 38},
    {"poisoned_capture_04", "4k3/8/3q4/4r3/8/8/1B6/4K3 w - - 0 1", "b2e5", 2, {"b2e5", {}, {}}, "poisoned_capture", {}, 39},
    {"poisoned_capture_05", "4k3/8/4p3/3q4/8/2N5/8/4K3 w - - 0 1", "c3d5", 2, {"c3d5", {}, {}}, "poisoned_capture", {}, 40},
    {"poisoned_capture_06", "4k1r1/8/8/3Q4/2q3N1/8/4B1B1/4R1K1 b - - 0 1", "c4g4", 2, {"c4g4", "c4e2", "c4d5"}, "poisoned_capture", {}, 41},
    {"poisoned_capture_07", "4k3/8/8/8/2rQ4/8/8/3R2K1 b - - 0 1", "c4d4", 2, {"c4d4", {}, {}}, "poisoned_capture", {}, 42},

    {"queen_capture", "4k3/8/8/3q4/4Q3/8/8/4K3 w - - 0 1", "e4d5", 2, {"e4d5", {}, {}}, "queen_capture", {}, 43},
    {"promotion", "4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q", 2, {"a7a8q", {}, {}}, "promotion", {}, 44},
    {"promotion_02", "4k3/7P/8/8/8/8/8/4K3 w - - 0 1", "h7h8q", 2, {"h7h8q", {}, {}}, "promotion", {}, 45},
    {"promotion_03", "1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7b8q", 2, {"a7b8q", {}, {}}, "promotion", {}, 46},
    {"promotion_04", "k1b5/5P2/8/8/8/8/8/4K3 w - - 0 1", "f7f8q", 2, {"f7f8q", {}, {}}, "promotion", {}, 47},
    {"promotion_05", "4k3/8/8/8/8/8/p7/4K3 b - - 0 1", "a2a1q", 2, {"a2a1q", {}, {}}, "promotion", {}, 48},
    {"promotion_06", "4k3/8/8/8/8/8/7p/4K3 b - - 0 1", "h2h1q", 2, {"h2h1q", {}, {}}, "promotion", {}, 49},
    {"promotion_07", "4k3/8/8/8/8/8/2p5/1R2K3 b - - 0 1", "c2b1q", 2, {"c2b1q", {}, {}}, "promotion", {}, 50},

    {"recapture", "4k3/8/8/8/3p4/4P3/8/4K3 w - - 0 1", "e3d4", 2, {"e3d4", {}, {}}, "defense", {}, 51},
    {"defense_02", "1n2k3/8/8/8/3p4/2P5/8/4K1B1 w - - 0 1", "c3d4", 2, {"c3d4", "g1d4", {}}, "defense", {}, 52},
    {"defense_03", "4k3/8/8/8/4p3/5P2/8/2B1K3 w - - 0 1", "f3e4", 2, {"f3e4", {}, {}}, "defense", {}, 53},
    {"defense_04", "4k2r/8/8/3p4/4P3/2N5/8/4K3 w - - 0 1", "c3d5", 2, {"c3d5", "e4d5", {}}, "defense", {}, 54},
    {"defense_05", "2b1k3/8/4p3/3P4/8/8/8/4K3 b - - 0 1", "e6d5", 2, {"e6d5", {}, {}}, "defense", {}, 55},
    {"defense_06", "4k3/8/2n5/4p3/3P4/8/8/4K3 b - - 0 1", "c6d4", 2, {"c6d4", "e5d4", {}}, "defense", {}, 56},
    {"defense_07", "7k/6b1/7P/8/3Q4/2P5/8/4K3 b - - 0 1", "g7d4", 2, {"g7d4", {}, {}}, "defense", {}, 57},

    {"pawn_race_01", "2b1k3/P7/8/8/8/8/7p/R3K3 w - - 0 1", "a7a8q", 2, {"a7a8q", {}, {}}, "pawn_race", {}, 58},
    {"pawn_race_02", "r3k3/P7/8/8/8/8/7p/1N2K3 b - - 0 1", "h2h1q", 2, {"h2h1q", {}, {}}, "pawn_race", {}, 59},
    {"pawn_race_03", "4k2r/P7/8/8/8/8/7p/4K3 w - - 0 1", "a7a8q", 2, {"a7a8q", {}, {}}, "pawn_race", {}, 60},
    {"pawn_race_04", "2b1k3/7P/8/8/8/8/3p4/5K1R b - - 0 1", "d2d1q", 2, {"d2d1q", {}, {}}, "pawn_race", {}, 61},
    {"pawn_race_05", "4k3/1P6/8/8/8/8/6p1/4K1N1 w - - 0 1", "b7b8q", 2, {"b7b8q", {}, {}}, "pawn_race", {}, 62},
    {"pawn_race_06", "4k3/1P6/8/8/8/8/6p1/2B1K3 b - - 0 1", "g2g1q", 2, {"g2g1q", {}, {}}, "pawn_race", {}, 63},
    {"pawn_race_07", "k7/4P3/8/8/8/8/p7/4R1K1 w - - 0 1", "e7e8q", 2, {"e7e8q", {}, {}}, "pawn_race", {}, 64},
}};

constexpr std::array<StrengthPosition, 128> kOptionalStrengthPositions{{
    {"positional_01", "4k3/8/8/8/8/2N5/P7/4K3 w - - 0 1", "c3b5", 1, {"c3b5", {}, {}}, "positional", {}, 1},
    {"positional_02", "4k3/8/8/8/8/8/P7/1N2K3 w - - 0 1", "b1c3", 1, {"b1c3", {}, {}}, "positional", {}, 2},
    {"positional_03", "4k3/8/8/8/8/8/P7/2B1K3 w - - 0 1", "c1f4", 1, {"c1f4", {}, {}}, "positional", {}, 3},
    {"positional_04", "4k3/8/8/8/8/8/8/R3K3 w - - 0 1", "a1d1", 1, {"a1d1", {}, {}}, "positional", {}, 4},
    {"positional_05", "4k3/8/8/8/8/8/8/3QK3 w - - 0 1", "d1h5", 1, {"d1h5", {}, {}}, "positional", {}, 5},
    {"positional_06", "4k3/8/8/8/8/8/8/2B1KB2 w - - 0 1", "f1h3", 1, {"f1h3", {}, {}}, "positional", {}, 6},
    {"positional_07", "4k1n1/8/8/8/8/2N5/8/4K3 w - - 0 1", "c3d5", 1, {"c3d5", {}, {}}, "positional", {}, 7},
    {"positional_08", "4k3/7r/8/8/8/8/8/2B1K3 w - - 0 1", "c1h6", 1, {"c1h6", {}, {}}, "positional", {}, 8},
    {"positional_09", "2b1k3/8/8/8/8/8/8/R3K3 w - - 0 1", "a1a2", 1, {"a1a2", {}, {}}, "positional", {}, 9},
    {"positional_10", "1n2k3/8/8/8/8/8/8/3QK3 w - - 0 1", "d1d3", 1, {"d1d3", {}, {}}, "positional", {}, 10},
    {"positional_11", "4k1b1/8/8/8/8/8/4N3/4K3 w - - 0 1", "e2c3", 1, {"e2c3", {}, {}}, "positional", {}, 11},
    {"positional_12", "r3k3/8/8/8/8/8/6B1/4K3 w - - 0 1", "g2f3", 1, {"g2f3", {}, {}}, "positional", {}, 12},
    {"positional_13", "4k2q/8/8/8/8/8/3R4/4K3 w - - 0 1", "d2d4", 1, {"d2d4", {}, {}}, "positional", {}, 13},
    {"positional_14", "4kB2/8/8/8/8/1Q6/8/4K3 w - - 0 1", "b3e6", 1, {"b3e6", {}, {}}, "positional", {}, 14},
    {"positional_15", "4k3/r7/8/8/8/5N2/8/4K3 w - - 0 1", "f3g5", 1, {"f3g5", {}, {}}, "positional", {}, 15},
    {"positional_16", "4k3/8/8/8/8/1N6/P7/4K3 w - - 0 1", "b3c5", 1, {"b3c5", {}, {}}, "positional", {}, 16},
    {"positional_17", "4k3/p7/8/8/8/1N6/8/4K3 w - - 0 1", "b3d4", 1, {"b3d4", {}, {}}, "positional", {}, 17},
    {"positional_18", "4k3/7p/8/8/8/8/5B2/4K3 w - - 0 1", "f2b6", 1, {"f2b6", {}, {}}, "positional", {}, 18},
    {"positional_19", "4k3/p7/8/8/8/8/8/6KR w - - 0 1", "h1h2", 1, {"h1h2", {}, {}}, "positional", {}, 19},
    {"positional_20", "4k3/3pp3/8/8/8/8/4Q3/4K3 w - - 0 1", "e2e4", 1, {"e2e4", {}, {}}, "positional", {}, 20},
    {"positional_21", "2b1k3/8/8/8/3N4/8/8/4K3 w - - 0 1", "d4f5", 1, {"d4f5", {}, {}}, "positional", {}, 21},
    {"positional_22", "4k2r/8/8/8/8/8/1B6/4K3 w - - 0 1", "b2g7", 1, {"b2g7", {}, {}}, "positional", {}, 22},
    {"positional_23", "q3k3/8/8/8/8/2R5/8/4K3 w - - 0 1", "c3c6", 1, {"c3c6", {}, {}}, "positional", {}, 23},
    {"positional_24", "1n2k3/8/8/8/8/5Q2/8/4K3 w - - 0 1", "f3f5", 1, {"f3f5", {}, {}}, "positional", {}, 24},
    {"positional_25", "4k1b1/8/8/8/8/8/8/4K1N1 w - - 0 1", "g1f3", 1, {"g1f3", {}, {}}, "positional", {}, 25},
    {"positional_26", "r3k3/8/8/8/8/7B/8/4K3 w - - 0 1", "h3g2", 1, {"h3g2", {}, {}}, "positional", {}, 26},
    {"positional_27", "4k2q/8/8/8/R7/8/8/4K3 w - - 0 1", "a4a7", 1, {"a4a7", {}, {}}, "positional", {}, 27},
    {"positional_28", "4kB2/8/8/8/2Q5/8/8/4K3 w - - 0 1", "c4g8", 1, {"c4g8", {}, {}}, "positional", {}, 28},
    {"positional_29", "3r4/8/8/8/N7/8/8/4K2k w - - 0 1", "a4b6", 1, {"a4b6", {}, {}}, "positional", {}, 29},
    {"positional_30", "4k1n1/8/8/8/8/3B4/8/4K3 w - - 0 1", "d3f5", 1, {"d3f5", {}, {}}, "positional", {}, 30},
    {"positional_31", "4k3/p3p3/8/8/8/8/4R3/4K3 w - - 0 1", "e2e7", 1, {"e2e7", {}, {}}, "positional", {}, 31},
    {"positional_32", "1b2k3/8/8/8/8/8/6Q1/4K3 w - - 0 1", "g2g7", 1, {"g2g7", {}, {}}, "positional", {}, 32},
    {"positional_33", "4k3/8/8/8/8/7N/P7/4K3 w - - 0 1", "h3f4", 1, {"h3f4", {}, {}}, "positional", {}, 33},
    {"positional_34", "4k3/8/8/8/8/8/P3B3/4K3 w - - 0 1", "e2h5", 1, {"e2h5", {}, {}}, "positional", {}, 34},
    {"positional_35", "5n2/4k3/8/8/8/8/1R6/4K3 w - - 0 1", "b2b8", 1, {"b2b8", {}, {}}, "positional", {}, 35},
    {"positional_36", "4k2r/8/8/8/8/Q7/8/4K3 w - - 0 1", "a3a8", 1, {"a3a8", {}, {}}, "positional", {}, 36},
    {"positional_37", "4k3/6p1/8/2N5/8/8/8/4K3 w - - 0 1", "c5d7", 1, {"c5d7", {}, {}}, "positional", {}, 37},
    {"positional_38", "2n1k3/8/8/8/6B1/8/8/4K3 w - - 0 1", "g4d7", 1, {"g4d7", {}, {}}, "positional", {}, 38},
    {"positional_39", "4k3/b7/8/8/8/8/5R2/4K3 w - - 0 1", "f2f7", 1, {"f2f7", {}, {}}, "positional", {}, 39},
    {"positional_40", "4k3/8/8/8/8/8/8/R3K2R w - - 0 1", "a1a7", 1, {"a1a7", {}, {}}, "positional", {}, 40},
    {"positional_41", "4k3/8/8/8/8/8/3Q4/4K2R w - - 0 1", "d2d8", 1, {"d2d8", {}, {}}, "positional", {}, 41},
    {"positional_42", "7r/4k3/8/8/8/8/8/4K3 w - - 0 1", "e1d1", 1, {"e1d1", {}, {}}, "positional", {}, 42},
    {"positional_43", "4k3/8/8/8/8/P7/8/4K3 w - - 0 1", "e1f1", 1, {"e1f1", {}, {}}, "positional", {}, 43},

    {"king_safety_01", "4k3/8/8/8/8/8/5PPP/6K1 w - - 0 1", "g1h1", 1, {"g1h1", {}, {}}, "king_safety", {}, 44},
    {"king_safety_02", "4k3/8/8/8/8/8/4PPP1/6K1 w - - 0 1", "g1f1", 1, {"g1f1", {}, {}}, "king_safety", {}, 45},
    {"king_safety_03", "4k3/8/8/8/8/8/5PPP/5K2 w - - 0 1", "f1e1", 1, {"f1e1", {}, {}}, "king_safety", {}, 46},
    {"king_safety_04", "4k3/8/8/8/8/8/5PPP/7K w - - 0 1", "h1g1", 1, {"h1g1", {}, {}}, "king_safety", {}, 47},
    {"king_safety_05", "4k3/8/8/8/4p3/8/5PPP/6K1 w - - 0 1", "g1f1", 1, {"g1f1", {}, {}}, "king_safety", {}, 48},
    {"king_safety_06", "4k3/p7/8/8/8/8/5PPP/6K1 w - - 0 1", "g1h1", 1, {"g1h1", {}, {}}, "king_safety", {}, 49},
    {"king_safety_07", "r3k3/8/8/8/8/8/5PPP/6K1 w - - 0 1", "f2f3", 1, {"f2f3", {}, {}}, "king_safety", {}, 50},
    {"king_safety_08", "2b1k3/8/8/8/8/8/5PPP/6K1 w - - 0 1", "g2g3", 1, {"g2g3", {}, {}}, "king_safety", {}, 51},
    {"king_safety_09", "1n2k3/8/8/8/8/8/5PPP/6K1 w - - 0 1", "h2h3", 1, {"h2h3", {}, {}}, "king_safety", {}, 52},
    {"king_safety_10", "3qk3/8/8/8/8/8/5PPP/6K1 w - - 0 1", "f2f4", 1, {"f2f4", {}, {}}, "king_safety", {}, 53},
    {"king_safety_11", "4k3/8/8/8/8/8/5PPP/R5K1 w - - 0 1", "a1a2", 1, {"a1a2", {}, {}}, "king_safety", {}, 54},
    {"king_safety_12", "4k3/5p2/8/7B/8/8/5PP1/6K1 w - - 0 1", "g1h1", 1, {"g1h1", {}, {}}, "king_safety", {}, 55},
    {"king_safety_13", "4k3/8/8/8/8/8/5PPN/6K1 w - - 0 1", "h2f3", 1, {"h2f3", {}, {}}, "king_safety", {}, 56},
    {"king_safety_14", "4k3/8/8/8/8/8/5PP1/6KR w - - 0 1", "h1h3", 1, {"h1h3", {}, {}}, "king_safety", {}, 57},
    {"king_safety_15", "4k3/8/8/8/8/8/5PPP/3Q2K1 w - - 0 1", "d1h5", 1, {"d1h5", {}, {}}, "king_safety", {}, 58},
    {"king_safety_16", "4k3/4p3/8/8/8/8/4RPPP/6K1 w - - 0 1", "e2e7", 1, {"e2e7", {}, {}}, "king_safety", {}, 59},
    {"king_safety_17", "4k3/8/8/8/8/5P2/5PBP/6K1 w - - 0 1", "g2h3", 1, {"g2h3", {}, {}}, "king_safety", {}, 60},
    {"king_safety_18", "4k3/8/8/8/8/5N2/5PPP/6K1 w - - 0 1", "f3g5", 1, {"f3g5", {}, {}}, "king_safety", {}, 61},
    {"king_safety_19", "7r/4k3/8/8/8/8/5PPP/6K1 w - - 0 1", "f2f3", 1, {"f2f3", {}, {}}, "king_safety", {}, 62},
    {"king_safety_20", "4k3/6b1/8/8/8/8/5PPP/6K1 w - - 0 1", "g2g3", 1, {"g2g3", {}, {}}, "king_safety", {}, 63},
    {"king_safety_21", "4k3/7q/8/8/8/8/5PPP/6K1 w - - 0 1", "h2h3", 1, {"h2h3", {}, {}}, "king_safety", {}, 64},
    {"king_safety_22", "4k3/8/8/8/8/8/P4PPP/6K1 w - - 0 1", "a2a4", 1, {"a2a4", {}, {}}, "king_safety", {}, 65},
    {"king_safety_23", "4k3/8/8/8/8/8/1P3PPP/6K1 w - - 0 1", "b2b4", 1, {"b2b4", {}, {}}, "king_safety", {}, 66},
    {"king_safety_24", "4k3/8/8/8/8/8/2P2PPP/6K1 w - - 0 1", "c2c4", 1, {"c2c4", {}, {}}, "king_safety", {}, 67},
    {"king_safety_25", "4k3/8/8/8/8/8/3P1PPP/6K1 w - - 0 1", "d2d4", 1, {"d2d4", {}, {}}, "king_safety", {}, 68},
    {"king_safety_26", "4k3/8/8/8/8/8/4PPPP/6K1 w - - 0 1", "e2e4", 1, {"e2e4", {}, {}}, "king_safety", {}, 69},
    {"king_safety_27", "4k3/8/8/8/8/8/P4PPP/R5K1 w - - 0 1", "a1b1", 1, {"a1b1", {}, {}}, "king_safety", {}, 70},
    {"king_safety_28", "4k3/8/8/8/8/8/5PP1/5B1K w - - 0 1", "f1b5", 1, {"f1b5", {}, {}}, "king_safety", {}, 71},
    {"king_safety_29", "4k3/8/8/8/8/8/5PPN/7K w - - 0 1", "h2f3", 1, {"h2f3", {}, {}}, "king_safety", {}, 72},
    {"king_safety_30", "4k3/8/8/8/8/8/P4PPP/Q5K1 w - - 0 1", "a1b1", 1, {"a1b1", {}, {}}, "king_safety", {}, 73},
    {"king_safety_31", "4k3/8/8/8/8/8/5PPP/R1R3K1 w - - 0 1", "c1c7", 1, {"c1c7", {}, {}}, "king_safety", {}, 74},
    {"king_safety_32", "4k3/8/8/8/8/8/5PPP/3B2K1 w - - 0 1", "d1h5", 1, {"d1h5", {}, {}}, "king_safety", {}, 75},
    {"king_safety_33", "4k3/8/8/8/8/8/5PPP/4N1K1 w - - 0 1", "e1f3", 1, {"e1f3", {}, {}}, "king_safety", {}, 76},
    {"king_safety_34", "4k3/8/8/3P4/8/8/5PPN/6K1 w - - 0 1", "h2f3", 1, {"h2f3", {}, {}}, "king_safety", {}, 77},
    {"king_safety_35", "4k3/5p2/8/8/8/8/P4PPP/6K1 w - - 0 1", "a2a4", 1, {"a2a4", {}, {}}, "king_safety", {}, 78},
    {"king_safety_36", "r3k3/8/8/8/8/8/P4PPP/6K1 w - - 0 1", "a2a4", 1, {"a2a4", {}, {}}, "king_safety", {}, 79},
    {"king_safety_37", "1b2k3/8/8/8/8/8/2P2PPP/6K1 w - - 0 1", "c2c4", 1, {"c2c4", {}, {}}, "king_safety", {}, 80},
    {"king_safety_38", "4k1n1/8/8/8/8/8/8/2B3K1 w - - 0 1", "c1h6", 1, {"c1h6", {}, {}}, "king_safety", {}, 81},
    {"king_safety_39", "q3k3/8/8/8/8/2N5/5PPP/6K1 w - - 0 1", "c3b5", 1, {"c3b5", {}, {}}, "king_safety", {}, 82},
    {"king_safety_40", "4k3/4r3/8/8/8/8/5PPP/6K1 w - - 0 1", "f2f4", 1, {"f2f4", {}, {}}, "king_safety", {}, 83},
    {"king_safety_41", "4k3/8/8/8/8/8/5PPB/5RK1 w - - 0 1", "f1a1", 1, {"f1a1", {}, {}}, "king_safety", {}, 84},
    {"king_safety_42", "4k3/8/8/8/8/8/1B3PPP/6K1 w - - 0 1", "b2h8", 1, {"b2h8", {}, {}}, "king_safety", {}, 85},
    {"king_safety_43", "4k3/8/8/8/3N4/8/5PPP/6K1 w - - 0 1", "d4f5", 1, {"d4f5", {}, {}}, "king_safety", {}, 86},

    {"endgame_01", "4k3/8/8/8/8/8/P7/4K3 w - - 0 1", "e1d1", 1, {"e1d1", {}, {}}, "endgame", {}, 87},
    {"endgame_02", "4k3/8/8/8/8/8/1P6/4K3 w - - 0 1", "e1f1", 1, {"e1f1", {}, {}}, "endgame", {}, 88},
    {"endgame_03", "4k3/8/8/8/8/2P5/8/4K3 w - - 0 1", "e1d2", 1, {"e1d2", {}, {}}, "endgame", {}, 89},
    {"endgame_04", "4k3/8/8/8/8/8/1P5p/4K3 b - - 0 1", "e8d7", 1, {"e8d7", {}, {}}, "endgame", {}, 90},
    {"endgame_05", "4k3/8/8/8/8/6p1/8/4K3 b - - 0 1", "e8f7", 1, {"e8f7", {}, {}}, "endgame", {}, 91},
    {"endgame_06", "4k3/7p/8/8/8/8/8/R3K3 w - - 0 1", "a1a7", 1, {"a1a7", {}, {}}, "endgame", {}, 92},
    {"endgame_07", "4k3/8/8/8/8/8/8/4K2R w - - 0 1", "h1h7", 1, {"h1h7", {}, {}}, "endgame", {}, 93},
    {"endgame_08", "4k3/7p/8/8/8/8/8/2B1K3 w - - 0 1", "c1f4", 1, {"c1f4", {}, {}}, "endgame", {}, 94},
    {"endgame_09", "4k3/8/8/8/8/8/7P/1N2K3 w - - 0 1", "b1c3", 1, {"b1c3", {}, {}}, "endgame", {}, 95},
    {"endgame_10", "4k3/7p/8/8/8/8/8/3QK3 w - - 0 1", "d1d7", 1, {"d1d7", {}, {}}, "endgame", {}, 96},
    {"endgame_11", "r3k3/8/8/8/8/8/8/4K3 w - - 0 1", "e1f2", 1, {"e1f2", {}, {}}, "endgame", {}, 97},
    {"endgame_12", "2b1k3/8/8/8/8/8/P7/4K3 w - - 0 1", "e1f2", 1, {"e1f2", {}, {}}, "endgame", {}, 98},
    {"endgame_13", "1n2k3/8/8/8/8/8/P7/4K3 w - - 0 1", "e1d2", 1, {"e1d2", {}, {}}, "endgame", {}, 99},
    {"endgame_14", "4k3/8/8/8/8/8/P6P/4K3 w - - 0 1", "e1f1", 1, {"e1f1", {}, {}}, "endgame", {}, 100},
    {"endgame_15", "4k3/8/8/8/P7/8/7P/4K3 w - - 0 1", "e1d2", 1, {"e1d2", {}, {}}, "endgame", {}, 101},
    {"endgame_16", "4k3/8/8/p6p/8/8/8/4K3 b - - 0 1", "e8d7", 1, {"e8d7", {}, {}}, "endgame", {}, 102},
    {"endgame_17", "4k3/8/8/8/8/8/8/3RK3 w - - 0 1", "d1d7", 1, {"d1d7", {}, {}}, "endgame", {}, 103},
    {"endgame_18", "3rk3/8/8/8/8/8/8/4K3 b - - 0 1", "d8d1", 1, {"d8d1", {}, {}}, "endgame", {}, 104},
    {"endgame_19", "4k3/8/8/8/8/8/P5B1/4K3 w - - 0 1", "g2c6", 1, {"g2c6", {}, {}}, "endgame", {}, 105},
    {"endgame_20", "7k/6b1/8/8/8/8/P7/4K3 b - - 0 1", "g7c3", 1, {"g7c3", {}, {}}, "endgame", {}, 106},
    {"endgame_21", "4k3/8/8/8/8/5N2/P7/4K3 w - - 0 1", "f3e5", 1, {"f3e5", {}, {}}, "endgame", {}, 107},
    {"endgame_22", "4k2n/8/8/8/8/8/P7/4K3 b - - 0 1", "h8f7", 1, {"h8f7", {}, {}}, "endgame", {}, 108},
    {"endgame_23", "4k3/P6p/8/8/8/8/8/4K3 w - - 0 1", "a7a8q", 1, {"a7a8q", {}, {}}, "endgame", {}, 109},
    {"endgame_24", "4k3/8/8/8/8/8/P6p/4K3 b - - 0 1", "h2h1q", 1, {"h2h1q", {}, {}}, "endgame", {}, 110},
    {"endgame_25", "4k2r/8/8/8/8/8/8/R3K3 w - - 0 1", "a1a7", 1, {"a1a7", {}, {}}, "endgame", {}, 111},
    {"endgame_26", "4k3/p7/8/8/8/8/8/2B1KB2 w - - 0 1", "c1h6", 1, {"c1h6", {}, {}}, "endgame", {}, 112},
    {"endgame_27", "2b1k3/8/8/8/8/8/8/2b1K3 b - - 0 1", "c8h3", 1, {"c8h3", {}, {}}, "endgame", {}, 113},
    {"endgame_28", "4k2n/8/8/8/8/2N5/8/4K3 w - - 0 1", "c3b5", 1, {"c3b5", {}, {}}, "endgame", {}, 114},
    {"endgame_29", "1b2k3/4p3/8/8/8/8/4R3/4K3 w - - 0 1", "e2e7", 1, {"e2e7", {}, {}}, "endgame", {}, 115},
    {"endgame_30", "4k3/4r3/8/8/8/8/4P3/4K3 b - - 0 1", "e7e2", 1, {"e7e2", {}, {}}, "endgame", {}, 116},
    {"endgame_31", "4k3/8/8/8/8/8/Q7/4K3 w - - 0 1", "a2a8", 1, {"a2a8", {}, {}}, "endgame", {}, 117},
    {"endgame_32", "4k3/7q/8/8/8/8/8/4K3 b - - 0 1", "h7h2", 1, {"h7h2", {}, {}}, "endgame", {}, 118},
    {"endgame_33", "4k3/8/8/3P4/8/8/8/4K3 w - - 0 1", "d5d6", 1, {"d5d6", {}, {}}, "endgame", {}, 119},
    {"endgame_34", "4k3/8/8/8/4p3/8/8/4K3 b - - 0 1", "e4e3", 1, {"e4e3", {}, {}}, "endgame", {}, 120},
    {"endgame_35", "8/8/8/8/8/2k5/P7/4K3 w - - 0 1", "e1d1", 1, {"e1d1", {}, {}}, "endgame", {}, 121},
    {"endgame_36", "8/8/5k2/8/8/8/P7/4K3 b - - 0 1", "f6e5", 1, {"f6e5", {}, {}}, "endgame", {}, 122},
    {"endgame_37", "4k3/8/8/8/8/8/6R1/4K3 w - - 0 1", "g2g7", 1, {"g2g7", {}, {}}, "endgame", {}, 123},
    {"endgame_38", "4k3/8/8/8/3b4/8/P7/4K3 b - - 0 1", "d4f2", 1, {"d4f2", {}, {}}, "endgame", {}, 124},
    {"endgame_39", "4k3/8/8/8/7N/8/P7/4K3 w - - 0 1", "h4f5", 1, {"h4f5", {}, {}}, "endgame", {}, 125},
    {"endgame_40", "4k3/8/8/8/2n5/8/P7/4K3 b - - 0 1", "c4e3", 1, {"c4e3", {}, {}}, "endgame", {}, 126},
    {"endgame_41", "4k3/8/1P6/1P6/3P4/8/8/4K3 w - - 0 1", "b6b7", 1, {"b6b7", {}, {}}, "endgame", {}, 127},
    {"endgame_42", "4k3/8/8/4p3/6p1/8/8/4K3 b - - 0 1", "g4g3", 1, {"g4g3", {}, {}}, "endgame", {}, 128},
}};

[[nodiscard]] constexpr bool validate_strength_positions(
    const std::span<const StrengthPosition> positions) noexcept {
    for (std::size_t index = 0; index < positions.size(); ++index) {
        const auto& pos = positions[index];
        if (pos.id != index + 1U || pos.name.empty() || pos.fen.empty() ||
            pos.expected_move.empty() || pos.category.empty() || pos.depth < 1U) {
            return false;
        }
        bool expected_listed = false;
        for (const std::string_view accepted : pos.accepted_moves) {
            if (accepted == pos.expected_move) {
                expected_listed = true;
                break;
            }
        }
        if (!expected_listed) {
            return false;
        }
        for (std::size_t prev = 0; prev < index; ++prev) {
            if (positions[prev].name == pos.name) {
                return false;
            }
        }
    }
    return true;
}

static_assert(validate_strength_positions(kStrengthPositions));
static_assert(validate_strength_positions(kOptionalStrengthPositions));

} // namespace

std::span<const StrengthPosition> strength_positions() noexcept {
    return kStrengthPositions;
}

std::span<const StrengthPosition> optional_strength_positions() noexcept {
    return kOptionalStrengthPositions;
}

} // namespace koi
