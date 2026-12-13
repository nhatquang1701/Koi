#include <atomic>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "koi/classical_evaluator.hpp"
#include "koi/detail/search_constants.hpp"
#include "koi/game_state.hpp"

#include "koi_test_support.hpp"

namespace {

using koi::Color;
using koi::ClassicalEvaluator;
using koi::GameState;
using koi::test::require;

[[nodiscard]] GameState state_from_fen(const char* fen) {
    auto state = GameState::from_fen(fen);
    require(state.has_value(), "test FEN must be valid");
    return *state;
}

void test_startpos_is_symmetric_and_bounded() {
    const GameState state = GameState::startpos();
    const ClassicalEvaluator evaluator;
    const int white = evaluator.evaluate(state, Color::white);
    const int black = evaluator.evaluate(state, Color::black);
    require(white == -black, "perspective scores must be exact negations");
    require(std::abs(white) <= 60, "startpos evaluation must be near zero");
    require(evaluator.supports_concurrent_evaluation(),
            "the HCE is stateless and must advertise concurrent evaluation");
}

void test_material_advantage_has_the_expected_sign() {
    const ClassicalEvaluator evaluator;
    const GameState white_queen_up = state_from_fen("4k3/8/8/8/8/8/8/QQ2K3 w - - 0 1");
    require(evaluator.evaluate(white_queen_up, Color::white) > 800,
            "two extra queens must be a large white advantage");
    require(evaluator.evaluate(white_queen_up, Color::black) < -800,
            "the same advantage must be negative for Black");

    const GameState black_rook_up = state_from_fen("4k3/r7/8/8/8/8/8/4K3 w - - 0 1");
    require(evaluator.evaluate(black_rook_up, Color::white) < -400,
            "a missing rook must be a large white disadvantage");
}

void test_color_swapped_positions_are_negations() {
    const ClassicalEvaluator evaluator;
    const GameState white_pawn = state_from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1");
    const GameState black_pawn = state_from_fen("4k3/4p3/8/8/8/8/8/4K3 b - - 0 1");
    // With side-to-move tempo, a colour-swapped position is equal from the
    // mover's perspective (and the opposite perspectives are its negation).
    require(evaluator.evaluate(white_pawn, Color::white) ==
                evaluator.evaluate(black_pawn, Color::black),
            "colour-swapped positions must be equal for the side to move");
    require(evaluator.evaluate(white_pawn, Color::black) ==
                evaluator.evaluate(black_pawn, Color::white),
            "the opposite perspectives must remain negations");
}

void test_scores_are_bounded_and_deterministic() {
    const ClassicalEvaluator evaluator;
    const GameState crowded = state_from_fen(
        "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 1");
    const int first = evaluator.evaluate(crowded, Color::white);
    require(std::abs(first) < koi::detail::kMateThreshold,
            "HCE scores must stay outside the search's mate range");
    for (int repetition = 0; repetition < 8; ++repetition) {
        require(evaluator.evaluate(crowded, Color::white) == first,
                "the HCE must be deterministic");
    }
}

std::map<std::string, std::string> read_endgame_fixtures() {
    std::map<std::string, std::string> fixtures;
    const std::filesystem::path path =
        std::filesystem::path(KOI_TEST_DATA_DIR) / "endgames" / "endgame-positions.txt";
    std::ifstream input(path, std::ios::binary);
    require(input.good(), "the endgame FEN corpus must exist");
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        const std::size_t separator = line.find('|');
        require(separator != std::string::npos,
                "every endgame fixture must be name|FEN");
        fixtures[line.substr(0, separator)] = line.substr(separator + 1);
    }
    require(!fixtures.empty(), "the endgame FEN corpus must not be empty");
    return fixtures;
}

void test_random_game_evaluations_are_bounded_and_symmetric() {
    const ClassicalEvaluator evaluator;
    std::mt19937 rng(20261103U);
    for (int game = 0; game < 24; ++game) {
        GameState state = GameState::startpos();
        for (int ply = 0; ply < 120; ++ply) {
            const int white = evaluator.evaluate(state, Color::white);
            const int black = evaluator.evaluate(state, Color::black);
            require(white == -black,
                    "random-game evaluations must negate across perspectives");
            require(std::abs(white) < koi::detail::kMateThreshold,
                    "random-game evaluations must stay outside the mate range");
            const std::vector<koi::Move> moves = state.legal_moves();
            if (moves.empty()) {
                break;
            }
            std::uniform_int_distribution<std::size_t> pick(0, moves.size() - 1);
            require(state.make_move(moves[pick(rng)]),
                    "random legal move must apply");
        }
    }
}

void test_pawn_structure_directions_and_tempo() {
    const ClassicalEvaluator evaluator;

    // Same two pawns: doubled on one file vs connected on adjacent files.
    const int doubled = evaluator.evaluate(
        state_from_fen("4k3/8/8/8/8/3P4/3P4/4K3 w - - 0 1"), Color::white);
    const int connected = evaluator.evaluate(
        state_from_fen("4k3/8/8/8/8/4P3/3P4/4K3 w - - 0 1"), Color::white);
    require(connected > doubled,
            "connected pawns must outscore doubled pawns");

    // Same two pawns: isolated on opposite wings vs connected.
    const int isolated = evaluator.evaluate(
        state_from_fen("4k3/8/8/8/8/P6P/8/4K3 w - - 0 1"), Color::white);
    const int connected_wing = evaluator.evaluate(
        state_from_fen("4k3/8/8/8/8/PP6/8/4K3 w - - 0 1"), Color::white);
    require(connected_wing > isolated,
            "connected wing pawns must outscore isolated wing pawns");

    // Tempo: the side to move gets a small positive bonus in a symmetric
    // position, so the side-to-move score is positive.
    const int startpos_white = evaluator.evaluate(GameState::startpos(), Color::white);
    require(startpos_white > 0,
            "the side to move must receive a positive tempo bonus");
}

void test_endgame_fixture_invariants() {
    const ClassicalEvaluator evaluator;
    const std::map<std::string, std::string> fixtures = read_endgame_fixtures();
    for (const auto& [name, fen] : fixtures) {
        const GameState state = state_from_fen(fen.c_str());
        const int white = evaluator.evaluate(state, Color::white);
        const int black = evaluator.evaluate(state, Color::black);
        require(white == -black, "endgame perspective scores must negate: " + name);
        require(std::abs(white) < koi::detail::kMateThreshold,
                "endgame scores must stay outside the mate range: " + name);
        require(evaluator.evaluate(state, Color::white) == white,
                "endgame evaluation must be deterministic: " + name);
    }

    const GameState dead = state_from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    require(evaluator.evaluate(dead, Color::white) == 0,
            "bare kings must evaluate as a dead draw");
}

void test_pawn_king_and_piece_terms_are_directional() {
    const ClassicalEvaluator evaluator;
    const int blocked = evaluator.evaluate(
        state_from_fen("4k3/4p3/4P3/8/8/8/8/4K3 w - - 0 1"), Color::white);
    const int free_pawn = evaluator.evaluate(
        state_from_fen("4k3/8/4P3/8/8/8/8/4K3 w - - 0 1"), Color::white);
    require(free_pawn > blocked,
            "a free advanced pawn must outscore a blocked one");

    // Compare unblocked 7th- vs 6th-rank passers so an enemy king on e8 does
    // not blockade the 7th-rank square.
    const int advanced = evaluator.evaluate(
        state_from_fen("7k/4P3/8/8/8/8/8/4K3 w - - 0 1"), Color::white);
    const int initial = evaluator.evaluate(
        state_from_fen("7k/8/4P3/8/8/8/8/4K3 w - - 0 1"), Color::white);
    require(advanced > initial, "a more advanced passed pawn must score higher");

    const int bishop_pair = evaluator.evaluate(
        state_from_fen("4k3/8/8/8/8/8/8/2BBK3 w - - 0 1"), Color::white);
    const int bishop_knight = evaluator.evaluate(
        state_from_fen("4k3/8/8/8/8/8/8/2BNK3 w - - 0 1"), Color::white);
    require(bishop_pair > bishop_knight, "the bishop pair must be rewarded");

    const int blocked_rook = evaluator.evaluate(
        state_from_fen("4k3/8/8/8/8/8/P7/R3K3 w - - 0 1"), Color::white);
    const int semi_open_rook = evaluator.evaluate(
        state_from_fen("4k3/8/8/8/8/8/1P6/R3K3 w - - 0 1"), Color::white);
    require(semi_open_rook > blocked_rook,
            "a rook beside an own pawn must outscore a blocked rook");

    // Middlegame material keeps the tapered king table in its mg regime; in a
    // bare pawn ending a central king is legitimately better.
    const int exposed_king = evaluator.evaluate(
        state_from_fen("rnbqkbnr/pppppppp/8/8/4K3/8/PPPPPPPP/RNBQ1BNR w kq - 0 1"),
        Color::white);
    const int sheltered_king = evaluator.evaluate(
        state_from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w kq - 0 1"),
        Color::white);
    require(sheltered_king > exposed_king,
            "a sheltered castled king must outscore an exposed king (sheltered=" +
                std::to_string(sheltered_king) + " exposed=" +
                std::to_string(exposed_king) + ")");
}

void test_concurrent_evaluation_is_safe_and_stable() {
    const ClassicalEvaluator evaluator;
    const GameState state = state_from_fen(
        "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 1");
    const int expected = evaluator.evaluate(state, Color::white);
    std::atomic<int> mismatches{0};
    std::vector<std::thread> workers;
    workers.reserve(4);
    for (int worker = 0; worker < 4; ++worker) {
        workers.emplace_back([&] {
            for (int repetition = 0; repetition < 100; ++repetition) {
                if (evaluator.evaluate(state, Color::white) != expected) {
                    ++mismatches;
                }
            }
        });
    }
    for (std::thread& worker : workers) {
        worker.join();
    }
    require(mismatches == 0, "concurrent HCE evaluations must be identical");
}

void test_trace_matches_evaluate_across_positions() {
    const ClassicalEvaluator evaluator;
    const std::array<const char*, 6> fens{{
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 b - - 0 7",
        "8/5pk1/7p/3p4/3P4/5PP1/5K2/8 w - - 0 40",
        "8/8/4k3/8/3B4/8/4K3/3b4 w - - 0 1",
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
    }};
    for (const char* fen : fens) {
        const GameState state = state_from_fen(fen);
        const koi::ClassicalEvalTrace tr = evaluator.trace(state);
        const int expected = evaluator.evaluate(state, Color::white);
        require(tr.total_white_cp == expected,
                std::string("trace total_white_cp must match evaluate(white) for ") + fen);
    }
    const koi::ClassicalEvalTrace mid = evaluator.trace(state_from_fen(
        "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 b - - 0 7"));
    require(!mid.insufficient_material && mid.tempo.mg < 0 && mid.phase > 0,
            "active middlegame trace must populate phase, tempo, and non-insufficient flag");
    const koi::ClassicalEvalTrace ins =
        evaluator.trace(state_from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1"));
    require(ins.insufficient_material && !ins.opposite_bishop_draw && ins.total_white_cp == 0,
            "insufficient material trace flag and zero score must be set");
    const koi::ClassicalEvalTrace same_bishops =
        evaluator.trace(state_from_fen("8/8/4k3/8/2b5/8/4K3/3B4 w - - 0 1"));
    require(same_bishops.insufficient_material && !same_bishops.opposite_bishop_draw &&
                same_bishops.total_white_cp == 0,
            "same-colored bishops must report insufficient material");
    const koi::ClassicalEvalTrace opp_bishops =
        evaluator.trace(state_from_fen("8/8/4k3/8/3B4/8/4K3/3b4 w - - 0 1"));
    require(!opp_bishops.insufficient_material && opp_bishops.opposite_bishop_draw,
            "opposite-colored bishops must reach the damping branch rather than insufficient material");
    const koi::ClassicalEvalTrace kn_vs_kn =
        evaluator.trace(state_from_fen("4k3/8/8/8/8/8/3n4/3NK3 w - - 0 1"));
    require(!kn_vs_kn.insufficient_material && !kn_vs_kn.opposite_bishop_draw,
            "KN vs KN must not be treated as insufficient material");
}

void test_opposite_bishops_damping_seventh_rank_rook_and_passer_king_proximity() {
    const ClassicalEvaluator evaluator;

    // 1. Opposite-colored bishop damping: score must be divided by 4 relative to
    // the raw tapered total when each side has only an opposite-colored bishop.
    {
        const GameState opp = state_from_fen("8/8/4k3/8/3B4/8/4K3/3b4 w - - 0 1");
        const koi::ClassicalEvalTrace tr = evaluator.trace(opp);
        require(tr.opposite_bishop_draw && !tr.insufficient_material,
                "opposite-colored bishops must flag opposite_bishop_draw");
        // Verify exact quarter-damping against the tapered total (phase == 2 for two bishops).
        const int tapered_raw =
            (tr.total.mg * tr.phase + tr.total.eg * (24 - tr.phase)) / 24;
        require(tr.total_white_cp == tapered_raw / 4,
                "opposite-colored bishop damping must quarter the tapered total");
    }

    // 2. 7th-rank rook bonus activates when enemy king is on the back rank (or
    // enemy pawns sit on the 7th) vs when enemy king has escaped off the 8th rank.
    {
        const GameState king_back_rank =
            state_from_fen("4k3/R7/8/8/8/8/8/4K3 w - - 0 1");
        const GameState king_seventh_rank =
            state_from_fen("8/R3k3/8/8/8/8/8/4K3 w - - 0 1");
        const koi::ClassicalEvalTrace tr_back = evaluator.trace(king_back_rank);
        const koi::ClassicalEvalTrace tr_escaped = evaluator.trace(king_seventh_rank);
        require(tr_back.piece_terms.eg > tr_escaped.piece_terms.eg,
                "7th-rank rook must earn its endgame bonus when enemy king is trapped on the back rank");
    }

    // 3. Passed-pawn king proximity: own king closer to the passer's advance
    // square helps in the endgame, while enemy king further away also helps,
    // and colour-swapped positions stay exact negations.
    {
        const GameState own_king_near =
            state_from_fen("7k/8/4P3/4K3/8/8/8/8 w - - 0 1");
        const GameState own_king_far =
            state_from_fen("7k/8/4P3/8/8/8/8/K7 w - - 0 1");
        require(evaluator.evaluate(own_king_near, Color::white) >
                    evaluator.evaluate(own_king_far, Color::white),
                "an own king supporting its passed pawn must outscore a distant own king");

        const GameState enemy_king_far =
            state_from_fen("7k/8/2P5/2K5/8/8/8/8 w - - 0 1");
        const GameState enemy_king_near =
            state_from_fen("2k5/8/2P5/2K5/8/8/8/8 w - - 0 1");
        require(evaluator.evaluate(enemy_king_far, Color::white) >
                    evaluator.evaluate(enemy_king_near, Color::white),
                "a distant enemy king must score higher for the passed pawn than a blockading king");

        const GameState mirror_black =
            state_from_fen("8/8/8/8/4k3/4p3/8/7K b - - 0 1");
        require(evaluator.evaluate(own_king_near, Color::white) ==
                    evaluator.evaluate(mirror_black, Color::black),
                "passed-pawn king proximity must remain colour-symmetric");
    }
}

void test_bishop_pair_pawn_penalties_king_shield_and_perspective_antisymmetry() {
    const ClassicalEvaluator evaluator;

    // 1. Bishop pair vs single bishop + knight on an open board.
    {
        const GameState bishop_pair =
            state_from_fen("4k3/ppp2ppp/8/8/8/8/PPP2PPP/2B2BK1 w - - 0 1");
        const GameState bishop_knight =
            state_from_fen("4k3/ppp2ppp/8/8/8/8/PPP2PPP/2B2NK1 w - - 0 1");
        require(evaluator.evaluate(bishop_pair, Color::white) >
                    evaluator.evaluate(bishop_knight, Color::white),
                "bishop pair must outscore bishop + knight on the same open board");
    }

    // 2. Healthy connected pawns beat doubled and isolated pawns.
    {
        const GameState connected =
            state_from_fen("4k3/8/8/8/8/8/3PP3/4K3 w - - 0 1");
        const GameState doubled =
            state_from_fen("4k3/8/8/8/8/4P3/4P3/4K3 w - - 0 1");
        const GameState isolated =
            state_from_fen("4k3/8/8/8/8/8/P6P/4K3 w - - 0 1");
        const koi::ClassicalEvalTrace tr_conn = evaluator.trace(connected);
        const koi::ClassicalEvalTrace tr_dbl = evaluator.trace(doubled);
        const koi::ClassicalEvalTrace tr_iso = evaluator.trace(isolated);
        require(tr_conn.pawns.mg > tr_dbl.pawns.mg &&
                    tr_conn.pawns.eg > tr_dbl.pawns.eg,
                "connected pawns must outscore doubled pawns in both phases");
        require(tr_conn.pawns.mg > tr_iso.pawns.mg,
                "connected pawns must outscore isolated flank pawns in middlegame");
    }

    // 3. Intact pawn shield beats exposed castled king under enemy heavy pieces.
    {
        const GameState shielded =
            state_from_fen("2r1q1k1/ppp2ppp/8/8/8/8/PPP2PPP/2R1Q1K1 w - - 0 1");
        const GameState exposed =
            state_from_fen("2r1q1k1/ppp2ppp/8/8/8/5P2/PPP3P1/2R1Q1K1 w - - 0 1");
        const koi::ClassicalEvalTrace tr_shield = evaluator.trace(shielded);
        const koi::ClassicalEvalTrace tr_exposed = evaluator.trace(exposed);
        require(tr_shield.king_safety.mg > tr_exposed.king_safety.mg,
                "intact kingside pawn shield must score better king safety than a torn shield");
    }

    // 4. Perspective antisymmetry: evaluate(white) == -evaluate(black) across diverse FENs.
    for (const char* fen : {
             "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
             "4rrk1/1pp2pp1/p1np1n1p/4p3/2B1P3/2NP1N1P/PPP2PP1/R2Q1RK1 b - - 0 12",
             "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
         }) {
        const GameState state = state_from_fen(fen);
        require(evaluator.evaluate(state, Color::white) ==
                    -evaluator.evaluate(state, Color::black),
                "ClassicalEvaluator must be strictly antisymmetric across perspectives");
    }
}

void test_open_files_passer_advancement_and_detached_state_parity() {
    const ClassicalEvaluator evaluator;

    // 1. Rook on open file beats semi-open file beats closed file (constant pawn counts).
    {
        const GameState open_file =
            state_from_fen("4k3/p7/8/8/8/8/P7/3RK3 w - - 0 1");
        const GameState semi_open =
            state_from_fen("4k3/3p4/8/8/8/8/P7/3RK3 w - - 0 1");
        const GameState closed_file =
            state_from_fen("4k3/3p4/8/8/8/8/3P4/3RK3 w - - 0 1");
        const koi::ClassicalEvalTrace tr_open = evaluator.trace(open_file);
        const koi::ClassicalEvalTrace tr_semi = evaluator.trace(semi_open);
        const koi::ClassicalEvalTrace tr_closed = evaluator.trace(closed_file);
        require(tr_open.piece_terms.mg > tr_semi.piece_terms.mg &&
                    tr_semi.piece_terms.mg > tr_closed.piece_terms.mg,
                "rook file bonuses must strictly rank open > semi-open > closed");
    }

    // 2. Passed pawn value increases monotonically as it advances toward promotion.
    {
        const GameState rank4 = state_from_fen("7k/8/8/8/3P4/8/8/4K3 w - - 0 1");
        const GameState rank5 = state_from_fen("7k/8/8/3P4/8/8/8/4K3 w - - 0 1");
        const GameState rank6 = state_from_fen("7k/8/3P4/8/8/8/8/4K3 w - - 0 1");
        const int s4 = evaluator.evaluate(rank4, Color::white);
        const int s5 = evaluator.evaluate(rank5, Color::white);
        const int s6 = evaluator.evaluate(rank6, Color::white);
        require(s6 > s5 && s5 > s4,
                "advancing an unobstructed passed pawn must strictly increase evaluation");
    }

    // 3. Detached-mirror GameState evaluates identically to attached GameState.
    for (const char* fen : {
             "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
             "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
             "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1",
         }) {
        GameState attached = state_from_fen(fen);
        GameState detached = attached;
        detached.detach_mirror();
        require(evaluator.evaluate(attached, Color::white) ==
                    evaluator.evaluate(detached, Color::white),
                "detached GameState must produce bit-identical HCE scores");
        require(evaluator.evaluate(attached, Color::black) ==
                    evaluator.evaluate(detached, Color::black),
                "detached GameState must produce bit-identical Black HCE scores");
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<koi::test::TestCase> tests{
        {"startpos symmetric and bounded", test_startpos_is_symmetric_and_bounded},
        {"material advantage sign", test_material_advantage_has_the_expected_sign},
        {"colour-swapped negation", test_color_swapped_positions_are_negations},
        {"bounded and deterministic", test_scores_are_bounded_and_deterministic},
        {"random game evaluations", test_random_game_evaluations_are_bounded_and_symmetric},
        {"pawn structure and tempo directions",
         test_pawn_structure_directions_and_tempo},
        {"endgame fixture invariants", test_endgame_fixture_invariants},
        {"pawn/king/piece directions", test_pawn_king_and_piece_terms_are_directional},
        {"concurrent evaluation", test_concurrent_evaluation_is_safe_and_stable},
        {"trace matches evaluate", test_trace_matches_evaluate_across_positions},
        {"opposite bishops, 7th-rank rook, and passer king proximity",
         test_opposite_bishops_damping_seventh_rank_rook_and_passer_king_proximity},
        {"bishop pair, pawn penalties, king shield, and antisymmetry",
         test_bishop_pair_pawn_penalties_king_shield_and_perspective_antisymmetry},
        {"open files, passer advancement, and detached parity",
         test_open_files_passer_advancement_and_detached_state_parity},
    };
    return koi::test::run_tests(tests, argc, argv);
}
