#include <cmath>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "koi/detail/pgn_reader.hpp"
#include "koi/detail/uci_support.hpp"
#include "koi/elo_estimator.hpp"
#include "koi/game_state.hpp"
#include "koi/move.hpp"
#include "koi/move_annotation.hpp"
#include "koi_test_support.hpp"

namespace {

using koi::Color;
using koi::EloPlySample;
using koi::GameEloEstimate;
using koi::GameState;
using koi::MoveAnnotation;
using koi::MoveAnnotationResult;
using koi::MoveScoreEval;
using koi::test::require;

EloPlySample make_synthetic_sample(const std::uint32_t ply, const Color side,
                                   const int best_cp, const int played_cp,
                                   const std::optional<int> second_best_cp = std::nullopt,
                                   const int depth = 12,
                                   const int phase = 16,
                                   const std::size_t piece_count = 20,
                                   const std::optional<MoveAnnotation> forced_annot = std::nullopt) {
    MoveAnnotationResult r;
    r.ply = ply;
    r.side_to_move = side;
    r.best_eval = MoveScoreEval{best_cp, std::nullopt};
    r.played_eval = MoveScoreEval{played_cp, std::nullopt};
    if (second_best_cp.has_value()) {
        r.second_best_eval = MoveScoreEval{*second_best_cp, std::nullopt};
    }
    r.centipawn_loss = koi::compute_centipawn_loss(r.best_eval, r.played_eval);
    r.win_prob_before = koi::win_probability_from_eval(r.best_eval);
    r.win_prob_after = koi::win_probability_from_eval(r.played_eval);
    r.accuracy_percent = koi::move_accuracy_percent(r.win_prob_before, r.win_prob_after);
    r.depth = depth;

    if (forced_annot.has_value()) {
        r.annotation = *forced_annot;
    } else {
        koi::MoveClassificationInput input;
        input.best_eval = r.best_eval;
        input.played_eval = r.played_eval;
        input.second_best_eval = r.second_best_eval;
        input.legal_move_count = 20;
        r.annotation = koi::classify_move_annotation(input);
    }

    return EloPlySample{r, phase, piece_count};
}

std::vector<EloPlySample> build_uniform_profile_game(
    const Color target_side, const std::size_t num_moves, const int avg_cpl,
    const std::size_t blunders, const std::size_t mistakes,
    const std::size_t inaccuracies) {
    std::vector<EloPlySample> samples;
    samples.reserve(num_moves * 2);
    for (std::size_t i = 0; i < num_moves; ++i) {
        int cpl = avg_cpl;
        if (i < blunders) {
            cpl = 400;
        } else if (i < blunders + mistakes) {
            cpl = 150;
        } else if (i < blunders + mistakes + inaccuracies) {
            cpl = 70;
        }
        const int phase = i < 8 ? 22 : (i < 22 ? 14 : 5);
        const std::size_t pieces = i < 8 ? 30 : (i < 22 ? 20 : 10);
        const std::uint32_t ply = static_cast<std::uint32_t>(i * 2 + (target_side == Color::black ? 1 : 0));
        samples.push_back(make_synthetic_sample(
            ply, target_side, 30, 30 - cpl, -20, 14, phase, pieces));
    }
    return samples;
}

void test_elo_monotonic_across_skill_tiers() {
    const auto engine_samples = build_uniform_profile_game(Color::white, 35, 3, 0, 0, 0);
    const auto gm_samples = build_uniform_profile_game(Color::white, 35, 10, 0, 0, 1);
    const auto master_samples = build_uniform_profile_game(Color::white, 35, 18, 0, 1, 2);
    const auto club_samples = build_uniform_profile_game(Color::white, 35, 32, 1, 2, 4);
    const auto inter_samples = build_uniform_profile_game(Color::white, 35, 55, 2, 4, 5);
    const auto beginner_samples = build_uniform_profile_game(Color::white, 35, 120, 6, 8, 6);

    const int engine_elo = koi::estimate_game_elo(engine_samples).white.elo;
    const int gm_elo = koi::estimate_game_elo(gm_samples).white.elo;
    const int master_elo = koi::estimate_game_elo(master_samples).white.elo;
    const int club_elo = koi::estimate_game_elo(club_samples).white.elo;
    const int inter_elo = koi::estimate_game_elo(inter_samples).white.elo;
    const int beginner_elo = koi::estimate_game_elo(beginner_samples).white.elo;

    require(engine_elo > gm_elo && gm_elo > master_elo &&
                master_elo > club_elo && club_elo > inter_elo &&
                inter_elo > beginner_elo,
            "Elo estimates must increase strictly with move precision");
    require(engine_elo >= 2700, "near-zero-CPL engine play must rate >= 2700 Elo");
    require(gm_elo >= 2400 && gm_elo < engine_elo, "GM play must rate >= 2400 Elo");
    require(beginner_elo <= 1150, "heavy-blunder beginner play must rate <= 1150 Elo");
}

void test_symmetry_book_forced_filtering_and_edge_cases() {
    const auto empty_est = koi::estimate_game_elo(std::span<const EloPlySample>{});
    require(empty_est.white.elo == 1500 && empty_est.black.elo == 1500 &&
                empty_est.white.uncertainty >= 500 && empty_est.black.uncertainty >= 500,
            "zero-move input must return neutral prior 1500 with wide uncertainty");

    std::vector<EloPlySample> symmetric;
    for (std::uint32_t p = 0; p < 30; ++p) {
        const Color side = (p % 2 == 0) ? Color::white : Color::black;
        const MoveAnnotation forced =
            (p < 6) ? MoveAnnotation::book :
            (p == 10 || p == 11 ? MoveAnnotation::forced : MoveAnnotation::good);
        const int cpl = (forced == MoveAnnotation::book || forced == MoveAnnotation::forced) ? 0 : 25;
        symmetric.push_back(make_synthetic_sample(
            p, side, 20, 20 - cpl, -10, 12, 16, 20, forced));
    }
    const GameEloEstimate sym_est = koi::estimate_game_elo(symmetric);
    require(sym_est.white.elo == sym_est.black.elo &&
                sym_est.white.total_moves == 15 && sym_est.white.analyzed_moves == 11,
            "equal play quality must yield identical White/Black Elo and exclude book/forced plies");

    // A single catastrophic mate blunder must be capped cleanly (no NaN / negative Elo).
    std::vector<EloPlySample> single_blunder = {
        make_synthetic_sample(16, Color::white, 100'000, -100'000, 0, 12, 12, 16, MoveAnnotation::blunder),
    };
    const GameEloEstimate blunder_est = koi::estimate_game_elo(single_blunder);
    require(blunder_est.white.elo >= 400 && blunder_est.white.elo <= 3400 &&
                blunder_est.white.elo_low <= blunder_est.white.elo &&
                blunder_est.white.elo <= blunder_est.white.elo_high &&
                blunder_est.white.trimmed_acpl <= 500.0,
            "single mate blunder must remain finite, clamped, and CPL-capped");

    // Extreme INT_MIN mate values and non-finite accuracy/win-probability inputs must not UB or NaN.
    const int min_mate_cpl = koi::compute_centipawn_loss(
        MoveScoreEval{0, 1}, MoveScoreEval{0, std::numeric_limits<int>::min()});
    require(min_mate_cpl > 0, "INT_MIN mate distance must compute finite positive CPL");
    const double nan_acc = koi::move_accuracy_percent(
        std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity());
    require(std::isfinite(nan_acc) && nan_acc >= 0.0 && nan_acc <= 100.0,
            "non-finite win probabilities must clamp to finite accuracy");
    EloPlySample nan_sample = make_synthetic_sample(16, Color::white, 20, 20);
    nan_sample.annotation.win_prob_before = std::numeric_limits<double>::quiet_NaN();
    nan_sample.annotation.win_prob_after = std::numeric_limits<double>::quiet_NaN();
    nan_sample.annotation.accuracy_percent = std::numeric_limits<double>::quiet_NaN();
    const GameEloEstimate nan_est = koi::estimate_game_elo(std::span<const EloPlySample>{&nan_sample, 1});
    require(nan_est.white.elo >= 400 && nan_est.white.elo <= 3400 &&
                std::isfinite(nan_est.white.weighted_accuracy) &&
                std::isfinite(nan_est.white.raw_accuracy),
            "non-finite synthetic Elo sample fields must produce finite clamped estimates");

    // Uncertainty must narrow strictly as analyzed sample size grows.
    const auto short_samples = build_uniform_profile_game(Color::white, 4, 15, 0, 0, 0);
    const auto long_samples = build_uniform_profile_game(Color::white, 36, 15, 0, 0, 0);
    const GameEloEstimate short_est = koi::estimate_game_elo(short_samples);
    const GameEloEstimate long_est = koi::estimate_game_elo(long_samples);
    require(long_est.white.uncertainty < short_est.white.uncertainty,
            "uncertainty interval must narrow with more analyzed moves");
}

void test_sharpness_and_decidedness_weighting() {
    // Same error in a balanced sharp position must hurt more than in an already +1200 cp won position.
    std::vector<EloPlySample> balanced_err;
    std::vector<EloPlySample> decided_err;
    for (int i = 0; i < 10; ++i) {
        balanced_err.push_back(make_synthetic_sample(
            static_cast<std::uint32_t>(20 + i * 2), Color::white, 20, i == 0 ? -80 : 20, -120));
        decided_err.push_back(make_synthetic_sample(
            static_cast<std::uint32_t>(20 + i * 2), Color::white, i == 0 ? 1200 : 20,
            i == 0 ? 900 : 20, i == 0 ? 850 : 15));
    }
    const GameEloEstimate bal = koi::estimate_game_elo(balanced_err);
    const GameEloEstimate dec = koi::estimate_game_elo(decided_err);
    require(bal.white.elo < dec.white.elo,
            "errors in balanced sharp positions must weigh more heavily than noise in +1200 cp positions");
}

void test_pgn_reader_and_elo_arg_parser() {
    const std::filesystem::path fixture =
        koi::test::fixture_path("games/2026-09-05-koi-vs-stockfish-19.pgn");
    const auto parsed_file = koi::detail::parse_pgn_file(fixture);
    require(parsed_file.has_value() && parsed_file->size() == 1,
            "Stockfish 19 PGN fixture must parse cleanly as 1 game");
    const auto& game = parsed_file->front();
    require(game.white == "Koi Engine" && game.black == "Stockfish 19" &&
                game.result == "0-1" && game.moves.size() == 80,
            "Stockfish 19 PGN headers and 80-ply move sequence (with comments/RAV/glyphs) must parse");

    const std::string multi_pgn =
        "\xEF\xBB\xBF"
        "[Event \"Custom FEN\"]\n"
        "[SetUp \"1\"]\n"
        "[FEN \"4k3/8/8/8/8/8/4P3/4K3 w - - 0 1\"]\n"
        "1. e4 $1 (1. Kd2 Kd7) {central advance} 1...Kd7 2. e5! 1-0\n\n"
        "[Event \"Compact\"]\n"
        "1.e4 e5 2.Nf3 Nc6 *\n";
    const auto parsed_multi = koi::detail::parse_pgn_text(multi_pgn);
    require(parsed_multi.has_value() && parsed_multi->size() == 2,
            "BOM, [FEN], NAG, nested variation, and multi-game compact PGN must parse");
    require((*parsed_multi)[0].moves.size() == 3 &&
                (*parsed_multi)[0].initial_position.fen() == "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
            "custom [FEN] PGN initial position and move count mismatch");
    require((*parsed_multi)[1].moves.size() == 4,
            "compact second PGN game move count mismatch");

    const auto parsed_adjacent =
        koi::detail::parse_pgn_text("1.e4 e5[Event \"Adjacent\"]\n1.d4 d5\n");
    require(parsed_adjacent.has_value() && parsed_adjacent->size() == 2 &&
                (*parsed_adjacent)[0].moves.size() == 2 &&
                (*parsed_adjacent)[1].moves.size() == 2,
            "adjacent PGN tag bracket after a move must start a new game cleanly");

    require(!koi::detail::parse_pgn_text("1. e4 e5 2. Qh5? Ke9").has_value(),
            "illegal PGN move must be rejected");
    require(!koi::detail::parse_pgn_text("").has_value(),
            "empty PGN input must be rejected");

    const auto missing_unicode_pgn = koi::detail::parse_pgn_file(
        std::filesystem::path(u8"missing-\u00e9-\u65e5\u672c-\U0001F600.pgn"));
    require(!missing_unicode_pgn.has_value() &&
                missing_unicode_pgn.error().find("PGN file not found") != std::string::npos,
            "missing non-ASCII Unicode PGN path must return an error without throwing");

    koi::detail::ParsedEloArgs elo_args;
    std::string err;
    require(koi::detail::parse_elo_command_args(
                "depth 12 engine \"C:\\Chess\\Stockfish 19\\sf19.exe\"", elo_args, err) &&
                elo_args.limits.depth == std::optional<int>(12) &&
                elo_args.engine_path == std::optional<std::string>("C:\\Chess\\Stockfish 19\\sf19.exe"),
            "quoted Windows engine path with spaces must parse cleanly");
    require(koi::detail::parse_elo_command_args(
                "engine /Users/a b/sf19 movetime 50", elo_args, err) &&
                elo_args.limits.movetime == std::optional<std::chrono::milliseconds>(std::chrono::milliseconds{50}) &&
                elo_args.engine_path == std::optional<std::string>("/Users/a b/sf19"),
            "unquoted engine path with spaces followed by limit keyword must parse cleanly");
    require(!koi::detail::parse_elo_command_args("nodes 0", elo_args, err),
            "nodes 0 must fail validation");
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<koi::test::TestCase> tests{
        {"Elo estimator monotonicity across tiers", test_elo_monotonic_across_skill_tiers},
        {"Elo symmetry, book/forced filtering, and edge cases",
         test_symmetry_book_forced_filtering_and_edge_cases},
        {"Elo sharpness and decidedness weighting", test_sharpness_and_decidedness_weighting},
        {"PGN reader and Elo argument parser", test_pgn_reader_and_elo_arg_parser},
    };
    return koi::test::run_tests(tests, argc, argv);
}
