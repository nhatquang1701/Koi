#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "koi/game_state.hpp"

#include "koi_test_support.hpp"

#ifdef CHESS_HPP
#error "Public Koi rules headers must not include chess.hpp"
#endif

#include "koi/detail/attack_tables.hpp"
#include "koi/detail/fen_validation.hpp"

namespace {

using koi::GameState;
using koi::Move;
using koi::Promotion;
using koi::Square;

constexpr std::string_view kInitialFen =
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

using koi::test::require;

Move require_move(std::string_view uci) {
    return koi::test::require_value(Move::parse_uci(uci), "test move must parse");
}

void test_move_uses_koi_coordinates_and_formats_uci() {
    const auto from = Square::parse("e2");
    const auto to = Square::parse("e4");
    require(from.has_value() && to.has_value(), "coordinate fixtures must parse");

    const Move move(*from, *to);
    require(move.from() == *from && move.to() == *to, "move must retain Koi square coordinates");
    require(move.promotion() == Promotion::none, "ordinary move must have no promotion");
    require(move.uci() == "e2e4", "move must format coordinate UCI without a library move");
    require(Move::parse_uci("e7e8q") == Move(*Square::parse("e7"), *Square::parse("e8"), Promotion::queen),
            "move parser must retain promotion in Koi-owned data");
}

void test_fen_constructs_a_game_state() {
    const auto state = GameState::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    require(state.has_value(), "valid FEN must construct a GameState");
    require(state->fen() == "4k3/8/8/8/8/8/8/4K3 w - - 0 1", "GameState must preserve valid FEN");
}

void test_strict_fen_rejects_impossible_material_and_check_state() {
    const auto too_many_pawns = GameState::from_fen(
        "4k3/8/8/8/P7/PPPPPPPP/8/4K3 w - - 0 1");
    require(!too_many_pawns.has_value(),
            "production FEN parsing must reject more than eight pawns for one side");

    const auto too_many_pieces = GameState::from_fen(
        "4k3/8/8/8/8/N7/PPPPPPPP/RNBQKBNR w - - 0 1");
    require(!too_many_pieces.has_value(),
            "production FEN parsing must reject more than sixteen pieces for one side");

    const auto both_kings_in_check = GameState::from_fen(
        "k7/8/7r/8/8/8/R7/7K w - - 0 1");
    require(!both_kings_in_check.has_value(),
            "production FEN parsing must reject simultaneous check on both kings");

    const auto promoted_material = GameState::from_fen(
        "4k3/8/8/8/8/8/PPPPPPPP/RNBQKBNQ w - - 0 1");
    require(promoted_material.has_value(),
            "legal promoted-material positions within per-side limits must remain valid");
}

void test_game_state_exposes_legal_special_moves() {
    const auto castling = GameState::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
    const auto en_passant = GameState::from_fen("rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 2");
    const auto promotion = GameState::from_fen("4k3/P7/8/8/8/8/8/4K3 w - - 0 1");

    require(castling && castling->is_legal(require_move("e1g1")), "castling must remain a legal Koi move");
    require(en_passant && en_passant->is_legal(require_move("d5e6")),
            "en passant must remain a legal Koi move");
    require(promotion && promotion->is_legal(require_move("a7a8q")),
            "promotion must remain a legal Koi move");
}

void test_special_move_conversion_round_trips_without_uci_translation() {
    struct Fixture {
        std::string_view fen;
        std::string_view move;
        std::string_view after;
    };
    constexpr Fixture fixtures[] = {
        {"r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1",
         "r3k2r/8/8/8/8/8/8/R4RK1 b kq - 1 1"},
        {"rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 2", "d5e6",
         "rnbqkbnr/pppp1ppp/4P3/8/8/8/PPP1PPPP/RNBQKBNR b KQkq - 0 2"},
        {"4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q",
         "Q3k3/8/8/8/8/8/8/4K3 b - - 0 1"},
    };

    for (const Fixture& fixture : fixtures) {
        const auto parsed = GameState::from_fen(fixture.fen);
        require(parsed.has_value(), "special-move fixture FEN must be valid");
        GameState state = *parsed;
        require(state.make_move(require_move(fixture.move)),
                "special move must convert and apply as a legal native move");
        require(state.fen() == fixture.after, "special move conversion must preserve native board semantics");
        require(state.unmake_move(), "special move must have an undo record");
        require(state.fen() == fixture.fen, "special move conversion must round-trip the original position");
    }
}

void test_move_metadata_identifies_special_moves_and_checks() {
    const auto castling = GameState::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
    const auto en_passant = GameState::from_fen("rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 2");
    const auto promotion = GameState::from_fen("4k3/P7/8/8/8/8/8/4K3 w - - 0 1");
    const auto checking = GameState::from_fen("4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1");

    require(castling && en_passant && promotion && checking, "metadata fixture FENs must be valid");
    const auto castle = castling->describe_move(require_move("e1g1"));
    const auto ep = en_passant->describe_move(require_move("d5e6"));
    const auto promote = promotion->describe_move(require_move("a7a8q"));
    const auto check = checking->describe_move(require_move("e2e7"));

    require(castle.has_value() && castle->kind == koi::MoveKind::castling,
            "metadata must identify castling");
    require(ep.has_value() && ep->kind == koi::MoveKind::en_passant &&
                ep->captured_piece == koi::PieceType::pawn,
            "metadata must identify en-passant captures");
    require(promote.has_value() && promote->kind == koi::MoveKind::promotion,
            "metadata must identify promotions");
    require(check.has_value() && check->gives_check,
            "metadata must identify direct checking moves");
}

void test_batch_move_metadata_matches_individual_descriptions() {
    const auto state = GameState::from_fen(
        "r3k2r/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/R3K2R w KQkq e6 0 2");
    require(state.has_value(), "batch metadata fixture must be valid");

    const std::vector<koi::MoveMetadata> batch = state->legal_moves_with_metadata();
    const std::vector<Move> legal = state->legal_moves();
    require(batch.size() == legal.size(),
            "batch metadata must contain exactly one entry per legal move");

    koi::MoveMetadataList fixed_batch;
    state->legal_moves_with_metadata(fixed_batch);
    require(fixed_batch.size() == batch.size(),
            "fixed-capacity metadata storage must contain the complete legal list");

    for (const koi::MoveMetadata& metadata : batch) {
        const auto individual = state->describe_move(metadata.move);
        require(individual.has_value(), "batch metadata move must remain legal");
        require(individual->moving_piece == metadata.moving_piece &&
                    individual->captured_piece == metadata.captured_piece &&
                    individual->kind == metadata.kind &&
                    individual->gives_check == metadata.gives_check,
                    "batch metadata must match the individual move description");
    }
    for (std::size_t index = 0; index < batch.size(); ++index) {
        require(fixed_batch[index].move == batch[index].move &&
                    fixed_batch[index].kind == batch[index].kind &&
                    fixed_batch[index].gives_check == batch[index].gives_check,
                "fixed-capacity metadata storage must preserve generated move order");
    }
}

void test_search_metadata_path_can_skip_check_analysis() {
    const auto state = GameState::from_fen("k7/8/8/8/8/8/4Q3/4K3 w - - 0 1");
    require(state.has_value(), "search metadata fixture must be valid");

    koi::MoveMetadataList metadata;
    state->legal_moves_with_metadata(metadata, false);
    const auto checking_move = require_move("e2e8");
    const auto found = std::find_if(metadata.begin(), metadata.end(),
                                    [&checking_move](const koi::MoveMetadata& candidate) {
                                        return candidate.move == checking_move;
                                    });
    require(found != metadata.end() && !found->gives_check,
            "the search metadata path must preserve moves without computing check flags");
}

void test_generated_move_application_preserves_special_move_semantics() {
    struct Fixture {
        std::string_view fen;
        std::string_view move;
        std::string_view after;
    };
    constexpr Fixture fixtures[] = {
        {"r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1",
         "r3k2r/8/8/8/8/8/8/R4RK1 b kq - 1 1"},
        {"rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 2", "d5e6",
         "rnbqkbnr/pppp1ppp/4P3/8/8/8/PPP1PPPP/RNBQKBNR b KQkq - 0 2"},
        {"4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q",
         "Q3k3/8/8/8/8/8/8/4K3 b - - 0 1"},
    };

    for (const Fixture& fixture : fixtures) {
        const auto parsed = GameState::from_fen(fixture.fen);
        require(parsed.has_value(), "generated-move fixture must be valid");
        GameState state = *parsed;
        const auto wanted = require_move(fixture.move);
        const auto metadata = state.legal_moves_with_metadata();
        const auto selected = std::find_if(metadata.begin(), metadata.end(),
                                           [&wanted](const koi::MoveMetadata& candidate) {
                                               return candidate.move == wanted;
                                           });
        require(selected != metadata.end(), "fixture move must be in the generated legal list");
        require(state.make_legal_move(*selected), "a generated legal move must be applicable");
        require(state.fen() == fixture.after,
                "generated move application must preserve native special-move semantics");
        require(state.unmake_move(), "generated move must have an undo record");
        require(state.fen() == fixture.fen, "unmaking a generated move must restore the original position");
    }
}

void test_every_generated_move_can_use_the_fast_application_path() {
    const auto parsed = GameState::from_fen("4k3/8/8/3q4/4Q3/8/8/4K3 w - - 0 1");
    require(parsed.has_value(), "fast-application fixture must be valid");
    GameState state = *parsed;
    const std::string original_fen = state.fen();
    const std::uint64_t original_key = state.position_key();

    const auto metadata = state.legal_moves_with_metadata();
    require(!metadata.empty(), "fast-application fixture must have legal moves");
    for (const koi::MoveMetadata& candidate : metadata) {
        require(state.is_legal(candidate.move),
                "the metadata batch must contain only moves accepted as legal");
        require(state.make_legal_move(candidate), "every generated move must be fast-applicable");
        require(state.unmake_move(), "every fast-applied move must be undoable");
        require(state.fen() == original_fen && state.position_key() == original_key,
                "fast application must restore the complete source position");
    }
}

void test_draw_rule_view_separates_draws_from_move_exhaustion() {
    const GameState start = GameState::startpos();
    const auto dead_material = GameState::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    const auto fifty_move = GameState::from_fen("4k3/8/8/8/8/8/8/R3K3 w - - 100 1");

    require(!start.is_draw_by_rule(), "the starting position must not be a draw by rule");
    require(dead_material.has_value() && dead_material->is_draw_by_rule(),
            "insufficient material must be reported as a draw by rule");
    require(fifty_move.has_value() && !fifty_move->legal_moves().empty() &&
                fifty_move->is_draw_by_rule(),
            "a legal position at the fifty-move threshold must be a draw by rule");
}

void test_non_pawn_material_view_is_available_for_search_safety_checks() {
    const GameState start = GameState::startpos();
    const auto pawn_only = GameState::from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1");
    require(pawn_only.has_value(), "non-pawn material fixture must be valid");
    require(start.has_non_pawn_material(koi::Color::white) &&
                start.has_non_pawn_material(koi::Color::black),
            "the starting position must have non-pawn material for both sides");
    require(!pawn_only->has_non_pawn_material(koi::Color::white) &&
                !pawn_only->has_non_pawn_material(koi::Color::black),
            "a king-and-pawn position must not report non-pawn material");
}

void test_tactical_move_generation_excludes_quiet_moves_but_keeps_checks() {
    const auto capture_state = GameState::from_fen("k7/8/8/3q4/4Q3/8/8/4K3 w - - 0 1");
    require(capture_state.has_value(), "tactical capture fixture must be valid");

    koi::MoveMetadataList tactical;
    const bool has_legal_move = capture_state->legal_tactical_moves_with_metadata(tactical);
    require(has_legal_move && !tactical.empty(),
            "tactical generation must report legal forcing moves");
    require(tactical.size() < capture_state->legal_moves().size(),
            "tactical generation must exclude quiet legal moves");
    for (const koi::MoveMetadata& metadata : tactical) {
        require(metadata.is_capture() || metadata.move.promotion() != koi::Promotion::none ||
                    metadata.gives_check,
                "tactical generation must contain only captures, promotions, or checks");
    }

    const auto check_state = GameState::from_fen("k7/8/8/8/8/8/4Q3/4K3 w - - 0 1");
    require(check_state.has_value(), "tactical check fixture must be valid");
    tactical.clear();
    (void)check_state->legal_tactical_moves_with_metadata(tactical);
    const auto checking_move = require_move("e2e8");
    const auto checking = std::find_if(tactical.begin(), tactical.end(),
                                       [&checking_move](const koi::MoveMetadata& metadata) {
                                           return metadata.move == checking_move;
                                       });
    require(checking != tactical.end() && checking->gives_check,
            "tactical generation must retain quiet checking moves");
}

void test_position_features_expose_symmetric_board_attacks_and_mobility() {
    const GameState state = GameState::startpos();
    const koi::PositionFeatures features = state.position_features();

    require(features.side_to_move == koi::Color::white, "features must retain the side to move");
    require(features.board[Square::parse("e1")->index()].type == koi::PieceType::king,
            "features must expose the board without native library types");
    require(features.king_squares[0] == *Square::parse("e1") &&
                features.king_squares[1] == *Square::parse("e8"),
            "features must expose both king squares");
    require(features.attacked_squares[0] != 0 && features.attacked_squares[1] != 0,
            "features must expose attacks for both colors");
    require(features.mobility[0] > 0 && features.mobility[1] > 0,
            "features must expose nonzero mobility for both colors");
}

void test_make_and_unmake_restore_fen_and_key() {
    GameState state = GameState::startpos();
    const std::string original_fen = state.fen();
    const std::uint64_t original_key = state.position_key();

    require(state.make_move(require_move("e2e4")), "legal move must be made");
    require(state.unmake_move(), "made move must be unmade");
    require(state.fen() == original_fen, "unmake must restore the original FEN");
    require(state.position_key() == original_key, "unmake must restore the original position key");
}

void test_null_move_round_trips_side_fen_and_key() {
    GameState state = GameState::startpos();
    const std::string original_fen = state.fen();
    const std::uint64_t original_key = state.position_key();

    require(state.make_null_move(), "a legal search null move must be applicable");
    require(state.side_to_move() == koi::Color::black, "a null move must switch the side to move");
    require(state.unmake_null_move(), "a null move must be undoable");
    require(state.fen() == original_fen && state.position_key() == original_key &&
                state.side_to_move() == koi::Color::white,
            "unmaking a null move must restore the complete position");
    require(!state.unmake_null_move(), "an empty null-move history must be rejected");
}

void test_null_move_incremental_key_matches_a_fresh_parse() {
    struct Fixture {
        std::string_view fen;
        std::string_view expected_after;
        koi::Color side_after;
    };
    constexpr Fixture fixtures[] = {
        {"r3k2r/ppp2ppp/2n1bn2/3qp3/3P4/2NB1N2/PPP2PPP/R2Q1RK1 w kq - 10 9",
         "r3k2r/ppp2ppp/2n1bn2/3qp3/3P4/2NB1N2/PPP2PPP/R2Q1RK1 b kq - 10 9", koi::Color::black},
        {"4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2",
         "4k3/8/8/3pP3/8/8/8/4K3 b - - 0 2", koi::Color::black},
        {"4r1k1/8/8/3pP3/8/8/8/4K3 w - d6 0 2",
         "4r1k1/8/8/3pP3/8/8/8/4K3 b - - 0 2", koi::Color::black},
        {"4k3/8/3p4/8/4Pp2/8/8/4K3 b - e3 0 9",
         "4k3/8/3p4/8/4Pp2/8/8/4K3 w - - 0 10", koi::Color::white},
    };

    for (const Fixture& fixture : fixtures) {
        const auto parsed = GameState::from_fen(fixture.fen);
        require(parsed.has_value(), "null-move key fixture FEN must parse");
        GameState state = *parsed;
        require(state.make_null_move(), "a fixture must accept a null move");

        const auto after = GameState::from_fen(fixture.expected_after);
        require(after.has_value(), "null-move expected FEN must parse");
        require(state.fen() == fixture.expected_after,
                "a null move must emit the expected FEN");
        require(state.side_to_move() == fixture.side_after,
                "a null move must flip the side to move");
        require(state.position_key() == after->position_key(),
                "the null-move key must match a fresh parse of the resulting FEN");
    }
}

void test_rejected_king_move_leaves_state_unchanged() {
    const auto parsed = GameState::from_fen("4r2k/8/8/8/8/8/8/4K3 w - - 0 1");
    require(parsed.has_value(), "rejected-move fixture must construct");
    GameState state = *parsed;
    const std::string original_fen = state.fen();
    const std::uint64_t original_key = state.position_key();

    require(!state.make_move(require_move("e1e2")),
            "a king move that remains on the checking rook file must be rejected");
    require(state.fen() == original_fen, "a rejected move must preserve FEN");
    require(state.position_key() == original_key,
            "a rejected move must preserve the position key");
    require(!state.unmake_move(), "a rejected move must not add an undo entry");
}

void test_start_position_has_twenty_legal_moves() {
    const GameState state = GameState::startpos();
    require(state.fen() == kInitialFen, "startpos must use the standard initial FEN");
    require(state.legal_moves().size() == 20, "startpos must expose exactly twenty legal moves");
}

void test_legal_move_existence_matches_the_legal_move_list() {
    // Checkmate, stalemate, pins, en passant, checks, promotion, and
    // castling: positions where the pseudo-legal list and the legal list
    // differ, so the existence probe must agree with the full legal list.
    constexpr std::string_view fixtures[] = {
        "4R1k1/6pp/8/8/8/8/8/6K1 b - - 0 1",                            // checkmate
        "k7/8/1Q6/8/8/8/8/K7 b - - 0 1",                                // stalemate
        "4k3/8/8/8/8/4r3/4N3/4K3 w - - 0 1",                            // pinned knight
        "rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 2",  // en passant
        "4r1k1/8/8/3pP3/8/8/8/4K3 w - d6 0 2",                          // pinned en passant
        "4k3/8/8/8/8/8/4r3/4K3 w - - 0 1",                              // in check
        "4k3/8/8/8/1b6/8/8/R3K3 w Q - 0 1",                             // check to be blocked
        "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",                               // promotion
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",                         // castling
        "r3k2r/ppp2ppp/2n1bn2/3qp3/3P4/2NB1N2/PPP2PPP/R2Q1RK1 w kq - 10 9",  // middlegame
    };
    for (const std::string_view fen : fixtures) {
        const auto parsed = GameState::from_fen(fen);
        require(parsed.has_value(), "legal-move existence fixture FEN must be valid");
        const std::vector<Move> legal = parsed->legal_moves();
        require(parsed->has_legal_move() == !legal.empty(),
                "has_legal_move must agree with the full legal list on fixture FENs");
    }

    // Deterministic seeded playouts: the equality must hold at every visited
    // position, including quiet positions whose first legal candidate sits
    // late in the pseudo-legal list.
    std::mt19937 random(0x5eed1e5u);
    for (int game = 0; game < 4; ++game) {
        GameState state = GameState::startpos();
        for (int ply = 0; ply < 256; ++ply) {
            const std::vector<Move> legal = state.legal_moves();
            require(state.has_legal_move() == !legal.empty(),
                    "has_legal_move must agree with the full legal list at every playout position");
            if (legal.empty() || state.is_draw_by_rule()) {
                break;
            }
            // Plain modulo keeps the playout identical across standard
            // libraries; the distribution bias is irrelevant for coverage.
            require(state.make_move(legal[random() % legal.size()]),
                    "a move from the legal list must be applicable");
        }
    }
}

// ---------------------------------------------------------------------------
// Move-emission order oracle: an independent mailbox generator rebuilt only
// through GameState's public accessors.  It mirrors Position::generate_pseudo's
// emission conditions (piece walk order, ray directions, promotion order,
// castling gates, tactical-only filtering) and re-derives legality by playing
// each candidate on a private board copy.  It shares no code with the native
// generator, so the upcoming bitboard ray-table rewrite must leave
// legal_moves_into and legal_tactical_moves_into element-for-element identical.
// ---------------------------------------------------------------------------

namespace reference {

using koi::Color;
using koi::Move;
using koi::opposite;
using koi::Piece;
using koi::PieceType;
using koi::Promotion;
using koi::Square;

constexpr int kInvalidSquare = 64;

struct Snapshot {
    std::array<Piece, 64> board{};
    Color side = Color::white;
    std::uint8_t castling = 0;
    int en_passant = kInvalidSquare;
    std::array<int, 2> king_square{kInvalidSquare, kInvalidSquare};
};

constexpr Square square_from(int index) noexcept {
    return Square::from_index(static_cast<std::uint8_t>(index));
}

Snapshot capture(const koi::GameState& state) noexcept {
    Snapshot snapshot;
    state.copy_board_to(snapshot.board);
    snapshot.side = state.side_to_move();
    snapshot.castling = state.castling_rights();
    const Square en_passant = state.en_passant_square();
    if (en_passant.index() < Square::kInvalid) {
        snapshot.en_passant = static_cast<int>(en_passant.index());
    }
    for (const Color color : {Color::white, Color::black}) {
        const std::uint64_t king = state.piece_bitboard(PieceType::king, color);
        if (king != 0) {
            snapshot.king_square[color == Color::white ? 0 : 1] =
                static_cast<int>(std::countr_zero(king));
        }
    }
    return snapshot;
}

// Mailbox attack scan rebuilt from the snapshot (the same deliberately
// independent pattern as the SEE test's `reference` namespace).
bool square_attacked(const Snapshot& snapshot, int target, Color attacker) noexcept {
    if (target < 0 || target >= 64) {
        return false;
    }
    const std::array<Piece, 64>& board = snapshot.board;
    const int target_file = target & 7;
    const int target_rank = target >> 3;
    const auto has_piece = [&board, attacker](int square, PieceType type) noexcept {
        if (square < 0 || square >= 64) {
            return false;
        }
        const Piece piece = board[static_cast<std::size_t>(square)];
        return piece.color == attacker && piece.type == type;
    };

    const int pawn_rank = target_rank - (attacker == Color::white ? 1 : -1);
    if (pawn_rank >= 0 && pawn_rank < 8) {
        if ((target_file > 0 && has_piece((pawn_rank << 3) + target_file - 1, PieceType::pawn)) ||
            (target_file < 7 && has_piece((pawn_rank << 3) + target_file + 1, PieceType::pawn))) {
            return true;
        }
    }

    constexpr int knight_directions[8][2] = {
        {1, 2}, {2, 1}, {2, -1}, {1, -2},
        {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2},
    };
    for (const auto& direction : knight_directions) {
        const int file = target_file + direction[0];
        const int rank = target_rank + direction[1];
        if (file >= 0 && file < 8 && rank >= 0 && rank < 8 &&
            has_piece((rank << 3) + file, PieceType::knight)) {
            return true;
        }
    }

    for (int file = target_file - 1; file <= target_file + 1; ++file) {
        for (int rank = target_rank - 1; rank <= target_rank + 1; ++rank) {
            if ((file == target_file && rank == target_rank) ||
                file < 0 || file >= 8 || rank < 0 || rank >= 8) {
                continue;
            }
            if (has_piece((rank << 3) + file, PieceType::king)) {
                return true;
            }
        }
    }

    constexpr int directions[8][2] = {
        {1, 0}, {-1, 0}, {0, 1}, {0, -1},
        {1, 1}, {1, -1}, {-1, 1}, {-1, -1},
    };
    for (int direction = 0; direction < 8; ++direction) {
        const bool diagonal = direction >= 4;
        int file = target_file + directions[direction][0];
        int rank = target_rank + directions[direction][1];
        while (file >= 0 && file < 8 && rank >= 0 && rank < 8) {
            const Piece piece = board[static_cast<std::size_t>((rank << 3) + file)];
            if (!piece.empty()) {
                if (piece.color == attacker &&
                    ((diagonal && (piece.type == PieceType::bishop || piece.type == PieceType::queen)) ||
                     (!diagonal && (piece.type == PieceType::rook || piece.type == PieceType::queen)))) {
                    return true;
                }
                break;
            }
            file += directions[direction][0];
            rank += directions[direction][1];
        }
    }
    return false;
}

// Position::safe_king_step: move the king onto the transit square with the
// rook still home, then ask whether the transit square is attacked.
bool king_step_is_safe(const Snapshot& snapshot, int from, int to, Color side) noexcept {
    Snapshot trial = snapshot;
    trial.board[static_cast<std::size_t>(to)] = trial.board[static_cast<std::size_t>(from)];
    trial.board[static_cast<std::size_t>(from)] = {};
    return !square_attacked(trial, to, opposite(side));
}

constexpr PieceType promotion_piece(Promotion promotion) noexcept {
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
        return PieceType::none;
    }
    return PieceType::none;
}

// Position::push with the same guards: skip the board edge, own pieces, and
// king captures; expand a pawn reaching the promotion rank in queen, rook,
// bishop, knight order.
void emit_push(std::vector<Move>& moves, const Snapshot& snapshot, int from, int to) {
    if (to < 0 || to >= 64) {
        return;
    }
    const Piece target = snapshot.board[static_cast<std::size_t>(to)];
    if (!target.empty() && target.color == snapshot.side) {
        return;
    }
    if (target.type == PieceType::king) {
        return;
    }
    const Piece moving = snapshot.board[static_cast<std::size_t>(from)];
    const int promotion_rank = moving.color == Color::white ? 7 : 0;
    if (moving.type == PieceType::pawn && (to >> 3) == promotion_rank) {
        moves.emplace_back(square_from(from), square_from(to), Promotion::queen);
        moves.emplace_back(square_from(from), square_from(to), Promotion::rook);
        moves.emplace_back(square_from(from), square_from(to), Promotion::bishop);
        moves.emplace_back(square_from(from), square_from(to), Promotion::knight);
        return;
    }
    moves.emplace_back(square_from(from), square_from(to));
}

// Position::generate_pseudo over the snapshot: pieces in ascending square
// order, the production step/ray direction tables verbatim, and castling only
// in the full mode with the king-side gate before the queen-side gate.
void emit_pseudo(const Snapshot& snapshot, bool tactical_only, std::vector<Move>& moves) {
    const Color side = snapshot.side;
    for (int from = 0; from < 64; ++from) {
        const Piece piece = snapshot.board[static_cast<std::size_t>(from)];
        if (piece.empty() || piece.color != side) {
            continue;
        }
        const int file = from & 7;
        const int rank = from >> 3;
        if (piece.type == PieceType::pawn) {
            const int direction = side == Color::white ? 1 : -1;
            const int one = from + direction * 8;
            if (one >= 0 && one < 64) {
                const Piece one_target = snapshot.board[static_cast<std::size_t>(one)];
                if (one_target.empty()) {
                    if (!tactical_only) {
                        emit_push(moves, snapshot, from, one);
                        const int two = from + direction * 16;
                        const int start_rank = side == Color::white ? 1 : 6;
                        if (rank == start_rank &&
                            snapshot.board[static_cast<std::size_t>(two)].empty()) {
                            moves.emplace_back(square_from(from), square_from(two));
                        }
                    } else {
                        const int promotion_rank = side == Color::white ? 7 : 0;
                        if ((one >> 3) == promotion_rank) {
                            emit_push(moves, snapshot, from, one);
                        }
                    }
                }
            }
            for (const int file_delta : {-1, 1}) {
                const int target_file = file + file_delta;
                const int target_rank = rank + direction;
                if (target_file < 0 || target_file >= 8 ||
                    target_rank < 0 || target_rank >= 8) {
                    continue;
                }
                const int to = target_rank * 8 + target_file;
                const Piece target = snapshot.board[static_cast<std::size_t>(to)];
                if ((!target.empty() && target.color != side &&
                     target.type != PieceType::king) ||
                    (snapshot.en_passant == to && target.empty())) {
                    emit_push(moves, snapshot, from, to);
                }
            }
            continue;
        }
        if (piece.type == PieceType::knight || piece.type == PieceType::king) {
            static constexpr std::array<std::array<int, 2>, 8> knight_steps{{
                {{1, 2}}, {{2, 1}}, {{2, -1}}, {{1, -2}},
                {{-1, -2}}, {{-2, -1}}, {{-2, 1}}, {{-1, 2}}}};
            static constexpr std::array<std::array<int, 2>, 8> king_steps{{
                {{1, 1}}, {{1, 0}}, {{1, -1}}, {{0, -1}},
                {{-1, -1}}, {{-1, 0}}, {{-1, 1}}, {{0, 1}}}};
            const auto& steps = piece.type == PieceType::knight ? knight_steps : king_steps;
            for (const auto& step : steps) {
                const int target_file = file + step[0];
                const int target_rank = rank + step[1];
                if (target_file < 0 || target_file >= 8 ||
                    target_rank < 0 || target_rank >= 8) {
                    continue;
                }
                const int to = target_rank * 8 + target_file;
                const Piece target = snapshot.board[static_cast<std::size_t>(to)];
                if (tactical_only) {
                    if (target.empty() || target.color == side ||
                        target.type == PieceType::king) {
                        continue;
                    }
                }
                emit_push(moves, snapshot, from, to);
            }
            if (!tactical_only && piece.type == PieceType::king &&
                !square_attacked(snapshot, from, opposite(side))) {
                const int rank_base = side == Color::white ? 0 : 7;
                if (from == rank_base * 8 + 4) {
                    const std::uint8_t king_right = side == Color::white ?
                        koi::kWhiteKingSideCastling : koi::kBlackKingSideCastling;
                    const std::uint8_t queen_right = side == Color::white ?
                        koi::kWhiteQueenSideCastling : koi::kBlackQueenSideCastling;
                    if ((snapshot.castling & king_right) != 0 &&
                        snapshot.board[static_cast<std::size_t>(rank_base * 8 + 5)].empty() &&
                        snapshot.board[static_cast<std::size_t>(rank_base * 8 + 6)].empty() &&
                        king_step_is_safe(snapshot, from, rank_base * 8 + 5, side) &&
                        king_step_is_safe(snapshot, from, rank_base * 8 + 6, side)) {
                        moves.emplace_back(square_from(from), square_from(rank_base * 8 + 6));
                    }
                    if ((snapshot.castling & queen_right) != 0 &&
                        snapshot.board[static_cast<std::size_t>(rank_base * 8 + 1)].empty() &&
                        snapshot.board[static_cast<std::size_t>(rank_base * 8 + 2)].empty() &&
                        snapshot.board[static_cast<std::size_t>(rank_base * 8 + 3)].empty() &&
                        king_step_is_safe(snapshot, from, rank_base * 8 + 3, side) &&
                        king_step_is_safe(snapshot, from, rank_base * 8 + 2, side)) {
                        moves.emplace_back(square_from(from), square_from(rank_base * 8 + 2));
                    }
                }
            }
            continue;
        }

        const bool diagonal = piece.type == PieceType::bishop || piece.type == PieceType::queen;
        const bool orthogonal = piece.type == PieceType::rook || piece.type == PieceType::queen;
        static constexpr std::array<std::array<int, 2>, 4> diagonal_steps{{
            {{1, 1}}, {{1, -1}}, {{-1, -1}}, {{-1, 1}}}};
        static constexpr std::array<std::array<int, 2>, 4> orthogonal_steps{{
            {{1, 0}}, {{0, 1}}, {{-1, 0}}, {{0, -1}}}};
        const auto add_rays = [&moves, &snapshot, from, file, rank, tactical_only, side](
                                  const auto& steps) {
            for (const auto& step : steps) {
                int target_file = file + step[0];
                int target_rank = rank + step[1];
                while (target_file >= 0 && target_file < 8 &&
                       target_rank >= 0 && target_rank < 8) {
                    const int to = target_rank * 8 + target_file;
                    const Piece target = snapshot.board[static_cast<std::size_t>(to)];
                    if (target.empty()) {
                        if (!tactical_only) {
                            moves.emplace_back(square_from(from), square_from(to));
                        }
                    } else {
                        if (target.color != side && target.type != PieceType::king) {
                            moves.emplace_back(square_from(from), square_from(to));
                        }
                        break;
                    }
                    target_file += step[0];
                    target_rank += step[1];
                }
            }
        };
        if (diagonal) {
            add_rays(diagonal_steps);
        }
        if (orthogonal) {
            add_rays(orthogonal_steps);
        }
    }
}

// Legality by construction: play the candidate on a board copy and ask
// whether the mover's king is attacked.  Castling candidates are already
// fully validated at emission time, exactly like Position::king_move_is_legal.
bool move_is_legal(const Snapshot& snapshot, const Move& move) noexcept {
    const int from = move.from().index();
    const int to = move.to().index();
    if (from >= 64 || to >= 64) {
        return false;
    }
    const Piece moving = snapshot.board[static_cast<std::size_t>(from)];
    if (moving.empty() || moving.color != snapshot.side) {
        return false;
    }
    const int file_delta = (to & 7) - (from & 7);
    if (moving.type == PieceType::king && (file_delta == 2 || file_delta == -2)) {
        return true;
    }
    Snapshot trial = snapshot;
    if (moving.type == PieceType::pawn && to == snapshot.en_passant &&
        trial.board[static_cast<std::size_t>(to)].empty()) {
        trial.board[static_cast<std::size_t>(to + (moving.color == Color::white ? -8 : 8))] = {};
    }
    trial.board[static_cast<std::size_t>(from)] = {};
    Piece placed = moving;
    if (move.promotion() != Promotion::none) {
        placed.type = promotion_piece(move.promotion());
    }
    trial.board[static_cast<std::size_t>(to)] = placed;
    const int king_square = moving.type == PieceType::king ?
        to : snapshot.king_square[moving.color == Color::white ? 0 : 1];
    if (king_square < 0 || king_square >= 64) {
        return false;
    }
    return !square_attacked(trial, king_square, opposite(snapshot.side));
}

std::vector<Move> legal_sequence(const koi::GameState& state, bool tactical_only) {
    const Snapshot snapshot = capture(state);
    // GameState::legal_tactical_moves_with_metadata completes the tactical
    // list to the full legal list while in check (its tactical_only is
    // !checked && !include_quiet_checks), so the oracle mirrors that here.
    const int king_index = snapshot.side == Color::white ? 0 : 1;
    const bool checked =
        snapshot.king_square[king_index] < 64 &&
        square_attacked(snapshot, snapshot.king_square[king_index], opposite(snapshot.side));
    std::vector<Move> pseudo;
    emit_pseudo(snapshot, tactical_only && !checked, pseudo);
    std::vector<Move> legal;
    legal.reserve(pseudo.size());
    for (const Move& move : pseudo) {
        if (move_is_legal(snapshot, move)) {
            legal.push_back(move);
        }
    }
    return legal;
}

// Final legal moves made by a bishop, rook, or queen: the non-vacuity guard
// that a fixture actually exercises long ray walks.
std::size_t count_slider_moves(const koi::GameState& state) {
    const Snapshot snapshot = capture(state);
    std::size_t count = 0;
    for (const Move& move : legal_sequence(state, false)) {
        const Piece piece = snapshot.board[move.from().index()];
        if (piece.type == PieceType::bishop || piece.type == PieceType::rook ||
            piece.type == PieceType::queen) {
            ++count;
        }
    }
    return count;
}

} // namespace reference

void require_same_move_sequence(std::span<const Move> production,
                                const std::vector<Move>& oracle,
                                std::string_view what,
                                const GameState& state) {
    if (production.size() != oracle.size()) {
        throw std::runtime_error(
            std::string(what) + " count mismatch at " + state.fen() +
            ": production=" + std::to_string(production.size()) +
            " oracle=" + std::to_string(oracle.size()));
    }
    for (std::size_t index = 0; index < production.size(); ++index) {
        if (!(production[index] == oracle[index])) {
            throw std::runtime_error(
                std::string(what) + " order mismatch at " + state.fen() +
                " index " + std::to_string(index) +
                ": production=" + production[index].uci() +
                " oracle=" + oracle[index].uci());
        }
    }
}

// Triple differential for one position: the allocation-free full list, the
// vector full list, and the tactical-only list must all match the independent
// oracle exactly, element for element, in sequence order.
void require_emission_order_matches_the_oracle(const GameState& state) {
    const std::vector<Move> oracle_full = reference::legal_sequence(state, false);
    const std::vector<Move> oracle_tactical = reference::legal_sequence(state, true);

    std::array<Move, koi::kMaximumLegalMoves> span_full{};
    const std::size_t span_full_count = state.legal_moves_into(span_full);
    const std::vector<Move> full = state.legal_moves();
    require(span_full_count == full.size(),
            "legal_moves_into and legal_moves must agree on the legal move count");
    require(std::equal(span_full.begin(), span_full.begin() + span_full_count,
                       full.begin(), full.end()),
            "legal_moves_into and legal_moves must expose the same legal move sequence");
    require_same_move_sequence(full, oracle_full, "legal_moves", state);

    // The facade has no span-based tactical entry point; the metadata list
    // with quiet checks and SEE disabled is the capture/promotion contract
    // the oracle mirrors (GameState::legal_tactical_moves_with_metadata).
    koi::MoveMetadataList tactical_metadata;
    (void)state.legal_tactical_moves_with_metadata(
        tactical_metadata, /*include_quiet_checks=*/false, /*include_see=*/false);
    std::vector<Move> tactical;
    tactical.reserve(tactical_metadata.size());
    for (std::size_t index = 0; index < tactical_metadata.size(); ++index) {
        tactical.push_back(tactical_metadata[index].move);
    }
    require_same_move_sequence(tactical, oracle_tactical, "legal_tactical_moves_with_metadata", state);

    // Tactical-plus-quiet-checks generation must match filtering full legal
    // moves element for element in identical sequence order.
    koi::MoveMetadataList full_metadata;
    state.legal_moves_with_metadata(
        full_metadata, /*include_check_flags=*/true, /*include_see=*/false,
        koi::CheckFlagMode::all_moves);
    const bool checked = state.in_check();
    std::vector<Move> expected_tactical_checks;
    for (std::size_t index = 0; index < full_metadata.size(); ++index) {
        const koi::MoveMetadata& meta = full_metadata[index];
        if (checked || meta.is_capture() ||
            meta.move.promotion() != Promotion::none || meta.gives_check) {
            expected_tactical_checks.push_back(meta.move);
        }
    }
    koi::MoveMetadataList tactical_checks_metadata;
    const bool has_legal = state.legal_tactical_moves_with_metadata(
        tactical_checks_metadata, /*include_quiet_checks=*/true, /*include_see=*/false);
    require(has_legal == !oracle_full.empty(),
            "legal_tactical_moves_with_metadata(quiet_checks=true) has_legal mismatch");
    std::vector<Move> tactical_checks;
    tactical_checks.reserve(tactical_checks_metadata.size());
    for (std::size_t index = 0; index < tactical_checks_metadata.size(); ++index) {
        tactical_checks.push_back(tactical_checks_metadata[index].move);
    }
    require_same_move_sequence(
        tactical_checks, expected_tactical_checks,
        "legal_tactical_moves_with_metadata(quiet_checks=true)", state);
}

// Shared differential corpus: suite fixtures (startpos, checkmate, stalemate,
// pins, en passant, promotion, castling, in-check replies, an asymmetric
// castling gate), kiwipete for dense ray coverage, all 16 FENs of
// koi-run/sparse-qsearch-fens.txt (embedded; tests never read the file at
// runtime), and the slider-dense corpus position mirrored to the other side
// to move.  The move-emission order oracle and the make/unmake restore
// differential both walk this list.
constexpr std::string_view kDifferentialCorpusFens[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
        "4R1k1/6pp/8/8/8/8/8/6K1 b - - 0 1",
        "k7/8/1Q6/8/8/8/8/K7 b - - 0 1",
        "4k3/8/8/8/8/4r3/4N3/4K3 w - - 0 1",
        "rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 2",
        "4r1k1/8/8/3pP3/8/8/8/4K3 w - d6 0 2",
        "4k3/8/8/8/8/8/4r3/4K3 w - - 0 1",
        "4k3/8/8/8/1b6/8/8/R3K3 w Q - 0 1",
        "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/p7/8/8/8/8/8/4K3 b - - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "4k3/8/8/8/8/5r2/8/R3K2R w KQ - 0 1",
        "r3k2r/ppp2ppp/2n1bn2/3qp3/3P4/2NB1N2/PPP2PPP/R2Q1RK1 w kq - 10 9",
        "k7/4r3/5q2/3p4/4P3/2N5/8/7K w - - 0 1",
        "2r1k3/5q1b/8/8/4N3/8/8/K7 w - - 0 1",
        "r3k3/P7/8/8/8/8/7p/1N2K3 b - - 0 1",
        "4k2r/P7/8/8/8/8/7p/4K3 w - - 0 1",
        "kn2q3/8/8/8/8/8/P7/4K3 w - - 0 1",
        "8/8/4r1q1/7k/8/7N/P7/K7 w - - 0 1",
        "k7/4P3/8/8/8/8/p7/4R1K1 w - - 0 1",
        "4k3/1P6/8/8/8/8/6p1/4K1N1 w - - 0 1",
        "b7/8/3q3k/8/7r/6N1/8/K7 w - - 0 1",
        "8/3q1r2/2k5/8/8/5N2/8/K1B5 w - - 0 1",
        "4k3/8/3q4/4r3/8/8/1B6/4K3 w - - 0 1",
        "4k3/1P6/8/8/8/8/6p1/2B1K3 b - - 0 1",
        "4k3/3q4/8/8/8/8/3Q4/3R2K1 w - - 0 1",
        "2b1k3/7P/8/8/8/8/3p4/5K1R b - - 0 1",
        "4k1r1/8/8/3Q4/2q3N1/8/4B1B1/4R1K1 b - - 0 1",
        "4k3/8/8/8/2rQ4/8/8/3R2K1 b - - 0 1",
        "4k1r1/8/8/3Q4/2q3N1/8/4B1B1/4R1K1 w - - 0 1",
};

void test_move_emission_order_matches_the_reference_oracle() {
    for (const std::string_view fen : kDifferentialCorpusFens) {
        const auto parsed = GameState::from_fen(fen);
        require(parsed.has_value(), "emission-order fixture FEN must be valid");
        require_emission_order_matches_the_oracle(*parsed);
    }

    // Non-vacuity guard: the slider-dense corpus position must genuinely walk
    // long rays, otherwise the sequence comparison would be trivial.
    const auto slider_dense =
        GameState::from_fen("4k1r1/8/8/3Q4/2q3N1/8/4B1B1/4R1K1 b - - 0 1");
    require(slider_dense.has_value(), "slider-dense fixture must be valid");
    require(reference::count_slider_moves(*slider_dense) >= 15,
            "the slider-dense position must emit a long slider ray sequence");
    require(slider_dense->legal_moves().size() >= 20,
            "the slider-dense position must emit a long legal move list");
    const auto kiwipete = GameState::from_fen(
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    require(kiwipete.has_value() && kiwipete->legal_moves().size() >= 40,
            "kiwipete must emit a long legal move list");

    // Deterministic seeded playouts: the element-for-element identity must
    // hold at every visited position, including promotions, en passant,
    // castling, and discovered checks.
    std::mt19937 random(0x5eed1e5u);
    for (int game = 0; game < 4; ++game) {
        GameState state = GameState::startpos();
        for (int ply = 0; ply < 128; ++ply) {
            require_emission_order_matches_the_oracle(state);
            const std::vector<Move> legal = state.legal_moves();
            if (legal.empty() || state.is_draw_by_rule()) {
                break;
            }
            require(state.make_move(legal[random() % legal.size()]),
                    "a move from the legal list must be applicable");
        }
    }
}

// ---------------------------------------------------------------------------
// Make/unmake restore differential: search applies moves through
// GameState::make_search_move (declared game_state.hpp:322, defined at
// game_state.cpp:1927) and restores them through GameState::unmake_move
// (declared game_state.hpp:329, defined at game_state.cpp:1954) - the exact
// pair behind detail::SearchContext::make_observed / unmake_observed
// (search_context.hpp:531 and :540).  Every observable of the parent position
// must be bit-identical after make -> unmake, and the incremental key right
// after each make must equal the key of a fresh parse of the resulting FEN.
// This is the standing arbiter for any future inverse-unmake or snapshot
// change.
// ---------------------------------------------------------------------------

struct RestoreObservables {
    std::string fen;
    std::uint64_t position_key = 0;
    std::vector<Move> legal_moves;
    std::array<koi::Piece, 64> board{};
    koi::Color side_to_move = koi::Color::white;
    std::uint8_t castling_rights = 0;
    Square en_passant{};
    std::uint16_t halfmove_clock = 0;
    std::uint16_t fullmove_number = 0;
};

RestoreObservables capture_restore_observables(const GameState& state) {
    RestoreObservables captured;
    captured.fen = state.fen();
    captured.position_key = state.position_key();
    captured.legal_moves = state.legal_moves();
    state.copy_board_to(captured.board);
    captured.side_to_move = state.side_to_move();
    captured.castling_rights = state.castling_rights();
    captured.en_passant = state.en_passant_square();
    captured.halfmove_clock = state.halfmove_clock();
    captured.fullmove_number = state.fullmove_number();
    return captured;
}

// The incremental key immediately after a make must agree with a fresh parse
// of the resulting FEN; catches incremental-key drift that FEN comparison
// alone cannot see (the same pattern as the null-move key test above).
void require_key_matches_fresh_parse(const GameState& state, const std::string& context) {
    const std::string fen = state.fen();
    const auto fresh = GameState::from_fen(fen);
    if (!fresh.has_value()) {
        throw std::runtime_error("post-make FEN must re-parse" + context + ": " + fen);
    }
    if (fresh->position_key() != state.position_key()) {
        throw std::runtime_error(
            "incremental position key must match a fresh parse" + context +
            ": incremental=" + std::to_string(state.position_key()) +
            " fresh=" + std::to_string(fresh->position_key()) + " fen=" + fen);
    }
}

void require_restore_observables(const RestoreObservables& expected, const GameState& state,
                                 const std::string& context) {
    require(state.fen() == expected.fen, "unmake must restore the FEN" + context);
    require(state.position_key() == expected.position_key,
            "unmake must restore the position key" + context);
    const std::vector<Move> legal = state.legal_moves();
    require_same_move_sequence(legal, expected.legal_moves, "unmake legal move list", state);
    std::array<koi::Piece, 64> board{};
    state.copy_board_to(board);
    for (std::size_t index = 0; index < board.size(); ++index) {
        if (board[index].type != expected.board[index].type ||
            board[index].color != expected.board[index].color) {
            throw std::runtime_error("unmake must restore the mailbox" + context +
                                     " square " + std::to_string(index));
        }
    }
    require(state.side_to_move() == expected.side_to_move,
            "unmake must restore the side to move" + context);
    require(state.castling_rights() == expected.castling_rights,
            "unmake must restore the castling rights" + context);
    require(state.en_passant_square() == expected.en_passant,
            "unmake must restore the en passant square" + context);
    require(state.halfmove_clock() == expected.halfmove_clock,
            "unmake must restore the halfmove clock" + context);
    require(state.fullmove_number() == expected.fullmove_number,
            "unmake must restore the fullmove number" + context);
}

// One full make/unmake/assert cycle for a generated move of the current
// position; the caller guarantees `metadata` was generated for this state.
void require_restore_cycle(GameState& state, const koi::MoveMetadata& metadata,
                           const std::string& context, std::size_t& move_cycles) {
    const RestoreObservables baseline = capture_restore_observables(state);
    require(state.make_search_move(metadata), "make_search_move must apply" + context);
    require_key_matches_fresh_parse(state, context + " after make");
    require(state.unmake_move(), "a made search move must be undoable" + context);
    require_restore_observables(baseline, state, context);
    ++move_cycles;
}

// Every legal move of one position must round-trip.  The metadata list covers
// the complete legal list, so iterating it is exactly "for every legal move".
void require_every_move_restores(GameState& state, const std::string& context,
                                 std::size_t& move_cycles) {
    koi::MoveMetadataList metadata;
    state.legal_moves_with_metadata(metadata);
    require(metadata.size() == state.legal_moves().size(),
            "the metadata batch must cover every legal move" + context);
    for (const koi::MoveMetadata& candidate : metadata) {
        require_restore_cycle(state, candidate,
                              context + " move " + candidate.move.uci(), move_cycles);
    }
}

void test_make_unmake_restore_differential() {
    std::size_t move_cycles = 0;

    // (a) Every legal move of every corpus fixture, on both a mirror-attached
    // public state and a mirror-detached state (the search configuration:
    // search_runner.cpp detaches its root mirror before searching).
    for (const std::string_view fen : kDifferentialCorpusFens) {
        const auto parsed = GameState::from_fen(fen);
        require(parsed.has_value(), "restore-differential fixture FEN must be valid");
        const std::string context = " at " + std::string(fen);

        GameState attached = *parsed;
        require_every_move_restores(attached, context, move_cycles);

        GameState detached = *parsed;
        detached.detach_mirror();
        require_every_move_restores(detached, context + " (detached mirror)", move_cycles);
    }

    // (b) Deterministic seeded playouts: at every node the key must match a
    // fresh parse, the make/unmake cycle must restore every observable, and
    // the restored position must accept the chosen move again to advance.
    std::mt19937 random(0x5eed2e5u);
    for (int game = 0; game < 4; ++game) {
        GameState state = GameState::startpos();
        state.detach_mirror();
        for (int ply = 0; ply < 128; ++ply) {
            const std::string context = " in playout " + std::to_string(game) +
                " ply " + std::to_string(ply);
            require_key_matches_fresh_parse(state, context);
            koi::MoveMetadataList metadata;
            state.legal_moves_with_metadata(metadata);
            if (metadata.empty() || state.is_draw_by_rule()) {
                break;
            }
            // Plain modulo keeps the playout identical across standard
            // libraries; the distribution bias is irrelevant for coverage.
            const koi::MoveMetadata& chosen = metadata[random() % metadata.size()];
            require_restore_cycle(state, chosen, context + " move " + chosen.move.uci(),
                                  move_cycles);
            require(state.make_search_move(chosen),
                    "the restored position must accept the chosen move again" + context);
        }
    }

    // Non-vacuity guard: the corpus and playouts together must produce far
    // more than a token number of cycles, so a silent coverage regression
    // fails loudly instead of passing on an empty walk.
    require(move_cycles > 500,
            "the restore differential must exercise more than 500 move cycles");
}

void test_moved_from_game_state_copy_and_self_move_assignment_stay_safe() {
    auto moved_source = GameState::from_fen(
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
    require(moved_source.has_value(), "fixture FEN must parse");
    const std::string expected_fen = moved_source->fen();

    GameState moved_target = std::move(*moved_source);
    require(moved_target.fen() == expected_fen, "move construction must preserve state");

    // Copying or copy-assigning from a moved-from GameState must never
    // dereference null and must yield a valid startpos instance.
    GameState copied_from_moved(*moved_source);
    require(copied_from_moved.fen() == GameState::startpos().fen(),
            "copying from a moved-from GameState must construct a valid startpos");

    GameState assigned_from_moved = moved_target;
    assigned_from_moved = *moved_source;
    require(assigned_from_moved.fen() == GameState::startpos().fen(),
            "copy-assigning from a moved-from GameState must yield a valid startpos");

    // Self-move-assignment must leave the object intact.
    GameState& alias = moved_target;
    moved_target = std::move(alias);
    require(moved_target.fen() == expected_fen,
            "self-move-assignment must leave GameState intact");
}

void test_quiet_slider_check_evasion_count_matches_make_unmake() {
    constexpr std::array<std::size_t, 7> kLimits{0, 1, 2, 3, 4, 8, 64};

    // Cover checkmate, double check, discovered check, pinned defenders,
    // pawn capture/push promotions (both colors), double-push interpositions,
    // x-ray king retreats, and open-board king escapes.
    const std::array<std::string_view, 14> fixtures{
        "6k1/5ppp/8/8/8/8/8/3R2K1 w - - 0 1",                        // back-rank mate Rd8#
        "4k3/8/8/8/8/8/4B3/3QR1K1 w - - 0 1",                         // direct & discovered Q/R checks
        "4k3/4r3/8/1B6/8/8/8/3QR1K1 w - - 0 1",                       // double check / pinned defender
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", // kiwipete
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
        "4K3/1P6/8/8/8/8/r7/4k3 b - - 0 1",                           // black a2a8+: white b7 promo capture + block (x4 each)
        "4K3/1P6/8/8/8/8/8/4k2r b - - 0 1",                           // black h1h8+: white b7 promo block (x4)
        "4K3/8/8/8/8/R7/1p6/4k3 w - - 0 1",                           // white a3a1+: black b2 promo capture + block (x4 each)
        "4k3/pppppppp/8/8/8/8/8/R3K2Q w - - 0 1",                     // double-push interpositions by black
        "r3k2q/8/8/8/8/8/PPPPPPPP/4K3 b - - 0 1",                     // double-push interpositions by white
        "4k3/2n5/8/8/1b6/8/3Q4/4K2R w - - 0 1",                       // knight + bishop multi-square blocks
        "1r2k3/1p1p4/8/2B5/8/8/3Q4/4K2R w - - 0 1",                   // pinned pawns + king x-ray after d2e2+/d2e3+
        "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 w kq - 0 5",
        "4k3/8/8/3q4/3Q4/8/8/4K3 w - - 0 1",                          // open kings with >=4 king escapes
    };

    std::size_t checked_slider_checks = 0;
    const auto verify_position = [&](GameState& state) {
        const std::string original_fen = state.fen();
        const std::uint64_t original_key = state.position_key();
        const auto metadata = state.legal_moves_with_metadata();
        for (const koi::MoveMetadata& candidate : metadata) {
            const bool is_quiet_qr =
                !candidate.is_capture() &&
                candidate.move.promotion() == koi::Promotion::none &&
                (candidate.moving_piece == koi::PieceType::queen ||
                 candidate.moving_piece == koi::PieceType::rook);

            for (const std::size_t limit : kLimits) {
                const auto fast =
                    state.count_evasions_after_quiet_slider_check_up_to(candidate.move, limit);
                if (!is_quiet_qr) {
                    require(!fast.has_value(),
                            "non-quiet or non-queen/rook moves must return nullopt");
                    continue;
                }
                require(state.make_legal_move(candidate), "generated move must apply");
                const std::size_t oracle = state.count_legal_moves_up_to(limit);
                require(state.unmake_move(), "generated move must undo");

                if (candidate.gives_check) {
                    require(fast.has_value(),
                            "every legal quiet queen/rook check must produce a read-only count: " +
                                original_fen + " move=" + candidate.move.uci() +
                                " limit=" + std::to_string(limit));
                    require(*fast == oracle,
                            "read-only quiet-slider check evasion count must match make+count+unmake: " +
                                original_fen + " move=" + candidate.move.uci() +
                                " limit=" + std::to_string(limit) +
                                " fast=" + std::to_string(*fast) +
                                " oracle=" + std::to_string(oracle));
                    if (limit == 4) {
                        ++checked_slider_checks;
                    }
                } else if (fast.has_value()) {
                    require(*fast == oracle,
                            "any non-nullopt read-only evasion count must still match make+count+unmake");
                }
            }
        }
        require(state.fen() == original_fen && state.position_key() == original_key,
                "read-only evasion counter must leave position intact");
    };

    for (const std::string_view fen : fixtures) {
        auto parsed = GameState::from_fen(fen);
        require(parsed.has_value(), "evasion-count fixture FEN must parse");
        verify_position(*parsed);
    }

    // Invalid/illegal moves must fail closed with nullopt.
    {
        auto parsed = GameState::from_fen("4k3/4r3/8/8/8/8/4Q3/4K3 w - - 0 1");
        require(parsed.has_value(), "pinned queen fixture must parse");
        // Pinned queen cannot step off e-file to give check or move illegally.
        require(!parsed->count_evasions_after_quiet_slider_check_up_to(
                     require_move("e2h5"), 4).has_value(),
                "illegal pinned queen move must return nullopt");
        // Teleport/blocked move must return nullopt.
        require(!parsed->count_evasions_after_quiet_slider_check_up_to(
                     require_move("e2e8"), 4).has_value(),
                "blocked slider move must return nullopt");
        // Capture must return nullopt.
        require(!parsed->count_evasions_after_quiet_slider_check_up_to(
                     require_move("e2e7"), 4).has_value(),
                "capture move must return nullopt");
    }

    // Seeded pseudo-random playout differential across open tactical positions.
    std::uint64_t rng = 0x517cc1b727220a95ULL;
    const auto next_rng = [&rng]() noexcept {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 0x2545F4914F6CDD1DULL;
    };
    const std::array<std::string_view, 4> playout_roots{
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
        "2r3k1/1p3ppp/p3p3/3q4/3Q4/P3P3/1P3PPP/2R3K1 w - - 0 1",
        "4k3/p1p3p1/8/8/8/8/P1P3P1/R2Q1RK1 w - - 0 1",
    };
    for (const std::string_view root_fen : playout_roots) {
        auto parsed = GameState::from_fen(root_fen);
        require(parsed.has_value(), "playout root FEN must parse");
        GameState state = *parsed;
        for (int ply = 0; ply < 40; ++ply) {
            verify_position(state);
            const auto moves = state.legal_moves();
            if (moves.empty()) {
                break;
            }
            const Move chosen = moves[next_rng() % moves.size()];
            require(state.make_move(chosen), "playout legal move must apply");
        }
    }

    require(checked_slider_checks >= 40,
            "evasion-count differential must exercise a substantial number of quiet slider checks");
}

void test_detached_search_metadata_check_flags_match_move_gives_check() {
    std::size_t tactical_moves_checked = 0;
    std::size_t quiet_moves_checked = 0;
    std::size_t empty_tactical_positions = 0;
    std::size_t discovered_checks_seen = 0;

    const auto verify_state = [&](const GameState& source) {
        GameState detached = source;
        detached.detach_mirror();
        const std::size_t total_legal = detached.legal_moves().size();

        // 1. Tactical-only search metadata (exercises LazyProbe=true when not in check).
        koi::MoveMetadataList tactical_only;
        const bool has_legal_tactical =
            detached.legal_tactical_search_moves_with_metadata(tactical_only, false);
        require(has_legal_tactical == (total_legal > 0),
                "detached tactical_only has_legal must match legal_moves().empty()");
        if (tactical_only.empty()) {
            ++empty_tactical_positions;
        }
        for (const koi::MoveMetadata& meta : tactical_only) {
            const bool expected = detached.move_gives_check(meta.move);
            require(meta.gives_check == expected,
                    "detached tactical_only gives_check mismatch on " + meta.move.uci() +
                    " in " + detached.fen());
            ++tactical_moves_checked;
        }

        // 2. Tactical + quiet checks search metadata.
        koi::MoveMetadataList tactical_checks;
        const bool has_legal_checks =
            detached.legal_tactical_search_moves_with_metadata(tactical_checks, true);
        require(has_legal_checks == (total_legal > 0),
                "detached tactical_and_checks has_legal must match legal_moves().empty()");
        for (const koi::MoveMetadata& meta : tactical_checks) {
            const bool expected = detached.move_gives_check(meta.move);
            require(meta.gives_check == expected,
                    "detached tactical_and_checks gives_check mismatch on " + meta.move.uci() +
                    " in " + detached.fen());
            if (expected && !meta.is_capture() && meta.move.promotion() == Promotion::none) {
                ++discovered_checks_seen;
            }
        }

        // 3. Staged tactical-only + append_quiet_search_moves_with_metadata.
        koi::MoveMetadataList staged;
        const bool deferred = detached.legal_tactical_only_search_moves_with_metadata(staged);
        require(deferred, "detached legal_tactical_only_search_moves_with_metadata must defer quiets");
        const std::size_t tactical_count = staged.size();
        detached.append_quiet_search_moves_with_metadata(staged);
        require(staged.size() == total_legal,
                "staged tactical + appended quiet count must equal total legal moves in " +
                detached.fen());
        for (std::size_t i = tactical_count; i < staged.size(); ++i) {
            const koi::MoveMetadata& meta = staged[i];
            const bool expected = detached.move_gives_check(meta.move);
            require(meta.gives_check == expected,
                    "detached appended quiet gives_check mismatch on " + meta.move.uci() +
                    " in " + detached.fen());
            ++quiet_moves_checked;
        }
    };

    for (const std::string_view fen : kDifferentialCorpusFens) {
        const auto parsed = GameState::from_fen(fen);
        require(parsed.has_value(), "corpus FEN must parse");
        verify_state(*parsed);
    }

    // Extra targeted fixtures for discovered check captures, promotion checks,
    // en-passant discovered checks, castling checks, and 0-capture quiet leaves.
    const std::array<std::string_view, 8> extra_fens{
        "4k3/8/8/3pP3/4B3/8/8/4R1K1 w - d6 0 1",   // ep + bishop discovered check
        "4k3/4n3/8/4b3/8/8/4R3/4K3 w - - 0 1",     // rook capture on pin ray
        "1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1",        // promotion capture checks
        "4k3/3P4/8/8/8/8/8/4R1K1 w - - 0 1",       // promotion + discovered check
        "4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1",        // castling checks
        "4k3/8/8/4N3/3p4/8/8/4R1K1 w - - 0 1",     // knight capture discovering rook check
        "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",     // 0-capture quiet endgame leaf
        "4k2r/5ppp/8/2b1N3/3p4/8/4B3/4R1K1 w k - 0 1", // multiple slider/discovered checks
    };
    for (const std::string_view fen : extra_fens) {
        const auto parsed = GameState::from_fen(fen);
        require(parsed.has_value(), "extra check-flag fixture FEN must parse");
        verify_state(*parsed);
    }

    std::mt19937 rng(0xC4EC4F1Au);
    for (int game = 0; game < 3; ++game) {
        GameState state = GameState::startpos();
        for (int ply = 0; ply < 80; ++ply) {
            verify_state(state);
            const auto legal = state.legal_moves();
            if (legal.empty() || state.is_draw_by_rule()) {
                break;
            }
            require(state.make_move(legal[rng() % legal.size()]),
                    "seeded playout move must apply");
        }
    }

    require(tactical_moves_checked >= 200U && quiet_moves_checked >= 2000U &&
                empty_tactical_positions >= 10U && discovered_checks_seen >= 20U,
            "detached search metadata check-flag differential must cover tactical, quiet, empty, and check cases");
}

void test_quiescence_node_info_matches_search_node_info() {
    const auto verify = [](const koi::GameState& state, const char* context) {
        const koi::SearchNodeInfo full = state.search_node_info();
        const koi::QuiescenceNodeInfo q = state.quiescence_node_info();
        require(q.position_key == full.position_key &&
                    q.halfmove_clock == full.halfmove_clock &&
                    q.side_to_move == full.side_to_move &&
                    q.draw_status == full.draw_status &&
                    q.in_check == full.in_check &&
                    q.has_quick_legal_move == full.has_quick_legal_move &&
                    q.repetition_history_suppressed == full.repetition_history_suppressed &&
                    q.repetition_sensitive == full.repetition_sensitive &&
                    full.pawn_key() == state.pawn_key() &&
                    full.has_non_pawn_material(koi::Color::white) ==
                        state.has_non_pawn_material(koi::Color::white) &&
                    full.has_non_pawn_material(koi::Color::black) ==
                        state.has_non_pawn_material(koi::Color::black),
                std::string("quiescence_node_info and search_node_info derived helpers must match on ") + context);
    };

    koi::GameState start;
    verify(start, "startpos");

    for (const char* uci : {"g1f3", "g8f6", "f3g1", "f6g8"}) {
        require(start.make_move(require_move(uci)), "repetition cycle move must apply");
    }
    verify(start, "twofold repetition");

    require(start.make_null_move(), "null move must apply on non-checked position");
    verify(start, "null-move suppressed repetition history");
    start.unmake_null_move();

    for (const char* uci : {"g1f3", "g8f6", "f3g1", "f6g8"}) {
        require(start.make_move(require_move(uci)), "threefold cycle move must apply");
    }
    verify(start, "threefold claimable draw");

    verify(koi::test::require_value(GameState::from_fen("4k3/8/8/8/8/8/4R3/4K3 b - - 0 1"),
                                    "checked fixture FEN must parse"),
           "checked position");
    verify(koi::test::require_value(GameState::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1"),
                                    "dead material fixture FEN must parse"),
           "dead material draw");
    verify(koi::test::require_value(GameState::from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 100 60"),
                                    "50-move fixture FEN must parse"),
           "50-move claimable draw");
}

void test_attack_tables_bounds_symmetry_and_slider_oracle() {
    namespace d = koi::detail;

    // Out-of-bounds guards must return 0 / -1 without UB.
    for (const int oob : {-1, 64, 128, -99}) {
        require(d::knight_attacks(oob) == 0ULL && d::king_attacks(oob) == 0ULL &&
                    d::pawn_attacks(oob, true) == 0ULL && d::pawn_attacks(oob, false) == 0ULL &&
                    d::pawn_attackers_of(oob, true) == 0ULL && d::pawn_attackers_of(oob, false) == 0ULL &&
                    d::bishop_attacks(oob, 0ULL) == 0ULL && d::rook_attacks(oob, 0ULL) == 0ULL &&
                    d::queen_attacks(oob, 0ULL) == 0ULL && d::bishop_pseudo_attacks(oob) == 0ULL &&
                    d::rook_pseudo_attacks(oob) == 0ULL && d::ray_attacks(oob, 0) == 0ULL &&
                    d::line_mask(oob, 0) == 0ULL && d::line_mask(0, oob) == 0ULL &&
                    d::between_mask(oob, 0) == 0ULL && d::between_mask(0, oob) == 0ULL &&
                    d::nearest_blocker(oob, 0, ~0ULL) == -1,
                "attack table functions must guard out-of-range square indices");
    }
    require(d::ray_attacks(28, -1) == 0ULL && d::ray_attacks(28, 8) == 0ULL &&
                d::nearest_blocker(28, -1, ~0ULL) == -1 && d::nearest_blocker(28, 8, ~0ULL) == -1,
            "ray_attacks and nearest_blocker must guard invalid directions");

    // Knight, king, pawn, line, and between symmetry across all 64x64 square pairs.
    for (int a = 0; a < 64; ++a) {
        const std::uint64_t bit_a = 1ULL << a;
        require((d::knight_attacks(a) & bit_a) == 0ULL && (d::king_attacks(a) & bit_a) == 0ULL,
                "leaper attacks must never include the origin square");
        require(d::line_mask(a, a) == 0ULL && d::between_mask(a, a) == 0ULL,
                "line_mask and between_mask must return 0 for identical squares");
        for (int b = 0; b < 64; ++b) {
            const std::uint64_t bit_b = 1ULL << b;
            require(((d::knight_attacks(a) & bit_b) != 0ULL) ==
                        ((d::knight_attacks(b) & bit_a) != 0ULL),
                    "knight attacks must be symmetric");
            require(((d::king_attacks(a) & bit_b) != 0ULL) ==
                        ((d::king_attacks(b) & bit_a) != 0ULL),
                    "king attacks must be symmetric");
            for (const bool white : {true, false}) {
                require(((d::pawn_attacks(a, white) & bit_b) != 0ULL) ==
                            ((d::pawn_attackers_of(b, white) & bit_a) != 0ULL),
                        "pawn_attacks and pawn_attackers_of must be exact duals");
            }
            const std::uint64_t line_ab = d::line_mask(a, b);
            const std::uint64_t between_ab = d::between_mask(a, b);
            require(line_ab == d::line_mask(b, a) && between_ab == d::between_mask(b, a),
                    "line_mask and between_mask must be symmetric");
            require((between_ab & (bit_a | bit_b)) == 0ULL,
                    "between_mask must strictly exclude endpoints");
            if (between_ab != 0ULL) {
                require((line_ab & bit_a) != 0ULL && (line_ab & bit_b) != 0ULL &&
                            (between_ab & line_ab) == between_ab,
                        "between_mask must be a subset of line_mask containing both endpoints");
            }
        }
    }

    // Naive ray-stepping reference oracle for rook, bishop, queen, and nearest_blocker.
    constexpr std::array<int, 8> kFileDelta = {0, 1, 1, 1, 0, -1, -1, -1};
    constexpr std::array<int, 8> kRankDelta = {1, 1, 0, -1, -1, -1, 0, 1};
    const auto reference_ray = [&](int sq, int dir, std::uint64_t occ, int& blocker_out) {
        std::uint64_t mask = 0ULL;
        blocker_out = -1;
        int f = (sq & 7) + kFileDelta[static_cast<std::size_t>(dir)];
        int r = (sq >> 3) + kRankDelta[static_cast<std::size_t>(dir)];
        while (f >= 0 && f < 8 && r >= 0 && r < 8) {
            const int cur = (r << 3) | f;
            mask |= (1ULL << cur);
            if ((occ & (1ULL << cur)) != 0ULL) {
                blocker_out = cur;
                break;
            }
            f += kFileDelta[static_cast<std::size_t>(dir)];
            r += kRankDelta[static_cast<std::size_t>(dir)];
        }
        return mask;
    };

    std::mt19937_64 rng(0x4B4F494154544143ULL);
    std::vector<std::uint64_t> occupancies{
        0ULL,
        ~0ULL,
        0xFF818181818181FFULL, // board perimeter
        0x007E7E7E7E7E7E00ULL, // interior
        0xAA55AA55AA55AA55ULL, // checkerboard
        0x55AA55AA55AA55AAULL,
    };
    for (int i = 0; i < 32; ++i) {
        occupancies.push_back(rng() & rng()); // sparse
        occupancies.push_back(rng());         // dense
    }

    for (const std::uint64_t occ : occupancies) {
        for (int sq = 0; sq < 64; ++sq) {
            std::uint64_t expected_rook = 0ULL;
            std::uint64_t expected_bishop = 0ULL;
            for (int dir = 0; dir < 8; ++dir) {
                int expected_blocker = -1;
                const std::uint64_t ray = reference_ray(sq, dir, occ, expected_blocker);
                require(d::nearest_blocker(sq, dir, occ) == expected_blocker,
                        "nearest_blocker must match ray-stepping oracle");
                if ((dir & 1) == 0) {
                    expected_rook |= ray;
                } else {
                    expected_bishop |= ray;
                }
            }
            const std::uint64_t actual_rook = d::rook_attacks(sq, occ);
            const std::uint64_t actual_bishop = d::bishop_attacks(sq, occ);
            const std::uint64_t actual_queen = d::queen_attacks(sq, occ);
            require(actual_rook == expected_rook,
                    "rook_attacks must match ray-stepping oracle across all squares and occupancies");
            require(actual_bishop == expected_bishop,
                    "bishop_attacks must match ray-stepping oracle across all squares and occupancies");
            require(actual_queen == (expected_rook | expected_bishop),
                    "queen_attacks must equal rook_attacks | bishop_attacks");
        }
    }
}

void test_fen_syntax_validation_boundaries() {
    using koi::detail::valid_fen_syntax;

    // Valid boundary FENs (min/max clocks, leading/trailing whitespace, valid EP).
    require(valid_fen_syntax("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
            "startpos FEN must be accepted");
    require(valid_fen_syntax("  4k3/8/8/8/8/8/8/4K3 b - - 255 32768  "),
            "maximum valid halfmove (255) and fullmove (32768) must be accepted");
    require(valid_fen_syntax("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"),
            "valid black-to-move e3 en-passant FEN with halfmove 0 must be accepted");
    require(valid_fen_syntax("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2"),
            "valid white-to-move e6 en-passant FEN with halfmove 0 must be accepted");

    // Invalid boundary FENs.
    for (const std::string_view bad : {
             "",
             "4k3/8/8/8/8/8/8/4K3 w - -",             // 4 fields (syntax validator requires 6)
             "4k3/8/8/8/8/8/8/4K3 w - - 0",           // 5 fields
             "4k3/8/8/8/8/8/8/4K3 w - - 0 1 extra",   // 7 fields
             "4k3/8/8/8/8/8/8/4K3 w - - 256 1",       // halfmove > 255
             "4k3/8/8/8/8/8/8/4K3 w - - -1 1",        // negative halfmove
             "4k3/8/8/8/8/8/8/4K3 w - - 0 0",         // fullmove == 0
             "4k3/8/8/8/8/8/8/4K3 w - - 0 32769",     // fullmove > 32768
             "4k3/8/8/8/8/8/8/4K3 x - - 0 1",         // invalid side
             "r3k2r/8/8/8/8/8/8/R3K2R w KK - 0 1",    // duplicate castling char
             "r3k2r/8/8/8/8/8/8/R3K2R w KQkqK - 0 1", // castling > 4 chars
             "4k3/8/8/8/8/8/8/4K3 w K - 0 1",         // missing rook for castling right
             "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 1 1", // EP with halfmove != 0
             "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e3 0 1", // wrong EP rank for side
             "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq e3 0 1",   // EP without pushed pawn
             "4k3/8/8/8/4K3/8/8/8 w - - 0 1/8",       // too many ranks
             "4k3/7/8/8/8/8/8/4K3 w - - 0 1",         // short rank
             "4k3/9/8/8/8/8/8/4K3 w - - 0 1",         // invalid digit 9
             "4k3/4K3/8/8/8/8/8/8 w - - 0 1",         // adjacent kings
             "P3k3/8/8/8/8/8/8/4K3 w - - 0 1",        // pawn on rank 8
             "4k3/8/8/8/8/8/8/p3K3 w - - 0 1",        // pawn on rank 1
         }) {
        require(!valid_fen_syntax(bad),
                std::string("malformed FEN must be rejected by valid_fen_syntax: ") +
                    std::string(bad));
    }
}

void test_fide_draw_and_insufficient_material_boundaries() {
    // Dead positions: KvK, KNvK, KBvK, same-color KBvKB.
    for (const std::string_view dead_fen : {
             "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
             "4k3/8/8/8/8/8/3N4/4K3 w - - 0 1",
             "4k3/8/8/8/8/8/3B4/4K3 w - - 0 1",
             "4k3/3b4/8/8/8/8/4B3/4K3 w - - 0 1", // both dark-squared bishops (d7, e2)
         }) {
        const GameState s = koi::test::require_value(GameState::from_fen(dead_fen), "dead fen");
        require(s.is_dead_position() && s.is_forced_draw() && s.is_draw_by_rule() &&
                    s.draw_status() == koi::DrawStatus::dead_position,
                std::string("dead material position must be an automatic draw: ") +
                    std::string(dead_fen));
    }

    // Opposite-color bishops (d7 dark, d2 light), KNNvK, KBNvK, and KPvK are NOT dead material.
    for (const std::string_view live_fen : {
             "4k3/3b4/8/8/8/8/3B4/4K3 w - - 0 1",
             "4k3/8/8/8/8/8/2NN4/4K3 w - - 0 1",
             "4k3/8/8/8/8/8/2BN4/4K3 w - - 0 1",
             "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
         }) {
        const GameState s = koi::test::require_value(GameState::from_fen(live_fen), "live fen");
        require(!s.is_dead_position() && !s.is_forced_draw(),
                std::string("mating-capable material must not be marked dead: ") +
                    std::string(live_fen));
    }

    // 75-move automatic draw vs checkmate precedence on move 75.
    const GameState seventy_five =
        koi::test::require_value(GameState::from_fen("4k3/8/8/8/8/8/4R3/4K3 w - - 150 90"),
                                 "75-move fixture");
    require(seventy_five.is_automatic_seventy_five_move_draw() &&
                seventy_five.is_forced_draw() && seventy_five.is_draw_by_rule() &&
                seventy_five.draw_status() == koi::DrawStatus::automatic_seventy_five_move,
            "halfmove_clock == 150 in non-checkmate must be an automatic 75-move draw");

    const GameState checkmate_at_150 =
        koi::test::require_value(GameState::from_fen("7k/6Q1/5K2/8/8/8/8/8 b - - 150 90"),
                                 "checkmate at 150 fixture");
    require(checkmate_at_150.in_check() && !checkmate_at_150.has_legal_move() &&
                !checkmate_at_150.is_draw_by_rule(),
            "checkmate must take precedence over the 75-move rule");

    // Fivefold repetition is automatic draw.
    GameState fivefold = GameState::startpos();
    for (int cycle = 0; cycle < 4; ++cycle) {
        for (const char* uci : {"g1f3", "g8f6", "f3g1", "f6g8"}) {
            require(fivefold.make_move(require_move(uci)), "fivefold cycle move must apply");
        }
    }
    require(fivefold.repetition_count() == 5 &&
                fivefold.is_automatic_fivefold_repetition() &&
                fivefold.is_forced_draw() &&
                fivefold.draw_status() == koi::DrawStatus::automatic_fivefold &&
                fivefold.is_draw_by_rule(),
            "fivefold repetition must be classified as an automatic FIDE draw");
    require(!fivefold.is_claimable_draw(),
            "automatic fivefold draw must not be classified as merely claimable");
}

void test_claimable_draw_repetition_fingerprint_and_exchange_snapshot() {
    // 1. is_claimable_draw vs is_forced_draw separation.
    GameState start = GameState::startpos();
    require(!start.is_claimable_draw() && !start.is_forced_draw(),
            "startpos must be neither a claimable nor a forced draw");

    const GameState fifty_move =
        koi::test::require_value(GameState::from_fen("4k3/8/8/8/8/8/4R3/4K3 w - - 100 60"),
                                 "50-move fixture");
    require(fifty_move.is_claimable_draw() && !fifty_move.is_forced_draw() &&
                fifty_move.draw_status() == koi::DrawStatus::claimable_fifty_move,
            "halfmove_clock == 100 must be a claimable 50-move draw, not forced");

    const GameState dead =
        koi::test::require_value(GameState::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1"),
                                 "dead fixture");
    require(!dead.is_claimable_draw() && dead.is_forced_draw(),
            "dead material must be a forced draw, not merely claimable");

    GameState threefold = GameState::startpos();
    for (int cycle = 0; cycle < 2; ++cycle) {
        for (const char* uci : {"g1f3", "g8f6", "f3g1", "f6g8"}) {
            require(threefold.make_move(require_move(uci)), "threefold cycle move must apply");
        }
    }
    require(threefold.repetition_count() == 3 && threefold.is_claimable_draw() &&
                !threefold.is_forced_draw(),
            "threefold repetition must be classified as a claimable draw");

    // 2. repetition_history_fingerprint order-sensitivity, irreversibility reset, and unmake restore.
    require(start.repetition_history_fingerprint() == 0ULL,
            "fresh root with no reversible history must have zero repetition fingerprint");
    GameState path_a = GameState::startpos();
    GameState path_b = GameState::startpos();
    for (const char* uci : {"g1f3", "g8f6", "b1c3", "b8c6"}) {
        require(path_a.make_move(require_move(uci)), "path A move must apply");
    }
    for (const char* uci : {"b1c3", "b8c6", "g1f3", "g8f6"}) {
        require(path_b.make_move(require_move(uci)), "path B move must apply");
    }
    require(path_a.position_key() == path_b.position_key(),
            "transposed knight developments must share the same position key");
    require(path_a.repetition_history_fingerprint() != 0ULL &&
                path_b.repetition_history_fingerprint() != 0ULL &&
                path_a.repetition_history_fingerprint() != path_b.repetition_history_fingerprint(),
            "distinct reversible paths to the same board must have distinct fingerprints");
    const std::uint64_t before_pawn_fp = path_a.repetition_history_fingerprint();
    require(path_a.make_move(require_move("e2e4")), "irreversible pawn push must apply");
    require(path_a.repetition_history_fingerprint() == 0ULL,
            "irreversible pawn push must reset the repetition fingerprint to zero");
    require(path_a.unmake_move() && path_a.repetition_history_fingerprint() == before_pawn_fp,
            "unmake_move must restore the exact prior repetition fingerprint");

    // 3. exchange_snapshot bitboard parity across moves.
    const auto verify_exchange_snapshot = [](const GameState& state) {
        const koi::ExchangeSnapshot snap = state.exchange_snapshot();
        require(snap.piece_bitboards != nullptr, "exchange_snapshot must expose piece bitboards");
        require(snap.side_to_move == state.side_to_move(),
                "exchange_snapshot side_to_move must match GameState");
        std::uint64_t expected_occ = 0ULL;
        for (const koi::Color color : {koi::Color::white, koi::Color::black}) {
            const std::size_t ci = color == koi::Color::white ? 0U : 1U;
            for (int pt = 1; pt <= 6; ++pt) {
                const auto type = static_cast<koi::PieceType>(pt);
                const std::uint64_t bb = (*snap.piece_bitboards)[ci][static_cast<std::size_t>(pt)];
                require(bb == state.piece_bitboard(type, color),
                        "exchange_snapshot bitboards must match GameState::piece_bitboard");
                expected_occ |= bb;
            }
        }
        require(snap.occupied == expected_occ,
                "exchange_snapshot occupied mask must equal the union of all piece bitboards");
    };
    verify_exchange_snapshot(start);
    verify_exchange_snapshot(path_a);
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<koi::test::TestCase> tests{
        {"Koi-owned move coordinates", test_move_uses_koi_coordinates_and_formats_uci},
        {"FEN construction", test_fen_constructs_a_game_state},
        {"strict FEN legality", test_strict_fen_rejects_impossible_material_and_check_state},
        {"legal special moves", test_game_state_exposes_legal_special_moves},
        {"special move conversion round trips", test_special_move_conversion_round_trips_without_uci_translation},
        {"move metadata", test_move_metadata_identifies_special_moves_and_checks},
        {"batch move metadata", test_batch_move_metadata_matches_individual_descriptions},
        {"search metadata fast path", test_search_metadata_path_can_skip_check_analysis},
        {"generated move application", test_generated_move_application_preserves_special_move_semantics},
        {"all fast generated moves", test_every_generated_move_can_use_the_fast_application_path},
        {"draw rule view", test_draw_rule_view_separates_draws_from_move_exhaustion},
        {"non-pawn material view", test_non_pawn_material_view_is_available_for_search_safety_checks},
        {"tactical move generation", test_tactical_move_generation_excludes_quiet_moves_but_keeps_checks},
        {"position features", test_position_features_expose_symmetric_board_attacks_and_mobility},
        {"make/unmake restoration", test_make_and_unmake_restore_fen_and_key},
        {"null move restoration", test_null_move_round_trips_side_fen_and_key},
        {"null move incremental key", test_null_move_incremental_key_matches_a_fresh_parse},
        {"transactional rejected move", test_rejected_king_move_leaves_state_unchanged},
        {"start-position move count", test_start_position_has_twenty_legal_moves},
        {"legal-move existence differential", test_legal_move_existence_matches_the_legal_move_list},
        {"move emission order differential", test_move_emission_order_matches_the_reference_oracle},
        {"make unmake restore differential", test_make_unmake_restore_differential},
        {"moved-from GameState copy and self-move",
         test_moved_from_game_state_copy_and_self_move_assignment_stay_safe},
        {"quiet slider check evasion count differential",
         test_quiet_slider_check_evasion_count_matches_make_unmake},
        {"detached search metadata check-flag differential",
         test_detached_search_metadata_check_flags_match_move_gives_check},
        {"quiescence node info snapshot parity",
         test_quiescence_node_info_matches_search_node_info},
        {"attack tables bounds symmetry and slider oracle",
         test_attack_tables_bounds_symmetry_and_slider_oracle},
        {"FEN syntax validation boundaries", test_fen_syntax_validation_boundaries},
        {"FIDE draw and insufficient material boundaries",
         test_fide_draw_and_insufficient_material_boundaries},
        {"claimable draw, repetition fingerprint, and exchange snapshot",
         test_claimable_draw_repetition_fingerprint_and_exchange_snapshot},
    };

    return koi::test::run_tests(tests, argc, argv);
}
