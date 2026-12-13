#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

#include "koi_test_support.hpp"

#include "koi/detail/debug_log.hpp"
#include "koi/detail/no_init_array.hpp"
#include "koi/detail/path_utf8.hpp"
#include "koi/detail/search_budget.hpp"
#include "koi/detail/sha256.hpp"
#include "koi/executable_path.hpp"
#include "koi/game_state.hpp"
#include "koi/position.hpp"
#include "koi/time_manager.hpp"

namespace {

using koi::Move;
using koi::Position;

static_assert(__cplusplus >= 202302L,
              "Koi must compile with a standard-conforming C++23/C++26 __cplusplus macro");
static_assert(sizeof(Move) == sizeof(std::uint32_t),
              "Koi moves must remain 32-bit packed values");

constexpr std::string_view kInitialFen =
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

using koi::test::require;

bool contains_uci_move(const Position& position, std::string_view expected) {
    for (const Move& move : position.legal_moves()) {
        if (move.uci() == expected) {
            return true;
        }
    }
    return false;
}

bool same_features(const koi::PositionFeatures& first, const koi::PositionFeatures& second) {
    if (first.attacked_squares != second.attacked_squares || first.mobility != second.mobility ||
        first.king_squares != second.king_squares || first.pawn_file_masks != second.pawn_file_masks ||
        first.development != second.development || first.center_control != second.center_control ||
        first.king_zone_attacks != second.king_zone_attacks ||
        first.castling_rights != second.castling_rights ||
        first.game_phase != second.game_phase || first.side_to_move != second.side_to_move) {
        return false;
    }
    for (std::size_t square = 0; square < first.board.size(); ++square) {
        if (first.board[square].type != second.board[square].type ||
            first.board[square].color != second.board[square].color) {
            return false;
        }
    }
    return true;
}

std::uint64_t reference_feature_attacks(const koi::PositionFeatures& features,
                                        koi::Color color) {
    constexpr int knight_directions[8][2] = {
        {1, 2}, {2, 1}, {2, -1}, {1, -2},
        {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2},
    };
    constexpr int king_directions[8][2] = {
        {1, 1}, {1, 0}, {1, -1}, {0, 1},
        {0, -1}, {-1, 1}, {-1, 0}, {-1, -1},
    };
    constexpr int bishop_directions[4][2] = {
        {1, 1}, {1, -1}, {-1, 1}, {-1, -1},
    };
    constexpr int rook_directions[4][2] = {
        {1, 0}, {-1, 0}, {0, 1}, {0, -1},
    };
    constexpr int queen_directions[8][2] = {
        {1, 1}, {1, -1}, {-1, 1}, {-1, -1},
        {1, 0}, {-1, 0}, {0, 1}, {0, -1},
    };

    std::uint64_t attacks = 0;
    for (int source = 0; source < 64; ++source) {
        const koi::Piece piece = features.board[static_cast<std::size_t>(source)];
        if (piece.empty() || piece.color != color) {
            continue;
        }
        const int file = source % 8;
        const int rank = source / 8;
        const auto add_step = [&attacks, file, rank](int file_delta, int rank_delta) {
            const int target_file = file + file_delta;
            const int target_rank = rank + rank_delta;
            if (target_file >= 0 && target_file < 8 && target_rank >= 0 && target_rank < 8) {
                attacks |= std::uint64_t{1} << (target_rank * 8 + target_file);
            }
        };
        if (piece.type == koi::PieceType::pawn) {
            const int direction = color == koi::Color::white ? 1 : -1;
            add_step(-1, direction);
            add_step(1, direction);
            continue;
        }
        if (piece.type == koi::PieceType::knight || piece.type == koi::PieceType::king) {
            const auto& directions = piece.type == koi::PieceType::knight ?
                knight_directions : king_directions;
            for (const auto& direction : directions) {
                add_step(direction[0], direction[1]);
            }
            continue;
        }

        const auto& directions = piece.type == koi::PieceType::bishop ? bishop_directions :
            (piece.type == koi::PieceType::rook ? rook_directions : queen_directions);
        const int direction_count = piece.type == koi::PieceType::queen ? 8 : 4;
        for (int direction = 0; direction < direction_count; ++direction) {
            int target_file = file + directions[direction][0];
            int target_rank = rank + directions[direction][1];
            while (target_file >= 0 && target_file < 8 && target_rank >= 0 && target_rank < 8) {
                const std::uint64_t target = std::uint64_t{1} << (target_rank * 8 + target_file);
                attacks |= target;
                if (!features.board[static_cast<std::size_t>(target_rank * 8 + target_file)].empty()) {
                    break;
                }
                target_file += directions[direction][0];
                target_rank += directions[direction][1];
            }
        }
    }
    return attacks;
}

std::uint64_t reference_king_zone(std::uint8_t square) {
    if (square >= 64) {
        return 0;
    }
    const int file = square % 8;
    const int rank = square / 8;
    std::uint64_t zone = 0;
    for (int rank_delta = -1; rank_delta <= 1; ++rank_delta) {
        for (int file_delta = -1; file_delta <= 1; ++file_delta) {
            const int target_file = file + file_delta;
            const int target_rank = rank + rank_delta;
            if (target_file >= 0 && target_file < 8 && target_rank >= 0 && target_rank < 8) {
                zone |= std::uint64_t{1} << (target_rank * 8 + target_file);
            }
        }
    }
    return zone;
}

void test_position_features_match_the_native_board_after_replay() {
    constexpr std::array<std::string_view, 4> fens{
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/ppp2ppp/2n5/3Pp3/8/2N5/PPP2PPP/R3K2R w KQkq e6 0 2",
        "4k3/P6p/8/3b4/4B3/8/p6P/4K3 w - - 0 1",
        "r1bq1rk1/pp1n1ppp/2p1pn2/3p4/3P4/2N1PN2/PP1N1PPP/R1BQ1RK1 w - - 0 8",
    };
    constexpr std::uint64_t core_center_mask =
        (std::uint64_t{1} << 27) | (std::uint64_t{1} << 28) |
        (std::uint64_t{1} << 35) | (std::uint64_t{1} << 36);

    for (const std::string_view fen : fens) {
        auto state_result = koi::GameState::from_fen(fen);
        require(state_result.has_value(), "native feature replay FEN must be valid");
        koi::GameState state = *state_result;
        for (int ply = 0; ply < 10; ++ply) {
            const koi::PositionFeatures features = state.position_features();
            std::array<std::uint64_t, 2> expected_attacks{};
            std::array<std::uint64_t, 2> own_occupancy{};
            std::array<std::uint8_t, 2> expected_development{};
            std::array<std::uint8_t, 2> expected_pawn_files{};
            int expected_phase = 0;
            for (std::uint8_t square = 0; square < 64; ++square) {
                const koi::Piece expected = state.piece_at(koi::Square::from_index(square));
                require(features.board[square].type == expected.type &&
                            features.board[square].color == expected.color,
                        "native feature board must match the native piece map");
                if (expected.empty()) {
                    continue;
                }
                const std::size_t color = expected.color == koi::Color::white ? 0U : 1U;
                own_occupancy[color] |= std::uint64_t{1} << square;
                expected_attacks[color] = reference_feature_attacks(features, expected.color);
                if (expected.type == koi::PieceType::pawn) {
                    expected_pawn_files[color] = static_cast<std::uint8_t>(
                        expected_pawn_files[color] | (std::uint8_t{1} << (square % 8)));
                }
                if (expected.type == koi::PieceType::knight || expected.type == koi::PieceType::bishop) {
                    const bool home = expected.color == koi::Color::white ?
                        ((expected.type == koi::PieceType::knight && (square == 1 || square == 6)) ||
                         (expected.type == koi::PieceType::bishop && (square == 2 || square == 5))) :
                        ((expected.type == koi::PieceType::knight && (square == 57 || square == 62)) ||
                         (expected.type == koi::PieceType::bishop && (square == 58 || square == 61)));
                    if (!home) {
                        ++expected_development[color];
                    }
                }
                expected_phase += expected.type == koi::PieceType::knight ||
                    expected.type == koi::PieceType::bishop ? 1 :
                    expected.type == koi::PieceType::rook ? 2 :
                    expected.type == koi::PieceType::queen ? 4 : 0;
            }
            expected_phase = std::min(expected_phase, 24);
            for (const koi::Color color : {koi::Color::white, koi::Color::black}) {
                const std::size_t index = color == koi::Color::white ? 0U : 1U;
                require(features.attacked_squares[index] == expected_attacks[index],
                        "native feature attacks must match the board reference");
                require(features.mobility[index] ==
                            std::popcount(expected_attacks[index] & ~own_occupancy[index]),
                        "native feature mobility must match the board reference");
                require(features.pawn_file_masks[index] == expected_pawn_files[index] &&
                            features.development[index] == expected_development[index],
                        "native pawn and development features must match the board reference");
                require(features.center_control[index] ==
                            std::popcount(expected_attacks[index] & core_center_mask),
                        "native center-control features must match the board reference");
                const std::uint8_t king = features.king_squares[index].index();
                require(features.king_zone_attacks[index] == static_cast<std::uint8_t>(std::popcount(
                            expected_attacks[1U - index] & reference_king_zone(king))),
                        "native king-zone features must match the board reference");
            }
            require(features.game_phase == expected_phase,
                    "native feature game phase must match the material map");
            const auto legal = state.legal_moves();
            if (legal.empty() || !state.make_move(legal.front())) {
                break;
            }
        }
    }
}

bool contains_metadata_move(const koi::MoveMetadataList& moves, std::string_view expected) {
    for (const koi::MoveMetadata& metadata : moves) {
        if (metadata.move.uci() == expected) {
            return true;
        }
    }
    return false;
}

void test_default_position_has_initial_fen_and_twenty_moves() {
    const Position position;

    require(position.fen() == kInitialFen, "default position must use the standard initial FEN");
    require(position.legal_moves().size() == 20, "default position must have exactly 20 legal moves");
}

void test_legal_uci_sequence_updates_position() {
    Position position;

    require(position.apply_uci("e2e4"), "e2e4 must be accepted");
    require(position.fen() == "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
            "e2e4 must update the position");

    position.apply_uci("e7e5");
    require(position.fen() == "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
            "e7e5 must update the position");

    position.apply_uci("g1f3");
    require(position.fen() == "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
            "g1f3 must update the position");
}

void test_native_position_undo_restores_state_and_key() {
    Position position;
    const std::string initial_fen = position.fen();
    const std::uint64_t initial_key = position.position_key();

    require(position.apply_uci("e2e4"), "native undo fixture move must be legal");
    require(position.position_key() != initial_key,
            "a legal native move must change the incremental position key");
    require(position.unapply(), "native undo must restore the previous state");
    require(position.fen() == initial_fen && position.position_key() == initial_key,
            "native undo must restore FEN and incremental key exactly");
    require(!position.unapply(), "native undo must reject an empty undo stack");
}

void test_malformed_fens_are_rejected_transactionally() {
    Position position;
    const std::string original = position.fen();

    for (std::string_view fen : {
             "8",
             "8/8/8/8/8/8/8/8 w - - 0 1",
             "8/8/8/8/8/8/8/K6k x - - 0 1",
             "8/8/8/8/8/8/8/K6k w - e4 0 1",
             "8/8/8/8/8/8/8/K6k w - - -1 1",
             "4k3/8/8/8/8/8/8/4K3 w - - 256 1",
             "4k3/8/8/8/8/8/8/4K3 w - - 0 32769",
         }) {
        require(!position.set_fen(fen), "malformed or kingless FEN must be rejected");
        require(position.fen() == original, "rejected FEN must leave the position unchanged");
    }
}

void test_pawns_on_back_ranks_are_rejected_transactionally() {
    Position position;
    const std::string original = position.fen();

    for (std::string_view fen : {
             "4k3/8/8/8/8/8/8/P3K3 w - - 0 1",
             "p3k3/8/8/8/8/8/8/4K3 w - - 0 1",
         }) {
        require(!position.set_fen(fen), "FEN with a pawn on rank one or eight must be rejected");
        require(position.fen() == original, "rejected back-rank pawn FEN must leave the position unchanged");
    }
}

void test_incoherent_en_passant_targets_are_rejected_transactionally() {
    Position position;
    const std::string original = position.fen();

    for (std::string_view fen : {
             "4k3/8/8/8/8/8/8/4K3 w - e6 0 1",
             "4k3/8/8/4p3/8/8/8/4K3 w - e6 1 1",
             "4k3/4P3/8/4p3/8/8/8/4K3 w - e6 0 1",
         }) {
        require(!position.set_fen(fen), "en-passant target must describe the immediately preceding pawn double push");
        require(position.fen() == original, "rejected en-passant FEN must leave the position unchanged");
    }

    require(position.set_fen("4k3/8/8/4p3/8/8/8/4K3 w - e6 0 1"),
            "a coherent en-passant target must remain valid even without a capture available");
}

void test_adjacent_kings_are_rejected_transactionally() {
    Position position;
    const std::string original = position.fen();

    require(!position.set_fen("8/8/8/8/8/8/4k3/4K3 w - - 0 1"),
            "FEN with adjacent kings must be rejected");
    require(position.fen() == original, "rejected adjacent-kings FEN must leave the position unchanged");
}

void test_castling_rights_require_the_standard_pieces() {
    Position position;
    const std::string original = position.fen();

    for (std::string_view fen : {
             "4k3/8/8/8/8/8/8/3K2R1 w K - 0 1",
             "4k3/8/8/8/8/8/8/R2K4 w Q - 0 1",
             "r3k3/8/8/8/8/8/8/4K3 b k - 0 1",
             "3rk3/8/8/8/8/8/8/4K3 b q - 0 1",
         }) {
        require(!position.set_fen(fen), "castling rights must require the matching king and rook");
        require(position.fen() == original, "rejected castling FEN must leave the position unchanged");
    }
}

void test_impossible_triple_check_is_rejected_transactionally() {
    Position position;
    const std::string original = position.fen();

    require(!position.set_fen("k3r3/8/8/8/1b6/8/2n5/4K3 w - - 0 1"),
            "a triple-check FEN must be rejected before move generation");
    require(position.fen() == original, "rejected triple-check FEN must leave the position unchanged");
}

void test_strict_material_and_double_check_limits_are_transactional() {
    Position position;
    const std::string original = position.fen();
    for (std::string_view fen : {
             "4k3/8/8/8/P7/PPPPPPPP/8/4K3 w - - 0 1",
             "4k3/8/8/8/8/N7/PPPPPPPP/RNBQKBNR w - - 0 1",
             "k7/8/7r/8/8/8/R7/7K w - - 0 1",
         }) {
        require(!position.set_fen(fen),
                "native production parsing must reject impossible material or double-check FEN");
        require(position.fen() == original,
                "rejected strict FEN must leave the native position unchanged");
    }
    require(position.set_fen("4k3/8/8/8/8/8/PPPPPPPP/RNBQKBNQ w - - 0 1"),
            "native parsing must retain legal promoted-material positions within limits");

    Position synthetic;
    require(synthetic.set_fen_unchecked("k7/8/7r/8/8/8/R7/7K w - - 0 1"),
            "fixture-only unchecked parsing must remain available for synthetic positions");
}

void test_invalid_uci_is_rejected_transactionally() {
    Position position;
    const std::string original = position.fen();

    require(!position.apply_uci("e2e5"), "illegal UCI move must be rejected");
    require(position.fen() == original, "rejected UCI move must leave the position unchanged");
}

void test_malformed_uci_is_rejected_transactionally() {
    Position position;
    const std::string original = position.fen();

    require(!position.apply_uci("not-a-move"), "malformed UCI input must be rejected");
    require(position.fen() == original, "malformed UCI input must leave the position unchanged");
}

void test_position_forwards_fen_and_move_application() {
    Position position;
    require(position.apply_uci("e2e4"), "e2e4 must be legal");
    require(position.apply_uci("e7e5"), "e7e5 must be legal");

    require(position.fen() == "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
            "compatibility position must forward FEN and move application");
}

void test_native_position_exposes_search_state_contract() {
    Position position;
    require(position.side_to_move() == koi::Color::white,
            "native position must expose the side to move");
    require(position.piece_at(*koi::Square::parse("e2")).type == koi::PieceType::pawn,
            "native position must expose pieces by square");
    const auto e2e4 = koi::Move::parse_uci("e2e4");
    require(e2e4.has_value() && position.is_legal(*e2e4),
            "native position must validate legal moves");
    require(!position.is_capture(*e2e4),
            "native position must classify quiet moves");
    require(position.make_move(*e2e4),
            "native position must make a legal move");
    require(position.side_to_move() == koi::Color::black &&
                position.halfmove_clock() == 0 && position.fullmove_number() == 1,
            "native position counters must update after a move");
    require(position.unmake_move(),
            "native position must unmake a legal move");
    require(position.side_to_move() == koi::Color::white &&
                position.fen() == kInitialFen,
            "native position unmake must restore the complete state");
}

void test_special_move_positions_accept_valid_uci_moves() {
    Position castling("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
    require(contains_uci_move(castling, "e1g1"), "castling position must expose kingside castling");
    castling.apply_uci("e1g1");
    require(castling.fen() == "r3k2r/8/8/8/8/8/8/R4RK1 b kq - 1 1",
            "castling must move the rook and remove white castling rights");

    Position en_passant("rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 2");
    require(contains_uci_move(en_passant, "d5e6"), "en passant position must expose the valid capture");
    en_passant.apply_uci("d5e6");
    require(en_passant.fen() == "rnbqkbnr/pppp1ppp/4P3/8/8/8/PPP1PPPP/RNBQKBNR b KQkq - 0 2",
            "en passant must remove the captured pawn and clear the en passant square");

    Position promotion("4k3/P7/8/8/8/8/8/4K3 w - - 0 1");
    require(contains_uci_move(promotion, "a7a8q"), "promotion position must expose a queen promotion");
    promotion.apply_uci("a7a8q");
    require(promotion.fen() == "Q3k3/8/8/8/8/8/8/4K3 b - - 0 1",
            "promotion must replace the pawn with a queen and preserve castling rights as none");
}

void test_checkmate_and_stalemate_have_no_legal_moves() {
    const Position checkmate("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1");
    require(checkmate.legal_moves().empty(), "checkmate position must have no legal moves");

    const Position stalemate("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    require(stalemate.legal_moves().empty(), "stalemate position must have no legal moves");
}

void test_position_features_refresh_after_make_and_unmake() {
    koi::GameState state = koi::GameState::startpos();
    const koi::Move move = *koi::Move::parse_uci("e2e4");
    const auto before = state.position_features();
    require(state.make_move(move), "feature-cache fixture move must be legal");
    const auto advanced = state.position_features();
    require(advanced.board[28].type == koi::PieceType::pawn && advanced.board[12].empty(),
            "feature extraction must reflect the position after a pawn advance");
    require(state.unmake_move(), "feature-cache fixture move must unmake");
    const auto restored = state.position_features();
    require(same_features(restored, before),
            "feature extraction must not return stale data after make and unmake");
}

void test_position_features_are_safe_for_concurrent_const_reads() {
    const koi::GameState expected_state = koi::GameState::startpos();
    const koi::PositionFeatures expected = expected_state.position_features();
    const koi::GameState state = koi::GameState::startpos();
    std::atomic_bool start = false;
    std::atomic_bool mismatch = false;
    std::atomic_uint ready = 0;
    std::vector<std::thread> readers;
    readers.reserve(8);
    for (int reader = 0; reader < 8; ++reader) {
        readers.emplace_back([&] {
            ready.fetch_add(1, std::memory_order_release);
            while (!start.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            for (int iteration = 0; iteration < 256; ++iteration) {
                if (!same_features(state.position_features(), expected)) {
                    mismatch.store(true, std::memory_order_relaxed);
                }
            }
        });
    }
    while (ready.load(std::memory_order_acquire) != readers.size()) {
        std::this_thread::yield();
    }
    start.store(true, std::memory_order_release);
    for (std::thread& reader : readers) {
        reader.join();
    }
    require(!mismatch.load(std::memory_order_relaxed),
            "concurrent const feature reads must return complete identical position features");
}

void test_copying_a_const_state_is_safe_while_its_feature_cache_is_populated() {
    const koi::GameState expected_state = koi::GameState::startpos();
    const koi::PositionFeatures expected = expected_state.position_features();
    std::atomic_bool mismatch = false;
    constexpr int kRounds = 128;
    constexpr int kCopiers = 4;
    constexpr int kCopiesBeforePublication = 32;
    for (int round = 0; round < kRounds; ++round) {
        const koi::GameState state = koi::GameState::startpos();
        std::atomic_bool start = false;
        std::atomic_bool publication_started = false;
        std::atomic_bool published = false;
        std::atomic_uint ready = 0;
        std::atomic_uint copy_workers_ready_for_publication = 0;
        std::atomic_uint copy_workers_in_publication_window = 0;
        std::atomic_uint copy_pairs_after_synchronization = 0;
        std::thread cache_populator([&] {
            ready.fetch_add(1, std::memory_order_release);
            while (!start.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            while (copy_workers_ready_for_publication.load(std::memory_order_acquire) != kCopiers) {
                std::this_thread::yield();
            }
            publication_started.store(true, std::memory_order_release);
            while (copy_workers_in_publication_window.load(std::memory_order_acquire) != kCopiers) {
                std::this_thread::yield();
            }
            if (!same_features(state.position_features(), expected)) {
                mismatch.store(true, std::memory_order_relaxed);
            }
            published.store(true, std::memory_order_release);
        });
        std::vector<std::thread> copiers;
        copiers.reserve(kCopiers);
        for (int copier = 0; copier < kCopiers; ++copier) {
            copiers.emplace_back([&] {
                ready.fetch_add(1, std::memory_order_release);
                while (!start.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                const auto copy_and_check = [&] {
                    const koi::GameState constructed(state);
                    koi::GameState assigned;
                    assigned = state;
                    if (!same_features(constructed.position_features(), expected) ||
                        !same_features(assigned.position_features(), expected)) {
                        mismatch.store(true, std::memory_order_relaxed);
                    }
                };
                for (int iteration = 0; iteration < kCopiesBeforePublication; ++iteration) {
                    copy_and_check();
                }
                copy_workers_ready_for_publication.fetch_add(1, std::memory_order_release);
                while (!publication_started.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                copy_workers_in_publication_window.fetch_add(1, std::memory_order_release);
                while (!published.load(std::memory_order_acquire)) {
                    copy_and_check();
                    copy_pairs_after_synchronization.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        while (ready.load(std::memory_order_acquire) != kCopiers + 1) {
            std::this_thread::yield();
        }
        start.store(true, std::memory_order_release);
        cache_populator.join();
        for (std::thread& copier : copiers) {
            copier.join();
        }
        require(copy_pairs_after_synchronization.load(std::memory_order_relaxed) > 0,
                "each fresh cache publication must overlap synchronized copy pressure");
    }
    require(!mismatch.load(std::memory_order_relaxed),
            "copying fresh const states during cache publication must preserve complete features");
}

void test_tactical_generation_omits_quiet_checks_after_the_checking_horizon() {
    const auto quiet_check_state = koi::GameState::from_fen("k7/8/8/8/8/8/4Q3/4K3 w - - 0 1");
    require(quiet_check_state.has_value(), "quiet-check tactical fixture must be valid");
    koi::MoveMetadataList tactical;
    require(quiet_check_state->legal_tactical_moves_with_metadata(tactical, false),
            "quiet-check tactical fixture must have legal moves");
    require(!contains_metadata_move(tactical, "e2e8"),
            "the checking horizon must omit quiet checks from tactical generation");

    const auto capture_state = koi::GameState::from_fen("k7/8/8/3q4/4Q3/8/8/4K3 w - - 0 1");
    require(capture_state.has_value(), "capture tactical fixture must be valid");
    require(capture_state->legal_tactical_moves_with_metadata(tactical, false),
            "capture tactical fixture must have legal moves");
    require(contains_metadata_move(tactical, "e4d5"),
            "the checking horizon must retain legal captures");

    const auto promotion_state = koi::GameState::from_fen("4k3/P7/8/8/8/8/8/4K3 w - - 0 1");
    require(promotion_state.has_value(), "promotion tactical fixture must be valid");
    require(promotion_state->legal_tactical_moves_with_metadata(tactical, false),
            "promotion tactical fixture must have legal moves");
    for (const std::string_view promotion : {"q", "r", "b", "n"}) {
        require(contains_metadata_move(tactical, "a7a8" + std::string(promotion)),
                "the checking horizon must retain every legal promotion");
    }

    const auto evasion_state = koi::GameState::from_fen("k3r3/8/8/8/8/8/8/4K3 w - - 0 1");
    require(evasion_state.has_value(), "evasion tactical fixture must be valid");
    const std::vector<koi::Move> evasions = evasion_state->legal_moves();
    require(evasion_state->legal_tactical_moves_with_metadata(tactical, false),
            "evasion tactical fixture must have legal moves");
    require(tactical.size() == evasions.size(), "checked tactical generation must retain every legal evasion");
    for (const koi::Move& evasion : evasions) {
        require(contains_metadata_move(tactical, evasion.uci()),
                "checked tactical generation must retain each legal evasion");
    }
}

void test_move_metadata_caches_see_and_rejects_stale_positions() {
    const auto state_result = koi::GameState::from_fen(
        "4k3/8/8/3q4/4Q3/8/8/4K3 w - - 0 1");
    require(state_result.has_value(), "metadata cache fixture must be valid");
    koi::GameState state = *state_result;
    const std::uint64_t original_key = state.position_key();
    koi::MoveMetadataList moves;
    state.legal_moves_with_metadata(moves);

    const auto selected = std::find_if(moves.begin(), moves.end(), [](const koi::MoveMetadata& metadata) {
        return metadata.move.uci() == "e4d5";
    });
    require(selected != moves.end(), "metadata cache fixture must include the queen capture");
    require(selected->position_key == original_key,
            "generated metadata must carry the position identity it describes");
    require(selected->see_score >= 500,
            "generated captures must cache a materially useful SEE score");

    const koi::MoveMetadata capture = *selected;
    require(state.make_legal_move(capture), "fresh generated metadata must be fast-applicable");
    require(!state.make_legal_move(capture),
            "metadata from a previous position must be rejected as stale");
    require(state.unmake_move(), "stale metadata fixture must unmake cleanly");
}

void test_fabricated_metadata_is_rejected_by_native_legality() {
    koi::GameState state = koi::GameState::startpos();
    const std::string original = state.fen();
    const auto move = koi::Move::parse_uci("e2e5");
    require(move.has_value(), "fabricated metadata move must parse");

    koi::MoveMetadata fabricated{};
    fabricated.move = *move;
    fabricated.moving_piece = koi::PieceType::pawn;
    fabricated.kind = koi::MoveKind::quiet;
    fabricated.position_key = state.position_key();
    require(!state.make_legal_move(fabricated),
            "metadata with a matching key must still pass native legality");
    require(state.fen() == original,
            "rejected fabricated metadata must leave the state unchanged");
}

void test_tactical_generation_skips_quiet_check_probes_when_disabled() {
    koi::GameState state = koi::GameState::startpos();
    koi::MoveMetadataList moves;

    require(state.legal_tactical_moves_with_metadata(moves, false, true),
            "the start position must have legal moves even without quiet checks");
    require(moves.empty(),
            "tactical generation without quiet checks must return no quiets from the start position");

    const auto capture_result = koi::GameState::from_fen(
        "4k3/8/8/4r3/4Q3/8/8/4K3 w - - 0 1");
    require(capture_result.has_value(), "capture check fixture must be valid");
    koi::GameState capture_state = *capture_result;
    koi::MoveMetadataList capture_moves;
    require(capture_state.legal_tactical_moves_with_metadata(capture_moves, false, true),
            "capture check fixture must have legal moves");
    const auto checking_capture = std::find_if(
        capture_moves.begin(), capture_moves.end(), [](const koi::MoveMetadata& metadata) {
            return metadata.move.uci() == "e4e5";
        });
    require(checking_capture != capture_moves.end() && checking_capture->gives_check,
            "tactical generation must still probe captures for check annotations");
}

void test_fast_quiet_check_flags_match_exhaustive_move_descriptions() {
    const std::array<std::string_view, 10> fixtures{
        kInitialFen,
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2",
        "4k3/8/8/8/8/8/P7/4K3 w - - 0 1",
        "4k3/8/8/8/8/2N5/4N3/4R1K1 w - - 0 1",
        "4k3/7N/8/8/8/8/8/4K3 w - - 0 1",
        // Direct slider checks, a quiet move that uncovers a rook check, and
        // castling whose rook relocation gives check.
        "4k3/8/8/8/8/8/R7/4K3 w - - 0 1",
        "7k/8/7B/8/8/8/8/K7 w - - 0 1",
        "4k3/8/8/8/4N3/8/8/K3R3 w - - 0 1",
        "5k2/8/8/8/8/8/8/4K2R w K - 0 1",
    };

    const auto compare_position = [](const koi::GameState& state) {
        const std::vector<koi::MoveMetadata> exhaustive = state.legal_moves_with_metadata();
        koi::MoveMetadataList fast;
        state.legal_moves_with_metadata(fast, true, false, koi::CheckFlagMode::quiet_moves_only);

        for (const koi::MoveMetadata& expected : exhaustive) {
            if (expected.is_capture() || expected.move.promotion() != koi::Promotion::none) {
                continue;
            }
            const auto actual = std::find_if(fast.begin(), fast.end(),
                [&expected](const koi::MoveMetadata& metadata) {
                    return metadata.move == expected.move;
                });
            require(actual != fast.end(),
                    "fast quiet-check generation must retain every quiet legal move");
            if (actual->gives_check != expected.gives_check) {
                throw std::runtime_error(
                    "native quiet-check mismatch at " + state.fen() + " move " +
                    expected.move.uci() + " native=" +
                    (actual->gives_check ? "true" : "false") + " exhaustive=" +
                    (expected.gives_check ? "true" : "false"));
            }
        }
    };

    for (const std::string_view fen : fixtures) {
        const auto state = koi::GameState::from_fen(fen);
        require(state.has_value(), "quiet-check differential fixture must be valid");
        compare_position(*state);
    }

    std::mt19937 random(0x4B4F4951U);
    koi::GameState state = koi::GameState::startpos();
    for (int ply = 0; ply < 240; ++ply) {
        compare_position(state);
        const std::vector<koi::Move> legal = state.legal_moves();
        if (legal.empty()) {
            state = koi::GameState::startpos();
            continue;
        }
        const koi::Move move = legal[static_cast<std::size_t>(random() % legal.size())];
        require(state.make_move(move), "random differential replay move must be legal");
        if ((ply + 1) % 48 == 0) {
            state = koi::GameState::startpos();
        }
    }
}

void test_tactical_generation_matches_the_filtered_full_list() {
    const std::array<std::string_view, 7> fixtures{
        kInitialFen,
        "k7/8/8/8/8/8/4Q3/4K3 w - - 0 1",
        "k7/8/8/3q4/4Q3/8/8/4K3 w - - 0 1",
        "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
        "k3r3/8/8/8/8/8/8/4K3 w - - 0 1",
        "7k/8/8/5pP1/7K/8/8/8 w - f6 0 2",
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    };

    for (const std::string_view fen : fixtures) {
        const auto state_result = koi::GameState::from_fen(fen);
        require(state_result.has_value(), "tactical list differential fixture must be valid");
        const koi::GameState& state = *state_result;
        koi::MoveMetadataList full;
        state.legal_moves_with_metadata(full, true, false, koi::CheckFlagMode::all_moves);
        const bool checked = state.in_check();
        for (const bool include_quiet_checks : {false, true}) {
            koi::MoveMetadataList tactical;
            const bool has_legal_moves =
                state.legal_tactical_moves_with_metadata(tactical, include_quiet_checks, false);
            require(has_legal_moves, "tactical list differential fixture must have legal moves");

            std::vector<const koi::MoveMetadata*> expected;
            for (const koi::MoveMetadata& metadata : full) {
                if (checked || metadata.is_capture() ||
                    metadata.move.promotion() != koi::Promotion::none ||
                    (include_quiet_checks && metadata.gives_check)) {
                    expected.push_back(&metadata);
                }
            }

            require(tactical.size() == expected.size(),
                    "tactical generation must match the filtered full move list");
            for (std::size_t index = 0; index < tactical.size(); ++index) {
                require(tactical[index].move.uci() == expected[index]->move.uci() &&
                        tactical[index].gives_check == expected[index]->gives_check &&
                        tactical[index].kind == expected[index]->kind &&
                        tactical[index].captured_piece == expected[index]->captured_piece,
                        "tactical metadata must match the filtered full move list");
            }
        }
    }
}

} // namespace

void test_consistency_snapshot_agrees_with_the_live_state() {
    koi::GameState state = koi::GameState::startpos();
    const koi::PositionConsistencySnapshot start = state.consistency_snapshot();
    require(start.consistent(), "startpos native and shadow snapshots must agree");
    require(start.native_fen == state.fen(), "snapshot must carry the live native FEN");
    require(state.native_shadow_consistent(), "startpos mirror must be consistent");

    const auto e4 = koi::Move::parse_uci("e2e4");
    require(e4.has_value() && state.make_move(*e4),
            "the consistency fixture move must be legal");
    const koi::PositionConsistencySnapshot after = state.consistency_snapshot();
    require(after.consistent(), "native and shadow snapshots must agree after a move");
    require(after.native_fen == state.fen(), "snapshot must follow the live FEN");
    require(after.native_position_key == state.position_key(),
            "snapshot must expose the live native position key");
    require(state.native_shadow_consistent(), "mirror must remain consistent after a move");
}

void test_move_format_uci_matches_uci_without_allocating() {
    const std::array<std::string_view, 5> samples{"e2e4", "a7a8n", "a7a8b", "a7a8r", "a7a8q"};
    for (const std::string_view text : samples) {
        const koi::Move move = koi::test::require_value(koi::Move::parse_uci(text), "sample move must parse");
        std::array<char, 5> buffer{};
        require(move.format_uci(buffer) == move.uci() && move.uci() == text,
                "Move::format_uci must match Move::uci for standard and promotion moves");
    }
    std::array<char, 5> no_move_buf{};
    const koi::Move empty = koi::Move::no_move();
    require(empty.format_uci(no_move_buf) == "0000" && empty.uci() == "0000",
            "Move::format_uci must return 0000 for no_move");
}

void test_debug_log_lifecycle_path_resolution_and_concurrency() {
    koi::test::TempDirectory scratch;
    const std::filesystem::path exe_dir = scratch.path() / "bin";
    std::filesystem::create_directories(exe_dir);

    koi::detail::DebugLog log;
    log.set_executable_directory(exe_dir);
    require(!log.enabled(), "DebugLog must start disabled");

    // Disabled write must not create any file on disk.
    log.write_event("ignored", "\"k\":1");
    const std::filesystem::path default_log = exe_dir / "koi-debug.log";
    require(!std::filesystem::exists(default_log),
            "disabled DebugLog must not create a file");

    // Relative path resolves against executable_directory.
    log.set_requested_path("relative-debug.log");
    require(log.requested_path() == std::filesystem::path{"relative-debug.log"},
            "requested_path must round-trip");
    log.set_enabled(true);
    log.configure();
    log.write_event("probe", "\"ok\":true");

    const std::filesystem::path rel_log = exe_dir / "relative-debug.log";
    require(std::filesystem::exists(rel_log),
            "relative DebugLog path must resolve under executable_directory");

    // Absolute path overrides executable_directory and handles concurrent writes.
    const std::filesystem::path abs_log = scratch.file("abs-debug.log");
    log.set_requested_path(abs_log);
    log.configure();
    {
        std::array<std::thread, 4> writers;
        for (int t = 0; t < 4; ++t) {
            writers[static_cast<std::size_t>(t)] = std::thread([&, t] {
                for (int i = 0; i < 25; ++i) {
                    log.write_event("burst", "\"tid\":" + std::to_string(t));
                }
            });
        }
        for (std::thread& writer : writers) {
            writer.join();
        }
    }
    // Switching to an unopenable directory target must fail closed cleanly.
    log.set_requested_path(exe_dir);
    log.configure();
    log.write_event("dir_target", "\"ignored\":true");

    log.set_enabled(false);
    log.configure();
    log.set_requested_path(abs_log);
    log.write_event("after_disable", "\"ignored\":true");

    std::ifstream in(abs_log);
    std::string line;
    int line_count = 0;
    while (std::getline(in, line)) {
        require(line.find("\"event\":\"burst\"") != std::string::npos,
                "each concurrent DebugLog record must remain intact JSONL");
        ++line_count;
    }
    require(line_count == 100,
            "4 concurrent writers x 25 events must produce exactly 100 intact lines");
}

void test_no_init_array_and_search_budget_contracts() {
    static_assert(!std::is_copy_constructible_v<koi::detail::NoInitArray<koi::Move, 8>>,
                  "NoInitArray must be non-copyable");
    static_assert(!std::is_move_constructible_v<koi::detail::NoInitArray<koi::Move, 8>>,
                  "NoInitArray must be non-movable");
    koi::detail::NoInitArray<koi::Move, 8> storage;
    require(storage.size() == 8, "NoInitArray must expose compile-time size");
    const koi::Move e2e4 = koi::test::require_value(koi::Move::parse_uci("e2e4"), "e2e4");
    const koi::Move g1f3 = koi::test::require_value(koi::Move::parse_uci("g1f3"), "g1f3");
    storage[0] = e2e4;
    storage[7] = g1f3;
    const auto& const_view = storage;
    require(const_view[0] == e2e4 && const_view[7] == g1f3,
            "NoInitArray const and mutable accessors must agree");

    // Local unlimited and limited budgets.
    koi::SearchLimits unlimited_limits;
    koi::TimeManager unlimited_tm(unlimited_limits, koi::Color::white);
    koi::detail::SearchBudget local_unlimited(unlimited_tm);
    require(!local_unlimited.uses_shared_counter(), "local budget has no shared counter");
    require(local_unlimited.reserve(0) && local_unlimited.reserve(1000000),
            "unlimited local budget must always allow reservations");
    require(local_unlimited.visited(42) == 42, "local visited must mirror local count");

    koi::SearchLimits limited_limits;
    limited_limits.nodes = 500;
    koi::TimeManager limited_tm(limited_limits, koi::Color::white);
    koi::detail::SearchBudget local_limited(limited_tm);
    require(local_limited.reserve(0) && local_limited.reserve(499) &&
                !local_limited.reserve(500),
            "local limited budget must stop strictly at the node limit");

    // Shared concurrent budget CAS must enforce exact limit across 8 threads.
    std::atomic<std::uint64_t> shared_nodes{0};
    koi::detail::SearchBudget shared_limited(limited_tm, &shared_nodes);
    require(shared_limited.uses_shared_counter(), "shared budget must report shared counter");
    std::atomic<std::uint64_t> total_reserved{0};
    std::array<std::thread, 8> workers;
    for (std::thread& worker : workers) {
        worker = std::thread([&] {
            std::uint64_t mine = 0;
            while (shared_limited.reserve(mine)) {
                ++mine;
            }
            total_reserved.fetch_add(mine, std::memory_order_relaxed);
        });
    }
    for (std::thread& worker : workers) {
        worker.join();
    }
    require(total_reserved.load(std::memory_order_relaxed) == 500 &&
                shared_limited.visited(0) == 500,
            "shared SearchBudget CAS must grant exactly the configured node limit");
}

void test_move_parsing_rejects_malformed_and_roundtrips_corners() {
    for (const std::string_view bad :
         {"", "e2", "e2e", "e2e4qq", "e2e4k", "e2e4x", "a0a1", "e2e9", "i2e4", "e2i4"}) {
        require(!koi::Move::parse_uci(bad).has_value(),
                "malformed UCI move token must be rejected");
    }
    for (const std::string_view good :
         {"a1h8", "h8a1", "a7a8q", "h7h8r", "b2b1n", "g2g1b"}) {
        const koi::Move parsed = koi::test::require_value(koi::Move::parse_uci(good), "good");
        require(parsed.uci() == good && !parsed.is_no_move(),
                "corner and promotion moves must round-trip cleanly");
        require(koi::Move::from_raw(parsed.raw()) == parsed,
                "Move::from_raw(raw()) must preserve identity");
    }
    require(koi::Move(koi::Square{}, koi::Square::from_index(0)).is_no_move(),
            "constructing Move with an invalid square must yield no_move");
}

void test_sha256_fips_vectors_and_streaming() {
    auto hash_string = [](const std::string_view text) {
        return koi::detail::sha256_hex(std::span<const std::uint8_t>(
            reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
    };
    require(hash_string("") ==
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "SHA-256 empty input must match FIPS 180-4 vector");
    require(hash_string("abc") ==
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            "SHA-256 'abc' must match FIPS 180-4 vector");
    constexpr std::string_view kTwoBlock =
        "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    require(hash_string(kTwoBlock) ==
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            "SHA-256 56-byte input (two-block padding boundary) must match FIPS 180-4 vector");

    // Chunked streaming must match one-shot hashing across arbitrary split boundaries.
    const std::string payload(200, 'K');
    const std::span<const std::uint8_t> bytes(
        reinterpret_cast<const std::uint8_t*>(payload.data()), payload.size());
    const auto expected = koi::detail::sha256(bytes);
    for (const std::size_t step : {std::size_t{1}, std::size_t{7}, std::size_t{64}, std::size_t{97}}) {
        koi::detail::Sha256 streamed;
        for (std::size_t offset = 0; offset < bytes.size(); offset += step) {
            streamed.update(bytes.subspan(offset, std::min(step, bytes.size() - offset)));
        }
        require(streamed.finish() == expected,
                "streaming SHA-256 must match one-shot digest across block boundaries");
    }
}

void test_path_utf8_validation_and_roundtrip() {
    require(koi::detail::is_valid_utf8("engines/koi.nnue"), "ASCII path must validate as UTF-8");
    require(koi::detail::is_valid_utf8("caf\xC3\xA9/\xE2\x99\x94/\xF0\x9F\xA6\x80.bin"),
            "valid 2-, 3-, and 4-byte UTF-8 sequences must validate");
    require(!koi::detail::is_valid_utf8("\xC0\xAF"), "overlong 2-byte sequence must be rejected");
    require(!koi::detail::is_valid_utf8("\xE0\x80\xAF"), "overlong 3-byte sequence must be rejected");
    require(!koi::detail::is_valid_utf8("\xED\xA0\x80"), "UTF-16 surrogate must be rejected");
    require(!koi::detail::is_valid_utf8("\xF4\x90\x80\x80"), "codepoint > U+10FFFF must be rejected");
    require(!koi::detail::is_valid_utf8("\xE2\x99"), "truncated multibyte sequence must be rejected");

    const std::filesystem::path roundtrip = koi::detail::path_from_utf8("dir/caf\xC3\xA9.nnue");
    require(koi::detail::path_to_utf8(roundtrip) == "dir/caf\xC3\xA9.nnue",
            "UTF-8 path must round-trip cleanly");
    require(koi::detail::display_filename(roundtrip) == "caf\xC3\xA9.nnue",
            "display_filename must return UTF-8 basename");
    require(koi::detail::display_filename(std::filesystem::path{"dir/"}) == "dir/",
            "display_filename must fall back to full path when basename is empty");
}

void test_current_executable_path_and_feature_extraction_paths() {
    const std::filesystem::path exe = koi::current_executable_path();
    std::error_code error;
    require(!exe.empty() && std::filesystem::is_regular_file(exe, error) && !error,
            "current_executable_path must resolve to an existing regular file");
    require(koi::detail::path_to_utf8(exe.filename()).contains("koi_core_tests"),
            "current_executable_path must identify the running test executable");

    const koi::GameState state = koi::GameState::startpos();
    const std::uint64_t misses_initial = state.position_feature_cache_misses();

    koi::PositionFeatures uncached{};
    state.position_features_uncached(uncached);
    require(state.position_feature_cache_misses() == misses_initial,
            "position_features_uncached must not touch or increment cache misses");

    koi::PositionFeatures cached_first{};
    const bool rebuilt_first = state.position_features_into(cached_first);
    require(rebuilt_first && state.position_feature_cache_misses() == misses_initial + 1,
            "first position_features_into on a fresh state must report a rebuild");
    require(same_features(cached_first, uncached),
            "position_features_into and position_features_uncached must produce identical snapshots");

    koi::PositionFeatures cached_second{};
    const bool rebuilt_second = state.position_features_into(cached_second);
    require(!rebuilt_second && state.position_feature_cache_misses() == misses_initial + 1,
            "second position_features_into must hit the cache without rebuilding");
    require(same_features(cached_second, cached_first),
            "cached position_features_into must match the rebuilt snapshot");
}

int main(int argc, char** argv) {
    const std::vector<koi::test::TestCase> tests{
        {"consistency snapshot agrees with live state", test_consistency_snapshot_agrees_with_the_live_state},
        {"move format_uci matches uci", test_move_format_uci_matches_uci_without_allocating},
        {"debug log lifecycle and concurrency", test_debug_log_lifecycle_path_resolution_and_concurrency},
        {"NoInitArray and SearchBudget contracts", test_no_init_array_and_search_budget_contracts},
        {"move malformed rejection and corner roundtrip", test_move_parsing_rejects_malformed_and_roundtrips_corners},
        {"SHA-256 FIPS vectors and streaming", test_sha256_fips_vectors_and_streaming},
        {"UTF-8 path validation and roundtrip", test_path_utf8_validation_and_roundtrip},
        {"current_executable_path and feature extraction paths",
         test_current_executable_path_and_feature_extraction_paths},
        {"default position", test_default_position_has_initial_fen_and_twenty_moves},
        {"legal UCI sequence", test_legal_uci_sequence_updates_position},
        {"native position undo and key", test_native_position_undo_restores_state_and_key},
        {"special moves", test_special_move_positions_accept_valid_uci_moves},
        {"malformed FEN rejection", test_malformed_fens_are_rejected_transactionally},
        {"back-rank pawn rejection", test_pawns_on_back_ranks_are_rejected_transactionally},
        {"en-passant state validation", test_incoherent_en_passant_targets_are_rejected_transactionally},
        {"adjacent king rejection", test_adjacent_kings_are_rejected_transactionally},
        {"castling-rights validation", test_castling_rights_require_the_standard_pieces},
        {"triple-check rejection", test_impossible_triple_check_is_rejected_transactionally},
        {"strict material and double-check rejection", test_strict_material_and_double_check_limits_are_transactional},
        {"invalid UCI rejection", test_invalid_uci_is_rejected_transactionally},
        {"malformed UCI rejection", test_malformed_uci_is_rejected_transactionally},
        {"compatibility position forwarding", test_position_forwards_fen_and_move_application},
        {"native search state contract", test_native_position_exposes_search_state_contract},
        {"checkmate and stalemate", test_checkmate_and_stalemate_have_no_legal_moves},
        {"position feature freshness", test_position_features_refresh_after_make_and_unmake},
        {"position feature concurrent reads", test_position_features_are_safe_for_concurrent_const_reads},
        {"position feature concurrent copy", test_copying_a_const_state_is_safe_while_its_feature_cache_is_populated},
        {"native feature replay", test_position_features_match_the_native_board_after_replay},
        {"tactical checking horizon", test_tactical_generation_omits_quiet_checks_after_the_checking_horizon},
        {"metadata SEE cache", test_move_metadata_caches_see_and_rejects_stale_positions},
        {"fabricated metadata rejection", test_fabricated_metadata_is_rejected_by_native_legality},
        {"tactical quiet-check probe budget", test_tactical_generation_skips_quiet_check_probes_when_disabled},
        {"fast quiet-check differential", test_fast_quiet_check_flags_match_exhaustive_move_descriptions},
        {"tactical list differential", test_tactical_generation_matches_the_filtered_full_list},
    };

    return koi::test::run_tests(tests, argc, argv);
}
