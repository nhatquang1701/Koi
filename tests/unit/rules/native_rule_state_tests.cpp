#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "koi/game_state.hpp"
#include "koi/detail/attack_tables.hpp"
#include "koi/detail/compatibility_mirror.hpp"
#include "koi/detail/feature_state.hpp"
#include "koi/position.hpp"

#include "koi_test_support.hpp"

namespace {

using koi::GameState;
using koi::Move;
using koi::Square;

using koi::test::require;

Move require_move(std::string_view uci) {
    return koi::test::require_value(Move::parse_uci(uci), "test move must parse");
}

GameState require_state(std::string_view fen) {
    return koi::test::require_value(koi::GameState::from_fen(fen),
                                    "test FEN must construct a game state");
}

void test_fen_rule_state_and_position_facade() {
    const GameState castling = require_state("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 17 42");
    const GameState en_passant = require_state(
        "rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 2");
    require(castling.castling_rights() == koi::kAllCastlingRights,
            "FEN castling rights must be preserved");
    require(castling.halfmove_clock() == 17 && castling.fullmove_number() == 42,
            "FEN clocks must be preserved");
    require(en_passant.en_passant_square() == *Square::parse("e6"),
            "FEN en-passant target must be preserved");

    const koi::Position position(castling.fen());
    require(position.castling_rights() == koi::kAllCastlingRights &&
                position.halfmove_clock() == 17 && position.fullmove_number() == 42,
            "Position must expose the same native rule state");
    require(position.piece_bitboard(koi::PieceType::king, koi::Color::white) == (std::uint64_t{1} << 4) &&
                position.piece_bitboard(koi::PieceType::king, koi::Color::black) == (std::uint64_t{1} << 60) &&
                position.piece_bitboard(koi::PieceType::rook, koi::Color::white) ==
                    ((std::uint64_t{1} << 0) | (std::uint64_t{1} << 7)) &&
                position.piece_bitboard(koi::PieceType::rook, koi::Color::black) ==
                    ((std::uint64_t{1} << 56) | (std::uint64_t{1} << 63)),
            "Position must expose incrementally maintained piece bitboards");
}

void test_compatibility_mirror_owns_only_shadow_state_and_history() {
    constexpr std::string_view fen =
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1";
    const auto parsed = GameState::from_fen(fen);
    require(parsed.has_value(), "ownership seam fixture must be valid");
    const auto move = Move::parse_uci("e1g1");
    require(move.has_value(), "ownership seam move must parse");
    const auto metadata = parsed->describe_move(*move);
    require(metadata.has_value(), "ownership seam move must have metadata");

    koi::Position native(fen);
    koi::detail::CompatibilityMirror mirror;
    require(mirror.set_fen(fen), "compatibility mirror must accept a valid native FEN");
    require(mirror.matches(native),
            "a freshly initialized compatibility mirror must match the native authority");
    require(mirror.apply_generated_move(*metadata, true),
            "the mirror must apply generated special-move metadata transactionally");

    koi::Position child(native);
    require(child.make_generated_move(metadata->move),
            "the native authority must apply the same generated special move");
    require(mirror.matches(child),
            "mirror state must match the independently advanced native state");
    require(mirror.history_size() == 1 && !mirror.last_move_is_null(),
            "normal mirror moves must add one non-null shadow history record");
    require(mirror.undo_move(), "the mirror must undo its own normal history record");
    require(mirror.matches(native) && mirror.history_size() == 0,
            "undoing the mirror must restore its source state without native mutation");

    require(mirror.apply_null_move(), "the mirror must own null-move shadow transitions");
    require(mirror.last_move_is_null(), "a null transition must be identifiable in shadow history");
    require(mirror.undo_null_move() && mirror.history_size() == 0,
            "the mirror null transition must be independently reversible");

    constexpr std::string_view start_fen =
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    require(mirror.set_fen(start_fen),
            "the mirror failure fixture must reset to a legal start position");
    require(mirror.apply_move(require_move("e2e4")),
            "the mirror failure fixture must establish a valid shadow history record");
    const std::uint64_t failed_move_key = mirror.position_key();
    const std::size_t failed_move_history = mirror.history_size();
    require(!mirror.apply_move(require_move("e2e5")),
            "an illegal mirror move must be rejected without a transition");
    require(mirror.position_key() == failed_move_key &&
                mirror.history_size() == failed_move_history,
            "a rejected mirror move must preserve the prior shadow state and history");
}

void ownership_feature_builder(const koi::Position& position,
                               koi::PositionFeatures& features) noexcept {
    features.side_to_move = position.side_to_move();
    features.fullmove_number = position.fullmove_number();
}

void test_feature_state_owns_cache_publication_and_invalidation() {
    const koi::Position native;
    koi::detail::FeatureState cache;
    const std::uint64_t key = native.position_key();

    const koi::PositionFeatures first = cache.get_or_compute(
        0, key, native, ownership_feature_builder);
    const koi::PositionFeatures second = cache.get_or_compute(
        0, key, native, ownership_feature_builder);
    require(first.side_to_move == koi::Color::white && second.fullmove_number == 1,
            "feature ownership seam must return the builder's published value");
    require(cache.cache_misses() == 1,
            "a repeated feature request must be served from the published cache without rebuilding");

    cache.invalidate(0);
    (void)cache.get_or_compute(0, key, native, ownership_feature_builder);
    require(cache.cache_misses() == 2,
            "invalidating one position slot must force exactly one subsequent rebuild");
}

void test_claimable_and_automatic_repetition_thresholds() {
    GameState state = GameState::startpos();
    constexpr std::string_view cycle[] = {"g1f3", "g8f6", "f3g1", "f6g8"};
    for (const std::string_view uci : cycle) require(state.make_move(require_move(uci)), "cycle move must be legal");
    require(state.repetition_count() == 2 && state.is_repetition_sensitive() &&
                !state.can_claim_threefold_repetition() && !state.is_terminal(),
            "twofold repetition must be sensitive but non-terminal");

    for (const std::string_view uci : cycle) require(state.make_move(require_move(uci)), "cycle move must be legal");
    require(state.repetition_count() == 3 && state.can_claim_threefold_repetition() &&
                state.draw_status() == koi::DrawStatus::claimable_threefold && !state.is_terminal(),
            "threefold repetition must be claimable, not automatic");

    for (int iteration = 0; iteration < 2; ++iteration) {
        for (const std::string_view uci : cycle) {
            require(state.make_move(require_move(uci)), "cycle move must be legal");
        }
    }
    require(state.repetition_count() == 5 && state.is_automatic_fivefold_repetition() &&
                state.draw_status() == koi::DrawStatus::automatic_fivefold && state.is_terminal(),
            "fivefold repetition must be automatic and terminal");
}

void test_move_clock_checkmate_and_dead_position_rules() {
    GameState fifty = require_state("4k3/8/8/8/8/8/8/R3K3 w - - 99 1");
    require(fifty.make_move(require_move("a1a2")) && fifty.can_claim_fifty_move_draw() &&
                fifty.draw_status() == koi::DrawStatus::claimable_fifty_move && !fifty.is_terminal(),
            "the 50-move threshold must remain claimable");

    const GameState seventy_five = require_state("4k3/8/8/8/8/8/8/R3K3 w - - 150 1");
    require(seventy_five.is_automatic_seventy_five_move_draw() && seventy_five.is_terminal(),
            "the 75-move threshold must be automatic and terminal");

    const GameState checkmate = require_state("7k/6Q1/5K2/8/8/8/8/8 b - - 150 1");
    require(!checkmate.is_automatic_seventy_five_move_draw() &&
                checkmate.draw_status() == koi::DrawStatus::none && checkmate.is_terminal(),
            "checkmate must take precedence over the 75-move rule");

    const GameState kings = require_state("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    require(kings.is_dead_position() && kings.draw_status() == koi::DrawStatus::dead_position &&
                kings.is_terminal(), "king versus king must be a dead position");

    const GameState kn_vs_k = require_state("4k3/8/8/8/8/8/8/4K1N1 w - - 0 1");
    require(kn_vs_k.is_dead_position() && kn_vs_k.draw_status() == koi::DrawStatus::dead_position,
            "KN vs K must be a dead position");
    const GameState same_bishops = require_state("8/8/4k3/8/2b5/8/4K3/3B4 w - - 0 1");
    require(same_bishops.is_dead_position() &&
                same_bishops.draw_status() == koi::DrawStatus::dead_position,
            "same-colored bishops must be a dead position");
    const GameState opp_bishops = require_state("8/8/4k3/8/3B4/8/4K3/3b4 w - - 0 1");
    require(!opp_bishops.is_dead_position() && !opp_bishops.is_terminal(),
            "opposite-colored bishops must stay live");
    const GameState kn_vs_kn = require_state("4k3/8/8/8/8/8/3n4/3NK3 w - - 0 1");
    require(!kn_vs_kn.is_dead_position() && !kn_vs_kn.is_terminal(),
            "KN vs KN must stay live");
    const GameState knn_vs_k = require_state("8/8/8/8/8/8/8/KNN4k w - - 0 1");
    require(!knn_vs_k.is_dead_position() && knn_vs_k.draw_status() == koi::DrawStatus::none &&
                !knn_vs_k.is_terminal(),
            "KNN vs K has legal helpmates under FIDE 5.2.2 and must stay live");
    const GameState knn_mate = require_state("k7/2N5/NK6/8/8/8/8/8 b - - 0 1");
    require(!knn_mate.is_dead_position() && !knn_mate.is_forced_draw() &&
                knn_mate.draw_status() == koi::DrawStatus::none && knn_mate.in_check() &&
                !knn_mate.has_legal_move() && knn_mate.is_terminal(),
            "a legal KNN vs K checkmate must not be classified as a dead-position draw");

    const GameState locked = require_state(
        "8/2b1k3/7p/p1p1p2P/PpP1P3/1P1BK3/8/8 w - - 0 1");
    // The bishops can leave their diagonals and a legal helpmate exists
    // (White Kb6, Bb7 vs Black Ka8, Bb8), so this is not a dead position.
    require(!locked.is_dead_position() && !locked.is_terminal(),
            "a locked pawn wall with mobile bishops is not a dead position");
    const GameState live = require_state("4k3/8/8/8/8/8/4P3/4K1B1 w - - 0 1");
    require(!live.is_dead_position(), "a mobile pawn position must remain live");
}

void test_locked_wall_dead_position_survives_make_unmake() {
    // Every make/unmake round trip must restore the wall board, the
    // dead-position verdict, and the maintained position state together.
    GameState state = require_state("8/2b1k3/7p/p1p1p2P/PpP1P3/1P1BK3/8/8 w - - 0 1");
    require(!state.is_dead_position() && state.draw_status() != koi::DrawStatus::dead_position,
            "the locked pawn wall must not be treated as a dead position");
    const std::string original_fen = state.fen();
    const std::vector<koi::Move> moves = state.legal_moves();
    require(!moves.empty(), "the locked wall still has legal moves");
    for (const koi::Move move : moves) {
        require(state.make_move(move), "wall move must be legal");
        require(state.unmake_move(), "wall move must unmake");
        require(state.fen() == original_fen && !state.is_dead_position(),
                "unmake must restore the wall board and its live verdict");
    }
}

void test_make_unmake_and_special_move_rules() {
    GameState state = require_state("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 17 42");
    const std::string original_fen = state.fen();
    const auto original_key = state.position_key();
    require(state.make_move(require_move("e1g1")) && state.unmake_move(),
            "castling must make and unmake");
    require(state.fen() == original_fen && state.position_key() == original_key &&
                state.castling_rights() == koi::kAllCastlingRights,
            "castling unmake must restore all rule state");

    GameState promotions = require_state("k7/1P6/8/8/8/8/8/7K w - - 0 1");
    for (const std::string_view uci : {"b7b8n", "b7b8b", "b7b8r", "b7b8q"}) {
        const Move move = require_move(uci);
        require(promotions.is_legal(move) && promotions.make_move(move) && promotions.unmake_move(),
                "all promotion types must make and unmake legally");
    }
    const GameState ep_pin = require_state("7k/8/8/r4pPK/8/8/8/8 w - f6 0 1");
    require(!ep_pin.is_legal(require_move("g5f6")),
            "en-passant exposing the king to a rook must be rejected");
}

void test_king_move_legality_ignores_the_vacated_origin() {
    // The rook on a2 checks the king on b2.  After b2c2 the b2 square is
    // empty, so the rook attacks c2 even though the current occupancy still
    // shows the king blocking the ray; the direct king-move test must reject
    // it while keeping the capture and the steps off the ray legal.
    const GameState checked = require_state("7k/8/8/8/8/8/rK6/8 w - - 0 1");
    require(!checked.is_legal(require_move("b2c2")),
            "a king must not step along the checking ray it vacates");
    require(checked.is_legal(require_move("b2a2")),
            "capturing the checking rook must stay legal");
    require(checked.is_legal(require_move("b2b3")) && checked.is_legal(require_move("b2c1")),
            "king steps off the checking ray must stay legal");
    require(!checked.is_legal(require_move("b2a1")) && !checked.is_legal(require_move("b2a3")),
            "king steps onto the rook's file must stay illegal");

    // Quiet positions exercise the same direct test without a check.
    const GameState quiet = require_state("7k/8/8/8/8/8/r7/1K6 w - - 0 1");
    require(quiet.is_legal(require_move("b1c1")) && quiet.is_legal(require_move("b1a2")),
            "quiet king moves away from the rook must stay legal");
    require(!quiet.is_legal(require_move("b1b2")) && !quiet.is_legal(require_move("b1c2")) &&
                !quiet.is_legal(require_move("b1a1")),
            "quiet king moves onto attacked squares must stay illegal");

    // Castling is validated during generation and must keep working.
    const GameState castling = require_state("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
    require(castling.is_legal(require_move("e1g1")) && castling.is_legal(require_move("e1c1")),
            "castling must stay legal on both sides");
    const GameState blocked = require_state("r3k2r/8/8/8/8/8/6b1/R3K2R w KQkq - 0 1");
    require(!blocked.is_legal(require_move("e1g1")) && blocked.is_legal(require_move("e1c1")),
            "an attacked transit square must keep kingside castling illegal");
}

void test_check_evasions_are_screened_before_the_probe() {
    // A rook checks along the first rank; only the interposition on f1 and
    // king steps off the rank answer it.  Everything else must be rejected
    // without applying the move.
    const GameState blocked = require_state("4k3/8/8/8/8/3B4/8/4K2r w - - 0 1");
    require(blocked.is_legal(require_move("d3f1")),
            "an interposition on the checking ray must stay legal");
    require(!blocked.is_legal(require_move("d3e4")) && !blocked.is_legal(require_move("d3c4")),
            "bishop moves off the checking ray must stay illegal");
    require(blocked.is_legal(require_move("e1d2")) && blocked.is_legal(require_move("e1e2")) &&
                blocked.is_legal(require_move("e1f2")),
            "king steps off the checking rank must stay legal");
    require(!blocked.is_legal(require_move("e1d1")) && !blocked.is_legal(require_move("e1f1")),
            "king steps along the checking rank must stay illegal");

    // A pawn check can be answered by an en-passant capture of the checker
    // even though the capture lands behind it.
    const GameState pawn_check = require_state("4k3/8/8/3pP3/4K3/8/8/8 w - d6 0 1");
    require(pawn_check.is_legal(require_move("e5d6")),
            "capturing the checking pawn en passant must stay legal");
    require(!pawn_check.is_legal(require_move("e5e6")),
            "a pawn push that ignores the check must stay illegal");
    require(pawn_check.is_legal(require_move("e4d5")),
            "capturing the checking pawn with the king must stay legal");

    // A double check can only be answered by a king move; the knight cannot
    // capture or block both checkers.
    const GameState double_check = require_state("4k3/8/8/8/8/8/1q6/K1r2N2 w - - 0 1");
    require(double_check.is_legal(require_move("a1b2")),
            "capturing one checker of a double check must stay legal");
    require(!double_check.is_legal(require_move("f1e3")) &&
                !double_check.is_legal(require_move("f1d2")) &&
                !double_check.is_legal(require_move("a1b1")) &&
                !double_check.is_legal(require_move("a1a2")),
            "non-king moves against a double check must stay illegal");
}

void test_en_passant_identity_requires_a_legal_capture() {
    GameState pinned = require_state("7k/5p2/8/r5PK/8/8/8/8 b - - 0 1");
    const Move double_push = require_move("f7f5");
    require(pinned.is_legal(double_push),
            "the pinned en-passant fixture must recognize the pawn double push as legal");
    const bool moved = pinned.make_move(double_push);
    require(moved,
            "the pinned en-passant fixture must allow the pawn double push");
    const auto synchronized = pinned.consistency_snapshot();
    require(synchronized.consistent(),
            "canonical unusable en-passant state must remain native/shadow consistent");
    require(!pinned.is_legal(require_move("g5f6")),
            "the adjacent pawn must remain unable to capture en passant through its pin");

    const GameState without_target = require_state("7k/8/8/r4pPK/8/8/8/8 w - - 0 2");
    require(pinned.en_passant_square().index() == Square::kInvalid &&
                pinned.position_key() == without_target.position_key(),
            "an unusable en-passant target must not alter the native repetition identity");

    const GameState capturable = require_state("7k/8/8/5pP1/7K/8/8/8 w - f6 0 2");
    const GameState capturable_without_target = require_state(
        "7k/8/8/5pP1/7K/8/8/8 w - - 0 2");
    require(capturable.is_legal(require_move("g5f6")) &&
                capturable.position_key() != capturable_without_target.position_key(),
            "a legal en-passant capture must remain part of the native repetition identity");
}

void test_spec_fen_en_passant_field_is_canonicalized() {
    // Strict FEN (and many GUIs/exporters) writes the en-passant target after
    // every double push even when no legal capture exists.  The native parser
    // used to keep that square while the shadow dropped it, so the completion
    // gate saw a native/shadow inconsistency and replaced the searched move
    // with the alphabetically first legal move.
    GameState strict_ep = require_state("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1");
    require(strict_ep.en_passant_square().index() == Square::kInvalid,
            "an unusable FEN en-passant square must be canonicalized away");
    require(strict_ep.native_shadow_consistent(),
            "the canonicalized FEN en-passant field must keep native and shadow consistent");
    require(strict_ep.consistency_snapshot().consistent(),
            "a spec-conforming FEN must not desynchronise the completion snapshot");

    // A capturable en-passant target must survive canonicalization.
    GameState capturable = require_state("7k/8/8/5pP1/7K/8/8/8 w - f6 0 2");
    require(capturable.en_passant_square() == *Square::parse("f6"),
            "a legal en-passant capture must keep the FEN target square");
}

void test_illegal_en_passant_identity_repeats_with_the_shadow() {
    // The e5 pawn is pinned against the e8 rook, so after d7d5 the native key
    // drops the unusable en-passant square. The shadow must count the same
    // repetition when the position recurs, otherwise the completion gate sees
    // disagreeing rule states.
    GameState state = require_state("4r1k1/3p4/8/4P3/8/8/8/R3K3 b - - 0 1");
    require(state.make_move(require_move("d7d5")),
            "the pinned en-passant double push must be legal");
    require(state.en_passant_square().index() == Square::kInvalid,
            "an unusable en-passant target must not remain in the native state");

    for (const std::string_view uci : {"a1a2", "e8f8", "a2a1", "f8e8"}) {
        require(state.make_move(require_move(uci)),
                "the repetition shuffle must stay legal");
    }

    require(state.repetition_count() == 2,
            "the shuffled position must count as the second occurrence");
    const koi::PositionConsistencySnapshot snapshot = state.consistency_snapshot();
    require(snapshot.native_repetition_count == snapshot.shadow_repetition_count &&
                snapshot.shadow_repetition_count == 2,
            "native and shadow repetition counts must agree across an unusable "
            "en-passant target");
    require(snapshot.consistent(),
            "the rule states must stay consistent across the repetition cycle");
}

void test_long_replays_keep_the_recent_history_window() {
    // A game may run past the fixed snapshot capacity. The replay must keep
    // applying legal moves by dropping the oldest snapshot instead of
    // rejecting the whole command and answering a stale position.
    GameState state = GameState::startpos();
    constexpr std::string_view cycle[] = {"g1f3", "g8f6", "f3g1", "f6g8"};
    constexpr int cycles = 80;
    int ply = 0;
    for (int repetition = 0; repetition < cycles; ++repetition) {
        for (const std::string_view uci : cycle) {
            const bool applied = state.make_move(require_move(uci));
            require(applied,
                    "a long replay must keep accepting legal moves past the "
                    "snapshot capacity (rejected " + std::string(uci) + " at ply " +
                        std::to_string(ply) + " in " + state.fen() + ")");
            ++ply;
        }
    }

    require(state.fen().starts_with("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"),
            "a long replay must end on the expected board");
    require(state.repetition_count() >= 3,
            "the retained window must still see the repetition");
    require(state.consistency_snapshot().consistent(),
            "a saturated history window must keep native and shadow consistent");
}

void test_generated_move_transaction_preserves_shadow_consistency() {
    const GameState root = GameState::startpos();
    const std::string original_fen = root.fen();
    const std::uint64_t original_key = root.position_key();
    const std::vector<koi::MoveMetadata> moves = root.legal_moves_with_metadata();
    require(moves.size() == 20, "generated move transaction fixture must contain all start moves");

    for (const koi::MoveMetadata& metadata : moves) {
        GameState child = root;
        require(child.make_generated_move(metadata),
                "metadata from the native legal generator must apply transactionally");
        require(child.consistency_snapshot().consistent(),
                "generated move transaction must keep native and shadow state synchronized");
        require(child.unmake_move(), "generated move transaction must unmake");
        require(child.fen() == original_fen && child.position_key() == original_key,
                "generated move transaction must restore the exact root state");
    }
}

void test_search_move_transaction_preserves_shadow_consistency() {
    const GameState root = GameState::startpos();
    const std::string original_fen = root.fen();
    const std::uint64_t original_key = root.position_key();
    const std::vector<koi::MoveMetadata> moves = root.legal_moves_with_metadata();
    require(moves.size() == 20, "search move transaction fixture must contain all start moves");

    for (const koi::MoveMetadata& metadata : moves) {
        GameState child = root;
        require(child.make_search_move(metadata),
                "metadata from the native legal generator must apply through the search path");
        require(child.consistency_snapshot().consistent(),
                "search move transaction must keep native and shadow state synchronized");
        require(child.unmake_move(), "search move transaction must unmake");
        require(child.fen() == original_fen && child.position_key() == original_key,
                "search move transaction must restore the exact root state");
    }
}

void test_fixed_buffer_legal_generation_matches_vector_api() {
    const koi::Position position;
    std::array<Move, koi::kMaximumLegalMoves> buffer{};
    const std::size_t count = position.legal_moves_into(buffer);
    const std::vector<Move> vector_moves = position.legal_moves();
    require(count == vector_moves.size(),
            "fixed-buffer legal generation must return the vector move count");
    for (std::size_t index = 0; index < count; ++index) {
        require(buffer[index] == vector_moves[index],
                "fixed-buffer legal generation must preserve move ordering");
    }
}

void test_sparse_piece_set_preserves_ascending_source_square_order() {
    const koi::Position position("4k3/8/8/8/8/8/8/R3K3 w - - 0 1");
    const std::vector<std::string> expected{
        "a1b1", "a1c1", "a1d1", "a1a2", "a1a3", "a1a4", "a1a5", "a1a6",
        "a1a7", "a1a8", "e1f2", "e1f1", "e1d1", "e1d2", "e1e2"};
    const std::vector<Move> actual = position.legal_moves();
    require(actual.size() == expected.size(),
            "sparse position must generate all rook and king moves");
    for (std::size_t index = 0; index < expected.size(); ++index) {
        require(actual[index].uci() == expected[index],
                "piece iteration must preserve ascending source-square move order");
    }
}

void test_sparse_black_piece_set_preserves_ascending_source_square_order() {
    const koi::Position position("r3k3/8/8/8/8/8/8/4K3 b - - 0 1");
    const std::vector<std::string> expected{
        "a8b8", "a8c8", "a8d8", "a8a7", "a8a6", "a8a5", "a8a4", "a8a3",
        "a8a2", "a8a1", "e8f8", "e8f7", "e8e7", "e8d7", "e8d8"};
    const std::vector<Move> actual = position.legal_moves();
    require(actual.size() == expected.size(),
            "sparse black position must generate all rook and king moves");
    for (std::size_t index = 0; index < expected.size(); ++index) {
        require(actual[index].uci() == expected[index],
                "black piece iteration must preserve ascending source-square move order");
    }
}

std::uint64_t piece_bitboard_union(const koi::Position& position) {
    std::uint64_t occupied = 0;
    for (const koi::Color color : {koi::Color::white, koi::Color::black}) {
        for (const koi::PieceType type : {koi::PieceType::pawn, koi::PieceType::knight,
                                          koi::PieceType::bishop, koi::PieceType::rook,
                                          koi::PieceType::queen, koi::PieceType::king}) {
            occupied |= position.piece_bitboard(type, color);
        }
    }
    return occupied;
}

void test_occupied_squares_track_make_unmake_transactions() {
    const std::vector<std::string> fens{
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "4k3/8/8/8/8/8/8/R3K3 w - - 0 1",
        "k7/1P6/8/8/8/8/8/7K w - - 0 1",
        "7k/8/8/5pP1/7K/8/8/8 w - f6 0 2",
    };
    for (const std::string& fen : fens) {
        const GameState root = require_state(fen);
        koi::Position native(fen);
        require(native.occupied_squares() == piece_bitboard_union(native),
                "fresh native occupancy must match the piece-bitboard union");
        const std::vector<koi::MoveMetadata> moves = root.legal_moves_with_metadata();
        for (const koi::MoveMetadata& metadata : moves) {
            koi::Position child(native);
            require(child.make_generated_move(metadata.move),
                    "generated moves must apply to the native position");
            require(child.occupied_squares() == piece_bitboard_union(child),
                    "native occupancy must match the piece-bitboard union after a made move");
            require(child.unmake_move(), "made moves must unmake");
            require(child.occupied_squares() == piece_bitboard_union(child),
                    "native occupancy must be restored by unmake");
        }
    }
}

void test_slider_attack_tables_match_the_ray_reference() {
    // The production slider queries must agree with a ray computation built
    // from the public ray tables and the nearest-blocker query.  On x86-64
    // Release this compares the PEXT bitboard tables against the reference;
    // elsewhere both sides are the ray path, which keeps the check honest.
    const auto ray_slider = [](int square, std::uint64_t occupied,
                               const std::array<int, 4>& directions) {
        std::uint64_t attacks = 0;
        for (const int direction : directions) {
            const std::uint64_t ray = koi::detail::ray_attacks(square, direction);
            if (ray == 0) continue;
            const int first = koi::detail::nearest_blocker(square, direction, occupied);
            attacks |= first < 0 ? ray : ray ^ koi::detail::ray_attacks(first, direction);
        }
        return attacks;
    };
    const std::array<int, 4> bishop_directions = {1, 3, 5, 7};
    const std::array<int, 4> rook_directions = {0, 2, 4, 6};

    std::uint64_t rng = 0x9E3779B97F4A7C15ULL;
    const auto next_random = [&rng]() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        return rng;
    };

    std::vector<std::uint64_t> occupancies;
    occupancies.push_back(0);
    occupancies.push_back(~std::uint64_t{0});
    for (int square = 0; square < 64; ++square) {
        const std::uint64_t single = std::uint64_t{1} << square;
        occupancies.push_back(single);
        occupancies.push_back(single | (std::uint64_t{1} << (63 - square)));
    }
    for (int sample = 0; sample < 128; ++sample) {
        std::uint64_t occupancy = 0;
        for (int draw = 0; draw < 3; ++draw) {
            occupancy |= next_random();
        }
        occupancies.push_back(occupancy);
    }

    for (const std::uint64_t occupied : occupancies) {
        for (int square = 0; square < 64; ++square) {
            const std::uint64_t bishop_expected = ray_slider(square, occupied, bishop_directions);
            const std::uint64_t rook_expected = ray_slider(square, occupied, rook_directions);
            require(koi::detail::bishop_attacks(square, occupied) == bishop_expected,
                    "bishop attacks must match the ray reference");
            require(koi::detail::rook_attacks(square, occupied) == rook_expected,
                    "rook attacks must match the ray reference");
            require(koi::detail::queen_attacks(square, occupied) ==
                        (bishop_expected | rook_expected),
                    "queen attacks must equal the bishop/rook union");
        }
    }
    require(koi::detail::bishop_attacks(-1, 0) == 0 && koi::detail::rook_attacks(64, 0) == 0,
            "out-of-range slider queries must answer zero");
}

void test_bounded_legal_move_count_and_checking_move_probe() {
    const std::array<std::string_view, 5> count_fens{
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "4k3/8/8/8/8/8/4Q3/4K3 b - - 0 1",
        "r3k2r/8/8/8/8/8/8/4K2R b Kkq - 0 1",
        "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
        "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1",
    };
    for (const std::string_view fen : count_fens) {
        const GameState state = require_state(fen);
        const koi::Position pos(state.fen());
        const std::size_t full_count = state.legal_moves().size();
        for (const std::size_t limit : {std::size_t{0}, std::size_t{1}, std::size_t{3},
                                        std::size_t{4}, std::size_t{20}, std::size_t{64}}) {
            const std::size_t expected = std::min(limit, full_count);
            require(state.count_legal_moves_up_to(limit) == expected &&
                        pos.count_legal_moves_up_to(limit) == expected,
                    "bounded legal move count must match min(limit, total) and stop early");
        }
    }

    struct CheckCase {
        std::string_view fen;
        bool expected;
    };
    const std::array<CheckCase, 11> check_cases{{
        {"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", false},
        {"4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1", true},
        {"4k3/8/8/3N4/8/8/8/4K3 w - - 0 1", true},
        {"4k3/8/8/8/3N4/8/8/4K3 w - - 0 1", false},
        {"4k3/8/5P2/8/8/8/8/4K3 w - - 0 1", true},
        {"4k3/3P4/8/8/8/8/8/4K3 w - - 0 1", true},
        {"4k3/8/8/8/4N3/8/4R3/4K3 w - - 0 1", true},
        {"5k2/8/8/8/8/8/8/4K2R w K - 0 1", true},
        {"4k3/1P6/8/8/8/8/8/4K3 w - - 0 1", true},
        {"4k3/8/8/8/8/8/4Q3/4K3 b - - 0 1", false},
        {"4k3/8/8/8/8/8/8/4K3 w - - 0 1", false},
    }};
    for (const CheckCase& item : check_cases) {
        const GameState state = require_state(item.fen);
        const koi::Position pos(state.fen());
        koi::MoveMetadataList moves;
        state.legal_moves_with_metadata(moves, true, false, koi::CheckFlagMode::all_moves);
        const bool expected = std::any_of(
            moves.begin(), moves.end(),
            [](const koi::MoveMetadata& move) { return move.gives_check; });
        require(expected == item.expected &&
                    state.has_legal_checking_move() == item.expected &&
                    pos.has_legal_checking_move() == item.expected,
                "has_legal_checking_move must match exhaustive gives_check scan");
        const bool expected_tactical = std::any_of(
            moves.begin(), moves.end(),
            [](const koi::MoveMetadata& move) {
                return move.is_capture() || move.gives_check ||
                    move.move.promotion() != koi::Promotion::none;
            });
        require(state.has_legal_tactical_or_checking_move() == expected_tactical &&
                    pos.has_legal_tactical_or_checking_move() == expected_tactical,
                "has_legal_tactical_or_checking_move must match exhaustive tactical/check scan");
    }

    const std::array<std::string_view, 12> extra_tactical_fens{{
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",     // en-passant capture only
        "7k/P7/8/8/8/8/8/4K3 w - - 0 1",         // quiet promotion only (non-checking)
        "4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1",     // capture only (non-checking)
        "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",        // stalemate (no legal moves)
        "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",        // checkmate (in check, no legal moves)
        "4k3/8/8/8/8/8/4p3/4K3 w - - 0 1",       // in check with legal king capture evasion
        "4k3/8/8/8/4B3/8/4R3/4K3 w - - 0 1",     // discovered check by bishop moving off e-file
        "5k2/8/8/8/8/8/8/4K2R w K - 0 1",        // kingside castling gives check on f1
        "4k3/8/8/3pP3/8/8/4R3/4K3 w - d6 0 1",   // en-passant discovered check along e-file
        "8/8/8/3pP2k/8/8/8/4K3 w - d6 0 1",      // en-passant evades nothing, non-checking EP
        "3k4/4P3/8/8/8/8/8/4K3 w - - 0 1",       // quiet promotion (incl. knight underpromotion check)
        "4k3/8/8/8/4r3/8/4N3/4K3 w - - 0 1",     // pinned knight unable to give check (only quiet king moves)
    }};
    for (const std::string_view fen : extra_tactical_fens) {
        const GameState state = require_state(fen);
        const koi::Position pos(state.fen());
        koi::MoveMetadataList moves;
        state.legal_moves_with_metadata(moves, true, false, koi::CheckFlagMode::all_moves);
        const bool expected_tactical = std::any_of(
            moves.begin(), moves.end(),
            [](const koi::MoveMetadata& move) {
                return move.is_capture() || move.gives_check ||
                    move.move.promotion() != koi::Promotion::none;
            });
        require(state.has_legal_tactical_or_checking_move() == expected_tactical &&
                    pos.has_legal_tactical_or_checking_move() == expected_tactical,
                "has_legal_tactical_or_checking_move must match exhaustive scan on edge cases");
    }
}

void test_null_move_keeps_native_and_mirror_consistent() {
    GameState state = require_state(
        "r3k2r/ppp2ppp/2n1bn2/3qp3/3P4/2NB1N2/PPP2PPP/R2Q1RK1 w kq - 10 9");
    const std::string before = state.fen();
    require(state.make_null_move(), "the null-move consistency fixture must accept a null move");
    require(state.native_shadow_consistent(),
            "a tracked null move must keep the native and shadow clocks in sync");
    require(state.consistency_snapshot().consistent(),
            "a tracked null move must leave a consistent diagnostic snapshot");
    require(state.unmake_null_move(), "the null move must unmake");
    require(state.fen() == before, "unmaking the null move must restore the FEN");
}

void test_detached_state_make_move_uses_native_rules() {
    GameState state = require_state("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    const std::string before = state.fen();
    state.detach_mirror();
    const Move e2e4 = require_move("e2e4");
    require(state.make_move(e2e4),
            "a mirror-detached search state must accept a legal native move");
    require(state.unmake_move(), "the detached move must unmake");
    require(state.fen() == before, "unmaking on a detached state must restore the FEN");
}

void test_unpinned_knight_quick_legality_and_slider_between_mask_legality() {
    {
        // Ka1 has no king/pawn moves (c2 queen covers a2/b1/b2; a2 pawn blocks a2),
        // and the only legal moves belong to the unpinned knight on c1.
        const GameState knight_only = require_state("k7/8/8/8/8/8/p1q5/K1N5 w - - 0 1");
        const koi::Position knight_pos(knight_only.fen());
        require(knight_pos.node_entry_snapshot().has_quick_legal_move &&
                    knight_pos.has_legal_move() && knight_only.has_legal_move(),
                "unpinned knight must trigger loop-free has_quick_legal_move");
    }
    {
        // Pinned knight on e2 cannot step sideways; Ke1 has legal escapes so
        // has_legal_move() is true, while has_quick_legal_move remains false.
        const GameState pinned_knight = require_state("4k3/8/8/8/8/4r3/4N3/4K3 w - - 0 1");
        const koi::Position pinned_pos(pinned_knight.fen());
        require(!pinned_pos.node_entry_snapshot().has_quick_legal_move &&
                    pinned_pos.has_legal_move() && pinned_knight.has_legal_move(),
                "pinned knight must not satisfy has_quick_unpinned_legal_move");
    }

    const std::array<std::string_view, 3> slider_fens{{
        "4k3/8/8/3p1P2/8/1B3P2/8/4K3 w - - 0 1",
        "4k3/8/3r4/8/1p1R2N1/8/3P4/4K3 w - - 0 1",
        "4k3/8/3p4/4n3/1P1Q1p2/2B5/3P4/4K3 w - - 0 1",
    }};
    const std::array<std::string_view, 12> candidate_ucis{{
        "b3a2", "b3c4", "b3d5", "b3e6", "b3f3", "b3f7",
        "d4b4", "d4d6", "d4d7", "d4g4",
        "d4b2", "d4f4",
    }};
    for (const std::string_view fen : slider_fens) {
        const GameState state = require_state(fen);
        const koi::Position pos(state.fen());
        std::array<Move, koi::kMaximumLegalMoves> legal_buf{};
        const std::size_t legal_count = state.legal_moves_into(legal_buf);
        const auto in_legal_list = [&](const Move& m) {
            return std::any_of(legal_buf.begin(), legal_buf.begin() + legal_count,
                               [&](const Move& item) { return item == m; });
        };
        for (std::size_t i = 0; i < legal_count; ++i) {
            require(state.is_legal(legal_buf[i]) && pos.is_legal(legal_buf[i]),
                    "every generated slider legal move must pass is_legal");
        }
        for (const std::string_view uci : candidate_ucis) {
            const Move m = require_move(uci);
            const bool expected = in_legal_list(m);
            require(state.is_legal(m) == expected && pos.is_legal(m) == expected,
                    "between_mask slider is_legal must match exhaustive legal generation");
        }
    }
}

void test_concurrent_const_position_queries_are_race_free() {
    struct ProbeFixture {
        koi::Position position;
        std::vector<Move> probe_moves;
        std::vector<bool> expected_legal;
        std::size_t expected_count = 0;
        bool expected_has_legal = false;
        bool expected_terminal = false;
    };

    const auto make_fixture = [](std::string_view fen,
                                 std::initializer_list<std::string_view> ucis) {
        ProbeFixture fixture;
        require(fixture.position.set_fen(fen), "concurrent probe FEN must parse");
        const std::vector<Move> legal = fixture.position.legal_moves();
        fixture.expected_count = legal.size();
        fixture.expected_has_legal = fixture.position.has_legal_move();
        fixture.expected_terminal = fixture.position.is_terminal();
        for (const std::string_view uci : ucis) {
            const Move move = require_move(uci);
            fixture.probe_moves.push_back(move);
            fixture.expected_legal.push_back(fixture.position.is_legal(move));
        }
        return fixture;
    };

    const std::array<ProbeFixture, 3> fixtures{{
        // Horizontal en-passant pin + king moves along rank/file rays.
        make_fixture("8/8/8/K2pP2r/8/8/8/7k w - d6 0 1",
                     {"e5d6", "a5a4", "a5b5", "a5b4", "e5e6"}),
        // Legal en-passant + castling + king steps.
        make_fixture("r3k2r/ppp2ppp/8/3pP3/8/8/PPP2PPP/R3K2R w KQkq d6 0 1",
                     {"e5d6", "e1g1", "e1c1", "e1d1", "e1f1", "e1e2"}),
        // King in check along rank ray (step away along ray stays attacked).
        make_fixture("4k3/8/8/8/8/8/8/r3K2R w K - 0 1",
                     {"e1f1", "e1d1", "e1e2", "e1d2", "e1f2", "e1g1"}),
    }};

    std::atomic<bool> failed{false};
    constexpr int kThreads = 4;
    constexpr int kIterations = 500;
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&]() {
            std::array<Move, koi::kMaximumLegalMoves> buffer{};
            for (int iter = 0; iter < kIterations && !failed.load(std::memory_order_relaxed);
                 ++iter) {
                for (const ProbeFixture& fx : fixtures) {
                    if (fx.position.legal_moves_into(buffer) != fx.expected_count ||
                        fx.position.has_legal_move() != fx.expected_has_legal ||
                        fx.position.is_terminal() != fx.expected_terminal) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    for (std::size_t i = 0; i < fx.probe_moves.size(); ++i) {
                        if (fx.position.is_legal(fx.probe_moves[i]) != fx.expected_legal[i]) {
                            failed.store(true, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
            }
        });
    }
    for (std::thread& worker : workers) {
        worker.join();
    }
    require(!failed.load(std::memory_order_relaxed),
            "concurrent const Position legality queries must remain race-free and consistent");
}

void test_moved_from_position_supports_copy_assignment() {
    const std::string fen = "r3k2r/ppp2ppp/2n1bn2/3qp3/3P4/2NB1N2/PPP2PPP/R2Q1RK1 w kq - 10 9";
    koi::Position source(fen);
    koi::Position target;
    koi::Position moved_into(std::move(target));
    require(moved_into.fen() == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "move-constructed Position must receive the source state");

    // Copy-assigning into a moved-from Position must re-initialize its storage
    // rather than dereferencing a null pimpl pointer.
    target = source;
    require(target.fen() == source.fen() &&
                target.position_key() == source.position_key() &&
                target.legal_moves() == source.legal_moves(),
            "copy-assignment into a moved-from Position must produce an identical position");

    // Copy-assignment into a live Position must also update its state in place.
    koi::Position startpos;
    target = startpos;
    require(target.fen() == startpos.fen() &&
                target.position_key() == startpos.position_key(),
            "copy-assignment into a live Position must overwrite its state");
}

void test_feature_state_edge_cases_copy_and_concurrency() {
    const koi::Position startpos;
    const koi::Position after_e4("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
    const koi::Position after_e5("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2");

    koi::detail::FeatureState cache;

    // 1. Null builder resets destination to defaults without recording a miss.
    koi::PositionFeatures out{};
    out.fullmove_number = 99;
    require(!cache.get_or_compute_into(0, startpos.position_key(), startpos, nullptr, out),
            "null feature builder must report no cache miss");
    require(out.fullmove_number == 1 && cache.cache_misses() == 0,
            "null feature builder must value-initialize output and leave misses unchanged");

    // 2. Same slot with different key replaces cached value; out-of-range index bypasses slots.
    require(cache.get_or_compute_into(0, startpos.position_key(), startpos,
                                      ownership_feature_builder, out) &&
                out.side_to_move == koi::Color::white && out.fullmove_number == 1,
            "first build on slot 0 must miss and populate startpos features");
    require(!cache.get_or_compute_into(0, startpos.position_key(), startpos,
                                       ownership_feature_builder, out),
            "repeat lookup with matching key must hit cache");
    require(cache.get_or_compute_into(0, after_e4.position_key(), after_e4,
                                      ownership_feature_builder, out) &&
                out.side_to_move == koi::Color::black && out.fullmove_number == 1,
            "mismatched key on slot 0 must rebuild and overwrite cached value");
    require(!cache.get_or_compute_into(0, after_e4.position_key(), after_e4,
                                       ownership_feature_builder, out),
            "overwritten slot 0 must serve subsequent matching lookup from cache");

    require(cache.get_or_compute_into(2, after_e5.position_key(), after_e5,
                                      ownership_feature_builder, out) &&
                out.fullmove_number == 2,
            "slot 2 must populate independently");

    const std::size_t out_of_range = koi::detail::kMaximumGameStateHistory + 5;
    require(cache.get_or_compute_into(out_of_range, after_e5.position_key(), after_e5,
                                      ownership_feature_builder, out) &&
                out.fullmove_number == 2,
            "out-of-range cache_index must compute directly as a miss");
    require(cache.get_or_compute_into(out_of_range, after_e5.position_key(), after_e5,
                                      ownership_feature_builder, out),
            "out-of-range cache_index must not be stored in the fixed slot array");
    cache.invalidate(out_of_range);

    // 3. Partial copy constructor copies only [0..source_history_size] and preserves misses.
    const std::uint64_t misses_before_copy = cache.cache_misses();
    koi::detail::FeatureState partial_copy(cache, 0);
    require(partial_copy.cache_misses() == misses_before_copy,
            "partial FeatureState copy must preserve cache_misses count");
    require(!partial_copy.get_or_compute_into(0, after_e4.position_key(), after_e4,
                                              ownership_feature_builder, out) &&
                out.side_to_move == koi::Color::black,
            "partial copy must retain slot 0");
    require(partial_copy.get_or_compute_into(2, after_e5.position_key(), after_e5,
                                             ownership_feature_builder, out) &&
                out.fullmove_number == 2,
            "partial copy must omit slots beyond source_history_size");

    // 4. Multi-threaded read/write/invalidate/copy stress (TSan + ASan surface).
    koi::detail::FeatureState shared;
    const std::array<const koi::Position*, 3> positions{&startpos, &after_e4, &after_e5};
    std::atomic<bool> failed{false};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t]() {
            koi::PositionFeatures local{};
            for (int iter = 0; iter < 200 && !failed.load(std::memory_order_relaxed); ++iter) {
                const std::size_t pos_idx = static_cast<std::size_t>((iter + t) % 3);
                const std::size_t slot = static_cast<std::size_t>((iter + t) % 4);
                const koi::Position& pos = *positions[pos_idx];
                (void)shared.get_or_compute_into(slot, pos.position_key(), pos,
                                                 ownership_feature_builder, local);
                if (local.side_to_move != pos.side_to_move() ||
                    local.fullmove_number != pos.fullmove_number()) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                if (t == 0 && (iter % 5) == 0) {
                    shared.invalidate(slot);
                } else if (t == 1 && (iter % 17) == 0) {
                    const koi::detail::FeatureState snapshot(shared, 3);
                    const koi::PositionFeatures copied = snapshot.get_or_compute(
                        slot, pos.position_key(), pos, ownership_feature_builder);
                    if (copied.side_to_move != pos.side_to_move() ||
                        copied.fullmove_number != pos.fullmove_number()) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        });
    }
    for (std::thread& th : threads) {
        th.join();
    }
    require(!failed.load(std::memory_order_relaxed),
            "concurrent FeatureState reads, writes, invalidations, and copies must be race-free");
    require(shared.cache_misses() > 0,
            "concurrent FeatureState stress must record at least one cache miss");
}

void test_compatibility_mirror_comparison_null_recovery_and_error_guards() {
    koi::detail::CompatibilityMirror mirror;
    // Empty history undo guards.
    require(!mirror.undo_move() && !mirror.undo_null_move() && !mirror.last_move_is_null(),
            "empty mirror history must reject both normal and null undo");

    // Unusable pinned en-passant comparison normalization vs legal en-passant preservation.
    constexpr std::string_view pinned_ep_fen = "7k/5p2/8/r5PK/8/8/8/8 b - - 0 1";
    koi::Position pinned_native(pinned_ep_fen);
    require(mirror.set_fen(pinned_ep_fen), "mirror must parse pinned EP setup");
    require(pinned_native.make_move(require_move("f7f5")) &&
                mirror.apply_move(require_move("f7f5")),
            "pinned EP double push must succeed on both native and mirror");
    require(mirror.en_passant_square_for_comparison(pinned_native).index() == Square::kInvalid,
            "en_passant_square_for_comparison must hide unusable EP square");
    require(mirror.fen_for_comparison(pinned_native) == pinned_native.fen(),
            "fen_for_comparison must match canonicalized native FEN");
    require(!mirror.undo_null_move(),
            "undo_null_move must reject a normal move at history top");

    // Legal en-passant target must stay visible in comparison helpers.
    constexpr std::string_view legal_ep_fen = "7k/8/8/5pP1/7K/8/8/8 w - f6 0 2";
    const koi::Position legal_ep_native(legal_ep_fen);
    require(mirror.set_fen(legal_ep_fen), "mirror must parse legal EP FEN");
    require(mirror.en_passant_square_for_comparison(legal_ep_native) == *Square::parse("f6") &&
                mirror.fen_for_comparison(legal_ep_native) == legal_ep_native.fen(),
            "legal EP target must be preserved by mirror comparison helpers");

    // Null move suppresses repetition history until an irreversible move starts a fresh segment.
    constexpr std::string_view null_fen =
        "4k3/4p3/8/8/8/8/4P3/R3K3 w - - 0 1";
    koi::Position null_native(null_fen);
    require(mirror.set_fen(null_fen) && mirror.apply_null_move() && null_native.make_null_move(),
            "mirror and native must apply null move");
    require(!mirror.undo_move(),
            "undo_move must reject a null move at history top");
    for (const std::string_view uci : {"e8d8", "a1a2", "d8e8", "a2a1"}) {
        require(mirror.apply_move(require_move(uci)) && null_native.make_move(require_move(uci)),
                "suppressed cycle move must apply");
    }
    require(mirror.repetition_count() == 1 && null_native.repetition_count() == 1,
            "reversible cycle under null-move suppression must report repetition_count == 1");
    require(mirror.apply_move(require_move("e7e6")) && null_native.make_move(require_move("e7e6")),
            "irreversible pawn move after null move must apply cleanly");
    for (const std::string_view uci : {"a1a2", "e8d8", "a2a1", "d8e8"}) {
        require(mirror.apply_move(require_move(uci)) && null_native.make_move(require_move(uci)),
                "post-null cycle move must apply");
    }
    require(mirror.repetition_count() == 2 && null_native.repetition_count() == 2,
            "irreversible move after null move must re-enable repetition counting");

    // Invalid FEN (both kings in check) must fail transactionally without mutating prior state.
    const std::uint64_t saved_key = mirror.position_key();
    const std::size_t saved_history = mirror.history_size();
    require(!mirror.set_fen("4k3/4R3/8/8/8/8/4r3/4K3 w - - 0 1"),
            "double-sided check FEN must be rejected by CompatibilityMirror::set_fen");
    require(mirror.position_key() == saved_key && mirror.history_size() == saved_history,
            "rejected set_fen must leave prior mirror position and history intact");
    require(mirror.set_fen("4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1"),
            "valid check-probe FEN must load into mirror");
    require(mirror.gives_check(require_move("d2e2")) &&
                !mirror.gives_check(require_move("d2c2")) &&
                !mirror.gives_check(Move::no_move()),
            "mirror gives_check must distinguish checking, quiet, and invalid moves");
}
} // namespace

int main(int argc, char** argv) {
    const std::vector<koi::test::TestCase> tests{
        {"compatibility mirror ownership", test_compatibility_mirror_owns_only_shadow_state_and_history},
        {"feature state ownership", test_feature_state_owns_cache_publication_and_invalidation},
        {"FEN rule state and Position facade", test_fen_rule_state_and_position_facade},
        {"repetition thresholds", test_claimable_and_automatic_repetition_thresholds},
        {"clock, checkmate, and dead positions", test_move_clock_checkmate_and_dead_position_rules},
        {"make/unmake and special moves", test_make_unmake_and_special_move_rules},
        {"king move legality direct test", test_king_move_legality_ignores_the_vacated_origin},
        {"check evasions screened", test_check_evasions_are_screened_before_the_probe},
        {"legal en-passant repetition identity", test_en_passant_identity_requires_a_legal_capture},
        {"spec FEN en-passant canonicalization", test_spec_fen_en_passant_field_is_canonicalized},
        {"unusable en-passant repetition identity", test_illegal_en_passant_identity_repeats_with_the_shadow},
        {"long replay history window", test_long_replays_keep_the_recent_history_window},
        {"generated move transaction", test_generated_move_transaction_preserves_shadow_consistency},
        {"search move transaction", test_search_move_transaction_preserves_shadow_consistency},
        {"fixed-buffer legal generation", test_fixed_buffer_legal_generation_matches_vector_api},
        {"sparse piece move ordering", test_sparse_piece_set_preserves_ascending_source_square_order},
        {"sparse black piece move ordering", test_sparse_black_piece_set_preserves_ascending_source_square_order},
        {"occupied squares transactions", test_occupied_squares_track_make_unmake_transactions},
        {"locked wall survives make/unmake", test_locked_wall_dead_position_survives_make_unmake},
        {"null move mirror consistency", test_null_move_keeps_native_and_mirror_consistent},
        {"detached state make move", test_detached_state_make_move_uses_native_rules},
        {"slider attacks match the ray reference", test_slider_attack_tables_match_the_ray_reference},
        {"bounded legal count and check probe", test_bounded_legal_move_count_and_checking_move_probe},
        {"unpinned knight quick legality and slider between mask",
         test_unpinned_knight_quick_legality_and_slider_between_mask_legality},
        {"concurrent const position queries",
         test_concurrent_const_position_queries_are_race_free},
        {"moved-from Position copy assignment",
         test_moved_from_position_supports_copy_assignment},
        {"feature state edge cases, copy, and concurrency",
         test_feature_state_edge_cases_copy_and_concurrency},
        {"compatibility mirror comparison, null recovery, and guards",
         test_compatibility_mirror_comparison_null_recovery_and_error_guards},
    };
    return koi::test::run_tests(tests, argc, argv);
}
