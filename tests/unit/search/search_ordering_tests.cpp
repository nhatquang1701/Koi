#include <algorithm>
#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "koi/detail/search_ordering.hpp"

#include "koi_test_support.hpp"

namespace {

using koi::test::require;

koi::GameState require_state(std::string_view fen) {
    return koi::test::require_value(koi::GameState::from_fen(fen),
                                    "test FEN must construct a game state");
}

koi::Move require_move(std::string_view uci) {
    return koi::test::require_value(koi::Move::parse_uci(uci), "test move must parse");
}

// SearchHistoryContext is a write-before-read type with no default member
// initializers; this reproduces the value-initialized context the tests used
// to construct with `{}`.
koi::detail::SearchHistoryContext zeroed_history_context() {
    koi::detail::SearchHistoryContext context;
    context.continuation_moves.fill(koi::Move::no_move());
    context.continuation_previous_scaled.fill(0);
    context.continuation_piece_to.fill(0);
    context.count = 0;
    context.ply = 0;
    context.pawn_key = 0;
    context.side = koi::Color::white;
    return context;
}

std::vector<koi::Move> quiet_moves(const koi::GameState& state, std::vector<koi::Move> moves) {
    moves.erase(std::remove_if(moves.begin(), moves.end(), [&state](const koi::Move& move) {
        return state.is_capture(move) || move.promotion() != koi::Promotion::none;
    }), moves.end());
    return moves;
}

void test_tt_move_and_mvv_lva_capture_preference() {
    const koi::GameState state = require_state("4k3/8/8/3qp3/2P5/8/4Q3/4K3 w - - 0 1");
    const koi::Move pawn_takes_queen = require_move("c4d5");
    const koi::Move queen_takes_pawn = require_move("e2e5");
    koi::detail::SearchMoveOrdering ordering;

    std::vector<koi::Move> captures = state.legal_moves();
    ordering.order(state, captures, std::nullopt, 0);
    const auto pawn_queen = std::find(captures.begin(), captures.end(), pawn_takes_queen);
    const auto queen_pawn = std::find(captures.begin(), captures.end(), queen_takes_pawn);
    require(pawn_queen < queen_pawn,
            "MVV-LVA must prefer a pawn capturing a queen before a queen capturing a pawn");

    std::vector<koi::Move> tt_moves = state.legal_moves();
    ordering.order(state, tt_moves, queen_takes_pawn, 0);
    require(!tt_moves.empty() && tt_moves.front() == queen_takes_pawn,
            "a legal TT best move must outrank every tactical move");
}

void test_static_exchange_orders_safe_captures_ahead_of_poisoned_captures() {
    const koi::GameState state = require_state("3qk3/8/8/3r1p2/4Q1P1/8/8/4K3 w - - 0 1");
    const koi::Move poisoned_queen_capture = require_move("e4d5");
    const koi::Move safe_pawn_capture = require_move("g4f5");
    koi::detail::SearchMoveOrdering ordering;

    std::vector<koi::Move> captures = state.legal_moves();
    ordering.order(state, captures, std::nullopt, 0);
    const auto poisoned = std::find(captures.begin(), captures.end(), poisoned_queen_capture);
    const auto safe = std::find(captures.begin(), captures.end(), safe_pawn_capture);
    require(poisoned != captures.end() && safe != captures.end(),
            "the ordering fixture must retain both legal captures");
    require(safe < poisoned,
            "a free capture must be ordered ahead of a materially losing capture");
}

void test_killer_history_and_tie_breaking_are_deterministic() {
    const koi::GameState state = koi::GameState::startpos();
    const koi::Move killer = require_move("g1f3");
    const koi::Move history = require_move("b1c3");
    koi::detail::SearchMoveOrdering ordering;

    ordering.record_quiet_cutoff(state.side_to_move(), killer, 0, 4);
    std::vector<koi::Move> killer_moves = quiet_moves(state, state.legal_moves());
    ordering.order(state, killer_moves, std::nullopt, 0);
    require(!killer_moves.empty() && killer_moves.front() == killer,
            "the current-ply killer must be the first quiet move");

    ordering.clear();
    ordering.record_quiet_cutoff(state.side_to_move(), history, 0, 6);
    std::vector<koi::Move> history_moves = quiet_moves(state, state.legal_moves());
    ordering.order(state, history_moves, std::nullopt, 1);
    require(!history_moves.empty() && history_moves.front() == history,
            "history must prefer a previously successful quiet move when no current-ply killer exists");

    ordering.clear();
    std::vector<koi::Move> first = state.legal_moves();
    std::vector<koi::Move> second = state.legal_moves();
    ordering.order(state, first, std::nullopt, 0);
    ordering.order(state, second, std::nullopt, 0);
    require(first == second, "equal-priority moves must have a stable deterministic order");
}

void test_killer_tier_outranks_saturated_history() {
    const koi::GameState state = koi::GameState::startpos();
    const koi::Move killer = require_move("g1f3");
    const koi::Move history = require_move("b1c3");
    koi::detail::SearchMoveOrdering ordering;

    ordering.record_quiet_cutoff(state.side_to_move(), killer, 0, 4);
    for (int count = 0; count < 100; ++count) {
        ordering.record_quiet_cutoff(state.side_to_move(), history, 1, 64);
    }

    std::vector<koi::Move> moves = quiet_moves(state, state.legal_moves());
    ordering.order(state, moves, std::nullopt, 0);
    require(!moves.empty() && moves.front() == killer,
            "a killer must outrank even a repeatedly reinforced history move");
}

void test_countermove_tier_outranks_history_but_not_a_killer() {
    koi::GameState state = koi::GameState::startpos();
    const koi::Move previous = require_move("e2e4");
    const koi::Move counter = require_move("g8f6");
    const koi::Move history = require_move("b8c6");
    const koi::Move killer = require_move("e7e5");
    require(state.make_move(previous), "the counter-move fixture must apply the previous move");
    require(state.is_legal(counter) && state.is_legal(history) && state.is_legal(killer),
            "the counter-move fixture must retain three legal quiet replies");

    koi::detail::SearchMoveOrdering ordering;
    for (int count = 0; count < 100; ++count) {
        ordering.record_quiet_cutoff(state.side_to_move(), history, 4, 64);
    }
    ordering.record_quiet_cutoff(state.side_to_move(), counter, 4, 8, previous);
    ordering.record_quiet_cutoff(state.side_to_move(), killer, 3, 4);

    std::vector<koi::Move> moves = quiet_moves(state, state.legal_moves());
    ordering.order(state, moves, std::nullopt, 3, previous);
    const auto killer_position = std::find(moves.begin(), moves.end(), killer);
    const auto counter_position = std::find(moves.begin(), moves.end(), counter);
    const auto history_position = std::find(moves.begin(), moves.end(), history);
    require(killer_position != moves.end() && counter_position != moves.end() &&
                history_position != moves.end(),
            "the ordered fixture must retain the killer, counter move, and history move");
    require(killer_position < counter_position && counter_position < history_position,
            "a counter move must outrank saturated quiet history while remaining below a killer");
}

void test_unproven_countermove_does_not_outrank_saturated_history() {
    koi::GameState state = koi::GameState::startpos();
    const koi::Move previous = require_move("e2e4");
    const koi::Move counter = require_move("g8f6");
    const koi::Move history = require_move("b8c6");
    require(state.make_move(previous), "the unproven counter fixture must apply the previous move");
    require(state.is_legal(counter) && state.is_legal(history),
            "the unproven counter fixture must retain two legal quiet replies");

    koi::detail::SearchMoveOrdering ordering;
    for (int count = 0; count < 100; ++count) {
        ordering.record_quiet_cutoff(state.side_to_move(), history, 4, 64);
    }
    ordering.record_quiet_cutoff(state.side_to_move(), counter, 4, 6, previous);

    std::vector<koi::Move> moves = quiet_moves(state, state.legal_moves());
    ordering.order(state, moves, std::nullopt, 3, previous);
    const auto counter_position = std::find(moves.begin(), moves.end(), counter);
    const auto history_position = std::find(moves.begin(), moves.end(), history);
    require(counter_position != moves.end() && history_position != moves.end(),
            "the ordered fixture must retain the unproven counter and history move");
    require(history_position < counter_position,
            "one shallow counter cutoff must not outrank saturated quiet history");
}

void test_countermove_confidence_ignores_colliding_continuation_history() {
    koi::GameState state = koi::GameState::startpos();
    const koi::Move previous = require_move("e2e4");
    const koi::Move counter = require_move("g8f6");
    const koi::Move history = require_move("b8c6");
    // These geometrically legal coordinate pairs share the target continuation-history slot.
    const koi::Move colliding_previous = require_move("a1f1");
    const koi::Move colliding_reply = require_move("e7c5");
    require(state.make_move(previous), "the collision fixture must apply the previous move");
    require(state.is_legal(counter) && state.is_legal(history),
            "the collision fixture must retain two legal quiet replies");

    koi::detail::SearchMoveOrdering ordering;
    // Keep the fixture below the 16,384 fixed-point history clamp so the two
    // moves stay distinguishable by their accumulated history instead of both
    // saturating at the ceiling (the fixture predates that shared scale).
    for (int count = 0; count < 20; ++count) {
        ordering.record_quiet_cutoff(state.side_to_move(), history, 4, 64);
    }
    for (int count = 0; count < 2; ++count) {
        ordering.record_quiet_cutoff(state.side_to_move(), colliding_reply, 4, 64,
                                     colliding_previous);
    }
    ordering.record_quiet_cutoff(state.side_to_move(), counter, 4, 6, previous);
    require(ordering.quiet_history_score(state.side_to_move(), counter, previous) >= 128,
            "the collision fixture must raise the target combined history above the counter gate");

    std::vector<koi::Move> moves = quiet_moves(state, state.legal_moves());
    ordering.order(state, moves, std::nullopt, 3, previous);
    const auto counter_position = std::find(moves.begin(), moves.end(), counter);
    const auto history_position = std::find(moves.begin(), moves.end(), history);
    require(counter_position != moves.end() && history_position != moves.end(),
            "the collision fixture must retain the counter and history move");
    require(history_position < counter_position,
            "a shallow counter must not claim counter priority from colliding continuation history");
}

void test_countermove_failure_clears_exact_confidence() {
    koi::GameState state = koi::GameState::startpos();
    const koi::Move previous = require_move("e2e4");
    const koi::Move counter = require_move("g8f6");
    const koi::Move history = require_move("b8c6");
    require(state.make_move(previous), "the counter-failure fixture must apply the previous move");
    require(state.is_legal(counter) && state.is_legal(history),
            "the counter-failure fixture must retain two legal quiet replies");

    koi::detail::SearchMoveOrdering ordering;
    for (int count = 0; count < 100; ++count) {
        ordering.record_quiet_cutoff(state.side_to_move(), history, 4, 64);
    }
    ordering.record_quiet_cutoff(state.side_to_move(), counter, 4, 8, previous);

    std::vector<koi::Move> moves = quiet_moves(state, state.legal_moves());
    ordering.order(state, moves, std::nullopt, 3, previous);
    require(std::find(moves.begin(), moves.end(), counter) <
                std::find(moves.begin(), moves.end(), history),
            "a proven counter must receive the special counter tier before it fails");

    ordering.record_quiet_fail(state.side_to_move(), counter, 8, previous);
    moves = quiet_moves(state, state.legal_moves());
    ordering.order(state, moves, std::nullopt, 3, previous);
    require(std::find(moves.begin(), moves.end(), history) <
                std::find(moves.begin(), moves.end(), counter),
            "a failed exact counter must lose special counter priority");
}

void test_quiet_checks_are_ordered_before_ordinary_quiet_moves() {
    const koi::GameState state = require_state("k7/8/8/8/8/8/1q2Q3/4K3 w - - 0 1");
    koi::detail::SearchMoveOrdering ordering;

    std::vector<koi::Move> moves = state.legal_moves();
    ordering.order(state, moves, std::nullopt, 0);
    const koi::Move capture = require_move("e2b2");
    const auto checking = std::find_if(moves.begin(), moves.end(), [&state](const koi::Move& move) {
        const auto metadata = state.describe_move(move);
        return metadata.has_value() && metadata->gives_check && !metadata->is_capture();
    });
    const auto ordinary = std::find_if(moves.begin(), moves.end(), [&state](const koi::Move& move) {
        const auto metadata = state.describe_move(move);
        return metadata.has_value() && !metadata->gives_check && !metadata->is_capture() &&
            move.promotion() == koi::Promotion::none;
    });
    const auto captured = std::find(moves.begin(), moves.end(), capture);
    require(checking != moves.end() && ordinary != moves.end() && captured != moves.end(),
            "the ordering fixture must contain a quiet check, ordinary quiet move, and capture");
    require(captured < checking,
            "a higher-priority capture must remain ahead of a quiet checking move");
    require(checking < ordinary,
            "a quiet checking move must be searched before ordinary quiet moves");
}

void test_history_malus_and_continuation_history_shape_quiet_ordering() {
    const koi::GameState state = koi::GameState::startpos();
    const koi::Move prior = require_move("e2e4");
    const koi::Move preferred = require_move("b1c3");
    const koi::Move penalized = require_move("g1f3");
    koi::detail::SearchMoveOrdering ordering;

    ordering.record_quiet_cutoff(state.side_to_move(), preferred, 0, 6, prior);
    for (int count = 0; count < 8; ++count) {
        ordering.record_quiet_fail(state.side_to_move(), penalized, 6, prior);
    }

    std::vector<koi::Move> moves = quiet_moves(state, state.legal_moves());
    ordering.order(state, moves, std::nullopt, 1, prior);
    const auto preferred_position = std::find(moves.begin(), moves.end(), preferred);
    const auto penalized_position = std::find(moves.begin(), moves.end(), penalized);
    require(preferred_position < penalized_position,
            "continuation history bonus and quiet history malus must shape quiet ordering");
}

void test_history_saturation_does_not_overflow_signed_intermediates() {
    const koi::GameState state = koi::GameState::startpos();
    const koi::Move prior = require_move("e2e4");
    const koi::Move move = require_move("b1c3");
    koi::detail::SearchMoveOrdering ordering;

    for (int count = 0; count < 500; ++count) {
        ordering.record_quiet_cutoff(state.side_to_move(), move, 0, 64, prior);
    }

    const int score = ordering.quiet_history_score(state.side_to_move(), move, prior);
    require(score >= 0 && score <= 299'999,
            "saturated quiet and continuation history must remain within signed bounds");
}

void test_parent_move_feedback_rewards_fail_low_and_penalizes_refutation() {
    koi::detail::SearchOrderingTables tables;
    const koi::Color side = koi::Color::white;
    const koi::Move parent = require_move("g1f3");
    const koi::Move grandparent = require_move("b1c3");
    const koi::Move great_grandparent = require_move("d2d4");

    koi::detail::SearchHistoryContext child_context = zeroed_history_context();
    child_context.ply = 3;
    child_context.count = 3;
    child_context.continuation_moves[0] = parent;
    child_context.continuation_moves[1] = grandparent;
    child_context.continuation_moves[2] = great_grandparent;

    // The same tables that order the parent move at its own node must observe
    // the reward: distance-zero continuation pair plus the multi-ply slot.
    koi::detail::SearchHistoryContext parent_context = zeroed_history_context();
    parent_context.ply = 2;
    parent_context.count = 2;
    parent_context.continuation_moves[0] = grandparent;
    parent_context.continuation_moves[1] = great_grandparent;
    koi::MoveMetadata parent_metadata{};
    parent_metadata.move = parent;
    parent_metadata.moving_piece = koi::PieceType::knight;

    const int baseline = tables.quiet_history_score(side, parent);
    const int baseline_context =
        tables.quiet_history_score(side, parent_metadata, parent_context);
    tables.record_parent_fail_low(side, parent, koi::PieceType::knight, 2, child_context, 8);
    const int rewarded = tables.quiet_history_score(side, parent);
    const int rewarded_context =
        tables.quiet_history_score(side, parent_metadata, parent_context);
    require(rewarded > baseline, "a parent fail low must reward the move that caused it");
    require(rewarded_context > baseline_context,
            "parent feedback must update the continuation history consulted at its own node");

    tables.record_parent_refuted(side, parent, koi::PieceType::knight, 2, child_context, 8);
    require(tables.quiet_history_score(side, parent_metadata, parent_context) < rewarded_context,
            "a refuted parent move must lose continuation history");
    require(tables.quiet_history_score(side, parent) == rewarded,
            "refutation feedback must leave the parent's main history untouched");

    // Promotions are not quiet-history material.
    const koi::Move promotion = require_move("e7e8q");
    const int promotion_before = tables.quiet_history_score(side, promotion);
    tables.record_parent_fail_low(side, promotion, koi::PieceType::queen, 2, child_context, 8);
    require(tables.quiet_history_score(side, promotion) == promotion_before,
            "parent feedback must ignore promotion moves");
}

void test_metadata_ordering_score_is_cached_with_see() {
    const koi::GameState state = require_state("4k3/8/8/3q4/4Q3/8/8/4K3 w - - 0 1");
    koi::MoveMetadataList moves;
    state.legal_moves_with_metadata(moves);
    koi::detail::SearchMoveOrdering ordering;
    ordering.order(state, moves, std::nullopt, 0);

    const auto selected = std::find_if(moves.begin(), moves.end(), [](const koi::MoveMetadata& metadata) {
        return metadata.move == *koi::Move::parse_uci("e4d5");
    });
    require(selected != moves.end(), "ordering cache fixture must include the queen capture");
    require(selected->see_score >= 500,
            "ordering must preserve the cached SEE score from move generation");
    require(selected->ordering_score > 0,
            "ordering must publish its computed score into move metadata");
}

void test_picker_emitted_scores_match_recomputed_priority() {
    // The picker stages each candidate with one stored priority and emits it
    // later.  Whenever the emitted metadata cannot differ from the staged
    // metadata, the emitted score must still equal a fresh computation with
    // the same ordering tables and history context.
    constexpr std::string_view fens[] = {
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "4k3/8/8/8/8/8/8/R3K3 w - - 0 1",
        "8/2b1k3/7p/p1p1p2P/PpP1P3/1P1BK3/8/8 w - - 0 1",
    };
    for (const std::string_view fen : fens) {
        const koi::GameState state = require_state(fen);
        koi::detail::SearchMoveOrdering ordering;
        const koi::detail::SearchHistoryContext context = zeroed_history_context();
        for (const auto mode : {koi::detail::SearchMovePicker::Mode::main,
                                koi::detail::SearchMovePicker::Mode::quiescence}) {
            koi::MoveMetadataList moves;
            if (mode == koi::detail::SearchMovePicker::Mode::quiescence) {
                static_cast<void>(
                    state.legal_tactical_moves_with_metadata(moves, true, false));
            } else {
                state.legal_moves_with_metadata(moves, true, false);
            }
            koi::detail::SearchMovePicker picker(ordering, state, moves, std::nullopt,
                                                 &context, mode);
            while (const koi::MoveMetadata* emitted = picker.next()) {
                koi::MoveMetadataList single;
                static_cast<void>(single.push_back(*emitted));
                ordering.order(state, single, std::nullopt, context);
                require(single[0].ordering_score == emitted->ordering_score,
                        "emitted picker scores must match a fresh priority computation");
            }
        }
    }
}

// Independent reference for the quiescence picker's documented emission
// rule: candidates are grouped into the capture/promotion stage and the
// quiet-check stage, each stage is ordered by its packed ascending key
// (priority descending, move tie-break ascending), and non-checking quiet
// moves never enter a stage.  The picker must reproduce that sequence while
// emitting lazily.
struct QuiescenceReferenceEntry {
    koi::MoveMetadata metadata{};
    int priority = 0;
    std::uint32_t tie_break = 0;
    std::uint64_t sort_key = 0;
};

void verify_quiescence_picker_against_reference(
    const koi::GameState& state, const koi::detail::SearchMoveOrdering& ordering,
    const koi::detail::SearchHistoryContext& context,
    const koi::MoveMetadataList& candidates, int& reference_captures,
    int& reference_promotions, int& reference_checks, int& dropped_quiets) {
    std::vector<QuiescenceReferenceEntry> stages[2];
    for (std::size_t index = 0; index < candidates.size(); ++index) {
        const koi::MoveMetadata& source = candidates[index];
        const bool tactical = source.is_capture() ||
            source.move.promotion() != koi::Promotion::none;
        if (!tactical && !source.gives_check) {
            ++dropped_quiets;
            continue;
        }
        // The public single-candidate ordering path resolves deferred SEE
        // exactly like the picker's prepare pass ranks a tactical candidate
        // and publishes the priority in ordering_score, so it is the
        // priority oracle here.
        koi::MoveMetadataList single;
        require(single.push_back(source), "reference list must accept the candidate record");
        ordering.order(state, single, std::nullopt, context);
        const int priority = single[0].ordering_score;
        const std::uint32_t tie_break = koi::detail::move_tie_break_key(source.move);
        const std::uint32_t inverted_priority =
            ~(static_cast<std::uint32_t>(priority) ^ 0x80000000U);
        stages[tactical ? 0 : 1].push_back(QuiescenceReferenceEntry{
            single[0], priority, tie_break,
            (static_cast<std::uint64_t>(inverted_priority) << 32U) | tie_break});
        if (source.move.promotion() != koi::Promotion::none) {
            ++reference_promotions;
        }
    }
    for (std::vector<QuiescenceReferenceEntry>& stage : stages) {
        std::sort(stage.begin(), stage.end(),
                  [](const QuiescenceReferenceEntry& lhs,
                     const QuiescenceReferenceEntry& rhs) {
                      return lhs.sort_key < rhs.sort_key;
                  });
        for (std::size_t index = 1; index < stage.size(); ++index) {
            require(stage[index - 1].priority > stage[index].priority ||
                        (stage[index - 1].priority == stage[index].priority &&
                         stage[index - 1].tie_break < stage[index].tie_break),
                    "reference stage order must be priority-descending with an ascending tie-break");
        }
    }
    reference_captures += static_cast<int>(stages[0].size());
    reference_checks += static_cast<int>(stages[1].size());

    koi::detail::SearchMovePicker picker(
        ordering, state, candidates, std::nullopt, &context,
        koi::detail::SearchMovePicker::Mode::quiescence);
    const auto verify_emitted = [&picker](const QuiescenceReferenceEntry& expected) {
        const koi::MoveMetadata* emitted = picker.next();
        require(emitted != nullptr,
                "quiescence picker must emit a record for every reference-stage candidate");
        require(emitted->move == expected.metadata.move,
                "quiescence picker emission order must match the reference stage order");
        require(emitted->moving_piece == expected.metadata.moving_piece &&
                    emitted->captured_piece == expected.metadata.captured_piece &&
                    emitted->kind == expected.metadata.kind &&
                    emitted->position_key == expected.metadata.position_key &&
                    emitted->validation_token == expected.metadata.validation_token,
                "quiescence picker must emit the staged source record unchanged");
        require(emitted->gives_check == expected.metadata.gives_check,
                "quiescence picker must preserve the staged check flag");
        require(emitted->see_computed == expected.metadata.see_computed &&
                    emitted->see_score == expected.metadata.see_score,
                "quiescence picker must preserve the resolved SEE side effects");
        require(emitted->ordering_score == expected.metadata.ordering_score,
                "quiescence picker must emit the staged ordering score");
    };
    for (const QuiescenceReferenceEntry& entry : stages[0]) {
        verify_emitted(entry);
    }
    for (const QuiescenceReferenceEntry& entry : stages[1]) {
        verify_emitted(entry);
    }
    require(picker.next() == nullptr,
            "quiescence picker must not emit candidates outside the two reachable stages");
}

void test_quiescence_picker_matches_documented_reference() {
    constexpr std::string_view fens[] = {
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
        "1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1",
        "k7/8/8/8/8/8/1q2Q3/4K3 w - - 0 1",
        "4k3/4p3/8/8/8/8/8/4R1K1 w - - 0 1",
        "8/2b1k3/7p/p1p1p2P/PpP1P3/1P1BK3/8/8 w - - 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2",
    };
    int reference_captures = 0;
    int reference_promotions = 0;
    int reference_checks = 0;
    int dropped_quiets = 0;
    std::mt19937 random(0x4B4F4951U);
    for (const std::string_view fen : fens) {
        const koi::GameState state = require_state(fen);
        for (const bool include_see : {false, true}) {
            for (const bool tactical_only : {false, true}) {
                koi::MoveMetadataList generated;
                if (tactical_only) {
                    static_cast<void>(state.legal_tactical_moves_with_metadata(
                        generated, true, include_see));
                } else {
                    state.legal_moves_with_metadata(generated, true, include_see);
                }

                // Deterministic adaptive-history shape so the differential
                // exercises separated capture and quiet-check priorities:
                // every third tactical record gets capture feedback and every
                // third quiet record quiet feedback at the picker's ply.
                koi::detail::SearchMoveOrdering ordering;
                koi::detail::SearchHistoryContext context = zeroed_history_context();
                context.ply = 3;
                for (std::size_t index = 0; index < generated.size(); ++index) {
                    const koi::MoveMetadata& metadata = generated[index];
                    const bool tactical = metadata.is_capture() ||
                        metadata.move.promotion() != koi::Promotion::none;
                    if (index % 3 != 0) {
                        continue;
                    }
                    if (tactical) {
                        ordering.record_capture_best(metadata, 4, context);
                    } else {
                        ordering.record_quiet_cutoff(state.side_to_move(), metadata, 4, context);
                    }
                }

                // The generator's own order and a shuffled copy must emit
                // identically: the staged key order, not the input order,
                // fixes the sequence.
                koi::MoveMetadataList shuffled = generated;
                std::shuffle(shuffled.begin(), shuffled.end(), random);
                verify_quiescence_picker_against_reference(
                    state, ordering, context, generated, reference_captures,
                    reference_promotions, reference_checks, dropped_quiets);
                verify_quiescence_picker_against_reference(
                    state, ordering, context, shuffled, reference_captures,
                    reference_promotions, reference_checks, dropped_quiets);

                // A pruned candidate window releases only part of the list.
                koi::MoveMetadataList window = shuffled;
                window.resize(std::min<std::size_t>(3, window.size()));
                verify_quiescence_picker_against_reference(
                    state, ordering, context, window, reference_captures,
                    reference_promotions, reference_checks, dropped_quiets);
            }
        }
    }
    require(reference_captures > 0,
            "the differential fixtures must emit capture candidates");
    require(reference_promotions > 0,
            "the differential fixtures must emit promotion candidates");
    require(reference_checks > 0,
            "the differential fixtures must emit quiet-check candidates");
    require(dropped_quiets > 0,
            "the differential fixtures must drop non-checking quiet candidates");
}

void test_search_move_generation_can_defer_see() {
    const koi::GameState state = require_state(
        "4k3/8/8/3q4/4Q3/8/8/4K3 w - - 0 1");
    koi::MoveMetadataList moves;
    state.legal_moves_with_metadata(moves, true, false);
    const auto selected = std::find_if(moves.begin(), moves.end(), [](const koi::MoveMetadata& metadata) {
        return metadata.move == *koi::Move::parse_uci("e4d5");
    });
    require(selected != moves.end(), "deferred SEE fixture must include the queen capture");
    require(!selected->see_computed,
            "normal search move generation must be able to defer expensive SEE calculation");
}

void test_search_move_generation_can_skip_capture_check_analysis() {
    const koi::GameState state = require_state(
        "4k3/4p3/8/8/8/8/8/4R1K1 w - - 0 1");
    const auto checking_capture = koi::Move::parse_uci("e1e7");
    require(checking_capture.has_value(), "checking capture fixture move must parse");

    koi::MoveMetadataList complete;
    state.legal_moves_with_metadata(complete, true, false);
    const auto complete_move = std::find_if(complete.begin(), complete.end(),
        [&checking_capture](const koi::MoveMetadata& metadata) {
            return metadata.move == *checking_capture;
        });
    require(complete_move != complete.end() && complete_move->gives_check,
            "the complete metadata path must identify a checking capture");

    koi::MoveMetadataList search_metadata;
    state.legal_moves_with_metadata(search_metadata, true, false,
                                    koi::CheckFlagMode::quiet_moves_only);
    const auto search_move = std::find_if(search_metadata.begin(), search_metadata.end(),
        [&checking_capture](const koi::MoveMetadata& metadata) {
            return metadata.move == *checking_capture;
        });
    require(search_move != search_metadata.end() && !search_move->gives_check,
            "the search metadata path must skip check analysis for captures");
}

void test_ordering_resolves_deferred_see_for_search_moves() {
    const koi::GameState state = require_state(
        "4k3/8/8/3q4/4Q3/8/8/4K3 w - - 0 1");
    koi::MoveMetadataList moves;
    state.legal_moves_with_metadata(moves, true, false);
    const auto selected_before = std::find_if(moves.begin(), moves.end(), [](const koi::MoveMetadata& metadata) {
        return metadata.move == *koi::Move::parse_uci("e4d5");
    });
    require(selected_before != moves.end() && !selected_before->see_computed,
            "the normal search fixture must start with deferred SEE");

    koi::detail::SearchMoveOrdering ordering;
    ordering.order(state, moves, std::nullopt, 0);
    const auto selected_after = std::find_if(moves.begin(), moves.end(), [](const koi::MoveMetadata& metadata) {
        return metadata.move == *koi::Move::parse_uci("e4d5");
    });
    require(selected_after != moves.end() && selected_after->see_computed &&
                selected_after->see_score >= 500,
            "ordering must resolve deferred SEE before ranking a capture");
}

void test_correction_history_saturates_and_resets() {
    koi::detail::SearchMoveOrdering ordering;
    constexpr std::uint64_t pawn_key = 0x0123456789ABCDEFULL;
    constexpr std::uint64_t material_key = 0xFEDCBA9876543210ULL;
    constexpr std::uint64_t king_key = 0x1111222233334444ULL;

    require(ordering.correction_value(pawn_key, material_key, king_key) == 0,
            "correction history must start neutral");

    for (int index = 0; index < 64; ++index) {
        ordering.update_correction(pawn_key, material_key, king_key, 48);
    }
    const int raised = ordering.correction_value(pawn_key, material_key, king_key);
    require(raised > 0, "positive correction updates must raise the correction");
    require(raised <= 192, "the summed correction must stay bounded");

    for (int index = 0; index < 128; ++index) {
        ordering.update_correction(pawn_key, material_key, king_key, -48);
    }
    const int lowered = ordering.correction_value(pawn_key, material_key, king_key);
    require(lowered < 0, "negative correction updates must lower the correction");
    require(lowered >= -192, "the summed correction must stay bounded in both directions");

    ordering.clear();
    require(ordering.correction_value(pawn_key, material_key, king_key) == 0,
            "clear must reset the correction tables");
}

void test_extended_correction_history_weights_and_bounds() {
    koi::detail::SearchMoveOrdering ordering;
    constexpr std::uint64_t pawn_key = 0x0123456789ABCDEFULL;
    constexpr std::uint64_t material_key = 0xFEDCBA9876543210ULL;
    constexpr std::uint64_t king_key = 0x1111222233334444ULL;
    constexpr std::uint64_t minor_key = 0x5555666677778888ULL;
    constexpr std::uint64_t major_key = 0x9999AAAABBBBCCCCULL;

    require(ordering.correction_value(pawn_key, material_key, king_key, minor_key, major_key) == 0,
            "extended correction history must start neutral");

    ordering.update_correction(pawn_key, material_key, king_key, minor_key, major_key, 40);
    require(ordering.correction_value(pawn_key, material_key, king_key, minor_key, major_key) == 40,
            "weighted correction tables must track a depth-8 residual without overshoot");

    // Distinct minor/major structure keys keep independent slots even when pawn/material/king match.
    const int partial = ordering.correction_value(
        pawn_key, material_key, king_key, minor_key ^ 1ULL, major_key ^ 2ULL);
    require(partial == 20, "shared pawn/material/king tables must contribute 4/8 of the residual");

    for (int index = 0; index < 128; ++index) {
        ordering.update_correction(pawn_key, material_key, king_key, minor_key, major_key, 48);
    }
    const int ceiling =
        ordering.correction_value(pawn_key, material_key, king_key, minor_key, major_key);
    require(ceiling > 0 && ceiling <= 192,
            "extended correction history must saturate within +192");

    for (int index = 0; index < 128; ++index) {
        ordering.update_correction(pawn_key, material_key, king_key, minor_key, major_key, -48);
    }
    const int floor =
        ordering.correction_value(pawn_key, material_key, king_key, minor_key, major_key);
    require(floor < 0 && floor >= -192,
            "extended correction history must saturate within -192");

    ordering.clear();
    require(ordering.correction_value(pawn_key, material_key, king_key, minor_key, major_key) == 0,
            "clear must reset minor and major correction tables too");
}

void test_continuation_correction_history_tracks_and_resets() {
    koi::detail::SearchMoveOrdering ordering;
    constexpr std::uint64_t pawn_key = 0x0123456789ABCDEFULL;
    constexpr std::uint64_t material_key = 0xFEDCBA9876543210ULL;
    constexpr std::uint64_t king_key = 0x1111222233334444ULL;
    constexpr std::uint64_t minor_key = 0x5555666677778888ULL;
    constexpr std::uint64_t major_key = 0x9999AAAABBBBCCCCULL;
    constexpr std::uint64_t cont_key = 0x13579BDF2468ACE0ULL;

    require(ordering.correction_value(pawn_key, material_key, king_key, minor_key, major_key,
                                      cont_key, true) == 0,
            "continuation correction history must start neutral");

    ordering.update_correction(pawn_key, material_key, king_key, minor_key, major_key, 40,
                               cont_key, true);
    require(ordering.correction_value(pawn_key, material_key, king_key, minor_key, major_key,
                                      cont_key, true) == 45,
            "shared structural+continuation update must include +1/8 continuation residual");
    require(ordering.correction_value(pawn_key, material_key, king_key, minor_key, major_key,
                                      cont_key ^ 1ULL, true) == 40,
            "an unseen continuation pair must preserve the exact structural correction");
    require(ordering.correction_value(pawn_key, material_key, king_key, minor_key, major_key,
                                      0ULL, false) == 40,
            "disabling continuation context must preserve the 8-unit structural average");

    for (int index = 0; index < 128; ++index) {
        ordering.update_correction(pawn_key, material_key, king_key, minor_key, major_key, 48,
                                   cont_key, true);
    }
    const int ceiling = ordering.correction_value(
        pawn_key, material_key, king_key, minor_key, major_key, cont_key, true);
    require(ceiling > 0 && ceiling <= 192,
            "continuation correction must saturate within +192");

    ordering.clear();
    require(ordering.correction_value(pawn_key, material_key, king_key, minor_key, major_key,
                                      cont_key, true) == 0,
            "clear must reset continuation correction entries");
}

void test_quiet_history_gravity_keeps_the_lmr_scale() {
    // Regression for a 299,998-clamp bug: the main history table shared the
    // counter-move priority clamp instead of the fixed-point 16,384 scale used
    // by every other table and by the LMR bands.  Gravity is (less than)
    // linear in the clamp, so the wider clamp let repeated bonuses accumulate
    // into the thousands and excluded most good quiet moves from LMR.
    const koi::GameState state = require_state("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    koi::detail::SearchMoveOrdering ordering;
    const koi::Move move = require_move("e2e4");
    for (int repeat = 0; repeat < 400; ++repeat) {
        ordering.record_quiet_cutoff(state.side_to_move(), move, 0, 8);
    }
    koi::MoveMetadataList moves;
    state.legal_moves_with_metadata(moves);
    ordering.order(state, moves, std::nullopt, 1);
    const auto selected = std::find_if(moves.begin(), moves.end(), [&move](const koi::MoveMetadata& metadata) {
        return metadata.move == move;
    });
    require(selected != moves.end(), "the history scale fixture must retain the quiet move");
    require(selected->ordering_score <= 16'384,
            "quiet history must saturate at the shared 16,384 fixed-point scale");
    require(selected->ordering_score > 0,
            "repeated quiet cutoffs must keep a positive history score");
    // 400 x bonus(8) is 25,600 before gravity; the aged score must stay below
    // the raw accumulator, proving the table actually decays.
    require(selected->ordering_score < 400 * 64,
            "quiet history gravity must age repeated bonuses instead of accumulating");
}

void test_saturated_capture_history_preserves_mvv_and_good_capture_staging() {
    {
        const koi::GameState state = require_state("4k3/8/8/3qp3/2P5/8/4Q3/4K3 w - - 0 1");
        const koi::Move pawn_takes_queen = require_move("c4d5");
        const koi::Move queen_takes_pawn = require_move("e2e5");
        koi::MoveMetadataList moves;
        state.legal_moves_with_metadata(moves, true, false);
        const auto qxp_it = std::find_if(moves.begin(), moves.end(),
            [&queen_takes_pawn](const koi::MoveMetadata& metadata) {
                return metadata.move == queen_takes_pawn;
            });
        require(qxp_it != moves.end(), "MVV saturation fixture must retain QxP capture");

        koi::detail::SearchMoveOrdering ordering;
        const koi::detail::SearchHistoryContext context = zeroed_history_context();
        for (int count = 0; count < 100; ++count) {
            ordering.record_capture_cutoff(*qxp_it, 16, context);
        }

        std::vector<koi::Move> ordered = state.legal_moves();
        ordering.order(state, ordered, std::nullopt, 0);
        const auto pxq_pos = std::find(ordered.begin(), ordered.end(), pawn_takes_queen);
        const auto qxp_pos = std::find(ordered.begin(), ordered.end(), queen_takes_pawn);
        require(pxq_pos != ordered.end() && qxp_pos != ordered.end(),
                "MVV saturation fixture must retain both captures");
        require(pxq_pos < qxp_pos,
                "saturated capture history on QxP must not outrank MVV-LVA PxQ");
    }

    {
        const koi::GameState state = require_state("4k3/8/8/3n4/4P3/8/8/4K3 w - - 0 1");
        const koi::Move pawn_takes_knight = require_move("e4d5");
        koi::MoveMetadataList moves;
        state.legal_moves_with_metadata(moves, true, false);
        const auto pxn_it = std::find_if(moves.begin(), moves.end(),
            [&pawn_takes_knight](const koi::MoveMetadata& metadata) {
                return metadata.move == pawn_takes_knight;
            });
        require(pxn_it != moves.end(), "good-capture staging fixture must retain PxN capture");

        koi::detail::SearchMoveOrdering ordering;
        const koi::detail::SearchHistoryContext context = zeroed_history_context();
        for (int count = 0; count < 100; ++count) {
            ordering.record_capture_fail(*pxn_it, 16, context);
        }

        koi::detail::SearchMovePicker picker(
            ordering, state, moves, std::nullopt, &context,
            koi::detail::SearchMovePicker::Mode::main);
        const koi::MoveMetadata* first = picker.next();
        require(first != nullptr && first->move == pawn_takes_knight,
                "penalized winning PxN capture must remain in good_captures ahead of quiet moves");
    }
}

void test_negative_ply_history_context_skips_low_ply_table_safely() {
    const koi::GameState state = require_state("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1");
    koi::MoveMetadataList moves;
    state.legal_moves_with_metadata(moves, true, false);
    const koi::Move quiet_push = require_move("e2e4");
    const auto it = std::find_if(moves.begin(), moves.end(),
        [&quiet_push](const koi::MoveMetadata& metadata) {
            return metadata.move == quiet_push;
        });
    require(it != moves.end(), "negative-ply fixture must contain quiet move e2e4");

    koi::detail::SearchMoveOrdering ordering;
    koi::detail::SearchHistoryContext context = zeroed_history_context();
    context.ply = -1;

    ordering.record_quiet_cutoff(koi::Color::white, *it, 6, context);
    ordering.record_quiet_best(koi::Color::white, *it, 6, context);
    ordering.record_quiet_fail(koi::Color::white, *it, 4, context);
    const int direct = ordering.quiet_history_score(koi::Color::white, *it, context);
    const auto combined = ordering.quiet_and_continuation_scores(koi::Color::white, *it, context);
    require(direct == combined.quiet,
            "negative-ply history queries must stay consistent without low-ply out-of-bounds reads");

    koi::detail::SearchMovePicker picker(
        ordering, state, moves, std::nullopt, &context,
        koi::detail::SearchMovePicker::Mode::main);
    require(picker.next() != nullptr,
            "move picker must emit moves safely for a negative-ply history context");
}

void test_vector_ordering_drops_illegal_moves_and_handles_oversized_inputs() {
    const koi::GameState state = koi::GameState::startpos();
    const koi::Move legal_a = require_move("e2e4");
    const koi::Move legal_b = require_move("g1f3");
    const koi::Move illegal = require_move("e2e5");
    koi::detail::SearchMoveOrdering ordering;

    std::vector<koi::Move> mixed{illegal, legal_a, koi::Move::no_move(), legal_b};
    ordering.order(state, mixed, legal_b, 0);
    require(mixed.size() == 2 && mixed[0] == legal_b && mixed[1] == legal_a,
            "vector ordering must shrink to described legal moves without leaving stale tail entries");

    const std::optional<koi::MoveMetadata> described_a = state.describe_move(legal_a);
    const std::optional<koi::MoveMetadata> described_b = state.describe_move(legal_b);
    require(described_a.has_value() && described_b.has_value(),
            "oversized ordering fixture moves must describe cleanly");
    std::vector<koi::MoveMetadata> oversized(koi::kMaximumLegalMoves + 16U, *described_a);
    oversized.back() = *described_b;
    ordering.order(state, oversized, legal_b, 0);
    require(oversized.size() == koi::kMaximumLegalMoves + 16U &&
                oversized.front().move == legal_b &&
                oversized.back().move == legal_a,
            "ordering more than kMaximumLegalMoves vector entries must spill safely off the stack");
}

namespace reference_see {

bool mailbox_square_attacked(const std::array<koi::Piece, 64>& board,
                             const int target, const koi::Color attacker) noexcept {
    if (target < 0 || target >= 64) {
        return false;
    }
    const int tr = target / 8;
    const int tf = target % 8;

    const int pawn_src_rank = tr + (attacker == koi::Color::white ? -1 : 1);
    if (pawn_src_rank >= 0 && pawn_src_rank < 8) {
        for (const int df : {-1, 1}) {
            const int pf = tf + df;
            if (pf >= 0 && pf < 8) {
                const koi::Piece p = board[static_cast<std::size_t>(pawn_src_rank * 8 + pf)];
                if (p.color == attacker && p.type == koi::PieceType::pawn) {
                    return true;
                }
            }
        }
    }

    static constexpr int kKnightDr[8] = {-2, -2, -1, -1, 1, 1, 2, 2};
    static constexpr int kKnightDf[8] = {-1, 1, -2, 2, -2, 2, -1, 1};
    for (int i = 0; i < 8; ++i) {
        const int r = tr + kKnightDr[i];
        const int f = tf + kKnightDf[i];
        if (r >= 0 && r < 8 && f >= 0 && f < 8) {
            const koi::Piece p = board[static_cast<std::size_t>(r * 8 + f)];
            if (p.color == attacker && p.type == koi::PieceType::knight) {
                return true;
            }
        }
    }

    for (int dr = -1; dr <= 1; ++dr) {
        for (int df = -1; df <= 1; ++df) {
            if (dr == 0 && df == 0) {
                continue;
            }
            const int r = tr + dr;
            const int f = tf + df;
            if (r >= 0 && r < 8 && f >= 0 && f < 8) {
                const koi::Piece p = board[static_cast<std::size_t>(r * 8 + f)];
                if (p.color == attacker && p.type == koi::PieceType::king) {
                    return true;
                }
            }
        }
    }

    static constexpr int kDiagDr[4] = {-1, -1, 1, 1};
    static constexpr int kDiagDf[4] = {-1, 1, -1, 1};
    for (int d = 0; d < 4; ++d) {
        for (int r = tr + kDiagDr[d], f = tf + kDiagDf[d];
             r >= 0 && r < 8 && f >= 0 && f < 8;
             r += kDiagDr[d], f += kDiagDf[d]) {
            const koi::Piece p = board[static_cast<std::size_t>(r * 8 + f)];
            if (!p.empty()) {
                if (p.color == attacker &&
                    (p.type == koi::PieceType::bishop || p.type == koi::PieceType::queen)) {
                    return true;
                }
                break;
            }
        }
    }

    static constexpr int kOrthDr[4] = {-1, 1, 0, 0};
    static constexpr int kOrthDf[4] = {0, 0, -1, 1};
    for (int d = 0; d < 4; ++d) {
        for (int r = tr + kOrthDr[d], f = tf + kOrthDf[d];
             r >= 0 && r < 8 && f >= 0 && f < 8;
             r += kOrthDr[d], f += kOrthDf[d]) {
            const koi::Piece p = board[static_cast<std::size_t>(r * 8 + f)];
            if (!p.empty()) {
                if (p.color == attacker &&
                    (p.type == koi::PieceType::rook || p.type == koi::PieceType::queen)) {
                    return true;
                }
                break;
            }
        }
    }

    return false;
}

bool piece_pseudo_attacks_square(const std::array<koi::Piece, 64>& board,
                                 const int src, const int target,
                                 const koi::Piece piece) noexcept {
    const int sr = src / 8;
    const int sf = src % 8;
    const int tr = target / 8;
    const int tf = target % 8;
    const int dr = tr - sr;
    const int df = tf - sf;
    switch (piece.type) {
    case koi::PieceType::pawn:
        return dr == (piece.color == koi::Color::white ? 1 : -1) &&
            (df == 1 || df == -1);
    case koi::PieceType::knight:
        return (dr * dr + df * df) == 5;
    case koi::PieceType::king:
        return dr >= -1 && dr <= 1 && df >= -1 && df <= 1 && (dr != 0 || df != 0);
    case koi::PieceType::bishop:
    case koi::PieceType::rook:
    case koi::PieceType::queen: {
        const bool diag = (dr == df || dr == -df) && dr != 0;
        const bool orth = (dr == 0) != (df == 0);
        if (piece.type == koi::PieceType::bishop && !diag) return false;
        if (piece.type == koi::PieceType::rook && !orth) return false;
        if (piece.type == koi::PieceType::queen && !diag && !orth) return false;
        const int step_r = (dr > 0) - (dr < 0);
        const int step_f = (df > 0) - (df < 0);
        for (int r = sr + step_r, f = sf + step_f; r != tr || f != tf;
             r += step_r, f += step_f) {
            if (!board[static_cast<std::size_t>(r * 8 + f)].empty()) {
                return false;
            }
        }
        return true;
    }
    case koi::PieceType::none:
        return false;
    }
    return false;
}

int oracle_static_exchange_gain(const koi::GameState& state,
                                const koi::MoveMetadata& initial) noexcept {
    if (initial.move.is_no_move() || (!initial.is_capture() &&
                                      initial.captured_piece == koi::PieceType::none)) {
        return 0;
    }
    std::array<koi::Piece, 64> board{};
    std::array<int, 2> kings{-1, -1};
    for (int sq = 0; sq < 64; ++sq) {
        board[static_cast<std::size_t>(sq)] =
            state.piece_at(koi::Square::from_index(static_cast<std::uint8_t>(sq)));
        if (board[static_cast<std::size_t>(sq)].type == koi::PieceType::king) {
            const std::size_t ci =
                board[static_cast<std::size_t>(sq)].color == koi::Color::white ? 0U : 1U;
            kings[ci] = sq;
        }
    }
    const int src = initial.move.from().index();
    const int target = initial.move.to().index();
    const koi::Color mover = state.side_to_move();
    int captured_sq = target;
    if (initial.kind == koi::MoveKind::en_passant) {
        captured_sq += mover == koi::Color::white ? -8 : 8;
    }
    const koi::PieceType captured_type = board[static_cast<std::size_t>(captured_sq)].type;
    board[static_cast<std::size_t>(captured_sq)] = {};
    koi::Piece placed = board[static_cast<std::size_t>(src)];
    if (initial.move.promotion() != koi::Promotion::none) {
        placed.type = koi::detail::promotion_piece_type(initial.move.promotion());
    }
    board[static_cast<std::size_t>(src)] = {};
    board[static_cast<std::size_t>(target)] = placed;
    if (placed.type == koi::PieceType::king) {
        kings[mover == koi::Color::white ? 0U : 1U] = target;
    }

    std::array<int, 32> gains{};
    gains[0] = koi::detail::exchange_piece_value(captured_type) +
        koi::detail::promotion_exchange_gain(initial.move.promotion());

    koi::Color side = koi::opposite(mover);
    koi::PieceType on_target = placed.type;
    std::size_t depth = 0;
    static constexpr std::array<koi::PieceType, 6> kOrder{
        koi::PieceType::pawn,   koi::PieceType::knight, koi::PieceType::bishop,
        koi::PieceType::rook,   koi::PieceType::queen,  koi::PieceType::king,
    };

    for (;;) {
        int chosen_sq = -1;
        koi::Piece chosen_piece{};
        int promo_gain = 0;
        const std::size_t side_idx = side == koi::Color::white ? 0U : 1U;
        const koi::Color enemy = koi::opposite(side);

        for (const koi::PieceType type : kOrder) {
            for (int sq = 0; sq < 64; ++sq) {
                if (sq == target) {
                    continue;
                }
                const koi::Piece p = board[static_cast<std::size_t>(sq)];
                if (p.color != side || p.type != type) {
                    continue;
                }
                if (!piece_pseudo_attacks_square(board, sq, target, p)) {
                    continue;
                }
                std::array<koi::Piece, 64> trial = board;
                koi::Piece landing = p;
                int trial_promo = 0;
                if (p.type == koi::PieceType::pawn && (target / 8 == 0 || target / 8 == 7)) {
                    landing.type = koi::PieceType::queen;
                    trial_promo = koi::detail::exchange_piece_value(koi::PieceType::queen) -
                        koi::detail::exchange_piece_value(koi::PieceType::pawn);
                }
                trial[static_cast<std::size_t>(sq)] = {};
                trial[static_cast<std::size_t>(target)] = landing;
                const int trial_king = p.type == koi::PieceType::king ? target : kings[side_idx];
                if (!mailbox_square_attacked(trial, trial_king, enemy)) {
                    chosen_sq = sq;
                    chosen_piece = landing;
                    promo_gain = trial_promo;
                    break;
                }
            }
            if (chosen_sq >= 0) {
                break;
            }
        }

        if (chosen_sq < 0 || depth + 1 >= gains.size()) {
            break;
        }
        ++depth;
        gains[depth] = koi::detail::exchange_piece_value(on_target) - gains[depth - 1] + promo_gain;
        const koi::PieceType departing = board[static_cast<std::size_t>(chosen_sq)].type;
        board[static_cast<std::size_t>(chosen_sq)] = {};
        board[static_cast<std::size_t>(target)] = chosen_piece;
        if (departing == koi::PieceType::king) {
            kings[side_idx] = target;
        }
        on_target = chosen_piece.type;
        side = enemy;
    }

    while (depth > 0) {
        gains[depth - 1] = -std::max(-gains[depth - 1], gains[depth]);
        --depth;
    }
    return gains[0];
}

} // namespace reference_see

void test_static_exchange_matches_reference_oracle_across_pins_and_batteries() {
    // Curated positions covering diagonal/orthogonal pins, recaptures along
    // the pin ray, capturing the pinner itself, rook/queen and bishop/queen
    // batteries, x-ray uncovered pins during multi-ply exchanges, king
    // recaptures, en passant, and promotion recaptures.
    const std::vector<std::string_view> fens{
        // Pinned white knight on d4 (king b2, black bishop g7) cannot recapture on e6;
        // queen on e3 vs defended knight on e6.
        "4k3/6b1/4n3/8/3N4/4Q3/1K6/8 w - - 0 1",
        // White rook on e4 pinned by black rook on e8 can recapture along the e-file
        // (e4xe6) while a pinned knight on e3 cannot recapture off-file on d5.
        "4r1k1/8/4r3/3p4/4R3/4N3/8/4K3 w - - 0 1",
        // Pinned bishop on c3 (king a1, black queen h8) recapturing along the diagonal
        // onto d4 and onto the pinner h8 itself.
        "6kq/8/8/8/3n4/2B5/8/K7 w - - 0 1",
        // X-ray uncovered pin mid-exchange: White R on e4 takes d4, leaving White N on e2
        // pinned to White K on e1 by Black R on e8 so N cannot recapture on d4.
        "4r1k1/8/8/3q4/3nR3/8/4N3/4K3 w - - 0 1",
        // Stacked orthogonal & diagonal batteries (R+R+Q vs R+Q, B+Q vs B+Q).
        "3rk3/3r4/5b2/3n2q1/2B5/1Q1R4/3R4/4K3 w - - 0 1",
        // King recapture onto undefended vs slider-defended vs x-ray-defended square.
        "3rk3/8/8/3r4/3p4/4K3/8/8 w - - 0 1",
        "4k3/8/8/3r4/3n4/4K3/8/8 w - - 0 1",
        // En passant initial capture with defenders and horizontal rook pin behind.
        "4k3/8/8/1r1pP1K1/8/8/8/3R4 w - d6 0 1",
        "4k3/2n5/8/3pP3/8/3B4/8/3RK3 w - d6 0 1",
        // Promotion capture plus subsequent recapturing pawn promoting on the 8th rank.
        "1r1q2k1/P1P5/8/8/8/8/8/1R2K3 w - - 0 1",
        "1n2k3/2P5/8/8/8/8/4p3/3RK3 w - - 0 1",
        // Kiwipete & rich middlegame tactical clusters.
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
        "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 0 7",
        "2r2rk1/1bqnbppp/p2ppn2/1p6/3NPP2/1BN1B3/PPP1Q1PP/2KR3R w - - 0 13",
        "6k1/5ppp/4p3/3pP3/2qP4/2P2Q2/5PPP/6K1 b - - 0 30",
        // Black-to-move pinned recapturer + x-ray battery + interposition capture.
        "4k3/4n3/8/3Nr3/3Q4/8/8/4R1K1 b - - 0 1",
        "1k6/8/2b5/3N4/4r3/5Q2/6B1/4K2R b - - 0 1",
        // Dense capture-heavy middlegame (both sides to move) + black promotion captures.
        "r2q1rk1/pp2bppp/2n1bn2/2pp4/3P4/2NBPN2/PP3PPP/R1BQ1RK1 b - - 0 9",
        "r1b2rk1/ppqn1ppp/2pbpn2/8/2PP4/2N1PN2/PPQ1BPPP/R1B2RK1 w - - 0 9",
        "3rk3/8/8/8/8/8/p1p5/1R1Q2K1 b - - 0 1",
    };

    std::size_t captures_checked = 0;
    for (const std::string_view fen : fens) {
        const koi::GameState state = require_state(fen);
        const koi::detail::ExchangeContext ctx = koi::detail::exchange_context_from(state);
        koi::MoveMetadataList moves;
        state.legal_moves_with_metadata(moves, true, true);
        for (const koi::MoveMetadata& meta : moves) {
            const int via_move = koi::detail::static_exchange_gain(state, meta.move);
            const int via_meta = koi::detail::static_exchange_gain(state, meta);
            const int via_ctx = koi::detail::static_exchange_gain(ctx, meta);
            require(via_move == via_meta && via_meta == via_ctx,
                    "all three static_exchange_gain overloads must agree bit for bit");
            if (meta.kind != koi::MoveKind::castling) {
                bool fast_check = false;
                require(koi::detail::try_exchange_move_gives_check(ctx, meta, fast_check),
                        "single-king non-castling move must be handled by try_exchange_move_gives_check");
                require(fast_check == state.move_gives_check(meta.move),
                        "try_exchange_move_gives_check must match GameState::move_gives_check on " +
                        meta.move.uci() + " in " + std::string(fen));
            }
            if (meta.is_capture() || meta.captured_piece != koi::PieceType::none) {
                const int oracle = reference_see::oracle_static_exchange_gain(state, meta);
                require(via_ctx == oracle,
                        "static_exchange_gain must match independent mailbox SEE oracle on " +
                        meta.move.uci() + " in " + std::string(fen) + " (got " +
                        std::to_string(via_ctx) + ", expected " + std::to_string(oracle) + ")");
                ++captures_checked;
            } else {
                require(via_ctx == 0,
                        "non-captures must report zero static exchange gain");
            }
        }
    }
    require(captures_checked >= 60U,
            "SEE differential fixture must cover at least 60 distinct legal captures");

    // Verify specific pin-legality outcomes explicitly so a symmetric oracle bug
    // could not mask them.
    {
        // X-ray uncovered pin: White R on e4 takes d4, Black Q takes d4, White N on e2
        // is now pinned to White K on e1 by Black R on e8 and cannot recapture.
        // Expected gain: +N(320) - R(500) = -180.
        const koi::GameState state = require_state("4r1k1/8/8/3q4/3nR3/8/4N3/4K3 w - - 0 1");
        require(koi::detail::static_exchange_gain(state, require_move("e4d4")) == -180,
                "x-ray uncovered pin during SEE must forbid the newly pinned knight recapture");
    }
    {
        // Pinned rook on e4 capturing along its own pin file onto e6 (defended by e8):
        // White loses R(500) after taking R(500), gain == 0; pinned N on e3 cannot take d5.
        const koi::GameState state = require_state("4r1k1/8/4r3/3p4/4R3/4N3/8/4K3 w - - 0 1");
        require(koi::detail::static_exchange_gain(state, require_move("e4e6")) == 0,
                "pinned rook must be allowed to capture along its pin file");
    }
}

void test_order_tactical_matches_general_ordering_and_reuses_exchange_context() {
    koi::detail::SearchMoveOrdering ordering;
    koi::GameState state = require_state(
        "r1b1k2r/1P1pqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/P1PBBPPP/R3K2R w KQkq - 0 1");
    state.detach_mirror();

    koi::MoveMetadataList tactical_ref;
    require(state.legal_tactical_only_search_moves_with_metadata(tactical_ref),
            "detached state must generate tactical-only search moves");
    require(tactical_ref.size() >= 4U,
            "tactical parity fixture must have multiple captures and promotions");

    koi::detail::SearchHistoryContext history{};
    history.count = 0;
    history.ply = 3;
    history.pawn_key = state.pawn_key();
    for (const std::optional<koi::Move> tt_move :
         {std::optional<koi::Move>{std::nullopt},
          std::optional<koi::Move>{tactical_ref.back().move}}) {
        koi::MoveMetadataList expected = tactical_ref;
        koi::MoveMetadataList actual = tactical_ref;
        ordering.order(state, expected, tt_move, history);
        std::optional<koi::detail::ExchangeContext> ctx;
        ordering.order_tactical(state, actual, tt_move, ctx);
        require(ctx.has_value(),
                "order_tactical must populate the reusable ExchangeContext when captures need SEE");
        require(actual.size() == expected.size(),
                "order_tactical must preserve tactical move count");
        for (std::size_t i = 0; i < expected.size(); ++i) {
            require(actual[i].move == expected[i].move &&
                        actual[i].ordering_score == expected[i].ordering_score &&
                        actual[i].see_computed == expected[i].see_computed &&
                        actual[i].see_score == expected[i].see_score,
                    "order_tactical must match order() bit-for-bit on tactical lists");
            bool fast_check = false;
            require(koi::detail::try_exchange_move_gives_check(*ctx, actual[i], fast_check) &&
                        fast_check == state.move_gives_check(actual[i].move),
                    "reused ExchangeContext check probe must match GameState::move_gives_check");
        }
    }

    // Empty and single-move lists must also match order() cleanly.
    {
        koi::MoveMetadataList empty_list;
        std::optional<koi::detail::ExchangeContext> empty_ctx;
        ordering.order_tactical(state, empty_list, std::nullopt, empty_ctx);
        require(empty_list.empty() && !empty_ctx.has_value(),
                "order_tactical on an empty list must be a no-op");

        koi::MoveMetadataList single_expected;
        (void)single_expected.push_back(tactical_ref[0]);
        koi::MoveMetadataList single_actual = single_expected;
        ordering.order(state, single_expected, std::nullopt, history);
        std::optional<koi::detail::ExchangeContext> single_ctx;
        ordering.order_tactical(state, single_actual, std::nullopt, single_ctx);
        require(single_actual[0].move == single_expected[0].move &&
                    single_actual[0].ordering_score == single_expected[0].ordering_score &&
                    single_actual[0].see_computed == single_expected[0].see_computed &&
                    single_actual[0].see_score == single_expected[0].see_score,
                "single-move order_tactical must match order() exactly");
    }
}

void test_quiet_and_continuation_scores_fast_path_matches_unsealed_reference() {
    koi::GameState state = koi::test::require_value(
        koi::GameState::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/P1PBBPPP/R3K2R w KQkq - 0 1"),
        "tactical test position must parse");
    state.detach_mirror();

    koi::MoveMetadataList moves;
    state.legal_search_moves_with_metadata(moves, true);
    require(!moves.empty(), "test position must have legal moves");

    koi::detail::SearchOrderingTables tables;
    const std::array<koi::Move, 6> seq{
        require_move("e2e4"), require_move("e7e5"), require_move("g1f3"),
        require_move("b8c6"), require_move("f1c4"), require_move("g8f6"),
    };

    for (const int ply : {0, 2, 4, 6, 12}) {
        for (const std::size_t count : {std::size_t{0}, std::size_t{2}, std::size_t{6}}) {
            for (const bool with_null_gap : {false, true}) {
                if (with_null_gap && count < 6U) {
                    continue;
                }
                koi::detail::SearchHistoryContext sealed{};
                sealed.ply = ply;
                sealed.pawn_key = state.pawn_key();
                sealed.count = count;
                koi::detail::SearchHistoryContext unsealed = sealed;
                for (std::size_t d = 0; d < count; ++d) {
                    if (with_null_gap && d == 2U) {
                        sealed.continuation_moves[d] = koi::Move::no_move();
                        sealed.continuation_previous_scaled[d] = 0U;
                        unsealed.continuation_moves[d] = koi::Move::no_move();
                        continue;
                    }
                    sealed.continuation_moves[d] = seq[d];
                    sealed.continuation_previous_scaled[d] = static_cast<std::uint32_t>(
                        koi::detail::table_move_index(seq[d]) * 131U);
                    unsealed.continuation_moves[d] = seq[d];
                }
                const auto verify = [&]() {
                    const auto batch =
                        tables.prepare_quiet_history_batch(koi::Color::white, sealed);
                    for (const koi::MoveMetadata& m : moves) {
                        const auto actual =
                            tables.quiet_and_continuation_scores(koi::Color::white, m, sealed);
                        const auto expected =
                            tables.quiet_and_continuation_scores(koi::Color::white, m, unsealed);
                        const int expected_cont =
                            tables.continuation_history_score(m, unsealed);
                        const int expected_quiet = m.is_capture()
                            ? 0
                            : tables.quiet_history_score(koi::Color::white, m, unsealed);
                        require(actual.quiet == expected.quiet &&
                                    actual.continuation == expected.continuation &&
                                    actual.quiet == expected_quiet &&
                                    actual.continuation == expected_cont,
                                "sealed 6-ply continuation fast path must match unsealed reference");
                        if (!m.is_capture()) {
                            require(batch.score(m) == actual.quiet,
                                    "QuietHistoryBatch::score must match quiet_and_continuation_scores");
                        }
                    }
                };
                verify();
                for (std::size_t i = 0; i < moves.size(); ++i) {
                    if (!moves[i].is_capture() &&
                        moves[i].move.promotion() == koi::Promotion::none) {
                        tables.record_quiet_cutoff(koi::Color::white, moves[i], 6, sealed);
                    } else if (moves[i].is_capture()) {
                        tables.record_capture_cutoff(moves[i], 6, sealed);
                    }
                    if (i >= 4U) {
                        break;
                    }
                }
                verify();
            }
        }
    }
}

void test_ordering_pool_persists_histories_and_resets_on_epoch() {
    using koi::Color;
    using koi::Move;
    using koi::MoveMetadata;
    using koi::PieceType;
    using koi::Square;
    using koi::detail::SearchHistoryContext;
    using koi::detail::SearchOrderingPool;
    using koi::detail::SearchOrderingTables;

    SearchOrderingPool pool;
    const Move quiet = require_move("e2e4");
    MoveMetadata meta{};
    meta.move = quiet;
    meta.moving_piece = PieceType::pawn;
    SearchHistoryContext ctx = zeroed_history_context();
    ctx.pawn_key = 0x123456789ABCDEF0ULL;

    int learned_quiet = 0;
    int learned_corr = 0;
    {
        auto lease = pool.acquire();
        require(lease.tables != nullptr, "pool acquire must yield non-null tables");
        lease.tables->record_quiet_cutoff(Color::white, meta, 6, ctx);
        lease.tables->update_correction(11U, 22U, 33U, 44U, 55U, 40, 66U, true);
        require(lease.tables->is_killer(quiet, 0), "killer must be active during the first search");
        learned_quiet = lease.tables->quiet_history_score(Color::white, meta, ctx);
        learned_corr = lease.tables->correction_value(11U, 22U, 33U, 44U, 55U, 66U, true);
        require(learned_corr > 0, "correction history must record positive bonus");
    }

    // Subsequent search in the same game retains histories and correction
    // values while clearing ply-specific killers and resetting low-ply history.
    {
        auto lease = pool.acquire();
        require(!lease.tables->is_killer(quiet, 0),
                "prepare_new_search must clear stale killers between moves");
        require(lease.tables->correction_value(11U, 22U, 33U, 44U, 55U, 66U, true) == learned_corr,
                "correction history must persist across consecutive moves");
        require(lease.tables->quiet_history_score(Color::white, meta, ctx) > -1'000,
                "quiet history must persist across consecutive moves");

        // Overlapping concurrent acquire gets an isolated fresh table.
        auto overlap = pool.acquire();
        require(overlap.tables.get() != lease.tables.get(),
                "concurrent acquire must return a distinct table");
        require(overlap.tables->correction_value(11U, 22U, 33U, 44U, 55U, 66U, true) == 0,
                "concurrent fallback table must start clean");

        // Resetting while a lease is active invalidates the in-flight epoch so
        // its release cannot pollute the next game.
        pool.reset();
    }

    {
        auto fresh = pool.acquire();
        require(fresh.tables->correction_value(11U, 22U, 33U, 44U, 55U, 66U, true) == 0,
                "reset must discard in-flight tables from the prior epoch");
        require(fresh.tables->quiet_history_score(Color::white, meta, ctx) != learned_quiet,
                "reset must restore fresh history priors");
    }

    // Multi-worker pooling retains multiple distinct tables concurrently and
    // trim() discards excess idle entries when thread count shrinks.
    {
        pool.reset();
        auto lease_a = pool.acquire();
        auto lease_b = pool.acquire();
        auto lease_c = pool.acquire();
        require(lease_a.tables.get() != lease_b.tables.get() &&
                    lease_b.tables.get() != lease_c.tables.get() &&
                    lease_a.tables.get() != lease_c.tables.get(),
                "multi-worker leases must receive distinct ordering tables");
        lease_a.tables->update_correction(1U, 2U, 3U, 4U, 5U, 32, 6U, true);
        lease_b.tables->update_correction(7U, 8U, 9U, 10U, 11U, 28, 12U, true);
        lease_c.tables->update_correction(13U, 14U, 15U, 16U, 17U, 24, 18U, true);
    }
    require(pool.cached_count() == 3U,
            "releasing three concurrent leases must retain all three tables");
    pool.trim(1U);
    require(pool.cached_count() == 1U,
            "trim(1) must discard excess idle ordering tables");

    // Lease move constructor and move assignment transfer ownership without leaking.
    {
        pool.reset();
        auto src = pool.acquire();
        auto* raw_src = src.tables.get();
        koi::detail::SearchOrderingPool::Lease moved_ctor(std::move(src));
        require(src.tables == nullptr && moved_ctor.tables.get() == raw_src,
                "SearchOrderingPool::Lease move ctor must transfer ownership");
        auto dst = pool.acquire();
        dst = std::move(moved_ctor);
        require(moved_ctor.tables == nullptr && dst.tables.get() == raw_src &&
                    pool.cached_count() == 1U,
                "SearchOrderingPool::Lease move assignment must release old table and adopt new one");
    }
    require(pool.cached_count() == 2U, "both moved leases must return to the pool");

    // Capacity-64 saturation must drop excess returned tables instead of overflowing.
    {
        pool.reset();
        std::vector<koi::detail::SearchOrderingPool::Lease> many;
        many.reserve(koi::detail::SearchOrderingPool::kMaxPooled + 4U);
        for (std::size_t i = 0; i < koi::detail::SearchOrderingPool::kMaxPooled + 4U; ++i) {
            many.push_back(pool.acquire());
        }
    }
    require(pool.cached_count() == koi::detail::SearchOrderingPool::kMaxPooled,
            "SearchOrderingPool must saturate at kMaxPooled without overflow");
    pool.trim(0U);
    require(pool.cached_count() == 0U, "trim(0) must drain all idle ordering tables");

    // Multi-threaded acquire/release/trim/reset stress (TSan surface).
    {
        std::vector<std::thread> workers;
        for (int t = 0; t < 4; ++t) {
            workers.emplace_back([&pool, &meta, &ctx, t] {
                for (int iter = 0; iter < 48; ++iter) {
                    auto lease = pool.acquire();
                    lease.tables->record_quiet_cutoff(Color::white, meta, 4, ctx);
                    if (t == 0 && (iter % 12) == 0) {
                        pool.trim(2U);
                    } else if (t == 1 && (iter % 17) == 0) {
                        pool.reset();
                    }
                }
            });
        }
        for (std::thread& w : workers) {
            w.join();
        }
        require(pool.cached_count() <= koi::detail::SearchOrderingPool::kMaxPooled,
                "concurrent ordering pool stress must preserve capacity invariant");
    }
}

void test_picker_lazy_history_and_quiet_move_piece_fast_paths() {
    koi::detail::SearchMoveOrdering ordering;
    koi::detail::SearchHistoryContext context = zeroed_history_context();
    struct LazyCounter {
        const koi::detail::SearchHistoryContext* context = nullptr;
        int calls = 0;
    };
    constexpr koi::detail::SearchMovePicker::HistoryInitFn count_init =
        [](void* raw) noexcept -> const koi::detail::SearchHistoryContext* {
            auto* counter = static_cast<LazyCounter*>(raw);
            ++counter->calls;
            return counter->context;
        };

    // 1. Single quiet check in quiescence skips lazy history initialization.
    {
        const koi::GameState rook_state = require_state("4k3/3p1p2/8/8/8/8/8/R3K3 w - - 0 1");
        koi::MoveMetadataList moves;
        static_cast<void>(rook_state.legal_tactical_moves_with_metadata(moves, true, false));
        // Rook a1 has a8+ as the sole quiet check (e1 blocks the e-file).
        std::size_t quiet_checks = 0;
        for (const auto& m : moves) {
            if (!m.is_capture() && m.move.promotion() == koi::Promotion::none && m.gives_check) {
                ++quiet_checks;
            }
        }
        require(quiet_checks == 1U, "fixture must contain exactly one quiet check");
        LazyCounter counter{&context, 0};
        koi::detail::SearchMovePicker picker(
            ordering, rook_state, moves, std::nullopt, nullptr,
            koi::detail::SearchMovePicker::Mode::quiescence);
        picker.set_lazy_history(count_init, &counter);
        std::vector<koi::Move> emitted;
        while (const koi::MoveMetadata* m = picker.next_quiescence<false>()) {
            emitted.push_back(m->move);
        }
        require(counter.calls == 0 && emitted.size() == 1U,
                "single quiet check in unscored quiescence must skip lazy history init");
    }

    // 2. Single legal evasion and 2-evasion TT-hit skip lazy history initialization.
    {
        const koi::GameState forced_one = require_state("k6r/8/8/8/8/8/6P1/7K w - - 0 1");
        koi::MoveMetadataList moves;
        forced_one.legal_moves_with_metadata(moves, true, false);
        require(moves.size() == 1U, "forced evasion fixture must have exactly 1 legal move");
        LazyCounter counter{&context, 0};
        koi::detail::SearchMovePicker picker(
            ordering, forced_one, moves, std::nullopt, nullptr,
            koi::detail::SearchMovePicker::Mode::evasion);
        picker.set_lazy_history(count_init, &counter);
        const koi::MoveMetadata* first = picker.next_evasion<false>();
        require(first != nullptr && first->move == moves[0].move &&
                    picker.next_evasion<false>() == nullptr && counter.calls == 0,
                "single forced evasion must skip lazy history init");

        // Two-evasion TT hit emits both moves without scoring the remaining single evasion.
        const koi::GameState two_evasions = require_state("k6r/8/8/8/8/8/8/7K w - - 0 1");
        moves.clear();
        two_evasions.legal_moves_with_metadata(moves, true, false);
        require(moves.size() == 2U, "two-evasion fixture must have 2 legal moves");
        LazyCounter counter2{&context, 0};
        koi::detail::SearchMovePicker picker2(
            ordering, two_evasions, moves, moves[1].move, nullptr,
            koi::detail::SearchMovePicker::Mode::evasion);
        picker2.set_lazy_history(count_init, &counter2);
        const koi::MoveMetadata* m0 = picker2.next_evasion<false>();
        require(m0 != nullptr && m0->move == moves[1].move,
                "two-evasion TT hit must emit TT move first");
        const koi::MoveMetadata* m1 = picker2.next_evasion<false>();
        require(m1 != nullptr && m1->move == moves[0].move &&
                    picker2.next_evasion<false>() == nullptr && counter2.calls == 0,
                "two-evasion TT hit must emit remaining move without lazy history init");
    }

    // 3. Fast quiet-only move legality rejects captures, en passant, promotions, and illegal moves.
    {
        const koi::GameState state = require_state(
            "r3k2r/1P6/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1");
        koi::PieceType piece = koi::PieceType::none;
        require(!state.try_legal_quiet_move_piece(*koi::Move::parse_uci("e5d6"), piece),
                "en passant capture must be rejected by try_legal_quiet_move_piece");
        require(!state.try_legal_quiet_move_piece(*koi::Move::parse_uci("b7a8q"), piece),
                "capture promotion must be rejected by try_legal_quiet_move_piece");
        require(!state.try_legal_quiet_move_piece(*koi::Move::parse_uci("b7b8q"), piece),
                "quiet promotion must be rejected by try_legal_quiet_move_piece");
        require(!state.try_legal_quiet_move_piece(*koi::Move::parse_uci("a1a8"), piece),
                "normal capture must be rejected by try_legal_quiet_move_piece");
        require(!state.try_legal_quiet_move_piece(*koi::Move::parse_uci("e5e7"), piece),
                "illegal pawn jump must be rejected by try_legal_quiet_move_piece");
        require(state.try_legal_quiet_move_piece(*koi::Move::parse_uci("e1g1"), piece) &&
                    piece == koi::PieceType::king,
                "legal kingside castling must be accepted as king quiet move");
        require(state.try_legal_quiet_move_piece(*koi::Move::parse_uci("e5e6"), piece) &&
                    piece == koi::PieceType::pawn,
                "legal pawn push must be accepted with moving piece pawn");
    }
}

void test_piece_to_continuation_history_isolation_weighting_and_batch_parity() {
    using koi::Color;
    using koi::Move;
    using koi::MoveMetadata;
    using koi::PieceType;
    using koi::detail::SearchHistoryContext;
    using koi::detail::SearchOrderingTables;

    constexpr auto encode_pt = [](const PieceType piece, const Move move) -> std::uint16_t {
        return static_cast<std::uint16_t>(
            static_cast<std::size_t>(piece) * 64U + move.to().index());
    };
    const auto make_quiet_meta = [](const char* uci, const PieceType piece) -> MoveMetadata {
        MoveMetadata m{};
        m.move = *Move::parse_uci(uci);
        m.moving_piece = piece;
        return m;
    };

    SearchOrderingTables tables;
    const MoveMetadata cur_n = make_quiet_meta("b1c3", PieceType::knight);
    const MoveMetadata cur_b = make_quiet_meta("f1c4", PieceType::bishop);
    const Move prev1_move = *Move::parse_uci("g8f6");
    const Move prev2_move = *Move::parse_uci("e2e4");
    const Move prev4_move = *Move::parse_uci("d2d4");
    const Move prev6_move = *Move::parse_uci("g1f3");

    SearchHistoryContext ctx = zeroed_history_context();
    ctx.count = 6;
    ctx.ply = 6;
    ctx.side = Color::white;
    ctx.continuation_moves[0] = prev1_move;
    ctx.continuation_moves[1] = prev2_move;
    ctx.continuation_moves[2] = *Move::parse_uci("e7e5");
    ctx.continuation_moves[3] = prev4_move;
    ctx.continuation_moves[4] = *Move::parse_uci("d7d5");
    ctx.continuation_moves[5] = prev6_move;
    ctx.continuation_piece_to[0] = encode_pt(PieceType::knight, prev1_move);
    ctx.continuation_piece_to[1] = encode_pt(PieceType::pawn, prev2_move);
    ctx.continuation_piece_to[2] = encode_pt(PieceType::pawn, ctx.continuation_moves[2]);
    ctx.continuation_piece_to[3] = encode_pt(PieceType::pawn, prev4_move);
    ctx.continuation_piece_to[4] = encode_pt(PieceType::pawn, ctx.continuation_moves[4]);
    ctx.continuation_piece_to[5] = encode_pt(PieceType::knight, prev6_move);

    // 1. Unvisited piece-to continuation pairs start strictly neutral (zero prior).
    require(tables.continuation_history_score(cur_n, ctx) == 0,
            "unvisited piece-to continuation pairs must initialize to zero");

    // 2. Recording a cutoff populates dedicated ply-1 and own ply-2/4/6 slots
    //    without colliding with different piece types on the same destination
    //    square or with the opposite color.
    tables.record_quiet_cutoff(Color::white, cur_n, 6, ctx);
    const int full_score = tables.continuation_history_score(cur_n, ctx);
    require(full_score > 0, "cutoff must raise piece-to continuation score");

    // Verify exact 1 + 1 + 1/2 + 1/4 weighting across ply-1, ply-2, ply-4, ply-6.
    SearchHistoryContext only_ply1 = zeroed_history_context();
    only_ply1.count = 1;
    only_ply1.side = Color::white;
    only_ply1.continuation_moves[0] = prev1_move;
    only_ply1.continuation_piece_to[0] = ctx.continuation_piece_to[0];
    const int s1 = tables.continuation_history_score(cur_n, only_ply1);
    require(s1 > 0, "dedicated ply-1 piece-to slot must receive cutoff bonus");

    SearchHistoryContext only_ply2 = zeroed_history_context();
    only_ply2.count = 2;
    only_ply2.side = Color::white;
    only_ply2.continuation_moves[1] = prev2_move;
    only_ply2.continuation_piece_to[1] = ctx.continuation_piece_to[1];
    const int s2 = tables.continuation_history_score(cur_n, only_ply2);
    require(s2 == s1, "ply-2 own continuation slot must receive equal single cutoff bonus");

    SearchHistoryContext only_ply4 = zeroed_history_context();
    only_ply4.count = 4;
    only_ply4.side = Color::white;
    only_ply4.continuation_moves[3] = prev4_move;
    only_ply4.continuation_piece_to[3] = ctx.continuation_piece_to[3];
    const int s4 = tables.continuation_history_score(cur_n, only_ply4);
    require(s4 == s2 / 2, "ply-4 continuation read must apply 1/2 weight");

    SearchHistoryContext only_ply6 = zeroed_history_context();
    only_ply6.count = 6;
    only_ply6.side = Color::white;
    only_ply6.continuation_moves[5] = prev6_move;
    only_ply6.continuation_piece_to[5] = ctx.continuation_piece_to[5];
    const int s6 = tables.continuation_history_score(cur_n, only_ply6);
    require(s6 == s2 / 4, "ply-6 continuation read must apply 1/4 weight");
    require(full_score == s1 + s2 + s4 + s6,
            "full piece-to continuation score must equal ply-1 + ply-2 + ply-4/2 + ply-6/4");

    // 3. Collision isolation: different previous piece on same destination square,
    //    different current piece on same destination square, and opposite side
    //    all remain strictly zero.
    SearchHistoryContext diff_prev_piece = only_ply1;
    diff_prev_piece.continuation_piece_to[0] = encode_pt(PieceType::bishop, prev1_move);
    require(tables.continuation_history_score(cur_n, diff_prev_piece) == 0,
            "different previous piece on same square must not collide");

    MoveMetadata same_dest_diff_piece = cur_n;
    same_dest_diff_piece.moving_piece = PieceType::bishop;
    require(tables.continuation_history_score(same_dest_diff_piece, ctx) == 0,
            "different current piece on same destination must not collide");

    SearchHistoryContext opp_side = ctx;
    opp_side.side = Color::black;
    require(tables.continuation_history_score(cur_n, opp_side) == 0,
            "opposite side piece-to continuation table must remain isolated");

    // 4. Dedicated ply-1 table must stay isolated from own ply-2/4/6 table even
    //    when the same `(piece, to)` key appears at ply-1 vs ply-2.
    SearchHistoryContext swapped_to_ply2 = zeroed_history_context();
    swapped_to_ply2.count = 2;
    swapped_to_ply2.side = Color::white;
    swapped_to_ply2.continuation_moves[1] = prev1_move;
    swapped_to_ply2.continuation_piece_to[1] = ctx.continuation_piece_to[0];
    require(tables.continuation_history_score(cur_n, swapped_to_ply2) == 0,
            "ply-1 response table must remain separate from own ply-2/4/6 table");

    // 5. QuietHistoryBatch parity for both full (all_pt_cont) and partial masks.
    tables.record_quiet_fail(Color::white, cur_b, 5, ctx);
    for (const SearchHistoryContext* sample : {&ctx, &only_ply1, &only_ply4}) {
        const auto batch = tables.prepare_quiet_history_batch(Color::white, *sample);
        require(batch.use_pt_cont, "piece-to batch path must activate when context carries piece-to keys");
        require(batch.all_pt_cont == (sample == &ctx),
                "all_pt_cont flag must reflect full 4-slot occupancy");
        for (const MoveMetadata* m : {&cur_n, &cur_b}) {
            const int single = tables.quiet_history_score(Color::white, *m, *sample);
            const auto pair = tables.quiet_and_continuation_scores(Color::white, *m, *sample);
            const int batched = batch.score(*m);
            require(single == batched && pair.quiet == batched,
                    "QuietHistoryBatch must match scalar piece-to quiet history exactly");
            if (batch.all_pt_cont && batch.low_ply_row == nullptr) {
                using ContMode = SearchOrderingTables::QuietHistoryBatch::ContMode;
                const int specialized = batch.score_legal<ContMode::all_pt, true>(*m);
                require(specialized == batched,
                        "specialized all_pt_cont fast path must match generic QuietHistoryBatch exactly");
            }
        }
    }

    // 6. Parent feedback updates parent's ply-1 (`ctx[1]`) and own ply-2/4 (`ctx[2], ctx[4]`).
    SearchHistoryContext child_ctx = zeroed_history_context();
    child_ctx.count = 5;
    child_ctx.ply = 5;
    child_ctx.side = Color::black;
    const Move parent_move = *Move::parse_uci("c2c4");
    const Move gp1_move = *Move::parse_uci("b8c6");
    const Move gp2_move = *Move::parse_uci("g2g3");
    child_ctx.continuation_moves[0] = parent_move;
    child_ctx.continuation_moves[1] = gp1_move;
    child_ctx.continuation_moves[2] = gp2_move;
    child_ctx.continuation_piece_to[0] = encode_pt(PieceType::pawn, parent_move);
    child_ctx.continuation_piece_to[1] = encode_pt(PieceType::knight, gp1_move);
    child_ctx.continuation_piece_to[2] = encode_pt(PieceType::pawn, gp2_move);
    tables.record_parent_fail_low(Color::white, parent_move, PieceType::pawn, 4, child_ctx, 6);

    SearchHistoryContext parent_query = zeroed_history_context();
    parent_query.count = 2;
    parent_query.side = Color::white;
    parent_query.continuation_moves[0] = gp1_move;
    parent_query.continuation_moves[1] = gp2_move;
    parent_query.continuation_piece_to[0] = encode_pt(PieceType::knight, gp1_move);
    parent_query.continuation_piece_to[1] = encode_pt(PieceType::pawn, gp2_move);
    const MoveMetadata parent_meta = make_quiet_meta("c2c4", PieceType::pawn);
    const int after_fail_low = tables.continuation_history_score(parent_meta, parent_query);
    require(after_fail_low > 0, "parent fail-low must reward parent piece-to continuations");
    tables.record_parent_refuted(Color::white, parent_move, PieceType::pawn, 4, child_ctx, 8);
    require(tables.continuation_history_score(parent_meta, parent_query) < after_fail_low,
            "parent refutation must penalize parent piece-to continuations");

    // 7. prepare_new_search() retains piece-to continuations across moves; clear() zeroes them.
    tables.prepare_new_search();
    require(tables.continuation_history_score(cur_n, ctx) == full_score,
            "prepare_new_search must preserve piece-to continuation history across moves");
    tables.clear();
    require(tables.continuation_history_score(cur_n, ctx) == 0,
            "clear must reset piece-to continuation history to zero");
}

void test_pin_free_quiet_see_ge_thresholds_xrays_and_king_guards() {
    const auto eval_quiet_see = [](const char* fen, const char* uci, const int threshold) -> bool {
        const koi::GameState state = require_state(fen);
        const auto move = koi::Move::parse_uci(uci);
        require(move.has_value() && state.is_legal(*move),
                std::string("quiet_see_ge fixture move must be legal: ") + uci);
        const auto meta = state.describe_move(*move);
        require(meta.has_value() && !meta->is_capture(),
                std::string("quiet_see_ge fixture move must be quiet: ") + uci);
        const auto info = state.search_node_info();
        const auto& bb = *info.piece_bitboards;
        const std::uint64_t occ0 = bb[0][1] | bb[0][2] | bb[0][3] | bb[0][4] | bb[0][5] | bb[0][6];
        const std::uint64_t occ1 = bb[1][1] | bb[1][2] | bb[1][3] | bb[1][4] | bb[1][5] | bb[1][6];
        return koi::detail::quiet_see_ge(bb, occ0, occ1, state.side_to_move(), *meta, threshold);
    };

    // 1. Exact threshold boundary: knight (320) moves to e5 attacked by black pawn (100),
    //    defended by white knight on c4 -> SEE = -320 + 100 = -220.
    const char* knight_vs_pawn = "4k3/8/3p4/8/2N5/5N2/8/4K3 w - - 0 1";
    require(eval_quiet_see(knight_vs_pawn, "f3e5", -220),
            "SEE == threshold (-220 >= -220) must pass");
    require(!eval_quiet_see(knight_vs_pawn, "f3e5", -219),
            "SEE < threshold (-220 < -219) must fail");
    // Unattacked square always passes even at threshold 0.
    require(eval_quiet_see(knight_vs_pawn, "f3h4", 0),
            "unattacked destination square must pass quiet_see_ge");

    // 2. Material fast-exit: pawn (100) stepping onto undefended attacked square
    //    (g5 knight attacks e4) fails at -99 but passes at -100.
    const char* hanging_pawn = "4k3/8/8/6n1/8/4P3/8/4K3 w - - 0 1";
    require(eval_quiet_see(hanging_pawn, "e3e4", -100),
            "pawn SEE (-100) must pass at threshold -100");
    require(!eval_quiet_see(hanging_pawn, "e3e4", -99),
            "undefended hanging pawn must fail at threshold -99");

    // 3. X-ray battery uncover behind `from`: white rook on e2 moves to e5,
    //    uncovering white rook on e1 behind it against black rook on e8 -> SEE = 0.
    const char* xray_battery = "4r1k1/8/8/8/8/8/4R3/4R1K1 w - - 0 1";
    require(eval_quiet_see(xray_battery, "e2e5", 0),
            "x-ray rook behind departure square must defend destination (SEE == 0)");

    // 4. King recapture guard: white knight moves to g6 attacked only by black king on h7.
    //    Undefended -> SEE = -320; defended by white bishop on e4 -> black king cannot take (SEE = 0).
    require(!eval_quiet_see("8/7k/8/8/5N2/8/8/4K3 w - - 0 1", "f4g6", -319),
            "undefended knight attacked by enemy king must fail quiet_see_ge");
    require(eval_quiet_see("8/7k/8/8/4BN2/8/8/4K3 w - - 0 1", "f4g6", 0),
            "defended knight attacked only by enemy king must pass quiet_see_ge");

    // 5. Castling and king quiet moves always pass safely.
    require(eval_quiet_see("4k3/8/8/8/8/8/8/4K2R w K - 0 1", "e1g1", 0),
            "castling must pass quiet_see_ge");
    require(eval_quiet_see("4k3/8/8/8/8/8/8/4K3 w - - 0 1", "e1d2", 0),
            "king quiet moves must pass quiet_see_ge");
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<koi::test::TestCase> tests{
        {"TT and MVV-LVA ordering", test_tt_move_and_mvv_lva_capture_preference},
        {"SEE capture ordering", test_static_exchange_orders_safe_captures_ahead_of_poisoned_captures},
        {"SEE sniper-pin and battery differential oracle",
         test_static_exchange_matches_reference_oracle_across_pins_and_batteries},
        {"killer history stable ordering", test_killer_history_and_tie_breaking_are_deterministic},
        {"killer tier outranks saturated history", test_killer_tier_outranks_saturated_history},
        {"counter move tier", test_countermove_tier_outranks_history_but_not_a_killer},
        {"counter move confidence", test_unproven_countermove_does_not_outrank_saturated_history},
        {"counter move collision confidence", test_countermove_confidence_ignores_colliding_continuation_history},
        {"counter move failure confidence", test_countermove_failure_clears_exact_confidence},
        {"quiet checks before quiet moves", test_quiet_checks_are_ordered_before_ordinary_quiet_moves},
        {"history malus and continuation ordering", test_history_malus_and_continuation_history_shape_quiet_ordering},
        {"history saturation overflow safety", test_history_saturation_does_not_overflow_signed_intermediates},
        {"parent move feedback", test_parent_move_feedback_rewards_fail_low_and_penalizes_refutation},
        {"cached move scores", test_metadata_ordering_score_is_cached_with_see},
        {"picker emitted scores", test_picker_emitted_scores_match_recomputed_priority},
        {"quiescence picker differential", test_quiescence_picker_matches_documented_reference},
        {"deferred SEE generation", test_search_move_generation_can_defer_see},
        {"quiet-only check metadata", test_search_move_generation_can_skip_capture_check_analysis},
        {"deferred SEE ordering", test_ordering_resolves_deferred_see_for_search_moves},
        {"correction history saturation", test_correction_history_saturates_and_resets},
        {"extended correction history weights", test_extended_correction_history_weights_and_bounds},
        {"continuation correction history tracks and resets",
         test_continuation_correction_history_tracks_and_resets},
        {"quiet history gravity scale", test_quiet_history_gravity_keeps_the_lmr_scale},
        {"saturated capture history ordering and staging",
         test_saturated_capture_history_preserves_mvv_and_good_capture_staging},
        {"negative ply history context bounds",
         test_negative_ply_history_context_skips_low_ply_table_safely},
        {"vector ordering bounds and illegal filtering",
         test_vector_ordering_drops_illegal_moves_and_handles_oversized_inputs},
        {"tactical ordering parity and ExchangeContext reuse",
         test_order_tactical_matches_general_ordering_and_reuses_exchange_context},
        {"quiet and continuation history fast path parity",
         test_quiet_and_continuation_scores_fast_path_matches_unsealed_reference},
        {"ordering pool persists histories and resets on epoch",
         test_ordering_pool_persists_histories_and_resets_on_epoch},
        {"picker lazy history and quiet move piece fast paths",
         test_picker_lazy_history_and_quiet_move_piece_fast_paths},
        {"piece-to continuation history isolation weighting and batch parity",
         test_piece_to_continuation_history_isolation_weighting_and_batch_parity},
        {"pin-free quiet SEE thresholds x-rays and king guards",
         test_pin_free_quiet_see_ge_thresholds_xrays_and_king_guards},
    };

    return koi::test::run_tests(tests, argc, argv);
}
