#include "koi/completion_gate.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <string_view>
#include <thread>
#include <vector>

#include "koi_test_support.hpp"

namespace {

using koi::CompletionCandidate;
using koi::CompletionDisposition;
using koi::CompletionGate;
using koi::CompletionOnce;
using koi::GameState;
using koi::Move;
using koi::SearchLimits;
using koi::SearchRequestIdentity;

using koi::test::require;

Move move(std::string_view uci) {
    return koi::test::require_value(Move::parse_uci(uci), "test move must parse");
}

SearchRequestIdentity identity(const GameState& root, std::uint64_t generation = 1) {
    return SearchRequestIdentity{generation, root.position_key(), root.fen()};
}

CompletionCandidate candidate(const GameState& root, std::string_view best,
                               std::uint64_t generation = 1) {
    CompletionCandidate value;
    value.best_move = move(best);
    value.pv = {*value.best_move};
    value.identity = identity(root, generation);
    return value;
}

void test_current_root_move_is_emitted() {
    const GameState root = GameState::startpos();
    CompletionGate gate;
    const auto result = gate.validate(root, SearchLimits{}, identity(root),
                                      candidate(root, "e2e4"));
    require(result.disposition == CompletionDisposition::emit,
            "a legal current-root result must be emitted");
    require(result.best_move == move("e2e4"), "the validated move must be preserved");
    require(!result.fallback_used, "a valid result must not use fallback");
}

void test_stale_generation_is_suppressed() {
    const GameState root = GameState::startpos();
    CompletionGate gate;
    const auto result = gate.validate(root, SearchLimits{}, identity(root, 2),
                                      candidate(root, "e2e4", 1));
    require(result.disposition == CompletionDisposition::suppress_stale,
            "a stale result must be suppressed");
    require(!result.best_move.has_value(), "stale output must not carry a move");
}

void test_mismatched_root_key_is_suppressed_even_for_a_legal_looking_move() {
    const auto parsed = GameState::from_fen(
        "r1bqkbnr/pppppppp/8/8/3P4/2n5/PPP2PPP/RNBQKBNR w KQkq - 0 2");
    require(parsed.has_value(), "the legal-looking d4c3 root fixture must parse");
    const GameState root = *parsed;
    CompletionCandidate result = candidate(root, "d4c3");
    const SearchRequestIdentity mismatched{result.identity.generation,
                                          result.identity.root_key ^ 1ULL,
                                          result.identity.root_fen};
    CompletionGate gate;
    const auto validation = gate.validate(root, SearchLimits{}, mismatched, result);
    require(validation.disposition == CompletionDisposition::suppress_stale,
            "a legal-looking move from a mismatched root key must be suppressed");
    require(!validation.best_move.has_value(),
            "root-key mismatch suppression must not carry a move to the controller");
}

void test_empty_candidate_with_matching_identity_falls_back() {
    // A setup-prefix failure publishes a completed result with the session's
    // identity but no best move; it must reach the common-legal fallback
    // instead of being suppressed as stale.
    const GameState root = GameState::startpos();
    CompletionCandidate empty;
    empty.identity = identity(root);
    CompletionGate gate;
    const auto result = gate.validate(root, SearchLimits{}, identity(root), empty);
    require(result.identity_match, "the failed completion must match the live request");
    require(result.disposition == CompletionDisposition::fallback,
            "an empty candidate with a matching identity must use the fallback");
    require(result.best_move.has_value() && root.is_legal(*result.best_move),
            "the fallback must produce a legal move for a nonterminal root");
}

void test_illegal_d4c3_uses_a_common_legal_fallback() {
    const auto parsed = GameState::from_fen(
        "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1");
    require(parsed.has_value(), "the d4c3 fixture must parse");
    const GameState root = *parsed;
    CompletionCandidate invalid = candidate(root, "d4c3");
    CompletionGate gate;
    const auto result = gate.validate(root, SearchLimits{}, identity(root), invalid);
    require(result.disposition == CompletionDisposition::fallback,
            "an illegal d4c3 result must use the safe fallback path");
    require(result.fallback_used, "invalid candidates must be marked as fallback");
    require(result.best_move.has_value(), "a nonterminal root must have a fallback");
    require(*result.best_move != move("d4c3") && root.is_legal(*result.best_move),
            "the fallback must be legal and must not be d4c3");
}

void test_searchmoves_is_a_hard_restriction() {
    const GameState root = GameState::startpos();
    SearchLimits limits;
    limits.search_moves_specified = true;
    limits.search_moves = {move("d2d4")};
    CompletionGate gate;
    const auto result = gate.validate(root, limits, identity(root),
                                      candidate(root, "e2e4"));
    require(result.disposition == CompletionDisposition::fallback,
            "a candidate outside searchmoves must be replaced");
    require(result.best_move == move("d2d4"),
            "fallback must remain inside searchmoves");
}

void test_invalid_pv_cannot_be_emitted_as_valid_completion() {
    const GameState root = GameState::startpos();
    CompletionCandidate invalid = candidate(root, "e2e4");
    invalid.pv = {move("e2e4"), move("e7e5"), move("e7e6")};
    CompletionGate gate;
    const auto result = gate.validate(root, SearchLimits{}, identity(root), invalid);
    require(result.disposition == CompletionDisposition::emit,
            "an invalid PV tail must keep the searched best move, not fall back");
    require(result.best_move.has_value() && *result.best_move == move("e2e4"),
            "the searched best move must survive PV truncation");
    require(result.pv.size() == 1 && result.pv.front() == move("e2e4"),
            "the emitted PV must be truncated to the legal prefix");
    require(!result.fallback_used, "a legal searched move must not be a hard fallback");
}

void test_terminal_root_emits_0000() {
    const auto parsed = GameState::from_fen(
        "7k/6Q1/5K2/8/8/8/8/8 b - - 0 1");
    require(parsed.has_value(), "the checkmate fixture must parse");
    const GameState root = *parsed;
    CompletionGate gate;
    CompletionCandidate missing;
    missing.identity = identity(root);
    const auto result = gate.validate(root, SearchLimits{}, identity(root), missing);
    require(result.disposition == CompletionDisposition::emit && result.terminal,
            "a terminal root must emit a terminal completion");
    require(!result.best_move.has_value(), "terminal completion must represent 0000");
}

void test_completion_once_accepts_only_one_claim() {
    CompletionOnce once;
    require(once.try_claim(), "the first completion claim must succeed");
    require(!once.try_claim(), "a duplicate completion claim must be rejected");
}

void test_request_identity_helper_builds_and_matches() {
    const GameState root = GameState::startpos();
    const SearchRequestIdentity built = SearchRequestIdentity::from(root, 7);
    require(built.generation == 7 && built.root_key == root.position_key() &&
                built.root_fen == root.fen(),
            "from() must capture generation, root key, and root fen");
    require(built.matches(SearchRequestIdentity::from(root, 7)),
            "identical request identities must match");
    require(!built.matches(SearchRequestIdentity::from(root, 8)),
            "a different generation must not match");
    SearchRequestIdentity same = built;
    same.root_key ^= 1ULL;
    require(!built.matches(same), "a different root key must not match");
    same = built;
    same.root_fen = "8/8/8/8/8/8/8/8 w - - 0 1";
    require(!built.matches(same), "a different root fen must not match");
}

void test_common_fallback_orders_moves_lexicographically_including_promotions() {
    const auto parsed = GameState::from_fen("7k/P7/8/8/8/8/8/7K w - - 0 1");
    require(parsed.has_value(), "promotion fallback fixture must parse");
    const GameState root = *parsed;
    CompletionGate gate;

    const auto unconstrained =
        gate.validate(root, SearchLimits{}, identity(root), candidate(root, "e2e4"));
    require(unconstrained.disposition == CompletionDisposition::fallback,
            "an illegal candidate must fall back");
    require(unconstrained.best_move == move("a7a8b"),
            "fallback must pick the lexicographically first UCI move including promotions");

    SearchLimits restricted;
    restricted.search_moves_specified = true;
    restricted.search_moves = {move("a7a8r"), move("a7a8q"), move("a7a8n")};
    const auto filtered =
        gate.validate(root, restricted, identity(root), candidate(root, "e2e4"));
    require(filtered.disposition == CompletionDisposition::fallback,
            "an illegal candidate under searchmoves must fall back");
    require(filtered.best_move == move("a7a8n"),
            "fallback must pick the lexicographically first allowed promotion");
}

void test_ponder_move_validation_and_truncation() {
    const GameState root = GameState::startpos();
    CompletionGate gate;

    // 1. Valid ponder move matching PV[1] fast path.
    CompletionCandidate pv_ponder = candidate(root, "e2e4");
    pv_ponder.pv = {move("e2e4"), move("e7e5")};
    pv_ponder.ponder_move = move("e7e5");
    const auto fast_ok = gate.validate(root, SearchLimits{}, identity(root), pv_ponder);
    require(fast_ok.disposition == CompletionDisposition::emit &&
                fast_ok.reason == "validated" &&
                fast_ok.ponder_legal &&
                fast_ok.ponder_move == move("e7e5") &&
                fast_ok.pv.size() == 2,
            "valid ponder move matching PV[1] must be emitted intact");

    // 2. Valid standalone ponder move not present in PV (fallback probe path).
    CompletionCandidate standalone_ponder = candidate(root, "e2e4");
    standalone_ponder.pv = {move("e2e4")};
    standalone_ponder.ponder_move = move("c7c5");
    const auto probe_ok = gate.validate(root, SearchLimits{}, identity(root), standalone_ponder);
    require(probe_ok.disposition == CompletionDisposition::emit &&
                probe_ok.reason == "validated" &&
                probe_ok.ponder_legal &&
                probe_ok.ponder_move == move("c7c5"),
            "valid standalone ponder move must pass board legality verification");

    // 3. Illegal ponder move on a legal best move drops ponder without replacing best_move.
    CompletionCandidate bad_ponder = candidate(root, "e2e4");
    bad_ponder.pv = {move("e2e4")};
    bad_ponder.ponder_move = move("e2e4");
    const auto truncated = gate.validate(root, SearchLimits{}, identity(root), bad_ponder);
    require(truncated.disposition == CompletionDisposition::emit &&
                truncated.reason == "truncated_pv" &&
                !truncated.ponder_legal &&
                !truncated.ponder_move.has_value() &&
                !truncated.fallback_used &&
                truncated.best_move == move("e2e4") &&
                truncated.pv.size() == 1 && truncated.pv.front() == move("e2e4"),
            "illegal ponder hint must be stripped while preserving the legal searched move");
}

void test_impossible_searchmoves_quarantines_and_stalemate_emits_terminal() {
    const GameState root = GameState::startpos();
    CompletionGate gate;

    SearchLimits impossible;
    impossible.search_moves_specified = true;
    impossible.search_moves = {move("e1e8")};
    const auto quarantined =
        gate.validate(root, impossible, identity(root), candidate(root, "e2e4"));
    require(quarantined.disposition == CompletionDisposition::quarantine &&
                quarantined.reason == "no_common_legal_move" &&
                !quarantined.best_move.has_value() &&
                !quarantined.fallback_used,
            "searchmoves containing no legal move must quarantine cleanly");

    // Expected identity matches candidate, but no longer matches the live root.
    GameState moved = GameState::startpos();
    require(moved.make_move(move("e2e4")), "e2e4 must apply");
    const SearchRequestIdentity old_id = identity(root, 4);
    const auto drifted =
        gate.validate(moved, SearchLimits{}, old_id, candidate(root, "e2e4", 4));
    require(drifted.disposition == CompletionDisposition::suppress_stale &&
                drifted.reason == "identity_mismatch" &&
                !drifted.identity_match,
            "expected identity disagreeing with live root must be suppressed");

    // Stalemate terminal root must also emit terminal 0000.
    const auto stalemate = GameState::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    require(stalemate.has_value(), "stalemate fixture must parse");
    CompletionCandidate empty;
    empty.identity = identity(*stalemate);
    const auto term = gate.validate(*stalemate, SearchLimits{}, identity(*stalemate), empty);
    require(term.disposition == CompletionDisposition::emit && term.terminal &&
                term.reason == "terminal" && !term.best_move.has_value(),
            "stalemate root must emit terminal 0000");
}

void test_completion_once_concurrent_race_allows_exactly_one_winner() {
    for (int round = 0; round < 100; ++round) {
        CompletionOnce once;
        std::atomic_int winners{0};
        std::atomic_bool go{false};
        std::array<std::thread, 8> threads;
        for (std::thread& worker : threads) {
            worker = std::thread([&] {
                while (!go.load(std::memory_order_acquire)) {
                }
                if (once.try_claim()) {
                    winners.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        go.store(true, std::memory_order_release);
        for (std::thread& worker : threads) {
            worker.join();
        }
        require(winners.load(std::memory_order_relaxed) == 1,
                "concurrent CompletionOnce race must yield exactly one winner");
        require(!once.try_claim(), "post-race try_claim must remain false");
    }
}

void test_mismatched_pv_head_or_empty_pv_truncates_to_best_move() {
    const GameState root = GameState::startpos();
    CompletionGate gate;

    // A PV whose first move disagrees with best_move must not pass as validated.
    CompletionCandidate mismatched = candidate(root, "e2e4");
    mismatched.pv = {move("d2d4"), move("d7d5")};
    mismatched.ponder_move = move("e7e5");
    const auto mismatched_res =
        gate.validate(root, SearchLimits{}, identity(root), mismatched);
    require(mismatched_res.disposition == CompletionDisposition::emit &&
                !mismatched_res.pv_legal &&
                mismatched_res.reason == "truncated_pv" &&
                mismatched_res.best_move == move("e2e4") &&
                mismatched_res.pv.size() == 1 &&
                mismatched_res.pv.front() == move("e2e4") &&
                !mismatched_res.ponder_move.has_value() &&
                !mismatched_res.fallback_used,
            "mismatched PV head must fail pv_legal and truncate PV to best_move");

    // An empty PV on a legal searched move must also truncate cleanly to {best_move}.
    CompletionCandidate empty_pv = candidate(root, "e2e4");
    empty_pv.pv.clear();
    const auto empty_res = gate.validate(root, SearchLimits{}, identity(root), empty_pv);
    require(empty_res.disposition == CompletionDisposition::emit &&
                !empty_res.pv_legal &&
                empty_res.reason == "truncated_pv" &&
                empty_res.best_move == move("e2e4") &&
                empty_res.pv.size() == 1 &&
                empty_res.pv.front() == move("e2e4") &&
                !empty_res.fallback_used,
            "empty PV with legal best_move must truncate PV to {best_move}");
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<koi::test::TestCase> tests{
        {"current root move", test_current_root_move_is_emitted},
        {"stale generation", test_stale_generation_is_suppressed},
        {"mismatched root key", test_mismatched_root_key_is_suppressed_even_for_a_legal_looking_move},
        {"empty failed completion fallback", test_empty_candidate_with_matching_identity_falls_back},
        {"illegal d4c3 fallback", test_illegal_d4c3_uses_a_common_legal_fallback},
        {"searchmoves restriction", test_searchmoves_is_a_hard_restriction},
        {"invalid PV fallback", test_invalid_pv_cannot_be_emitted_as_valid_completion},
        {"terminal 0000", test_terminal_root_emits_0000},
        {"completion once", test_completion_once_accepts_only_one_claim},
        {"request identity helper", test_request_identity_helper_builds_and_matches},
        {"fallback promotion lexicographical order",
         test_common_fallback_orders_moves_lexicographically_including_promotions},
        {"ponder move validation and truncation", test_ponder_move_validation_and_truncation},
        {"impossible searchmoves quarantine and stalemate",
         test_impossible_searchmoves_quarantines_and_stalemate_emits_terminal},
        {"completion once concurrent race",
         test_completion_once_concurrent_race_allows_exactly_one_winner},
        {"mismatched PV head and empty PV truncation",
         test_mismatched_pv_head_or_empty_pv_truncates_to_best_move},
    };
    return koi::test::run_tests(tests, argc, argv);
}
