#include <chrono>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "koi/game_state.hpp"
#include "koi/perft.hpp"

#include "koi_test_support.hpp"

namespace {

using koi::test::require;

void test_start_position_perft_counts() {
    koi::GameState state = koi::GameState::startpos();

    require(koi::perft(state, 0) == 1, "start position depth 0 must have 1 node");
    require(koi::perft(state, 1) == 20, "start position depth 1 must have 20 nodes");
    require(koi::perft(state, 2) == 400, "start position depth 2 must have 400 nodes");
    require(koi::perft(state, 3) == 8902, "start position depth 3 must have 8902 nodes");
    require(koi::perft(state, 4) == 197281, "start position depth 4 must have 197281 nodes");
    require(state.native_shadow_consistent(),
            "perft must preserve caller mirror tracking and consistency");
}

void test_kiwipete_perft_counts() {
    constexpr std::string_view kKiwipete =
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
    const auto parsed = koi::GameState::from_fen(kKiwipete);
    require(parsed.has_value(), "Kiwipete fixture must be a legal position");
    koi::GameState state = *parsed;

    require(koi::perft(state, 1) == 48, "Kiwipete depth 1 must have 48 nodes");
    require(koi::perft(state, 2) == 2039, "Kiwipete depth 2 must have 2039 nodes");
    require(koi::perft(state, 3) == 97862, "Kiwipete depth 3 must have 97862 nodes");
    require(koi::perft(state, 4) == 4085603, "Kiwipete depth 4 must have 4085603 nodes");
}

void test_endgame_perft_counts_cover_pins_and_en_passant_legality() {
    constexpr std::string_view kPositionThree =
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1";
    const auto parsed = koi::GameState::from_fen(kPositionThree);
    require(parsed.has_value(), "position three fixture must be a legal position");
    koi::GameState state = *parsed;

    require(koi::perft(state, 1) == 14, "position three depth 1 must have 14 nodes");
    require(koi::perft(state, 2) == 191, "position three depth 2 must have 191 nodes");
    require(koi::perft(state, 3) == 2812, "position three depth 3 must have 2812 nodes");
    require(koi::perft(state, 4) == 43238, "position three depth 4 must have 43238 nodes");
}

void test_promotion_and_castling_perft_fixtures() {
    // CPW position 4: promotion / check-evasion rich.
    const auto promotion = koi::GameState::from_fen(
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1");
    require(promotion.has_value(), "the promotion perft fixture must parse");
    koi::GameState promotion_state = *promotion;
    require(koi::perft(promotion_state, 1) == 6,
            "promotion fixture depth 1 must have 6 nodes");
    require(koi::perft(promotion_state, 2) == 264,
            "promotion fixture depth 2 must have 264 nodes");
    require(koi::perft(promotion_state, 3) == 9467,
            "promotion fixture depth 3 must have 9467 nodes");
    require(koi::perft(promotion_state, 4) == 422333,
            "promotion fixture depth 4 must have 422333 nodes");

    // CPW position 5: castling rights, en passant, and tactical legality.
    const auto castling = koi::GameState::from_fen(
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8");
    require(castling.has_value(), "the castling perft fixture must parse");
    koi::GameState castling_state = *castling;
    require(koi::perft(castling_state, 1) == 44,
            "castling fixture depth 1 must have 44 nodes");
    require(koi::perft(castling_state, 2) == 1486,
            "castling fixture depth 2 must have 1486 nodes");
    require(koi::perft(castling_state, 3) == 62379,
            "castling fixture depth 3 must have 62379 nodes");
    require(koi::perft(castling_state, 4) == 2103487,
            "castling fixture depth 4 must have 2103487 nodes");
}

void test_interruptible_perft_matches_standard_count_and_restores_position() {
    koi::GameState state = koi::GameState::startpos();
    const std::string root_fen = state.fen();

    const koi::PerftResult result = koi::perft_interruptible(state, 3, {});

    require(!result.cancelled && result.nodes == 8902,
            "completed interruptible perft must match the native legal-move count");
    require(state.fen() == root_fen,
            "completed interruptible perft must restore the root position");
    require(state.native_shadow_consistent(),
            "interruptible perft must preserve caller mirror tracking and consistency");
}

void test_interruptible_perft_stops_before_generating_moves() {
    koi::GameState state = koi::GameState::startpos();
    const std::string root_fen = state.fen();
    std::stop_source stop_source;
    stop_source.request_stop();

    const koi::PerftResult result =
        koi::perft_interruptible(state, 10, stop_source.get_token());

    require(result.cancelled && result.nodes == 0,
            "a pre-requested stop must abort perft without counting nodes");
    require(state.fen() == root_fen,
            "cancelling interruptible perft must preserve the root position");
}

void test_position_six_terminal_and_divide_invariants() {
    // CPW position 6 (symmetrical middlegame).
    const auto pos6 = koi::GameState::from_fen(
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10");
    require(pos6.has_value(), "CPW position 6 must parse");
    koi::GameState pos6_state = *pos6;
    require(koi::perft(pos6_state, 1) == 46, "position 6 depth 1 must have 46 nodes");
    require(koi::perft(pos6_state, 2) == 2079, "position 6 depth 2 must have 2079 nodes");
    require(koi::perft(pos6_state, 3) == 89890, "position 6 depth 3 must have 89890 nodes");

    // Perft divide sum must equal total perft at depth 3 on Kiwipete and Position 3.
    for (const std::string_view fen : {
             "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
             "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
         }) {
        koi::GameState root = koi::test::require_value(koi::GameState::from_fen(fen), "divide fixture");
        const std::uint64_t total = koi::perft(root, 3);
        std::uint64_t sum = 0;
        for (const koi::Move& move : root.legal_moves()) {
            koi::GameState child = root;
            require(child.make_move(move), "divide child move must apply");
            sum += koi::perft(child, 2);
        }
        require(sum == total, "sum of depth-2 child perfts must equal depth-3 root perft");
    }

    // Terminal positions (checkmate and stalemate): depth 0 = 1, depth >= 1 = 0.
    for (const std::string_view terminal_fen : {
             "7k/6Q1/5K2/8/8/8/8/8 b - - 0 1",
             "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
         }) {
        koi::GameState term =
            koi::test::require_value(koi::GameState::from_fen(terminal_fen), "terminal fixture");
        require(koi::perft(term, 0) == 1, "terminal depth 0 must have 1 node");
        require(koi::perft(term, 1) == 0, "terminal depth 1 must have 0 nodes");
        require(koi::perft(term, 2) == 0, "terminal depth 2 must have 0 nodes");
        const koi::PerftResult res0 = koi::perft_interruptible(term, 0, {});
        require(!res0.cancelled && res0.nodes == 1, "interruptible terminal depth 0 must be 1");
    }
}

void test_interruptible_perft_cancels_asynchronously_mid_traversal() {
    koi::GameState state = koi::GameState::startpos();
    const std::string root_fen = state.fen();
    std::stop_source stop_source;
    koi::PerftResult result;

    std::thread worker([&] {
        result = koi::perft_interruptible(state, 6, stop_source.get_token());
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    stop_source.request_stop();
    worker.join();

    require(result.cancelled, "mid-traversal stop request must cancel depth-6 perft");
    require(result.nodes < 119060324ULL, "cancelled depth-6 perft must stop before full count");
    require(state.fen() == root_fen && state.native_shadow_consistent(),
            "mid-traversal cancellation must unwind cleanly and restore mirror consistency");
}

void test_negative_depth_and_horizontal_en_passant_pin_legality() {
    koi::GameState start = koi::GameState::startpos();
    require(koi::perft(start, -1) == 1 && koi::perft(start, -5) == 1,
            "negative perft depth must return 1 node safely");
    const koi::PerftResult neg = koi::perft_interruptible(start, -2, {});
    require(!neg.cancelled && neg.nodes == 1,
            "negative interruptible perft depth must return 1 node without cancellation");

    // Horizontal en-passant pin: e5xd6 would expose White's king on a5 to Black's rook on h5.
    koi::GameState pinned_ep = koi::test::require_value(
        koi::GameState::from_fen("8/8/8/K2pP2r/8/8/8/7k w - d6 0 1"),
        "horizontal en-passant pin fixture must parse");
    const auto ep_move = koi::Move::parse_uci("e5d6");
    require(ep_move.has_value() && !pinned_ep.is_legal(*ep_move),
            "horizontally pinned en-passant capture must be illegal");
    const std::size_t legal_count = pinned_ep.legal_moves().size();
    require(koi::perft(pinned_ep, 1) == legal_count,
            "depth-1 perft must match legal move count when en-passant is horizontally pinned");
    require(pinned_ep.native_shadow_consistent(),
            "en-passant pin position must remain native/shadow consistent");
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<koi::test::TestCase> tests{
        {"start-position perft", test_start_position_perft_counts},
        {"Kiwipete perft", test_kiwipete_perft_counts},
        {"endgame pin perft", test_endgame_perft_counts_cover_pins_and_en_passant_legality},
        {"promotion and castling perft", test_promotion_and_castling_perft_fixtures},
        {"interruptible perft count and restore", test_interruptible_perft_matches_standard_count_and_restores_position},
        {"interruptible perft stop", test_interruptible_perft_stops_before_generating_moves},
        {"position 6, terminal, and divide invariants", test_position_six_terminal_and_divide_invariants},
        {"interruptible perft async mid-traversal cancel",
         test_interruptible_perft_cancels_asynchronously_mid_traversal},
        {"negative depth and horizontal en-passant pin legality",
         test_negative_depth_and_horizontal_en_passant_pin_legality},
    };

    return koi::test::run_tests(tests, argc, argv);
}
