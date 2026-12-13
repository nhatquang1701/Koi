#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "koi/game_state.hpp"
#include "koi/opening_book.hpp"

#include "koi_test_support.hpp"
#include "polyglot_book_support.hpp"

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#include <share.h>
#include <sys/stat.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifdef CHESS_HPP
#error "Public Koi opening-book headers must not include chess.hpp"
#endif

namespace {

using koi::GameState;
using koi::Move;
using koi::OpeningBook;
using koi::test::book::BookRecord;
using koi::test::book::polyglot_move;
using koi::test::book::write_book;
using koi::test::require;

Move require_move(std::string_view uci) {
    return koi::test::require_value(Move::parse_uci(uci), "test move must parse");
}

GameState require_state(std::string_view fen) {
    return koi::test::require_value(GameState::from_fen(fen),
                                    "test FEN must construct a game state");
}

void test_polyglot_keys_match_reference_positions() {
    GameState start = GameState::startpos();
    require(start.polyglot_key() == 0x463b96181691fc9cULL,
            "the starting position must have the published Polyglot key");
    require(start.fullmove_number() == 1, "the initial fullmove number must be one");

    require(start.make_move(require_move("e2e4")), "e2e4 must be legal in the initial position");
    require(start.polyglot_key() == 0x823c9b50fd114196ULL,
            "the post-e4 position must have the reference Polyglot key");
    require(start.fullmove_number() == 1, "a white move must not advance the fullmove number");

    require(start.make_move(require_move("d7d5")), "d7d5 must be legal");
    require(start.polyglot_key() == 0x0756b94461c50fb0ULL,
            "post e2e4 d7d5 must match the published Polyglot vector");
    require(start.make_move(require_move("e4e5")), "e4e5 must be legal");
    require(start.polyglot_key() == 0x662fafb965db29d4ULL,
            "post e2e4 d7d5 e4e5 must match the published Polyglot vector");
    require(start.make_move(require_move("f7f5")), "f7f5 must be legal");
    require(start.polyglot_key() == 0x22a48b5a8e47ff78ULL,
            "post e2e4 d7d5 e4e5 f7f5 (capturable EP) must match the published Polyglot vector");
    require(start.make_move(require_move("e1e2")), "e1e2 must be legal");
    require(start.polyglot_key() == 0x652a607ca3f242c1ULL,
            "losing white castling rights must match the published Polyglot vector");

    const GameState castling = require_state("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
    require(castling.polyglot_key() == 0xfda239cc692a6053ULL,
            "castling rights must contribute the reference Polyglot values");

    const GameState en_passant = require_state(
        "rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 2");
    const GameState no_en_passant = require_state(
        "rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq - 0 2");
    require(en_passant.polyglot_key() == 0x849991dfa8617835ULL,
            "a capturable en-passant file must contribute to the Polyglot key");
    require(no_en_passant.polyglot_key() == 0x4ba8d401a2bc3abcULL,
            "an absent en-passant square must not contribute to the Polyglot key");
}

void test_book_decodes_castling_en_passant_and_promotions() {
    koi::test::TempDirectory files;
    const auto book_path = files.path() / "special.bin";
    const GameState castling = require_state("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
    const GameState en_passant = require_state(
        "rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 2");
    const GameState promotion = require_state("4k3/P7/8/8/8/8/8/4K3 w - - 0 1");
    require(promotion.polyglot_key() == 0xe7783b5a70da7685ULL,
            "promotion fixture must retain its reference Polyglot key");

    write_book(book_path, {
        {castling.polyglot_key(), polyglot_move("e1", "h1"), 1, 7},
        {en_passant.polyglot_key(), polyglot_move("d5", "e6"), 1, 8},
        {promotion.polyglot_key(), polyglot_move("a7", "a8", 4), 1, 9},
    });

    OpeningBook book(files.path());
    book.set_file(book_path);
    const auto castle_choice = book.choose(castling, 0, true, 16, 1);
    const auto ep_choice = book.choose(en_passant, 0, true, 16, 1);
    const auto promotion_choice = book.choose(promotion, 0, true, 16, 1);
    require(castle_choice && castle_choice->move == require_move("e1g1") && castle_choice->learn == 7,
            "Polyglot king-to-rook castling must decode to Koi king-destination castling");
    require(ep_choice && ep_choice->move == require_move("d5e6") && ep_choice->learn == 8,
            "Polyglot en-passant moves must decode to legal Koi moves");
    require(promotion_choice && promotion_choice->move == require_move("a7a8q") &&
                promotion_choice->learn == 9,
            "Polyglot promotions must decode to legal Koi promotion moves");
}

void test_book_filters_illegal_and_zero_weight_entries_and_is_seeded() {
    koi::test::TempDirectory files;
    const auto book_path = files.path() / "weighted.bin";
    const GameState state = GameState::startpos();
    write_book(book_path, {
        {state.polyglot_key(), polyglot_move("e2", "e5"), 1000, 1},
        {state.polyglot_key(), polyglot_move("g1", "f3"), 0, 2},
        {state.polyglot_key(), polyglot_move("e2", "e4"), 1, 3},
        {state.polyglot_key(), polyglot_move("d2", "d4"), 100, 4},
    });

    OpeningBook book(files.path());
    book.set_file(book_path);
    const auto first = book.choose(state, 0, true, 16, 42, true);
    const auto second = book.choose(state, 0, true, 16, 42, true);
    require(first && second && first->move == second->move,
            "a nonzero seed must select the same weighted legal book move repeatedly");
    require(first->move == require_move("e2e4") || first->move == require_move("d2d4"),
            "book selection must reject illegal and zero-weight records");
    require(state.is_legal(first->move), "a selected book move must be legal in the queried GameState");

    std::size_t e4_count = 0;
    std::size_t d4_count = 0;
    for (std::uint64_t seed = 1; seed <= 128; ++seed) {
        const auto choice = book.choose(state, 0, true, 16, seed, true);
        require(choice.has_value(), "positive-weight legal entries must be selectable");
        if (choice->move == require_move("e2e4")) {
            ++e4_count;
        } else if (choice->move == require_move("d2d4")) {
            ++d4_count;
        } else {
            require(false, "weighted selection must never return a filtered book entry");
        }
    }
    require(d4_count > e4_count, "higher weights must win more seeded selections than lower weights");

    const auto zero_seed_first = book.choose(state, 0, true, 16, 0, true);
    const auto zero_seed_second = book.choose(state, 0, true, 16, 0, true);
    require(zero_seed_first && zero_seed_second && zero_seed_first->move == zero_seed_second->move,
            "RandomSeed 0 must select the same weighted book move for the same position");

    OpeningBook fresh_book(files.path());
    fresh_book.set_file(book_path);
    const auto zero_seed_fresh = fresh_book.choose(state, 0, true, 16, 0, true);
    require(zero_seed_first && zero_seed_fresh && zero_seed_first->move == zero_seed_fresh->move,
            "RandomSeed 0 must be reproducible across book instances");
}

void test_book_defaults_to_highest_weight_and_coordinate_tie_breaking() {
    koi::test::TempDirectory files;
    const GameState state = GameState::startpos();
    const auto weighted = files.path() / "deterministic.bin";
    write_book(weighted, {
        {state.polyglot_key(), polyglot_move("e2", "e4"), 1, 0},
        {state.polyglot_key(), polyglot_move("d2", "d4"), 100, 0},
    });

    OpeningBook book(files.path());
    book.set_file(weighted);
    for (const std::uint64_t seed : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{42}}) {
        const auto choice = book.choose(state, 0, true, 16, seed, false);
        require(choice && choice->move == require_move("d2d4"),
                "default book mode must choose the highest-weight legal move");
    }

    const auto tied = files.path() / "tied.bin";
    write_book(tied, {
        {state.polyglot_key(), polyglot_move("e2", "e4"), 100, 0},
        {state.polyglot_key(), polyglot_move("d2", "d4"), 100, 0},
    });
    book.set_file(tied);
    for (const std::uint64_t seed : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{42}}) {
        const auto choice = book.choose(state, 0, true, 16, seed, false);
        require(choice && choice->move == require_move("d2d4"),
                "equal book weights must use deterministic coordinate ordering");
    }
}

void test_book_falls_back_for_unavailable_or_unusable_inputs() {
    koi::test::TempDirectory files;
    const GameState state = GameState::startpos();
    OpeningBook book(files.path());
    book.set_file("missing.bin");
    require(!book.choose(state, 0, true, 16, 1), "a missing book must silently fall back");

    const auto malformed = files.path() / "malformed.bin";
    {
        std::ofstream stream(malformed, std::ios::binary);
        stream.put('x');
    }
    book.set_file(malformed);
    require(!book.choose(state, 0, true, 16, 1), "a non-record-aligned book must fall back");

    const auto legal = files.path() / "legal.bin";
    write_book(legal, {{state.polyglot_key(), polyglot_move("e2", "e4"), 1, 0}});
    book.set_file(legal);
    require(!book.choose(state, 0, false, 16, 1), "a disabled book must not be queried");
    require(!book.choose(state, 16, true, 16, 1), "maximum book depth must be exclusive");
    require(book.choose(state, 16, true, 0, 1).has_value(), "zero maximum depth must be unlimited");

    const auto only_illegal = files.path() / "only-illegal.bin";
    write_book(only_illegal, {{state.polyglot_key(), polyglot_move("e2", "e5"), 1, 0}});
    book.set_file(only_illegal);
    require(!book.choose(state, 0, true, 16, 1), "a book with no usable moves must fall back");
}

void test_book_rejects_oversized_record_aligned_input_without_throwing() {
    koi::test::TempDirectory files;
    const GameState state = GameState::startpos();
    const auto oversized = files.path() / "oversized.bin";
    write_book(oversized, {{state.polyglot_key(), polyglot_move("e2", "e4"), 1, 0}});

    constexpr std::uintmax_t oversized_size = 16U * 1024U * 1024U + 16U;
    std::error_code error;
    std::filesystem::resize_file(oversized, oversized_size, error);
    require(!error, "the oversized test book must be resizable");

    OpeningBook book(files.path());
    book.set_file(oversized);
    bool threw = false;
    std::optional<koi::BookChoice> choice;
    try {
        choice = book.choose(state, 0, true, 16, 1);
    } catch (...) {
        threw = true;
    }
    require(!threw, "an oversized book must fall back without throwing");
    require(!choice.has_value(), "an oversized book must be rejected before selection");
}

void test_book_safety_rejects_an_immediate_hanging_piece() {
    koi::test::TempDirectory files;
    const GameState state = require_state("k3r3/8/8/8/4Q3/8/8/K7 w - - 0 1");
    const auto book_path = files.path() / "unsafe.bin";
    write_book(book_path, {
        {state.polyglot_key(), polyglot_move("e4", "e3"), 100, 0},
        {state.polyglot_key(), polyglot_move("e4", "d4"), 1, 0},
    });

    OpeningBook book(files.path());
    book.set_file(book_path);
    const auto unsafe = book.choose(state, 0, true, 16, 1, false, true, 2);
    require(!unsafe.has_value(),
            "book safety must fall back when the highest-weight move immediately hangs a queen");

    const auto allowed = book.choose(state, 0, true, 16, 1, false, false, 2);
    require(allowed && allowed->move == require_move("e4e3"),
            "disabling book safety must preserve the highest-weight legal book move");
}

void test_book_safety_stand_pat_and_mate_in_one_detection() {
    koi::test::TempDirectory files;
    // White's Kg1-h1 allows only Black's harmless pawn capture cxd3 (-100 cp),
    // after which White's sole tactical move is the losing queen sacrifice Qxf7.
    // With quiescence stand-pat, BookSafety must accept the quiet move instead
    // of forcing White to play Qxf7 Rxf7.
    const GameState quiet_ok = require_state("5r2/1Q3p1k/6p1/8/2p5/3P4/8/6K1 w - - 0 1");
    // White's a2-a3 leaves f2/g2/h2 intact and hangs back-rank mate-in-1
    // (Re2-e1#) without losing material on the mating ply; BookSafety must
    // reject it at both depth 1 and depth 2.
    const GameState mate_blunder = require_state("6k1/5ppp/8/8/8/8/P3rPPP/6K1 w - - 0 1");
    const auto book_path = files.path() / "safety_edge.bin";
    write_book(book_path, {
        {quiet_ok.polyglot_key(), polyglot_move("g1", "h1"), 100, 0},
        {mate_blunder.polyglot_key(), polyglot_move("a2", "a3"), 100, 0},
    });

    OpeningBook book(files.path());
    book.set_file(book_path);
    const auto safe_choice = book.choose(quiet_ok, 0, true, 16, 1, false, true, 3);
    require(safe_choice && safe_choice->move == require_move("g1h1"),
            "book safety must allow standing pat instead of forcing a losing tactical reply");

    const auto mate_choice_d1 = book.choose(mate_blunder, 0, true, 16, 1, false, true, 1);
    const auto mate_choice_d2 = book.choose(mate_blunder, 0, true, 16, 1, false, true, 2);
    require(!mate_choice_d1.has_value() && !mate_choice_d2.has_value(),
            "book safety must reject a move that allows an immediate checkmate");
}

#if defined(_WIN32)
void test_transient_open_failure_is_not_cached() {
    koi::test::TempDirectory files;
    const std::filesystem::path book_path = files.path() / "locked.bin";
    const GameState start = GameState::startpos();
    write_book(book_path, {{start.polyglot_key(), polyglot_move("e2", "e4"), 1, 0}});

    OpeningBook book(files.path());
    book.set_file(book_path);
    int handle = -1;
    const errno_t locked = _sopen_s(&handle, book_path.string().c_str(), _O_RDONLY,
                                    _SH_DENYRW, _S_IREAD);
    require(locked == 0 && handle != -1, "the book lock fixture must open");
    require(!book.choose(start, 0, true, 16, 1).has_value(),
            "a locked book must fail closed without caching the failure");
    _close(handle);

    const auto retried = book.choose(start, 0, true, 16, 1);
    require(retried && retried->move == require_move("e2e4"),
            "after the lock is released the next probe must retry the load");
}
#else
void test_transient_open_failure_is_not_cached() {
    if (::geteuid() == 0) {
        return; // root bypasses chmod 0000 read permissions
    }
    koi::test::TempDirectory files;
    const std::filesystem::path book_path = files.path() / "unreadable.bin";
    const GameState start = GameState::startpos();
    write_book(book_path, {{start.polyglot_key(), polyglot_move("e2", "e4"), 1, 0}});

    OpeningBook book(files.path());
    book.set_file(book_path);
    require(::chmod(book_path.c_str(), 0) == 0, "chmod 0000 must succeed on test fixture");
    const auto failed = book.choose(start, 0, true, 16, 1);
    require(::chmod(book_path.c_str(), 0644) == 0, "chmod 0644 must restore fixture permissions");
    require(!failed.has_value(),
            "an unreadable book must fail closed without caching the failure");

    const auto retried = book.choose(start, 0, true, 16, 1);
    require(retried && retried->move == require_move("e2e4"),
            "after permissions are restored the next probe must retry the load");
}
#endif

void test_same_timestamp_size_change_invalidates_book_cache() {
    koi::test::TempDirectory files;
    const std::filesystem::path book_path = files.path() / "swap.bin";
    const GameState start = GameState::startpos();
    write_book(book_path, {
        {start.polyglot_key(), polyglot_move("e2", "e4"), 10, 0},
        {start.polyglot_key(), polyglot_move("d2", "d4"), 5, 0},
    });
    const auto pinned_time = std::filesystem::last_write_time(book_path);

    OpeningBook book(files.path());
    book.set_file(book_path);
    const auto first = book.choose(start, 0, true, 16, 1);
    require(first && first->move == require_move("e2e4"),
            "initial book load must return highest-weight entry");

    write_book(book_path, {
        {start.polyglot_key(), polyglot_move("c2", "c4"), 20, 0},
    });
    std::filesystem::last_write_time(book_path, pinned_time);

    const auto swapped = book.choose(start, 0, true, 16, 1);
    require(swapped && swapped->move == require_move("c2c4"),
            "book file size change at the same timestamp must invalidate the cached book");

    {
        std::ofstream corrupt(book_path, std::ios::binary | std::ios::trunc);
        corrupt << "corrupt";
    }
    std::filesystem::last_write_time(book_path, pinned_time);
    require(!book.choose(start, 0, true, 16, 1).has_value(),
            "corrupted same-timestamp size replacement must fail closed");
}

void test_probe_all_returns_weight_sorted_legal_entries() {
    const koi::test::TempDirectory files;
    const std::filesystem::path book_path = files.path() / "probe_all.bin";
    const GameState start = GameState::startpos();
    write_book(book_path, {
        {start.polyglot_key(), polyglot_move("d2", "d4"), 40, 0},
        {start.polyglot_key(), polyglot_move("e2", "e4"), 60, 0},
        {start.polyglot_key(), polyglot_move("c2", "c4"), 60, 0},
        {start.polyglot_key(), polyglot_move("e1", "e4"), 999, 0},
        {start.polyglot_key(), polyglot_move("g1", "f3"), 0, 0},
    });

    OpeningBook book(files.path());
    book.set_file(book_path);
    const std::vector<koi::BookChoice> entries = book.probe_all(start);
    require(entries.size() == 3, "probe_all must filter illegal and zero-weight entries");
    require(entries[0].move == require_move("c2c4") && entries[0].weight == 60,
            "probe_all must tie-break equal weights deterministically before sorting lower weights");
    require(entries[1].move == require_move("e2e4") && entries[1].weight == 60,
            "probe_all must preserve all tied top-weight entries");
    require(entries[2].move == require_move("d2d4") && entries[2].weight == 40,
            "probe_all must place lower weights after higher weights");

    const auto missing = GameState::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    require(missing.has_value() && book.probe_all(*missing).empty(),
            "probe_all must return empty for positions absent from the book");
}

void test_discover_opening_book_priority_and_validation() {
    require(!koi::discover_opening_book({}).has_value(),
            "discover_opening_book must return nullopt for an empty directory");

    const koi::test::TempDirectory files;
    require(!koi::discover_opening_book(files.path()).has_value(),
            "discover_opening_book must return nullopt when no book exists");

    const std::filesystem::path primary = files.path() / "book.bin";
    {
        std::ofstream corrupt(primary, std::ios::binary | std::ios::trunc);
        corrupt << "corrupt";
    }
    require(!koi::discover_opening_book(files.path()).has_value(),
            "discover_opening_book must ignore corrupt unaligned books");

    const GameState start = GameState::startpos();
    std::filesystem::create_directories(files.path() / "book");
    const std::filesystem::path bundled = files.path() / "book" / "koi.bin";
    write_book(bundled, {{start.polyglot_key(), polyglot_move("e2", "e4"), 50, 0}});
    require(koi::discover_opening_book(files.path()) == bundled,
            "discover_opening_book must find book/koi.bin when no higher-priority book exists");

    const std::filesystem::path packaged = files.path() / "book" / "book.bin";
    write_book(packaged, {{start.polyglot_key(), polyglot_move("d2", "d4"), 50, 0}});
    require(koi::discover_opening_book(files.path()) == packaged,
            "discover_opening_book must prefer book/book.bin over book/koi.bin");

    write_book(primary, {{start.polyglot_key(), polyglot_move("c2", "c4"), 50, 0}});
    require(koi::discover_opening_book(files.path()) == primary,
            "discover_opening_book must prefer book.bin over book/book.bin");
}

void test_contains_move_is_usable_file_and_clear_cache() {
    const koi::test::TempDirectory files;
    const GameState start = GameState::startpos();

    // is_usable_file boundary checks: missing, directory, 0-byte, unaligned, valid, oversized.
    require(!OpeningBook::is_usable_file(files.path() / "absent.bin"),
            "missing file must not be reported as usable");
    require(!OpeningBook::is_usable_file(files.path()),
            "directory must not be reported as usable");
    const std::filesystem::path empty_file = files.path() / "empty.bin";
    {
        std::ofstream out(empty_file, std::ios::binary | std::ios::trunc);
    }
    require(!OpeningBook::is_usable_file(empty_file),
            "zero-byte book must not be reported as usable");
    const std::filesystem::path unaligned = files.path() / "unaligned.bin";
    {
        std::ofstream out(unaligned, std::ios::binary | std::ios::trunc);
        out << "123456789012345"; // 15 bytes
    }
    require(!OpeningBook::is_usable_file(unaligned),
            "unaligned 15-byte book must not be reported as usable");
    const std::filesystem::path book_path = files.path() / "contains.bin";
    write_book(book_path, {
        {start.polyglot_key(), polyglot_move("e2", "e4"), 50, 0},
        {start.polyglot_key(), polyglot_move("g1", "f3"), 0, 0},
        {start.polyglot_key(), polyglot_move("e2", "e5"), 100, 0},
    });
    require(OpeningBook::is_usable_file(book_path),
            "valid 16-byte-aligned Polyglot book must be reported as usable");

    OpeningBook book(files.path());
    book.set_file(book_path);
    require(book.contains_move(start, require_move("e2e4"), 0, true, 16, false, 2),
            "contains_move must find a legal positive-weight book move");
    require(!book.contains_move(start, require_move("d2d4"), 0, true, 16, false, 2),
            "contains_move must reject legal moves absent from the book");
    require(!book.contains_move(start, require_move("g1f3"), 0, true, 16, false, 2),
            "contains_move must ignore zero-weight entries");
    require(!book.contains_move(start, require_move("e2e5"), 0, true, 16, false, 2),
            "contains_move must ignore illegal entries");
    require(!book.contains_move(start, Move::no_move(), 0, true, 16, false, 2),
            "contains_move must reject Move::no_move()");
    require(!book.contains_move(start, require_move("e2e4"), 0, false, 16, false, 2),
            "contains_move must return false when book probing is disabled");
    require(!book.contains_move(start, require_move("e2e4"), 16, true, 16, false, 2),
            "contains_move must enforce exclusive maximum_depth");
    require(book.contains_move(start, require_move("e2e4"), 40, true, 0, false, 2),
            "contains_move must treat maximum_depth=0 as unlimited");

    // Safety gating inside contains_move.
    const GameState hanging_queen = require_state("k3r3/8/8/8/4Q3/8/8/K7 w - - 0 1");
    const std::filesystem::path safety_path = files.path() / "contains_safety.bin";
    write_book(safety_path, {
        {hanging_queen.polyglot_key(), polyglot_move("e4", "e3"), 100, 0},
    });
    book.set_file(safety_path);
    require(!book.contains_move(hanging_queen, require_move("e4e3"), 0, true, 16, true, 2),
            "contains_move must reject a hanging-queen book move when safety is enabled");
    require(book.contains_move(hanging_queen, require_move("e4e3"), 0, true, 16, false, 2),
            "contains_move must accept the same book move when safety is disabled");

    // clear_cache drops cached state so a subsequent probe reloads from disk.
    book.set_file(book_path);
    require(book.contains_move(start, require_move("e2e4"), 0, true, 16, false, 2),
            "book must load before clear_cache");
    const auto pinned_time = std::filesystem::last_write_time(book_path);
    write_book(book_path, {
        {start.polyglot_key(), polyglot_move("d2", "d4"), 50, 0},
        {start.polyglot_key(), polyglot_move("c2", "c4"), 50, 0},
        {start.polyglot_key(), polyglot_move("b1", "c3"), 50, 0},
    });
    std::filesystem::last_write_time(book_path, pinned_time);
    book.clear_cache();
    require(!book.contains_move(start, require_move("e2e4"), 0, true, 16, false, 2) &&
                book.contains_move(start, require_move("d2d4"), 0, true, 16, false, 2),
            "clear_cache must drop cached entries even when size and timestamp match");
}

void test_book_invalid_promotion_codes_all_promotions_and_terminal_safety() {
    const koi::test::TempDirectory files;
    const GameState promo = require_state("4k3/P7/8/8/8/8/8/4K3 w - - 0 1");
    const std::filesystem::path promo_book = files.path() / "promos.bin";
    write_book(promo_book, {
        // Promotion codes 5..7 are invalid in Polyglot and must be ignored.
        {promo.polyglot_key(), polyglot_move("a7", "a8", 5), 500, 0},
        {promo.polyglot_key(), polyglot_move("a7", "a8", 6), 500, 0},
        {promo.polyglot_key(), polyglot_move("a7", "a8", 7), 500, 0},
        {promo.polyglot_key(), polyglot_move("a7", "a8", 3), 10, 0}, // rook
        {promo.polyglot_key(), polyglot_move("a7", "a8", 4), 10, 0}, // queen
        {promo.polyglot_key(), polyglot_move("a7", "a8", 1), 10, 0}, // knight
        {promo.polyglot_key(), polyglot_move("a7", "a8", 2), 10, 0}, // bishop
    });

    OpeningBook book(files.path());
    book.set_file(promo_book);
    const std::vector<koi::BookChoice> entries = book.probe_all(promo);
    require(entries.size() == 4,
            "invalid Polyglot promotion codes 5..7 must be rejected while all 4 legal promotions decode");
    require(entries[0].move == require_move("a7a8b") &&
                entries[1].move == require_move("a7a8n") &&
                entries[2].move == require_move("a7a8q") &&
                entries[3].move == require_move("a7a8r"),
            "equal-weight promotions must tie-break deterministically (bishop, knight, queen, rook)");

    // A book move that delivers immediate checkmate must pass book safety even
    // if the mating piece sits on a defended square.
    const GameState mate_in_one = require_state("6k1/5ppp/8/8/8/8/8/3R2K1 w - - 0 1");
    const std::filesystem::path mate_book = files.path() / "mate_safe.bin";
    write_book(mate_book, {
        {mate_in_one.polyglot_key(), polyglot_move("d1", "d8"), 100, 0},
    });
    book.set_file(mate_book);
    const auto mate_choice = book.choose(mate_in_one, 0, true, 16, 1, false, true, 3);
    require(mate_choice && mate_choice->move == require_move("d1d8"),
            "book safety must allow terminal checkmate-delivering book moves");
}

void test_all_castling_decodings_and_concurrent_book_access() {
    const koi::test::TempDirectory files;
    const GameState white_castle = require_state("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
    const GameState black_castle = require_state("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1");
    const std::filesystem::path book_a = files.path() / "castle_a.bin";
    const std::filesystem::path book_b = files.path() / "castle_b.bin";

    write_book(book_a, {
        {white_castle.polyglot_key(), polyglot_move("e1", "h1"), 100, 1},
        {white_castle.polyglot_key(), polyglot_move("e1", "a1"), 50, 2},
        {black_castle.polyglot_key(), polyglot_move("e8", "h8"), 100, 3},
        {black_castle.polyglot_key(), polyglot_move("e8", "a8"), 50, 4},
    });
    write_book(book_b, {
        {white_castle.polyglot_key(), polyglot_move("e1", "a1"), 100, 5},
        {black_castle.polyglot_key(), polyglot_move("e8", "a8"), 100, 6},
    });

    OpeningBook book(files.path());
    book.set_file(book_a);
    const std::vector<koi::BookChoice> white_entries = book.probe_all(white_castle);
    const std::vector<koi::BookChoice> black_entries = book.probe_all(black_castle);
    require(white_entries.size() == 2 &&
                white_entries[0].move == require_move("e1g1") &&
                white_entries[1].move == require_move("e1c1"),
            "Polyglot must decode both White kingside (e1h1->e1g1) and queenside (e1a1->e1c1) castling");
    require(black_entries.size() == 2 &&
                black_entries[0].move == require_move("e8g8") &&
                black_entries[1].move == require_move("e8c8"),
            "Polyglot must decode both Black kingside (e8h8->e8g8) and queenside (e8a8->e8c8) castling");

    // Multi-threaded concurrent choose / probe_all / contains_move / set_file / clear_cache stress.
    std::atomic<bool> failed{false};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t]() {
            for (int iter = 0; iter < 80 && !failed.load(std::memory_order_relaxed); ++iter) {
                if (t == 0 && (iter % 4) == 0) {
                    book.set_file((iter % 8) == 0 ? book_a : book_b);
                    if ((iter % 16) == 0) {
                        book.clear_cache();
                    }
                    continue;
                }
                const GameState& pos = (iter % 2) == 0 ? white_castle : black_castle;
                const auto picked = book.choose(pos, 0, true, 16, static_cast<std::uint64_t>(iter + t),
                                                (iter % 3) == 0, false, 0);
                if (!picked.has_value() || !pos.is_legal(picked->move)) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                const std::vector<koi::BookChoice> all = book.probe_all(pos);
                if (all.empty()) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                const Move expected_qside =
                    (iter % 2) == 0 ? require_move("e1c1") : require_move("e8c8");
                if (!book.contains_move(pos, expected_qside, 0, true, 16, false, 0)) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        });
    }
    for (std::thread& th : threads) {
        th.join();
    }
    require(!failed.load(std::memory_order_relaxed),
            "concurrent OpeningBook choose, probe_all, contains_move, set_file, and clear_cache must be race-free");
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<koi::test::TestCase> tests{
        {"reference Polyglot keys", test_polyglot_keys_match_reference_positions},
        {"special Polyglot moves", test_book_decodes_castling_en_passant_and_promotions},
        {"weighted legal selection", test_book_filters_illegal_and_zero_weight_entries_and_is_seeded},
        {"deterministic highest-weight selection", test_book_defaults_to_highest_weight_and_coordinate_tie_breaking},
        {"book fallback behavior", test_book_falls_back_for_unavailable_or_unusable_inputs},
        {"oversized book fallback", test_book_rejects_oversized_record_aligned_input_without_throwing},
        {"book safety", test_book_safety_rejects_an_immediate_hanging_piece},
        {"book safety stand-pat and mate-in-1", test_book_safety_stand_pat_and_mate_in_one_detection},
        {"same-timestamp book replacement invalidated", test_same_timestamp_size_change_invalidates_book_cache},
        {"probe_all weight-sorted legal entries", test_probe_all_returns_weight_sorted_legal_entries},
        {"discover_opening_book priority and validation", test_discover_opening_book_priority_and_validation},
        {"contains_move, is_usable_file, and clear_cache", test_contains_move_is_usable_file_and_clear_cache},
        {"invalid promotion codes and terminal safety",
         test_book_invalid_promotion_codes_all_promotions_and_terminal_safety},
        {"all castling decodings and concurrent book access",
         test_all_castling_decodings_and_concurrent_book_access},
        {"transient open failure retried", test_transient_open_failure_is_not_cached},
    };

    return koi::test::run_tests(tests, argc, argv);
}
