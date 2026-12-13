#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string_view>
#include <thread>
#include <vector>

#include "koi/game_state.hpp"
#include "koi/syzygy_tablebase.hpp"

#include "koi_test_support.hpp"

extern "C" unsigned TB_LARGEST;

namespace {

using koi::test::require;

koi::GameState state_from_fen(std::string_view fen) {
    return koi::test::require_value(koi::GameState::from_fen(fen),
                                    "test FEN must construct a game state");
}

void test_snapshot_converts_rule_metadata_and_piece_bitboards() {
    const koi::GameState state = state_from_fen(
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 17 9");
    const koi::TablebaseSnapshot snapshot = state.tablebase_snapshot();

    require(snapshot.side_to_move == koi::Color::white, "snapshot must retain side to move");
    require(snapshot.castling_rights == koi::kAllCastlingRights,
            "snapshot must retain all castling-right flags");
    require(snapshot.halfmove_clock == 17, "snapshot must retain the halfmove clock");
    require((snapshot.piece_bitboards[0][static_cast<std::size_t>(koi::PieceType::king) - 1] &
             (std::uint64_t{1} << koi::Square::parse("e1")->index())) != 0,
            "snapshot must convert the white king bitboard");
    require((snapshot.piece_bitboards[1][static_cast<std::size_t>(koi::PieceType::rook) - 1] &
             (std::uint64_t{1} << koi::Square::parse("h8")->index())) != 0,
            "snapshot must convert the black rook bitboard");

    const koi::TablebaseSnapshot en_passant_snapshot = state_from_fen(
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 9").tablebase_snapshot();
    require(en_passant_snapshot.en_passant_square == *koi::Square::parse("d6"),
            "snapshot must retain the en-passant square");
}

void test_snapshot_uses_native_rule_state_after_a_pinned_double_push() {
    koi::GameState state = state_from_fen("7k/5p2/8/r5PK/8/8/8/8 b - - 0 1");
    const auto double_push = koi::Move::parse_uci("f7f5");
    require(double_push.has_value() && state.make_move(*double_push),
            "the pinned en-passant fixture must apply the pawn double push");
    require(state.en_passant_square().index() == koi::Square::kInvalid,
            "the native position must discard an unusable en-passant target");

    const koi::TablebaseSnapshot snapshot = state.tablebase_snapshot();
    require(snapshot.en_passant_square == state.en_passant_square() &&
                snapshot.castling_rights == state.castling_rights() &&
                snapshot.halfmove_clock == state.halfmove_clock(),
            "the tablebase snapshot must be sourced from native rule state rather than the shadow board");
}

void test_platform_path_list_is_forwarded_to_fathom() {
    const koi::test::TempDirectory root;
    const std::filesystem::path first = root.file("wdl");
    const std::filesystem::path second = root.file("dtz");
    std::filesystem::create_directories(first);
    std::filesystem::create_directories(second);
    {
        std::ofstream tablebase(first / "KQvK.rtbw", std::ios::binary);
        tablebase.write(std::string(80, '\0').data(), 80);
    }
#if defined(_WIN32)
    const std::filesystem::path list(first.native() + L";" + second.native());
#else
    const std::filesystem::path list(first.native() + ":" + second.native());
#endif
    const koi::SyzygyTablebase tablebase(list, 5, 1, true);
    require(tablebase.enabled(), "a platform SyzygyPath list must reach Fathom and load tables");
    require(tablebase.load_status() == koi::SyzygyLoadStatus::loaded,
            "an acquired Fathom path must report the loaded status");
    require(tablebase.large_table_limit() > 0, "the list must register the readable component's tables");
}

void test_load_status_classification() {
    const koi::test::TempDirectory root;

    const koi::SyzygyTablebase no_path;
    require(no_path.load_status() == koi::SyzygyLoadStatus::empty_path,
            "a default-constructed tablebase must report an empty path");

    const koi::SyzygyTablebase disabled(std::filesystem::path("unused"), 0, 1, true);
    require(disabled.load_status() == koi::SyzygyLoadStatus::disabled,
            "a zero probe limit must report a disabled tablebase");

    const koi::SyzygyTablebase missing(root.file("does-not-exist"), 7, 1, true);
    require(missing.load_status() == koi::SyzygyLoadStatus::path_not_directory,
            "a non-directory path must be classified as path_not_directory");
}

void test_syzygy_directory_status_classification() {
    const koi::test::TempDirectory root;
    const std::filesystem::path missing = root.file("missing");
    const std::filesystem::path empty = root.file("empty");
    const std::filesystem::path usable = root.file("usable");
    const std::filesystem::path corrupt = root.file("corrupt");
    std::filesystem::create_directories(empty);
    std::filesystem::create_directories(usable);
    std::filesystem::create_directories(corrupt);
    {
        std::ofstream table(usable / "KQvK.rtbw", std::ios::binary);
        const unsigned char magic[4] = {0x71, 0xE8, 0x23, 0x5D};
        table.write(reinterpret_cast<const char*>(magic), 4);
        // KQvK.rtbw is canonically 272 bytes; the standard-size manifest
        // rejects any other length as a truncated/oversized table, and the
        // zero-payload guard requires at least one non-zero header byte.
        table.write("\x01", 1);
        table.write(std::string(267, '\0').data(), 267);
    }
    {
        std::ofstream table(corrupt / "KQvK.rtbw", std::ios::binary);
        table.write(std::string(80, '\0').data(), 80);
    }
    require(koi::syzygy_directory_status(missing) == koi::SyzygyDirectoryStatus::missing,
            "a missing Syzygy directory must be classified as missing");
    require(koi::syzygy_directory_status(empty) == koi::SyzygyDirectoryStatus::empty,
            "a directory without table files must be classified as empty");
    require(koi::syzygy_directory_status(usable) == koi::SyzygyDirectoryStatus::usable,
            "a directory with valid-magic tables must be usable");
    require(koi::syzygy_directory_status(corrupt) == koi::SyzygyDirectoryStatus::corrupt,
            "a directory with wrong-magic tables must be classified as corrupt");
}

void test_zero_payload_tables_are_corrupt() {
    const koi::test::TempDirectory root;
    const std::filesystem::path zero_body = root.file("zero-body");
    const std::filesystem::path tiny_valid = root.file("tiny-valid");
    const std::filesystem::path tiny_zero_dtz = root.file("tiny-zero-dtz");
    const std::filesystem::path tiny_valid_dtz = root.file("tiny-valid-dtz");
    std::filesystem::create_directories(zero_body);
    std::filesystem::create_directories(tiny_valid);
    std::filesystem::create_directories(tiny_zero_dtz);
    std::filesystem::create_directories(tiny_valid_dtz);
    {
        std::ofstream table(zero_body / "KQvK.rtbw", std::ios::binary);
        const unsigned char magic[4] = {0x71, 0xE8, 0x23, 0x5D};
        table.write(reinterpret_cast<const char*>(magic), 4);
        table.write(std::string(268, '\0').data(), 268);
    }
    {
        // KNvK.rtbw is canonically 80 bytes; real files carry non-zero header
        // bytes immediately after the magic.
        std::ofstream table(tiny_valid / "KNvK.rtbw", std::ios::binary);
        const unsigned char magic[4] = {0x71, 0xE8, 0x23, 0x5D};
        table.write(reinterpret_cast<const char*>(magic), 4);
        table.write("\x01", 1);
        table.write(std::string(75, '\0').data(), 75);
    }
    {
        std::ofstream table(tiny_zero_dtz / "KNvK.rtbz", std::ios::binary);
        const unsigned char magic[4] = {0xD7, 0x66, 0x0C, 0xA5};
        table.write(reinterpret_cast<const char*>(magic), 4);
        table.write(std::string(76, '\0').data(), 76);
    }
    {
        std::ofstream table(tiny_valid_dtz / "KNvK.rtbz", std::ios::binary);
        const unsigned char magic[4] = {0xD7, 0x66, 0x0C, 0xA5};
        table.write(reinterpret_cast<const char*>(magic), 4);
        table.write("\x01", 1);
        table.write(std::string(75, '\0').data(), 75);
    }
    require(koi::syzygy_directory_status(zero_body) == koi::SyzygyDirectoryStatus::corrupt,
            "a canonically sized zero-filled WDL body must be corrupt");
    require(koi::syzygy_directory_status(tiny_valid) == koi::SyzygyDirectoryStatus::usable,
            "a tiny real-like WDL table with a non-zero payload must be usable");
    require(koi::syzygy_directory_status(tiny_zero_dtz) == koi::SyzygyDirectoryStatus::corrupt,
            "a canonically sized zero-filled DTZ body must be corrupt");
    require(koi::syzygy_directory_status(tiny_valid_dtz) == koi::SyzygyDirectoryStatus::usable,
            "a tiny real-like DTZ table with a non-zero payload must be usable");
}

void test_standard_syzygy_size_manifest() {
    const auto expect = [](std::string_view name, std::uint64_t size) {
        const auto found = koi::expected_standard_syzygy_size(name);
        require(found.has_value() && *found == size,
                "standard Syzygy size manifest mismatch");
    };
    expect("KQvK.rtbw", 272);
    expect("KQvK.RTBW", 272);
    expect("kqvk.rtbw", 272);
    expect("KNvK.rtbw", 80);
    expect("KBvK.rtbz", 80);
    expect("KBVK.RTBZ", 80);
    expect("KBBBvK.rtbz", 1938576);
    require(!koi::expected_standard_syzygy_size("KQvK.bin").has_value(),
            "non-tablebase suffixes must not be size-validated");
    require(!koi::expected_standard_syzygy_size("KQQQQQvK.rtbw").has_value(),
            "unknown (e.g. 6-man) tables must not be size-validated");
}

void test_empty_path_list_components_are_dropped() {
    // Regression: a path list made only of separators used to reach Fathom's
    // tb_init splitter, which read past the end of the path string when no
    // component followed the separators (ASan heap-buffer-overflow).  It must
    // be inert instead.
#if defined(_WIN32)
    const std::string all_empty = ";;;";
    const std::string trailing = "C:\\tables;";
#else
    const std::string all_empty = ":::";
    const std::string trailing = "/tmp/tables:";
#endif
    const koi::SyzygyTablebase empty_list(all_empty, 7, 1, true);
    require(!empty_list.enabled(), "an all-empty SyzygyPath list must disable probing");
    const koi::SyzygyTablebase trailing_list(trailing, 7, 1, true);
    require(!trailing_list.enabled(),
            "a missing trailing path-list component must stay inert");
}

void test_policy_setters_do_not_reload_fathom() {
    const koi::test::TempDirectory root;
    const std::filesystem::path valid = root.file("tables");
    std::filesystem::create_directories(valid);
    {
        std::ofstream tablebase(valid / "KQvK.rtbw", std::ios::binary);
        tablebase.write(std::string(80, '\0').data(), 80);
    }
    koi::SyzygyTablebase tablebase(valid, 5, 1, true);
    require(tablebase.enabled() && tablebase.large_table_limit() > 0,
            "the policy-setter fixture must load a valid table");
    const int limit = tablebase.large_table_limit();
    require(tablebase.allows_depth(1), "the default depth gate must allow depth 1");
    tablebase.set_probe_depth(4);
    require(!tablebase.allows_depth(3) && tablebase.allows_depth(4),
            "set_probe_depth must update the gate in place");
    tablebase.set_fifty_move_rule(false);
    require(!tablebase.fifty_move_rule() && !tablebase.uses_clock_aware_root_probe(),
            "set_fifty_move_rule(false) must disable the clock-aware path");
    require(tablebase.enabled() && tablebase.large_table_limit() == limit,
            "policy setters must not reload or unregister Fathom tables");
}

void test_absent_and_malformed_paths_disable_probing_safely() {
    const koi::TablebaseSnapshot snapshot = state_from_fen(
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1").tablebase_snapshot();
    const koi::SyzygyTablebase absent("definitely-missing-syzygy-path", 5, 1, true);
    const koi::SyzygyTablebase malformed(std::filesystem::path{"?not-a-tablebase-path?"}, 5, 1, true);

    require(!absent.enabled() && !malformed.enabled(),
            "absent and malformed paths must disable probing");
    require(!absent.probe_wdl(snapshot).has_value(), "disabled WDL probing must be empty");
    require(!malformed.probe_root(state_from_fen(
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1")).has_value(),
            "disabled root probing must be empty");
}

void test_empty_and_valid_paths_preserve_optional_fallback() {
    const koi::test::TempDirectory root;
    const std::filesystem::path empty = root.file("empty");
    const std::filesystem::path valid = root.file("valid");
    std::filesystem::create_directories(empty);
    std::filesystem::create_directories(valid);
    {
        std::ofstream tablebase(valid / "KQvK.rtbw", std::ios::binary);
        tablebase.write(std::string(80, '\0').data(), 80);
    }

    const koi::GameState state = state_from_fen(
        "4k3/8/8/8/8/8/8/3QK3 w - - 0 1");
    const koi::SyzygyTablebase empty_tablebase(empty, 5, 1, true);
    require(!empty_tablebase.enabled(), "an empty readable directory must fall back to search");
    require(!empty_tablebase.probe_wdl(state.tablebase_snapshot()).has_value(),
            "an empty readable directory must not probe as a tablebase");

    const koi::SyzygyTablebase valid_tablebase(valid, 5, 1, true);
    require(valid_tablebase.enabled(), "a readable tablebase path must acquire Fathom ownership");
    require(TB_LARGEST > 0, "Fathom must report the registered valid-path table");
}

void test_wrong_sized_fixture_disables_probing_safely() {
    const koi::test::TempDirectory root;
    {
        std::ofstream tablebase(root.file("KQvK.rtbw"), std::ios::binary);
        tablebase.write(std::string(79, '\0').data(), 79);
    }

    const koi::GameState state = state_from_fen(
        "4k3/8/8/8/8/8/8/3QK3 w - - 0 1");
    const koi::SyzygyTablebase tablebase(root.path(), 5, 1, true);
    require(!tablebase.enabled(), "a wrong-sized Syzygy file must disable probing");
    require(!tablebase.probe_wdl(state.tablebase_snapshot()).has_value(),
            "a wrong-sized Syzygy file must fall back from WDL probing");
    require(!tablebase.probe_root(state).has_value(),
            "a wrong-sized Syzygy file must fall back from root probing");
}

void test_tablebase_instances_share_fathom_lifetime_in_both_clear_orders() {
    const koi::test::TempDirectory root;
    {
        std::ofstream tablebase(root.file("KQvK.rtbw"), std::ios::binary);
        tablebase.write(std::string(80, '\0').data(), 80);
    }

    {
        auto first = std::make_unique<koi::SyzygyTablebase>(
            root.path(), std::uint8_t{5}, std::uint8_t{1}, true);
        auto second = std::make_unique<koi::SyzygyTablebase>(
            root.path(), std::uint8_t{5}, std::uint8_t{1}, true);
        require(first->enabled() && second->enabled(),
                "two users of one valid tablebase path must both be enabled");
        second.reset();
        require(first->enabled() && TB_LARGEST > 0,
                "clearing the second user must not invalidate the first user");
        first.reset();
        require(TB_LARGEST == 0, "clearing the final tablebase user must free Fathom");
    }

    {
        auto first = std::make_unique<koi::SyzygyTablebase>(
            root.path(), std::uint8_t{5}, std::uint8_t{1}, true);
        auto second = std::make_unique<koi::SyzygyTablebase>(
            root.path(), std::uint8_t{5}, std::uint8_t{1}, true);
        require(first->enabled() && second->enabled(),
                "Fathom must be reacquirable after the final user is cleared");
        first.reset();
        require(second->enabled() && TB_LARGEST > 0,
                "clearing the first user must not invalidate the second user");
        second.reset();
        require(TB_LARGEST == 0, "the second clear order must release Fathom at the end");
    }
}

void test_piece_count_and_castling_gate_probing() {
    const koi::SyzygyTablebase tablebase({}, 5, 1, true);
    require(tablebase.supports(state_from_fen(
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1").tablebase_snapshot()),
            "two kings must be within the configured piece limit");
    require(!tablebase.supports(state_from_fen(
        "r3k2r/8/8/8/8/3p4/4P3/R3K2R w KQkq - 0 1").tablebase_snapshot()),
            "positions with unsupported castling must be gated");
    require(!tablebase.supports(state_from_fen(
        "r3k2r/8/8/8/8/3p4/4P3/R3K2R w - - 0 1").tablebase_snapshot()),
            "positions above five pieces must be gated");
}

void test_malformed_snapshots_are_rejected_before_probing() {
    const koi::SyzygyTablebase tablebase({}, 7, 1, true);
    koi::TablebaseSnapshot missing_black_king;
    missing_black_king.piece_bitboards[0][static_cast<std::size_t>(koi::PieceType::king) - 1] =
        std::uint64_t{1} << koi::Square::parse("e1")->index();
    require(!tablebase.supports(missing_black_king),
            "a malformed snapshot without both kings must never be passed to Fathom");

    koi::TablebaseSnapshot overlapping = state_from_fen(
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1").tablebase_snapshot();
    overlapping.piece_bitboards[1][static_cast<std::size_t>(koi::PieceType::queen) - 1] |=
        std::uint64_t{1} << koi::Square::parse("e1")->index();
    require(!tablebase.supports(overlapping),
            "a snapshot with overlapping pieces must never be passed to Fathom");

    koi::TablebaseSnapshot impossible_en_passant = state_from_fen(
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1").tablebase_snapshot();
    impossible_en_passant.en_passant_square = *koi::Square::parse("e4");
    require(!tablebase.supports(impossible_en_passant),
            "a snapshot with an impossible en-passant square must never be passed to Fathom");
}

void test_wdl_conversion_and_concurrent_disabled_probes() {
    require(koi::syzygy_score(koi::SyzygyWdl::win).score_cp > 0,
            "winning WDL must convert to a positive score");
    require(koi::syzygy_score(koi::SyzygyWdl::draw).score_cp == 0,
            "draw WDL must convert to a zero score");
    require(koi::syzygy_score(koi::SyzygyWdl::loss).score_cp < 0,
            "losing WDL must convert to a negative score");
    require(koi::syzygy_score(koi::SyzygyWdl::cursed_win).score_cp > 0 &&
                !koi::syzygy_score(koi::SyzygyWdl::cursed_win).mate.has_value(),
            "cursed wins must be positive non-mate scores");
    require(koi::syzygy_score(koi::SyzygyWdl::blessed_loss).score_cp < 0 &&
                !koi::syzygy_score(koi::SyzygyWdl::blessed_loss).mate.has_value(),
            "blessed losses must be negative non-mate scores");

    require(koi::syzygy_wdl_from_rank(1000) == koi::SyzygyWdl::win,
            "rank 1000 must remain a true win");
    require(koi::syzygy_wdl_from_rank(900) == koi::SyzygyWdl::win &&
                koi::syzygy_wdl_from_rank(999) == koi::SyzygyWdl::win,
            "ranks 900..999 must classify as wins (Fathom's 50-move-aware boundary)");
    require(koi::syzygy_wdl_from_rank(899) == koi::SyzygyWdl::cursed_win,
            "rank 899 must remain a cursed win");
    require(koi::syzygy_wdl_from_rank(-899) == koi::SyzygyWdl::blessed_loss,
            "rank -899 must remain a blessed loss");
    require(koi::syzygy_wdl_from_rank(-900) == koi::SyzygyWdl::loss &&
                koi::syzygy_wdl_from_rank(-1000) == koi::SyzygyWdl::loss,
            "ranks -1000..-900 must classify as losses");

    const koi::SyzygyScore root_win = koi::syzygy_root_score(koi::SyzygyWdl::win);
    const koi::SyzygyScore root_loss = koi::syzygy_root_score(koi::SyzygyWdl::loss);
    require(root_win.score_cp == 90'000 && !root_win.mate.has_value(),
            "a root tablebase win must report a decisive score without a mate distance");
    require(root_loss.score_cp == -90'000 && !root_loss.mate.has_value(),
            "a root tablebase loss must report a decisive score without a mate distance");
    require(koi::syzygy_root_score(koi::SyzygyWdl::cursed_win).score_cp == 1 &&
                !koi::syzygy_root_score(koi::SyzygyWdl::cursed_win).mate.has_value(),
            "root cursed wins must keep their near-zero non-mate score");

    require(koi::syzygy_wdl_permill(koi::SyzygyWdl::win) == std::array<int, 3>{1'000, 0, 0},
            "a tablebase win must report an exact winning WDL triplet");
    require(koi::syzygy_wdl_permill(koi::SyzygyWdl::loss) == std::array<int, 3>{0, 0, 1'000},
            "a tablebase loss must report an exact losing WDL triplet");
    require(koi::syzygy_wdl_permill(koi::SyzygyWdl::cursed_win) == std::array<int, 3>{0, 1'000, 0} &&
                koi::syzygy_wdl_permill(koi::SyzygyWdl::blessed_loss) ==
                    std::array<int, 3>{0, 1'000, 0},
            "cursed wins and blessed losses must report as draws under the 50-move rule");

    const koi::SyzygyTablebase depth_gate({}, 7, 1, true);
    const koi::SyzygyTablebase deep_gate({}, 7, 3, true);
    require(depth_gate.allows_depth(1) && depth_gate.allows_depth(10),
            "the default probe depth must allow probing at any search depth");
    require(!deep_gate.allows_depth(2) && deep_gate.allows_depth(3) && deep_gate.allows_depth(9),
            "a raised probe depth must only allow probing at or above that depth");

    const koi::SyzygyTablebase tablebase("missing-syzygy-path", 5, 1, true);
    const koi::TablebaseSnapshot snapshot = state_from_fen(
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1").tablebase_snapshot();
    std::atomic<bool> failed = false;
    std::vector<std::thread> workers;
    for (int index = 0; index < 8; ++index) {
        workers.emplace_back([&] {
            if (tablebase.probe_wdl(snapshot).has_value()) {
                failed.store(true, std::memory_order_relaxed);
            }
        });
    }
    for (std::thread& worker : workers) {
        worker.join();
    }
    require(!failed.load(std::memory_order_relaxed),
            "concurrent WDL probes must be safe when probing is disabled");
}

void test_50_move_rule_selects_clock_aware_root_probe() {
    const koi::SyzygyTablebase with_rule({}, 5, 1, true);
    const koi::SyzygyTablebase without_rule({}, 5, 1, false);
    require(with_rule.uses_clock_aware_root_probe(),
            "the 50-move rule must select Fathom's DTZ root path");
    require(!without_rule.uses_clock_aware_root_probe(),
            "disabling the 50-move rule must select the WDL root path");
}

void test_seven_piece_probe_limit_is_preserved() {
    const koi::SyzygyTablebase tablebase({}, 7, 1, true);
    require(tablebase.probe_limit() == 7,
            "the tablebase adapter must retain the configured seven-piece ceiling");
}

void write_dummy_kqvk(const std::filesystem::path& directory) {
    std::ofstream tablebase(directory / "KQvK.rtbw", std::ios::binary);
    tablebase.write(std::string(80, '\0').data(), 80);
}

void write_syzygy_magic_table(const std::filesystem::path& directory,
                              std::string_view name = "KQvK.rtbw",
                              std::array<unsigned char, 4> magic = {0x71, 0xE8, 0x23, 0x5D}) {
    // KQvK.rtbw is canonically 272 bytes; other standard names in this helper
    // are only used for discovery, so the KQvK length is the one to match.
    std::vector<unsigned char> bytes(272, 0);
    std::copy(magic.begin(), magic.end(), bytes.begin());
    bytes[4] = 1; // non-zero payload so the zero-body guard accepts it
    std::ofstream tablebase(directory / name, std::ios::binary);
    tablebase.write(reinterpret_cast<const char*>(bytes.data()),
                    static_cast<std::streamsize>(bytes.size()));
}

void test_discovery_finds_a_tables_directory_beside_the_executable() {
    const koi::test::TempDirectory root;
    const std::filesystem::path engine_directory = root.path() / "engine";
    std::filesystem::create_directories(engine_directory / "syzygy");
    write_syzygy_magic_table(engine_directory / "syzygy");

    const std::optional<std::filesystem::path> discovered =
        koi::discover_syzygy_directory(engine_directory);
    require(discovered.has_value(), "a syzygy/ directory beside the executable must be discovered");
    require(std::filesystem::is_regular_file(*discovered / "KQvK.rtbw"),
            "the discovered directory must contain the tables");

    // The convenience aliases work too, and an empty/missing layout is silent.
    const std::filesystem::path alias_directory = root.path() / "alias-engine";
    std::filesystem::create_directories(alias_directory / "tablebases");
    write_syzygy_magic_table(alias_directory / "tablebases");
    require(koi::discover_syzygy_directory(alias_directory).has_value(),
            "a tablebases/ directory beside the executable must be discovered");
    require(!koi::discover_syzygy_directory(root.path() / "missing-engine").has_value(),
            "a missing executable directory must not produce a tablebase path");
    require(!koi::discover_syzygy_directory({}).has_value(),
            "an empty executable directory must not produce a tablebase path");

    // Fathom registers files by name, so corrupt data must be rejected here
    // instead of surfacing later as a probe-time stderr warning.
    const std::filesystem::path corrupt_directory = root.path() / "corrupt-engine";
    std::filesystem::create_directories(corrupt_directory / "syzygy");
    write_dummy_kqvk(corrupt_directory / "syzygy");  // zeros: no magic
    require(!koi::discover_syzygy_directory(corrupt_directory).has_value(),
            "a corrupt auto-detected Syzygy directory must be rejected");
    require(!koi::is_usable_syzygy_directory(corrupt_directory / "syzygy"),
            "a directory with a corrupt table file must not be usable");

    const std::filesystem::path mixed_directory = root.path() / "mixed-engine";
    std::filesystem::create_directories(mixed_directory / "syzygy");
    write_syzygy_magic_table(mixed_directory / "syzygy");
    write_dummy_kqvk(mixed_directory / "syzygy");
    require(!koi::is_usable_syzygy_directory(mixed_directory / "syzygy"),
            "a single corrupt table file must fail the whole directory closed");
}

void test_large_table_limit_reflects_the_loaded_directory() {
    const koi::SyzygyTablebase disabled("definitely-missing-syzygy-path", 5, 1, true);
    require(disabled.large_table_limit() == 0,
            "a disabled tablebase must report no registered tables");

    const koi::test::TempDirectory root;
    write_dummy_kqvk(root.path());
    const koi::SyzygyTablebase enabled(root.path(), 5, 1, true);
    require(enabled.enabled(), "the dummy KQvK fixture must enable probing");
    require(TB_LARGEST > 0, "Fathom must register the dummy KQvK table");
    require(enabled.large_table_limit() == static_cast<int>(TB_LARGEST),
            "the reported large-table limit must match Fathom's registered maximum");
}

void test_probe_eligibility_is_a_cheap_conservative_gate() {
    const koi::SyzygyTablebase disabled("definitely-missing-syzygy-path", 5, 1, true);
    require(!disabled.probe_eligible(state_from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1")),
            "a disabled tablebase must never claim eligibility");

    const koi::test::TempDirectory root;
    write_dummy_kqvk(root.path());
    const koi::SyzygyTablebase tablebase(root.path(), 5, 1, true);
    require(tablebase.enabled(), "the dummy KQvK fixture must enable probing");

    require(tablebase.probe_eligible(state_from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1")),
            "a three-piece position inside the registered limit must be eligible");
    require(!tablebase.probe_eligible(state_from_fen("4k3/8/8/8/8/8/8/R2QK3 w - - 0 1")),
            "positions above the registered large-table limit must not be eligible");
    require(!tablebase.probe_eligible(state_from_fen("4k3/8/8/8/8/8/8/R3K3 w Q - 0 1")),
            "castling rights must gate eligibility even within the piece limit");
    require(tablebase.probe_eligible(state_from_fen("4k3/8/8/8/8/8/8/R3K3 w - - 0 1")),
            "the same three-piece position without castling rights must be eligible");
    require(!tablebase.probe_eligible(koi::GameState::startpos()),
            "the start position must never be eligible for a reduced-piece install");
}

void test_concurrent_enabled_wdl_probes_agree() {
    const koi::test::TempDirectory root;
    write_dummy_kqvk(root.path());
    const koi::SyzygyTablebase tablebase(root.path(), 5, 1, true);
    require(tablebase.enabled(), "the dummy KQvK fixture must enable probing");

    const koi::TablebaseSnapshot snapshot = state_from_fen(
        "4k3/8/8/8/8/8/8/3QK3 w - - 0 1").tablebase_snapshot();
    std::vector<std::optional<koi::SyzygyWdl>> results(8);
    std::vector<std::thread> workers;
    for (int index = 0; index < 8; ++index) {
        workers.emplace_back([&tablebase, &snapshot, &results, index] {
            results[static_cast<std::size_t>(index)] = tablebase.probe_wdl(snapshot);
        });
    }
    for (std::thread& worker : workers) {
        worker.join();
    }
    for (const std::optional<koi::SyzygyWdl>& result : results) {
        require(result == results.front(),
                "concurrent WDL probes through one enabled tablebase must agree");
    }
}

void test_syzygy_case_insensitive_extensions_and_non_table_files() {
    const koi::test::TempDirectory root;
    const std::filesystem::path upper_corrupt = root.file("upper-corrupt");
    const std::filesystem::path upper_bad_size = root.file("upper-bad-size");
    const std::filesystem::path with_non_table = root.file("with-non-table");
    std::filesystem::create_directories(upper_corrupt);
    std::filesystem::create_directories(upper_bad_size);
    std::filesystem::create_directories(with_non_table);

    {
        std::ofstream bad(upper_corrupt / "KQvK.RTBW", std::ios::binary);
        bad << "corrupt-uppercase-extension";
    }
    require(koi::syzygy_directory_status(upper_corrupt) == koi::SyzygyDirectoryStatus::corrupt,
            "corrupt tables with uppercase .RTBW suffixes must be rejected before Fathom sees them");

    {
        std::ofstream bad_dtz(upper_bad_size / "KNvK.RTBZ", std::ios::binary);
        const unsigned char dtz_magic[4] = {0xD7, 0x66, 0x0C, 0xA5};
        bad_dtz.write(reinterpret_cast<const char*>(dtz_magic), 4);
        bad_dtz.write("\x01", 1);
        bad_dtz.write(std::string(40, '\0').data(), 40);
    }
    require(koi::syzygy_directory_status(upper_bad_size) == koi::SyzygyDirectoryStatus::corrupt,
            "truncated standard tables with uppercase .RTBZ suffixes must be classified corrupt");

    {
        std::ofstream note(with_non_table / std::filesystem::path(u8"not\u00e9-\U0001F600.txt"),
                           std::ios::binary);
        note << "unrelated file";
    }
    {
        std::ofstream table(with_non_table / "KNvK.rtbw", std::ios::binary);
        const unsigned char magic[4] = {0x71, 0xE8, 0x23, 0x5D};
        table.write(reinterpret_cast<const char*>(magic), 4);
        table.write("\x01", 1);
        table.write(std::string(75, '\0').data(), 75);
    }
    require(koi::syzygy_directory_status(with_non_table) == koi::SyzygyDirectoryStatus::usable,
            "unrelated non-ASCII files beside valid tables must not break Syzygy validation");
}

void test_unicode_syzygy_directory_does_not_throw() {
    const koi::test::TempDirectory root;
    const std::filesystem::path unicode_dir =
        root.path() / std::filesystem::path(u8"syzygy-\u00e9-\u65e5\u672c-\U0001F600");
    std::filesystem::create_directories(unicode_dir);
    write_syzygy_magic_table(unicode_dir, "KQvK.rtbw");

    require(koi::syzygy_directory_status(unicode_dir) == koi::SyzygyDirectoryStatus::usable,
            "Unicode Syzygy directory validation must succeed without throwing");

    // Constructing SyzygyTablebase on a non-ACP Unicode directory must never
    // throw std::system_error on Windows: it either loads cleanly (POSIX UTF-8
    // or Windows 8.3 alias) or fails closed with init_failed.
    {
        const koi::SyzygyTablebase single(unicode_dir, 5, 1, true);
        require(single.load_status() == koi::SyzygyLoadStatus::loaded ||
                    single.load_status() == koi::SyzygyLoadStatus::init_failed,
                "Unicode Syzygy directory must either load cleanly or report init_failed");
    }

    const std::filesystem::path missing_unicode =
        root.path() / std::filesystem::path(u8"missing-\u65e5\u672c-\U0001F600");
    const koi::SyzygyTablebase missing(missing_unicode, 5, 1, true);
    require(!missing.enabled() &&
                missing.load_status() == koi::SyzygyLoadStatus::path_not_directory,
            "missing Unicode Syzygy path must report path_not_directory without throwing");

    // A path list with a Unicode component must also never throw.
    std::filesystem::path::string_type list_text = missing_unicode.native();
    list_text.push_back(static_cast<std::filesystem::path::value_type>(koi::kSyzygyPathSeparator));
    list_text.append(unicode_dir.native());
    const koi::SyzygyTablebase list_tb(std::filesystem::path(std::move(list_text)), 5, 1, true);
    require(list_tb.load_status() == koi::SyzygyLoadStatus::loaded ||
                list_tb.load_status() == koi::SyzygyLoadStatus::init_failed ||
                list_tb.load_status() == koi::SyzygyLoadStatus::no_tables,
            "Unicode Syzygy path list must never throw and must classify cleanly");
}

void test_syzygy_path_list_inspection() {
    const koi::test::TempDirectory root;
    const std::filesystem::path missing = root.file("missing");
    const std::filesystem::path empty = root.file("empty");
    const std::filesystem::path usable = root.file("usable");
    const std::filesystem::path corrupt = root.file("corrupt");
    std::filesystem::create_directories(empty);
    std::filesystem::create_directories(usable);
    std::filesystem::create_directories(corrupt);
    {
        std::ofstream table(usable / "KQvK.rtbw", std::ios::binary);
        const unsigned char magic[4] = {0x71, 0xE8, 0x23, 0x5D};
        table.write(reinterpret_cast<const char*>(magic), 4);
        table.write("\x01", 1);
        table.write(std::string(267, '\0').data(), 267);
    }
    {
        std::ofstream table(corrupt / "KQvK.rtbw", std::ios::binary);
        table.write(std::string(80, '\0').data(), 80);
    }
    const auto sep = static_cast<std::filesystem::path::value_type>(koi::kSyzygyPathSeparator);
    const std::filesystem::path empty_then_usable(empty.native() + sep + usable.native());
    const std::filesystem::path usable_then_corrupt(usable.native() + sep + corrupt.native());
    const std::filesystem::path missing_then_empty(missing.native() + sep + empty.native());
    const std::filesystem::path separators_only(std::filesystem::path::string_type(3, sep));

    const koi::SyzygyPathCheck ok = koi::inspect_syzygy_path(empty_then_usable);
    require(ok.status == koi::SyzygyDirectoryStatus::usable && ok.problematic_component.empty() &&
                koi::is_usable_syzygy_path(empty_then_usable),
            "path list with empty and valid directories must classify as usable");

    const koi::SyzygyPathCheck bad = koi::inspect_syzygy_path(usable_then_corrupt);
    require(bad.status == koi::SyzygyDirectoryStatus::corrupt &&
                bad.problematic_component == corrupt &&
                !koi::is_usable_syzygy_path(usable_then_corrupt),
            "path list with any corrupt component must fail closed and report that component");

    require(koi::inspect_syzygy_path(missing_then_empty).status == koi::SyzygyDirectoryStatus::empty &&
                !koi::is_usable_syzygy_path(missing_then_empty),
            "path list with only missing and empty directories must classify as empty");
    require(koi::inspect_syzygy_path(separators_only).status == koi::SyzygyDirectoryStatus::missing &&
                !koi::is_usable_syzygy_path(separators_only),
            "separator-only Syzygy path list must classify as missing");
}

void test_expected_standard_syzygy_size_case_insensitive_lookup() {
    require(koi::expected_standard_syzygy_size("KBBBvK.rtbw") == 739600U &&
                koi::expected_standard_syzygy_size("kbbbvk.rtbw") == 739600U,
            "expected_standard_syzygy_size must match first entry case-insensitively");
    require(koi::expected_standard_syzygy_size("KQvK.rtbw") == 272U &&
                koi::expected_standard_syzygy_size("kqvk.RTBW") == 272U,
            "expected_standard_syzygy_size must match middle entry case-insensitively");
    require(koi::expected_standard_syzygy_size("KRvKR.rtbz") == 3408U &&
                koi::expected_standard_syzygy_size("KRVKR.RTBZ") == 3408U,
            "expected_standard_syzygy_size must match last entry case-insensitively");
    require(!koi::expected_standard_syzygy_size("KQQvKRR.rtbw").has_value() &&
                !koi::expected_standard_syzygy_size("").has_value(),
            "expected_standard_syzygy_size must return nullopt for unknown or empty names");
}

void test_no_tables_path_conflict_and_root_probe_filtering() {
    const koi::test::TempDirectory root;
    const std::filesystem::path empty_dir = root.file("empty");
    const std::filesystem::path dir_a = root.file("tables-a");
    const std::filesystem::path dir_b = root.file("tables-b");
    std::filesystem::create_directories(empty_dir);
    std::filesystem::create_directories(dir_a);
    std::filesystem::create_directories(dir_b);
    write_dummy_kqvk(dir_a);
    write_dummy_kqvk(dir_b);

    // Existing empty directory must report no_tables.
    const koi::SyzygyTablebase empty_tb(empty_dir, 5, 1, true);
    require(!empty_tb.enabled() && empty_tb.load_status() == koi::SyzygyLoadStatus::no_tables,
            "an existing directory without table files must report SyzygyLoadStatus::no_tables");

    // Two concurrent instances targeting distinct valid directories must report
    // path_conflict on the second without disturbing the first.
    {
        const koi::SyzygyTablebase first(dir_a, 5, 2, true);
        require(first.enabled() && first.load_status() == koi::SyzygyLoadStatus::loaded,
                "first valid directory must acquire Fathom cleanly");
        require(first.probe_depth() == 2 && !first.allows_depth(1) && first.allows_depth(2),
                "SyzygyProbeDepth > 1 must reject depths below the threshold");

        const koi::SyzygyTablebase conflicting(dir_b, 5, 1, true);
        require(!conflicting.enabled() &&
                    conflicting.load_status() == koi::SyzygyLoadStatus::path_conflict,
                "a second distinct valid SyzygyPath must report path_conflict");
        require(first.enabled() && first.large_table_limit() > 0,
                "a path_conflict must leave the active Fathom owner intact");

        // probe_root with empty vs excluding allowed_moves must never crash or
        // accept a filtered-out move.
        const koi::GameState kqvk = state_from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1");
        const auto unrestricted = first.probe_root(kqvk);
        const std::array<koi::Move, 1> allowed_only{*koi::Move::parse_uci("e1e2")};
        const auto excluded = first.probe_root(kqvk, allowed_only);
        require(!excluded.has_value() ||
                    std::ranges::all_of(
                        excluded->moves,
                        [](const koi::Move& m) { return m == *koi::Move::parse_uci("e1e2"); }),
                "probe_root with allowed_moves must only return moves inside the filter");
        (void)unrestricted;
    }

    // Once the first instance releases Fathom, dir_b can be acquired cleanly.
    const koi::SyzygyTablebase after_release(dir_b, 5, 1, true);
    require(after_release.enabled() && after_release.load_status() == koi::SyzygyLoadStatus::loaded,
            "after releasing the prior owner, a distinct directory must load cleanly");
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<koi::test::TestCase> tests{
        {"snapshot rule metadata and piece bitboards",
         test_snapshot_converts_rule_metadata_and_piece_bitboards},
        {"snapshot native rule state after pinned double push",
         test_snapshot_uses_native_rule_state_after_a_pinned_double_push},
        {"load status classification", test_load_status_classification},
        {"platform path list reaches Fathom", test_platform_path_list_is_forwarded_to_fathom},
        {"Syzygy directory status classification", test_syzygy_directory_status_classification},
        {"Syzygy path list inspection", test_syzygy_path_list_inspection},
        {"zero-filled Syzygy tables", test_zero_payload_tables_are_corrupt},
        {"standard Syzygy size manifest", test_standard_syzygy_size_manifest},
        {"standard Syzygy binary search lookup",
         test_expected_standard_syzygy_size_case_insensitive_lookup},
        {"all-empty path-list components are inert", test_empty_path_list_components_are_dropped},
        {"policy setters do not reload Fathom", test_policy_setters_do_not_reload_fathom},
        {"absent and malformed paths disable probing safely",
         test_absent_and_malformed_paths_disable_probing_safely},
        {"empty and valid paths preserve optional fallback",
         test_empty_and_valid_paths_preserve_optional_fallback},
        {"wrong-sized fixture disables probing safely",
         test_wrong_sized_fixture_disables_probing_safely},
        {"tablebase instances share Fathom lifetime in both clear orders",
         test_tablebase_instances_share_fathom_lifetime_in_both_clear_orders},
        {"piece count and castling gate probing", test_piece_count_and_castling_gate_probing},
        {"malformed snapshots are rejected before probing",
         test_malformed_snapshots_are_rejected_before_probing},
        {"WDL conversion and concurrent disabled probes",
         test_wdl_conversion_and_concurrent_disabled_probes},
        {"50-move rule selects clock-aware root probe",
         test_50_move_rule_selects_clock_aware_root_probe},
        {"seven-piece probe limit is preserved", test_seven_piece_probe_limit_is_preserved},
        {"discovery finds a tables directory beside the executable",
         test_discovery_finds_a_tables_directory_beside_the_executable},
        {"large table limit reflects the loaded directory",
         test_large_table_limit_reflects_the_loaded_directory},
        {"probe eligibility is a cheap conservative gate",
         test_probe_eligibility_is_a_cheap_conservative_gate},
        {"concurrent enabled WDL probes agree", test_concurrent_enabled_wdl_probes_agree},
        {"case-insensitive Syzygy validation and unrelated files",
         test_syzygy_case_insensitive_extensions_and_non_table_files},
        {"Unicode Syzygy directories and path lists do not throw",
         test_unicode_syzygy_directory_does_not_throw},
        {"no_tables, path_conflict, depth gate, and root filter",
         test_no_tables_path_conflict_and_root_probe_filtering},
    };
    return koi::test::run_tests(tests, argc, argv);
}
