#include <array>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "koi_test_support.hpp"

#if defined(_WIN32)
#define KOI_POPEN _popen
#define KOI_PCLOSE _pclose
#else
#define KOI_POPEN popen
#define KOI_PCLOSE pclose
#endif

namespace {

std::filesystem::path replay_path;

std::string quote_argument(std::string_view argument) {
    return '"' + std::string(argument) + '"';
}

std::string pipe_command(const std::filesystem::path& replay, std::string_view arguments) {
#if defined(_WIN32)
    // cmd.exe needs the whole command wrapped in one extra pair of quotes.
    return '"' + quote_argument(replay.string()) + ' ' + std::string(arguments) + '"';
#else
    return quote_argument(replay.string()) + ' ' + std::string(arguments);
#endif
}

std::string run_replay_raw(const std::filesystem::path& replay, std::string_view arguments) {
    const std::string command = pipe_command(replay, arguments);
    FILE* pipe = KOI_POPEN(command.c_str(), "r");
    if (pipe == nullptr) {
        throw std::runtime_error("unable to start koi-replay");
    }

    std::string output;
    std::array<char, 256> buffer{};
    while (std::fgets(buffer.data(), static_cast<int>(buffer.size()), pipe) != nullptr) {
        output += buffer.data();
    }
    const int exit_code = KOI_PCLOSE(pipe);
    if (exit_code != 0) {
        throw std::runtime_error("koi-replay exited unsuccessfully: " + output);
    }
    return output;
}

std::map<std::string, std::string> run_replay(const std::filesystem::path& replay,
                                              std::string_view arguments) {
    const std::string output = run_replay_raw(replay, arguments);

    std::map<std::string, std::string> fields;
    std::size_t offset = 0;
    while (offset < output.size()) {
        const std::size_t newline = output.find('\n', offset);
        const std::string line = output.substr(offset, newline - offset);
        const std::size_t separator = line.find(' ');
        if (separator != std::string::npos) {
            fields.emplace(line.substr(0, separator), line.substr(separator + 1));
        }
        if (newline == std::string::npos) {
            break;
        }
        offset = newline + 1;
    }
    return fields;
}

int run_replay_exit_code(const std::filesystem::path& replay, std::string_view arguments) {
    const std::string command = pipe_command(replay, arguments);
    FILE* pipe = KOI_POPEN(command.c_str(), "r");
    if (pipe == nullptr) {
        throw std::runtime_error("unable to start koi-replay");
    }

    std::array<char, 256> buffer{};
    while (std::fgets(buffer.data(), static_cast<int>(buffer.size()), pipe) != nullptr) {
    }
    return KOI_PCLOSE(pipe);
}

void require_field(const std::map<std::string, std::string>& fields, std::string_view field,
                   std::string_view expected) {
    const auto iterator = fields.find(std::string(field));
    koi::test::require(iterator != fields.end() && iterator->second == expected,
                       "expected " + std::string(field) + " " + std::string(expected));
}

void test_startpos_replay() {
    const auto fields = run_replay(replay_path, "startpos moves e2e4 e7e5 g1f3");
    require_field(fields, "legal", "1");
    require_field(fields, "result", "*");
    require_field(fields, "termination", "ongoing");
    require_field(fields, "fen", "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2");
}

void test_castling_replay() {
    const auto fields = run_replay(
        replay_path, "fen \"r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1\" moves e1g1");
    require_field(fields, "legal", "1");
    require_field(fields, "fen", "r3k2r/8/8/8/8/8/8/R4RK1 b kq - 1 1");
}

void test_en_passant_replay() {
    const auto fields = run_replay(
        replay_path, "fen \"rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 2\" moves d5e6");
    require_field(fields, "legal", "1");
    require_field(fields, "fen", "rnbqkbnr/pppp1ppp/4P3/8/8/8/PPP1PPPP/RNBQKBNR b KQkq - 0 2");
}

void test_promotion_replay() {
    const auto fields = run_replay(replay_path, "fen \"4k3/P7/8/8/8/8/8/4K3 w - - 0 1\" moves a7a8q");
    require_field(fields, "legal", "1");
    require_field(fields, "fen", "Q3k3/8/8/8/8/8/8/4K3 b - - 0 1");
}

void test_illegal_move_does_not_corrupt_state() {
    const auto fields = run_replay(replay_path, "startpos moves e2e4 e2e5");
    require_field(fields, "legal", "0");
    require_field(fields, "termination", "illegal move");
    require_field(fields, "fen", "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
}

void test_checkmate_classification() {
    const auto fields = run_replay(replay_path, "fen \"7k/6Q1/5K2/8/8/8/8/8 b - - 0 1\"");
    require_field(fields, "legal", "1");
    require_field(fields, "result", "1-0");
    require_field(fields, "termination", "checkmate");
}

void test_stalemate_classification() {
    const auto fields = run_replay(replay_path, "fen \"7k/5Q2/6K1/8/8/8/8/8 b - - 0 1\"");
    require_field(fields, "legal", "1");
    require_field(fields, "result", "1/2-1/2");
    require_field(fields, "termination", "stalemate");
}

void test_rule_draw_classification() {
    const auto fields = run_replay(replay_path, "fen \"4k3/8/8/8/8/8/8/4K3 w - - 0 1\"");
    require_field(fields, "legal", "1");
    require_field(fields, "result", "1/2-1/2");
    require_field(fields, "termination", "rule draw");
}

void test_repetition_draw_classification() {
    const auto fields = run_replay(
        replay_path, "startpos moves g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8");
    require_field(fields, "legal", "1");
    require_field(fields, "result", "1/2-1/2");
    require_field(fields, "termination", "rule draw");
}

void test_stray_move_is_rejected_without_moves_marker() {
    if (run_replay_exit_code(replay_path, "startpos e2e4") == 0) {
        throw std::runtime_error("stray coordinate argument must be rejected without the moves marker");
    }
}

void test_san_moves_replay() {
    const auto ruy = run_replay(replay_path, "startpos moves e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O");
    require_field(ruy, "legal", "1");
    require_field(ruy, "result", "*");
    require_field(ruy, "termination", "ongoing");
    require_field(ruy, "fen",
                  "r1bqkb1r/1ppp1ppp/p1n2n2/4p3/B3P3/5N2/PPPP1PPP/RNBQ1RK1 b kq - 3 5");

    const auto fools = run_replay(replay_path, "startpos moves f3 e5 g4 Qh4#");
    require_field(fools, "legal", "1");
    require_field(fools, "result", "0-1");
    require_field(fools, "termination", "checkmate");

    const auto four_field = run_replay(
        replay_path, "fen \"r3k2r/8/8/8/8/8/8/R3K2R w KQkq -\" moves O-O");
    require_field(four_field, "legal", "1");
    require_field(four_field, "fen", "r3k2r/8/8/8/8/8/8/R4RK1 b kq - 1 1");
}

void test_pgn_output_and_illegal_pgn_exit() {
    const std::string pgn = run_replay_raw(replay_path, "--pgn startpos moves e4 e5 Nf3 Nc6 Bb5");
    koi::test::require(pgn.find("[Event \"Koi Session\"]") != std::string::npos,
                       "PGN export must include Event tag");
    koi::test::require(pgn.find("[Result \"*\"]") != std::string::npos,
                       "PGN export must include Result tag");
    koi::test::require(pgn.find("1. e4 e5 2. Nf3 Nc6 3. Bb5 *") != std::string::npos,
                       "PGN export must format SAN movetext");

    if (run_replay_exit_code(replay_path, "--pgn startpos moves e4 e5 Qh9") == 0) {
        throw std::runtime_error("koi-replay --pgn must exit non-zero on illegal moves");
    }
}

void test_queenside_castling_underpromotion_and_ep_pin() {
    const auto queenside = run_replay(
        replay_path, "fen \"r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1\" moves e1c1");
    require_field(queenside, "legal", "1");
    require_field(queenside, "fen", "r3k2r/8/8/8/8/8/8/2KR3R b kq - 1 1");

    const auto knight_promo = run_replay(
        replay_path, "fen \"4k3/P7/8/8/8/8/8/4K3 w - - 0 1\" moves a7a8n");
    require_field(knight_promo, "legal", "1");
    require_field(knight_promo, "fen", "N3k3/8/8/8/8/8/8/4K3 b - - 0 1");

    // Horizontal en-passant pin: capturing c6 exposes White's king on a5 to Black's rook on h5.
    // Canonical FEN serialization also clears uncapturable en-passant targets to '-'.
    const auto ep_pin = run_replay(
        replay_path, "fen \"8/8/8/KPp4r/8/8/8/7k w - c6 0 1\" moves b5c6");
    require_field(ep_pin, "legal", "0");
    require_field(ep_pin, "termination", "illegal move");
    require_field(ep_pin, "fen", "8/8/8/KPp4r/8/8/8/7k w - - 0 1");
}

void test_cli_flags_and_invalid_fen_rejection() {
    const std::string help = run_replay_raw(replay_path, "--help");
    koi::test::require(help.find("usage: koi-replay") != std::string::npos,
                       "koi-replay --help must print usage text");

    const std::string pgn_help = run_replay_raw(replay_path, "--pgn --help");
    koi::test::require(pgn_help.find("usage: koi-replay") != std::string::npos,
                       "koi-replay --pgn --help must print usage text");

    const std::string version = run_replay_raw(replay_path, "--version");
    koi::test::require(version.find("koi-replay ") != std::string::npos,
                       "koi-replay --version must print version banner");

    const std::string pgn_version = run_replay_raw(replay_path, "--pgn --version");
    koi::test::require(pgn_version.find("koi-replay ") != std::string::npos,
                       "koi-replay --pgn --version must print version banner");

    if (run_replay_exit_code(replay_path, "--bogus --help") == 0) {
        throw std::runtime_error("koi-replay must reject unknown flags before --help");
    }
    if (run_replay_exit_code(replay_path, "--bogus startpos") == 0) {
        throw std::runtime_error("koi-replay must reject unknown flags before startpos");
    }

    if (run_replay_exit_code(replay_path, "fen \"8/8/8/8/8/8/8/8 w - - 0 1\"") == 0) {
        throw std::runtime_error("koi-replay must exit non-zero on a kingless invalid FEN");
    }
    if (run_replay_exit_code(replay_path, "fen \"not-a-fen\"") == 0) {
        throw std::runtime_error("koi-replay must exit non-zero on a malformed FEN");
    }
    if (run_replay_exit_code(replay_path, "") == 0) {
        throw std::runtime_error("koi-replay with no arguments must exit non-zero");
    }
    if (run_replay_exit_code(replay_path, "--pgn") == 0) {
        throw std::runtime_error("koi-replay --pgn without a position must exit non-zero");
    }
}

void test_bare_fen_and_custom_fen_pgn_export() {
    // Bare 4-field and 6-field FENs without the optional leading "fen" token.
    const auto bare_four = run_replay(
        replay_path, "\"r3k2r/8/8/8/8/8/8/R3K2R w KQkq -\" moves e1g1");
    require_field(bare_four, "legal", "1");
    require_field(bare_four, "fen", "r3k2r/8/8/8/8/8/8/R4RK1 b kq - 1 1");

    const auto bare_six = run_replay(
        replay_path, "\"7k/5Q2/5K2/8/8/8/8/8 w - - 0 1\" moves f7g7");
    require_field(bare_six, "legal", "1");
    require_field(bare_six, "result", "1-0");
    require_field(bare_six, "termination", "checkmate");

    // --pgn from a custom non-startpos FEN must emit SetUp/FEN headers and mate result.
    const std::string pgn = run_replay_raw(
        replay_path, "--pgn fen \"7k/5Q2/5K2/8/8/8/8/8 w - - 0 1\" moves Qg7#");
    koi::test::require(pgn.find("[SetUp \"1\"]") != std::string::npos,
                       "custom FEN PGN export must include SetUp tag");
    koi::test::require(pgn.find("[FEN \"7k/5Q2/5K2/8/8/8/8/8 w - - 0 1\"]") != std::string::npos,
                       "custom FEN PGN export must include starting FEN tag");
    koi::test::require(pgn.find("[Result \"1-0\"]") != std::string::npos,
                       "checkmate PGN export must record 1-0 result");
    koi::test::require(pgn.find("1. Qg7# 1-0") != std::string::npos,
                       "checkmate PGN export must format mate SAN movetext");
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || argv[1] == nullptr) {
        std::cerr << "usage: koi_replay_tests <koi-replay-path>\n";
        return 2;
    }
    replay_path = std::filesystem::path(argv[1]);

    const std::vector<koi::test::TestCase> tests{
        {"startpos replay", test_startpos_replay},
        {"castling replay", test_castling_replay},
        {"en passant replay", test_en_passant_replay},
        {"promotion replay", test_promotion_replay},
        {"illegal move transaction", test_illegal_move_does_not_corrupt_state},
        {"checkmate classification", test_checkmate_classification},
        {"stalemate classification", test_stalemate_classification},
        {"rule draw classification", test_rule_draw_classification},
        {"repetition draw classification", test_repetition_draw_classification},
        {"stray move rejection", test_stray_move_is_rejected_without_moves_marker},
        {"SAN moves replay", test_san_moves_replay},
        {"PGN output and illegal PGN exit", test_pgn_output_and_illegal_pgn_exit},
        {"queenside castling underpromotion and EP pin",
         test_queenside_castling_underpromotion_and_ep_pin},
        {"CLI flags and invalid FEN rejection", test_cli_flags_and_invalid_fen_rejection},
        {"bare FEN and custom FEN PGN export", test_bare_fen_and_custom_fen_pgn_export},
    };
    return koi::test::run_tests(tests, argc, argv);
}
