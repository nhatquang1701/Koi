#include <array>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "cli_support.hpp"
#include "koi/detail/cli_flag.hpp"
#include "koi/detail/env_var.hpp"
#include "koi/detail/path_utf8.hpp"
#include "koi_test_support.hpp"

namespace {

constexpr std::array<const char*, 38> kCliEnvVars = {
    "KOI_PROTOCOL",
    "KOI_CLI_HASH",
    "KOI_CLI_THREADS",
    "KOI_EVALUATOR",
    "KOI_NNUE_PATH",
    "KOI_NNUE_AUTODETECT",
    "KOI_CLI_COMMANDS",
    "KOI_CLI_COMPILER",
    "KOI_CLI_DISPLAY",
    "KOI_CLI_FEN_CMD",
    "KOI_CLI_EPD",
    "KOI_CLI_KEY",
    "KOI_CLI_MOVES",
    "KOI_CLI_MOVES_SAN",
    "KOI_CLI_HISTORY",
    "KOI_CLI_PGN",
    "KOI_CLI_FLIP",
    "KOI_CLI_BOOK",
    "KOI_CLI_TB",
    "KOI_CLI_NNUE_INFO",
    "KOI_CLI_NNUE_INFO_PATH",
    "KOI_CLI_BOOK_PATH",
    "KOI_CLI_SYZYGY_PATH",
    "KOI_CLI_SEE_MOVE",
    "KOI_CLI_FEN",
    "KOI_CLI_EVAL",
    "KOI_CLI_OPTIONS",
    "KOI_CLI_EVAL_FEN",
    "KOI_CLI_PERFT",
    "KOI_CLI_PERFT_SUITE",
    "KOI_CLI_PERFT_FEN",
    "KOI_BENCH_DEPTH",
    "KOI_BENCH_HASH",
    "KOI_BENCH_THREADS",
    "KOI_SPEEDTEST",
    "KOI_SPEEDTEST_THREADS",
    "KOI_SPEEDTEST_HASH",
    "KOI_SPEEDTEST_SECONDS",
};

void set_or_unset_env(const char* name, const std::optional<std::string>& value) noexcept {
    if (value.has_value()) {
        koi::detail::set_env_var(name, *value);
    } else {
        koi::detail::unset_env_var(name);
    }
}

class ScopedCliEnvGuard final {
public:
    ScopedCliEnvGuard() {
        for (std::size_t idx = 0; idx < kCliEnvVars.size(); ++idx) {
            if (std::optional<std::string> current = koi::detail::read_env_var(kCliEnvVars[idx]);
                current.has_value()) {
                saved_[idx] = std::move(*current);
            }
        }
        clear_all();
    }

    ~ScopedCliEnvGuard() {
        for (std::size_t idx = 0; idx < kCliEnvVars.size(); ++idx) {
            set_or_unset_env(kCliEnvVars[idx], saved_[idx]);
        }
    }

    ScopedCliEnvGuard(const ScopedCliEnvGuard&) = delete;
    ScopedCliEnvGuard& operator=(const ScopedCliEnvGuard&) = delete;

    void clear_all() const noexcept {
        for (const char* name : kCliEnvVars) {
            set_or_unset_env(name, std::nullopt);
        }
    }

private:
    std::array<std::optional<std::string>, kCliEnvVars.size()> saved_;
};

class ScopedStreamCapture final {
public:
    explicit ScopedStreamCapture(std::ostream& stream)
        : stream_(stream), previous_(stream.rdbuf(buffer_.rdbuf())) {}

    ~ScopedStreamCapture() {
        stream_.rdbuf(previous_);
    }

    ScopedStreamCapture(const ScopedStreamCapture&) = delete;
    ScopedStreamCapture& operator=(const ScopedStreamCapture&) = delete;

    [[nodiscard]] std::string str() const {
        return buffer_.str();
    }

private:
    std::ostream& stream_;
    std::ostringstream buffer_;
    std::streambuf* previous_ = nullptr;
};

bool is_valid_protocol_stub(const std::string_view name) noexcept {
    return name == "uci" || name == "xboard";
}

std::optional<int> invoke_parse(const std::vector<std::string>& args, koi::cli::CliOptions& out) {
    std::vector<std::string> storage;
    storage.reserve(args.size() + 1);
    storage.emplace_back("koi");
    storage.insert(storage.end(), args.begin(), args.end());

    std::vector<char*> argv;
    argv.reserve(storage.size());
    for (std::string& arg : storage) {
        argv.push_back(arg.data());
    }
    return koi::cli::parse_cli_options(
        static_cast<int>(argv.size()), argv.data(), "2.0.0", "testsha", 10, 16, 1,
        &is_valid_protocol_stub, out);
}

void test_batch_script_builder() {
    const std::array<std::string, 4> normal_cmds{
        {"uci", "isready", "position startpos", "go depth 2"}};
    const std::string auto_terminated = koi::cli::build_command_batch_script(normal_cmds);
    koi::test::require(auto_terminated == "uci\nisready\nposition startpos\ngo depth 2\nwait\nquit\n",
                       "normal batch commands must auto-append wait and quit");

    const std::array<std::string, 2> quit_cmds{{"uci", "  quit  \r\n\n"}};
    const std::string explicit_quit = koi::cli::build_command_batch_script(quit_cmds);
    koi::test::require(explicit_quit == "uci\n  quit  \n",
                       "trailing quit must suppress duplicate wait/quit even with whitespace or CRLF");

    const std::array<std::string, 2> multiline_cmds{
        {"position startpos\r\ngo depth 1\r\n", "   "}};
    const std::string multiline = koi::cli::build_command_batch_script(multiline_cmds);
    koi::test::require(multiline == "position startpos\ngo depth 1\nwait\nquit\n",
                       "whitespace-only trailing entries must not hide the last command");

    const std::string empty_script = koi::cli::build_command_batch_script({});
    koi::test::require(empty_script == "wait\nquit\n",
                       "empty batch command span must still emit wait and quit");
}

void test_inline_cmd_parsing_and_env_roundtrip() {
    ScopedCliEnvGuard env;
    koi::cli::CliOptions options;

    const auto parsed =
        invoke_parse({"-c", "uci", "--cmd", "isready", "--cmd=go depth 1"}, options);
    koi::test::require(!parsed.has_value(), "valid -c/--cmd flags must continue engine startup");
    koi::test::require(options.commands.size() == 3 && options.commands[0] == "uci" &&
                           options.commands[1] == "isready" && options.commands[2] == "go depth 1",
                       "repeatable -c/--cmd/--cmd= must preserve command order");

    koi::cli::CliOptions reexec_options;
    const auto reexec = invoke_parse({}, reexec_options);
    koi::test::require(!reexec.has_value() && reexec_options.commands == options.commands,
                       "empty argv must restore KOI_CLI_COMMANDS after CPU selector re-exec");

    {
        env.clear_all();
        ScopedStreamCapture out(std::cout);
        koi::cli::CliOptions ver_opts;
        const auto exit_code = invoke_parse({"version"}, ver_opts);
        koi::test::require(exit_code == std::optional<int>(0) &&
                               out.str().find("Koi ") == 0,
                           "bare version subcommand must exit 0 with version banner");
    }
    {
        env.clear_all();
        ScopedStreamCapture out(std::cout);
        koi::cli::CliOptions help_opts;
        const auto exit_code = invoke_parse({"help"}, help_opts);
        koi::test::require(exit_code == std::optional<int>(0) &&
                               out.str().find("Usage: koi") != std::string::npos &&
                               out.str().find("history") != std::string::npos &&
                               out.str().find("pgn") != std::string::npos,
                           "bare help subcommand must exit 0 with usage summary");
    }

    for (const std::vector<std::string>& invalid : std::vector<std::vector<std::string>>{
             {"-c"},
             {"--cmd="},
             {"--cmd", ""},
         }) {
        env.clear_all();
        ScopedStreamCapture err(std::cerr);
        koi::cli::CliOptions bad_options;
        const auto exit_code = invoke_parse(invalid, bad_options);
        koi::test::require(exit_code == std::optional<int>(2),
                           "missing or empty -c/--cmd argument must exit 2");
        koi::test::require(err.str().find("missing command for --cmd") != std::string::npos,
                           "missing or empty --cmd error must explain why it failed");
    }

    for (const std::string_view subcommand :
         {"bench", "speedtest", "nnue", "eval", "options", "compiler", "fen", "pgn"}) {
        env.clear_all();
        ScopedStreamCapture err(std::cerr);
        koi::cli::CliOptions conflict_options;
        const auto exit_code = invoke_parse({"-c", "uci", std::string(subcommand)}, conflict_options);
        koi::test::require(exit_code == std::optional<int>(2),
                           "--cmd combined with a one-shot subcommand must exit 2");
        koi::test::require(err.str().find("cannot be combined") != std::string::npos,
                           "conflicting --cmd and one-shot subcommand must emit diagnostic");
    }
}

void test_evaluator_and_asset_flags() {
    ScopedCliEnvGuard env;

    koi::cli::CliOptions hce_options;
    koi::test::require(!invoke_parse({"--hce", "eval"}, hce_options).has_value() &&
                           hce_options.eval && koi::cli::hce_requested_from_environment(),
                       "--hce must enable HCE in the environment");

    koi::cli::CliOptions nnue_options;
    koi::test::require(!invoke_parse({"--nnue=/tmp/test.nnue", "eval"}, nnue_options).has_value() &&
                           nnue_options.eval && !koi::cli::hce_requested_from_environment(),
                       "--nnue= must override KOI_EVALUATOR=hce");
    const std::optional<std::string> env_nnue = koi::test::environment_value("KOI_NNUE_PATH");
    koi::test::require(env_nnue.has_value() && *env_nnue == "/tmp/test.nnue",
                       "--nnue= must export KOI_NNUE_PATH");

    {
        env.clear_all();
        ScopedStreamCapture err(std::cerr);
        koi::cli::CliOptions conflict;
        const auto exit_code = invoke_parse({"--hce", "--nnue", "/tmp/a.nnue"}, conflict);
        koi::test::require(exit_code == std::optional<int>(2) &&
                               err.str().find("cannot be combined") != std::string::npos,
                           "--hce and --nnue together must exit 2");
    }

    env.clear_all();
    koi::cli::CliOptions asset_options;
    koi::test::require(
        !invoke_parse({"--book", "/tmp/book.bin", "--syzygy=/tmp/tb", "tb"}, asset_options).has_value(),
        "--book and --syzygy= must parse cleanly");
    koi::test::require(asset_options.tb && asset_options.book_path == "/tmp/book.bin" &&
                           asset_options.syzygy_path == "/tmp/tb",
                       "asset options must store supplied paths");
    koi::cli::CliOptions asset_reexec;
    koi::test::require(!invoke_parse({}, asset_reexec).has_value() && asset_reexec.tb &&
                           asset_reexec.book_path == "/tmp/book.bin" &&
                           asset_reexec.syzygy_path == "/tmp/tb",
                       "asset options and tb flag must roundtrip across env");

    env.clear_all();
    koi::cli::CliOptions nnue_default;
    koi::test::require(!invoke_parse({"nnue"}, nnue_default).has_value() &&
                           nnue_default.nnue_info && !nnue_default.nnue_info_path.has_value(),
                       "nnue without path must enable nnue_info discovery");
    env.clear_all();
    koi::cli::CliOptions nnue_explicit;
    koi::test::require(!invoke_parse({"nnue", "/tmp/model.nnue"}, nnue_explicit).has_value() &&
                           nnue_explicit.nnue_info &&
                           nnue_explicit.nnue_info_path == "/tmp/model.nnue",
                       "nnue <path> must store explicit target path");
    koi::cli::CliOptions nnue_reexec;
    koi::test::require(!invoke_parse({}, nnue_reexec).has_value() && nnue_reexec.nnue_info &&
                           nnue_reexec.nnue_info_path == "/tmp/model.nnue",
                       "KOI_CLI_NNUE_INFO* must roundtrip across empty argv");

    for (const std::string_view missing_flag : {"--nnue", "--book", "--syzygy="}) {
        env.clear_all();
        ScopedStreamCapture err(std::cerr);
        koi::cli::CliOptions missing_opts;
        const auto exit_code = invoke_parse({std::string(missing_flag)}, missing_opts);
        koi::test::require(exit_code == std::optional<int>(2) &&
                               err.str().find("missing path") != std::string::npos,
                           "missing asset path must exit 2");
    }

    env.clear_all();
    koi::cli::CliOptions runtime_opts;
    koi::test::require(
        !invoke_parse({"--hash", "64", "--threads", "1", "options"}, runtime_opts).has_value() &&
            runtime_opts.initial_hash_mb == std::optional<std::size_t>(64) &&
            runtime_opts.initial_threads == std::optional<std::size_t>(1) &&
            runtime_opts.options,
        "--hash and --threads must parse and combine with options");
    koi::cli::CliOptions runtime_reexec;
    koi::test::require(!invoke_parse({}, runtime_reexec).has_value() &&
                           runtime_reexec.initial_hash_mb == std::optional<std::size_t>(64) &&
                           runtime_reexec.initial_threads == std::optional<std::size_t>(1),
                       "KOI_CLI_HASH and KOI_CLI_THREADS must roundtrip across empty argv");

    env.clear_all();
    koi::cli::CliOptions inline_runtime;
    koi::test::require(
        !invoke_parse({"--hash=128", "--threads=1", "-c", "go depth 1"}, inline_runtime)
             .has_value() &&
            inline_runtime.initial_hash_mb == std::optional<std::size_t>(128) &&
            inline_runtime.initial_threads == std::optional<std::size_t>(1) &&
            inline_runtime.commands.size() == 1,
        "--hash= and --threads= inline forms must parse cleanly and combine with -c");

    for (const std::vector<std::string>& bad : std::vector<std::vector<std::string>>{
             {"--hash"},
             {"--hash="},
             {"--hash=0"},
             {"--hash=99999"},
             {"--threads"},
             {"--threads="},
             {"--threads=0"},
             {"--threads=abc"},
             {"--engine-json", "--hash", "0"},
         }) {
        env.clear_all();
        ScopedStreamCapture err(std::cerr);
        koi::cli::CliOptions invalid_runtime;
        const auto exit_code = invoke_parse(bad, invalid_runtime);
        koi::test::require(exit_code == std::optional<int>(2) && !err.str().empty(),
                           "missing or out-of-range --hash/--threads must exit 2");
    }

    {
        env.clear_all();
        ScopedStreamCapture out(std::cout);
        koi::cli::CliOptions json_opts;
        const auto exit_code = invoke_parse({"--engine-json"}, json_opts);
        const std::string printed = out.str();
        koi::test::require(exit_code == std::optional<int>(0) &&
                               printed.find("\"Threads\", \"value\": 1") != std::string::npos &&
                               printed.find("\"Hash\", \"value\": 512") != std::string::npos,
                           "bare --engine-json must default to Threads=1 and Hash=512");
    }
    {
        env.clear_all();
        ScopedStreamCapture out(std::cout);
        koi::cli::CliOptions json_opts;
        const auto exit_code =
            invoke_parse({"--threads", "1", "--hash", "256", "--engine-json"}, json_opts);
        const std::string printed = out.str();
        koi::test::require(exit_code == std::optional<int>(0) &&
                               printed.find("\"Threads\", \"value\": 1") != std::string::npos &&
                               printed.find("\"Hash\", \"value\": 256") != std::string::npos,
                           "--threads and --hash before --engine-json must override JSON settings");
    }
    {
        env.clear_all();
        ScopedStreamCapture out(std::cout);
        koi::cli::CliOptions json_opts;
        const auto exit_code =
            invoke_parse({"--engine-json", "--hash=128", "--threads=1"}, json_opts);
        const std::string printed = out.str();
        koi::test::require(exit_code == std::optional<int>(0) &&
                               printed.find("\"Threads\", \"value\": 1") != std::string::npos &&
                               printed.find("\"Hash\", \"value\": 128") != std::string::npos,
                           "--hash= and --threads= after --engine-json must override JSON settings");
    }
}

void test_unquoted_fen_and_inspection_subcommands() {
    ScopedCliEnvGuard env;

    koi::cli::CliOptions perft_opts;
    const auto perft_exit = invoke_parse(
        {"perft", "3", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR", "w", "KQkq", "-", "0", "1"},
        perft_opts);
    koi::test::require(!perft_exit.has_value() && perft_opts.perft_depth == 3 &&
                           perft_opts.perft_fen ==
                               "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                       "perft must join unquoted 6-field FEN including standalone '-' en passant");

    koi::cli::CliOptions see_opts;
    const auto see_exit = invoke_parse(
        {"see", "e2e4", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR", "w", "KQkq", "-", "0", "1"},
        see_opts);
    koi::test::require(!see_exit.has_value() && see_opts.see_move == "e2e4" &&
                           see_opts.inspect_fen ==
                               "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                       "see must preserve move and trailing unquoted FEN");

    for (const std::string_view cmd :
         {"d", "--display", "fen", "epd", "key", "moves", "flip", "book", "tb"}) {
        env.clear_all();
        koi::cli::CliOptions inspect_opts;
        const auto exit_code = invoke_parse({std::string(cmd), "8/8/8/8/8/8/4K3/4k3", "w", "-", "-", "0", "1"}, inspect_opts);
        koi::test::require(!exit_code.has_value() &&
                               inspect_opts.inspect_fen == "8/8/8/8/8/8/4K3/4k3 w - - 0 1",
                           "zero-network inspection subcommands must parse unquoted FENs");
    }

    {
        env.clear_all();
        koi::cli::CliOptions fen_opts;
        koi::test::require(!invoke_parse({"fen", "moves", "e2e4", "e7e5"}, fen_opts).has_value() &&
                               fen_opts.fen && fen_opts.inspect_fen == "moves e2e4 e7e5",
                           "fen subcommand must store trailing position spec");
        koi::cli::CliOptions fen_reexec;
        koi::test::require(!invoke_parse({}, fen_reexec).has_value() && fen_reexec.fen &&
                               fen_reexec.inspect_fen == "moves e2e4 e7e5",
                           "KOI_CLI_FEN_CMD and KOI_CLI_FEN must roundtrip across empty argv");
    }
    {
        env.clear_all();
        koi::cli::CliOptions epd_opts;
        koi::test::require(!invoke_parse({"epd", "moves", "e4", "e5", "Nf3"}, epd_opts)
                                .has_value() &&
                               epd_opts.epd && epd_opts.inspect_fen == "moves e4 e5 Nf3",
                           "epd subcommand must store trailing position spec");
        koi::cli::CliOptions epd_reexec;
        koi::test::require(!invoke_parse({}, epd_reexec).has_value() && epd_reexec.epd &&
                               epd_reexec.inspect_fen == "moves e4 e5 Nf3",
                           "KOI_CLI_EPD and KOI_CLI_FEN must roundtrip across empty argv");
        std::array<std::string, 1> storage{{"koi"}};
        std::array<char*, 1> argv{{storage[0].data()}};
        ScopedStreamCapture out(std::cout);
        const auto run_exit = koi::cli::run_zero_network_cli_command(
            epd_opts, static_cast<int>(argv.size()), argv.data(), "2.0.0", "testsha");
        koi::test::require(
            run_exit == std::optional<int>(0) &&
                out.str() ==
                    "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - hmvc 1; fmvn 2;\n",
            "zero-network epd command must emit standard EPD; got:\n" + out.str());
        env.clear_all();
        ScopedStreamCapture err(std::cerr);
        koi::cli::CliOptions conflict_opts;
        koi::test::require(
            invoke_parse({"-c", "uci", "epd"}, conflict_opts) == std::optional<int>(2) &&
                !err.str().empty(),
            "--cmd combined with epd must exit 2");
    }
    {
        env.clear_all();
        koi::cli::CliOptions san_moves_opts;
        koi::test::require(
            !invoke_parse({"moves", "--san", "moves", "e4", "e5"}, san_moves_opts).has_value() &&
                san_moves_opts.moves && san_moves_opts.moves_san &&
                san_moves_opts.inspect_fen == "moves e4 e5",
            "moves --san must set moves_san and preserve trailing position spec");
        koi::cli::CliOptions san_moves_reexec;
        koi::test::require(
            !invoke_parse({}, san_moves_reexec).has_value() && san_moves_reexec.moves &&
                san_moves_reexec.moves_san && san_moves_reexec.inspect_fen == "moves e4 e5",
            "KOI_CLI_MOVES_SAN must roundtrip across empty argv");
        std::array<std::string, 1> storage{{"koi"}};
        std::array<char*, 1> argv{{storage[0].data()}};
        ScopedStreamCapture out(std::cout);
        const auto run_exit = koi::cli::run_zero_network_cli_command(
            san_moves_opts, static_cast<int>(argv.size()), argv.data(), "2.0.0", "testsha");
        koi::test::require(run_exit == std::optional<int>(0) &&
                               out.str().find("Legal moves (29):") != std::string::npos &&
                               out.str().find(" Nf3 ") != std::string::npos &&
                               out.str().find(" Qh5 ") != std::string::npos,
                           "zero-network moves --san must list SAN moves; got:\n" + out.str());

        env.clear_all();
        koi::cli::CliOptions san_alias_opts;
        koi::test::require(
            !invoke_parse({"moves", "san", "moves", "e4", "e5"}, san_alias_opts).has_value() &&
                san_alias_opts.moves && san_alias_opts.moves_san &&
                san_alias_opts.inspect_fen == "moves e4 e5",
            "moves san alias must set moves_san and preserve trailing position spec");
    }
    {
        env.clear_all();
        koi::cli::CliOptions pgn_opts;
        koi::test::require(!invoke_parse({"pgn", "moves", "e2e4", "e7e5", "g1f3"}, pgn_opts)
                                .has_value() &&
                               pgn_opts.pgn && pgn_opts.inspect_fen == "moves e2e4 e7e5 g1f3",
                           "pgn subcommand must store trailing position spec");
        koi::cli::CliOptions pgn_reexec;
        koi::test::require(!invoke_parse({}, pgn_reexec).has_value() && pgn_reexec.pgn &&
                               pgn_reexec.inspect_fen == "moves e2e4 e7e5 g1f3",
                           "KOI_CLI_PGN and KOI_CLI_FEN must roundtrip across empty argv");
        std::array<std::string, 1> storage{{"koi"}};
        std::array<char*, 1> argv{{storage[0].data()}};
        ScopedStreamCapture out(std::cout);
        const auto run_exit = koi::cli::run_zero_network_cli_command(
            pgn_opts, static_cast<int>(argv.size()), argv.data(), "2.0.0", "testsha");
        koi::test::require(run_exit == std::optional<int>(0) &&
                               out.str().find("[Event \"Koi Session\"]\n") != std::string::npos &&
                               out.str().find("1. e4 e5 2. Nf3 *\n") != std::string::npos,
                           "zero-network pgn command must emit FIDE PGN; got:\n" + out.str());
    }
    {
        env.clear_all();
        koi::cli::CliOptions history_opts;
        koi::test::require(!invoke_parse({"history", "moves", "e4", "e5", "Nf3"}, history_opts)
                                .has_value() &&
                               history_opts.history &&
                               history_opts.inspect_fen == "moves e4 e5 Nf3",
                           "history subcommand must store trailing position spec");
        koi::cli::CliOptions history_reexec;
        koi::test::require(!invoke_parse({}, history_reexec).has_value() &&
                               history_reexec.history &&
                               history_reexec.inspect_fen == "moves e4 e5 Nf3",
                           "KOI_CLI_HISTORY and KOI_CLI_FEN must roundtrip across empty argv");
        std::array<std::string, 1> storage{{"koi"}};
        std::array<char*, 1> argv{{storage[0].data()}};
        ScopedStreamCapture out(std::cout);
        const auto run_exit = koi::cli::run_zero_network_cli_command(
            history_opts, static_cast<int>(argv.size()), argv.data(), "2.0.0", "testsha");
        koi::test::require(run_exit == std::optional<int>(0) &&
                               out.str().find("Origin  : startpos\n") != std::string::npos &&
                               out.str().find("Moves   : e2e4 e7e5 g1f3\n") != std::string::npos &&
                               out.str().find("SAN     : 1. e4 e5 2. Nf3\n") != std::string::npos,
                           "zero-network history command must emit formatted history; got:\n" +
                               out.str());
    }

    for (const std::vector<std::string>& bad : std::vector<std::vector<std::string>>{
             {"perft"},
             {"perft", "0"},
             {"perft", "11"},
             {"perft", "--suite", "startpos"},
             {"-c", "uci", "perft", "--suite"},
             {"-c", "uci", "history"},
             {"see"},
         }) {
        env.clear_all();
        ScopedStreamCapture err(std::cerr);
        koi::cli::CliOptions bad_opts;
        koi::test::require(invoke_parse(bad, bad_opts) == std::optional<int>(2) && !err.str().empty(),
                           "invalid perft or incomplete see command must exit 2 with diagnostic");
    }

    {
        env.clear_all();
        koi::cli::CliOptions suite_opts;
        koi::test::require(!invoke_parse({"perft", "--suite"}, suite_opts).has_value() &&
                               suite_opts.perft_suite && !suite_opts.perft_depth.has_value(),
                           "perft --suite must set perft_suite without perft_depth");
        koi::cli::CliOptions suite_reexec;
        koi::test::require(!invoke_parse({}, suite_reexec).has_value() &&
                               suite_reexec.perft_suite,
                           "KOI_CLI_PERFT_SUITE must roundtrip across empty argv");
        env.clear_all();
        koi::cli::CliOptions suite_alias;
        koi::test::require(!invoke_parse({"perft", "suite"}, suite_alias).has_value() &&
                               suite_alias.perft_suite,
                           "perft suite alias must set perft_suite");
    }
}

void test_bench_and_protocol_bounds() {
    ScopedCliEnvGuard env;

    koi::cli::CliOptions bench_opts;
    koi::test::require(!invoke_parse({"bench", "6", "32", "2"}, bench_opts).has_value() &&
                           bench_opts.bench_depth == 6 && bench_opts.bench_hash_mb == 32 &&
                           bench_opts.bench_threads == 2,
                       "bench depth, hash, and threads must parse explicitly");

    koi::cli::CliOptions reexec_bench;
    koi::test::require(!invoke_parse({}, reexec_bench).has_value() &&
                           reexec_bench.bench_depth == 6 && reexec_bench.bench_hash_mb == 32 &&
                           reexec_bench.bench_threads == 2,
                       "KOI_BENCH_* variables must roundtrip across empty argv");

    env.clear_all();
    koi::cli::CliOptions speed_opts;
    koi::test::require(!invoke_parse({"speedtest", "1", "32", "5"}, speed_opts).has_value() &&
                           speed_opts.speedtest && speed_opts.speedtest_threads == 1 &&
                           speed_opts.speedtest_hash_mb == 32 && speed_opts.speedtest_seconds == 5,
                       "speedtest threads, hash, and seconds must parse explicitly");

    koi::cli::CliOptions reexec_speed;
    koi::test::require(!invoke_parse({}, reexec_speed).has_value() && reexec_speed.speedtest &&
                           reexec_speed.speedtest_threads == 1 &&
                           reexec_speed.speedtest_hash_mb == 32 &&
                           reexec_speed.speedtest_seconds == 5,
                       "KOI_SPEEDTEST* variables must roundtrip across empty argv");

    env.clear_all();
    koi::cli::CliOptions flag_bench_opts;
    koi::test::require(
        !invoke_parse({"--hash", "64", "--threads", "1", "bench", "4"}, flag_bench_opts)
             .has_value() &&
            flag_bench_opts.bench_depth == 4 && flag_bench_opts.bench_hash_mb == 64 &&
            flag_bench_opts.bench_threads == 1,
        "--hash and --threads must populate omitted bench positional arguments");
    koi::cli::CliOptions flag_bench_reexec;
    koi::test::require(!invoke_parse({}, flag_bench_reexec).has_value() &&
                           flag_bench_reexec.bench_depth == 4 &&
                           flag_bench_reexec.bench_hash_mb == 64 &&
                           flag_bench_reexec.bench_threads == 1,
                       "--hash/--threads fallback for bench must roundtrip across empty argv");

    env.clear_all();
    koi::cli::CliOptions pos_bench_opts;
    koi::test::require(
        !invoke_parse({"--hash", "64", "bench", "4", "32", "1"}, pos_bench_opts).has_value() &&
            pos_bench_opts.bench_depth == 4 && pos_bench_opts.bench_hash_mb == 32 &&
            pos_bench_opts.bench_threads == 1,
        "explicit positional bench hash must override --hash");
    koi::cli::CliOptions pos_bench_reexec;
    koi::test::require(!invoke_parse({}, pos_bench_reexec).has_value() &&
                           pos_bench_reexec.bench_hash_mb == 32,
                       "positional bench hash override must survive empty-argv re-exec");

    env.clear_all();
    koi::cli::CliOptions flag_speed_opts;
    koi::test::require(
        !invoke_parse({"--hash=32", "--threads=1", "speedtest"}, flag_speed_opts).has_value() &&
            flag_speed_opts.speedtest && flag_speed_opts.speedtest_hash_mb == 32 &&
            flag_speed_opts.speedtest_threads == 1,
        "--hash= and --threads= must populate omitted speedtest positional arguments");
    koi::cli::CliOptions flag_speed_reexec;
    koi::test::require(!invoke_parse({}, flag_speed_reexec).has_value() &&
                           flag_speed_reexec.speedtest &&
                           flag_speed_reexec.speedtest_hash_mb == 32 &&
                           flag_speed_reexec.speedtest_threads == 1,
                       "--hash/--threads fallback for speedtest must roundtrip across empty argv");

    env.clear_all();
    koi::cli::CliOptions pos_speed_opts;
    koi::test::require(
        !invoke_parse({"--hash=64", "speedtest", "1", "16", "2"}, pos_speed_opts).has_value() &&
            pos_speed_opts.speedtest && pos_speed_opts.speedtest_hash_mb == 16 &&
            pos_speed_opts.speedtest_threads == 1 && pos_speed_opts.speedtest_seconds == 2,
        "explicit positional speedtest hash must override --hash=");
    koi::cli::CliOptions pos_speed_reexec;
    koi::test::require(!invoke_parse({}, pos_speed_reexec).has_value() &&
                           pos_speed_reexec.speedtest_hash_mb == 16,
                       "positional speedtest hash override must survive empty-argv re-exec");

    env.clear_all();
    koi::cli::CliOptions opt_flags;
    koi::test::require(!invoke_parse({"--options"}, opt_flags).has_value() && opt_flags.options,
                       "--options must enable options readout");
    koi::cli::CliOptions reexec_opts;
    koi::test::require(!invoke_parse({}, reexec_opts).has_value() && reexec_opts.options,
                       "KOI_CLI_OPTIONS must roundtrip across empty argv");

    env.clear_all();
    koi::cli::CliOptions proto_opts;
    koi::test::require(!invoke_parse({"--protocol=xboard"}, proto_opts).has_value() &&
                           proto_opts.initial_protocol == "xboard",
                       "--protocol=xboard must set initial protocol");
    koi::cli::CliOptions proto_reexec;
    koi::test::require(!invoke_parse({}, proto_reexec).has_value() &&
                           proto_reexec.initial_protocol == "xboard",
                       "KOI_PROTOCOL must roundtrip across empty argv");

    for (const std::vector<std::string>& bad : std::vector<std::vector<std::string>>{
             {"bench", "65"},
             {"bench", "4", "4097"},
             {"bench", "4", "16", "0"},
             {"speedtest", "0"},
             {"speedtest", "1", "4097"},
             {"speedtest", "1", "16", "61"},
             {"--protocol", "invalid"},
             {"--unknown-flag"},
         }) {
        env.clear_all();
        ScopedStreamCapture err(std::cerr);
        koi::cli::CliOptions bad_opts;
        koi::test::require(invoke_parse(bad, bad_opts) == std::optional<int>(2) && !err.str().empty(),
                           "out-of-range bench arguments, unknown protocols, and unknown flags must exit 2");
    }
}

void test_boot_nnue_path_resolution() {
    ScopedCliEnvGuard env;
    koi::test::TempDirectory scratch;
    const std::filesystem::path discovered_net = scratch.file("koi.nnue");
    {
        std::ofstream out(discovered_net, std::ios::binary);
        out << "dummy";
    }

    set_or_unset_env("KOI_NNUE_PATH", "from-env.nnue");
    const auto explicit_res =
        koi::cli::resolve_boot_nnue_path(scratch.path(), std::optional<std::string>{"from-arg.nnue"});
    koi::test::require(explicit_res.path == std::filesystem::path("from-arg.nnue") &&
                           !explicit_res.autodiscovered,
                       "explicit override must win over KOI_NNUE_PATH without autodiscovery flag");

    const auto env_res = koi::cli::resolve_boot_nnue_path(scratch.path());
    koi::test::require(env_res.path == std::filesystem::path("from-env.nnue") &&
                           !env_res.autodiscovered,
                       "KOI_NNUE_PATH must win over autodiscovery without autodiscovery flag");

    env.clear_all();
    set_or_unset_env("KOI_NNUE_AUTODETECT", "0");
    const auto disabled_res = koi::cli::resolve_boot_nnue_path(scratch.path());
    koi::test::require(disabled_res.path.empty() && !disabled_res.autodiscovered,
                       "KOI_NNUE_AUTODETECT=0 must suppress boot-time network discovery");

    env.clear_all();
    const auto auto_res = koi::cli::resolve_boot_nnue_path(scratch.path());
    koi::test::require(auto_res.path == discovered_net && auto_res.autodiscovered,
                       "discoverable koi.nnue must resolve with autodiscovered=true");
}

void test_long_and_short_cli_flag_aliases() {
    ScopedCliEnvGuard env;

    for (const std::string_view flag : {"-v", "--version"}) {
        env.clear_all();
        ScopedStreamCapture out(std::cout);
        koi::cli::CliOptions opts;
        const auto exit_code = invoke_parse({std::string(flag)}, opts);
        koi::test::require(exit_code == std::optional<int>(0) &&
                               out.str().find("Koi 2.0.0") != std::string::npos,
                           "-v/--version must exit 0 with version banner");
    }

    for (const std::string_view flag : {"-h", "--help"}) {
        env.clear_all();
        ScopedStreamCapture out(std::cout);
        koi::cli::CliOptions opts;
        const auto exit_code = invoke_parse({std::string(flag)}, opts);
        koi::test::require(exit_code == std::optional<int>(0) &&
                               out.str().find("Usage: koi") != std::string::npos,
                           "-h/--help must exit 0 with usage help");
    }

    {
        env.clear_all();
        koi::cli::CliOptions opts;
        const auto exit_code = invoke_parse({"--bench", "8", "32", "2"}, opts);
        koi::test::require(!exit_code.has_value() &&
                               opts.bench_depth == std::optional<int>(8) &&
                               opts.bench_hash_mb == 32 &&
                               opts.bench_threads == 2,
                           "--bench alias must parse depth, hash, and threads");
    }

    {
        env.clear_all();
        koi::cli::CliOptions opts;
        const auto exit_code = invoke_parse({"--speedtest", "2", "64", "4"}, opts);
        koi::test::require(!exit_code.has_value() && opts.speedtest &&
                               opts.speedtest_threads == 2 && opts.speedtest_hash_mb == 64 &&
                               opts.speedtest_seconds == 4,
                           "--speedtest alias must parse threads, hash, and seconds");
    }

    {
        env.clear_all();
        koi::cli::CliOptions opts;
        const auto exit_code = invoke_parse({"--compiler"}, opts);
        koi::test::require(!exit_code.has_value() && opts.compiler,
                           "--compiler alias must enable compiler info mode");
    }

    {
        env.clear_all();
        koi::cli::CliOptions opts;
        const auto exit_code = invoke_parse({"--eval", "startpos"}, opts);
        koi::test::require(!exit_code.has_value() && opts.eval &&
                               opts.eval_fen == std::optional<std::string>{"startpos"},
                           "--eval alias must capture optional position argument");
    }
}

void test_zero_network_cli_error_paths_and_env_commands() {
    ScopedCliEnvGuard env;
    koi::test::TempDirectory scratch;
    const std::string fake_exe = koi::detail::path_to_utf8(scratch.path() / "koi");
    std::array<std::string, 1> storage{{fake_exe}};
    std::array<char*, 1> argv{{storage[0].data()}};

    const auto run_zero = [&](const koi::cli::CliOptions& opts) {
        return koi::cli::run_zero_network_cli_command(
            opts, static_cast<int>(argv.size()), argv.data(), "2.0.0", "testsha");
    };

    // Invalid FEN in inspect / see / book / tb / perft must exit 2 with stderr.
    {
        koi::cli::CliOptions bad_fen;
        bad_fen.fen = true;
        bad_fen.inspect_fen = "not-a-valid-fen";
        ScopedStreamCapture err(std::cerr);
        koi::test::require(run_zero(bad_fen) == std::optional<int>(2) && !err.str().empty(),
                           "invalid FEN in zero-network fen command must exit 2 with diagnostic");
    }
    {
        koi::cli::CliOptions bad_flip;
        bad_flip.flip = true;
        // White king is in check; flipping side to move is illegal.
        bad_flip.inspect_fen = "4k3/8/8/8/8/8/4r3/4K3 w - - 0 1";
        ScopedStreamCapture err(std::cerr);
        koi::test::require(run_zero(bad_flip) == std::optional<int>(2) &&
                               err.str().find("flip rejected") != std::string::npos,
                           "flip on a checked position must exit 2 with flip rejected diagnostic");
    }
    {
        koi::cli::CliOptions bad_see;
        bad_see.see_move = "e2e5";
        ScopedStreamCapture err(std::cerr);
        koi::test::require(run_zero(bad_see) == std::optional<int>(2) &&
                               err.str().find("illegal move") != std::string::npos,
                           "illegal move in see command must exit 2 with diagnostic");
    }
    {
        koi::cli::CliOptions missing_book;
        missing_book.book = true;
        missing_book.book_path = koi::detail::path_to_utf8(scratch.path() / "absent.bin");
        ScopedStreamCapture out(std::cout);
        koi::test::require(run_zero(missing_book) == std::optional<int>(0) &&
                               out.str().find("unavailable") != std::string::npos,
                           "book command with missing file must exit 0 and report unavailable");
    }
    {
        koi::cli::CliOptions missing_tb;
        missing_tb.tb = true;
        missing_tb.syzygy_path = koi::detail::path_to_utf8(scratch.path() / "absent-tb");
        ScopedStreamCapture out(std::cout);
        koi::test::require(run_zero(missing_tb) == std::optional<int>(0) &&
                               !out.str().empty(),
                           "tb command with missing directory must exit 0 with status output");
    }
    {
        env.clear_all();
        set_or_unset_env("KOI_NNUE_AUTODETECT", "0");
        koi::cli::CliOptions missing_nnue;
        missing_nnue.nnue_info = true;
        missing_nnue.nnue_info_path = koi::detail::path_to_utf8(scratch.path() / "absent.nnue");
        ScopedStreamCapture err(std::cerr);
        koi::test::require(run_zero(missing_nnue) == std::optional<int>(2) &&
                               err.str().find("invalid NNUE network") != std::string::npos,
                           "nnue command with missing file must exit 2 with diagnostic");
    }
    {
        env.clear_all();
        set_or_unset_env("KOI_NNUE_AUTODETECT", "0");
        koi::cli::CliOptions no_nnue;
        no_nnue.nnue_info = true;
        ScopedStreamCapture err(std::cerr);
        koi::test::require(run_zero(no_nnue) == std::optional<int>(2) &&
                               err.str().find("no NNUE network found") != std::string::npos,
                           "nnue command with discovery disabled and no path must exit 2");
    }

    // KOI_CLI_COMMANDS edge cases: leading/trailing empty lines and CRLF batch normalization.
    {
        env.clear_all();
        set_or_unset_env("KOI_CLI_COMMANDS", "\n\n  uci  \r\n\nisready\n");
        koi::cli::CliOptions restored;
        koi::test::require(!invoke_parse({}, restored).has_value() &&
                               restored.commands.size() == 2 &&
                               restored.commands[1] == "isready",
                           "KOI_CLI_COMMANDS must skip empty newline segments");
        const std::string script = koi::cli::build_command_batch_script(restored.commands);
        koi::test::require(script == "  uci  \nisready\nwait\nquit\n",
                           "batch script builder must strip CR and append wait/quit cleanly");
    }
    {
        env.clear_all();
        ScopedStreamCapture err(std::cerr);
        koi::cli::CliOptions conflict;
        koi::test::require(invoke_parse({"--nnue", "/tmp/x.nnue", "--hce"}, conflict) ==
                               std::optional<int>(2) &&
                               err.str().find("cannot be combined") != std::string::npos,
                           "--nnue followed by --hce must also reject the conflicting flags");
    }
}

void test_cli_flag_and_env_var_helpers() {
    using koi::detail::ValueFlagStatus;
    using koi::detail::consume_value_flag;

    auto make_argv = [](std::vector<std::string>& storage) {
        std::vector<char*> ptrs;
        ptrs.reserve(storage.size());
        for (std::string& item : storage) {
            ptrs.push_back(item.data());
        }
        return ptrs;
    };

    {
        std::vector<std::string> storage{"koi", "--hash", "64", "-c", "uci", "--book=book.bin",
                                         "--hash=", "--hash-extra=1", "--nnue", "", "--tail"};
        std::vector<char*> argv = make_argv(storage);
        const int argc = static_cast<int>(argv.size());
        std::string_view value;

        int idx = 1;
        koi::test::require(consume_value_flag(argv[idx], idx, argc, argv.data(), "--hash", value) ==
                               ValueFlagStatus::parsed &&
                               value == "64" && idx == 2,
                           "--flag value must parse and advance index");

        idx = 3;
        koi::test::require(consume_value_flag(argv[idx], idx, argc, argv.data(), "--cmd", "-c",
                                              value) == ValueFlagStatus::parsed &&
                               value == "uci" && idx == 4,
                           "short alias -c value must parse and advance index");

        idx = 5;
        koi::test::require(consume_value_flag(argv[idx], idx, argc, argv.data(), "--book", value) ==
                               ValueFlagStatus::parsed &&
                               value == "book.bin" && idx == 5,
                           "--flag=value must parse without advancing index");

        idx = 6;
        koi::test::require(consume_value_flag(argv[idx], idx, argc, argv.data(), "--hash", value) ==
                               ValueFlagStatus::missing_value &&
                               idx == 6,
                           "--flag= with empty RHS must report missing_value");

        idx = 7;
        koi::test::require(consume_value_flag(argv[idx], idx, argc, argv.data(), "--hash", value) ==
                               ValueFlagStatus::not_matched &&
                               idx == 7,
                           "prefix-colliding --hash-extra=1 must not match --hash");

        idx = 8;
        koi::test::require(consume_value_flag(argv[idx], idx, argc, argv.data(), "--nnue", value) ==
                               ValueFlagStatus::missing_value &&
                               idx == 8,
                           "--flag followed by empty argument must report missing_value");

        idx = 10;
        koi::test::require(consume_value_flag(argv[idx], idx, argc, argv.data(), "--tail", value) ==
                               ValueFlagStatus::missing_value &&
                               idx == 10,
                           "--flag at end of argv must report missing_value");
    }

    // detail::read_env_var / set_env_var / unset_env_var boundary checks.
    koi::detail::set_env_var(nullptr, "ignored");
    koi::detail::set_env_var("", "ignored");
    koi::detail::unset_env_var(nullptr);
    koi::detail::unset_env_var("");
    koi::test::require(!koi::detail::read_env_var(nullptr).has_value() &&
                           !koi::detail::read_env_var("").has_value(),
                       "read_env_var must return nullopt for null or empty names");
    {
        ScopedCliEnvGuard env;
        env.clear_all();
        koi::test::require(!koi::detail::read_env_var("KOI_CLI_HASH").has_value(),
                           "unset variable must return nullopt");
        koi::detail::set_env_var("KOI_CLI_HASH", "");
        koi::test::require(!koi::detail::read_env_var("KOI_CLI_HASH").has_value(),
                           "empty variable must return nullopt");
        koi::detail::set_env_var("KOI_CLI_HASH", "256");
        koi::test::require(koi::detail::read_env_var("KOI_CLI_HASH") == std::optional<std::string>("256"),
                           "non-empty variable must round-trip cleanly");
        koi::detail::unset_env_var("KOI_CLI_HASH");
        koi::test::require(!koi::detail::read_env_var("KOI_CLI_HASH").has_value(),
                           "unset_env_var must remove the variable");

        // UTF-8 Unicode paths (BMP + astral) must round-trip cleanly through
        // resolve_boot_nnue_path and environment variables.
        const std::string utf8_net =
            "caf\xC3\xA9/Nguy\xE1\xBB\x85n/koi-\xE2\x99\x94-\xF0\x9F\xA6\x80.nnue";
        const auto override_res =
            koi::cli::resolve_boot_nnue_path({}, std::optional<std::string>(utf8_net));
        koi::test::require(!override_res.autodiscovered &&
                               koi::detail::path_to_utf8(override_res.path) == utf8_net,
                           "explicit UTF-8 NNUE override must round-trip without codepage loss");
        koi::detail::set_env_var("KOI_NNUE_PATH", utf8_net);
        const auto env_res = koi::cli::resolve_boot_nnue_path({}, std::nullopt);
        koi::test::require(!env_res.autodiscovered &&
                               koi::detail::path_to_utf8(env_res.path) == utf8_net,
                           "UTF-8 KOI_NNUE_PATH must round-trip without codepage loss");
#if defined(_WIN32)
        // Simulate a Windows host setting a UTF-16 environment variable directly
        // (such as Python, PowerShell, or a GUI launcher) with characters outside
        // CP-1252. Legacy ANSI _dupenv_s would mangle these to '?'.
        koi::test::require(
            ::_wputenv_s(L"KOI_NNUE_PATH",
                         L"caf\u00E9/Nguy\u1EC5n/koi-\u2654-\U0001F980.nnue") == 0,
            "_wputenv_s must store UTF-16 Unicode environment value");
        const auto win_wide_env = koi::detail::read_env_var("KOI_NNUE_PATH");
        koi::test::require(win_wide_env == std::optional<std::string>(utf8_net),
                           "read_env_var must decode native Windows UTF-16 env vars to UTF-8");
        const auto win_wide_res = koi::cli::resolve_boot_nnue_path({}, std::nullopt);
        koi::test::require(!win_wide_res.autodiscovered &&
                               koi::detail::path_to_utf8(win_wide_res.path) == utf8_net,
                           "resolve_boot_nnue_path must preserve native Windows UTF-16 paths");
#endif
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<koi::test::TestCase> tests{
        {"Batch script builder", test_batch_script_builder},
        {"Inline -c/--cmd parsing and env roundtrip", test_inline_cmd_parsing_and_env_roundtrip},
        {"Evaluator and asset flags", test_evaluator_and_asset_flags},
        {"Unquoted FEN and inspection subcommands", test_unquoted_fen_and_inspection_subcommands},
        {"Bench and protocol bounds", test_bench_and_protocol_bounds},
        {"Boot NNUE path resolution", test_boot_nnue_path_resolution},
        {"Long and short CLI flag aliases", test_long_and_short_cli_flag_aliases},
        {"Zero-network CLI error paths and KOI_CLI_COMMANDS",
         test_zero_network_cli_error_paths_and_env_commands},
        {"CLI flag parser and env var helpers", test_cli_flag_and_env_var_helpers},
    };
    return koi::test::run_tests(tests, argc, argv);
}
