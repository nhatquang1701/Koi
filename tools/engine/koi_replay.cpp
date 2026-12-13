#include <cstddef>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "koi/detail/uci_support.hpp"
#include "koi/game_state.hpp"

#ifndef KOI_ENGINE_BUILD_VERSION
#define KOI_ENGINE_BUILD_VERSION "1.2.0"
#endif
#ifndef KOI_ENGINE_BUILD_COMMIT
#define KOI_ENGINE_BUILD_COMMIT "unknown"
#endif

namespace {

constexpr std::string_view kUsage =
    "usage: koi-replay [--pgn] <startpos|fen 4-or-6-field-fen> [moves <uci|san>...]\n";

struct ReplayResult {
    std::string_view result = "*";
    std::string_view termination = "ongoing";
};

std::string join_arguments(const std::span<char* const> arguments) {
    std::string joined;
    for (const char* argument : arguments) {
        if (!joined.empty()) {
            joined += ' ';
        }
        joined += argument;
    }
    return joined;
}

ReplayResult classify(const koi::GameState& state) {
    if (!state.has_legal_move()) {
        if (state.in_check()) {
            return {state.side_to_move() == koi::Color::white ? "0-1" : "1-0", "checkmate"};
        }
        return {"1/2-1/2", "stalemate"};
    }
    if (state.is_draw_by_rule()) {
        return {"1/2-1/2", "rule draw"};
    }
    return {};
}

void print_result(bool legal, const ReplayResult& result, const koi::GameState& state) {
    std::cout << "legal " << (legal ? 1 : 0) << '\n';
    std::cout << "result " << result.result << '\n';
    std::cout << "termination " << result.termination << '\n';
    std::cout << "fen " << state.fen() << '\n';
}

int usage() {
    std::cerr << kUsage;
    return 2;
}

} // namespace

int main(int argument_count, char* arguments[]) {
    if (argument_count < 2) {
        return usage();
    }

    bool emit_pgn = false;
    int arg_start = 1;
    while (arg_start < argument_count) {
        const std::string_view token(arguments[arg_start]);
        if (token == "-h" || token == "--help") {
            std::cout << kUsage;
            return 0;
        }
        if (token == "-v" || token == "--version") {
            std::cout << "koi-replay " << KOI_ENGINE_BUILD_VERSION << " (" << KOI_ENGINE_BUILD_COMMIT << ")\n";
            return 0;
        }
        if (token == "--pgn") {
            emit_pgn = true;
            ++arg_start;
            continue;
        }
        if (token.starts_with('-')) {
            std::cerr << "koi-replay: unknown option '" << token << "'\n" << kUsage;
            return 2;
        }
        break;
    }
    if (arg_start >= argument_count) {
        return usage();
    }

    int move_start = argument_count;
    for (int index = arg_start; index < argument_count; ++index) {
        if (std::string_view(arguments[index]) == "moves") {
            move_start = index;
            break;
        }
    }

    koi::GameState state;
    const std::string_view position = arguments[arg_start];
    if (position == "startpos") {
        if ((move_start == argument_count && argument_count != arg_start + 1) ||
            (move_start != argument_count && move_start != arg_start + 1)) {
            return usage();
        }
    } else {
        const int fen_start = position == "fen" ? arg_start + 1 : arg_start;
        if (fen_start >= move_start) {
            return usage();
        }
        std::string fen = join_arguments(
            std::span<char* const>(arguments + fen_start,
                                   static_cast<std::size_t>(move_start - fen_start)));
        const std::size_t field_count = koi::detail::split_ascii_tokens(fen).size();
        if (field_count != 4 && field_count != 6) {
            return usage();
        }
        if (field_count == 4) {
            fen += " 0 1";
        }
        const auto parsed = koi::GameState::from_fen(fen);
        if (!parsed) {
            std::cerr << "invalid FEN\n";
            return 2;
        }
        state = *parsed;
    }

    const koi::GameState origin = state;
    state.detach_mirror();
    std::vector<koi::Move> played_moves;
    bool legal = true;
    std::string illegal_token;
    if (move_start != argument_count) {
        for (int index = move_start + 1; index < argument_count; ++index) {
            const auto move = koi::detail::parse_move_uci_or_san(state, arguments[index]);
            if (!move || !state.make_move(*move)) {
                legal = false;
                illegal_token = arguments[index];
                break;
            }
            played_moves.push_back(*move);
        }
    }

    if (emit_pgn) {
        if (!legal) {
            std::cerr << "illegal move: " << illegal_token << '\n';
            return 2;
        }
        std::cout << koi::detail::format_pgn(origin, played_moves);
        return 0;
    }

    ReplayResult result = classify(state);
    if (!legal) {
        result.termination = "illegal move";
    }
    print_result(legal, result, state);
    return 0;
}
