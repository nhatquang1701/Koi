#pragma once

#include <cstddef>
#include <expected>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "koi/game_state.hpp"
#include "koi/move.hpp"

namespace koi::detail {

struct ParsedPgnGame {
    std::size_t game_index = 1;
    std::string event;
    std::string white;
    std::string black;
    std::string result;
    GameState initial_position = GameState::startpos();
    std::vector<Move> moves;
};

[[nodiscard]] std::expected<std::vector<ParsedPgnGame>, std::string> parse_pgn_text(
    std::string_view pgn_text);

[[nodiscard]] std::expected<std::vector<ParsedPgnGame>, std::string> parse_pgn_file(
    const std::filesystem::path& path);

} // namespace koi::detail
