#include "koi/detail/pgn_reader.hpp"

#include <fstream>
#include <utility>

#include "koi/detail/uci_support.hpp"

namespace koi::detail {
namespace {

constexpr std::uintmax_t kMaxPgnFileBytes = 16ULL * 1024ULL * 1024ULL;

[[nodiscard]] constexpr bool is_space(const char ch) noexcept {
    return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '\v' || ch == '\f';
}

[[nodiscard]] constexpr bool is_digit(const char ch) noexcept {
    return ch >= '0' && ch <= '9';
}

[[nodiscard]] constexpr bool is_result_token(const std::string_view token) noexcept {
    return token == "1-0" || token == "0-1" || token == "1/2-1/2" || token == "*";
}

[[nodiscard]] constexpr bool is_pure_digits(const std::string_view text) noexcept {
    if (text.empty()) {
        return false;
    }
    for (const char ch : text) {
        if (!is_digit(ch)) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] constexpr std::string_view strip_leading_move_number(std::string_view token) noexcept {
    std::size_t digits = 0;
    while (digits < token.size() && is_digit(token[digits])) {
        ++digits;
    }
    if (digits > 0 && digits < token.size() && token[digits] == '.') {
        std::size_t after = digits;
        while (after < token.size() && token[after] == '.') {
            ++after;
        }
        return token.substr(after);
    }
    if (token.starts_with("...")) {
        return token.substr(3);
    }
    while (!token.empty() && token.front() == '.') {
        token.remove_prefix(1);
    }
    return token;
}

struct ActivePgnGame {
    ParsedPgnGame game{};
    GameState cursor = GameState::startpos();
    bool has_tags = false;
    bool has_moves = false;
};

[[nodiscard]] std::expected<void, std::string> parse_tag_pair(
    const std::string_view text, std::size_t& pos, ActivePgnGame& current,
    const std::size_t game_index) {
    // Skip '['
    ++pos;
    while (pos < text.size() && is_space(text[pos])) {
        ++pos;
    }
    const std::size_t key_start = pos;
    while (pos < text.size() && !is_space(text[pos]) && text[pos] != '"' && text[pos] != ']') {
        ++pos;
    }
    const std::string_view key = text.substr(key_start, pos - key_start);
    if (key.empty()) {
        return std::unexpected("malformed PGN tag header in game " + std::to_string(game_index));
    }
    while (pos < text.size() && is_space(text[pos])) {
        ++pos;
    }
    if (pos >= text.size() || text[pos] != '"') {
        return std::unexpected("malformed PGN tag value in game " + std::to_string(game_index));
    }
    ++pos;
    std::string value;
    bool closed_quote = false;
    while (pos < text.size()) {
        const char ch = text[pos++];
        if (ch == '\\' && pos < text.size()) {
            value.push_back(text[pos++]);
            continue;
        }
        if (ch == '"') {
            closed_quote = true;
            break;
        }
        value.push_back(ch);
    }
    if (!closed_quote) {
        return std::unexpected("unterminated PGN tag string in game " + std::to_string(game_index));
    }
    while (pos < text.size() && text[pos] != ']') {
        if (!is_space(text[pos])) {
            return std::unexpected("unexpected trailing characters in PGN tag in game " +
                                   std::to_string(game_index));
        }
        ++pos;
    }
    if (pos >= text.size() || text[pos] != ']') {
        return std::unexpected("unterminated PGN tag bracket in game " +
                               std::to_string(game_index));
    }
    ++pos;

    current.has_tags = true;
    if (equals_ignore_case(key, "Event")) {
        current.game.event = std::move(value);
    } else if (equals_ignore_case(key, "White")) {
        current.game.white = std::move(value);
    } else if (equals_ignore_case(key, "Black")) {
        current.game.black = std::move(value);
    } else if (equals_ignore_case(key, "Result")) {
        current.game.result = std::move(value);
    } else if (equals_ignore_case(key, "FEN")) {
        const auto parsed = GameState::from_fen(value);
        if (!parsed.has_value()) {
            return std::unexpected("invalid [FEN] tag in game " + std::to_string(game_index) +
                                   ": " + parsed.error().message);
        }
        current.game.initial_position = *parsed;
        current.cursor = *parsed;
        current.cursor.detach_mirror();
    }
    return {};
}

} // namespace

std::expected<std::vector<ParsedPgnGame>, std::string> parse_pgn_text(
    std::string_view pgn_text) {
    if (pgn_text.size() >= 3 &&
        static_cast<unsigned char>(pgn_text[0]) == 0xEFU &&
        static_cast<unsigned char>(pgn_text[1]) == 0xBBU &&
        static_cast<unsigned char>(pgn_text[2]) == 0xBFU) {
        pgn_text.remove_prefix(3);
    }

    std::vector<ParsedPgnGame> games;
    ActivePgnGame current;
    current.cursor.detach_mirror();
    current.game.game_index = 1;

    const auto finalize_current = [&]() {
        if (current.has_tags || current.has_moves) {
            games.push_back(std::move(current.game));
            current = ActivePgnGame{};
            current.cursor.detach_mirror();
            current.game.game_index = games.size() + 1;
        }
    };

    std::size_t pos = 0;
    bool at_line_start = true;
    while (pos < pgn_text.size()) {
        const char ch = pgn_text[pos];
        if (ch == '\n') {
            at_line_start = true;
            ++pos;
            continue;
        }
        if (is_space(ch)) {
            ++pos;
            continue;
        }
        if (ch == '%' && at_line_start) {
            while (pos < pgn_text.size() && pgn_text[pos] != '\n') {
                ++pos;
            }
            continue;
        }
        at_line_start = false;

        if (ch == ';') {
            while (pos < pgn_text.size() && pgn_text[pos] != '\n') {
                ++pos;
            }
            continue;
        }
        if (ch == '{') {
            ++pos;
            while (pos < pgn_text.size() && pgn_text[pos] != '}') {
                ++pos;
            }
            if (pos >= pgn_text.size()) {
                return std::unexpected(
                    "unterminated PGN comment in game " +
                    std::to_string(current.game.game_index));
            }
            ++pos;
            continue;
        }
        if (ch == '(') {
            int depth = 1;
            ++pos;
            while (pos < pgn_text.size() && depth > 0) {
                const char vc = pgn_text[pos++];
                if (vc == '{') {
                    while (pos < pgn_text.size() && pgn_text[pos] != '}') {
                        ++pos;
                    }
                    if (pos < pgn_text.size()) {
                        ++pos;
                    }
                } else if (vc == ';') {
                    while (pos < pgn_text.size() && pgn_text[pos] != '\n') {
                        ++pos;
                    }
                } else if (vc == '(') {
                    ++depth;
                } else if (vc == ')') {
                    --depth;
                }
            }
            if (depth != 0) {
                return std::unexpected(
                    "unterminated PGN variation in game " +
                    std::to_string(current.game.game_index));
            }
            continue;
        }
        if (ch == '[') {
            if (current.has_moves) {
                finalize_current();
            }
            if (auto parsed = parse_tag_pair(pgn_text, pos, current, current.game.game_index);
                !parsed) {
                return std::unexpected(parsed.error());
            }
            continue;
        }
        if (ch == '$') {
            ++pos;
            while (pos < pgn_text.size() && is_digit(pgn_text[pos])) {
                ++pos;
            }
            continue;
        }

        const std::size_t tok_start = pos;
        while (pos < pgn_text.size() && !is_space(pgn_text[pos]) &&
               pgn_text[pos] != '{' && pgn_text[pos] != '}' &&
               pgn_text[pos] != '(' && pgn_text[pos] != ')' &&
               pgn_text[pos] != '[' && pgn_text[pos] != ']' &&
               pgn_text[pos] != ';' && pgn_text[pos] != '$') {
            ++pos;
        }
        std::string_view token = pgn_text.substr(tok_start, pos - tok_start);
        if (token.empty()) {
            ++pos;
            continue;
        }
        if (is_result_token(token)) {
            if (current.game.result.empty()) {
                current.game.result = std::string(token);
            }
            finalize_current();
            continue;
        }

        token = strip_leading_move_number(token);
        if (token.empty() || is_pure_digits(token)) {
            continue;
        }
        while (!token.empty() && (token.back() == '!' || token.back() == '?')) {
            token.remove_suffix(1);
        }
        if (token.empty()) {
            continue;
        }
        if (is_result_token(token)) {
            if (current.game.result.empty()) {
                current.game.result = std::string(token);
            }
            finalize_current();
            continue;
        }

        const std::optional<Move> parsed_move = parse_move_uci_or_san(current.cursor, token);
        if (!parsed_move.has_value() || !current.cursor.make_move(*parsed_move)) {
            return std::unexpected(
                "illegal PGN move '" + std::string(token) + "' at ply " +
                std::to_string(current.game.moves.size()) + " in game " +
                std::to_string(current.game.game_index));
        }
        current.has_moves = true;
        current.game.moves.push_back(*parsed_move);
    }

    finalize_current();
    if (games.empty()) {
        return std::unexpected("PGN input contains no games");
    }
    return games;
}

namespace {

std::string path_to_utf8(const std::filesystem::path& path) {
    const std::u8string utf8 = path.u8string();
    return std::string(reinterpret_cast<const char*>(utf8.data()), utf8.size());
}

} // namespace

std::expected<std::vector<ParsedPgnGame>, std::string> parse_pgn_file(
    const std::filesystem::path& path) {
    if (path.empty()) {
        return std::unexpected("missing PGN file path");
    }
    const std::string display_path = path_to_utf8(path);
    std::error_code ec;
    const auto status = std::filesystem::status(path, ec);
    if (ec || !std::filesystem::exists(status) || !std::filesystem::is_regular_file(status)) {
        return std::unexpected("PGN file not found: '" + display_path + "'");
    }
    const std::uintmax_t file_size = std::filesystem::file_size(path, ec);
    if (ec || file_size > kMaxPgnFileBytes) {
        return std::unexpected("PGN file exceeds 16 MiB limit or cannot be sized: '" +
                               display_path + "'");
    }
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        return std::unexpected("unable to open PGN file: '" + display_path + "'");
    }
    std::string content(static_cast<std::size_t>(file_size), '\0');
    if (file_size > 0 &&
        !input.read(content.data(), static_cast<std::streamsize>(file_size))) {
        return std::unexpected("failed reading PGN file: '" + display_path + "'");
    }
    return parse_pgn_text(content);
}

} // namespace koi::detail
