#include "koi/detail/uci_support.hpp"

#include "koi/detail/uci_format_helpers.hpp"
#include "koi/detail/uci_option_table.hpp"
#include "koi/perft.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <istream>
#include <limits>
#include <utility>

namespace koi::detail {

namespace {

constexpr int kWdlScoreLimit = 1'000;

bool parse_int64_token(const std::string_view value, std::int64_t& parsed) noexcept {
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), parsed);
    return error == std::errc{} && end == value.data() + value.size();
}

bool parse_milliseconds(const std::string_view value, std::chrono::milliseconds& duration) {
    std::uint64_t parsed = 0;
    using Rep = std::chrono::milliseconds::rep;
    if (!parse_uint64(value, parsed) ||
        parsed > static_cast<std::uint64_t>(std::numeric_limits<Rep>::max())) {
        return false;
    }
    duration = std::chrono::milliseconds{static_cast<Rep>(parsed)};
    return true;
}

struct GoClockTokens {
    std::optional<std::chrono::milliseconds> white_time;
    std::optional<std::chrono::milliseconds> black_time;
    std::optional<std::chrono::milliseconds> white_increment;
    std::optional<std::chrono::milliseconds> black_increment;
};

void parse_go_searchmoves(const std::vector<std::string_view>& tokens, std::size_t& index,
                          SearchLimits& limits) {
    limits.search_moves_specified = true;
    ++index;
    while (index < tokens.size()) {
        const auto move = Move::parse_uci(tokens[index]);
        if (!move.has_value()) {
            break;
        }
        limits.search_moves.push_back(*move);
        ++index;
    }
    if (index < tokens.size()) {
        --index;
    }
}

bool apply_go_value_token(const std::string_view token, const std::string_view value,
                          SearchLimits& limits, GoClockTokens& clocks) {
    const auto parse_bounded_uint = [value](const std::uint64_t minimum,
                                            const std::uint64_t maximum)
        -> std::optional<std::uint64_t> {
        std::uint64_t parsed = 0;
        if (!parse_uint64(value, parsed) || parsed < minimum || parsed > maximum) {
            return std::nullopt;
        }
        return parsed;
    };
    const auto parse_ms = [value]() -> std::optional<std::chrono::milliseconds> {
        std::chrono::milliseconds parsed{};
        if (!parse_milliseconds(value, parsed)) {
            return std::nullopt;
        }
        return parsed;
    };

    if (token == "depth") {
        if (const auto parsed = parse_bounded_uint(
                1, static_cast<std::uint64_t>(std::numeric_limits<int>::max()));
            parsed.has_value()) {
            limits.depth = static_cast<int>(*parsed);
        }
        return true;
    }
    if (token == "mate") {
        if (const auto parsed = parse_bounded_uint(1, 64); parsed.has_value()) {
            limits.mate = static_cast<int>(*parsed);
        }
        return true;
    }
    if (token == "perft") {
        // Perft is a debugging command; the cap keeps a typo from asking for an
        // astronomically long walk.
        if (const auto parsed = parse_bounded_uint(1, 10); parsed.has_value()) {
            limits.perft = static_cast<int>(*parsed);
        }
        return true;
    }
    if (token == "nodes") {
        if (const auto parsed = parse_bounded_uint(0, std::numeric_limits<std::uint64_t>::max());
            parsed.has_value()) {
            limits.nodes = *parsed;
        }
        return true;
    }
    if (token == "movestogo") {
        if (const auto parsed = parse_bounded_uint(
                1, static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()));
            parsed.has_value()) {
            limits.moves_to_go = static_cast<std::uint32_t>(*parsed);
        }
        return true;
    }
    if (token == "movetime") {
        if (const auto parsed = parse_ms(); parsed.has_value()) {
            limits.movetime = *parsed;
        }
        return true;
    }
    if (token == "wtime") {
        if (const auto parsed = parse_ms(); parsed.has_value()) {
            clocks.white_time = *parsed;
        }
        return true;
    }
    if (token == "btime") {
        if (const auto parsed = parse_ms(); parsed.has_value()) {
            clocks.black_time = *parsed;
        }
        return true;
    }
    if (token == "winc") {
        if (const auto parsed = parse_ms(); parsed.has_value()) {
            clocks.white_increment = *parsed;
        }
        return true;
    }
    if (token == "binc") {
        if (const auto parsed = parse_ms(); parsed.has_value()) {
            clocks.black_increment = *parsed;
        }
        return true;
    }
    return false;
}

} // namespace

std::string_view trim_ascii(std::string_view value) noexcept {
    while (!value.empty() && is_ascii_space(value.front())) {
        value.remove_prefix(1);
    }
    while (!value.empty() && is_ascii_space(value.back())) {
        value.remove_suffix(1);
    }
    return value;
}

BoundedLineRead read_bounded_protocol_line(std::istream& input, std::string& line,
                                           const std::size_t limit, bool& truncated) {
    line.clear();
    truncated = false;
    bool any = false;
    const int eof = std::char_traits<char>::eof();
    for (int character = input.get(); character != eof; character = input.get()) {
        any = true;
        if (character == '\n') {
            return BoundedLineRead::line;
        }
        if (line.size() < limit) {
            line.push_back(static_cast<char>(character));
        } else {
            truncated = true;
        }
    }
    return any ? BoundedLineRead::line : BoundedLineRead::eof;
}

const char* hash_status_name(const HashResizeStatus status) noexcept {
    switch (status) {
    case HashResizeStatus::applied:
        return "applied";
    case HashResizeStatus::reduced:
        return "reduced";
    case HashResizeStatus::unchanged:
        return "unchanged";
    case HashResizeStatus::disabled:
        return "disabled";
    }
    return "unknown";
}

const char* hash_reason_name(const HashResizeReason reason) noexcept {
    switch (reason) {
    case HashResizeReason::none:
        return "none";
    case HashResizeReason::request_clamped:
        return "request_clamped";
    case HashResizeReason::physical_memory_cap:
        return "physical_memory_cap";
    case HashResizeReason::commit_cap:
        return "commit_cap";
    case HashResizeReason::allocation_failed:
        return "allocation_failed";
    case HashResizeReason::startup_unavailable:
        return "startup_unavailable";
    }
    return "unknown";
}

std::optional<std::string_view> next_ascii_token(std::string_view& input) noexcept {
    std::size_t pos = 0;
    while (pos < input.size() && is_ascii_space(input[pos])) {
        ++pos;
    }
    if (pos >= input.size()) {
        input = {};
        return std::nullopt;
    }
    const std::size_t start = pos;
    while (pos < input.size() && !is_ascii_space(input[pos])) {
        ++pos;
    }
    const std::string_view token = input.substr(start, pos - start);
    input.remove_prefix(pos);
    return token;
}

std::vector<std::string_view> split_ascii_tokens(std::string_view text) {
    std::vector<std::string_view> tokens;
    while (const std::optional<std::string_view> token = next_ascii_token(text)) {
        tokens.push_back(*token);
    }
    return tokens;
}

std::string join_tokens(const std::span<const std::string_view> tokens, const std::size_t first,
                        const std::size_t last) {
    std::size_t total_size = 0;
    for (std::size_t index = first; index < last; ++index) {
        total_size += tokens[index].size() + (index > first ? 1U : 0U);
    }
    std::string result;
    result.reserve(total_size);
    for (std::size_t index = first; index < last; ++index) {
        if (!result.empty()) {
            result.push_back(' ');
        }
        result.append(tokens[index]);
    }
    return result;
}

bool equals_ignore_case(const std::string_view left, const std::string_view right) noexcept {
    if (left.size() != right.size()) {
        return false;
    }
    for (std::size_t index = 0; index < left.size(); ++index) {
        if (ascii_lower(left[index]) != ascii_lower(right[index])) {
            return false;
        }
    }
    return true;
}

std::optional<ParsedOption> parse_setoption(const std::span<const std::string_view> tokens) {
    if (tokens.size() < 2 || tokens[0] != "name") {
        return std::nullopt;
    }
    const auto value = std::find(tokens.begin() + 1, tokens.end(), "value");
    const std::size_t value_index = static_cast<std::size_t>(value - tokens.begin());
    if (value == tokens.end() || value_index == 1) {
        return ParsedOption{join_tokens(tokens, 1, tokens.size()), {}};
    }
    return ParsedOption{join_tokens(tokens, 1, value_index),
                        join_tokens(tokens, value_index + 1, tokens.size())};
}

bool parse_uint64(const std::string_view value, std::uint64_t& parsed) noexcept {
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), parsed);
    return error == std::errc{} && end == value.data() + value.size();
}

bool parse_boolean(const std::string_view value, bool& parsed) {
    if (equals_ignore_case(value, "true")) {
        parsed = true;
        return true;
    }
    if (equals_ignore_case(value, "false")) {
        parsed = false;
        return true;
    }
    return false;
}

bool parse_random_seed(const std::string_view value, std::uint32_t& seed) {
    std::uint64_t parsed = 0;
    if (!parse_uint64(value, parsed) || parsed > kMaximumRandomSeed) {
        return false;
    }
    seed = static_cast<std::uint32_t>(parsed);
    return true;
}

bool parse_xboard_seconds(const std::string_view value, std::chrono::milliseconds& duration) {
    if (value.empty()) {
        return false;
    }
    constexpr std::uint64_t kMaxWholeSeconds = 86'400'000ULL;
    constexpr std::uint64_t kMaxMilliseconds = kMaxWholeSeconds * 1'000ULL;
    std::uint64_t whole_seconds = 0;
    std::uint64_t frac_ms = 0;
    int frac_digits = 0;
    bool round_up = false;
    bool seen_dot = false;
    bool seen_digit = false;
    for (const char ch : value) {
        if (ch == '.') {
            if (seen_dot) {
                return false;
            }
            seen_dot = true;
            continue;
        }
        if (ch < '0' || ch > '9') {
            return false;
        }
        seen_digit = true;
        const std::uint64_t digit = static_cast<std::uint64_t>(ch - '0');
        if (!seen_dot) {
            if (whole_seconds > (kMaxWholeSeconds - digit) / 10ULL) {
                return false;
            }
            whole_seconds = whole_seconds * 10ULL + digit;
        } else {
            if (frac_digits == 0) {
                frac_ms += digit * 100ULL;
            } else if (frac_digits == 1) {
                frac_ms += digit * 10ULL;
            } else if (frac_digits == 2) {
                frac_ms += digit;
            } else if (frac_digits == 3 && digit >= 5ULL) {
                round_up = true;
            }
            ++frac_digits;
        }
    }
    if (!seen_digit) {
        return false;
    }
    const std::uint64_t total_ms =
        whole_seconds * 1'000ULL + frac_ms + (round_up ? 1ULL : 0ULL);
    if (total_ms > kMaxMilliseconds) {
        return false;
    }
    duration = std::chrono::milliseconds{static_cast<std::int64_t>(total_ms)};
    return true;
}

bool parse_xboard_level_time(const std::string_view value, std::chrono::milliseconds& duration) {
    const std::size_t colon = value.find(':');
    if (colon == std::string_view::npos) {
        std::uint64_t minutes = 0;
        const auto [end, error] =
            std::from_chars(value.data(), value.data() + value.size(), minutes);
        if (error != std::errc{} || end != value.data() + value.size() || minutes > 1440) {
            return false;
        }
        duration = std::chrono::minutes{static_cast<std::int64_t>(minutes)};
        return true;
    }
    std::uint64_t minutes = 0;
    std::uint64_t seconds = 0;
    const std::string_view min_part = value.substr(0, colon);
    const std::string_view sec_part = value.substr(colon + 1);
    const auto [mend, merr] =
        std::from_chars(min_part.data(), min_part.data() + min_part.size(), minutes);
    const auto [send, serr] =
        std::from_chars(sec_part.data(), sec_part.data() + sec_part.size(), seconds);
    if (merr != std::errc{} || mend != min_part.data() + min_part.size() ||
        serr != std::errc{} || send != sec_part.data() + sec_part.size() ||
        minutes > 1440 || seconds >= 60) {
        return false;
    }
    duration = std::chrono::minutes{static_cast<std::int64_t>(minutes)} +
               std::chrono::seconds{static_cast<std::int64_t>(seconds)};
    return true;
}

int cecp_mate_score(const int mate_in_moves) noexcept {
    const std::int64_t clamped = std::clamp<std::int64_t>(mate_in_moves, -49'999, 49'999);
    if (clamped > 0) {
        return static_cast<int>(100'000 - (2 * clamped - 1));
    }
    return static_cast<int>(-100'000 + (-2 * clamped));
}

std::string xboard_terminal_result_line(const GameState& state) {
    if (!state.has_legal_move()) {
        if (state.in_check()) {
            return state.side_to_move() == Color::white ? "0-1 {Black mates}" : "1-0 {White mates}";
        }
        return "1/2-1/2 {Stalemate}";
    }
    switch (state.draw_status()) {
    case DrawStatus::automatic_fivefold:
    case DrawStatus::claimable_threefold:
        return "1/2-1/2 {Draw by repetition}";
    case DrawStatus::automatic_seventy_five_move:
    case DrawStatus::claimable_fifty_move:
        return "1/2-1/2 {50-move rule}";
    case DrawStatus::dead_position:
        return "1/2-1/2 {Insufficient material}";
    case DrawStatus::none:
        return "1/2-1/2 {Draw}";
    }
    return "1/2-1/2 {Draw}";
}

std::uint32_t root_ply(const GameState& state) {
    const std::uint32_t completed_fullmoves =
        state.fullmove_number() > 0 ? static_cast<std::uint32_t>(state.fullmove_number() - 1) : 0U;
    return completed_fullmoves * 2 + (state.side_to_move() == Color::black ? 1U : 0U);
}

Wdl score_to_wdl(const SearchInfo& info) noexcept {
    if (info.exact_wdl.has_value()) {
        const std::array<int, 3>& triplet = *info.exact_wdl;
        return Wdl{triplet[0], triplet[1], triplet[2]};
    }
    if (info.mate.has_value()) {
        return *info.mate > 0 ? Wdl{1'000, 0, 0} : Wdl{0, 0, 1'000};
    }
    const int score = std::clamp(info.score_cp, -kWdlScoreLimit, kWdlScoreLimit);
    const int draw = std::max(0, 300 - std::abs(score) / 4);
    const int decisive = 1'000 - draw;
    const int win = decisive * (score + kWdlScoreLimit) / (2 * kWdlScoreLimit);
    return Wdl{win, draw, decisive - win};
}

std::uint64_t legal_move_digest(const std::span<const Move> legal_moves) {
    const auto sort_and_hash = [](std::span<Move> sorted) noexcept -> std::uint64_t {
        std::sort(sorted.begin(), sorted.end(), [](const Move& left, const Move& right) noexcept {
            std::array<char, 5> left_buf{};
            std::array<char, 5> right_buf{};
            return left.format_uci(left_buf) < right.format_uci(right_buf);
        });

        std::uint64_t digest = 1469598103934665603ULL;
        std::array<char, 5> buffer{};
        for (const Move& move : sorted) {
            for (const char character : move.format_uci(buffer)) {
                digest ^= static_cast<unsigned char>(character);
                digest *= 1099511628211ULL;
            }
            digest ^= static_cast<unsigned char>('\n');
            digest *= 1099511628211ULL;
        }
        return digest;
    };

    if (legal_moves.size() <= kMaximumLegalMoves) {
        std::array<Move, kMaximumLegalMoves> stack_moves{};
        std::copy(legal_moves.begin(), legal_moves.end(), stack_moves.begin());
        return sort_and_hash(std::span<Move>(stack_moves.data(), legal_moves.size()));
    }

    std::vector<Move> heap_moves(legal_moves.begin(), legal_moves.end());
    return sort_and_hash(heap_moves);
}

std::vector<Move> legal_pv_prefix(const GameState& root, const std::vector<Move>& pv) {
    GameState position = root;
    position.detach_mirror();
    std::vector<Move> prefix;
    prefix.reserve(pv.size());
    for (const Move& move : pv) {
        if (!position.make_move(move)) {
            break;
        }
        prefix.push_back(move);
    }
    return prefix;
}

SearchLimits parse_go_limits(const std::string_view arguments,
                             const std::chrono::milliseconds bare_go_fallback) {
    const std::vector<std::string_view> tokens = split_ascii_tokens(arguments);
    SearchLimits limits;
    GoClockTokens clocks;

    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const std::string_view token = tokens[index];
        if (token == "infinite") {
            limits.infinite = true;
            continue;
        }
        if (token == "ponder") {
            limits.ponder = true;
            continue;
        }
        if (token == "searchmoves") {
            parse_go_searchmoves(tokens, index, limits);
            continue;
        }
        if (index + 1 >= tokens.size()) {
            continue;
        }
        if (apply_go_value_token(token, tokens[index + 1], limits, clocks)) {
            ++index;
        }
    }

    if (clocks.white_time.has_value()) {
        limits.white_clock = ClockLimit{
            *clocks.white_time,
            clocks.white_increment.value_or(std::chrono::milliseconds::zero())};
    }
    if (clocks.black_time.has_value()) {
        limits.black_clock = ClockLimit{
            *clocks.black_time,
            clocks.black_increment.value_or(std::chrono::milliseconds::zero())};
    }

    if (limits.mate.has_value()) {
        // A UCI go command may provide several limits; the first reached ends
        // the search. Keep the stricter of explicit depth and the mate proof
        // horizon so `mate N` is not discarded when `depth` is also present.
        const int mate_depth = 2 * *limits.mate - 1;
        if (!limits.depth.has_value() || mate_depth < *limits.depth) {
            limits.depth = mate_depth;
        }
    }

    const bool has_usable_limit = limits.depth.has_value() || limits.nodes.has_value() ||
        limits.movetime.has_value() || limits.white_clock.has_value() ||
        limits.black_clock.has_value() || limits.infinite || limits.ponder ||
        limits.mate.has_value() || limits.perft.has_value();
    if (!has_usable_limit) {
        limits.movetime = bare_go_fallback;
    }
    return limits;
}

std::uint32_t derive_network_overhead_ms(const std::int64_t previous_remaining_ms,
                                         const std::int64_t increment_ms,
                                         const std::int64_t elapsed_ms,
                                         const std::int64_t current_remaining_ms,
                                         const std::uint32_t previous_estimate_ms) noexcept {
    if (previous_remaining_ms < 0 || increment_ms < 0 || elapsed_ms < 0 ||
        current_remaining_ms < 0) {
        return previous_estimate_ms;
    }
    // Every operand is in [0, INT64_MAX], so pairwise uint64_t sums never wrap
    // even when a hostile UCI clock supplies INT64_MAX remaining + increment.
    const std::uint64_t budget =
        static_cast<std::uint64_t>(previous_remaining_ms) +
        static_cast<std::uint64_t>(increment_ms);
    const std::uint64_t observed =
        static_cast<std::uint64_t>(elapsed_ms) +
        static_cast<std::uint64_t>(current_remaining_ms);
    // Below the noise floor the GUI clock rounds, and a non-positive delta means
    // the GUI clock is newer than Koi's elapsed estimate (or the increment was
    // applied differently): decay rather than permanently slowing the engine.
    constexpr std::uint64_t kNoiseFloorMs = 25;
    constexpr std::uint64_t kMaximumEstimateMs = 1'500;
    if (budget <= observed) {
        return previous_estimate_ms - previous_estimate_ms / 8U;
    }
    const std::uint64_t excess = budget - observed;
    const auto candidate = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(excess, kMaximumEstimateMs));
    if (excess >= kNoiseFloorMs && candidate > previous_estimate_ms) {
        return candidate;
    }
    if (previous_estimate_ms > kNoiseFloorMs &&
        candidate <= previous_estimate_ms / 2U) {
        const std::uint32_t step = (previous_estimate_ms - candidate) / 8U;
        return previous_estimate_ms - std::max<std::uint32_t>(1U, step);
    }
    return previous_estimate_ms;
}

std::optional<std::string> flip_position_fen(const std::string_view fen) {
    std::array<std::string_view, 6> fields{};
    std::size_t count = 0;
    std::size_t pos = 0;
    while (pos < fen.size()) {
        while (pos < fen.size() && is_ascii_space(fen[pos])) {
            ++pos;
        }
        if (pos >= fen.size()) {
            break;
        }
        const std::size_t start = pos;
        while (pos < fen.size() && !is_ascii_space(fen[pos])) {
            ++pos;
        }
        if (count == fields.size()) {
            return std::nullopt;
        }
        fields[count++] = fen.substr(start, pos - start);
    }
    if (count != fields.size() || (fields[1] != "w" && fields[1] != "b")) {
        return std::nullopt;
    }
    fields[1] = (fields[1] == "w") ? "b" : "w";
    fields[3] = "-";

    std::string result;
    result.reserve(fen.size());
    for (std::size_t i = 0; i < fields.size(); ++i) {
        if (i > 0) {
            result.push_back(' ');
        }
        result += fields[i];
    }
    return result;
}

std::optional<std::pair<std::string, std::string>> parse_xboard_option_assignment(
    const std::string_view text) {
    const std::size_t eq = text.find('=');
    if (eq == std::string_view::npos) {
        return std::nullopt;
    }
    const std::string_view name = trim_ascii(text.substr(0, eq));
    if (name.empty()) {
        return std::nullopt;
    }
    return std::pair<std::string, std::string>{std::string(name),
                                               std::string(text.substr(eq + 1))};
}

std::optional<std::chrono::milliseconds> parse_xboard_centiseconds_ms(
    const std::string_view token) noexcept {
    std::int64_t cs = 0;
    if (!parse_int64_token(token, cs)) {
        return std::nullopt;
    }
    constexpr std::int64_t kMaximumCentiseconds =
        std::numeric_limits<std::int64_t>::max() / 10;
    const std::int64_t clamped_cs = std::clamp<std::int64_t>(cs, 0, kMaximumCentiseconds);
    return std::chrono::milliseconds{std::max<std::int64_t>(1, clamped_cs * 10)};
}

bool is_bare_coordinate_move_token(const std::string_view token) noexcept {
    if (token.size() != 4 && token.size() != 5) {
        return false;
    }
    if (token[0] < 'a' || token[0] > 'h' || token[1] < '1' || token[1] > '8' ||
        token[2] < 'a' || token[2] > 'h' || token[3] < '1' || token[3] > '8') {
        return false;
    }
    if (token.size() == 5) {
        const char promo = ascii_lower(token[4]);
        return promo == 'n' || promo == 'b' || promo == 'r' || promo == 'q';
    }
    return true;
}

std::optional<ParsedCliPosition> parse_cli_position_with_history(
    const std::string_view spec, std::string& error) {
    error.clear();
    const std::vector<std::string_view> tokens = split_ascii_tokens(spec);
    if (tokens.empty()) {
        return ParsedCliPosition{GameState::startpos(), {}, GameState::startpos()};
    }

    GameState state = GameState::startpos();
    std::size_t move_start = tokens.size();
    if (tokens[0] == "startpos") {
        if (tokens.size() > 1) {
            if (tokens[1] != "moves") {
                error = "invalid FEN '" + std::string(spec) + "'";
                return std::nullopt;
            }
            move_start = 2;
        }
    } else if (tokens[0] == "moves") {
        move_start = 1;
    } else {
        const std::size_t fen_start = (tokens[0] == "fen") ? 1 : 0;
        std::size_t moves_index = fen_start;
        while (moves_index < tokens.size() && tokens[moves_index] != "moves") {
            ++moves_index;
        }
        std::string fen_text = join_tokens(tokens, fen_start, moves_index);
        if (fen_text.empty()) {
            error = "invalid FEN '" + std::string(spec) + "'";
            return std::nullopt;
        }
        const std::string original_fen = fen_text;
        if (moves_index - fen_start == 4) {
            fen_text += " 0 1";
        }
        const auto parsed = GameState::from_fen(fen_text);
        if (!parsed.has_value()) {
            error = "invalid FEN '" + original_fen + "'";
            return std::nullopt;
        }
        state = *parsed;
        if (moves_index < tokens.size()) {
            move_start = moves_index + 1;
        }
    }

    const GameState origin = state;
    std::vector<Move> moves;
    moves.reserve(tokens.size() > move_start ? tokens.size() - move_start : 0);
    for (std::size_t index = move_start; index < tokens.size(); ++index) {
        const std::optional<Move> move = parse_move_uci_or_san(state, tokens[index]);
        if (!move.has_value() || !state.make_move(*move)) {
            error = "illegal move '" + std::string(tokens[index]) + "'";
            return std::nullopt;
        }
        moves.push_back(*move);
    }
    return ParsedCliPosition{origin, std::move(moves), std::move(state)};
}

std::optional<GameState> parse_cli_position_spec(const std::string_view spec, std::string& error) {
    auto parsed = parse_cli_position_with_history(spec, error);
    if (!parsed.has_value()) {
        return std::nullopt;
    }
    return std::move(parsed->state);
}

std::optional<ParsedEpdPrefix> parse_epd_prefix(std::string_view line) {
    constexpr std::string_view kUtf8Bom = "\xEF\xBB\xBF";
    if (line.starts_with(kUtf8Bom)) {
        line.remove_prefix(kUtf8Bom.size());
    }
    std::size_t cursor = 0;
    std::array<std::string_view, 4> fields{};
    for (std::size_t field_index = 0; field_index < fields.size(); ++field_index) {
        while (cursor < line.size() && is_ascii_space(line[cursor])) {
            ++cursor;
        }
        const std::size_t start = cursor;
        while (cursor < line.size() && !is_ascii_space(line[cursor])) {
            ++cursor;
        }
        if (start == cursor) {
            return std::nullopt;
        }
        fields[field_index] = line.substr(start, cursor - start);
    }
    const std::string_view operations = trim_ascii(line.substr(cursor));
    if (!operations.empty() && operations.find(';') == std::string_view::npos) {
        return std::nullopt;
    }
    std::string four_field_fen;
    four_field_fen.reserve(fields[0].size() + fields[1].size() + fields[2].size() +
                           fields[3].size() + 4);
    four_field_fen.append(fields[0]).push_back(' ');
    four_field_fen.append(fields[1]).push_back(' ');
    four_field_fen.append(fields[2]).push_back(' ');
    four_field_fen.append(fields[3]);
    const auto state = GameState::from_fen(four_field_fen + " 0 1");
    if (!state.has_value()) {
        return std::nullopt;
    }
    return ParsedEpdPrefix{*state, std::move(four_field_fen), operations};
}

PerftSuiteReport run_perft_suite() {
    PerftSuiteReport report;
    report.total = kPerftSuite.size();
    report.lines.reserve(kPerftSuite.size() + 1U);
    const auto started = std::chrono::steady_clock::now();
    for (const PerftSuiteCase& entry : kPerftSuite) {
        const auto parsed = GameState::from_fen(entry.fen);
        if (!parsed.has_value()) {
            report.lines.push_back(
                "FAIL " + std::string(entry.name) + " depth " + std::to_string(entry.depth) +
                " expected " + std::to_string(entry.expected_nodes) + " got 0");
            continue;
        }
        GameState state = *parsed;
        const std::uint64_t actual = koi::perft(state, entry.depth);
        report.total_nodes += actual;
        if (actual == entry.expected_nodes) {
            ++report.passed;
            report.lines.push_back(
                "PASS " + std::string(entry.name) + " depth " + std::to_string(entry.depth) +
                " nodes " + std::to_string(actual));
        } else {
            report.lines.push_back(
                "FAIL " + std::string(entry.name) + " depth " + std::to_string(entry.depth) +
                " expected " + std::to_string(entry.expected_nodes) + " got " +
                std::to_string(actual));
        }
    }
    report.elapsed_ms = std::max<std::int64_t>(
        1, std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now() - started)
               .count());
    const std::uint64_t nps =
        (report.total_nodes * 1000ULL) / static_cast<std::uint64_t>(report.elapsed_ms);
    report.lines.push_back(
        "suite " + std::to_string(report.passed) + '/' + std::to_string(report.total) +
        " passed | nodes " + std::to_string(report.total_nodes) +
        " | time_ms " + std::to_string(report.elapsed_ms) +
        " | nps " + std::to_string(nps));
    return report;
}

} // namespace koi::detail
