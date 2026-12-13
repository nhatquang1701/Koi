#include "koi/detail/uci_support.hpp"

#include "koi/detail/uci_format_helpers.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace koi::detail {

namespace {

std::string debug_square(const Square square) {
    return square.index() < Square::kInvalid ? square.uci() : "-";
}

std::string debug_castling(const std::uint8_t rights) {
    std::string result;
    if ((rights & kWhiteKingSideCastling) != 0) result += 'K';
    if ((rights & kWhiteQueenSideCastling) != 0) result += 'Q';
    if ((rights & kBlackKingSideCastling) != 0) result += 'k';
    if ((rights & kBlackQueenSideCastling) != 0) result += 'q';
    return result.empty() ? "-" : result;
}

std::string debug_limits(const SearchLimits& limits) {
    std::string out;
    out.reserve(160);
    out += "depth=";
    append_optional(out, limits.depth);
    out += ",nodes=";
    append_optional(out, limits.nodes);
    out += ",movetime_ms=";
    if (limits.movetime.has_value()) {
        append_int(out, limits.movetime->count());
    } else {
        out.push_back('-');
    }
    out += ",wtime_ms=";
    if (limits.white_clock.has_value()) {
        append_int(out, limits.white_clock->remaining.count());
    } else {
        out.push_back('-');
    }
    out += ",btime_ms=";
    if (limits.black_clock.has_value()) {
        append_int(out, limits.black_clock->remaining.count());
    } else {
        out.push_back('-');
    }
    out += ",winc_ms=";
    if (limits.white_clock.has_value()) {
        append_int(out, limits.white_clock->increment.count());
    } else {
        out.push_back('-');
    }
    out += ",binc_ms=";
    if (limits.black_clock.has_value()) {
        append_int(out, limits.black_clock->increment.count());
    } else {
        out.push_back('-');
    }
    out += ",movestogo=";
    append_optional(out, limits.moves_to_go);
    out += ",infinite=";
    out += limits.infinite ? "true" : "false";
    out += ",ponder=";
    out += limits.ponder ? "true" : "false";
    out += ",searchmoves=";
    out += limits.search_moves_specified ? "true" : "false";
    if (limits.search_moves_specified) {
        std::array<char, 5> move_buf{};
        out += ",searchmove_list=";
        for (std::size_t index = 0; index < limits.search_moves.size(); ++index) {
            if (index != 0) {
                out.push_back(',');
            }
            out += limits.search_moves[index].format_uci(move_buf);
        }
    }
    return out;
}

constexpr const char* disposition_name(const CompletionDisposition disposition) noexcept {
    switch (disposition) {
    case CompletionDisposition::emit: return "emit";
    case CompletionDisposition::suppress_stale: return "suppress_stale";
    case CompletionDisposition::fallback: return "fallback";
    case CompletionDisposition::quarantine: return "quarantine";
    }
    return "unknown";
}

static_assert(std::string_view(disposition_name(CompletionDisposition::emit)) == "emit" &&
                  std::string_view(disposition_name(CompletionDisposition::suppress_stale)) ==
                      "suppress_stale" &&
                  std::string_view(disposition_name(CompletionDisposition::fallback)) ==
                      "fallback" &&
                  std::string_view(disposition_name(CompletionDisposition::quarantine)) ==
                      "quarantine",
              "disposition_name must map every CompletionDisposition variant");

struct ParsedSanMove {
    PieceType piece_type = PieceType::pawn;
    Square dest{};
    Promotion promotion = Promotion::none;
    char from_file = '\0';
    char from_rank = '\0';
    bool is_capture = false;
};

[[nodiscard]] constexpr Promotion parse_san_promotion_char(const char raw) noexcept {
    switch (ascii_lower(raw)) {
    case 'q': return Promotion::queen;
    case 'r': return Promotion::rook;
    case 'b': return Promotion::bishop;
    case 'n': return Promotion::knight;
    default: return Promotion::none;
    }
}

[[nodiscard]] constexpr std::optional<PieceType> parse_san_piece_letter(const char letter) noexcept {
    switch (letter) {
    case 'K': return PieceType::king;
    case 'Q': return PieceType::queen;
    case 'R': return PieceType::rook;
    case 'B': return PieceType::bishop;
    case 'N': return PieceType::knight;
    default: return std::nullopt;
    }
}

[[nodiscard]] std::optional<Move> find_legal_castling_move(
    const GameState& state, std::span<const Move> legal, const bool kingside) noexcept {
    const int expected_file_delta = kingside ? 2 : -2;
    for (const Move move : legal) {
        if (state.piece_at(move.from()).type == PieceType::king &&
            static_cast<int>(move.to().file()) - static_cast<int>(move.from().file()) ==
                expected_file_delta) {
            return move;
        }
    }
    return std::nullopt;
}

[[nodiscard]] constexpr std::optional<ParsedSanMove> parse_san_move_fields(
    std::string_view token) noexcept {
    ParsedSanMove parsed;
    if (token.size() >= 3) {
        const Promotion candidate_promo = parse_san_promotion_char(token.back());
        const char prev = token[token.size() - 2];
        if (candidate_promo != Promotion::none && prev == '=' && token.size() >= 4 &&
            (token[token.size() - 3] == '1' || token[token.size() - 3] == '8')) {
            parsed.promotion = candidate_promo;
            token.remove_suffix(2);
        } else if (candidate_promo != Promotion::none && (prev == '1' || prev == '8')) {
            parsed.promotion = candidate_promo;
            token.remove_suffix(1);
        }
    }

    if (token.size() < 2) {
        return std::nullopt;
    }
    const char dest_file = token[token.size() - 2];
    const char dest_rank = token[token.size() - 1];
    if (dest_file < 'a' || dest_file > 'h' || dest_rank < '1' || dest_rank > '8') {
        return std::nullopt;
    }
    parsed.dest = Square::from_index(
        static_cast<std::uint8_t>((dest_rank - '1') * 8 + (dest_file - 'a')));
    token.remove_suffix(2);

    if (!token.empty() && token.back() == 'x') {
        parsed.is_capture = true;
        token.remove_suffix(1);
    }

    if (!token.empty()) {
        if (const std::optional<PieceType> piece = parse_san_piece_letter(token.front());
            piece.has_value()) {
            if (parsed.promotion != Promotion::none) {
                return std::nullopt;
            }
            parsed.piece_type = *piece;
            token.remove_prefix(1);
            if (token.size() == 1) {
                if (token[0] >= 'a' && token[0] <= 'h') {
                    parsed.from_file = token[0];
                } else if (token[0] >= '1' && token[0] <= '8') {
                    parsed.from_rank = token[0];
                } else {
                    return std::nullopt;
                }
            } else if (token.size() == 2) {
                if (token[0] >= 'a' && token[0] <= 'h' &&
                    token[1] >= '1' && token[1] <= '8') {
                    parsed.from_file = token[0];
                    parsed.from_rank = token[1];
                } else {
                    return std::nullopt;
                }
            } else if (!token.empty()) {
                return std::nullopt;
            }
            return parsed;
        }
    }

    if (parsed.is_capture) {
        if (token.size() != 1 || token[0] < 'a' || token[0] > 'h') {
            return std::nullopt;
        }
        parsed.from_file = token[0];
    } else if (!token.empty()) {
        return std::nullopt;
    }
    return parsed;
}

static_assert([]() constexpr -> bool {
    const auto pawn = parse_san_move_fields("e4");
    const auto disambig = parse_san_move_fields("Nbd2");
    const auto promo = parse_san_move_fields("exd8=Q");
    const auto bare_promo = parse_san_move_fields("a1n");
    const auto bad_piece_promo = parse_san_move_fields("Ne8=Q");
    const auto bad_capture = parse_san_move_fields("xe4");
    const auto bad_square = parse_san_move_fields("z9");
    return pawn.has_value() && pawn->piece_type == PieceType::pawn && pawn->dest.index() == 28 &&
        disambig.has_value() && disambig->piece_type == PieceType::knight && disambig->from_file == 'b' &&
        promo.has_value() && promo->is_capture && promo->from_file == 'e' &&
        promo->promotion == Promotion::queen &&
        bare_promo.has_value() && bare_promo->promotion == Promotion::knight &&
        !bad_piece_promo.has_value() && !bad_capture.has_value() && !bad_square.has_value();
}());

std::string format_san_movetext(GameState& state, const std::span<const Move> moves) {
    state.detach_mirror();
    std::string out;
    out.reserve(moves.size() * 8U);
    bool first = true;
    for (std::size_t index = 0; index < moves.size(); ++index) {
        const Move& move = moves[index];
        const std::string token = move_to_san(state, move).value_or(move.uci());
        if (!first) {
            out.push_back(' ');
        }
        first = false;
        if (state.side_to_move() == Color::white) {
            append_int(out, state.fullmove_number());
            out += ". ";
            out += token;
        } else if (index == 0) {
            append_int(out, state.fullmove_number());
            out += "... ";
            out += token;
        } else {
            out += token;
        }
        if (!state.make_move(move)) {
            break;
        }
    }
    return out;
}

} // namespace

std::string debug_quoted(const std::string_view value) {
    std::string result;
    result.reserve(value.size() + 2);
    result.push_back('"');
    for (const char character : value) {
        switch (character) {
        case '\\':
        case '"':
            result.push_back('\\');
            result.push_back(character);
            break;
        case '\b':
            result += "\\b";
            break;
        case '\f':
            result += "\\f";
            break;
        case '\n':
            result += "\\n";
            break;
        case '\r':
            result += "\\r";
            break;
        case '\t':
            result += "\\t";
            break;
        default: {
            const auto byte = static_cast<unsigned char>(character);
            if (byte < 0x20U) {
                result += "\\u00";
                result.push_back(kHexDigits[(byte >> 4U) & 0x0FU]);
                result.push_back(kHexDigits[byte & 0x0FU]);
            } else {
                result.push_back(character);
            }
            break;
        }
        }
    }
    result.push_back('"');
    return result;
}

std::string format_position_debug_json(const std::uint64_t generation,
                                       const std::string_view command_text,
                                       const PositionConsistencySnapshot& snapshot,
                                       const Square en_passant_square,
                                       const std::uint64_t legal_digest) {
    const std::string digest_hex = debug_hex(legal_digest);
    return "\"message\":" + debug_quoted(
               "position_record command=" + std::string(command_text) +
               " legal_digest=" + digest_hex) +
           ",\"command\":" + debug_quoted(command_text) +
           ",\"generation\":" + std::to_string(generation) +
           ",\"root_fen\":" + debug_quoted(snapshot.native_fen) +
           ",\"position_key\":" + debug_quoted(debug_hex(snapshot.native_position_key)) +
           ",\"side_to_move\":" + debug_quoted(
               snapshot.native_side_to_move == Color::white ? "white" : "black") +
           ",\"castling_rights\":" + debug_quoted(
               debug_castling(snapshot.native_castling_rights)) +
           ",\"en_passant\":" + debug_quoted(debug_square(en_passant_square)) +
           ",\"halfmove_clock\":" + std::to_string(snapshot.native_halfmove_clock) +
           ",\"fullmove_number\":" + std::to_string(snapshot.native_fullmove_number) +
           ",\"legal_move_count\":" + std::to_string(snapshot.native_legal_moves.size()) +
           ",\"native_legal_count\":" + std::to_string(snapshot.native_legal_moves.size()) +
           ",\"shadow_legal_count\":" + std::to_string(snapshot.shadow_legal_moves.size()) +
           ",\"legal_move_digest\":" + debug_quoted(digest_hex) +
           ",\"native_shadow_consistent\":" +
               (snapshot.consistent() ? "true" : "false");
}

std::string format_hash_resize_debug_json(const HashResizeResult& result) {
    return "\"requested_mb\":" + std::to_string(result.requested_mb) +
           ",\"effective_mb\":" + std::to_string(result.effective_mb) +
           ",\"allocated_bytes\":" + std::to_string(result.allocated_bytes) +
           ",\"segment_count\":" + std::to_string(result.segment_count) +
           ",\"total_physical_bytes\":" + std::to_string(result.total_physical_bytes) +
           ",\"available_physical_bytes\":" +
               std::to_string(result.available_physical_bytes) +
           ",\"available_commit_bytes\":" + std::to_string(result.available_commit_bytes) +
           ",\"status\":" + debug_quoted(hash_status_name(result.status)) +
           ",\"reason\":" + debug_quoted(hash_reason_name(result.reason));
}

std::string format_go_debug_json(const std::uint64_t generation, const GameState& root,
                                 const SearchLimits& limits, const std::size_t threads,
                                 const bool from_book) {
    const std::string fen = root.fen();
    return "\"message\":" + debug_quoted(
               "go_record generation=" + std::to_string(generation) +
               " root_fen=" + fen) +
           ",\"generation\":" + std::to_string(generation) +
           ",\"root_fen\":" + debug_quoted(fen) +
           ",\"root_key\":" + debug_quoted(debug_hex(root.position_key())) +
           ",\"limits\":" + debug_quoted(debug_limits(limits)) +
           ",\"threads\":" + std::to_string(threads) +
           ",\"source\":" + debug_quoted(from_book ? "book" : "search");
}

std::string format_search_completion_debug_json(
    const std::uint64_t generation, const GameState& search_root,
    const CompletionCandidate& candidate, const CompletionValidation& validation,
    const SearchResult& result, const std::string_view source,
    const std::string_view last_command) {
    const std::string root_fen = search_root.fen();
    const std::uint64_t root_key = search_root.position_key();
    return "\"message\":" + debug_quoted(
               "completion_record generation=" + std::to_string(generation)) +
           ",\"generation\":" + std::to_string(generation) +
           ",\"result_generation\":" + std::to_string(result.identity.generation) +
           ",\"root_fen\":" + debug_quoted(root_fen) +
           ",\"root_key\":" + debug_quoted(debug_hex(root_key)) +
           ",\"result_root_key\":" + debug_quoted(debug_hex(result.identity.root_key)) +
           ",\"root_key_match\":" +
               (result.identity.root_key == root_key ? "true" : "false") +
           ",\"root_fen_match\":" + (result.identity.root_fen == root_fen ? "true" : "false") +
           ",\"identity_match\":" + (validation.identity_match ? "true" : "false") +
           ",\"candidate\":" + debug_quoted(
               candidate.best_move.has_value() ? candidate.best_move->uci() : "0000") +
           ",\"native_legal\":" + (validation.native_legal ? "true" : "false") +
           ",\"shadow_legal\":" + (validation.shadow_legal ? "true" : "false") +
           ",\"searchmoves_legal\":" + (validation.searchmoves_legal ? "true" : "false") +
           ",\"pv_legal\":" + (validation.pv_legal ? "true" : "false") +
           ",\"ponder_legal\":" + (validation.ponder_legal ? "true" : "false") +
           ",\"fallback_used\":" + (validation.fallback_used ? "true" : "false") +
           ",\"validated\":" + debug_quoted(
               validation.best_move.has_value() ? validation.best_move->uci() : "0000") +
           ",\"source\":" + debug_quoted(source) +
           ",\"disposition\":" + debug_quoted(disposition_name(validation.disposition)) +
           ",\"reason\":" + debug_quoted(validation.reason) +
           ",\"completed\":" + (result.completed ? "true" : "false") +
           ",\"cancelled\":" + (result.cancelled ? "true" : "false") +
           ",\"failed\":" + (result.failed ? "true" : "false") +
           ",\"timing_reserve_ms\":" + std::to_string(result.timing.reserve.count()) +
           ",\"timing_usable_ms\":" + std::to_string(result.timing.usable.count()) +
           ",\"timing_soft_ms\":" + std::to_string(result.timing.soft_budget.count()) +
           ",\"timing_hard_ms\":" + std::to_string(result.timing.hard_budget.count()) +
           ",\"timing_horizon\":" + std::to_string(result.timing.horizon) +
           ",\"timing_initial_hardness\":" +
               std::to_string(result.timing.initial_hardness) +
           ",\"timing_observed_hardness\":" +
               std::to_string(result.timing.observed_hardness) +
           ",\"timing_extended\":" +
               (result.timing.extended_for_hard_position ? "true" : "false") +
           ",\"timing_hard_deadline\":" +
               (result.timing.hard_deadline_reached ? "true" : "false") +
           ",\"last_command\":" + debug_quoted(last_command);
}

std::string format_book_completion_debug_json(
    const std::uint64_t generation, const GameState& root,
    const CompletionCandidate& candidate, const CompletionValidation& validation,
    const Move book_move, const std::string_view last_command) {
    std::array<char, 5> book_buf{};
    std::array<char, 5> validated_buf{};
    return "\"message\":" + debug_quoted(
               "book_completion_record generation=" + std::to_string(generation)) +
           ",\"generation\":" + std::to_string(generation) +
           ",\"result_generation\":" + std::to_string(candidate.identity.generation) +
           ",\"root_fen\":" + debug_quoted(root.fen()) +
           ",\"root_key\":" + debug_quoted(debug_hex(root.position_key())) +
           ",\"result_root_key\":" + debug_quoted(debug_hex(candidate.identity.root_key)) +
           ",\"root_key_match\":true" +
           ",\"root_fen_match\":true" +
           ",\"identity_match\":" + (validation.identity_match ? "true" : "false") +
           ",\"candidate\":" + debug_quoted(book_move.format_uci(book_buf)) +
           ",\"native_legal\":" + (validation.native_legal ? "true" : "false") +
           ",\"shadow_legal\":" + (validation.shadow_legal ? "true" : "false") +
           ",\"searchmoves_legal\":" + (validation.searchmoves_legal ? "true" : "false") +
           ",\"pv_legal\":" + (validation.pv_legal ? "true" : "false") +
           ",\"ponder_legal\":" + (validation.ponder_legal ? "true" : "false") +
           ",\"fallback_used\":" + (validation.fallback_used ? "true" : "false") +
           ",\"validated\":" + debug_quoted(
               validation.best_move.has_value()
                   ? validation.best_move->format_uci(validated_buf)
                   : std::string_view("0000")) +
           ",\"source\":\"book\"" +
           ",\"disposition\":" + debug_quoted(disposition_name(validation.disposition)) +
           ",\"reason\":" + debug_quoted(validation.reason) +
           ",\"last_command\":" + debug_quoted(last_command);
}

std::string format_search_move_debug_json(
    const std::uint64_t generation, const GameState& search_root,
    const std::optional<Move>& best_move, const std::string_view source) {
    std::string after_fen = search_root.fen();
    if (best_move.has_value()) {
        GameState after_move = search_root;
        if (after_move.make_move(*best_move)) {
            after_fen = after_move.fen();
        }
    }
    return "\"generation\":" + std::to_string(generation) +
           ",\"root_fen\":" + debug_quoted(search_root.fen()) +
           ",\"root_key\":" + debug_quoted(debug_hex(search_root.position_key())) +
           ",\"move\":" + debug_quoted(best_move.has_value() ? best_move->uci() : "0000") +
           ",\"after_fen\":" + debug_quoted(after_fen) +
           ",\"source\":" + debug_quoted(source);
}

std::string format_book_move_debug_json(
    const std::uint64_t generation, const GameState& root,
    const std::optional<Move>& best_move, const std::size_t book_depth) {
    return "\"generation\":" + std::to_string(generation) +
           ",\"root_fen\":" + debug_quoted(root.fen()) +
           ",\"root_key\":" + debug_quoted(debug_hex(root.position_key())) +
           ",\"move\":" + debug_quoted(best_move.has_value() ? best_move->uci() : "0000") +
           ",\"source\":\"book\"" +
           ",\"book_depth\":" + std::to_string(book_depth);
}

std::optional<std::string> move_to_san(const GameState& state, const Move move) {
    if (move.is_no_move() || !state.is_legal(move)) {
        return std::nullopt;
    }
    const Piece piece = state.piece_at(move.from());
    if (piece.empty()) {
        return std::nullopt;
    }

    auto piece_letter = [](const PieceType type) noexcept -> char {
        switch (type) {
        case PieceType::knight: return 'N';
        case PieceType::bishop: return 'B';
        case PieceType::rook:   return 'R';
        case PieceType::queen:  return 'Q';
        case PieceType::king:   return 'K';
        default:                return '\0';
        }
    };
    auto promotion_letter = [](const Promotion promotion) noexcept -> char {
        switch (promotion) {
        case Promotion::knight: return 'N';
        case Promotion::bishop: return 'B';
        case Promotion::rook:   return 'R';
        case Promotion::queen:  return 'Q';
        case Promotion::none:   return '\0';
        }
        return '\0';
    };

    std::string san;
    san.reserve(8);
    const int file_delta =
        static_cast<int>(move.to().index() % 8) - static_cast<int>(move.from().index() % 8);
    if (piece.type == PieceType::king && std::abs(file_delta) == 2) {
        san = file_delta > 0 ? "O-O" : "O-O-O";
    } else {
        const bool capture = state.is_capture(move);
        if (piece.type == PieceType::pawn) {
            if (capture) {
                san.push_back(move.from().file());
                san.push_back('x');
            }
        } else {
            san.push_back(piece_letter(piece.type));
            if (piece.type != PieceType::king) {
                std::array<Move, kMaximumLegalMoves> legal{};
                const std::size_t legal_count =
                    std::min(state.legal_moves_into(legal), legal.size());
                bool any_other = false;
                bool same_file = false;
                bool same_rank = false;
                for (const Move other : std::span{legal}.first(legal_count)) {
                    if (other.to() != move.to() || other.from() == move.from()) {
                        continue;
                    }
                    if (state.piece_at(other.from()).type == piece.type) {
                        any_other = true;
                        if (other.from().file() == move.from().file()) {
                            same_file = true;
                        }
                        if (other.from().rank() == move.from().rank()) {
                            same_rank = true;
                        }
                    }
                }
                if (any_other) {
                    if (!same_file || same_rank) {
                        san.push_back(move.from().file());
                    }
                    if (same_file) {
                        san.push_back(move.from().rank());
                    }
                }
            }
            if (capture) {
                san.push_back('x');
            }
        }
        san.push_back(move.to().file());
        san.push_back(move.to().rank());
        if (const char promo = promotion_letter(move.promotion()); promo != '\0') {
            san.push_back('=');
            san.push_back(promo);
        }
    }

    GameState after = state;
    after.detach_mirror();
    if (after.make_move(move) && after.in_check()) {
        san.push_back(after.has_legal_move() ? '+' : '#');
    }
    return san;
}

std::optional<Move> parse_san_move(const GameState& state, std::string_view token) {
    while (!token.empty() && (token.back() == '+' || token.back() == '#' ||
                              token.back() == '!' || token.back() == '?')) {
        token.remove_suffix(1);
    }
    if (token.empty()) {
        return std::nullopt;
    }

    std::array<Move, kMaximumLegalMoves> legal{};
    const std::size_t legal_count =
        std::min(state.legal_moves_into(legal), legal.size());
    const std::span<const Move> legal_moves(legal.data(), legal_count);

    const bool kingside_castle = token == "0-0" || equals_ignore_case(token, "o-o");
    const bool queenside_castle = token == "0-0-0" || equals_ignore_case(token, "o-o-o");
    if (kingside_castle || queenside_castle) {
        return find_legal_castling_move(state, legal_moves, kingside_castle);
    }

    const std::optional<ParsedSanMove> parsed = parse_san_move_fields(token);
    if (!parsed.has_value()) {
        return std::nullopt;
    }

    std::optional<Move> matched;
    for (const Move move : legal_moves) {
        if (move.to() != parsed->dest || move.promotion() != parsed->promotion) {
            continue;
        }
        if (state.piece_at(move.from()).type != parsed->piece_type) {
            continue;
        }
        if (parsed->piece_type == PieceType::king &&
            std::abs(static_cast<int>(move.to().file()) - static_cast<int>(move.from().file())) >
                1) {
            continue;
        }
        if (parsed->from_file != '\0' && move.from().file() != parsed->from_file) {
            continue;
        }
        if (parsed->from_rank != '\0' && move.from().rank() != parsed->from_rank) {
            continue;
        }
        const bool is_capture =
            state.piece_at(move.to()).type != PieceType::none ||
            (parsed->piece_type == PieceType::pawn && move.from().file() != move.to().file());
        if (is_capture != parsed->is_capture) {
            continue;
        }
        if (matched.has_value()) {
            return std::nullopt;
        }
        matched = move;
    }
    return matched;
}

std::optional<Move> parse_move_uci_or_san(const GameState& state,
                                          const std::string_view token) {
    if (const std::optional<Move> uci = Move::parse_uci(token);
        uci.has_value() && state.is_legal(*uci)) {
        return uci;
    }
    return parse_san_move(state, token);
}

std::string format_move_history(const GameState& origin, const std::span<const Move> moves) {
    const std::string origin_fen = origin.fen();
    const bool is_startpos = (origin_fen == kStartposFen);
    std::string out;
    out.reserve(160U + moves.size() * 18U);
    out += "Origin  : ";
    out += is_startpos ? std::string_view{"startpos"} : std::string_view{origin_fen};
    out += "\nPlies   : ";
    append_int(out, moves.size());
    out += "\nMoves   :";
    if (moves.empty()) {
        out += " (none)\nSAN     : (none)";
    } else {
        std::array<char, 5> move_buffer{};
        for (const Move& move : moves) {
            out.push_back(' ');
            out += move.format_uci(move_buffer);
        }
        GameState final_state = origin;
        out += "\nSAN     : ";
        out += format_san_movetext(final_state, moves);
    }
    out += "\nCommand : position ";
    if (is_startpos) {
        out += "startpos";
    } else {
        out += "fen ";
        out += origin_fen;
    }
    if (!moves.empty()) {
        std::array<char, 5> move_buffer{};
        out += " moves";
        for (const Move& move : moves) {
            out.push_back(' ');
            out += move.format_uci(move_buffer);
        }
    }
    out.push_back('\n');
    return out;
}

std::string format_pgn(const GameState& origin, const std::span<const Move> moves) {
    GameState final_state = origin;
    const std::string movetext = format_san_movetext(final_state, moves);
    const std::string_view result = [&]() noexcept -> std::string_view {
        if (!final_state.has_legal_move()) {
            return final_state.in_check()
                ? (final_state.side_to_move() == Color::white ? "0-1" : "1-0")
                : "1/2-1/2";
        }
        if (final_state.is_draw_by_rule()) {
            return "1/2-1/2";
        }
        return "*";
    }();

    const std::string origin_fen = origin.fen();
    const bool is_startpos = (origin_fen == kStartposFen);
    std::string out;
    out.reserve(192U + movetext.size() + (is_startpos ? 0U : origin_fen.size() + 32U));
    out += "[Event \"Koi Session\"]\n"
           "[Site \"?\"]\n"
           "[Date \"????.??.??\"]\n"
           "[Round \"?\"]\n"
           "[White \"?\"]\n"
           "[Black \"?\"]\n"
           "[Result \"";
    out += result;
    out += "\"]\n";
    if (!is_startpos) {
        out += "[SetUp \"1\"]\n[FEN \"";
        out += origin_fen;
        out += "\"]\n";
    }
    out.push_back('\n');
    if (!movetext.empty()) {
        out += movetext;
        out.push_back(' ');
    }
    out += result;
    out.push_back('\n');
    return out;
}

} // namespace koi::detail
