#include "koi/detail/fen_validation.hpp"

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <system_error>

namespace koi::detail {

namespace {

struct FenLayout {
    std::array<char, 64> squares{};
    int white_king_square = -1;
    int black_king_square = -1;
    int white_kings = 0;
    int black_kings = 0;
    int white_pawns = 0;
    int black_pawns = 0;
    int white_pieces = 0;
    int black_pieces = 0;
};

[[nodiscard]] constexpr bool is_ascii_space(const char ch) noexcept {
    return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '\v' || ch == '\f';
}

constexpr bool split_fen_fields(std::string_view fen, std::array<std::string_view, 6>& fields) noexcept {
    std::size_t offset = 0;
    std::size_t count = 0;
    while (offset < fen.size()) {
        while (offset < fen.size() && is_ascii_space(fen[offset])) {
            ++offset;
        }
        if (offset == fen.size()) {
            break;
        }
        if (count == fields.size()) {
            return false;
        }

        const std::size_t start = offset;
        while (offset < fen.size() && !is_ascii_space(fen[offset])) {
            ++offset;
        }
        fields[count++] = fen.substr(start, offset - start);
    }
    return count == fields.size();
}

constexpr bool valid_piece_placement(std::string_view placement, FenLayout& layout) noexcept {
    layout = {};
    int rank = 7;
    int width = 0;
    for (char character : placement) {
        if (character == '/') {
            if (width != 8 || rank == 0) {
                return false;
            }
            --rank;
            width = 0;
        } else if (character >= '1' && character <= '8') {
            width += character - '0';
        } else if (std::string_view("PNBRQKpnbrqk").contains(character)) {
            if (width >= 8 || rank < 0) {
                return false;
            }
            if ((character == 'P' || character == 'p') && (rank == 0 || rank == 7)) {
                return false;
            }
            const int square = rank * 8 + width;
            layout.squares[static_cast<std::size_t>(square)] = character;
            if (character == 'K') {
                layout.white_king_square = square;
                ++layout.white_kings;
            } else if (character == 'k') {
                layout.black_king_square = square;
                ++layout.black_kings;
            }
            if (character >= 'A' && character <= 'Z') {
                ++layout.white_pieces;
                if (character == 'P') ++layout.white_pawns;
            } else {
                ++layout.black_pieces;
                if (character == 'p') ++layout.black_pawns;
            }
            ++width;
        } else {
            return false;
        }
        if (width > 8) {
            return false;
        }
    }

    if (rank != 0 || width != 8 || layout.white_kings != 1 || layout.black_kings != 1 ||
        layout.white_pawns > 8 || layout.black_pawns > 8 ||
        layout.white_pieces > 16 || layout.black_pieces > 16) {
        return false;
    }

    const int white_rank = layout.white_king_square / 8;
    const int white_file = layout.white_king_square % 8;
    const int black_rank = layout.black_king_square / 8;
    const int black_file = layout.black_king_square % 8;
    const int rank_distance = white_rank - black_rank;
    const int file_distance = white_file - black_file;
    const bool adjacent_kings = rank_distance >= -1 && rank_distance <= 1 && file_distance >= -1 &&
                                file_distance <= 1;
    return !adjacent_kings;
}

constexpr bool valid_castling(std::string_view castling, const FenLayout& layout) noexcept {
    if (castling == "-") {
        return true;
    }
    if (castling.empty() || castling.size() > 4) {
        return false;
    }
    for (std::size_t index = 0; index < castling.size(); ++index) {
        if (!std::string_view("KQkq").contains(castling[index]) ||
            castling.substr(index + 1).contains(castling[index])) {
            return false;
        }
    }

    const auto piece_at = [&layout](int square) { return layout.squares[static_cast<std::size_t>(square)]; };
    return (!castling.contains('K') || (piece_at(4) == 'K' && piece_at(7) == 'R')) &&
           (!castling.contains('Q') || (piece_at(4) == 'K' && piece_at(0) == 'R')) &&
           (!castling.contains('k') || (piece_at(60) == 'k' && piece_at(63) == 'r')) &&
           (!castling.contains('q') || (piece_at(60) == 'k' && piece_at(56) == 'r'));
}

constexpr bool valid_en_passant(std::string_view en_passant, std::string_view side_to_move,
                                std::string_view halfmove_clock, const FenLayout& layout) noexcept {
    if (en_passant == "-") {
        return true;
    }
    if (en_passant.size() != 2 || en_passant[0] < 'a' || en_passant[0] > 'h' ||
        !((side_to_move == "w" && en_passant[1] == '6') || (side_to_move == "b" && en_passant[1] == '3')) ||
        halfmove_clock != "0") {
        return false;
    }

    const int target_file = en_passant[0] - 'a';
    const int target_rank = en_passant[1] - '1';
    const int target_square = target_rank * 8 + target_file;
    const int pawn_square = (side_to_move == "w" ? target_rank - 1 : target_rank + 1) * 8 + target_file;
    const int origin_square = (side_to_move == "w" ? target_rank + 1 : target_rank - 1) * 8 + target_file;
    const char pawn = side_to_move == "w" ? 'p' : 'P';
    return layout.squares[static_cast<std::size_t>(target_square)] == '\0' &&
           layout.squares[static_cast<std::size_t>(pawn_square)] == pawn &&
           layout.squares[static_cast<std::size_t>(origin_square)] == '\0';
}

bool valid_counter(std::string_view counter, bool allow_zero, std::uint32_t maximum) noexcept {
    std::uint32_t value = 0;
    const auto [end, error] = std::from_chars(counter.data(), counter.data() + counter.size(), value);
    return error == std::errc{} && end == counter.data() + counter.size() && (allow_zero || value > 0) &&
           value <= maximum;
}

static_assert([]() constexpr {
    std::array<std::string_view, 6> fields{};
    if (!split_fen_fields("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", fields)) {
        return false;
    }
    FenLayout layout{};
    if (!valid_piece_placement(fields[0], layout) || !valid_castling(fields[2], layout) ||
        !valid_en_passant(fields[3], fields[1], fields[4], layout)) {
        return false;
    }
    if (layout.white_king_square != 4 || layout.black_king_square != 60 ||
        layout.white_pawns != 8 || layout.black_pawns != 8 ||
        layout.white_pieces != 16 || layout.black_pieces != 16) {
        return false;
    }

    // Reject malformed field counts, adjacent kings, back-rank pawns, duplicate castling,
    // and mismatched en-passant state.
    if (split_fen_fields("8/8/8/8/8/8/8/8 w - - 0", fields) ||
        split_fen_fields("8/8/8/8/8/8/8/8 w - - 0 1 extra", fields)) {
        return false;
    }
    FenLayout bad{};
    if (valid_piece_placement("8/8/8/8/8/8/4k3/4K3", bad) ||
        valid_piece_placement("4k3/8/8/8/8/8/8/P3K3", bad) ||
        valid_piece_placement("p3k3/8/8/8/8/8/8/4K3", bad)) {
        return false;
    }
    if (valid_castling("KK", layout) || valid_castling("KQkqx", layout)) {
        return false;
    }

    FenLayout ep_layout{};
    if (!valid_piece_placement("4k3/8/8/4p3/8/8/8/4K3", ep_layout)) {
        return false;
    }
    return valid_en_passant("e6", "w", "0", ep_layout) &&
           !valid_en_passant("e6", "w", "1", ep_layout) &&
           !valid_en_passant("e3", "w", "0", ep_layout) &&
           !valid_castling("K", ep_layout);
}());

} // namespace

bool valid_fen_syntax(std::string_view fen) noexcept {
    std::array<std::string_view, 6> fields{};
    FenLayout layout;
    return split_fen_fields(fen, fields) && valid_piece_placement(fields[0], layout) &&
           (fields[1] == "w" || fields[1] == "b") && valid_castling(fields[2], layout) &&
           valid_en_passant(fields[3], fields[1], fields[4], layout) && valid_counter(fields[4], true, 255) &&
           valid_counter(fields[5], false, 32768);
}

} // namespace koi::detail
