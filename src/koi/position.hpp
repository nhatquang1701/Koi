#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "koi/move.hpp"

namespace koi {

enum class DrawStatus : std::uint8_t;
class MoveMetadataList;

class Position {
public:
    Position();
    explicit Position(std::string_view fen);
    Position(const Position&);
    Position(Position&&) noexcept;
    Position& operator=(const Position&);
    Position& operator=(Position&&) noexcept;
    ~Position();

    [[nodiscard]] std::string fen() const;
    [[nodiscard]] Color side_to_move() const noexcept;
    [[nodiscard]] Piece piece_at(Square square) const noexcept;
    // Copies the native mailbox into `output` in square-index order (one block
    // copy). Bulk callers such as SEE context construction avoid 64 cross-TU
    // piece_at calls per snapshot.
    void copy_board_to(std::span<Piece, 64> output) const noexcept;
    // Direct read-only view of the 64-square native mailbox for hot callers.
    [[nodiscard]] const std::array<Piece, 64>& board_squares() const noexcept;
    [[nodiscard]] std::vector<Move> legal_moves() const;
    // Allocation-free legal generation for hot callers. The output preserves
    // the same deterministic ordering as legal_moves(); the returned value is
    // the total legal move count, and a span smaller than that count receives
    // only its first entries (internal callers always pass the 256-move
    // maximum, so truncation only affects external users).
    [[nodiscard]] std::size_t legal_moves_into(std::span<Move> output) const noexcept;
    // Stops pseudo-legal generation once `limit` legal moves are counted.
    [[nodiscard]] std::size_t count_legal_moves_up_to(std::size_t limit) const noexcept;
    // Read-only bitboard equivalent of make_move(move) + count_legal_moves_up_to(limit)
    // for legal quiet queen/rook checking moves. Returns std::nullopt when the
    // move is not a legal quiet queen/rook move or does not give check with
    // fewer than `limit` legal king responses.
    [[nodiscard]] std::optional<std::size_t> count_evasions_after_quiet_slider_check_up_to(
        Move move, std::size_t limit) const noexcept;
    // Tactical-only variant for quiescence: captures, en-passant, and
    // promotions, in the same relative order as legal_moves_into().
    [[nodiscard]] std::size_t legal_tactical_moves_into(std::span<Move> output) const noexcept;
    // Tactical moves plus quiet checking moves when not in check (and all legal
    // moves when in check), preserving legal_moves_into() relative order.
    [[nodiscard]] std::size_t legal_tactical_and_checking_moves_into(
        std::span<Move> output) const noexcept;
    void legal_search_metadata_into(
        MoveMetadataList& output,
        bool include_check_flags,
        bool quiet_checks_only) const noexcept;
    [[nodiscard]] bool legal_tactical_search_metadata_into(
        MoveMetadataList& output,
        bool include_quiet_checks,
        bool known_has_legal_move = false) const noexcept;
    void legal_tactical_only_search_metadata_into(
        MoveMetadataList& output) const noexcept;
    void append_quiet_search_metadata_into(
        MoveMetadataList& output) const noexcept;
    // True as soon as one legal move is found, without generating the rest.
    [[nodiscard]] bool has_legal_move() const noexcept;
    // True as soon as one legal checking move is found, without generating the rest.
    [[nodiscard]] bool has_legal_checking_move() const noexcept;
    // True as soon as one legal capture, promotion, or checking move is found,
    // without generating quiet non-checking moves.
    [[nodiscard]] bool has_legal_tactical_or_checking_move() const noexcept;
    [[nodiscard]] bool is_legal(const Move& move) const noexcept;
    [[nodiscard]] bool is_capture(const Move& move) const noexcept;
    // Per-move board facts resolved in one pass: the origin and destination
    // occupants, the en-passant target comparison, and the capture verdict.
    // Hot metadata callers need all of them for the same move, so resolving
    // them once replaces up to six independent piece/en-passant lookups.
    struct MoveFacts {
        bool valid = false;              // endpoints are on-board and not a null move
        bool occupied_from = false;      // the origin square holds a piece
        bool occupied_to = false;        // the destination square holds a piece
        bool own_piece_on_from = false;  // the origin piece belongs to the side to move
        bool en_passant_target = false;  // the destination is the en-passant target square
        Piece from{};
        Piece to{};

        // Identical verdict to is_capture() for the move these facts describe.
        [[nodiscard]] constexpr bool is_capture() const noexcept {
            return own_piece_on_from &&
                ((!to.empty() && to.color != from.color) ||
                 (from.type == PieceType::pawn && to.empty() && en_passant_target));
        }
    };
    [[nodiscard]] MoveFacts move_facts(const Move& move) const noexcept;
    // Combines endpoint/piece legality verification with MoveFacts population
    // so callers validating a single speculative move avoid re-reading board state.
    [[nodiscard]] bool try_legal_move_facts(const Move& move, MoveFacts& facts) const noexcept;
    // Fast quiet-only legality check for speculative TT moves: rejects
    // promotions, occupied destinations, and diagonal pawn moves before
    // running pin/check resolution, returning the moving piece type on success.
    [[nodiscard]] bool try_legal_quiet_move_piece(const Move& move,
                                                  PieceType& moving_piece) const noexcept;
    bool make_move(const Move& move) noexcept;
    // Applies a move that came from this position's legal move generator.
    // Callers must not use this for unvalidated external input.
    struct KeyAndSide {
        std::uint64_t position_key = 0;
        Color side_to_move = Color::white;
        bool in_check = false;
    };
    bool make_generated_move(const Move& move) noexcept;
    bool make_generated_move_if_key(const Move& move, std::uint64_t expected_key) noexcept;
    bool make_generated_move_if_key(const Move& move, std::uint64_t expected_key,
                                    KeyAndSide& child_out) noexcept;
    bool unmake_move() noexcept;
    bool make_null_move() noexcept;
    bool make_null_move(std::uint64_t& child_key) noexcept;
    bool unmake_null_move() noexcept;
    bool apply_uci(std::string_view uci);
    bool unapply();
    bool set_fen(std::string_view fen);
    // Fixture-only parser for synthetic perft/rules positions. It keeps the
    // board structurally parseable but does not enforce strict material,
    // check-state, or king-distance legality rules used by production UCI.
    bool set_fen_unchecked(std::string_view fen);
    [[nodiscard]] std::uint64_t position_key() const noexcept;
    [[nodiscard]] KeyAndSide position_key_and_side() const noexcept;
    // Search-only fingerprint of reversible ancestor position keys since the
    // most recent pawn move, capture, or castling-rights change. Null moves
    // do not contribute to this fingerprint, and move unmake restores it.
    [[nodiscard]] std::uint64_t repetition_history_fingerprint() const noexcept;
    // Search-only marker for the speculative null-move branch. Such a branch
    // suppresses legal repetition and move-clock draws until an irreversible
    // move starts a fresh real-history segment, so it must not share a search
    // bound with an otherwise identical legal position.
    [[nodiscard]] bool repetition_history_suppressed() const noexcept;
    // Key containing only the two pawn bitboards. Search history tables use
    // it so equal pawn structures share experience across otherwise
    // different piece placements and rule-state fields.
    [[nodiscard]] std::uint64_t pawn_key() const noexcept;
    [[nodiscard]] std::size_t piece_count() const noexcept;
    [[nodiscard]] std::uint64_t piece_bitboard(PieceType type, Color color) const noexcept;
    [[nodiscard]] const std::array<std::array<std::uint64_t, 7>, 2>& piece_bitboards() const noexcept;
    [[nodiscard]] int game_phase() const noexcept;
    // Combined occupancy of both colors, maintained by native make/unmake.
    [[nodiscard]] std::uint64_t occupied_squares() const noexcept;
    struct ExchangeSnapshot {
        const std::array<std::array<std::uint64_t, 7>, 2>* piece_bitboards = nullptr;
        std::uint64_t occupied = 0;
        Color side_to_move = Color::white;
    };
    [[nodiscard]] ExchangeSnapshot exchange_snapshot() const noexcept;
    [[nodiscard]] bool in_check() const noexcept;
    [[nodiscard]] bool in_check(Color color) const noexcept;
    [[nodiscard]] std::uint64_t checkers() const noexcept;
    [[nodiscard]] bool has_non_pawn_material(Color color) const noexcept;
    [[nodiscard]] std::uint8_t castling_rights() const noexcept;
    [[nodiscard]] Square en_passant_square() const noexcept;
    [[nodiscard]] std::size_t repetition_count() const noexcept;
    [[nodiscard]] bool can_claim_threefold_repetition() const noexcept;
    [[nodiscard]] bool can_claim_fifty_move_draw() const noexcept;
    [[nodiscard]] bool is_automatic_fivefold_repetition() const noexcept;
    [[nodiscard]] bool is_automatic_seventy_five_move_draw() const noexcept;
    [[nodiscard]] bool is_dead_position() const noexcept;
    [[nodiscard]] DrawStatus draw_status() const noexcept;
    // Overload taking a precomputed repetition_count() so one history scan can
    // serve both the draw status and repetition sensitivity of the same
    // unchanged position.
    [[nodiscard]] DrawStatus draw_status(std::size_t repetitions) const noexcept;
    struct NodeEntrySnapshot {
        std::uint64_t position_key = 0;
        const std::array<std::array<std::uint64_t, 7>, 2>* piece_bitboards = nullptr;
        std::uint16_t halfmove_clock = 0;
        Color side_to_move = Color::white;
        DrawStatus draw_status{};
        std::uint8_t piece_count = 0;
        bool in_check = false;
        bool has_quick_legal_move = false;
        bool repetition_history_suppressed : 1 = false;
        bool repetition_sensitive : 1 = false;
    };
    static_assert(sizeof(NodeEntrySnapshot) == 24U,
                  "NodeEntrySnapshot must stay compact (24 bytes)");
    struct QuiescenceSnapshot {
        std::uint64_t position_key = 0;
        std::uint16_t halfmove_clock = 0;
        Color side_to_move = Color::white;
        DrawStatus draw_status{};
        bool in_check = false;
        bool has_quick_legal_move = false;
        bool repetition_history_suppressed = false;
        bool repetition_sensitive = false;
    };
    static_assert(sizeof(QuiescenceSnapshot) == 16U,
                  "QuiescenceSnapshot must fit in two 64-bit return registers");
    [[nodiscard]] NodeEntrySnapshot node_entry_snapshot() const noexcept;
    [[nodiscard]] QuiescenceSnapshot quiescence_entry_snapshot() const noexcept;
    // A claimable draw is an option for the side to move, not an automatic
    // terminal result. Search must still consider legal continuations.
    [[nodiscard]] bool is_claimable_draw() const noexcept;
    // Dead positions and automatic rule draws end the game immediately.
    [[nodiscard]] bool is_forced_draw() const noexcept;
    [[nodiscard]] bool is_repetition_sensitive() const noexcept;
    [[nodiscard]] bool is_draw_by_rule() const noexcept;
    [[nodiscard]] bool is_terminal() const noexcept;
    [[nodiscard]] std::uint16_t halfmove_clock() const noexcept;
    [[nodiscard]] std::uint16_t fullmove_number() const noexcept;
    // Native rule-history depth (one entry per applied move). Feature caches
    // are keyed by this instead of any adapter depth so the cache index stays
    // owned by the native authority.
    [[nodiscard]] std::size_t history_size() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace koi
