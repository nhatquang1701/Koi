#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "koi/detail/no_init_array.hpp"
#include "koi/move.hpp"

namespace koi {

class GameState;

enum class PositionErrorCode : std::uint8_t { malformed_fen, illegal_position };

struct PositionError {
    PositionErrorCode code;
    std::string message;
};

// Claimable outcomes are reported separately from automatic terminal draws.
// The UCI layer still returns a legal move when a claim is available.
enum class DrawStatus : std::uint8_t {
    none,
    claimable_threefold,
    claimable_fifty_move,
    automatic_fivefold,
    automatic_seventy_five_move,
    dead_position,
};

struct SearchNodeInfo {
    std::uint64_t position_key = 0;
    const std::array<std::array<std::uint64_t, 7>, 2>* piece_bitboards = nullptr;
    std::uint16_t halfmove_clock = 0;
    Color side_to_move = Color::white;
    DrawStatus draw_status = DrawStatus::none;
    std::uint8_t piece_count = 0;
    bool in_check = false;
    bool has_quick_legal_move = false;
    bool repetition_history_suppressed : 1 = false;
    bool repetition_sensitive : 1 = false;

    [[nodiscard]] constexpr bool has_non_pawn_material(const Color color) const noexcept {
        if (piece_bitboards == nullptr) {
            return false;
        }
        const auto& side = (*piece_bitboards)[color == Color::white ? 0U : 1U];
        return (side[static_cast<std::size_t>(PieceType::knight)] |
                side[static_cast<std::size_t>(PieceType::bishop)] |
                side[static_cast<std::size_t>(PieceType::rook)] |
                side[static_cast<std::size_t>(PieceType::queen)]) != 0ULL;
    }

    [[nodiscard]] constexpr std::uint64_t pawn_key() const noexcept {
        if (piece_bitboards == nullptr) {
            return 0ULL;
        }
        constexpr std::size_t pawn = static_cast<std::size_t>(PieceType::pawn);
        std::uint64_t value = (*piece_bitboards)[0][pawn] ^
            (*piece_bitboards)[1][pawn] * 0xD6E8FEB86659FD93ULL;
        value += 0x9E3779B97F4A7C15ULL;
        value = (value ^ (value >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        value = (value ^ (value >> 27U)) * 0x94D049BB133111EBULL;
        return value ^ (value >> 31U);
    }
};
static_assert(sizeof(SearchNodeInfo) == 24U,
              "SearchNodeInfo must stay compact (24 bytes)");

struct QuiescenceNodeInfo {
    std::uint64_t position_key = 0;
    std::uint16_t halfmove_clock = 0;
    Color side_to_move = Color::white;
    DrawStatus draw_status = DrawStatus::none;
    bool in_check = false;
    bool has_quick_legal_move = false;
    bool repetition_history_suppressed = false;
    bool repetition_sensitive = false;
};
static_assert(sizeof(QuiescenceNodeInfo) == 16U,
              "QuiescenceNodeInfo must fit in two 64-bit return registers");

struct PositionKeyAndSide {
    std::uint64_t position_key = 0;
    Color side_to_move = Color::white;
    bool in_check = false;
};

struct ExchangeSnapshot {
    const std::array<std::array<std::uint64_t, 7>, 2>* piece_bitboards = nullptr;
    std::uint64_t occupied = 0;
    Color side_to_move = Color::white;
};

enum class MoveKind : std::uint8_t { quiet, capture, en_passant, castling, promotion };

enum class CheckFlagMode : std::uint8_t {
    all_moves,
    quiet_moves_only,
};

struct MoveMetadata {
    // Deliberately no default member initializers beyond Move's own sentinel:
    // the search hot path stores these in fixed 256-entry lists where only the
    // first `size()` entries are ever read, so a per-node value-initialization
    // of the whole list would write ~10 KiB for nothing.  Use `MoveMetadata{}`
    // when a zeroed record is wanted.
    Move move;
    PieceType moving_piece;
    PieceType captured_piece;
    MoveKind kind;
    bool gives_check;
    bool see_computed;
    std::int16_t see_score;
    std::int32_t ordering_score;
    // A generated metadata record is valid only for this exact position.
    // Keeping the key here lets the fast make path reject stale records
    // without rebuilding a native legal-move list.
    std::uint64_t position_key;
    // Internal provenance token.  It is deliberately not part of the public
    // UCI surface; zero means the record was not produced by Koi's generator.
    std::uint64_t validation_token;

    [[nodiscard]] constexpr bool is_capture() const noexcept {
        return kind == MoveKind::capture || kind == MoveKind::en_passant;
    }
};

namespace detail {
[[nodiscard]] int static_exchange_gain(const GameState&, const MoveMetadata&) noexcept;
}

inline constexpr std::size_t kMaximumLegalMoves = 256;

class MoveMetadataList {
public:
    using iterator = MoveMetadata*;
    using const_iterator = const MoveMetadata*;

    // The storage is intentionally left uninitialized: only the first
    // `size()` entries are ever read, and the search hot path allocates one of
    // these per node.  NoInitArray starts each entry's lifetime on first write
    // instead of storing Move's no-move sentinel into all 256 entries, and
    // copying stays restricted to the live prefix for the same reason (a
    // wholesale copy would carry the untouched tail).
    MoveMetadataList() noexcept = default;
    MoveMetadataList(const MoveMetadataList& other) noexcept { copy_from(other); }
    MoveMetadataList& operator=(const MoveMetadataList& other) noexcept {
        if (this != &other) {
            copy_from(other);
        }
        return *this;
    }
    MoveMetadataList(MoveMetadataList&& other) noexcept { copy_from(other); }
    MoveMetadataList& operator=(MoveMetadataList&& other) noexcept {
        if (this != &other) {
            copy_from(other);
        }
        return *this;
    }
    ~MoveMetadataList() = default;

    [[nodiscard]] constexpr std::size_t size() const noexcept { return size_; }
    [[nodiscard]] constexpr bool empty() const noexcept { return size_ == 0; }
    [[nodiscard]] MoveMetadata& front() noexcept { return storage_[0]; }
    [[nodiscard]] const MoveMetadata& front() const noexcept { return storage_[0]; }
    [[nodiscard]] MoveMetadata& back() noexcept { return storage_[size_ - 1]; }
    [[nodiscard]] const MoveMetadata& back() const noexcept { return storage_[size_ - 1]; }
    [[nodiscard]] MoveMetadata& operator[](std::size_t index) noexcept { return storage_[index]; }
    [[nodiscard]] const MoveMetadata& operator[](std::size_t index) const noexcept {
        return storage_[index];
    }
    [[nodiscard]] iterator begin() noexcept { return storage_.data(); }
    [[nodiscard]] const_iterator begin() const noexcept { return storage_.data(); }
    [[nodiscard]] const_iterator cbegin() const noexcept { return storage_.data(); }
    [[nodiscard]] iterator end() noexcept { return storage_.data() + size_; }
    [[nodiscard]] const_iterator end() const noexcept { return storage_.data() + size_; }
    [[nodiscard]] const_iterator cend() const noexcept { return storage_.data() + size_; }

    constexpr void clear() noexcept { size_ = 0; }

    [[nodiscard]] bool push_back(const MoveMetadata& metadata) noexcept {
        if (size_ >= kMaximumLegalMoves) {
            return false;
        }
        storage_[size_++] = metadata;
        return true;
    }

    constexpr void resize(std::size_t size) noexcept {
        size_ = std::min(size, kMaximumLegalMoves);
    }

private:
    void copy_from(const MoveMetadataList& other) noexcept {
        size_ = other.size_;
        for (std::size_t index = 0; index < size_; ++index) {
            storage_[index] = other.storage_[index];
        }
    }

    detail::NoInitArray<MoveMetadata, kMaximumLegalMoves> storage_;
    std::size_t size_ = 0;
};

struct PositionFeatures {
    std::array<Piece, 64> board{};
    std::array<std::uint64_t, 2> attacked_squares{};
    // Bitboards captured at extraction time so consumers do not have to rebuild
    // them from `board`.  `occupied == 0` marks synthetic features (hand-built
    // fixtures, empty boards); consumers must fall back to scanning `board`.
    std::uint64_t occupied = 0;
    std::array<std::uint64_t, 2> colors{};
    std::array<std::uint64_t, 2> pawns{};
    // Mobility of the piece standing on each square (own pieces excluded),
    // valid only when `occupied != 0`.
    std::array<std::uint8_t, 64> piece_mobility{};
    std::array<std::uint16_t, 2> mobility{};
    std::array<Square, 2> king_squares{};
    std::array<std::uint8_t, 2> pawn_file_masks{};
    std::array<std::uint8_t, 2> development{};
    std::array<std::uint8_t, 2> center_control{};
    std::array<std::uint8_t, 2> king_zone_attacks{};
    std::uint8_t castling_rights = 0;
    std::uint8_t game_phase = 0;
    std::uint16_t fullmove_number = 1;
    Color side_to_move = Color::white;
};

// Diagnostic-only state comparison data.  The native position remains the
// production authority; this snapshot exists to prove that the compatibility
// mirror has not drifted while it is still used by legacy consumers.
struct PositionConsistencySnapshot {
    std::string native_fen;
    std::string shadow_fen;
    std::vector<std::string> native_legal_moves;
    std::vector<std::string> shadow_legal_moves;
    std::uint64_t native_position_key = 0;
    std::uint64_t shadow_position_key = 0;
    std::uint8_t native_castling_rights = 0;
    std::uint8_t shadow_castling_rights = 0;
    Square native_en_passant_square{};
    Square shadow_en_passant_square{};
    std::uint16_t native_halfmove_clock = 0;
    std::uint16_t shadow_halfmove_clock = 0;
    std::uint16_t native_fullmove_number = 0;
    std::uint16_t shadow_fullmove_number = 0;
    std::size_t native_repetition_count = 0;
    std::size_t shadow_repetition_count = 0;
    bool native_repetition_sensitive = false;
    bool shadow_repetition_sensitive = false;
    bool native_can_claim_threefold_repetition = false;
    bool shadow_can_claim_threefold_repetition = false;
    bool native_is_automatic_fivefold_repetition = false;
    bool shadow_is_automatic_fivefold_repetition = false;
    bool native_in_check = false;
    bool shadow_in_check = false;
    Color native_side_to_move = Color::white;
    Color shadow_side_to_move = Color::white;

    [[nodiscard]] bool operator==(const PositionConsistencySnapshot&) const = default;

    [[nodiscard]] bool consistent() const noexcept {
        // The shadow keeps the halfmove clock in a byte, so a replay past 255
        // reversible plies wraps it to zero while the native clock clamps.
        // Past the 75-move rule the exact value changes no decision, so a
        // saturated native clock accepts the wrapped shadow value.
        const bool halfmove_clock_agrees =
            native_halfmove_clock == shadow_halfmove_clock || native_halfmove_clock >= 255;
        return native_fen == shadow_fen &&
            native_legal_moves == shadow_legal_moves &&
            native_castling_rights == shadow_castling_rights &&
            native_en_passant_square == shadow_en_passant_square &&
            halfmove_clock_agrees &&
            native_fullmove_number == shadow_fullmove_number &&
            native_repetition_count == shadow_repetition_count &&
            native_repetition_sensitive == shadow_repetition_sensitive &&
            native_can_claim_threefold_repetition == shadow_can_claim_threefold_repetition &&
            native_is_automatic_fivefold_repetition == shadow_is_automatic_fivefold_repetition &&
            native_in_check == shadow_in_check &&
            native_side_to_move == shadow_side_to_move;
    }
};

namespace detail {

// Builds the native/shadow consistency diagnostic snapshot.  Declared here
// (and friended below) so the GameState facade does not carry the diagnostic
// aggregation itself; the implementation lives in detail/consistency.cpp.
[[nodiscard]] PositionConsistencySnapshot build_consistency_snapshot(const GameState& state);

} // namespace detail

inline constexpr std::uint8_t kWhiteKingSideCastling = 0x1;
inline constexpr std::uint8_t kWhiteQueenSideCastling = 0x2;
inline constexpr std::uint8_t kBlackKingSideCastling = 0x4;
inline constexpr std::uint8_t kBlackQueenSideCastling = 0x8;
inline constexpr std::uint8_t kAllCastlingRights =
    kWhiteKingSideCastling | kWhiteQueenSideCastling |
    kBlackKingSideCastling | kBlackQueenSideCastling;

struct TablebaseSnapshot {
    std::array<std::array<std::uint64_t, 6>, 2> piece_bitboards{};
    Color side_to_move = Color::white;
    Square en_passant_square{};
    std::uint16_t halfmove_clock = 0;
    std::uint8_t castling_rights = 0;

    [[nodiscard]] std::size_t piece_count() const noexcept;
};

class GameState {
public:
    GameState();
    GameState(const GameState&);
    GameState(GameState&&) noexcept;
    GameState& operator=(const GameState&);
    GameState& operator=(GameState&&) noexcept;
    ~GameState();

    [[nodiscard]] static GameState startpos();
    [[nodiscard]] static std::expected<GameState, PositionError> from_fen(std::string_view fen);
    [[nodiscard]] std::string fen() const;
    [[nodiscard]] Color side_to_move() const noexcept;
    [[nodiscard]] Piece piece_at(Square square) const noexcept;
    // Forwards Position::copy_board_to; see that declaration.
    void copy_board_to(std::span<Piece, 64> output) const noexcept;
    [[nodiscard]] std::vector<Move> legal_moves() const;
    // Allocation-free legal generation for hot callers. The output preserves
    // the same deterministic ordering as legal_moves(); the returned value is
    // the total legal move count, and a span smaller than that count receives
    // only its first entries. Forwards Position::legal_moves_into.
    [[nodiscard]] std::size_t legal_moves_into(std::span<Move> output) const noexcept;
    // Stops legal generation once `limit` legal moves are counted.
    [[nodiscard]] std::size_t count_legal_moves_up_to(std::size_t limit) const noexcept;
    // Read-only bitboard evasion counter for legal quiet queen/rook checks.
    // Forwards Position::count_evasions_after_quiet_slider_check_up_to.
    [[nodiscard]] std::optional<std::size_t> count_evasions_after_quiet_slider_check_up_to(
        Move move, std::size_t limit) const noexcept;
    // True as soon as one legal move is found, without generating the rest.
    // Forwards Position::has_legal_move; quiescence uses it to keep terminal
    // precedence when a stand-pat cutoff returns before tactical generation.
    [[nodiscard]] bool has_legal_move() const noexcept;
    // True as soon as one legal checking move is found, without generating the rest.
    [[nodiscard]] bool has_legal_checking_move() const noexcept;
    // True as soon as one legal capture, promotion, or checking move is found,
    // without generating quiet non-checking moves.
    [[nodiscard]] bool has_legal_tactical_or_checking_move() const noexcept;
    [[nodiscard]] PositionConsistencySnapshot consistency_snapshot() const;
    // Cheap search-boundary mirror check. The exhaustive consistency snapshot
    // remains available for tests and incident reports.
    [[nodiscard]] bool native_shadow_consistent() const noexcept;
    [[nodiscard]] std::vector<MoveMetadata> legal_moves_with_metadata() const;
    void legal_moves_with_metadata(MoveMetadataList& moves,
                                   bool include_check_flags = true,
                                   bool include_see = true,
                                   CheckFlagMode check_flag_mode = CheckFlagMode::all_moves) const noexcept;
    // Generates all legal evasions while checked, or only captures,
    // promotions, and checking moves otherwise. The return value reports
    // whether any legal move exists, even when a quiet non-checking move was
    // intentionally omitted from the output.
    [[nodiscard]] bool legal_tactical_moves_with_metadata(
        MoveMetadataList& moves, bool include_quiet_checks = true,
        bool include_see = true,
        CheckFlagMode check_flag_mode = CheckFlagMode::all_moves) const noexcept;
    // Search-only move generation variants: read the native mailbox directly
    // without copying and skip validation-token hashing when shadow tracking is
    // detached (make_search_move consumes these internal records directly).
    void legal_search_moves_with_metadata(
        MoveMetadataList& moves, bool include_check_flags = true,
        CheckFlagMode check_flag_mode = CheckFlagMode::all_moves) const noexcept;
    [[nodiscard]] bool legal_tactical_search_moves_with_metadata(
        MoveMetadataList& moves, bool include_quiet_checks = true,
        bool known_has_legal_move = false) const noexcept;
    // Generates only captures, en-passant, and promotions for staged move
    // ordering. Returns true if only tactical moves were generated (quiets
    // deferred), or false if compatibility mirror tracking forced full movegen.
    [[nodiscard]] bool legal_tactical_only_search_moves_with_metadata(
        MoveMetadataList& moves) const noexcept;
    // Appends legal quiet (non-capture, non-promotion) moves with quiet check
    // flags after tactical moves already in `moves`.
    void append_quiet_search_moves_with_metadata(
        MoveMetadataList& moves) const noexcept;
    // Validates one speculative move (e.g. a TT move) and fills search metadata
    // without generating the full legal move list. Leaves SEE uncomputed.
    [[nodiscard]] bool try_legal_search_move_metadata(
        const Move& move, MoveMetadata& metadata) const noexcept;
    // Fast-path legal quiet move check that avoids building full MoveMetadata
    // or probing enemy king rays when only the moving piece type is needed.
    [[nodiscard]] bool try_legal_quiet_move_piece(
        const Move& move, PieceType& moving_piece) const noexcept;
    [[nodiscard]] std::optional<MoveMetadata> describe_move(const Move&) const noexcept;
    [[nodiscard]] PositionFeatures position_features() const noexcept;
    // Output-parameter form of position_features(): fills an existing snapshot
    // in place so hot evaluator/search fetches do not materialize a return
    // temporary first. Cache behavior, contents, and thread safety are
    // identical; see detail::FeatureState::get_or_compute_into. Returns true
    // when the call missed the cache and rebuilt the snapshot, so callers can
    // account extractions without reading position_feature_cache_misses()
    // before and after.
    [[nodiscard]] bool position_features_into(PositionFeatures& out) const noexcept;
    // Cache-free fetch for the evaluator path, which evaluates each position at
    // most once per evaluation-cache window: the FeatureState slot (keyed by
    // ply/history_size) has ~0 hit rate there and only adds lock, counter, and
    // copy overhead. Value-initializes `out` and runs the same native builder,
    // so the result stays value-identical to a FeatureState rebuild.
    void position_features_uncached(PositionFeatures& out) const noexcept;
    // Diagnostic-only count of cache rebuilds. Search uses this to verify that
    // make/unmake restores parent feature snapshots instead of rebuilding them.
    [[nodiscard]] std::uint64_t position_feature_cache_misses() const noexcept;
    [[nodiscard]] TablebaseSnapshot tablebase_snapshot() const noexcept;
    [[nodiscard]] bool is_legal(const Move& move) const noexcept;
    bool make_move(const Move& move) noexcept;
    // Validates metadata against both native and shadow legality authorities.
    bool make_legal_move(const MoveMetadata& metadata) noexcept;
    // Fast transactional path for metadata returned by
    // legal_moves_with_metadata() for this unchanged position. Native legal
    // generation is authoritative; the shadow board is still updated and
    // compared after the move so divergence rolls the transaction back.
    bool make_generated_move(const MoveMetadata& metadata) noexcept;
    // Search-only fast path. Native legality remains authoritative and the
    // compatibility board is still updated transactionally; the mirror check
    // is performed at search boundaries to avoid repeating the same 12-piece
    // comparison at every interior node.
    bool make_search_move(const MoveMetadata& metadata) noexcept;
    bool make_search_move(const MoveMetadata& metadata, PositionKeyAndSide& child_out) noexcept;
    // Search-only: stop maintaining the vendored compatibility board for this
    // state and every state copied from it. Search never reads the shadow, so
    // detaching removes a second board copy from each interior make/unmake.
    // Public API states must keep mirror tracking enabled because legacy
    // consumers (Polyglot, diagnostics, shadow verification) rely on it.
    void detach_mirror() noexcept;
    bool unmake_move() noexcept;
    bool make_null_move() noexcept;
    bool make_null_move(std::uint64_t& child_key) noexcept;
    bool unmake_null_move() noexcept;
    [[nodiscard]] bool is_capture(const Move& move) const noexcept;
    // Fast native check probe used by the search when regular move metadata
    // intentionally omits capture check flags.
    [[nodiscard]] bool move_gives_check(const Move& move) const noexcept;
    [[nodiscard]] bool in_check() const noexcept;
    [[nodiscard]] bool in_check(Color color) const noexcept;
    [[nodiscard]] std::uint64_t checkers() const noexcept;
    [[nodiscard]] bool has_non_pawn_material(Color color) const noexcept;
    // True when the current position has already occurred once in the
    // reversible move history. Null-move pruning must treat this twofold
    // state conservatively because a null move can create a false cutoff.
    [[nodiscard]] bool is_repetition_sensitive() const noexcept;
    // Draw conditions that can be checked after legal move generation. A
    // caller that needs checkmate/stalemate must still inspect legal_moves().
    [[nodiscard]] bool is_draw_by_rule() const noexcept;
    [[nodiscard]] bool is_terminal() const noexcept;
    [[nodiscard]] std::uint64_t position_key() const noexcept;
    [[nodiscard]] PositionKeyAndSide position_key_and_side() const noexcept;
    // Search-only fingerprint of reversible ancestor position keys. It is
    // intentionally separate from position_key(), which remains the public
    // board/repetition identity used by UCI and search-session cancellation.
    [[nodiscard]] std::uint64_t repetition_history_fingerprint() const noexcept;
    // Search-only marker for a speculative null-move branch. It prevents
    // artificial null descendants from sharing regular TT bounds with legal
    // positions that happen to have the same board and rule-clock values.
    [[nodiscard]] bool repetition_history_suppressed() const noexcept;
    // Search-only structural key for the adaptive pawn-history table.
    [[nodiscard]] std::uint64_t pawn_key() const noexcept;
    // Incrementally maintained occupancy for one piece type and color. The
    // search uses it for cheap material and king correction-history keys
    // without rebuilding a feature snapshot.
    [[nodiscard]] std::uint64_t piece_bitboard(PieceType type, Color color) const noexcept;
    [[nodiscard]] const std::array<std::array<std::uint64_t, 7>, 2>& piece_bitboards() const noexcept;
    // Incrementally maintained occupancy of both colors.
    [[nodiscard]] std::uint64_t occupied_squares() const noexcept;
    [[nodiscard]] ExchangeSnapshot exchange_snapshot() const noexcept;
    // Total piece count of both colors, kings included.  Forwards to the
    // native position's maintained bitboards.
    [[nodiscard]] std::size_t piece_count() const noexcept;
    // Standard chess phase from the native piece bitboards: N/B = 1, R = 2,
    // Q = 4 per color, clamped at 24. Matches PositionFeatures::game_phase
    // without building a feature snapshot.
    [[nodiscard]] int game_phase() const noexcept;
    [[nodiscard]] std::uint64_t polyglot_key() const noexcept;
    [[nodiscard]] std::uint8_t castling_rights() const noexcept;
    [[nodiscard]] Square en_passant_square() const noexcept;
    [[nodiscard]] std::uint16_t halfmove_clock() const noexcept;
    [[nodiscard]] std::uint16_t fullmove_number() const noexcept;
    [[nodiscard]] std::size_t repetition_count() const noexcept;
    [[nodiscard]] bool can_claim_threefold_repetition() const noexcept;
    [[nodiscard]] bool can_claim_fifty_move_draw() const noexcept;
    [[nodiscard]] bool is_automatic_fivefold_repetition() const noexcept;
    [[nodiscard]] bool is_automatic_seventy_five_move_draw() const noexcept;
    [[nodiscard]] bool is_dead_position() const noexcept;
    [[nodiscard]] DrawStatus draw_status() const noexcept;
    // Overload taking a precomputed repetition_count() so one history scan can
    // serve both the draw status and is_repetition_sensitive() for the same
    // unchanged position.
    [[nodiscard]] DrawStatus draw_status(std::size_t repetitions) const noexcept;
    [[nodiscard]] SearchNodeInfo search_node_info() const noexcept;
    [[nodiscard]] QuiescenceNodeInfo quiescence_node_info() const noexcept;
    // A claimable draw is an option for the side to move, not an automatic
    // terminal result. Search must still consider legal continuations.
    [[nodiscard]] bool is_claimable_draw() const noexcept;
    // Dead positions and automatic rule draws end the game immediately.
    [[nodiscard]] bool is_forced_draw() const noexcept;

private:
    [[nodiscard]] int direct_static_exchange_gain(const MoveMetadata&) const noexcept;
    // Shared body of metadata_for_native_move. Fills `out` and returns false
    // when the move cannot be described; the optional-returning wrapper stays
    // for non-hot callers.
    [[nodiscard]] bool fill_native_move_metadata(
        const Move&, bool include_check_flags, CheckFlagMode check_flag_mode,
        MoveMetadata& out) const noexcept;
    [[nodiscard]] std::optional<MoveMetadata> metadata_for_native_move(
        const Move&, bool include_check_flags, CheckFlagMode check_flag_mode) const noexcept;
    bool apply_generated_move(const MoveMetadata&, bool verify_shadow_legality,
                              bool verify_mirror) noexcept;
    void legal_moves_with_metadata_impl(MoveMetadataList&, bool include_check_flags,
                                        bool include_see, CheckFlagMode check_flag_mode,
                                        bool include_validation_token) const noexcept;
    [[nodiscard]] bool legal_tactical_moves_with_metadata_impl(
        MoveMetadataList&, bool include_quiet_checks, bool include_see,
        CheckFlagMode check_flag_mode, bool include_validation_token,
        bool known_has_legal_move = false) const noexcept;
    void finalize_metadata(MoveMetadataList&, std::uint64_t position_key,
                           bool include_see, bool include_validation_token = true) const noexcept;

    friend int detail::static_exchange_gain(const GameState&, const MoveMetadata&) noexcept;
    friend PositionConsistencySnapshot detail::build_consistency_snapshot(const GameState&);

    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace koi
