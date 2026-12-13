#include "koi/game_state.hpp"

#include "koi/detail/fen_validation.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <utility>

#include "koi/detail/attack_tables.hpp"
#include "koi/detail/compatibility_mirror.hpp"
#include "koi/detail/feature_state.hpp"
#include "koi/detail/game_state_impl.hpp"
#include "koi/detail/native_check_probe.hpp"
#include "koi/detail/no_init_array.hpp"
#include "koi/detail/polyglot_key.hpp"
#include "koi/detail/static_exchange.hpp"
#include "koi/position.hpp"

namespace koi {

namespace {

using detail::NativeCheckProbe;

constexpr std::uint64_t metadata_validation_token(const std::uint64_t key,
                                                  const MoveMetadata& metadata) noexcept {
    std::uint64_t value = key ^ 0x9E3779B97F4A7C15ULL;
    value ^= static_cast<std::uint64_t>(metadata.move.from().index()) << 1U;
    value ^= static_cast<std::uint64_t>(metadata.move.to().index()) << 8U;
    value ^= static_cast<std::uint64_t>(metadata.move.promotion()) << 15U;
    value ^= static_cast<std::uint64_t>(metadata.moving_piece) << 20U;
    value ^= static_cast<std::uint64_t>(metadata.captured_piece) << 24U;
    value ^= static_cast<std::uint64_t>(metadata.kind) << 28U;
    value ^= static_cast<std::uint64_t>(metadata.gives_check) << 32U;
    value ^= value >> 30U;
    value *= 0xBF58476D1CE4E5B9ULL;
    value ^= value >> 27U;
    value *= 0x94D049BB133111EBULL;
    return value ^ (value >> 31U);
}

static_assert([]() constexpr noexcept {
    constexpr Move e2e4{Square::from_index(12), Square::from_index(28)};
    constexpr Move e2e5{Square::from_index(12), Square::from_index(36)};
    constexpr Move d2e4{Square::from_index(11), Square::from_index(28)};
    constexpr Move e7e8q{Square::from_index(52), Square::from_index(60), Promotion::queen};
    constexpr Move e7e8n{Square::from_index(52), Square::from_index(60), Promotion::knight};

    MoveMetadata base{};
    base.move = e2e4;
    base.moving_piece = PieceType::pawn;
    base.captured_piece = PieceType::none;
    base.kind = MoveKind::quiet;
    base.gives_check = false;

    const std::uint64_t key = 0x123456789ABCDEF0ULL;
    const std::uint64_t token = metadata_validation_token(key, base);
    if (token == 0 || token != metadata_validation_token(key, base)) {
        return false;
    }

    // Search-mutable annotations must not perturb the structural provenance token.
    MoveMetadata annotated = base;
    annotated.see_computed = true;
    annotated.see_score = 320;
    annotated.ordering_score = 9999;
    annotated.position_key = 0xDEADBEEFCAFECAFEULL;
    annotated.validation_token = 0x1111222233334444ULL;
    if (metadata_validation_token(key, annotated) != token) {
        return false;
    }

    if (metadata_validation_token(key ^ 1ULL, base) == token) {
        return false;
    }
    auto diff_from = base;
    diff_from.move = d2e4;
    if (metadata_validation_token(key, diff_from) == token) {
        return false;
    }
    auto diff_to = base;
    diff_to.move = e2e5;
    if (metadata_validation_token(key, diff_to) == token) {
        return false;
    }
    auto promo_q = base;
    promo_q.move = e7e8q;
    promo_q.kind = MoveKind::promotion;
    auto promo_n = promo_q;
    promo_n.move = e7e8n;
    if (metadata_validation_token(key, promo_q) == metadata_validation_token(key, promo_n)) {
        return false;
    }
    auto diff_moving = base;
    diff_moving.moving_piece = PieceType::knight;
    if (metadata_validation_token(key, diff_moving) == token) {
        return false;
    }
    auto diff_captured = base;
    diff_captured.captured_piece = PieceType::pawn;
    if (metadata_validation_token(key, diff_captured) == token) {
        return false;
    }
    auto diff_kind = base;
    diff_kind.kind = MoveKind::capture;
    if (metadata_validation_token(key, diff_kind) == token) {
        return false;
    }
    auto diff_check = base;
    diff_check.gives_check = true;
    if (metadata_validation_token(key, diff_check) == token) {
        return false;
    }
    return true;
}(), "metadata_validation_token invariants failed");

constexpr std::uint64_t kCoreCenterMask =
    (std::uint64_t{1} << 27) | (std::uint64_t{1} << 28) |
    (std::uint64_t{1} << 35) | (std::uint64_t{1} << 36);

std::uint64_t king_zone_mask(std::uint8_t square) noexcept {
    if (square >= Square::kInvalid) {
        return 0;
    }
    return detail::king_attacks(static_cast<int>(square)) |
        (std::uint64_t{1} << square);
}

[[nodiscard]] NativeCheckProbe build_native_check_probe(
    const Position::ExchangeSnapshot& snap) noexcept {
    NativeCheckProbe probe;
    probe.moving_color = snap.side_to_move;
    probe.occupied = snap.occupied;
    if (snap.piece_bitboards != nullptr) {
        const std::size_t side_idx = snap.side_to_move == Color::white ? 0U : 1U;
        const std::size_t opp_idx = 1U - side_idx;
        const auto& bbs = *snap.piece_bitboards;
        probe.enemy_king = bbs[opp_idx][static_cast<std::size_t>(PieceType::king)];
        probe.friendly_rook_queen =
            bbs[side_idx][static_cast<std::size_t>(PieceType::rook)] |
            bbs[side_idx][static_cast<std::size_t>(PieceType::queen)];
        probe.friendly_bishop_queen =
            bbs[side_idx][static_cast<std::size_t>(PieceType::bishop)] |
            bbs[side_idx][static_cast<std::size_t>(PieceType::queen)];
    }
    if (probe.enemy_king != 0 && (probe.enemy_king & (probe.enemy_king - 1)) == 0) {
        const int king_square = static_cast<int>(std::countr_zero(probe.enemy_king));
        probe.king_square = king_square;
        probe.king_slider_rays = detail::rook_pseudo_attacks(king_square) |
            detail::bishop_pseudo_attacks(king_square);
        probe.rook_rays_pre = detail::rook_attacks(king_square, probe.occupied);
        probe.bishop_rays_pre = detail::bishop_attacks(king_square, probe.occupied);
        probe.pawn_check_squares =
            detail::pawn_attackers_of(king_square, probe.moving_color == Color::white);
        probe.knight_check_squares = detail::knight_attacks(king_square);
        probe.king_check_squares = detail::king_attacks(king_square);
        probe.already_checking_sliders =
            ((probe.rook_rays_pre & probe.friendly_rook_queen) |
             (probe.bishop_rays_pre & probe.friendly_bishop_queen)) != 0;
    } else if (probe.enemy_king != 0) {
        const int king_square = static_cast<int>(std::countr_zero(probe.enemy_king));
        probe.king_slider_rays = detail::rook_pseudo_attacks(king_square) |
            detail::bishop_pseudo_attacks(king_square);
    }
    return probe;
}

[[nodiscard]] NativeCheckProbe native_check_probe(const Position& position) noexcept {
    return build_native_check_probe(position.exchange_snapshot());
}

// Recomputes the six inputs native_check_probe() reads via a single
// exchange_snapshot() call and rebuilds `probe` in place only on mismatch.
void ensure_native_check_probe(const Position& position,
                               NativeCheckProbe& probe) noexcept {
    const Position::ExchangeSnapshot snap = position.exchange_snapshot();
    std::uint64_t enemy_king = 0;
    std::uint64_t friendly_rook_queen = 0;
    std::uint64_t friendly_bishop_queen = 0;
    if (snap.piece_bitboards != nullptr) {
        const std::size_t side_idx = snap.side_to_move == Color::white ? 0U : 1U;
        const std::size_t opp_idx = 1U - side_idx;
        const auto& bbs = *snap.piece_bitboards;
        enemy_king = bbs[opp_idx][static_cast<std::size_t>(PieceType::king)];
        friendly_rook_queen =
            bbs[side_idx][static_cast<std::size_t>(PieceType::rook)] |
            bbs[side_idx][static_cast<std::size_t>(PieceType::queen)];
        friendly_bishop_queen =
            bbs[side_idx][static_cast<std::size_t>(PieceType::bishop)] |
            bbs[side_idx][static_cast<std::size_t>(PieceType::queen)];
    }
    if (snap.side_to_move == probe.moving_color &&
        enemy_king == probe.enemy_king &&
        snap.occupied == probe.occupied &&
        friendly_rook_queen == probe.friendly_rook_queen &&
        friendly_bishop_queen == probe.friendly_bishop_queen) {
        return;
    }
    probe = build_native_check_probe(snap);
}

[[nodiscard]] constexpr Position::MoveFacts move_facts_from_snapshot(
    const std::array<Piece, 64>& board,
    const Color side,
    const std::uint8_t ep_sq,
    const Move& move) noexcept {
    Position::MoveFacts facts;
    const std::uint8_t source = move.from().index();
    const std::uint8_t destination = move.to().index();
    if (source >= Square::kInvalid || destination >= Square::kInvalid) {
        return facts;
    }
    facts.valid = true;
    facts.from = board[source];
    facts.to = board[destination];
    facts.occupied_from = !facts.from.empty();
    facts.occupied_to = !facts.to.empty();
    facts.own_piece_on_from = facts.occupied_from && facts.from.color == side;
    facts.en_passant_target = destination == ep_sq;
    return facts;
}

static_assert([]() constexpr noexcept {
    std::array<Piece, 64> board{};
    // e5 (36) = white pawn, d5 (35) = black pawn, d6 (43) = empty EP target,
    // f6 (45) = black knight, g5 (38) = white knight, c3 (18) = white bishop
    board[36] = Piece{PieceType::pawn, Color::white};
    board[35] = Piece{PieceType::pawn, Color::black};
    board[45] = Piece{PieceType::knight, Color::black};
    board[38] = Piece{PieceType::knight, Color::white};
    board[18] = Piece{PieceType::bishop, Color::white};
    constexpr std::uint8_t ep_d6 = 43;

    const auto invalid = move_facts_from_snapshot(board, Color::white, ep_d6, Move::no_move());
    if (invalid.valid || invalid.is_capture()) {
        return false;
    }

    const auto empty_from = move_facts_from_snapshot(
        board, Color::white, ep_d6, Move{Square::from_index(0), Square::from_index(8)});
    if (!empty_from.valid || empty_from.occupied_from || empty_from.own_piece_on_from ||
        empty_from.is_capture()) {
        return false;
    }

    const auto enemy_from = move_facts_from_snapshot(
        board, Color::white, ep_d6, Move{Square::from_index(35), Square::from_index(27)});
    if (!enemy_from.valid || !enemy_from.occupied_from || enemy_from.own_piece_on_from ||
        enemy_from.is_capture()) {
        return false;
    }

    const auto quiet = move_facts_from_snapshot(
        board, Color::white, ep_d6, Move{Square::from_index(36), Square::from_index(44)});
    if (!quiet.valid || !quiet.own_piece_on_from || quiet.occupied_to ||
        quiet.en_passant_target || quiet.is_capture()) {
        return false;
    }

    const auto friendly_dest = move_facts_from_snapshot(
        board, Color::white, ep_d6, Move{Square::from_index(36), Square::from_index(38)});
    if (!friendly_dest.valid || !friendly_dest.own_piece_on_from || !friendly_dest.occupied_to ||
        friendly_dest.is_capture()) {
        return false;
    }

    const auto capture = move_facts_from_snapshot(
        board, Color::white, ep_d6, Move{Square::from_index(36), Square::from_index(45)});
    if (!capture.valid || !capture.own_piece_on_from || !capture.occupied_to ||
        !capture.is_capture()) {
        return false;
    }

    const auto en_passant = move_facts_from_snapshot(
        board, Color::white, ep_d6, Move{Square::from_index(36), Square::from_index(ep_d6)});
    if (!en_passant.valid || !en_passant.own_piece_on_from || en_passant.occupied_to ||
        !en_passant.en_passant_target || !en_passant.is_capture()) {
        return false;
    }

    const auto non_pawn_to_ep = move_facts_from_snapshot(
        board, Color::white, ep_d6, Move{Square::from_index(18), Square::from_index(ep_d6)});
    if (!non_pawn_to_ep.valid || !non_pawn_to_ep.own_piece_on_from ||
        non_pawn_to_ep.occupied_to || !non_pawn_to_ep.en_passant_target ||
        non_pawn_to_ep.is_capture()) {
        return false;
    }

    return true;
}(), "move_facts_from_snapshot invariants failed");

// `facts` must have been resolved from the same position as `probe`;
// `castling` reports whether the move has the castling shape.
bool native_move_gives_check(const Move& move, const Position::MoveFacts& facts,
                             const NativeCheckProbe& probe, const bool castling) noexcept {
    const std::uint8_t source = move.from().index();
    const std::uint8_t destination = move.to().index();
    if (source >= Square::kInvalid || destination >= Square::kInvalid) {
        return false;
    }

    const Color moving_color = probe.moving_color;
    const std::uint64_t enemy_king = probe.enemy_king;
    if (enemy_king == 0) {
        return false;
    }

    const std::uint64_t source_bit = std::uint64_t{1} << source;
    const std::uint64_t destination_bit = std::uint64_t{1} << destination;
    const Piece moving_piece = facts.from;
    std::uint64_t en_passant_victim_bit = 0;
    if (moving_piece.type == PieceType::pawn && facts.en_passant_target &&
        !facts.occupied_to) {
        const int captured_square = static_cast<int>(destination) +
            (moving_color == Color::white ? -8 : 8);
        if (captured_square >= 0 && captured_square < 64) {
            en_passant_victim_bit = std::uint64_t{1} << captured_square;
        }
    }

    const PieceType moved_type = move.promotion() == Promotion::none ? moving_piece.type :
        detail::promotion_piece_type(move.promotion());

    // Common-case fast path: when a single enemy king is present, this move is
    // not castling, no friendly slider already sees the king, and no actually
    // vacated square (source or en-passant victim -- never destination, which
    // stays occupied post-move) sits on the king's current rook/bishop attack
    // rays, discovered check is impossible and pre-move rays give exact direct
    // slider checks without rebuilding occupancy or probing magic tables.
    const bool single_king_probe = probe.king_square >= 0;
    if (single_king_probe && !castling && !probe.already_checking_sliders) {
        const std::uint64_t real_vacated = source_bit | en_passant_victim_bit;
        const std::uint64_t pre_rays = probe.rook_rays_pre | probe.bishop_rays_pre;
        if ((real_vacated & pre_rays) == 0) {
            switch (moved_type) {
                case PieceType::pawn:
                    return (destination_bit & probe.pawn_check_squares) != 0;
                case PieceType::knight:
                    return (destination_bit & probe.knight_check_squares) != 0;
                case PieceType::king:
                    return (destination_bit & probe.king_check_squares) != 0;
                case PieceType::bishop:
                    return (destination_bit & probe.bishop_rays_pre) != 0;
                case PieceType::rook:
                    return (destination_bit & probe.rook_rays_pre) != 0;
                case PieceType::queen:
                    return (destination_bit & pre_rays) != 0;
                default:
                    return false;
            }
        }
    }

    // Fallback path: rebuild post-move occupancy and query outward king rays.
    std::uint64_t occupied = (probe.occupied & ~source_bit & ~en_passant_victim_bit) | destination_bit;

    std::uint8_t rook_source = Square::kInvalid;
    std::uint8_t rook_destination = Square::kInvalid;
    std::uint64_t castling_rook_source_bit = 0;
    if (castling) {
        const bool king_side = destination > source;
        rook_source = static_cast<std::uint8_t>((source / 8) * 8 + (king_side ? 7 : 0));
        rook_destination = static_cast<std::uint8_t>((source / 8) * 8 + (king_side ? 5 : 3));
        castling_rook_source_bit = std::uint64_t{1} << rook_source;
        occupied &= ~castling_rook_source_bit;
        occupied |= std::uint64_t{1} << rook_destination;
    }

    const std::uint64_t king_slider_rays = probe.king_slider_rays;
    const bool rays_known = king_slider_rays != 0;
    const std::uint64_t real_vacated =
        source_bit | en_passant_victim_bit | castling_rook_source_bit;
    const bool maybe_discovered = !rays_known || (real_vacated & king_slider_rays) != 0;
    const bool destination_on_ray = !rays_known ||
        (destination_bit & king_slider_rays) != 0;

    const int king_square = single_king_probe ?
        probe.king_square : static_cast<int>(std::countr_zero(enemy_king));
    std::uint64_t rook_rays_from_king = 0;
    std::uint64_t bishop_rays_from_king = 0;
    bool rook_rays_ready = false;
    bool bishop_rays_ready = false;
    const auto rook_rays = [&]() noexcept {
        if (!rook_rays_ready) {
            rook_rays_from_king = detail::rook_attacks(king_square, occupied);
            rook_rays_ready = true;
        }
        return rook_rays_from_king;
    };
    const auto bishop_rays = [&]() noexcept {
        if (!bishop_rays_ready) {
            bishop_rays_from_king = detail::bishop_attacks(king_square, occupied);
            bishop_rays_ready = true;
        }
        return bishop_rays_from_king;
    };

    // Direct check: the moving piece attacks the king from its destination.
    bool direct_check = false;
    switch (moved_type) {
        case PieceType::pawn:
            direct_check = single_king_probe ?
                (destination_bit & probe.pawn_check_squares) != 0 :
                (detail::pawn_attacks(destination, moving_color == Color::white) & enemy_king) != 0;
            break;
        case PieceType::knight:
            direct_check = single_king_probe ?
                (destination_bit & probe.knight_check_squares) != 0 :
                (detail::knight_attacks(destination) & enemy_king) != 0;
            break;
        case PieceType::king:
            direct_check = single_king_probe ?
                (destination_bit & probe.king_check_squares) != 0 :
                (detail::king_attacks(destination) & enemy_king) != 0;
            break;
        case PieceType::bishop:
            if (destination_on_ray &&
                (!rays_known ||
                 (detail::bishop_pseudo_attacks(king_square) & destination_bit) != 0)) {
                direct_check = (detail::bishop_pseudo_attacks(king_square) & destination_bit) != 0 &&
                    (detail::between_mask(king_square, destination) & occupied) == 0;
            }
            break;
        case PieceType::rook:
            if (destination_on_ray &&
                (!rays_known ||
                 (detail::rook_pseudo_attacks(king_square) & destination_bit) != 0)) {
                direct_check = (detail::rook_pseudo_attacks(king_square) & destination_bit) != 0 &&
                    (detail::between_mask(king_square, destination) & occupied) == 0;
            }
            break;
        case PieceType::queen:
            if (destination_on_ray &&
                ((detail::rook_pseudo_attacks(king_square) |
                  detail::bishop_pseudo_attacks(king_square)) & destination_bit) != 0) {
                direct_check = (detail::between_mask(king_square, destination) & occupied) == 0;
            }
            break;
        default:
            break;
    }
    if (castling && rook_destination < Square::kInvalid) {
        const std::uint64_t rook_dest_bit = std::uint64_t{1} << rook_destination;
        if ((detail::rook_pseudo_attacks(king_square) & rook_dest_bit) != 0 &&
            (detail::between_mask(king_square, rook_destination) & occupied) == 0) {
            direct_check = true;
        }
    }
    if (direct_check) {
        return true;
    }

    // Discovered check: an unmoved friendly slider now sees the king.
    if (maybe_discovered) {
        std::uint64_t friendly_rook_queen = probe.friendly_rook_queen;
        std::uint64_t friendly_bishop_queen = probe.friendly_bishop_queen;
        friendly_rook_queen &= ~source_bit;
        friendly_bishop_queen &= ~source_bit;
        if (castling) {
            friendly_rook_queen &= ~castling_rook_source_bit;
            friendly_bishop_queen &= ~castling_rook_source_bit;
        }
        const std::uint64_t rq_cand = friendly_rook_queen != 0
            ? (detail::rook_pseudo_attacks(king_square) & friendly_rook_queen)
            : 0ULL;
        if (rq_cand != 0 && (rook_rays() & rq_cand) != 0) {
            return true;
        }
        const std::uint64_t bq_cand = friendly_bishop_queen != 0
            ? (detail::bishop_pseudo_attacks(king_square) & friendly_bishop_queen)
            : 0ULL;
        if (bq_cand != 0 && (bishop_rays() & bq_cand) != 0) {
            return true;
        }
    }
    return false;
}

// Single-move entry point.  It resolves the board facts for a move outside a
// generated list and reuses the caller's cached invariant probe
// (GameState::move_gives_check), which must have been validated against this
// same position.
bool native_move_gives_check(const Position& position, const Move& move,
                             const NativeCheckProbe& probe) noexcept {
    const Position::MoveFacts facts = position.move_facts(move);
    const bool castling = facts.from.type == PieceType::king &&
        std::abs(static_cast<int>(move.to().index() % 8) -
                 static_cast<int>(move.from().index() % 8)) == 2;
    return native_move_gives_check(move, facts, probe, castling);
}

// Native position plus the mirror check authority.  A null mirror means mirror
// tracking is detached (the search path), which selects the native probe.
struct NativeMetadataContext {
    const Position* position = nullptr;
    const detail::CompatibilityMirror* mirror = nullptr;
};

// Shared metadata body for one generated move.  `facts` is resolved from
// `context->position` for `move`, and `probe` from the same position; the
// resulting values are identical to the former per-move accessor calls.
bool fill_move_metadata_from_facts(const NativeMetadataContext& context, const Move& move,
                                   const Position::MoveFacts& facts,
                                   const NativeCheckProbe& probe,
                                   const bool include_check_flags,
                                   const CheckFlagMode check_flag_mode,
                                   MoveMetadata& metadata) noexcept {
    if (!facts.valid || !facts.own_piece_on_from) {
        return false;
    }
    const Piece moving = facts.from;
    // Field-wise reset instead of `metadata = MoveMetadata{}`.  The move
    // description below is written on every accepted path, but the check/SEE
    // guards keep their reset value: `gives_check` is read whenever check
    // analysis is skipped, `see_computed` gates every lazy SEE reader, and
    // `see_score` is passed to pruning for non-captures too.  The remaining
    // fields (`ordering_score`, `position_key`, `validation_token`) are always
    // written by ordering/the picker or a generator stamping pass before any
    // reader observes them.
    metadata.move = move;
    metadata.moving_piece = moving.type;
    metadata.captured_piece = facts.occupied_to ? facts.to.type : PieceType::none;
    metadata.kind = MoveKind::quiet;
    metadata.gives_check = false;
    metadata.see_computed = false;
    metadata.see_score = 0;
    if (move.promotion() != Promotion::none) {
        metadata.kind = MoveKind::promotion;
    } else if (moving.type == PieceType::king &&
               std::abs(static_cast<int>(move.to().index()) -
                        static_cast<int>(move.from().index())) == 2) {
        metadata.kind = MoveKind::castling;
    } else if (facts.is_capture()) {
        metadata.kind = facts.occupied_to ? MoveKind::capture : MoveKind::en_passant;
        if (!facts.occupied_to) {
            metadata.captured_piece = PieceType::pawn;
        }
    }

    const bool analyze_check = include_check_flags &&
        (check_flag_mode == CheckFlagMode::all_moves ||
         (check_flag_mode == CheckFlagMode::quiet_moves_only &&
          !metadata.is_capture() && move.promotion() == Promotion::none));
    if (analyze_check) {
        if (check_flag_mode == CheckFlagMode::quiet_moves_only || context.mirror == nullptr) {
            // For a legal move the castling shape carried by `kind` is exactly
            // the file-distance test the probe applies internally.
            metadata.gives_check = native_move_gives_check(
                move, facts, probe, metadata.kind == MoveKind::castling);
        } else {
            metadata.gives_check = context.mirror->gives_check(move);
        }
    }
    return true;
}

void native_position_features(const Position& position,
                              PositionFeatures& features) noexcept {
    const auto& pieces = position.piece_bitboards();

    features.side_to_move = position.side_to_move();
    features.fullmove_number = position.fullmove_number();
    const std::uint64_t occupied = position.occupied_squares();
    features.occupied = occupied;
    features.board = position.board_squares();
    std::array<std::uint64_t, 2> attacks{};
    int game_phase = 0;

    for (const std::size_t color_index : {std::size_t{0}, std::size_t{1}}) {
        const auto& side_bb = pieces[color_index];
        const std::uint64_t pawns = side_bb[static_cast<std::size_t>(PieceType::pawn)];
        const std::uint64_t knights = side_bb[static_cast<std::size_t>(PieceType::knight)];
        const std::uint64_t bishops = side_bb[static_cast<std::size_t>(PieceType::bishop)];
        const std::uint64_t rooks = side_bb[static_cast<std::size_t>(PieceType::rook)];
        const std::uint64_t queens = side_bb[static_cast<std::size_t>(PieceType::queen)];
        const std::uint64_t king = side_bb[static_cast<std::size_t>(PieceType::king)];
        const std::uint64_t own = pawns | knights | bishops | rooks | queens | king;
        features.colors[color_index] = own;
        features.pawns[color_index] = pawns;

        std::uint64_t pawn_files = pawns;
        pawn_files |= pawn_files >> 32U;
        pawn_files |= pawn_files >> 16U;
        pawn_files |= pawn_files >> 8U;
        features.pawn_file_masks[color_index] = static_cast<std::uint8_t>(pawn_files);

        const std::uint64_t knight_home = color_index == 0U
            ? ((std::uint64_t{1} << 1) | (std::uint64_t{1} << 6))
            : ((std::uint64_t{1} << 57) | (std::uint64_t{1} << 62));
        const std::uint64_t bishop_home = color_index == 0U
            ? ((std::uint64_t{1} << 2) | (std::uint64_t{1} << 5))
            : ((std::uint64_t{1} << 58) | (std::uint64_t{1} << 61));
        features.development[color_index] = static_cast<std::uint8_t>(
            std::popcount(knights & ~knight_home) +
            std::popcount(bishops & ~bishop_home));
        game_phase += std::popcount(knights | bishops) +
            2 * std::popcount(rooks) + 4 * std::popcount(queens);

        std::uint64_t color_attacks = 0;
        const auto accumulate = [&](std::uint64_t bb, const auto& attack_fn) noexcept {
            while (bb != 0) {
                const int square = static_cast<int>(std::countr_zero(bb));
                bb &= bb - 1;
                const std::uint64_t piece_attacks = attack_fn(square);
                color_attacks |= piece_attacks;
                features.piece_mobility[static_cast<std::size_t>(square)] =
                    static_cast<std::uint8_t>(std::popcount(piece_attacks & ~own));
            }
        };
        const bool is_white = color_index == 0U;
        accumulate(pawns, [is_white](const int square) noexcept {
            return detail::pawn_attacks(square, is_white);
        });
        accumulate(knights, [](const int square) noexcept {
            return detail::knight_attacks(square);
        });
        accumulate(bishops, [occupied](const int square) noexcept {
            return detail::bishop_attacks(square, occupied);
        });
        accumulate(rooks, [occupied](const int square) noexcept {
            return detail::rook_attacks(square, occupied);
        });
        accumulate(queens, [occupied](const int square) noexcept {
            return detail::queen_attacks(square, occupied);
        });
        accumulate(king, [](const int square) noexcept {
            return detail::king_attacks(square);
        });

        attacks[color_index] = color_attacks;
        features.attacked_squares[color_index] = color_attacks;
        features.mobility[color_index] = static_cast<std::uint16_t>(
            std::popcount(color_attacks & ~own));
        const std::uint8_t king_square = king == 0 ? Square::kInvalid :
            static_cast<std::uint8_t>(std::countr_zero(king));
        features.king_squares[color_index] = Square::from_index(king_square);
        features.center_control[color_index] = static_cast<std::uint8_t>(
            std::popcount(color_attacks & kCoreCenterMask));
    }

    features.game_phase = static_cast<std::uint8_t>(std::min(game_phase, 24));
    for (std::size_t color = 0; color < 2; ++color) {
        features.king_zone_attacks[color] = static_cast<std::uint8_t>(std::popcount(
            attacks[1 - color] & king_zone_mask(features.king_squares[color].index())));
    }
    features.castling_rights = position.castling_rights();
}

} // namespace

GameState::GameState() : impl_(std::make_unique<Impl>()) {}

GameState::GameState(const GameState& other)
    : impl_(other.impl_ ? std::make_unique<Impl>(*other.impl_) : std::make_unique<Impl>()) {}

GameState::GameState(GameState&&) noexcept = default;

GameState& GameState::operator=(const GameState& other) {
    if (this != &other) {
        impl_ = other.impl_ ? std::make_unique<Impl>(*other.impl_) : std::make_unique<Impl>();
    }
    return *this;
}

GameState& GameState::operator=(GameState&& other) noexcept {
    if (this != &other) {
        impl_ = std::move(other.impl_);
    }
    return *this;
}

GameState::~GameState() = default;

GameState GameState::startpos() {
    return {};
}

std::expected<GameState, PositionError> GameState::from_fen(std::string_view fen) {
    if (!detail::valid_fen_syntax(fen)) {
        return std::unexpected(PositionError{PositionErrorCode::malformed_fen, "invalid FEN"});
    }

    GameState state;
    if (!state.impl_->compatibility_mirror.set_fen(fen)) {
        return std::unexpected(PositionError{PositionErrorCode::illegal_position, "illegal position"});
    }
    if (!state.impl_->native_position.set_fen(fen)) {
        return std::unexpected(PositionError{PositionErrorCode::illegal_position,
                                              "native position rejected FEN"});
    }
    return state;
}

std::string GameState::fen() const {
    return impl_->native_position.fen();
}

Color GameState::side_to_move() const noexcept {
    return impl_->native_position.side_to_move();
}

Piece GameState::piece_at(Square square) const noexcept {
    return impl_->native_position.piece_at(square);
}

void GameState::copy_board_to(std::span<Piece, 64> output) const noexcept {
    impl_->native_position.copy_board_to(output);
}

int GameState::direct_static_exchange_gain(const MoveMetadata& initial) const noexcept {
    const detail::ExchangeContext context = detail::exchange_context_from(impl_->native_position);
    return detail::static_exchange_gain_from_features(context, initial);
}

std::vector<Move> GameState::legal_moves() const {
    return impl_->native_position.legal_moves();
}

std::size_t GameState::legal_moves_into(std::span<Move> output) const noexcept {
    return impl_->native_position.legal_moves_into(output);
}

std::size_t GameState::count_legal_moves_up_to(const std::size_t limit) const noexcept {
    try {
        return impl_->native_position.count_legal_moves_up_to(limit);
    } catch (...) {
        return 0;
    }
}

std::optional<std::size_t> GameState::count_evasions_after_quiet_slider_check_up_to(
    const Move move, const std::size_t limit) const noexcept {
    try {
        return impl_->native_position.count_evasions_after_quiet_slider_check_up_to(move, limit);
    } catch (...) {
        return std::nullopt;
    }
}

bool GameState::has_legal_move() const noexcept {
    // Same terminal verdict contract as Position::has_legal_move(): a
    // generation failure reports "no legal move" rather than propagating, so
    // quiescence keeps the generation-based terminal precedence.
    try {
        return impl_->native_position.has_legal_move();
    } catch (...) {
        return false;
    }
}

bool GameState::has_legal_checking_move() const noexcept {
    try {
        return impl_->native_position.has_legal_checking_move();
    } catch (...) {
        return false;
    }
}

bool GameState::has_legal_tactical_or_checking_move() const noexcept {
    try {
        return impl_->native_position.has_legal_tactical_or_checking_move();
    } catch (...) {
        return false;
    }
}

PositionConsistencySnapshot GameState::consistency_snapshot() const {
    return detail::build_consistency_snapshot(*this);
}

bool GameState::native_shadow_consistent() const noexcept {
    if (!impl_->mirror_tracking) {
        // Search states deliberately stop maintaining the shadow board; there
        // is no recorded shadow state left to compare against.
        return true;
    }
    return impl_->compatibility_mirror.matches(impl_->native_position);
}

std::vector<MoveMetadata> GameState::legal_moves_with_metadata() const {
    MoveMetadataList fixed_moves;
    legal_moves_with_metadata(fixed_moves);

    std::vector<MoveMetadata> moves;
    moves.reserve(fixed_moves.size());
    for (const MoveMetadata& metadata : fixed_moves) {
        moves.push_back(metadata);
    }
    return moves;
}

void GameState::legal_moves_with_metadata(MoveMetadataList& moves,
                                          bool include_check_flags,
                                          bool include_see,
                                          CheckFlagMode check_flag_mode) const noexcept {
    legal_moves_with_metadata_impl(
        moves, include_check_flags, include_see, check_flag_mode, true);
}

void GameState::legal_search_moves_with_metadata(
    MoveMetadataList& moves, bool include_check_flags,
    CheckFlagMode check_flag_mode) const noexcept {
    if (!impl_->mirror_tracking) {
        impl_->native_position.legal_search_metadata_into(
            moves, include_check_flags,
            check_flag_mode == CheckFlagMode::quiet_moves_only);
        return;
    }
    legal_moves_with_metadata_impl(
        moves, include_check_flags, false, check_flag_mode, true);
}

void GameState::legal_moves_with_metadata_impl(
    MoveMetadataList& moves, bool include_check_flags, bool include_see,
    CheckFlagMode check_flag_mode, bool include_validation_token) const noexcept {
    moves.clear();
    const std::uint64_t key = position_key();
    try {
        // Only the first `legal_count` entries are read; the generator writes
        // them all before use, so no initialization pass runs at all.
        detail::NoInitArray<Move, kMaximumLegalMoves> legal;
        const std::size_t legal_count = impl_->native_position.legal_moves_into(
            std::span<Move>(legal.data(), legal.size()));
        const NativeMetadataContext context{
            &impl_->native_position,
            impl_->mirror_tracking ? &impl_->compatibility_mirror : nullptr};
        // The check probe reads only position-invariant state, so it is built
        // once for the list; a mode that never probes pays nothing.
        const bool probe_checks = include_check_flags &&
            (check_flag_mode == CheckFlagMode::quiet_moves_only || context.mirror == nullptr);
        const NativeCheckProbe probe = probe_checks && legal_count != 0 ?
            native_check_probe(*context.position) : NativeCheckProbe{};
        const std::array<Piece, 64>& board = impl_->native_position.board_squares();
        Color side = Color::white;
        std::uint8_t ep_sq = Square::kInvalid;
        if (legal_count != 0) {
            side = impl_->native_position.side_to_move();
            ep_sq = impl_->native_position.en_passant_square().index();
        }
        for (std::size_t index = 0; index < legal_count; ++index) {
            const Move& move = legal[index];
            MoveMetadata metadata;
            if (!fill_move_metadata_from_facts(context, move,
                                               move_facts_from_snapshot(board, side, ep_sq, move),
                                               probe, include_check_flags, check_flag_mode,
                                               metadata)) {
                break;
            }
            if (!include_see) {
                // Callers that skip SEE only need the stamp, so fold the
                // finalize pass into the fill instead of walking the list a
                // second time; the stamped values are unchanged.
                metadata.position_key = key;
                metadata.validation_token = include_validation_token ?
                    metadata_validation_token(key, metadata) : 0;
            }
            if (!moves.push_back(metadata)) {
                break;
            }
        }
    } catch (...) {
        moves.clear();
    }
    if (include_see) {
        finalize_metadata(moves, key, include_see, include_validation_token);
    }
}

bool GameState::legal_tactical_moves_with_metadata(MoveMetadataList& moves,
                                                    bool include_quiet_checks,
                                                    bool include_see,
                                                    CheckFlagMode check_flag_mode) const noexcept {
    return legal_tactical_moves_with_metadata_impl(
        moves, include_quiet_checks, include_see, check_flag_mode, true);
}

bool GameState::legal_tactical_search_moves_with_metadata(
    MoveMetadataList& moves, bool include_quiet_checks,
    bool known_has_legal_move) const noexcept {
    if (!impl_->mirror_tracking) {
        return impl_->native_position.legal_tactical_search_metadata_into(
            moves, include_quiet_checks, known_has_legal_move);
    }
    return legal_tactical_moves_with_metadata_impl(
        moves, include_quiet_checks, false, CheckFlagMode::all_moves, true,
        known_has_legal_move);
}

bool GameState::legal_tactical_only_search_moves_with_metadata(
    MoveMetadataList& moves) const noexcept {
    if (!impl_->mirror_tracking) {
        impl_->native_position.legal_tactical_only_search_metadata_into(moves);
        return true;
    }
    legal_moves_with_metadata_impl(
        moves, true, false, CheckFlagMode::quiet_moves_only, true);
    return false;
}

#if defined(__clang__) || defined(__GNUC__)
#define KOI_GS_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define KOI_GS_NOINLINE __declspec(noinline)
#else
#define KOI_GS_NOINLINE
#endif

namespace {

KOI_GS_NOINLINE void append_quiet_mirror_fallback(const GameState& state,
                                                  MoveMetadataList& moves) noexcept {
    MoveMetadataList all_moves;
    state.legal_moves_with_metadata(
        all_moves, true, false, CheckFlagMode::quiet_moves_only);
    for (const MoveMetadata& candidate : all_moves) {
        if (!candidate.is_capture() && candidate.move.promotion() == Promotion::none) {
            (void)moves.push_back(candidate);
        }
    }
}

} // namespace

void GameState::append_quiet_search_moves_with_metadata(
    MoveMetadataList& moves) const noexcept {
    if (!impl_->mirror_tracking) {
        impl_->native_position.append_quiet_search_metadata_into(moves);
        return;
    }
    append_quiet_mirror_fallback(*this, moves);
}

#undef KOI_GS_NOINLINE

bool GameState::legal_tactical_moves_with_metadata_impl(
    MoveMetadataList& moves, bool include_quiet_checks, bool include_see,
    CheckFlagMode check_flag_mode, bool include_validation_token,
    bool known_has_legal_move) const noexcept {
    moves.clear();
    const std::uint64_t key = position_key();
    // The tactical path selects its own check-probe mode per move, so the
    // caller-supplied mode is retained only for interface compatibility.
    (void)check_flag_mode;
    bool has_legal_moves = false;
    try {
        // Only the first `legal_count` entries are read; the generator writes
        // them all before use, so no initialization pass runs at all.
        detail::NoInitArray<Move, kMaximumLegalMoves> legal;
        const bool checked = impl_->native_position.in_check();
        // Quiescence without quiet checks only needs the tactical frontier.
        // A position whose only legal moves are quiet still has to count as
        // non-terminal, so the tactical list is completed by a single
        // early-exit legality probe.
        const std::size_t legal_count = checked ?
            impl_->native_position.legal_moves_into(
                std::span<Move>(legal.data(), legal.size())) :
            (include_quiet_checks ?
                 impl_->native_position.legal_tactical_and_checking_moves_into(
                     std::span<Move>(legal.data(), legal.size())) :
                 impl_->native_position.legal_tactical_moves_into(
                     std::span<Move>(legal.data(), legal.size())));
        has_legal_moves = legal_count != 0 ||
            (!checked &&
             (known_has_legal_move || impl_->native_position.has_legal_move()));
        const NativeMetadataContext context{
            &impl_->native_position,
            impl_->mirror_tracking ? &impl_->compatibility_mirror : nullptr};
        // Every retained move of this list is probed, so the position-invariant
        // probe is built once for the list.
        const NativeCheckProbe probe = legal_count != 0 ?
            native_check_probe(*context.position) : NativeCheckProbe{};
        const std::array<Piece, 64>& board = impl_->native_position.board_squares();
        Color side = Color::white;
        std::uint8_t ep_sq = Square::kInvalid;
        if (legal_count != 0) {
            side = impl_->native_position.side_to_move();
            ep_sq = impl_->native_position.en_passant_square().index();
        }
        for (std::size_t index = 0; index < legal_count; ++index) {
            const Move& move = legal[index];
            const Position::MoveFacts facts = move_facts_from_snapshot(board, side, ep_sq, move);
            const bool capture_or_promotion = facts.is_capture() ||
                move.promotion() != Promotion::none;
            const bool needs_check_probe = checked || capture_or_promotion || include_quiet_checks;
            if (!needs_check_probe) {
                // A quiet, non-checking move outside checked play is never
                // part of the tactical list, so do not build metadata for it.
                continue;
            }
            // A quiet move of a check-generating list is retained only when it
            // gives check, and the discarded entries are never read.  Resolve
            // that here so the metadata build below runs only for kept moves
            // (the fill recomputes the same flag for the retained quiet checks).
            bool quiet_prechecked = false;
            if (include_quiet_checks && !checked && !capture_or_promotion &&
                facts.valid && facts.own_piece_on_from) {
                const bool castling_shape = facts.from.type == PieceType::king &&
                    std::abs(static_cast<int>(move.to().index()) -
                             static_cast<int>(move.from().index())) == 2;
                if (!native_move_gives_check(move, facts, probe, castling_shape)) {
                    continue;
                }
                quiet_prechecked = true;
            }
            const CheckFlagMode probe_mode = checked || capture_or_promotion ?
                CheckFlagMode::all_moves : CheckFlagMode::quiet_moves_only;
            MoveMetadata metadata;
            if (!fill_move_metadata_from_facts(context, move, facts, probe,
                                               !quiet_prechecked, probe_mode, metadata)) {
                continue;
            }
            if (quiet_prechecked) {
                metadata.gives_check = true;
            }
            if (checked || capture_or_promotion || metadata.gives_check) {
                if (!include_see) {
                    // Same stamp as the include_see=false finalize pass.
                    metadata.position_key = key;
                    metadata.validation_token = include_validation_token ?
                        metadata_validation_token(key, metadata) : 0;
                }
                (void)moves.push_back(metadata);
            }
        }
    } catch (...) {
        moves.clear();
    }
    if (include_see) {
        finalize_metadata(moves, key, include_see, include_validation_token);
    }
    return has_legal_moves;
}

std::optional<MoveMetadata> GameState::describe_move(const Move& move) const noexcept {
    if (move.is_no_move() || !impl_->native_position.is_legal(move)) {
        return std::nullopt;
    }
    auto metadata = metadata_for_native_move(move, true, CheckFlagMode::all_moves);
    if (!metadata.has_value()) {
        return std::nullopt;
    }
    metadata->position_key = position_key();
    metadata->validation_token = metadata_validation_token(metadata->position_key, *metadata);
    if (metadata->is_capture() || move.promotion() != Promotion::none) {
        metadata->see_score = metadata->is_capture() ? static_cast<std::int16_t>(std::clamp(
            direct_static_exchange_gain(*metadata),
            static_cast<int>(std::numeric_limits<std::int16_t>::min()),
            static_cast<int>(std::numeric_limits<std::int16_t>::max()))) : 0;
        metadata->see_computed = true;
    }
    return metadata;
}

bool GameState::try_legal_search_move_metadata(
    const Move& move, MoveMetadata& metadata) const noexcept {
    Position::MoveFacts facts;
    if (!impl_->native_position.try_legal_move_facts(move, facts)) {
        return false;
    }
    const NativeMetadataContext context{
        &impl_->native_position,
        impl_->mirror_tracking ? &impl_->compatibility_mirror : nullptr};
    const bool use_probe = context.mirror == nullptr;
    if (use_probe) {
        ensure_native_check_probe(*context.position, impl_->check_probe);
    }
    if (!fill_move_metadata_from_facts(context, move, facts, impl_->check_probe,
                                       true, CheckFlagMode::all_moves, metadata)) {
        return false;
    }
    metadata.position_key = position_key();
    metadata.validation_token = impl_->mirror_tracking ?
        metadata_validation_token(metadata.position_key, metadata) : 0;
    return true;
}

bool GameState::try_legal_quiet_move_piece(
    const Move& move, PieceType& moving_piece) const noexcept {
    return impl_->native_position.try_legal_quiet_move_piece(move, moving_piece);
}

bool GameState::fill_native_move_metadata(
    const Move& move, const bool include_check_flags,
    const CheckFlagMode check_flag_mode, MoveMetadata& metadata) const noexcept {
    // Thin wrapper retained for the non-hot callers (metadata_for_native_move
    // and the describe_move path): it resolves the per-move facts and, when the
    // probe is reachable, the position-invariant probe for this single move.
    const NativeMetadataContext context{
        &impl_->native_position,
        impl_->mirror_tracking ? &impl_->compatibility_mirror : nullptr};
    const bool probe_checks = include_check_flags &&
        (check_flag_mode == CheckFlagMode::quiet_moves_only || context.mirror == nullptr);
    const NativeCheckProbe probe = probe_checks ?
        native_check_probe(*context.position) : NativeCheckProbe{};
    return fill_move_metadata_from_facts(context, move,
                                         impl_->native_position.move_facts(move), probe,
                                         include_check_flags, check_flag_mode, metadata);
}

std::optional<MoveMetadata> GameState::metadata_for_native_move(
    const Move& move, const bool include_check_flags,
    const CheckFlagMode check_flag_mode) const noexcept {
    MoveMetadata metadata{};
    if (!fill_native_move_metadata(move, include_check_flags, check_flag_mode, metadata)) {
        return std::nullopt;
    }
    return metadata;
}

void GameState::finalize_metadata(MoveMetadataList& moves, const std::uint64_t key,
                                  const bool include_see,
                                  const bool include_validation_token) const noexcept {
    std::optional<detail::ExchangeContext> exchange_context;
    if (include_see) {
        const bool has_capture = std::ranges::any_of(moves,
            [](const MoveMetadata& metadata) { return metadata.is_capture(); });
        if (has_capture) {
            exchange_context = detail::exchange_context_from(impl_->native_position);
        }
    }

    for (MoveMetadata& metadata : moves) {
        metadata.position_key = key;
        metadata.validation_token = include_validation_token ?
            metadata_validation_token(key, metadata) : 0;
        if (include_see && (metadata.is_capture() || metadata.move.promotion() != Promotion::none)) {
            metadata.see_score = metadata.is_capture() && exchange_context.has_value() ?
                static_cast<std::int16_t>(std::clamp(
                    detail::static_exchange_gain_from_features(*exchange_context, metadata),
                    static_cast<int>(std::numeric_limits<std::int16_t>::min()),
                    static_cast<int>(std::numeric_limits<std::int16_t>::max()))) : 0;
            metadata.see_computed = true;
        }
    }
}

PositionFeatures GameState::position_features() const noexcept {
    // The native position already owns incremental piece bitboards.  Build
    // evaluation features from that authority instead of walking the shadow
    // chess.hpp board and asking it to recompute attacks for every piece.
    // The shadow remains synchronized for legality/tablebase compatibility;
    // it is intentionally no longer on the evaluator hot path.
    return impl_->feature_state.get_or_compute(
        std::min<std::size_t>(impl_->native_position.history_size(),
                              detail::kMaximumGameStateHistory - 1),
        impl_->native_position.position_key(),
        impl_->native_position,
        native_position_features);
}

bool GameState::position_features_into(PositionFeatures& out) const noexcept {
    // Same authority, cache slot, and miss accounting as position_features();
    // only the return path differs, so the extracted snapshot is identical.
    // The returned flag reports whether this call rebuilt the snapshot.
    return impl_->feature_state.get_or_compute_into(
        std::min<std::size_t>(impl_->native_position.history_size(),
                              detail::kMaximumGameStateHistory - 1),
        impl_->native_position.position_key(),
        impl_->native_position,
        native_position_features,
        out);
}

void GameState::position_features_uncached(PositionFeatures& out) const noexcept {
    // Exactly the FeatureState miss-path body minus the cache: value-initialize
    // then run the same native builder, so every field carries the same bytes
    // a FeatureState rebuild would produce for this position.
    out = {};
    native_position_features(impl_->native_position, out);
}

std::uint64_t GameState::position_feature_cache_misses() const noexcept {
    return impl_->feature_state.cache_misses();
}

std::size_t TablebaseSnapshot::piece_count() const noexcept {
    std::size_t count = 0;
    for (const auto& colors : piece_bitboards) {
        for (const std::uint64_t bitboard : colors) {
            count += static_cast<std::size_t>(std::popcount(bitboard));
        }
    }
    return count;
}

TablebaseSnapshot GameState::tablebase_snapshot() const noexcept {
    TablebaseSnapshot snapshot;
    snapshot.side_to_move = side_to_move();
    snapshot.halfmove_clock = halfmove_clock();
    snapshot.castling_rights = castling_rights();
    snapshot.en_passant_square = en_passant_square();
    const auto& bitboards = impl_->native_position.piece_bitboards();
    for (std::size_t color = 0; color < 2U; ++color) {
        for (std::size_t type = 1U; type <= 6U; ++type) {
            snapshot.piece_bitboards[color][type - 1U] = bitboards[color][type];
        }
    }
    return snapshot;
}

bool GameState::is_legal(const Move& move) const noexcept {
    return impl_->native_position.is_legal(move);
}

bool GameState::make_move(const Move& move) noexcept {
    if (!impl_->mirror_tracking) {
        // Search states detach the compatibility mirror; native rules are the
        // only authority there, so a public make_move must still work.
        return impl_->native_position.make_move(move);
    }
    if (!impl_->native_position.make_move(move)) {
        return false;
    }
    const bool mirror_applied = impl_->compatibility_mirror.apply_move(move);
    if (!mirror_applied || !impl_->compatibility_mirror.matches(impl_->native_position)) {
        if (mirror_applied) {
            (void)impl_->compatibility_mirror.undo_move();
        }
        (void)impl_->native_position.unmake_move();
        return false;
    }
    return true;
}

bool GameState::apply_generated_move(const MoveMetadata& metadata,
                                     const bool verify_shadow_legality,
                                     const bool verify_mirror) noexcept {
    // Bit-identical: nothing mutates the position between the old position
    // check and the token check, so a single key read serves both.
    const std::uint64_t key = position_key();
    if (metadata.position_key != key) {
        return false;
    }
    if (metadata.validation_token == 0 ||
        metadata.validation_token != metadata_validation_token(key, metadata)) {
        return false;
    }
    if (!impl_->native_position.make_generated_move(metadata.move)) {
        return false;
    }
    if (impl_->mirror_tracking) {
        if (!impl_->compatibility_mirror.apply_generated_move(metadata, verify_shadow_legality)) {
            (void)impl_->native_position.unmake_move();
            return false;
        }
        if (verify_mirror && !impl_->compatibility_mirror.matches(impl_->native_position)) {
            (void)impl_->compatibility_mirror.undo_move();
            (void)impl_->native_position.unmake_move();
            return false;
        }
    }
    return true;
}

bool GameState::make_legal_move(const MoveMetadata& metadata) noexcept {
    return apply_generated_move(metadata, true, true);
}

bool GameState::make_generated_move(const MoveMetadata& metadata) noexcept {
    return apply_generated_move(metadata, false, true);
}

bool GameState::make_search_move(const MoveMetadata& metadata) noexcept {
    if (!impl_->mirror_tracking) {
        // Search detaches the compatibility mirror and supplies records generated
        // strictly from the current position, so skip per-move SplitMix token
        // hashing and preserve only the cheap stale-key/origin guards.
        return impl_->native_position.make_generated_move_if_key(
            metadata.move, metadata.position_key);
    }
    // The staged picker may lazily discover that a generated capture or
    // promotion gives check. `gives_check` is part of the public metadata
    // authenticity token for ordinary generated moves, so refresh only this
    // one search-local annotation after proving that the supplied token
    // matches the original unannotated move. No other metadata mutation is
    // accepted here.
    if ((metadata.is_capture() || metadata.move.promotion() != Promotion::none) &&
        metadata.gives_check) {
        // Bit-identical: only this branch can rewrite the record, so it keeps
        // the copy while the unannotated path forwards `metadata` unchanged.
        MoveMetadata search_metadata = metadata;
        MoveMetadata unannotated = metadata;
        unannotated.gives_check = false;
        const std::uint64_t key = position_key();
        if (metadata.validation_token == metadata_validation_token(key, unannotated)) {
            search_metadata.validation_token = metadata_validation_token(key, search_metadata);
        }
        return apply_generated_move(search_metadata, false, false);
    }
    return apply_generated_move(metadata, false, false);
}

bool GameState::make_search_move(const MoveMetadata& metadata,
                                 PositionKeyAndSide& child_out) noexcept {
    if (!impl_->mirror_tracking) {
        Position::KeyAndSide ks{};
        if (!impl_->native_position.make_generated_move_if_key(
                metadata.move, metadata.position_key, ks)) {
            return false;
        }
        child_out = PositionKeyAndSide{ks.position_key, ks.side_to_move, ks.in_check};
        return true;
    }
    if (!make_search_move(metadata)) {
        return false;
    }
    child_out = position_key_and_side();
    return true;
}

void GameState::detach_mirror() noexcept {
    impl_->mirror_tracking = false;
}

bool GameState::unmake_move() noexcept {
    if (impl_->mirror_tracking) {
        if (impl_->compatibility_mirror.history_size() == 0 ||
            impl_->compatibility_mirror.last_move_is_null()) {
            return false;
        }
        if (!impl_->compatibility_mirror.undo_move()) {
            return false;
        }
    }
    return impl_->native_position.unmake_move();
}

bool GameState::make_null_move() noexcept {
    if (!impl_->native_position.make_null_move()) {
        return false;
    }
    if (impl_->mirror_tracking && !impl_->compatibility_mirror.apply_null_move()) {
        (void)impl_->native_position.unmake_null_move();
        return false;
    }
    return true;
}

bool GameState::make_null_move(std::uint64_t& child_key) noexcept {
    if (!impl_->mirror_tracking) {
        return impl_->native_position.make_null_move(child_key);
    }
    if (!make_null_move()) {
        return false;
    }
    child_key = position_key();
    return true;
}

bool GameState::unmake_null_move() noexcept {
    if (impl_->mirror_tracking) {
        if (impl_->compatibility_mirror.history_size() == 0 ||
            !impl_->compatibility_mirror.last_move_is_null()) {
            return false;
        }
        if (!impl_->compatibility_mirror.undo_null_move()) {
            return false;
        }
    }
    return impl_->native_position.unmake_null_move();
}

bool GameState::is_capture(const Move& move) const noexcept {
    return impl_->native_position.is_capture(move);
}

bool GameState::move_gives_check(const Move& move) const noexcept {
    const Position& position = impl_->native_position;
    // The probe is a pure function of the five inputs compared here, so equal
    // inputs reuse a probe bit-identical to a fresh build; a moved (or copied)
    // state fails the comparison and rebuilds.  No explicit invalidation hook
    // is needed because every call validates the cache first.
    ensure_native_check_probe(position, impl_->check_probe);
    return native_move_gives_check(position, move, impl_->check_probe);
}

bool GameState::in_check() const noexcept {
    return impl_->native_position.in_check();
}

bool GameState::in_check(Color color) const noexcept {
    return impl_->native_position.in_check(color);
}

std::uint64_t GameState::checkers() const noexcept {
    return impl_->native_position.checkers();
}

bool GameState::has_non_pawn_material(Color color) const noexcept {
    return impl_->native_position.has_non_pawn_material(color);
}

bool GameState::is_repetition_sensitive() const noexcept {
    return impl_->native_position.is_repetition_sensitive();
}

bool GameState::is_draw_by_rule() const noexcept {
    return impl_->native_position.is_draw_by_rule();
}

bool GameState::is_terminal() const noexcept {
    return impl_->native_position.is_terminal();
}

std::uint64_t GameState::position_key() const noexcept {
    return impl_->native_position.position_key();
}

PositionKeyAndSide GameState::position_key_and_side() const noexcept {
    const Position::KeyAndSide ks = impl_->native_position.position_key_and_side();
    return PositionKeyAndSide{ks.position_key, ks.side_to_move, ks.in_check};
}

std::uint64_t GameState::repetition_history_fingerprint() const noexcept {
    return impl_->native_position.repetition_history_fingerprint();
}

bool GameState::repetition_history_suppressed() const noexcept {
    return impl_->native_position.repetition_history_suppressed();
}

std::uint64_t GameState::pawn_key() const noexcept {
    return impl_->native_position.pawn_key();
}

std::uint64_t GameState::piece_bitboard(const PieceType type, const Color color) const noexcept {
    return impl_->native_position.piece_bitboard(type, color);
}

const std::array<std::array<std::uint64_t, 7>, 2>& GameState::piece_bitboards() const noexcept {
    return impl_->native_position.piece_bitboards();
}

std::uint64_t GameState::occupied_squares() const noexcept {
    return impl_->native_position.occupied_squares();
}

ExchangeSnapshot GameState::exchange_snapshot() const noexcept {
    const Position::ExchangeSnapshot snap = impl_->native_position.exchange_snapshot();
    return ExchangeSnapshot{snap.piece_bitboards, snap.occupied, snap.side_to_move};
}

std::size_t GameState::piece_count() const noexcept {
    return impl_->native_position.piece_count();
}

int GameState::game_phase() const noexcept {
    return impl_->native_position.game_phase();
}

std::uint64_t GameState::polyglot_key() const noexcept {
    return detail::compute_polyglot_key(impl_->native_position);
}

std::uint8_t GameState::castling_rights() const noexcept {
    return impl_->native_position.castling_rights();
}

Square GameState::en_passant_square() const noexcept {
    return impl_->native_position.en_passant_square();
}

std::uint16_t GameState::halfmove_clock() const noexcept {
    return impl_->native_position.halfmove_clock();
}

std::uint16_t GameState::fullmove_number() const noexcept {
    return impl_->native_position.fullmove_number();
}

std::size_t GameState::repetition_count() const noexcept {
    return impl_->native_position.repetition_count();
}

bool GameState::can_claim_threefold_repetition() const noexcept {
    return impl_->native_position.can_claim_threefold_repetition();
}

bool GameState::can_claim_fifty_move_draw() const noexcept {
    return impl_->native_position.can_claim_fifty_move_draw();
}

bool GameState::is_automatic_fivefold_repetition() const noexcept {
    return impl_->native_position.is_automatic_fivefold_repetition();
}

bool GameState::is_automatic_seventy_five_move_draw() const noexcept {
    return impl_->native_position.is_automatic_seventy_five_move_draw();
}

bool GameState::is_dead_position() const noexcept {
    return impl_->native_position.is_dead_position();
}

DrawStatus GameState::draw_status() const noexcept {
    return impl_->native_position.draw_status();
}

DrawStatus GameState::draw_status(std::size_t repetitions) const noexcept {
    return impl_->native_position.draw_status(repetitions);
}

SearchNodeInfo GameState::search_node_info() const noexcept {
    const Position::NodeEntrySnapshot snap = impl_->native_position.node_entry_snapshot();
    return SearchNodeInfo{
        snap.position_key,
        snap.piece_bitboards,
        snap.halfmove_clock,
        snap.side_to_move,
        snap.draw_status,
        snap.piece_count,
        snap.in_check,
        snap.has_quick_legal_move,
        snap.repetition_history_suppressed,
        snap.repetition_sensitive,
    };
}

QuiescenceNodeInfo GameState::quiescence_node_info() const noexcept {
    const Position::QuiescenceSnapshot snap = impl_->native_position.quiescence_entry_snapshot();
    return QuiescenceNodeInfo{
        snap.position_key,
        snap.halfmove_clock,
        snap.side_to_move,
        snap.draw_status,
        snap.in_check,
        snap.has_quick_legal_move,
        snap.repetition_history_suppressed,
        snap.repetition_sensitive,
    };
}

bool GameState::is_claimable_draw() const noexcept {
    return impl_->native_position.is_claimable_draw();
}

bool GameState::is_forced_draw() const noexcept {
    return impl_->native_position.is_forced_draw();
}

} // namespace koi
