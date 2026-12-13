#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "koi/game_state.hpp"

namespace koi {

inline constexpr std::string_view kNnuePieceSquareV1FeatureSet = "piece-square-v1";
inline constexpr std::string_view kNnuePieceSquareKingPawnV2FeatureSet =
    "piece-square-king-pawn-v2";
inline constexpr std::string_view kNnueHalfkaKingBucketV1FeatureSet =
    "halfka-king-bucket-v1";
inline constexpr std::string_view kNnueHalfkaThreatV5FeatureSet =
    "halfka-king-bucket-v1+threat-pairs-v1";
inline constexpr std::string_view kNnueHalfkaHmV2FeatureSet =
    "halfka-hm-v2";
inline constexpr std::string_view kNnueHalfkaHm32V1FeatureSet =
    "halfka-hm32-v1";

inline constexpr std::size_t kNnuePieceSquareV1FeatureCount = 768;
inline constexpr std::size_t kNnueKingContextFeatureCount = 128;
inline constexpr std::size_t kNnuePawnFileContextFeatureCount = 64;
inline constexpr std::size_t kNnuePieceSquareKingPawnV2FeatureCount =
    kNnuePieceSquareV1FeatureCount + kNnueKingContextFeatureCount +
    kNnuePawnFileContextFeatureCount;

// halfka-king-bucket-v1: one 768-input half-king plane block per own-king
// bucket, so 12 buckets times 12 piece planes times 64 squares.  The plane
// order is own pawn..king followed by the opponent pawn..king, relative to the
// side to move.
inline constexpr std::size_t kNnueKingBucketCount = 12;
inline constexpr std::size_t kNnueHalfkaKingBucketPiecePlaneCount = 12;
inline constexpr std::size_t kNnueHalfkaKingBucketV1FeatureCount =
    kNnueKingBucketCount * kNnueHalfkaKingBucketPiecePlaneCount * 64;

// halfka-hm-v2: 10 horizontally-mirrored king buckets x 12 piece planes x 64
// squares = 7680 inputs.  The Finny cache tracks each (bucket, mirror_bit)
// pair separately, requiring 20 slots per perspective.
inline constexpr std::size_t kNnueHalfkaHmV2KingBucketCount = 10;
inline constexpr std::size_t kNnueHalfkaHmV2FeatureCount =
    kNnueHalfkaHmV2KingBucketCount * kNnueHalfkaKingBucketPiecePlaneCount * 64;
inline constexpr std::size_t kNnueHalfkaHmV2FinnyBucketCount = 20;

// halfka-hm32-v1: 32 horizontally-mirrored king buckets (one per mirrored king
// square) x 12 piece planes x 64 squares = 24576 inputs.  The Finny cache
// tracks each (bucket, mirror_bit) pair separately, requiring 64 slots per
// perspective.
inline constexpr std::size_t kNnueHalfkaHm32V1KingBucketCount = 32;
inline constexpr std::size_t kNnueHalfkaHm32V1FeatureCount =
    kNnueHalfkaHm32V1KingBucketCount * kNnueHalfkaKingBucketPiecePlaneCount * 64;
inline constexpr std::size_t kNnueHalfkaHm32V1FinnyBucketCount = 64;
inline constexpr std::size_t kNnueFinnyBucketCapacity = kNnueHalfkaHm32V1FinnyBucketCount;

// threat-pairs-v1: attack relations, bucketed by the own-king bucket.  Every
// attack relation in the position (either colour attacking the other)
// contributes one input, expressed in the requested perspective's coordinates.
// Non-slider families index the victim type and the perspective victim
// square; sliders index the attacker type, the perspective attacker square,
// and the victim type.  Per bucket (2304 inputs):
//   pawn:   victim_type * 64 + victim_square                  (0..383)
//   knight: 384 + victim_type * 64 + victim_square            (384..767)
//   slider: 768 + slider_index * 384 + attacker_square * 6 + victim_type
//                                                             (768..1919)
//   king:   1920 + victim_type * 64 + victim_square           (1920..2303)
// with victim_type in pawn, knight, bishop, rook, queen, king order and
// slider_index in bishop, rook, queen order.  Several attackers can produce
// the same feature (two pawns attacking one piece), so the encoder emits a
// strictly increasing set.
inline constexpr std::size_t kNnueThreatPairsBucketFeatureCount = 2304;
inline constexpr std::size_t kNnueThreatPairsV1FeatureCount =
    kNnueKingBucketCount * kNnueThreatPairsBucketFeatureCount;
inline constexpr std::size_t kNnueHalfkaThreatV5FeatureCount =
    kNnueHalfkaKingBucketV1FeatureCount + kNnueThreatPairsV1FeatureCount;

using NnueFeatureVectorV1 = std::array<std::int8_t, kNnuePieceSquareV1FeatureCount>;
using NnueFeatureVectorV2 =
    std::array<std::int8_t, kNnuePieceSquareKingPawnV2FeatureCount>;
using NnueFeatureVectorV4 =
    std::array<std::int8_t, kNnueHalfkaKingBucketV1FeatureCount>;
using NnueFeatureVectorV5 = std::array<std::int8_t, kNnueHalfkaThreatV5FeatureCount>;

// Sparse form of the v2 input vector: the indices whose dense value is one.
// Inference only has to visit these (about 30 for a typical position) instead
// of scanning all 960 inputs, which is what makes the network usable in a
// search leaf.  The capacity covers the theoretical maximum: 30 non-king
// pieces plus two king contexts plus four pawn-file flags per file and side.
inline constexpr std::size_t kNnueSparseFeatureCapacity = 128;

struct NnueSparseFeatures {
    std::array<std::uint16_t, kNnueSparseFeatureCapacity> indices{};
    std::size_t count = 0;
};

// Sparse form of the halfka-king-bucket-v1 input vector.  A legal position has
// at most 32 active inputs, so 64 entries leave room for unusual positions
// while keeping the per-call structure small.
inline constexpr std::size_t kNnueSparseFeatureCapacityV4 = 64;

struct NnueSparseFeaturesV4 {
    std::array<std::uint16_t, kNnueSparseFeatureCapacityV4> indices{};
    std::size_t count = 0;
};

// Sparse form of the threat-pairs-v1 input vector.  A legal position produces
// far fewer than 128 distinct threats, but a promoted position with several
// sliders can exceed the 64 reserved for group A, so the cap is generous.
inline constexpr std::size_t kNnueSparseFeatureCapacityThreatV1 = 128;

struct NnueSparseFeaturesThreatV1 {
    std::array<std::uint16_t, kNnueSparseFeatureCapacityThreatV1> indices{};
    std::size_t count = 0;
};

// Sparse form of the combined v5 input vector: the halfka-king-bucket-v1
// group (at most 32 active) followed by the threat-pairs-v1 group (at most
// 128 active), merged into one strictly increasing list.  Any overflow is
// truncated to the capacity deterministically by the same rule in every
// language; the fuzz test pins the observed maximum well below it.
inline constexpr std::size_t kNnueSparseFeatureCapacityV5 = 160;

struct NnueSparseFeaturesV5 {
    std::array<std::uint16_t, kNnueSparseFeatureCapacityV5> indices{};
    std::size_t count = 0;
};

struct EvaluationFeatures {
    PositionFeatures position{};
    std::uint8_t castling_rights = 0;
};

class EvaluationFeatureExtractor final {
public:
    [[nodiscard]] static EvaluationFeatures extract(const GameState&) noexcept;
    [[nodiscard]] static NnueFeatureVectorV1 encode_piece_square_v1(
        const EvaluationFeatures&) noexcept;
    [[nodiscard]] static NnueFeatureVectorV2 encode_piece_square_king_pawn_v2(
        const EvaluationFeatures&) noexcept;
    [[nodiscard]] static NnueSparseFeatures encode_sparse_v2(
        const EvaluationFeatures&) noexcept;
    [[nodiscard]] static NnueFeatureVectorV4 encode_halfka_king_bucket_v1(
        const EvaluationFeatures&) noexcept;
    [[nodiscard]] static NnueSparseFeaturesV4 encode_sparse_v4(
        const EvaluationFeatures&) noexcept;
    // Perspective-aware variants used by the incremental accumulator: the
    // perspective is a real color, not necessarily the side to move.
    [[nodiscard]] static NnueSparseFeaturesV4 encode_sparse_v4(
        const EvaluationFeatures&, Color perspective) noexcept;
    [[nodiscard]] static NnueSparseFeaturesV4 encode_sparse_v9(
        const EvaluationFeatures&, Color perspective) noexcept;
    [[nodiscard]] static NnueSparseFeaturesV4 encode_sparse_v9(
        const EvaluationFeatures&) noexcept;
    [[nodiscard]] static NnueSparseFeaturesV4 encode_sparse_v14(
        const EvaluationFeatures&, Color perspective) noexcept;
    [[nodiscard]] static NnueSparseFeaturesV4 encode_sparse_v14(
        const EvaluationFeatures&) noexcept;
    // threat-pairs-v1 alone, and the combined v5 list (group A then group B,
    // sorted).  Both take a real-color perspective, like encode_sparse_v4.
    [[nodiscard]] static NnueSparseFeaturesThreatV1 encode_sparse_threat_v1(
        const EvaluationFeatures&, Color perspective) noexcept;
    [[nodiscard]] static NnueSparseFeaturesV5 encode_sparse_v5(
        const EvaluationFeatures&, Color perspective) noexcept;
    [[nodiscard]] static NnueSparseFeaturesV5 encode_sparse_v5(
        const EvaluationFeatures&) noexcept;
    // Dense combined v5 vector for tests and parity checks only; production
    // inference uses the sparse path.
    [[nodiscard]] static NnueFeatureVectorV5 encode_halfka_threat_v5(
        const EvaluationFeatures&, Color perspective) noexcept;
    [[nodiscard]] static std::size_t halfka_king_bucket_for(
        const EvaluationFeatures&, Color perspective) noexcept;
    // Bucket of an explicit own-king square under a real-color perspective.
    // Used by the incremental accumulator, which must know the bucket a king
    // move lands in without rebuilding the whole feature view.
    [[nodiscard]] static constexpr std::size_t halfka_king_bucket_for_square(
        const Square king_square, const Color perspective) noexcept {
        if (king_square.index() >= Square::kInvalid) {
            return 0U;
        }
        const std::size_t sq = perspective == Color::white ?
            king_square.index() : (king_square.index() ^ 56U);
        const std::size_t file = sq & 7U;
        const std::size_t rank = sq >> 3U;
        const std::size_t zone = rank <= 2U ? 0U : (rank <= 5U ? 1U : 2U);
        const std::size_t mirrored_file = file < 4U ? file + 4U : file;
        return zone * 4U + (mirrored_file - 4U);
    }

    [[nodiscard]] static constexpr std::uint16_t halfka_king_bucket_feature_index(
        const std::size_t bucket, const Color perspective, const Piece piece,
        const Square square) noexcept {
        const std::size_t type = static_cast<std::size_t>(piece.type);
        const std::size_t plane = piece.color == perspective ? (type - 1U) : (type + 5U);
        const std::size_t sq = perspective == Color::white ?
            square.index() : (square.index() ^ 56U);
        return static_cast<std::uint16_t>(
            bucket * kNnuePieceSquareV1FeatureCount + plane * 64U + sq);
    }

    // halfka-hm-v2: 10 horizontally-mirrored king buckets + 1-bit horizontal
    // mirror flag encoded together in finny_slot = bucket * 2 + mirror_bit.
    [[nodiscard]] static constexpr std::uint8_t halfka_hm_v2_horizontal_mirror(
        const Square king_square, const Color perspective) noexcept {
        if (king_square.index() >= Square::kInvalid) {
            return 0U;
        }
        const std::size_t ksq_v = perspective == Color::white ?
            king_square.index() : (king_square.index() ^ 56U);
        return (ksq_v & 7U) >= 4U ? std::uint8_t{7U} : std::uint8_t{0U};
    }

    [[nodiscard]] static constexpr std::size_t halfka_hm_v2_king_bucket_for_square(
        const Square king_square, const Color perspective) noexcept {
        if (king_square.index() >= Square::kInvalid) {
            return 0U;
        }
        static constexpr std::array<std::uint8_t, 32> kKingBuckets{
            0, 1, 2, 3,  // rank 0
            4, 4, 5, 5,  // rank 1
            6, 6, 7, 7,  // rank 2
            6, 6, 7, 7,  // rank 3
            8, 8, 8, 8,  // rank 4
            8, 8, 8, 8,  // rank 5
            9, 9, 9, 9,  // rank 6
            9, 9, 9, 9,  // rank 7
        };
        const std::size_t ksq_v = perspective == Color::white ?
            king_square.index() : (king_square.index() ^ 56U);
        const std::size_t file = ksq_v & 7U;
        const std::size_t file_0_3 = file >= 4U ? (file ^ 7U) : file;
        const std::size_t rank = ksq_v >> 3U;
        return kKingBuckets[rank * 4U + file_0_3];
    }

    [[nodiscard]] static constexpr std::size_t halfka_hm_v2_finny_slot_for_square(
        const Square king_square, const Color perspective) noexcept {
        const std::size_t bucket = halfka_hm_v2_king_bucket_for_square(king_square, perspective);
        const std::size_t mirror_bit =
            halfka_hm_v2_horizontal_mirror(king_square, perspective) != 0U ? 1U : 0U;
        return bucket * 2U + mirror_bit;
    }

    // halfka-hm32-v1: 32 horizontally-mirrored king buckets (one per mirrored
    // king square) + 1-bit horizontal mirror flag in finny_slot = bucket * 2 + mirror_bit.
    [[nodiscard]] static constexpr std::size_t halfka_hm32_v1_king_bucket_for_square(
        const Square king_square, const Color perspective) noexcept {
        if (king_square.index() >= Square::kInvalid) {
            return 0U;
        }
        const std::size_t ksq_v = perspective == Color::white ?
            king_square.index() : (king_square.index() ^ 56U);
        const std::size_t file = ksq_v & 7U;
        const std::size_t file_0_3 = file >= 4U ? (file ^ 7U) : file;
        const std::size_t rank = ksq_v >> 3U;
        return rank * 4U + file_0_3;
    }

    [[nodiscard]] static constexpr std::size_t halfka_hm32_v1_finny_slot_for_square(
        const Square king_square, const Color perspective) noexcept {
        const std::size_t bucket = halfka_hm32_v1_king_bucket_for_square(king_square, perspective);
        const std::size_t mirror_bit =
            halfka_hm_v2_horizontal_mirror(king_square, perspective) != 0U ? 1U : 0U;
        return bucket * 2U + mirror_bit;
    }

    [[nodiscard]] static constexpr std::uint16_t halfka_hm_v2_feature_index(
        const std::size_t finny_slot, const Color perspective, const Piece piece,
        const Square square) noexcept {
        const std::size_t bucket = finny_slot >> 1U;
        const std::size_t sq_xor = (perspective == Color::white ? 0U : 56U) ^
            ((finny_slot & 1U) != 0U ? 7U : 0U);
        const std::size_t type = static_cast<std::size_t>(piece.type);
        const std::size_t plane = piece.color == perspective ? (type - 1U) : (type + 5U);
        return static_cast<std::uint16_t>(
            bucket * kNnuePieceSquareV1FeatureCount + plane * 64U + (square.index() ^ sq_xor));
    }
};

static_assert([]() constexpr -> bool {
    const Square invalid = Square::from_index(Square::kInvalid);
    if (EvaluationFeatureExtractor::halfka_king_bucket_for_square(invalid, Color::white) != 0U ||
        EvaluationFeatureExtractor::halfka_hm_v2_horizontal_mirror(invalid, Color::white) != 0U ||
        EvaluationFeatureExtractor::halfka_hm_v2_king_bucket_for_square(invalid, Color::white) != 0U ||
        EvaluationFeatureExtractor::halfka_hm32_v1_king_bucket_for_square(invalid, Color::white) != 0U) {
        return false;
    }

    std::uint64_t seen_hm32_slots = 0ULL;
    for (std::uint8_t idx = 0; idx < 64U; ++idx) {
        const Square sq = Square::from_index(idx);
        const Square sq_h = Square::from_index(static_cast<std::uint8_t>(idx ^ 7U));
        const Square sq_v = Square::from_index(static_cast<std::uint8_t>(idx ^ 56U));

        const std::size_t v4_w =
            EvaluationFeatureExtractor::halfka_king_bucket_for_square(sq, Color::white);
        const std::size_t v4_b =
            EvaluationFeatureExtractor::halfka_king_bucket_for_square(sq_v, Color::black);
        if (v4_w >= kNnueKingBucketCount || v4_w != v4_b) {
            return false;
        }

        const std::size_t hm_w =
            EvaluationFeatureExtractor::halfka_hm_v2_king_bucket_for_square(sq, Color::white);
        const std::size_t hm_h =
            EvaluationFeatureExtractor::halfka_hm_v2_king_bucket_for_square(sq_h, Color::white);
        const std::size_t hm_b =
            EvaluationFeatureExtractor::halfka_hm_v2_king_bucket_for_square(sq_v, Color::black);
        const std::size_t hm_slot =
            EvaluationFeatureExtractor::halfka_hm_v2_finny_slot_for_square(sq, Color::white);
        if (hm_w >= kNnueHalfkaHmV2KingBucketCount || hm_w != hm_h || hm_w != hm_b ||
            hm_slot >= kNnueHalfkaHmV2FinnyBucketCount ||
            (hm_slot & 1U) != ((idx & 7U) >= 4U ? 1U : 0U)) {
            return false;
        }

        const std::size_t hm32_w =
            EvaluationFeatureExtractor::halfka_hm32_v1_king_bucket_for_square(sq, Color::white);
        const std::size_t hm32_h =
            EvaluationFeatureExtractor::halfka_hm32_v1_king_bucket_for_square(sq_h, Color::white);
        const std::size_t hm32_b =
            EvaluationFeatureExtractor::halfka_hm32_v1_king_bucket_for_square(sq_v, Color::black);
        const std::size_t hm32_slot =
            EvaluationFeatureExtractor::halfka_hm32_v1_finny_slot_for_square(sq, Color::white);
        if (hm32_w >= kNnueHalfkaHm32V1KingBucketCount || hm32_w != hm32_h || hm32_w != hm32_b ||
            hm32_slot >= kNnueHalfkaHm32V1FinnyBucketCount) {
            return false;
        }
        seen_hm32_slots |= (std::uint64_t{1} << hm32_slot);
    }
    if (seen_hm32_slots != ~std::uint64_t{0}) {
        return false;
    }

    // Horizontal mirror and vertical colour-perspective feature-index invariance (v9 & v14).
    const Square wk = Square::from_index(6U);      // g1 (mirrored side)
    const Square wk_h = Square::from_index(1U);    // b1 (unmirrored twin)
    const Square bk = Square::from_index(62U);     // g8 (vertical twin)
    const Square wp = Square::from_index(28U);     // e4
    const Square wp_h = Square::from_index(27U);   // d4
    const Square bp = Square::from_index(36U);     // e5
    const Piece white_knight{PieceType::knight, Color::white};
    const Piece black_knight{PieceType::knight, Color::black};

    const std::size_t slot9_w =
        EvaluationFeatureExtractor::halfka_hm_v2_finny_slot_for_square(wk, Color::white);
    const std::size_t slot9_h =
        EvaluationFeatureExtractor::halfka_hm_v2_finny_slot_for_square(wk_h, Color::white);
    const std::size_t slot9_b =
        EvaluationFeatureExtractor::halfka_hm_v2_finny_slot_for_square(bk, Color::black);
    const std::uint16_t f9_w =
        EvaluationFeatureExtractor::halfka_hm_v2_feature_index(slot9_w, Color::white, white_knight, wp);
    const std::uint16_t f9_h =
        EvaluationFeatureExtractor::halfka_hm_v2_feature_index(slot9_h, Color::white, white_knight, wp_h);
    const std::uint16_t f9_b =
        EvaluationFeatureExtractor::halfka_hm_v2_feature_index(slot9_b, Color::black, black_knight, bp);

    const std::size_t slot14_w =
        EvaluationFeatureExtractor::halfka_hm32_v1_finny_slot_for_square(wk, Color::white);
    const std::size_t slot14_h =
        EvaluationFeatureExtractor::halfka_hm32_v1_finny_slot_for_square(wk_h, Color::white);
    const std::size_t slot14_b =
        EvaluationFeatureExtractor::halfka_hm32_v1_finny_slot_for_square(bk, Color::black);
    const std::uint16_t f14_w =
        EvaluationFeatureExtractor::halfka_hm_v2_feature_index(slot14_w, Color::white, white_knight, wp);
    const std::uint16_t f14_h =
        EvaluationFeatureExtractor::halfka_hm_v2_feature_index(slot14_h, Color::white, white_knight, wp_h);
    const std::uint16_t f14_b =
        EvaluationFeatureExtractor::halfka_hm_v2_feature_index(slot14_b, Color::black, black_knight, bp);

    const std::uint16_t max_v4 = EvaluationFeatureExtractor::halfka_king_bucket_feature_index(
        kNnueKingBucketCount - 1U, Color::white, Piece{PieceType::king, Color::black},
        Square::from_index(63U));
    const std::uint16_t max_v9 = EvaluationFeatureExtractor::halfka_hm_v2_feature_index(
        kNnueHalfkaHmV2FinnyBucketCount - 2U, Color::white, Piece{PieceType::king, Color::black},
        Square::from_index(63U));
    const std::uint16_t max_v14 = EvaluationFeatureExtractor::halfka_hm_v2_feature_index(
        kNnueHalfkaHm32V1FinnyBucketCount - 2U, Color::white, Piece{PieceType::king, Color::black},
        Square::from_index(63U));

    return f9_w == f9_h && f9_w == f9_b &&
        f14_w == f14_h && f14_w == f14_b &&
        max_v4 + 1U == kNnueHalfkaKingBucketV1FeatureCount &&
        max_v9 + 1U == kNnueHalfkaHmV2FeatureCount &&
        max_v14 + 1U == kNnueHalfkaHm32V1FeatureCount;
}());

} // namespace koi
