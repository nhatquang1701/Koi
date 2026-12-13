#include "koi/nnue.hpp"
#include "koi/detail/nnue_manifest.hpp"
#include "koi/detail/nnue_kernels.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <span>
#include <utility>

namespace koi {
namespace {

using detail::accumulate_hidden_sparse_16;
using detail::accumulate_hidden_sparse_scalar;
using detail::accumulate_psqt_sparse;
using detail::apply_fused_sub1_add1_scalar;
using detail::apply_fused_sub2_add1_scalar;
using detail::apply_fused_sub2_add2_scalar;
using detail::apply_psqt_score;
using detail::avx2_available;
using detail::compute_int16_accumulator_safe;
using detail::dispatch_finish_inference_v9_t;
using detail::dispatch_finish_inference_v10_t;
using detail::finish_inference_v4_dual_scalar;
using detail::finish_inference_v4_dual_scalar_t;
using detail::finish_inference_v4_scalar;
using detail::finish_inference_v4_scalar_t;
using detail::finish_inference_v5_scalar;
using detail::halfka_v4_head_inputs;
using detail::infer_network;
using detail::infer_network_sparse;
using detail::infer_network_sparse_v4;
using detail::infer_network_sparse_v4_dual;
using detail::infer_network_sparse_v5;
using detail::infer_network_sparse_v9;
using detail::infer_network_sparse_v10;
using detail::is_halfka_dual_v4;
using detail::is_halfka_hm_v9;
using detail::is_halfka_hm32_v14;
using detail::is_halfka_king_bucket_v1;
using detail::output_bucket_for_pieces;
using detail::piece_count_bucket;
using detail::piece_count_of;
using detail::promotion_piece_type;
using detail::uses_halfka_hm_psqt;
using detail::uses_halfka_hm_residual;
using detail::uses_halfka_hm_v2;
using detail::uses_halfka_threat_features;

#if KOI_NNUE_COMPILED_AVX2
using detail::accumulate_hidden_sparse_avx2;
using detail::apply_delta_avx2;
using detail::apply_fused_sub1_add1_avx2;
using detail::apply_fused_sub2_add1_avx2;
using detail::apply_fused_sub2_add2_avx2;
using detail::finish_inference_v4_avx2;
using detail::finish_inference_v4_avx2_t;
using detail::finish_inference_v4_dual_avx2;
using detail::finish_inference_v4_dual_avx2_t;
using detail::finish_inference_v5_avx2;
#endif

#if KOI_NNUE_COMPILED_NEON
using detail::accumulate_hidden_sparse_neon;
using detail::apply_delta_neon_safe;
using detail::apply_fused_sub1_add1_neon_safe;
using detail::apply_fused_sub2_add1_neon_safe;
using detail::apply_fused_sub2_add2_neon_safe;
using detail::finish_inference_v4_dual_neon;
using detail::finish_inference_v4_dual_neon_t;
using detail::finish_inference_v4_neon;
using detail::finish_inference_v4_neon_t;
#endif

[[nodiscard]] constexpr Square en_passant_captured_square(const Square to,
                                                          const Color mover) noexcept {
    return mover == Color::white
        ? Square::from_index(static_cast<std::uint8_t>(to.index() - 8U))
        : Square::from_index(static_cast<std::uint8_t>(to.index() + 8U));
}

struct CastlingRookSquares {
    Square from;
    Square to;
};

[[nodiscard]] constexpr CastlingRookSquares castling_rook_squares(const Square king_to,
                                                                  const Color mover) noexcept {
    const bool king_side = mover == Color::white ? (king_to.index() == 6U)
                                                 : (king_to.index() == 62U);
    const std::uint8_t rook_from = mover == Color::white
        ? (king_side ? 7U : 0U)
        : (king_side ? 63U : 56U);
    const std::uint8_t rook_to = mover == Color::white
        ? (king_side ? 5U : 3U)
        : (king_side ? 61U : 59U);
    return {Square::from_index(rook_from), Square::from_index(rook_to)};
}

void apply_finny_diffs_s16(
    const std::int16_t* base,
    std::size_t count,
    std::int16_t* cached_sums,
    std::int16_t* target_sums,
    std::span<const std::uint16_t> removed,
    std::span<const std::uint16_t> added) noexcept;

void apply_psqt_diffs(
    const std::int16_t* base,
    std::int32_t* cached_psqt,
    std::int32_t* target_psqt,
    std::span<const std::uint16_t> removed,
    std::span<const std::uint16_t> added) noexcept;

} // namespace

NnueWorker::NnueWorker(std::shared_ptr<const NnueNetwork> weights)
    : NnueWorker(std::move(weights), false, false, false, false, false) {}

NnueWorker::NnueWorker(std::shared_ptr<const NnueNetwork> weights,
                       const bool prevalidated_usable,
                       const bool int16_safe_known,
                       const bool precomputed_int16_safe,
                       const bool overflow_safe_known,
                       const bool precomputed_overflow_safe)
    : weights_(std::move(weights)),
      int16_safe_(precomputed_int16_safe),
      int16_safe_known_(int16_safe_known),
      overflow_safe_(precomputed_overflow_safe),
      overflow_safe_known_(overflow_safe_known) {
    network_usable_ = prevalidated_usable ?
        static_cast<bool>(weights_) :
        (weights_ && detail::nnue_network_is_usable(*weights_));
    if (network_usable_) {
        if (!int16_safe_known_ && weights_->derived_safety_known) {
            int16_safe_ = weights_->int16_accumulator_safe;
            int16_safe_known_ = true;
        }
        if (!overflow_safe_known_ && weights_->derived_safety_known) {
            overflow_safe_ = weights_->overflow_safe;
            overflow_safe_known_ = true;
        }
        const bool threat = uses_halfka_threat_features(weights_->manifest);
        const bool halfka_v4 = is_halfka_king_bucket_v1(weights_->manifest);
        const bool dual_v4 = is_halfka_dual_v4(weights_->manifest);
        const bool hm_v9 = is_halfka_hm_v9(weights_->manifest);
        const bool hm_v10 = uses_halfka_hm_residual(weights_->manifest);
        const bool hm_psqt = uses_halfka_hm_psqt(weights_->manifest);
        supports_incremental_ = halfka_v4 || hm_v9 || hm_v10 || threat;
        threat_features_ = threat;
        dual_v4_ = dual_v4;
        halfka_hm_v9_ = hm_v9;
        halfka_hm_v10_ = hm_v10;
        halfka_hm_psqt_ = hm_psqt;
        halfka_hm32_ = is_halfka_hm32_v14(weights_->manifest);
        if (threat) {
            eval_kind_ = EvalKind::threat_v5;
        } else if (hm_v10) {
            eval_kind_ = hm_psqt ? EvalKind::hm_v13_psqt : EvalKind::hm_v10_residual;
        } else if (hm_v9) {
            eval_kind_ = EvalKind::hm_v9;
        } else if (dual_v4) {
            eval_kind_ = EvalKind::v4_dual;
        } else if (halfka_v4) {
            eval_kind_ = EvalKind::v4_single;
        } else {
            eval_kind_ = EvalKind::none;
        }
    }
}

std::size_t NnueWorker::finny_slot_for_square(
    const Square king_sq, const Color perspective) const noexcept {
    if (halfka_hm32_) {
        return EvaluationFeatureExtractor::halfka_hm32_v1_finny_slot_for_square(
            king_sq, perspective);
    }
    if (halfka_hm_v9_ || halfka_hm_v10_) {
        return EvaluationFeatureExtractor::halfka_hm_v2_finny_slot_for_square(
            king_sq, perspective);
    }
    return EvaluationFeatureExtractor::halfka_king_bucket_for_square(king_sq, perspective);
}

void NnueWorker::ensure_accumulator_storage() {
    if (!network_usable_ || !accumulator_.values.empty()) {
        return;
    }
    const std::size_t hidden_units = weights_->manifest.layer_sizes[1];
    const bool threat = uses_halfka_threat_features(weights_->manifest);
    const bool halfka_v4 = is_halfka_king_bucket_v1(weights_->manifest);
    const bool dual_v4 = is_halfka_dual_v4(weights_->manifest);
    const bool hm_v2 = uses_halfka_hm_v2(weights_->manifest);
    accumulator_.values.resize((dual_v4 || hm_v2) ? hidden_units * 2U : hidden_units);
    accumulator_.bottleneck_values.resize(threat ? hidden_units :
        (halfka_v4 ? halfka_v4_head_inputs(weights_->manifest) :
        (hm_v2 ? std::size_t{0} : weights_->manifest.layer_sizes[2])));
}

int NnueWorker::evaluate(const EvaluationFeatures& features, const Color perspective,
                         const NnueInferencePath path) {
    if (!network_usable_) {
        return 0;
    }
    ensure_accumulator_storage();
    const bool use_hm_v9 = is_halfka_hm_v9(weights_->manifest);
    const bool use_hm_v10 = uses_halfka_hm_residual(weights_->manifest);
    const bool use_halfka = is_halfka_king_bucket_v1(weights_->manifest);
    const bool use_dual_halfka = is_halfka_dual_v4(weights_->manifest);
    const bool use_threat = uses_halfka_threat_features(weights_->manifest);
    const bool use_v2 = weights_->manifest.feature_set ==
        kKoiNnuePieceSquareKingPawnV2FeatureSet;
    const bool use_avx2 = path == NnueInferencePath::avx2_compatible ? avx2_available() :
        (path == NnueInferencePath::automatic && avx2_available());
    const bool use_simd = path != NnueInferencePath::scalar;
    int score = 0;
    if (use_hm_v9 || use_hm_v10) {
        const Color mover = features.position.side_to_move;
        const bool use_hm32 = is_halfka_hm32_v14(weights_->manifest);
        const NnueSparseFeaturesV4 own = use_hm32 ?
            EvaluationFeatureExtractor::encode_sparse_v14(features, mover) :
            EvaluationFeatureExtractor::encode_sparse_v9(features, mover);
        const NnueSparseFeaturesV4 opp = use_hm32 ?
            EvaluationFeatureExtractor::encode_sparse_v14(features, opposite(mover)) :
            EvaluationFeatureExtractor::encode_sparse_v9(features, opposite(mover));
        score = use_hm_v10 ?
            infer_network_sparse_v10(
                *weights_, std::span<const std::uint16_t>(own.indices.data(), own.count),
                std::span<const std::uint16_t>(opp.indices.data(), opp.count),
                piece_count_bucket(features), accumulator_, use_avx2, use_simd) :
            infer_network_sparse_v9(
                *weights_, std::span<const std::uint16_t>(own.indices.data(), own.count),
                std::span<const std::uint16_t>(opp.indices.data(), opp.count),
                piece_count_bucket(features), accumulator_, use_avx2, use_simd);
    } else if (use_threat) {
        // Both perspectives feed the head: own is the side to move, opponent
        // is the other side.  The sign flip below keeps the documented
        // "raw score is mover-relative" contract.  Version 6 adds the
        // antisymmetric activation difference inside the L1 stage.
        const Color mover = features.position.side_to_move;
        const NnueSparseFeaturesV5 own =
            EvaluationFeatureExtractor::encode_sparse_v5(features, mover);
        const NnueSparseFeaturesV5 opp = EvaluationFeatureExtractor::encode_sparse_v5(
            features, opposite(mover));
        score = infer_network_sparse_v5(
            *weights_, std::span<const std::uint16_t>(own.indices.data(), own.count),
            std::span<const std::uint16_t>(opp.indices.data(), opp.count),
            piece_count_bucket(features), accumulator_, use_avx2);
    } else if (use_dual_halfka) {
        const Color mover = features.position.side_to_move;
        const NnueSparseFeaturesV4 own =
            EvaluationFeatureExtractor::encode_sparse_v4(features, mover);
        const NnueSparseFeaturesV4 opp =
            EvaluationFeatureExtractor::encode_sparse_v4(features, opposite(mover));
        score = infer_network_sparse_v4_dual(
            *weights_, std::span<const std::uint16_t>(own.indices.data(), own.count),
            std::span<const std::uint16_t>(opp.indices.data(), opp.count),
            piece_count_bucket(features), accumulator_, use_avx2, use_simd);
    } else if (use_halfka) {
        const NnueSparseFeaturesV4 sparse =
            EvaluationFeatureExtractor::encode_sparse_v4(features);
        score = infer_network_sparse_v4(
            *weights_, std::span<const std::uint16_t>(sparse.indices.data(), sparse.count),
            piece_count_bucket(features), accumulator_, use_avx2, use_simd);
    } else if (use_v2) {
        const NnueSparseFeatures sparse =
            EvaluationFeatureExtractor::encode_sparse_v2(features);
        score = infer_network_sparse(
            *weights_, std::span<const std::uint16_t>(sparse.indices.data(), sparse.count),
            accumulator_, use_avx2);
    } else {
        const auto encoded = EvaluationFeatureExtractor::encode_piece_square_v1(features);
        score = infer_network(*weights_, encoded, accumulator_, use_avx2);
    }
    // The encoder expresses features from the side to move's perspective, so
    // the raw network score is already relative to the mover. Flip it only
    // when the caller asked for the opposite perspective.
    const Color mover = features.position.side_to_move;
    return perspective == mover ? score : -score;
}

#if defined(__clang__) || defined(__GNUC__)
#define KOI_NNUE_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define KOI_NNUE_NOINLINE __declspec(noinline)
#else
#define KOI_NNUE_NOINLINE
#endif

template <bool WriteAccumulator>
KOI_NNUE_NOINLINE int NnueWorker::evaluate_state_fallback_impl(
    const GameState& state, const Color perspective,
    const PositionKeyAndSide ks, const NnueInferencePath path) {
    if (!supports_incremental()) {
        return evaluate(EvaluationFeatureExtractor::extract(state), perspective, path);
    }
    if constexpr (WriteAccumulator) {
        ensure_accumulator_storage();
    } else if (threat_features_) {
        // v4/v9 score-only paths skip accumulator_ writes across every
        // ISA/scalar backend; v5/v6 still use accumulator_.values and
        // bottleneck_values as L1/pair scratch.
        ensure_accumulator_storage();
    }
    if (!storage_ready_) {
        ensure_incremental_storage();
        if (int16_safe_) {
            return evaluate_state_impl<WriteAccumulator>(state, perspective, ks, path);
        }
    }
    const bool threat = threat_features_;
    const Color mover = ks.side_to_move;
    const std::size_t mover_index = mover == Color::white ? 0U : 1U;
    const std::size_t opponent_index = 1U - mover_index;
    const std::uint64_t key = ks.position_key;
    const bool use_avx2 = path == NnueInferencePath::avx2_compatible ? avx2_available() :
        (path == NnueInferencePath::automatic && avx2_available());
    (void)use_avx2;
    const bool use_simd = path != NnueInferencePath::scalar;
    (void)use_simd;
    std::size_t pieces = 0;

    std::span<const std::int32_t> mover_sums;
    std::span<const std::int32_t> opponent_sums;
    const std::int32_t* mover_psqt = nullptr;
    const std::int32_t* opponent_psqt = nullptr;
    if (slot_cursor_ >= 0 &&
        slot_valid_[static_cast<std::size_t>(slot_cursor_)] != 0 &&
        slot_keys_[static_cast<std::size_t>(slot_cursor_)] == key) {
        const std::size_t slot = static_cast<std::size_t>(slot_cursor_);
        if (!threat) {
            materialize_slot_perspective_v4(state, mover_index, slot);
            if (dual_v4_ || halfka_hm_v9_ || halfka_hm_v10_) {
                materialize_slot_perspective_v4(state, opponent_index, slot);
            }
        }
        mover_sums = std::span<const std::int32_t>(
            slot_values_[mover_index].data() + slot * hidden_units_, hidden_units_);
        opponent_sums = std::span<const std::int32_t>(
            slot_values_[opponent_index].data() + slot * hidden_units_, hidden_units_);
        if (halfka_hm_psqt_) {
            mover_psqt = slot_psqt_data(mover_index, slot);
            opponent_psqt = slot_psqt_data(opponent_index, slot);
        }
        pieces = slot_pieces_[slot];
    } else if (scratch_valid_ && scratch_key_ == key) {
        mover_sums = std::span<const std::int32_t>(scratch_values_[mover_index]);
        opponent_sums = std::span<const std::int32_t>(scratch_values_[opponent_index]);
        if (halfka_hm_psqt_) {
            mover_psqt = scratch_psqt_data(mover_index);
            opponent_psqt = scratch_psqt_data(opponent_index);
        }
        pieces = scratch_pieces_;
    } else {
        if (!threat) {
            const ExchangeSnapshot snap = state.exchange_snapshot();
            const auto& bbs = *snap.piece_bitboards;
            for (std::size_t index = 0; index < kIncrementalPerspectives; ++index) {
                const Color real = index == 0U ? Color::white : Color::black;
                const std::size_t color_idx = real == Color::white ? 0U : 1U;
                const std::uint64_t king_bb =
                    bbs[color_idx][static_cast<std::size_t>(PieceType::king)];
                const Square king_sq = king_bb != 0 ?
                    Square::from_index(static_cast<std::uint8_t>(std::countr_zero(king_bb))) :
                    Square{};
                const std::size_t bucket = finny_slot_for_square(king_sq, real);
                refresh_finny_bucket_v4(
                    bbs, real, bucket, scratch_values_[index].data(),
                    halfka_hm_psqt_ ? scratch_psqt_data(index) : nullptr);
                scratch_buckets_[index] = static_cast<std::uint8_t>(bucket);
            }
            scratch_pieces_ = static_cast<std::uint8_t>(std::popcount(snap.occupied));
        } else {
            // Full rebuild: the only path that materializes the feature view.
            const EvaluationFeatures features = EvaluationFeatureExtractor::extract(state);
            for (std::size_t index = 0; index < kIncrementalPerspectives; ++index) {
                const Color real = index == 0U ? Color::white : Color::black;
                const NnueSparseFeaturesV5 sparse =
                    EvaluationFeatureExtractor::encode_sparse_v5(features, real);
                const std::span<const std::uint16_t> active(
                    sparse.indices.data(), sparse.count);
#if KOI_NNUE_COMPILED_AVX2
                if (use_avx2) {
                    accumulate_hidden_sparse_avx2(*weights_, active,
                                                  scratch_values_[index]);
                } else
#endif
#if KOI_NNUE_COMPILED_NEON
                if (use_simd) {
                    accumulate_hidden_sparse_neon(*weights_, active,
                                                  scratch_values_[index]);
                } else
#endif
                {
                    accumulate_hidden_sparse_scalar(*weights_, active,
                                                    scratch_values_[index]);
                }
                const NnueSparseFeaturesThreatV1 threats =
                    EvaluationFeatureExtractor::encode_sparse_threat_v1(features, real);
                std::copy_n(threats.indices.data(), threats.count,
                            scratch_threats_[index].data());
                scratch_threat_counts_[index] = static_cast<std::uint8_t>(threats.count);
                scratch_buckets_[index] = static_cast<std::uint8_t>(
                    EvaluationFeatureExtractor::halfka_king_bucket_for(features, real));
            }
            scratch_pieces_ = static_cast<std::uint8_t>(piece_count_of(features));
        }
        scratch_key_ = key;
        scratch_valid_ = true;
        ++incremental_fallback_count_;
        mover_sums = std::span<const std::int32_t>(scratch_values_[mover_index]);
        opponent_sums = std::span<const std::int32_t>(scratch_values_[opponent_index]);
        if (halfka_hm_psqt_) {
            mover_psqt = scratch_psqt_data(mover_index);
            opponent_psqt = scratch_psqt_data(opponent_index);
        }
        pieces = scratch_pieces_;
    }
    const std::size_t bucket = output_bucket_for_pieces(pieces);
    int score = 0;
    switch (eval_kind_) {
    case EvalKind::hm_v10_residual:
        score = dispatch_finish_inference_v10_t<std::int32_t, WriteAccumulator>(
            *weights_, mover_sums, opponent_sums, bucket, accumulator_, use_avx2, use_simd);
        break;
    case EvalKind::hm_v13_psqt:
        score = dispatch_finish_inference_v10_t<std::int32_t, WriteAccumulator>(
            *weights_, mover_sums, opponent_sums, bucket, accumulator_, use_avx2, use_simd);
        score = apply_psqt_score(score, mover_psqt, opponent_psqt, bucket);
        break;
    case EvalKind::hm_v9:
        score = dispatch_finish_inference_v9_t<std::int32_t, WriteAccumulator>(
            *weights_, mover_sums, opponent_sums, bucket, accumulator_, use_avx2, use_simd);
        break;
    case EvalKind::threat_v5:
#if KOI_NNUE_COMPILED_AVX2
        if (use_avx2) {
            score = finish_inference_v5_avx2(*weights_, mover_sums, opponent_sums,
                                             bucket, accumulator_);
        } else
#endif
        {
            score = finish_inference_v5_scalar(*weights_, mover_sums, opponent_sums,
                                               bucket, accumulator_);
        }
        break;
    case EvalKind::v4_dual:
#if KOI_NNUE_COMPILED_AVX2
        if (use_avx2) {
            score = finish_inference_v4_dual_avx2_t<std::int32_t, WriteAccumulator>(
                *weights_, mover_sums, opponent_sums, bucket, accumulator_);
        } else
#endif
#if KOI_NNUE_COMPILED_NEON
        if (use_simd) {
            score = finish_inference_v4_dual_neon_t<std::int32_t, WriteAccumulator>(
                *weights_, mover_sums, opponent_sums, bucket, accumulator_);
        } else
#endif
        {
            score = finish_inference_v4_dual_scalar_t<std::int32_t, WriteAccumulator>(
                *weights_, mover_sums, opponent_sums, bucket, accumulator_);
        }
        break;
    case EvalKind::v4_single:
    case EvalKind::none:
#if KOI_NNUE_COMPILED_AVX2
        if (use_avx2) {
            score = finish_inference_v4_avx2_t<std::int32_t, WriteAccumulator>(
                *weights_, mover_sums, bucket, accumulator_);
        } else
#endif
#if KOI_NNUE_COMPILED_NEON
        if (use_simd) {
            score = finish_inference_v4_neon_t<std::int32_t, WriteAccumulator>(
                *weights_, mover_sums, bucket, accumulator_);
        } else
#endif
        {
            score = finish_inference_v4_scalar_t<std::int32_t, WriteAccumulator>(
                *weights_, mover_sums, bucket, accumulator_);
        }
        break;
    }
    return perspective == mover ? score : -score;
}

#undef KOI_NNUE_NOINLINE

template <bool WriteAccumulator>
int NnueWorker::evaluate_state_impl(const GameState& state, const Color perspective,
                                    const PositionKeyAndSide ks,
                                    const NnueInferencePath path) {
    if (!supports_incremental() || !storage_ready_ || !int16_safe_) [[unlikely]] {
        return evaluate_state_fallback_impl<WriteAccumulator>(state, perspective, ks, path);
    }
    if constexpr (WriteAccumulator) {
        ensure_accumulator_storage();
    }
    const Color mover = ks.side_to_move;
    const std::size_t mover_index = mover == Color::white ? 0U : 1U;
    const std::size_t opponent_index = 1U - mover_index;
    const std::uint64_t key = ks.position_key;
    const bool use_avx2 = path == NnueInferencePath::avx2_compatible ? avx2_available() :
        (path == NnueInferencePath::automatic && avx2_available());
    (void)use_avx2;
    const bool use_simd = path != NnueInferencePath::scalar;
    (void)use_simd;
    std::size_t pieces = 0;
    std::span<const std::int16_t> mover_sums_16;
    std::span<const std::int16_t> opponent_sums_16;
    const std::int32_t* mover_psqt = nullptr;
    const std::int32_t* opponent_psqt = nullptr;
    if (slot_cursor_ >= 0 &&
        slot_valid_[static_cast<std::size_t>(slot_cursor_)] != 0 &&
        slot_keys_[static_cast<std::size_t>(slot_cursor_)] == key) {
        const std::size_t slot = static_cast<std::size_t>(slot_cursor_);
        if (slot_computed_[mover_index][slot] == 0) {
            materialize_slot_perspective_v4_impl<std::int16_t>(state, mover_index, slot);
        }
        if ((dual_v4_ || halfka_hm_v9_ || halfka_hm_v10_) &&
            slot_computed_[opponent_index][slot] == 0) {
            materialize_slot_perspective_v4_impl<std::int16_t>(state, opponent_index, slot);
        }
        mover_sums_16 = std::span<const std::int16_t>(
            slot_values_16_data(mover_index) + slot * hidden_units_, hidden_units_);
        opponent_sums_16 = std::span<const std::int16_t>(
            slot_values_16_data(opponent_index) + slot * hidden_units_, hidden_units_);
        if (halfka_hm_psqt_) {
            mover_psqt = slot_psqt_data(mover_index, slot);
            opponent_psqt = slot_psqt_data(opponent_index, slot);
        }
        pieces = slot_pieces_[slot];
    } else if (scratch_valid_ && scratch_key_ == key) {
        mover_sums_16 = std::span<const std::int16_t>(
            scratch_values_16_data(mover_index), hidden_units_);
        opponent_sums_16 = std::span<const std::int16_t>(
            scratch_values_16_data(opponent_index), hidden_units_);
        if (halfka_hm_psqt_) {
            mover_psqt = scratch_psqt_data(mover_index);
            opponent_psqt = scratch_psqt_data(opponent_index);
        }
        pieces = scratch_pieces_;
    } else {
        const ExchangeSnapshot snap = state.exchange_snapshot();
        const auto& bbs = *snap.piece_bitboards;
        for (std::size_t index = 0; index < kIncrementalPerspectives; ++index) {
            const Color real = index == 0U ? Color::white : Color::black;
            const std::size_t color_idx = real == Color::white ? 0U : 1U;
            const std::uint64_t king_bb =
                bbs[color_idx][static_cast<std::size_t>(PieceType::king)];
            const Square king_sq = king_bb != 0 ?
                Square::from_index(static_cast<std::uint8_t>(std::countr_zero(king_bb))) :
                Square{};
            const std::size_t bucket_idx = finny_slot_for_square(king_sq, real);
            refresh_finny_bucket_v4_impl<std::int16_t>(
                bbs, real, bucket_idx, scratch_values_16_data(index),
                halfka_hm_psqt_ ? scratch_psqt_data(index) : nullptr);
            scratch_buckets_[index] = static_cast<std::uint8_t>(bucket_idx);
        }
        scratch_pieces_ = static_cast<std::uint8_t>(std::popcount(snap.occupied));
        scratch_key_ = key;
        scratch_valid_ = true;
        ++incremental_fallback_count_;
        mover_sums_16 = std::span<const std::int16_t>(
            scratch_values_16_data(mover_index), hidden_units_);
        opponent_sums_16 = std::span<const std::int16_t>(
            scratch_values_16_data(opponent_index), hidden_units_);
        if (halfka_hm_psqt_) {
            mover_psqt = scratch_psqt_data(mover_index);
            opponent_psqt = scratch_psqt_data(opponent_index);
        }
        pieces = scratch_pieces_;
    }
    const std::size_t bucket = output_bucket_for_pieces(pieces);
    int score = 0;
    switch (eval_kind_) {
    case EvalKind::hm_v10_residual:
        score = dispatch_finish_inference_v10_t<std::int16_t, WriteAccumulator>(
            *weights_, mover_sums_16, opponent_sums_16, bucket, accumulator_, use_avx2, use_simd);
        break;
    case EvalKind::hm_v13_psqt:
        score = dispatch_finish_inference_v10_t<std::int16_t, WriteAccumulator>(
            *weights_, mover_sums_16, opponent_sums_16, bucket, accumulator_, use_avx2, use_simd);
        score = apply_psqt_score(score, mover_psqt, opponent_psqt, bucket);
        break;
    case EvalKind::hm_v9:
        score = dispatch_finish_inference_v9_t<std::int16_t, WriteAccumulator>(
            *weights_, mover_sums_16, opponent_sums_16, bucket, accumulator_, use_avx2, use_simd);
        break;
    case EvalKind::v4_dual:
#if KOI_NNUE_COMPILED_AVX2
        if (use_avx2) {
            score = finish_inference_v4_dual_avx2_t<std::int16_t, WriteAccumulator>(
                *weights_, mover_sums_16, opponent_sums_16, bucket, accumulator_);
        } else
#endif
#if KOI_NNUE_COMPILED_NEON
        if (use_simd) {
            score = finish_inference_v4_dual_neon_t<std::int16_t, WriteAccumulator>(
                *weights_, mover_sums_16, opponent_sums_16, bucket, accumulator_);
        } else
#endif
        {
            score = finish_inference_v4_dual_scalar_t<std::int16_t, WriteAccumulator>(
                *weights_, mover_sums_16, opponent_sums_16, bucket, accumulator_);
        }
        break;
    case EvalKind::v4_single:
    case EvalKind::threat_v5:
    case EvalKind::none:
#if KOI_NNUE_COMPILED_AVX2
        if (use_avx2) {
            score = finish_inference_v4_avx2_t<std::int16_t, WriteAccumulator>(
                *weights_, mover_sums_16, bucket, accumulator_);
        } else
#endif
#if KOI_NNUE_COMPILED_NEON
        if (use_simd) {
            score = finish_inference_v4_neon_t<std::int16_t, WriteAccumulator>(
                *weights_, mover_sums_16, bucket, accumulator_);
        } else
#endif
        {
            score = finish_inference_v4_scalar_t<std::int16_t, WriteAccumulator>(
                *weights_, mover_sums_16, bucket, accumulator_);
        }
        break;
    }
    return perspective == mover ? score : -score;
}

int NnueWorker::evaluate(const GameState& state, const Color perspective,
                         const NnueInferencePath path) {
    return evaluate_state_impl<true>(state, perspective, state.position_key_and_side(), path);
}

int NnueWorker::evaluate_score_only(const GameState& state, const Color perspective,
                                    const NnueInferencePath path) {
    return evaluate_state_impl<false>(state, perspective, state.position_key_and_side(), path);
}

int NnueWorker::evaluate_score_only(const GameState& state, const Color perspective,
                                    const Color side_to_move, const std::uint64_t position_key,
                                    const NnueInferencePath path) {
    return evaluate_state_impl<false>(
        state, perspective, PositionKeyAndSide{position_key, side_to_move}, path);
}

void NnueWorker::ensure_incremental_storage() {
    if (storage_ready_) {
        return;
    }
    static_assert(kThreatListCapacity ==
                      sizeof(NnueSparseFeaturesThreatV1::indices) /
                          sizeof(std::uint16_t),
                  "worker threat list capacity must match the encoder capacity");
    hidden_units_ = weights_->manifest.layer_sizes[1];
    threat_features_ = uses_halfka_threat_features(weights_->manifest);
    dual_v4_ = is_halfka_dual_v4(weights_->manifest);
    halfka_hm_v9_ = is_halfka_hm_v9(weights_->manifest);
    halfka_hm_v10_ = uses_halfka_hm_residual(weights_->manifest);
    halfka_hm_psqt_ = uses_halfka_hm_psqt(weights_->manifest);
    halfka_hm32_ = is_halfka_hm32_v14(weights_->manifest);
    if (!int16_safe_known_) {
        int16_safe_ = compute_int16_accumulator_safe(*weights_);
        int16_safe_known_ = true;
    } else if (threat_features_) {
        int16_safe_ = false;
    }
    const std::size_t finny_slots = halfka_hm32_ ?
        kNnueHalfkaHm32V1FinnyBucketCount :
        ((halfka_hm_v9_ || halfka_hm_v10_) ? kNnueHalfkaHmV2FinnyBucketCount : kNnueKingBucketCount);
    finny_slots_ = finny_slots;
    if (!threat_features_) {
        finny_bitboards_.assign(kIncrementalPerspectives * finny_slots_, FinnyBitboards{});
    } else {
        finny_bitboards_.clear();
    }
    const std::size_t slot_entries = kIncrementalSlotCount * hidden_units_;
    if (halfka_hm_psqt_) {
        psqt_slot_stride_ = kIncrementalSlotCount * kKoiNnueOutputBucketCount;
        psqt_scratch_offset_ = kIncrementalPerspectives * psqt_slot_stride_;
        psqt_finny_offset_ =
            psqt_scratch_offset_ + kIncrementalPerspectives * kKoiNnueOutputBucketCount;
        psqt_finny_stride_ = finny_slots * kKoiNnueOutputBucketCount;
        psqt_arena_.assign(
            psqt_finny_offset_ + kIncrementalPerspectives * psqt_finny_stride_, 0);
    } else {
        psqt_arena_.clear();
    }
    if (int16_safe_) {
        int16_slot_stride_ = slot_entries;
        int16_scratch_offset_ = kIncrementalPerspectives * int16_slot_stride_;
        int16_finny_offset_ = int16_scratch_offset_ + kIncrementalPerspectives * hidden_units_;
        int16_finny_stride_ = finny_slots * hidden_units_;
        int16_arena_.assign(
            int16_finny_offset_ + kIncrementalPerspectives * int16_finny_stride_, 0);
    }
    for (std::size_t index = 0; index < kIncrementalPerspectives; ++index) {
        if (int16_safe_) {
            finny_valid_[index].fill(0);
        } else {
            slot_values_[index].assign(slot_entries, 0);
            scratch_values_[index].assign(hidden_units_, 0);
            if (!threat_features_) {
                finny_values_[index].assign(finny_slots * hidden_units_, 0);
                finny_valid_[index].fill(0);
            }
        }
        slot_buckets_[index].fill(0);
        slot_computed_[index].fill(0);
        if (threat_features_) {
            slot_threats_[index].assign(kIncrementalSlotCount * kThreatListCapacity, 0);
            slot_threat_counts_[index].assign(kIncrementalSlotCount, 0);
            scratch_threats_[index].assign(kThreatListCapacity, 0);
        }
    }
    if (!threat_features_) {
        slot_pending_move_.fill(PendingMoveV4{});
    }
    slot_keys_.fill(0);
    slot_valid_.fill(0);
    slot_pieces_.fill(0);
    // All active piece counts (<= 32) plus up to kIncrementalSlotCount plies of
    // signed int16 deltas stay strictly within int32 range whenever every bias
    // lies within +/- 1e9, letting hot fused-delta loops skip per-element
    // clamping and auto-vectorize cleanly.
    if (!overflow_safe_known_) {
        overflow_safe_ = true;
        for (const std::int32_t bias : weights_->hidden_bias) {
            if (bias < -1'000'000'000 || bias > 1'000'000'000) {
                overflow_safe_ = false;
                break;
            }
        }
        overflow_safe_known_ = true;
    }
    storage_ready_ = true;
}

void NnueWorker::copy_slot_forward(const std::size_t from_slot,
                                   const std::size_t to_slot) {
    for (std::size_t index = 0; index < kIncrementalPerspectives; ++index) {
        std::copy_n(slot_values_[index].data() + from_slot * hidden_units_,
                    hidden_units_,
                    slot_values_[index].data() + to_slot * hidden_units_);
        slot_buckets_[index][to_slot] = slot_buckets_[index][from_slot];
        if (threat_features_) {
            slot_threat_counts_[index][to_slot] = slot_threat_counts_[index][from_slot];
            std::copy_n(slot_threats_[index].data() + from_slot * kThreatListCapacity,
                        kThreatListCapacity,
                        slot_threats_[index].data() + to_slot * kThreatListCapacity);
        }
    }
    slot_pieces_[to_slot] = slot_pieces_[from_slot];
}

void NnueWorker::refresh_slot_perspective(const EvaluationFeatures& features,
                                          const Color perspective,
                                          const std::size_t slot) {
    const std::size_t index = perspective == Color::white ? 0U : 1U;
    // Write directly into the destination slot: accumulate_hidden_sparse_*
    // initializes every element from hidden_bias before summing active rows,
    // avoiding both an intermediate zeroing pass and a copy per king-bucket
    // crossing.
    const std::span<std::int32_t> sums(
        slot_values_[index].data() + slot * hidden_units_, hidden_units_);
    if (threat_features_) {
        const NnueSparseFeaturesV5 sparse =
            EvaluationFeatureExtractor::encode_sparse_v5(features, perspective);
        const std::span<const std::uint16_t> active(
            sparse.indices.data(), sparse.count);
#if KOI_NNUE_COMPILED_AVX2
        if (avx2_available()) {
            accumulate_hidden_sparse_avx2(*weights_, active, sums);
        } else
#endif
#if KOI_NNUE_COMPILED_NEON
        {
            accumulate_hidden_sparse_neon(*weights_, active, sums);
        }
#else
        {
            accumulate_hidden_sparse_scalar(*weights_, active, sums);
        }
#endif
        store_threat_list(index, slot,
                          EvaluationFeatureExtractor::encode_sparse_threat_v1(
                              features, perspective));
    } else {
        const NnueSparseFeaturesV4 sparse =
            EvaluationFeatureExtractor::encode_sparse_v4(features, perspective);
        const std::span<const std::uint16_t> active(
            sparse.indices.data(), sparse.count);
#if KOI_NNUE_COMPILED_AVX2
        if (avx2_available()) {
            accumulate_hidden_sparse_avx2(*weights_, active, sums);
        } else
#endif
#if KOI_NNUE_COMPILED_NEON
        {
            accumulate_hidden_sparse_neon(*weights_, active, sums);
        }
#else
        {
            accumulate_hidden_sparse_scalar(*weights_, active, sums);
        }
#endif
    }
    slot_buckets_[index][slot] = static_cast<std::uint8_t>(
        EvaluationFeatureExtractor::halfka_king_bucket_for(features, perspective));
    slot_pieces_[slot] = static_cast<std::uint8_t>(piece_count_of(features));
}

template <typename SumT>
void NnueWorker::refresh_finny_bucket_v4_impl(
    const std::array<std::array<std::uint64_t, 7>, 2>& current_bbs,
    const Color perspective,
    const std::size_t bucket,
    SumT* const target_sums,
    std::int32_t* const target_psqt) {
    const std::size_t index = perspective == Color::white ? 0U : 1U;
    SumT* cached_sums = nullptr;
    if constexpr (std::is_same_v<SumT, std::int16_t>) {
        cached_sums = finny_values_16_data(index) + bucket * hidden_units_;
    } else {
        cached_sums = finny_values_[index].data() + bucket * hidden_units_;
    }

    const bool hm_v2 = halfka_hm_v9_ || halfka_hm_v10_;
    const std::size_t feat_bucket = hm_v2 ? (bucket >> 1U) : bucket;
    const std::size_t base = feat_bucket * kNnuePieceSquareV1FeatureCount;
    const std::size_t sq_xor = (perspective == Color::white ? 0U : 56U) ^
        (hm_v2 && (bucket & 1U) != 0U ? 7U : 0U);

    if (finny_valid_[index][bucket] == 0) {
        std::array<std::uint16_t, kNnueSparseFeatureCapacityV4> active_buf;
        std::size_t active_count = 0;
        const std::size_t own_c = perspective == Color::white ? 0U : 1U;
        const std::size_t opp_c = 1U - own_c;
        const std::array<std::size_t, 2> color_order{own_c, opp_c};
        for (std::size_t plane_group = 0; plane_group < 2U; ++plane_group) {
            const std::size_t c = color_order[plane_group];
            for (std::size_t pt = 1U; pt <= 6U; ++pt) {
                const std::size_t plane = plane_group * 6U + (pt - 1U);
                const std::size_t plane_base = base + plane * 64U;
                std::uint64_t bb = current_bbs[c][pt];
                while (bb != 0 && active_count < active_buf.size()) {
                    const std::size_t sq = static_cast<std::size_t>(std::countr_zero(bb));
                    bb &= bb - 1U;
                    active_buf[active_count++] =
                        static_cast<std::uint16_t>(plane_base + (sq ^ sq_xor));
                }
            }
        }
        const std::span<const std::uint16_t> active(active_buf.data(), active_count);
        const std::span<SumT> cached_span(cached_sums, hidden_units_);
        if constexpr (std::is_same_v<SumT, std::int16_t>) {
            accumulate_hidden_sparse_16(*weights_, active, cached_span);
        } else {
#if KOI_NNUE_COMPILED_AVX2
            if (avx2_available()) {
                accumulate_hidden_sparse_avx2(*weights_, active, cached_span);
            } else
#endif
#if KOI_NNUE_COMPILED_NEON
            {
                accumulate_hidden_sparse_neon(*weights_, active, cached_span);
            }
#else
            {
                accumulate_hidden_sparse_scalar(*weights_, active, cached_span);
            }
#endif
        }
        finny_bitboards_[index * finny_slots_ + bucket] = current_bbs;
        finny_valid_[index][bucket] = 1;
        std::copy_n(cached_sums, hidden_units_, target_sums);
        if (target_psqt != nullptr) {
            std::int32_t* const cached_psqt = finny_psqt_data(index, bucket);
            accumulate_psqt_sparse(*weights_, active, cached_psqt);
            std::copy_n(cached_psqt, kKoiNnueOutputBucketCount, target_psqt);
        }
        return;
    }

    auto& cached_bbs = finny_bitboards_[index * finny_slots_ + bucket];
    std::array<std::uint16_t, 64> removed;
    std::array<std::uint16_t, 64> added;
    std::size_t removed_count = 0;
    std::size_t added_count = 0;
    const std::size_t own_c = perspective == Color::white ? 0U : 1U;
    const std::size_t opp_c = 1U - own_c;
    const std::array<std::size_t, 2> color_order{own_c, opp_c};
    for (std::size_t plane_group = 0; plane_group < 2U; ++plane_group) {
        const std::size_t c = color_order[plane_group];
        for (std::size_t pt = 1U; pt <= 6U; ++pt) {
            const std::uint64_t old_bb = cached_bbs[c][pt];
            const std::uint64_t new_bb = current_bbs[c][pt];
            const std::uint64_t diff_bb = old_bb ^ new_bb;
            if (diff_bb == 0U) {
                continue;
            }
            cached_bbs[c][pt] = new_bb;
            const std::size_t plane = plane_group * 6U + (pt - 1U);
            const std::size_t plane_base = base + plane * 64U;
            std::uint64_t rem_bb = diff_bb & old_bb;
            std::uint64_t add_bb = diff_bb & new_bb;
            while (rem_bb != 0 && removed_count < removed.size()) {
                const std::size_t sq = static_cast<std::size_t>(std::countr_zero(rem_bb));
                rem_bb &= rem_bb - 1U;
                removed[removed_count++] =
                    static_cast<std::uint16_t>(plane_base + (sq ^ sq_xor));
            }
            while (add_bb != 0 && added_count < added.size()) {
                const std::size_t sq = static_cast<std::size_t>(std::countr_zero(add_bb));
                add_bb &= add_bb - 1U;
                added[added_count++] =
                    static_cast<std::uint16_t>(plane_base + (sq ^ sq_xor));
            }
        }
    }

    if (target_psqt != nullptr) {
        apply_psqt_diffs(
            weights_->psqt_weights.data(),
            finny_psqt_data(index, bucket), target_psqt,
            std::span<const std::uint16_t>(removed.data(), removed_count),
            std::span<const std::uint16_t>(added.data(), added_count));
    }

    if constexpr (std::is_same_v<SumT, std::int16_t>) {
        apply_finny_diffs_s16(
            weights_->feature_weights.data(), hidden_units_,
            cached_sums, target_sums,
            std::span<const std::uint16_t>(removed.data(), removed_count),
            std::span<const std::uint16_t>(added.data(), added_count));
    } else {
        if ((removed_count == 1U && added_count == 1U) ||
            (removed_count == 2U && added_count == 1U) ||
            (removed_count == 2U && added_count == 2U)) {
            apply_fused_perspective_deltas(
                cached_sums, cached_sums,
                std::span<const std::uint16_t>(removed.data(), removed_count),
                std::span<const std::uint16_t>(added.data(), added_count));
            std::copy_n(cached_sums, hidden_units_, target_sums);
            return;
        }

        const std::int16_t* const w_base = weights_->feature_weights.data();
        const std::size_t count = hidden_units_;
        std::size_t pair_idx = 0;
        for (; pair_idx < std::min(removed_count, added_count); ++pair_idx) {
            const std::uint16_t r_feat = removed[pair_idx];
            const std::uint16_t a_feat = added[pair_idx];
            apply_fused_perspective_deltas(
                cached_sums, cached_sums,
                std::span<const std::uint16_t>(&r_feat, 1U),
                std::span<const std::uint16_t>(&a_feat, 1U));
        }
        for (std::size_t r = pair_idx; r < removed_count; ++r) {
            const std::int16_t* const w =
                w_base + static_cast<std::size_t>(removed[r]) * count;
#if KOI_NNUE_COMPILED_AVX2
            if (avx2_available() && count % 16U == 0U) {
                apply_delta_avx2(cached_sums, w, count, -1);
                continue;
            }
#endif
            if (overflow_safe_) {
#if KOI_NNUE_COMPILED_NEON
                apply_delta_neon_safe(cached_sums, w, count, -1);
#else
                for (std::size_t hidden = 0; hidden < count; ++hidden) {
                    cached_sums[hidden] -= w[hidden];
                }
#endif
            } else {
                for (std::size_t hidden = 0; hidden < count; ++hidden) {
                    const std::int64_t updated =
                        static_cast<std::int64_t>(cached_sums[hidden]) - w[hidden];
                    cached_sums[hidden] = static_cast<std::int32_t>(std::clamp<std::int64_t>(
                        updated, std::numeric_limits<std::int32_t>::min(),
                        std::numeric_limits<std::int32_t>::max()));
                }
            }
        }
        for (std::size_t a = pair_idx; a < added_count; ++a) {
            const std::int16_t* const w =
                w_base + static_cast<std::size_t>(added[a]) * count;
#if KOI_NNUE_COMPILED_AVX2
            if (avx2_available() && count % 16U == 0U) {
                apply_delta_avx2(cached_sums, w, count, 1);
                continue;
            }
#endif
            if (overflow_safe_) {
#if KOI_NNUE_COMPILED_NEON
                apply_delta_neon_safe(cached_sums, w, count, 1);
#else
                for (std::size_t hidden = 0; hidden < count; ++hidden) {
                    cached_sums[hidden] += w[hidden];
                }
#endif
            } else {
                for (std::size_t hidden = 0; hidden < count; ++hidden) {
                    const std::int64_t updated =
                        static_cast<std::int64_t>(cached_sums[hidden]) + w[hidden];
                    cached_sums[hidden] = static_cast<std::int32_t>(std::clamp<std::int64_t>(
                        updated, std::numeric_limits<std::int32_t>::min(),
                        std::numeric_limits<std::int32_t>::max()));
                }
            }
        }
        std::copy_n(cached_sums, hidden_units_, target_sums);
    }
}

void NnueWorker::refresh_finny_bucket_v4(
    const std::array<std::array<std::uint64_t, 7>, 2>& current_bbs,
    const Color perspective,
    const std::size_t bucket,
    std::int32_t* const target_sums,
    std::int32_t* const target_psqt) {
    refresh_finny_bucket_v4_impl<std::int32_t>(
        current_bbs, perspective, bucket, target_sums, target_psqt);
}

void NnueWorker::refresh_slot_perspective_v4_finny(const GameState& state,
                                                   const Color perspective,
                                                   const std::size_t slot) {
    const std::size_t index = perspective == Color::white ? 0U : 1U;
    const ExchangeSnapshot snap = state.exchange_snapshot();
    const auto& bbs = *snap.piece_bitboards;
    const std::uint64_t king_bb =
        bbs[index][static_cast<std::size_t>(PieceType::king)];
    const Square king_sq = king_bb != 0 ?
        Square::from_index(static_cast<std::uint8_t>(std::countr_zero(king_bb))) :
        Square{};
    const std::size_t bucket = finny_slot_for_square(king_sq, perspective);
    refresh_finny_bucket_v4(
        bbs, perspective, bucket,
        slot_values_[index].data() + slot * hidden_units_);
    slot_buckets_[index][slot] = static_cast<std::uint8_t>(bucket);
    slot_pieces_[slot] = static_cast<std::uint8_t>(std::popcount(snap.occupied));
}

void NnueWorker::apply_feature_delta(const std::size_t perspective,
                                     const std::size_t slot,
                                     const std::uint16_t index, const int sign) {
    std::int32_t* values = slot_values_[perspective].data() + slot * hidden_units_;
    const std::int16_t* weights =
        weights_->feature_weights.data() +
        static_cast<std::size_t>(index) * hidden_units_;
#if KOI_NNUE_COMPILED_AVX2
    // The vector path reproduces the scalar int64-accumulate/int32-clamp
    // semantics exactly, including the per-block overflow fallback, so both
    // paths agree on every input.
    if (avx2_available() && hidden_units_ % 16U == 0U) {
        apply_delta_avx2(values, weights, hidden_units_, sign);
        return;
    }
#endif
#if KOI_NNUE_COMPILED_NEON
    if (overflow_safe_) {
        apply_delta_neon_safe(values, weights, hidden_units_, sign);
        return;
    }
#endif
    for (std::size_t hidden = 0; hidden < hidden_units_; ++hidden) {
        const std::int64_t updated = static_cast<std::int64_t>(values[hidden]) +
            static_cast<std::int64_t>(sign) * static_cast<std::int64_t>(weights[hidden]);
        values[hidden] = static_cast<std::int32_t>(std::clamp<std::int64_t>(
            updated, std::numeric_limits<std::int32_t>::min(),
            std::numeric_limits<std::int32_t>::max()));
    }
}

void NnueWorker::apply_fused_perspective_deltas(
    const std::int32_t* const parent_values,
    std::int32_t* const target_values,
    const std::span<const std::uint16_t> removed,
    const std::span<const std::uint16_t> added) {
    const std::int16_t* const base = weights_->feature_weights.data();
    const std::size_t count = hidden_units_;
    if (removed.size() == 1U && added.size() == 1U) {
        const std::int16_t* const w_sub0 =
            base + static_cast<std::size_t>(removed[0]) * count;
        const std::int16_t* const w_add0 =
            base + static_cast<std::size_t>(added[0]) * count;
#if KOI_NNUE_COMPILED_AVX2
        if (avx2_available() && count % 16U == 0U) {
            apply_fused_sub1_add1_avx2(parent_values, target_values, w_sub0, w_add0, count);
            return;
        }
#endif
        if (overflow_safe_) {
#if KOI_NNUE_COMPILED_NEON
            apply_fused_sub1_add1_neon_safe(parent_values, target_values, w_sub0, w_add0, count);
#else
            for (std::size_t hidden = 0; hidden < count; ++hidden) {
                target_values[hidden] =
                    parent_values[hidden] - w_sub0[hidden] + w_add0[hidden];
            }
#endif
            return;
        }
        apply_fused_sub1_add1_scalar(parent_values, target_values, w_sub0, w_add0, count);
        return;
    }
    if (removed.size() == 2U && added.size() == 1U) {
        const std::int16_t* const w_sub0 =
            base + static_cast<std::size_t>(removed[0]) * count;
        const std::int16_t* const w_sub1 =
            base + static_cast<std::size_t>(removed[1]) * count;
        const std::int16_t* const w_add0 =
            base + static_cast<std::size_t>(added[0]) * count;
#if KOI_NNUE_COMPILED_AVX2
        if (avx2_available() && count % 16U == 0U) {
            apply_fused_sub2_add1_avx2(parent_values, target_values, w_sub0, w_sub1,
                                       w_add0, count);
            return;
        }
#endif
        if (overflow_safe_) {
#if KOI_NNUE_COMPILED_NEON
            apply_fused_sub2_add1_neon_safe(
                parent_values, target_values, w_sub0, w_sub1, w_add0, count);
#else
            for (std::size_t hidden = 0; hidden < count; ++hidden) {
                target_values[hidden] =
                    parent_values[hidden] - w_sub0[hidden] - w_sub1[hidden] + w_add0[hidden];
            }
#endif
            return;
        }
        apply_fused_sub2_add1_scalar(parent_values, target_values, w_sub0, w_sub1, w_add0, count);
        return;
    }
    if (removed.size() == 2U && added.size() == 2U) {
        const std::int16_t* const w_sub0 =
            base + static_cast<std::size_t>(removed[0]) * count;
        const std::int16_t* const w_sub1 =
            base + static_cast<std::size_t>(removed[1]) * count;
        const std::int16_t* const w_add0 =
            base + static_cast<std::size_t>(added[0]) * count;
        const std::int16_t* const w_add1 =
            base + static_cast<std::size_t>(added[1]) * count;
#if KOI_NNUE_COMPILED_AVX2
        if (avx2_available() && count % 16U == 0U) {
            apply_fused_sub2_add2_avx2(parent_values, target_values, w_sub0, w_sub1,
                                       w_add0, w_add1, count);
            return;
        }
#endif
        if (overflow_safe_) {
#if KOI_NNUE_COMPILED_NEON
            apply_fused_sub2_add2_neon_safe(
                parent_values, target_values, w_sub0, w_sub1, w_add0, w_add1, count);
#else
            for (std::size_t hidden = 0; hidden < count; ++hidden) {
                target_values[hidden] =
                    parent_values[hidden] - w_sub0[hidden] + w_add0[hidden] -
                    w_sub1[hidden] + w_add1[hidden];
            }
#endif
            return;
        }
        apply_fused_sub2_add2_scalar(parent_values, target_values, w_sub0, w_sub1,
                                     w_add0, w_add1, count);
    }
}

namespace {

#if defined(__clang__) || defined(__GNUC__)
#define KOI_DELTA_ALWAYS_INLINE __attribute__((always_inline)) inline
#define KOI_DELTA_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define KOI_DELTA_ALWAYS_INLINE __forceinline
#define KOI_DELTA_RESTRICT __restrict
#else
#define KOI_DELTA_ALWAYS_INLINE inline
#define KOI_DELTA_RESTRICT
#endif

KOI_DELTA_ALWAYS_INLINE void apply_fused_s16_sub1_add1(
    const std::int16_t* KOI_DELTA_RESTRICT const base,
    const std::size_t count,
    const std::int16_t* KOI_DELTA_RESTRICT const parent_values,
    std::int16_t* KOI_DELTA_RESTRICT const target_values,
    const std::uint16_t sub0,
    const std::uint16_t add0) noexcept {
    const std::int16_t* KOI_DELTA_RESTRICT const w_sub0 =
        base + static_cast<std::size_t>(sub0) * count;
    const std::int16_t* KOI_DELTA_RESTRICT const w_add0 =
        base + static_cast<std::size_t>(add0) * count;
#if KOI_NNUE_COMPILED_NEON
    if (count == 256U) {
        for (std::size_t hidden = 0; hidden < 256U; hidden += 32U) {
            const int16x8_t p0 = vld1q_s16(parent_values + hidden);
            const int16x8_t p1 = vld1q_s16(parent_values + hidden + 8U);
            const int16x8_t p2 = vld1q_s16(parent_values + hidden + 16U);
            const int16x8_t p3 = vld1q_s16(parent_values + hidden + 24U);
            const int16x8_t s0_0 = vld1q_s16(w_sub0 + hidden);
            const int16x8_t s0_1 = vld1q_s16(w_sub0 + hidden + 8U);
            const int16x8_t s0_2 = vld1q_s16(w_sub0 + hidden + 16U);
            const int16x8_t s0_3 = vld1q_s16(w_sub0 + hidden + 24U);
            const int16x8_t a0_0 = vld1q_s16(w_add0 + hidden);
            const int16x8_t a0_1 = vld1q_s16(w_add0 + hidden + 8U);
            const int16x8_t a0_2 = vld1q_s16(w_add0 + hidden + 16U);
            const int16x8_t a0_3 = vld1q_s16(w_add0 + hidden + 24U);
            vst1q_s16(target_values + hidden, vaddq_s16(vsubq_s16(p0, s0_0), a0_0));
            vst1q_s16(target_values + hidden + 8U, vaddq_s16(vsubq_s16(p1, s0_1), a0_1));
            vst1q_s16(target_values + hidden + 16U, vaddq_s16(vsubq_s16(p2, s0_2), a0_2));
            vst1q_s16(target_values + hidden + 24U, vaddq_s16(vsubq_s16(p3, s0_3), a0_3));
        }
        return;
    }
#endif
    std::size_t hidden = 0;
#if KOI_NNUE_COMPILED_NEON
    for (; hidden + 32U <= count; hidden += 32U) {
        const int16x8_t p0 = vld1q_s16(parent_values + hidden);
        const int16x8_t p1 = vld1q_s16(parent_values + hidden + 8U);
        const int16x8_t p2 = vld1q_s16(parent_values + hidden + 16U);
        const int16x8_t p3 = vld1q_s16(parent_values + hidden + 24U);
        const int16x8_t s0_0 = vld1q_s16(w_sub0 + hidden);
        const int16x8_t s0_1 = vld1q_s16(w_sub0 + hidden + 8U);
        const int16x8_t s0_2 = vld1q_s16(w_sub0 + hidden + 16U);
        const int16x8_t s0_3 = vld1q_s16(w_sub0 + hidden + 24U);
        const int16x8_t a0_0 = vld1q_s16(w_add0 + hidden);
        const int16x8_t a0_1 = vld1q_s16(w_add0 + hidden + 8U);
        const int16x8_t a0_2 = vld1q_s16(w_add0 + hidden + 16U);
        const int16x8_t a0_3 = vld1q_s16(w_add0 + hidden + 24U);
        vst1q_s16(target_values + hidden, vaddq_s16(vsubq_s16(p0, s0_0), a0_0));
        vst1q_s16(target_values + hidden + 8U, vaddq_s16(vsubq_s16(p1, s0_1), a0_1));
        vst1q_s16(target_values + hidden + 16U, vaddq_s16(vsubq_s16(p2, s0_2), a0_2));
        vst1q_s16(target_values + hidden + 24U, vaddq_s16(vsubq_s16(p3, s0_3), a0_3));
    }
    for (; hidden + 16U <= count; hidden += 16U) {
        const int16x8_t p0 = vld1q_s16(parent_values + hidden);
        const int16x8_t p1 = vld1q_s16(parent_values + hidden + 8U);
        const int16x8_t s0_0 = vld1q_s16(w_sub0 + hidden);
        const int16x8_t s0_1 = vld1q_s16(w_sub0 + hidden + 8U);
        const int16x8_t a0_0 = vld1q_s16(w_add0 + hidden);
        const int16x8_t a0_1 = vld1q_s16(w_add0 + hidden + 8U);
        vst1q_s16(target_values + hidden, vaddq_s16(vsubq_s16(p0, s0_0), a0_0));
        vst1q_s16(target_values + hidden + 8U, vaddq_s16(vsubq_s16(p1, s0_1), a0_1));
    }
    for (; hidden + 8U <= count; hidden += 8U) {
        vst1q_s16(target_values + hidden,
                  vaddq_s16(vsubq_s16(vld1q_s16(parent_values + hidden),
                                      vld1q_s16(w_sub0 + hidden)),
                            vld1q_s16(w_add0 + hidden)));
    }
#elif KOI_NNUE_COMPILED_AVX2
    if (avx2_available()) {
        if (count == 256U) {
            for (std::size_t h = 0; h < 256U; h += 64U) {
                const __m256i p0 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(parent_values + h));
                const __m256i p1 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(parent_values + h + 16U));
                const __m256i p2 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(parent_values + h + 32U));
                const __m256i p3 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(parent_values + h + 48U));
                const __m256i s0 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(w_sub0 + h));
                const __m256i s1 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(w_sub0 + h + 16U));
                const __m256i s2 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(w_sub0 + h + 32U));
                const __m256i s3 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(w_sub0 + h + 48U));
                const __m256i a0 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(w_add0 + h));
                const __m256i a1 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(w_add0 + h + 16U));
                const __m256i a2 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(w_add0 + h + 32U));
                const __m256i a3 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(w_add0 + h + 48U));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(target_values + h),
                                    _mm256_add_epi16(_mm256_sub_epi16(p0, s0), a0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(target_values + h + 16U),
                                    _mm256_add_epi16(_mm256_sub_epi16(p1, s1), a1));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(target_values + h + 32U),
                                    _mm256_add_epi16(_mm256_sub_epi16(p2, s2), a2));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(target_values + h + 48U),
                                    _mm256_add_epi16(_mm256_sub_epi16(p3, s3), a3));
            }
            return;
        }
        for (; hidden + 32U <= count; hidden += 32U) {
            const __m256i p0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(parent_values + hidden));
            const __m256i p1 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(parent_values + hidden + 16U));
            const __m256i s0_0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(w_sub0 + hidden));
            const __m256i s0_1 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(w_sub0 + hidden + 16U));
            const __m256i a0_0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(w_add0 + hidden));
            const __m256i a0_1 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(w_add0 + hidden + 16U));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(target_values + hidden),
                                _mm256_add_epi16(_mm256_sub_epi16(p0, s0_0), a0_0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(target_values + hidden + 16U),
                                _mm256_add_epi16(_mm256_sub_epi16(p1, s0_1), a0_1));
        }
        for (; hidden + 16U <= count; hidden += 16U) {
            const __m256i p = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(parent_values + hidden));
            const __m256i s0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(w_sub0 + hidden));
            const __m256i a0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(w_add0 + hidden));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(target_values + hidden),
                                _mm256_add_epi16(_mm256_sub_epi16(p, s0), a0));
        }
    }
#endif
    for (; hidden < count; ++hidden) {
        target_values[hidden] = static_cast<std::int16_t>(
            parent_values[hidden] - w_sub0[hidden] + w_add0[hidden]);
    }
}

KOI_DELTA_ALWAYS_INLINE void apply_fused_s16_sub2_add1(
    const std::int16_t* KOI_DELTA_RESTRICT const base,
    const std::size_t count,
    const std::int16_t* KOI_DELTA_RESTRICT const parent_values,
    std::int16_t* KOI_DELTA_RESTRICT const target_values,
    const std::uint16_t sub0,
    const std::uint16_t sub1,
    const std::uint16_t add0) noexcept {
    const std::int16_t* KOI_DELTA_RESTRICT const w_sub0 =
        base + static_cast<std::size_t>(sub0) * count;
    const std::int16_t* KOI_DELTA_RESTRICT const w_sub1 =
        base + static_cast<std::size_t>(sub1) * count;
    const std::int16_t* KOI_DELTA_RESTRICT const w_add0 =
        base + static_cast<std::size_t>(add0) * count;
#if KOI_NNUE_COMPILED_NEON
    if (count == 256U) {
        for (std::size_t hidden = 0; hidden < 256U; hidden += 32U) {
            const int16x8_t p0 = vld1q_s16(parent_values + hidden);
            const int16x8_t p1 = vld1q_s16(parent_values + hidden + 8U);
            const int16x8_t p2 = vld1q_s16(parent_values + hidden + 16U);
            const int16x8_t p3 = vld1q_s16(parent_values + hidden + 24U);
            const int16x8_t s0_0 = vld1q_s16(w_sub0 + hidden);
            const int16x8_t s0_1 = vld1q_s16(w_sub0 + hidden + 8U);
            const int16x8_t s0_2 = vld1q_s16(w_sub0 + hidden + 16U);
            const int16x8_t s0_3 = vld1q_s16(w_sub0 + hidden + 24U);
            const int16x8_t s1_0 = vld1q_s16(w_sub1 + hidden);
            const int16x8_t s1_1 = vld1q_s16(w_sub1 + hidden + 8U);
            const int16x8_t s1_2 = vld1q_s16(w_sub1 + hidden + 16U);
            const int16x8_t s1_3 = vld1q_s16(w_sub1 + hidden + 24U);
            const int16x8_t a0_0 = vld1q_s16(w_add0 + hidden);
            const int16x8_t a0_1 = vld1q_s16(w_add0 + hidden + 8U);
            const int16x8_t a0_2 = vld1q_s16(w_add0 + hidden + 16U);
            const int16x8_t a0_3 = vld1q_s16(w_add0 + hidden + 24U);
            vst1q_s16(target_values + hidden,
                      vaddq_s16(vsubq_s16(vsubq_s16(p0, s0_0), s1_0), a0_0));
            vst1q_s16(target_values + hidden + 8U,
                      vaddq_s16(vsubq_s16(vsubq_s16(p1, s0_1), s1_1), a0_1));
            vst1q_s16(target_values + hidden + 16U,
                      vaddq_s16(vsubq_s16(vsubq_s16(p2, s0_2), s1_2), a0_2));
            vst1q_s16(target_values + hidden + 24U,
                      vaddq_s16(vsubq_s16(vsubq_s16(p3, s0_3), s1_3), a0_3));
        }
        return;
    }
#endif
    std::size_t hidden = 0;
#if KOI_NNUE_COMPILED_NEON
    for (; hidden + 32U <= count; hidden += 32U) {
        const int16x8_t p0 = vld1q_s16(parent_values + hidden);
        const int16x8_t p1 = vld1q_s16(parent_values + hidden + 8U);
        const int16x8_t p2 = vld1q_s16(parent_values + hidden + 16U);
        const int16x8_t p3 = vld1q_s16(parent_values + hidden + 24U);
        const int16x8_t s0_0 = vld1q_s16(w_sub0 + hidden);
        const int16x8_t s0_1 = vld1q_s16(w_sub0 + hidden + 8U);
        const int16x8_t s0_2 = vld1q_s16(w_sub0 + hidden + 16U);
        const int16x8_t s0_3 = vld1q_s16(w_sub0 + hidden + 24U);
        const int16x8_t s1_0 = vld1q_s16(w_sub1 + hidden);
        const int16x8_t s1_1 = vld1q_s16(w_sub1 + hidden + 8U);
        const int16x8_t s1_2 = vld1q_s16(w_sub1 + hidden + 16U);
        const int16x8_t s1_3 = vld1q_s16(w_sub1 + hidden + 24U);
        const int16x8_t a0_0 = vld1q_s16(w_add0 + hidden);
        const int16x8_t a0_1 = vld1q_s16(w_add0 + hidden + 8U);
        const int16x8_t a0_2 = vld1q_s16(w_add0 + hidden + 16U);
        const int16x8_t a0_3 = vld1q_s16(w_add0 + hidden + 24U);
        vst1q_s16(target_values + hidden,
                  vaddq_s16(vsubq_s16(vsubq_s16(p0, s0_0), s1_0), a0_0));
        vst1q_s16(target_values + hidden + 8U,
                  vaddq_s16(vsubq_s16(vsubq_s16(p1, s0_1), s1_1), a0_1));
        vst1q_s16(target_values + hidden + 16U,
                  vaddq_s16(vsubq_s16(vsubq_s16(p2, s0_2), s1_2), a0_2));
        vst1q_s16(target_values + hidden + 24U,
                  vaddq_s16(vsubq_s16(vsubq_s16(p3, s0_3), s1_3), a0_3));
    }
    for (; hidden + 16U <= count; hidden += 16U) {
        const int16x8_t p0 = vld1q_s16(parent_values + hidden);
        const int16x8_t p1 = vld1q_s16(parent_values + hidden + 8U);
        const int16x8_t s0_0 = vld1q_s16(w_sub0 + hidden);
        const int16x8_t s0_1 = vld1q_s16(w_sub0 + hidden + 8U);
        const int16x8_t s1_0 = vld1q_s16(w_sub1 + hidden);
        const int16x8_t s1_1 = vld1q_s16(w_sub1 + hidden + 8U);
        const int16x8_t a0_0 = vld1q_s16(w_add0 + hidden);
        const int16x8_t a0_1 = vld1q_s16(w_add0 + hidden + 8U);
        vst1q_s16(target_values + hidden,
                  vaddq_s16(vsubq_s16(vsubq_s16(p0, s0_0), s1_0), a0_0));
        vst1q_s16(target_values + hidden + 8U,
                  vaddq_s16(vsubq_s16(vsubq_s16(p1, s0_1), s1_1), a0_1));
    }
    for (; hidden + 8U <= count; hidden += 8U) {
        vst1q_s16(target_values + hidden,
                  vaddq_s16(vsubq_s16(vsubq_s16(vld1q_s16(parent_values + hidden),
                                                vld1q_s16(w_sub0 + hidden)),
                                      vld1q_s16(w_sub1 + hidden)),
                            vld1q_s16(w_add0 + hidden)));
    }
#elif KOI_NNUE_COMPILED_AVX2
    if (avx2_available()) {
        if (count == 256U) {
            for (std::size_t h = 0; h < 256U; h += 64U) {
                __m256i t0 = _mm256_sub_epi16(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(parent_values + h)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_sub0 + h)));
                __m256i t1 = _mm256_sub_epi16(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(parent_values + h + 16U)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_sub0 + h + 16U)));
                __m256i t2 = _mm256_sub_epi16(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(parent_values + h + 32U)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_sub0 + h + 32U)));
                __m256i t3 = _mm256_sub_epi16(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(parent_values + h + 48U)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_sub0 + h + 48U)));
                t0 = _mm256_sub_epi16(
                    t0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_sub1 + h)));
                t1 = _mm256_sub_epi16(
                    t1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_sub1 + h + 16U)));
                t2 = _mm256_sub_epi16(
                    t2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_sub1 + h + 32U)));
                t3 = _mm256_sub_epi16(
                    t3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_sub1 + h + 48U)));
                t0 = _mm256_add_epi16(
                    t0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_add0 + h)));
                t1 = _mm256_add_epi16(
                    t1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_add0 + h + 16U)));
                t2 = _mm256_add_epi16(
                    t2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_add0 + h + 32U)));
                t3 = _mm256_add_epi16(
                    t3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_add0 + h + 48U)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(target_values + h), t0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(target_values + h + 16U), t1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(target_values + h + 32U), t2);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(target_values + h + 48U), t3);
            }
            return;
        }
        for (; hidden + 32U <= count; hidden += 32U) {
            const __m256i p0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(parent_values + hidden));
            const __m256i p1 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(parent_values + hidden + 16U));
            const __m256i s0_0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(w_sub0 + hidden));
            const __m256i s0_1 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(w_sub0 + hidden + 16U));
            const __m256i s1_0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(w_sub1 + hidden));
            const __m256i s1_1 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(w_sub1 + hidden + 16U));
            const __m256i a0_0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(w_add0 + hidden));
            const __m256i a0_1 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(w_add0 + hidden + 16U));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(target_values + hidden),
                _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(p0, s0_0), s1_0), a0_0));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(target_values + hidden + 16U),
                _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(p1, s0_1), s1_1), a0_1));
        }
        for (; hidden + 16U <= count; hidden += 16U) {
            const __m256i p = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(parent_values + hidden));
            const __m256i s0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(w_sub0 + hidden));
            const __m256i s1 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(w_sub1 + hidden));
            const __m256i a0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(w_add0 + hidden));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(target_values + hidden),
                _mm256_add_epi16(_mm256_sub_epi16(_mm256_sub_epi16(p, s0), s1), a0));
        }
    }
#endif
    for (; hidden < count; ++hidden) {
        target_values[hidden] = static_cast<std::int16_t>(
            parent_values[hidden] - w_sub0[hidden] - w_sub1[hidden] + w_add0[hidden]);
    }
}

KOI_DELTA_ALWAYS_INLINE void apply_fused_s16_sub2_add2(
    const std::int16_t* KOI_DELTA_RESTRICT const base,
    const std::size_t count,
    const std::int16_t* KOI_DELTA_RESTRICT const parent_values,
    std::int16_t* KOI_DELTA_RESTRICT const target_values,
    const std::uint16_t sub0,
    const std::uint16_t sub1,
    const std::uint16_t add0,
    const std::uint16_t add1) noexcept {
    const std::int16_t* KOI_DELTA_RESTRICT const w_sub0 =
        base + static_cast<std::size_t>(sub0) * count;
    const std::int16_t* KOI_DELTA_RESTRICT const w_sub1 =
        base + static_cast<std::size_t>(sub1) * count;
    const std::int16_t* KOI_DELTA_RESTRICT const w_add0 =
        base + static_cast<std::size_t>(add0) * count;
    const std::int16_t* KOI_DELTA_RESTRICT const w_add1 =
        base + static_cast<std::size_t>(add1) * count;
    std::size_t hidden = 0;
#if KOI_NNUE_COMPILED_NEON
    if (count == 256U) {
        for (std::size_t h = 0; h < 256U; h += 32U) {
            const int16x8_t p0 = vld1q_s16(parent_values + h);
            const int16x8_t p1 = vld1q_s16(parent_values + h + 8U);
            const int16x8_t p2 = vld1q_s16(parent_values + h + 16U);
            const int16x8_t p3 = vld1q_s16(parent_values + h + 24U);
            const int16x8_t d0 = vaddq_s16(
                vsubq_s16(vld1q_s16(w_add0 + h), vld1q_s16(w_sub0 + h)),
                vsubq_s16(vld1q_s16(w_add1 + h), vld1q_s16(w_sub1 + h)));
            const int16x8_t d1 = vaddq_s16(
                vsubq_s16(vld1q_s16(w_add0 + h + 8U), vld1q_s16(w_sub0 + h + 8U)),
                vsubq_s16(vld1q_s16(w_add1 + h + 8U), vld1q_s16(w_sub1 + h + 8U)));
            const int16x8_t d2 = vaddq_s16(
                vsubq_s16(vld1q_s16(w_add0 + h + 16U), vld1q_s16(w_sub0 + h + 16U)),
                vsubq_s16(vld1q_s16(w_add1 + h + 16U), vld1q_s16(w_sub1 + h + 16U)));
            const int16x8_t d3 = vaddq_s16(
                vsubq_s16(vld1q_s16(w_add0 + h + 24U), vld1q_s16(w_sub0 + h + 24U)),
                vsubq_s16(vld1q_s16(w_add1 + h + 24U), vld1q_s16(w_sub1 + h + 24U)));
            vst1q_s16(target_values + h, vaddq_s16(p0, d0));
            vst1q_s16(target_values + h + 8U, vaddq_s16(p1, d1));
            vst1q_s16(target_values + h + 16U, vaddq_s16(p2, d2));
            vst1q_s16(target_values + h + 24U, vaddq_s16(p3, d3));
        }
        return;
    }
    for (; hidden + 32U <= count; hidden += 32U) {
        const int16x8_t p0 = vld1q_s16(parent_values + hidden);
        const int16x8_t p1 = vld1q_s16(parent_values + hidden + 8U);
        const int16x8_t p2 = vld1q_s16(parent_values + hidden + 16U);
        const int16x8_t p3 = vld1q_s16(parent_values + hidden + 24U);
        const int16x8_t d0 = vaddq_s16(
            vsubq_s16(vld1q_s16(w_add0 + hidden), vld1q_s16(w_sub0 + hidden)),
            vsubq_s16(vld1q_s16(w_add1 + hidden), vld1q_s16(w_sub1 + hidden)));
        const int16x8_t d1 = vaddq_s16(
            vsubq_s16(vld1q_s16(w_add0 + hidden + 8U), vld1q_s16(w_sub0 + hidden + 8U)),
            vsubq_s16(vld1q_s16(w_add1 + hidden + 8U), vld1q_s16(w_sub1 + hidden + 8U)));
        const int16x8_t d2 = vaddq_s16(
            vsubq_s16(vld1q_s16(w_add0 + hidden + 16U), vld1q_s16(w_sub0 + hidden + 16U)),
            vsubq_s16(vld1q_s16(w_add1 + hidden + 16U), vld1q_s16(w_sub1 + hidden + 16U)));
        const int16x8_t d3 = vaddq_s16(
            vsubq_s16(vld1q_s16(w_add0 + hidden + 24U), vld1q_s16(w_sub0 + hidden + 24U)),
            vsubq_s16(vld1q_s16(w_add1 + hidden + 24U), vld1q_s16(w_sub1 + hidden + 24U)));
        vst1q_s16(target_values + hidden, vaddq_s16(p0, d0));
        vst1q_s16(target_values + hidden + 8U, vaddq_s16(p1, d1));
        vst1q_s16(target_values + hidden + 16U, vaddq_s16(p2, d2));
        vst1q_s16(target_values + hidden + 24U, vaddq_s16(p3, d3));
    }
    for (; hidden + 16U <= count; hidden += 16U) {
        const int16x8_t p0 = vld1q_s16(parent_values + hidden);
        const int16x8_t p1 = vld1q_s16(parent_values + hidden + 8U);
        const int16x8_t d0 = vaddq_s16(
            vsubq_s16(vld1q_s16(w_add0 + hidden), vld1q_s16(w_sub0 + hidden)),
            vsubq_s16(vld1q_s16(w_add1 + hidden), vld1q_s16(w_sub1 + hidden)));
        const int16x8_t d1 = vaddq_s16(
            vsubq_s16(vld1q_s16(w_add0 + hidden + 8U), vld1q_s16(w_sub0 + hidden + 8U)),
            vsubq_s16(vld1q_s16(w_add1 + hidden + 8U), vld1q_s16(w_sub1 + hidden + 8U)));
        vst1q_s16(target_values + hidden, vaddq_s16(p0, d0));
        vst1q_s16(target_values + hidden + 8U, vaddq_s16(p1, d1));
    }
    for (; hidden + 8U <= count; hidden += 8U) {
        const int16x8_t d = vaddq_s16(
            vsubq_s16(vld1q_s16(w_add0 + hidden), vld1q_s16(w_sub0 + hidden)),
            vsubq_s16(vld1q_s16(w_add1 + hidden), vld1q_s16(w_sub1 + hidden)));
        vst1q_s16(target_values + hidden,
                  vaddq_s16(vld1q_s16(parent_values + hidden), d));
    }
#elif KOI_NNUE_COMPILED_AVX2
    if (avx2_available()) {
        for (; hidden + 16U <= count; hidden += 16U) {
            const __m256i p = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(parent_values + hidden));
            const __m256i s0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(w_sub0 + hidden));
            const __m256i s1 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(w_sub1 + hidden));
            const __m256i a0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(w_add0 + hidden));
            const __m256i a1 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(w_add1 + hidden));
            const __m256i d = _mm256_add_epi16(
                _mm256_sub_epi16(a0, s0), _mm256_sub_epi16(a1, s1));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(target_values + hidden),
                                _mm256_add_epi16(p, d));
        }
    }
#endif
    for (; hidden < count; ++hidden) {
        target_values[hidden] = static_cast<std::int16_t>(
            parent_values[hidden] - w_sub0[hidden] + w_add0[hidden] -
            w_sub1[hidden] + w_add1[hidden]);
    }
}

void apply_finny_diffs_s16(
    const std::int16_t* KOI_DELTA_RESTRICT const base,
    const std::size_t count,
    std::int16_t* KOI_DELTA_RESTRICT const cached_sums,
    std::int16_t* KOI_DELTA_RESTRICT const target_sums,
    const std::span<const std::uint16_t> removed,
    const std::span<const std::uint16_t> added) noexcept {
    if (removed.empty() && added.empty()) {
        std::copy_n(cached_sums, count, target_sums);
        return;
    }
    const std::size_t rem_n = removed.size();
    const std::size_t add_n = added.size();
#if KOI_NNUE_COMPILED_NEON
    // Single-pass dual-store fast paths for the most common 1- or 2-piece Finny diffs.
    if (rem_n == 1U && add_n == 1U) {
        const std::int16_t* KOI_DELTA_RESTRICT const w_sub0 =
            base + static_cast<std::size_t>(removed[0]) * count;
        const std::int16_t* KOI_DELTA_RESTRICT const w_add0 =
            base + static_cast<std::size_t>(added[0]) * count;
        std::size_t h = 0;
        for (; h + 32U <= count; h += 32U) {
            const int16x8_t r0 = vaddq_s16(
                vsubq_s16(vld1q_s16(cached_sums + h), vld1q_s16(w_sub0 + h)),
                vld1q_s16(w_add0 + h));
            const int16x8_t r1 = vaddq_s16(
                vsubq_s16(vld1q_s16(cached_sums + h + 8U), vld1q_s16(w_sub0 + h + 8U)),
                vld1q_s16(w_add0 + h + 8U));
            const int16x8_t r2 = vaddq_s16(
                vsubq_s16(vld1q_s16(cached_sums + h + 16U), vld1q_s16(w_sub0 + h + 16U)),
                vld1q_s16(w_add0 + h + 16U));
            const int16x8_t r3 = vaddq_s16(
                vsubq_s16(vld1q_s16(cached_sums + h + 24U), vld1q_s16(w_sub0 + h + 24U)),
                vld1q_s16(w_add0 + h + 24U));
            vst1q_s16(cached_sums + h, r0);
            vst1q_s16(cached_sums + h + 8U, r1);
            vst1q_s16(cached_sums + h + 16U, r2);
            vst1q_s16(cached_sums + h + 24U, r3);
            vst1q_s16(target_sums + h, r0);
            vst1q_s16(target_sums + h + 8U, r1);
            vst1q_s16(target_sums + h + 16U, r2);
            vst1q_s16(target_sums + h + 24U, r3);
        }
        for (; h + 8U <= count; h += 8U) {
            const int16x8_t r0 = vaddq_s16(
                vsubq_s16(vld1q_s16(cached_sums + h), vld1q_s16(w_sub0 + h)),
                vld1q_s16(w_add0 + h));
            vst1q_s16(cached_sums + h, r0);
            vst1q_s16(target_sums + h, r0);
        }
        for (; h < count; ++h) {
            const auto v = static_cast<std::int16_t>(cached_sums[h] - w_sub0[h] + w_add0[h]);
            cached_sums[h] = v;
            target_sums[h] = v;
        }
        return;
    }
    if (rem_n == 2U && add_n == 1U) {
        const std::int16_t* KOI_DELTA_RESTRICT const w_sub0 =
            base + static_cast<std::size_t>(removed[0]) * count;
        const std::int16_t* KOI_DELTA_RESTRICT const w_sub1 =
            base + static_cast<std::size_t>(removed[1]) * count;
        const std::int16_t* KOI_DELTA_RESTRICT const w_add0 =
            base + static_cast<std::size_t>(added[0]) * count;
        std::size_t h = 0;
        for (; h + 32U <= count; h += 32U) {
            const int16x8_t r0 = vaddq_s16(
                vsubq_s16(vsubq_s16(vld1q_s16(cached_sums + h), vld1q_s16(w_sub0 + h)),
                          vld1q_s16(w_sub1 + h)),
                vld1q_s16(w_add0 + h));
            const int16x8_t r1 = vaddq_s16(
                vsubq_s16(vsubq_s16(vld1q_s16(cached_sums + h + 8U), vld1q_s16(w_sub0 + h + 8U)),
                          vld1q_s16(w_sub1 + h + 8U)),
                vld1q_s16(w_add0 + h + 8U));
            const int16x8_t r2 = vaddq_s16(
                vsubq_s16(vsubq_s16(vld1q_s16(cached_sums + h + 16U), vld1q_s16(w_sub0 + h + 16U)),
                          vld1q_s16(w_sub1 + h + 16U)),
                vld1q_s16(w_add0 + h + 16U));
            const int16x8_t r3 = vaddq_s16(
                vsubq_s16(vsubq_s16(vld1q_s16(cached_sums + h + 24U), vld1q_s16(w_sub0 + h + 24U)),
                          vld1q_s16(w_sub1 + h + 24U)),
                vld1q_s16(w_add0 + h + 24U));
            vst1q_s16(cached_sums + h, r0);
            vst1q_s16(cached_sums + h + 8U, r1);
            vst1q_s16(cached_sums + h + 16U, r2);
            vst1q_s16(cached_sums + h + 24U, r3);
            vst1q_s16(target_sums + h, r0);
            vst1q_s16(target_sums + h + 8U, r1);
            vst1q_s16(target_sums + h + 16U, r2);
            vst1q_s16(target_sums + h + 24U, r3);
        }
        for (; h + 8U <= count; h += 8U) {
            const int16x8_t r0 = vaddq_s16(
                vsubq_s16(vsubq_s16(vld1q_s16(cached_sums + h), vld1q_s16(w_sub0 + h)),
                          vld1q_s16(w_sub1 + h)),
                vld1q_s16(w_add0 + h));
            vst1q_s16(cached_sums + h, r0);
            vst1q_s16(target_sums + h, r0);
        }
        for (; h < count; ++h) {
            const auto v = static_cast<std::int16_t>(
                cached_sums[h] - w_sub0[h] - w_sub1[h] + w_add0[h]);
            cached_sums[h] = v;
            target_sums[h] = v;
        }
        return;
    }
#endif
    constexpr std::size_t kMaxPrecomputedRows = 64U;
    if (rem_n > kMaxPrecomputedRows || add_n > kMaxPrecomputedRows) [[unlikely]] {
        for (std::size_t hidden = 0; hidden < count; ++hidden) {
            int acc = cached_sums[hidden];
            for (const std::uint16_t feat : removed) {
                acc -= base[static_cast<std::size_t>(feat) * count + hidden];
            }
            for (const std::uint16_t feat : added) {
                acc += base[static_cast<std::size_t>(feat) * count + hidden];
            }
            const auto updated = static_cast<std::int16_t>(acc);
            cached_sums[hidden] = updated;
            target_sums[hidden] = updated;
        }
        return;
    }
    std::array<const std::int16_t*, kMaxPrecomputedRows> rem_rows;
    std::array<const std::int16_t*, kMaxPrecomputedRows> add_rows;
    for (std::size_t i = 0; i < rem_n; ++i) {
        rem_rows[i] = base + static_cast<std::size_t>(removed[i]) * count;
    }
    for (std::size_t i = 0; i < add_n; ++i) {
        add_rows[i] = base + static_cast<std::size_t>(added[i]) * count;
    }
    std::size_t hidden = 0;
#if KOI_NNUE_COMPILED_NEON
    for (; hidden + 128U <= count; hidden += 128U) {
        int16x8_t a0 = vld1q_s16(cached_sums + hidden);
        int16x8_t a1 = vld1q_s16(cached_sums + hidden + 8U);
        int16x8_t a2 = vld1q_s16(cached_sums + hidden + 16U);
        int16x8_t a3 = vld1q_s16(cached_sums + hidden + 24U);
        int16x8_t a4 = vld1q_s16(cached_sums + hidden + 32U);
        int16x8_t a5 = vld1q_s16(cached_sums + hidden + 40U);
        int16x8_t a6 = vld1q_s16(cached_sums + hidden + 48U);
        int16x8_t a7 = vld1q_s16(cached_sums + hidden + 56U);
        int16x8_t a8 = vld1q_s16(cached_sums + hidden + 64U);
        int16x8_t a9 = vld1q_s16(cached_sums + hidden + 72U);
        int16x8_t a10 = vld1q_s16(cached_sums + hidden + 80U);
        int16x8_t a11 = vld1q_s16(cached_sums + hidden + 88U);
        int16x8_t a12 = vld1q_s16(cached_sums + hidden + 96U);
        int16x8_t a13 = vld1q_s16(cached_sums + hidden + 104U);
        int16x8_t a14 = vld1q_s16(cached_sums + hidden + 112U);
        int16x8_t a15 = vld1q_s16(cached_sums + hidden + 120U);
        for (std::size_t i = 0; i < rem_n; ++i) {
            const std::int16_t* const w = rem_rows[i] + hidden;
            a0 = vsubq_s16(a0, vld1q_s16(w));
            a1 = vsubq_s16(a1, vld1q_s16(w + 8U));
            a2 = vsubq_s16(a2, vld1q_s16(w + 16U));
            a3 = vsubq_s16(a3, vld1q_s16(w + 24U));
            a4 = vsubq_s16(a4, vld1q_s16(w + 32U));
            a5 = vsubq_s16(a5, vld1q_s16(w + 40U));
            a6 = vsubq_s16(a6, vld1q_s16(w + 48U));
            a7 = vsubq_s16(a7, vld1q_s16(w + 56U));
            a8 = vsubq_s16(a8, vld1q_s16(w + 64U));
            a9 = vsubq_s16(a9, vld1q_s16(w + 72U));
            a10 = vsubq_s16(a10, vld1q_s16(w + 80U));
            a11 = vsubq_s16(a11, vld1q_s16(w + 88U));
            a12 = vsubq_s16(a12, vld1q_s16(w + 96U));
            a13 = vsubq_s16(a13, vld1q_s16(w + 104U));
            a14 = vsubq_s16(a14, vld1q_s16(w + 112U));
            a15 = vsubq_s16(a15, vld1q_s16(w + 120U));
        }
        for (std::size_t i = 0; i < add_n; ++i) {
            const std::int16_t* const w = add_rows[i] + hidden;
            a0 = vaddq_s16(a0, vld1q_s16(w));
            a1 = vaddq_s16(a1, vld1q_s16(w + 8U));
            a2 = vaddq_s16(a2, vld1q_s16(w + 16U));
            a3 = vaddq_s16(a3, vld1q_s16(w + 24U));
            a4 = vaddq_s16(a4, vld1q_s16(w + 32U));
            a5 = vaddq_s16(a5, vld1q_s16(w + 40U));
            a6 = vaddq_s16(a6, vld1q_s16(w + 48U));
            a7 = vaddq_s16(a7, vld1q_s16(w + 56U));
            a8 = vaddq_s16(a8, vld1q_s16(w + 64U));
            a9 = vaddq_s16(a9, vld1q_s16(w + 72U));
            a10 = vaddq_s16(a10, vld1q_s16(w + 80U));
            a11 = vaddq_s16(a11, vld1q_s16(w + 88U));
            a12 = vaddq_s16(a12, vld1q_s16(w + 96U));
            a13 = vaddq_s16(a13, vld1q_s16(w + 104U));
            a14 = vaddq_s16(a14, vld1q_s16(w + 112U));
            a15 = vaddq_s16(a15, vld1q_s16(w + 120U));
        }
        vst1q_s16(cached_sums + hidden, a0);
        vst1q_s16(cached_sums + hidden + 8U, a1);
        vst1q_s16(cached_sums + hidden + 16U, a2);
        vst1q_s16(cached_sums + hidden + 24U, a3);
        vst1q_s16(cached_sums + hidden + 32U, a4);
        vst1q_s16(cached_sums + hidden + 40U, a5);
        vst1q_s16(cached_sums + hidden + 48U, a6);
        vst1q_s16(cached_sums + hidden + 56U, a7);
        vst1q_s16(cached_sums + hidden + 64U, a8);
        vst1q_s16(cached_sums + hidden + 72U, a9);
        vst1q_s16(cached_sums + hidden + 80U, a10);
        vst1q_s16(cached_sums + hidden + 88U, a11);
        vst1q_s16(cached_sums + hidden + 96U, a12);
        vst1q_s16(cached_sums + hidden + 104U, a13);
        vst1q_s16(cached_sums + hidden + 112U, a14);
        vst1q_s16(cached_sums + hidden + 120U, a15);
        vst1q_s16(target_sums + hidden, a0);
        vst1q_s16(target_sums + hidden + 8U, a1);
        vst1q_s16(target_sums + hidden + 16U, a2);
        vst1q_s16(target_sums + hidden + 24U, a3);
        vst1q_s16(target_sums + hidden + 32U, a4);
        vst1q_s16(target_sums + hidden + 40U, a5);
        vst1q_s16(target_sums + hidden + 48U, a6);
        vst1q_s16(target_sums + hidden + 56U, a7);
        vst1q_s16(target_sums + hidden + 64U, a8);
        vst1q_s16(target_sums + hidden + 72U, a9);
        vst1q_s16(target_sums + hidden + 80U, a10);
        vst1q_s16(target_sums + hidden + 88U, a11);
        vst1q_s16(target_sums + hidden + 96U, a12);
        vst1q_s16(target_sums + hidden + 104U, a13);
        vst1q_s16(target_sums + hidden + 112U, a14);
        vst1q_s16(target_sums + hidden + 120U, a15);
    }
    for (; hidden + 32U <= count; hidden += 32U) {
        int16x8_t a0 = vld1q_s16(cached_sums + hidden);
        int16x8_t a1 = vld1q_s16(cached_sums + hidden + 8U);
        int16x8_t a2 = vld1q_s16(cached_sums + hidden + 16U);
        int16x8_t a3 = vld1q_s16(cached_sums + hidden + 24U);
        for (std::size_t i = 0; i < rem_n; ++i) {
            const std::int16_t* const w = rem_rows[i] + hidden;
            a0 = vsubq_s16(a0, vld1q_s16(w));
            a1 = vsubq_s16(a1, vld1q_s16(w + 8U));
            a2 = vsubq_s16(a2, vld1q_s16(w + 16U));
            a3 = vsubq_s16(a3, vld1q_s16(w + 24U));
        }
        for (std::size_t i = 0; i < add_n; ++i) {
            const std::int16_t* const w = add_rows[i] + hidden;
            a0 = vaddq_s16(a0, vld1q_s16(w));
            a1 = vaddq_s16(a1, vld1q_s16(w + 8U));
            a2 = vaddq_s16(a2, vld1q_s16(w + 16U));
            a3 = vaddq_s16(a3, vld1q_s16(w + 24U));
        }
        vst1q_s16(cached_sums + hidden, a0);
        vst1q_s16(cached_sums + hidden + 8U, a1);
        vst1q_s16(cached_sums + hidden + 16U, a2);
        vst1q_s16(cached_sums + hidden + 24U, a3);
        vst1q_s16(target_sums + hidden, a0);
        vst1q_s16(target_sums + hidden + 8U, a1);
        vst1q_s16(target_sums + hidden + 16U, a2);
        vst1q_s16(target_sums + hidden + 24U, a3);
    }
    for (; hidden + 8U <= count; hidden += 8U) {
        int16x8_t a0 = vld1q_s16(cached_sums + hidden);
        for (std::size_t i = 0; i < rem_n; ++i) {
            a0 = vsubq_s16(a0, vld1q_s16(rem_rows[i] + hidden));
        }
        for (std::size_t i = 0; i < add_n; ++i) {
            a0 = vaddq_s16(a0, vld1q_s16(add_rows[i] + hidden));
        }
        vst1q_s16(cached_sums + hidden, a0);
        vst1q_s16(target_sums + hidden, a0);
    }
#elif KOI_NNUE_COMPILED_AVX2
    if (avx2_available()) {
        for (; hidden + 128U <= count; hidden += 128U) {
            __m256i a0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(cached_sums + hidden));
            __m256i a1 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(cached_sums + hidden + 16U));
            __m256i a2 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(cached_sums + hidden + 32U));
            __m256i a3 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(cached_sums + hidden + 48U));
            __m256i a4 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(cached_sums + hidden + 64U));
            __m256i a5 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(cached_sums + hidden + 80U));
            __m256i a6 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(cached_sums + hidden + 96U));
            __m256i a7 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(cached_sums + hidden + 112U));
            for (std::size_t i = 0; i < rem_n; ++i) {
                const std::int16_t* const w = rem_rows[i] + hidden;
                a0 = _mm256_sub_epi16(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w)));
                a1 = _mm256_sub_epi16(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 16U)));
                a2 = _mm256_sub_epi16(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32U)));
                a3 = _mm256_sub_epi16(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 48U)));
                a4 = _mm256_sub_epi16(a4, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 64U)));
                a5 = _mm256_sub_epi16(a5, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 80U)));
                a6 = _mm256_sub_epi16(a6, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 96U)));
                a7 = _mm256_sub_epi16(a7, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 112U)));
            }
            for (std::size_t i = 0; i < add_n; ++i) {
                const std::int16_t* const w = add_rows[i] + hidden;
                a0 = _mm256_add_epi16(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w)));
                a1 = _mm256_add_epi16(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 16U)));
                a2 = _mm256_add_epi16(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32U)));
                a3 = _mm256_add_epi16(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 48U)));
                a4 = _mm256_add_epi16(a4, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 64U)));
                a5 = _mm256_add_epi16(a5, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 80U)));
                a6 = _mm256_add_epi16(a6, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 96U)));
                a7 = _mm256_add_epi16(a7, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 112U)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(cached_sums + hidden), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(cached_sums + hidden + 16U), a1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(cached_sums + hidden + 32U), a2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(cached_sums + hidden + 48U), a3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(cached_sums + hidden + 64U), a4);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(cached_sums + hidden + 80U), a5);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(cached_sums + hidden + 96U), a6);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(cached_sums + hidden + 112U), a7);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(target_sums + hidden), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(target_sums + hidden + 16U), a1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(target_sums + hidden + 32U), a2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(target_sums + hidden + 48U), a3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(target_sums + hidden + 64U), a4);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(target_sums + hidden + 80U), a5);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(target_sums + hidden + 96U), a6);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(target_sums + hidden + 112U), a7);
        }
        for (; hidden + 32U <= count; hidden += 32U) {
            __m256i a0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(cached_sums + hidden));
            __m256i a1 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(cached_sums + hidden + 16U));
            for (std::size_t i = 0; i < rem_n; ++i) {
                const std::int16_t* const w = rem_rows[i] + hidden;
                a0 = _mm256_sub_epi16(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w)));
                a1 = _mm256_sub_epi16(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 16U)));
            }
            for (std::size_t i = 0; i < add_n; ++i) {
                const std::int16_t* const w = add_rows[i] + hidden;
                a0 = _mm256_add_epi16(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w)));
                a1 = _mm256_add_epi16(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 16U)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(cached_sums + hidden), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(cached_sums + hidden + 16U), a1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(target_sums + hidden), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(target_sums + hidden + 16U), a1);
        }
        for (; hidden + 16U <= count; hidden += 16U) {
            __m256i a0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(cached_sums + hidden));
            for (std::size_t i = 0; i < rem_n; ++i) {
                const std::int16_t* const w = rem_rows[i] + hidden;
                a0 = _mm256_sub_epi16(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w)));
            }
            for (std::size_t i = 0; i < add_n; ++i) {
                const std::int16_t* const w = add_rows[i] + hidden;
                a0 = _mm256_add_epi16(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(cached_sums + hidden), a0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(target_sums + hidden), a0);
        }
    }
#endif
    for (; hidden < count; ++hidden) {
        int acc = cached_sums[hidden];
        for (std::size_t i = 0; i < rem_n; ++i) {
            acc -= rem_rows[i][hidden];
        }
        for (std::size_t i = 0; i < add_n; ++i) {
            acc += add_rows[i][hidden];
        }
        const auto updated = static_cast<std::int16_t>(acc);
        cached_sums[hidden] = updated;
        target_sums[hidden] = updated;
    }
}

KOI_DELTA_ALWAYS_INLINE void apply_psqt_sub1_add1(
    const std::int16_t* KOI_DELTA_RESTRICT const base,
    const std::int32_t* KOI_DELTA_RESTRICT const src,
    std::int32_t* KOI_DELTA_RESTRICT const dst,
    const std::uint16_t sub0,
    const std::uint16_t add0) noexcept {
    static_assert(kKoiNnueOutputBucketCount == 8U);
    const std::int16_t* const w_sub0 = base + static_cast<std::size_t>(sub0) * 8U;
    const std::int16_t* const w_add0 = base + static_cast<std::size_t>(add0) * 8U;
#if KOI_NNUE_COMPILED_NEON
    const int16x8_t s0 = vld1q_s16(w_sub0);
    const int16x8_t a0 = vld1q_s16(w_add0);
    int32x4_t lo = vld1q_s32(src);
    int32x4_t hi = vld1q_s32(src + 4U);
    lo = vaddw_s16(vsubw_s16(lo, vget_low_s16(s0)), vget_low_s16(a0));
    hi = vaddw_s16(vsubw_s16(hi, vget_high_s16(s0)), vget_high_s16(a0));
    vst1q_s32(dst, lo);
    vst1q_s32(dst + 4U, hi);
#elif KOI_NNUE_COMPILED_AVX2
    if (avx2_available()) {
        __m256i acc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
        acc = _mm256_sub_epi32(
            acc, _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w_sub0))));
        acc = _mm256_add_epi32(
            acc, _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w_add0))));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), acc);
        return;
    }
    for (std::size_t b = 0; b < 8U; ++b) {
        dst[b] = src[b] - static_cast<std::int32_t>(w_sub0[b]) +
            static_cast<std::int32_t>(w_add0[b]);
    }
#else
    for (std::size_t b = 0; b < 8U; ++b) {
        dst[b] = src[b] - static_cast<std::int32_t>(w_sub0[b]) +
            static_cast<std::int32_t>(w_add0[b]);
    }
#endif
}

KOI_DELTA_ALWAYS_INLINE void apply_psqt_sub2_add1(
    const std::int16_t* KOI_DELTA_RESTRICT const base,
    const std::int32_t* KOI_DELTA_RESTRICT const src,
    std::int32_t* KOI_DELTA_RESTRICT const dst,
    const std::uint16_t sub0,
    const std::uint16_t sub1,
    const std::uint16_t add0) noexcept {
    static_assert(kKoiNnueOutputBucketCount == 8U);
    const std::int16_t* const w_sub0 = base + static_cast<std::size_t>(sub0) * 8U;
    const std::int16_t* const w_sub1 = base + static_cast<std::size_t>(sub1) * 8U;
    const std::int16_t* const w_add0 = base + static_cast<std::size_t>(add0) * 8U;
#if KOI_NNUE_COMPILED_NEON
    const int16x8_t s0 = vld1q_s16(w_sub0);
    const int16x8_t s1 = vld1q_s16(w_sub1);
    const int16x8_t a0 = vld1q_s16(w_add0);
    int32x4_t lo = vld1q_s32(src);
    int32x4_t hi = vld1q_s32(src + 4U);
    lo = vaddw_s16(vsubw_s16(vsubw_s16(lo, vget_low_s16(s0)), vget_low_s16(s1)), vget_low_s16(a0));
    hi = vaddw_s16(vsubw_s16(vsubw_s16(hi, vget_high_s16(s0)), vget_high_s16(s1)), vget_high_s16(a0));
    vst1q_s32(dst, lo);
    vst1q_s32(dst + 4U, hi);
#elif KOI_NNUE_COMPILED_AVX2
    if (avx2_available()) {
        __m256i acc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
        acc = _mm256_sub_epi32(
            acc, _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w_sub0))));
        acc = _mm256_sub_epi32(
            acc, _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w_sub1))));
        acc = _mm256_add_epi32(
            acc, _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w_add0))));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), acc);
        return;
    }
    for (std::size_t b = 0; b < 8U; ++b) {
        dst[b] = src[b] - static_cast<std::int32_t>(w_sub0[b]) -
            static_cast<std::int32_t>(w_sub1[b]) + static_cast<std::int32_t>(w_add0[b]);
    }
#else
    for (std::size_t b = 0; b < 8U; ++b) {
        dst[b] = src[b] - static_cast<std::int32_t>(w_sub0[b]) -
            static_cast<std::int32_t>(w_sub1[b]) + static_cast<std::int32_t>(w_add0[b]);
    }
#endif
}

KOI_DELTA_ALWAYS_INLINE void apply_psqt_sub2_add2(
    const std::int16_t* KOI_DELTA_RESTRICT const base,
    const std::int32_t* KOI_DELTA_RESTRICT const src,
    std::int32_t* KOI_DELTA_RESTRICT const dst,
    const std::uint16_t sub0,
    const std::uint16_t sub1,
    const std::uint16_t add0,
    const std::uint16_t add1) noexcept {
    static_assert(kKoiNnueOutputBucketCount == 8U);
    const std::int16_t* const w_sub0 = base + static_cast<std::size_t>(sub0) * 8U;
    const std::int16_t* const w_sub1 = base + static_cast<std::size_t>(sub1) * 8U;
    const std::int16_t* const w_add0 = base + static_cast<std::size_t>(add0) * 8U;
    const std::int16_t* const w_add1 = base + static_cast<std::size_t>(add1) * 8U;
#if KOI_NNUE_COMPILED_NEON
    const int16x8_t s0 = vld1q_s16(w_sub0);
    const int16x8_t s1 = vld1q_s16(w_sub1);
    const int16x8_t a0 = vld1q_s16(w_add0);
    const int16x8_t a1 = vld1q_s16(w_add1);
    int32x4_t lo = vld1q_s32(src);
    int32x4_t hi = vld1q_s32(src + 4U);
    lo = vaddw_s16(vaddw_s16(vsubw_s16(vsubw_s16(lo, vget_low_s16(s0)), vget_low_s16(s1)),
                             vget_low_s16(a0)),
                   vget_low_s16(a1));
    hi = vaddw_s16(vaddw_s16(vsubw_s16(vsubw_s16(hi, vget_high_s16(s0)), vget_high_s16(s1)),
                             vget_high_s16(a0)),
                   vget_high_s16(a1));
    vst1q_s32(dst, lo);
    vst1q_s32(dst + 4U, hi);
#elif KOI_NNUE_COMPILED_AVX2
    if (avx2_available()) {
        __m256i acc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
        acc = _mm256_sub_epi32(
            acc, _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w_sub0))));
        acc = _mm256_sub_epi32(
            acc, _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w_sub1))));
        acc = _mm256_add_epi32(
            acc, _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w_add0))));
        acc = _mm256_add_epi32(
            acc, _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w_add1))));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), acc);
        return;
    }
    for (std::size_t b = 0; b < 8U; ++b) {
        dst[b] = src[b] - static_cast<std::int32_t>(w_sub0[b]) -
            static_cast<std::int32_t>(w_sub1[b]) + static_cast<std::int32_t>(w_add0[b]) +
            static_cast<std::int32_t>(w_add1[b]);
    }
#else
    for (std::size_t b = 0; b < 8U; ++b) {
        dst[b] = src[b] - static_cast<std::int32_t>(w_sub0[b]) -
            static_cast<std::int32_t>(w_sub1[b]) + static_cast<std::int32_t>(w_add0[b]) +
            static_cast<std::int32_t>(w_add1[b]);
    }
#endif
}

void apply_psqt_diffs(
    const std::int16_t* const base,
    std::int32_t* const cached_psqt,
    std::int32_t* const target_psqt,
    const std::span<const std::uint16_t> removed,
    const std::span<const std::uint16_t> added) noexcept {
    static_assert(kKoiNnueOutputBucketCount == 8U);
#if KOI_NNUE_COMPILED_NEON
    int32x4_t lo = vld1q_s32(cached_psqt);
    int32x4_t hi = vld1q_s32(cached_psqt + 4U);
    for (const std::uint16_t feat : removed) {
        const int16x8_t w = vld1q_s16(base + static_cast<std::size_t>(feat) * 8U);
        lo = vsubw_s16(lo, vget_low_s16(w));
#if defined(__aarch64__)
        hi = vsubw_high_s16(hi, w);
#else
        hi = vsubw_s16(hi, vget_high_s16(w));
#endif
    }
    for (const std::uint16_t feat : added) {
        const int16x8_t w = vld1q_s16(base + static_cast<std::size_t>(feat) * 8U);
        lo = vaddw_s16(lo, vget_low_s16(w));
#if defined(__aarch64__)
        hi = vaddw_high_s16(hi, w);
#else
        hi = vaddw_s16(hi, vget_high_s16(w));
#endif
    }
    vst1q_s32(cached_psqt, lo);
    vst1q_s32(cached_psqt + 4U, hi);
    vst1q_s32(target_psqt, lo);
    vst1q_s32(target_psqt + 4U, hi);
#else
    for (const std::uint16_t feat : removed) {
        const std::int16_t* const row = base + static_cast<std::size_t>(feat) * 8U;
        for (std::size_t b = 0; b < 8U; ++b) {
            cached_psqt[b] -= static_cast<std::int32_t>(row[b]);
        }
    }
    for (const std::uint16_t feat : added) {
        const std::int16_t* const row = base + static_cast<std::size_t>(feat) * 8U;
        for (std::size_t b = 0; b < 8U; ++b) {
            cached_psqt[b] += static_cast<std::int32_t>(row[b]);
        }
    }
    std::copy_n(cached_psqt, 8U, target_psqt);
#endif
}

#undef KOI_DELTA_ALWAYS_INLINE
#undef KOI_DELTA_RESTRICT

} // namespace

void NnueWorker::store_threat_list(const std::size_t perspective, const std::size_t slot,
                                   const NnueSparseFeaturesThreatV1& list) {
    std::copy_n(list.indices.data(), list.count,
                slot_threats_[perspective].data() + slot * kThreatListCapacity);
    slot_threat_counts_[perspective][slot] = static_cast<std::uint8_t>(list.count);
}

void NnueWorker::apply_threat_deltas(const EvaluationFeatures& child_features,
                                     const Color perspective, const std::size_t slot) {
    const std::size_t index = perspective == Color::white ? 0U : 1U;
    const NnueSparseFeaturesThreatV1 child_list =
        EvaluationFeatureExtractor::encode_sparse_threat_v1(child_features, perspective);
    const std::uint16_t* previous =
        slot_threats_[index].data() + slot * kThreatListCapacity;
    const std::size_t previous_count = slot_threat_counts_[index][slot];
    std::size_t old_index = 0;
    std::size_t new_index = 0;
    while (old_index < previous_count && new_index < child_list.count) {
        if (previous[old_index] == child_list.indices[new_index]) {
            ++old_index;
            ++new_index;
        } else if (previous[old_index] < child_list.indices[new_index]) {
            apply_feature_delta(index, slot, previous[old_index], -1);
            ++old_index;
        } else {
            apply_feature_delta(index, slot, child_list.indices[new_index], 1);
            ++new_index;
        }
    }
    for (; old_index < previous_count; ++old_index) {
        apply_feature_delta(index, slot, previous[old_index], -1);
    }
    for (; new_index < child_list.count; ++new_index) {
        apply_feature_delta(index, slot, child_list.indices[new_index], 1);
    }
    store_threat_list(index, slot, child_list);
}

void NnueWorker::apply_move_deltas(
    const GameState& child,
    const MoveMetadata& metadata,
    const std::size_t slot,
    const std::array<const std::int32_t*, kIncrementalPerspectives>& parent_values,
    const Color mover) {
    // The child's feature view is needed when a perspective's own king
    // crosses a bucket boundary and, for v5, to diff the threat feature set.
    // Everything else is derived from the move metadata, which keeps the hot
    // make path allocation- and scan-free for v4.
    const Square from = metadata.move.from();
    const Square to = metadata.move.to();
    const MoveKind kind = metadata.kind;
    const PieceType moving = metadata.moving_piece;
    // The slot metadata was initialized from the parent, so its piece count is
    // the parent count.  A refresh stores the exact child count, so the
    // decrement below is skipped in that case.
    const std::uint8_t parent_pieces = slot_pieces_[slot];
    std::array<bool, kIncrementalPerspectives> refreshed{};
    for (std::size_t index = 0; index < kIncrementalPerspectives; ++index) {
        const Color real = index == 0U ? Color::white : Color::black;
        if (moving == PieceType::king && mover == real) {
            // Only a bucket crossing needs a rebuild; a king step inside one
            // bucket is a plain remove/add pair and castling's rook delta is
            // applied below.  The rebuild covers the king and the castling
            // rook together.
            const std::size_t child_bucket =
                EvaluationFeatureExtractor::halfka_king_bucket_for_square(to, real);
            if (child_bucket != slot_buckets_[index][slot]) {
                if (!threat_features_) {
                    refresh_slot_perspective_v4_finny(child, real, slot);
                } else {
                    refresh_slot_perspective(
                        EvaluationFeatureExtractor::extract(child), real, slot);
                }
                refreshed[index] = true;
                continue;
            }
        }
        const std::size_t bucket = slot_buckets_[index][slot];
        std::array<std::uint16_t, 2> removed{};
        std::array<std::uint16_t, 2> added{};
        std::size_t removed_count = 0;
        std::size_t added_count = 0;
        removed[removed_count++] =
            EvaluationFeatureExtractor::halfka_king_bucket_feature_index(
                bucket, real, Piece{moving, mover}, from);
        if (metadata.captured_piece != PieceType::none) {
            const Square captured = kind == MoveKind::en_passant
                ? en_passant_captured_square(to, mover)
                : to;
            removed[removed_count++] =
                EvaluationFeatureExtractor::halfka_king_bucket_feature_index(
                    bucket, real, Piece{metadata.captured_piece, opposite(mover)},
                    captured);
        }
        const PieceType placed = kind == MoveKind::promotion ?
            promotion_piece_type(metadata.move.promotion()) : moving;
        added[added_count++] =
            EvaluationFeatureExtractor::halfka_king_bucket_feature_index(
                bucket, real, Piece{placed, mover}, to);
        if (kind == MoveKind::castling) {
            const CastlingRookSquares rook = castling_rook_squares(to, mover);
            removed[removed_count++] =
                EvaluationFeatureExtractor::halfka_king_bucket_feature_index(
                    bucket, real, Piece{PieceType::rook, mover}, rook.from);
            added[added_count++] =
                EvaluationFeatureExtractor::halfka_king_bucket_feature_index(
                    bucket, real, Piece{PieceType::rook, mover}, rook.to);
        }
        apply_fused_perspective_deltas(
            parent_values[index],
            slot_values_[index].data() + slot * hidden_units_,
            std::span<const std::uint16_t>(removed.data(), removed_count),
            std::span<const std::uint16_t>(added.data(), added_count));
    }
    if (!refreshed[0] && !refreshed[1]) {
        slot_pieces_[slot] = static_cast<std::uint8_t>(
            parent_pieces - (metadata.captured_piece != PieceType::none ? 1U : 0U));
    }
    if (threat_features_) {
        const EvaluationFeatures child_features =
            EvaluationFeatureExtractor::extract(child);
        for (std::size_t index = 0; index < kIncrementalPerspectives; ++index) {
            if (!refreshed[index]) {
                apply_threat_deltas(child_features,
                    index == 0U ? Color::white : Color::black, slot);
            }
        }
    }
}

bool NnueWorker::prepare_child_slot_metadata(
    const int ply, const int child_slot, const std::uint64_t parent_key,
    std::array<const std::int32_t*, kIncrementalPerspectives>& parent_values) {
    const std::size_t child = static_cast<std::size_t>(child_slot);
    if (scratch_valid_ && scratch_key_ == parent_key) {
        for (std::size_t index = 0; index < kIncrementalPerspectives; ++index) {
            parent_values[index] = scratch_values_[index].data();
            slot_buckets_[index][child] = scratch_buckets_[index];
            if (threat_features_) {
                slot_threat_counts_[index][child] = scratch_threat_counts_[index];
                std::copy_n(scratch_threats_[index].data(), kThreatListCapacity,
                            slot_threats_[index].data() + child * kThreatListCapacity);
            }
        }
        slot_pieces_[child] = scratch_pieces_;
        return true;
    }
    if (slot_cursor_ == ply && slot_valid_[static_cast<std::size_t>(ply)] != 0 &&
        slot_keys_[static_cast<std::size_t>(ply)] == parent_key) {
        const std::size_t from_slot = static_cast<std::size_t>(ply);
        for (std::size_t index = 0; index < kIncrementalPerspectives; ++index) {
            parent_values[index] = slot_values_[index].data() + from_slot * hidden_units_;
            slot_buckets_[index][child] = slot_buckets_[index][from_slot];
            if (threat_features_) {
                slot_threat_counts_[index][child] = slot_threat_counts_[index][from_slot];
                std::copy_n(slot_threats_[index].data() + from_slot * kThreatListCapacity,
                            kThreatListCapacity,
                            slot_threats_[index].data() + child * kThreatListCapacity);
            }
        }
        slot_pieces_[child] = slot_pieces_[from_slot];
        return true;
    }
    slot_valid_[child] = 0;
    slot_cursor_ = -1;
    scratch_valid_ = false;
    ++incremental_fallback_count_;
    return false;
}

bool NnueWorker::prepare_child_slot(const int ply, const int child_slot,
                                    const std::uint64_t parent_key) {
    const std::size_t child = static_cast<std::size_t>(child_slot);
    if (scratch_valid_ && scratch_key_ == parent_key) {
        for (std::size_t index = 0; index < kIncrementalPerspectives; ++index) {
            std::copy_n(scratch_values_[index].data(), hidden_units_,
                        slot_values_[index].data() + child * hidden_units_);
            slot_buckets_[index][child] = scratch_buckets_[index];
            if (threat_features_) {
                slot_threat_counts_[index][child] = scratch_threat_counts_[index];
                std::copy_n(scratch_threats_[index].data(), kThreatListCapacity,
                            slot_threats_[index].data() + child * kThreatListCapacity);
            }
        }
        slot_pieces_[child] = scratch_pieces_;
        return true;
    }
    if (slot_cursor_ == ply && slot_valid_[static_cast<std::size_t>(ply)] != 0 &&
        slot_keys_[static_cast<std::size_t>(ply)] == parent_key) {
        copy_slot_forward(static_cast<std::size_t>(ply), child);
        return true;
    }
    slot_valid_[child] = 0;
    slot_cursor_ = -1;
    scratch_valid_ = false;
    ++incremental_fallback_count_;
    return false;
}

bool NnueWorker::prepare_lazy_parent_slot_v4(const int ply, const std::size_t child,
                                             const std::uint64_t parent_key) {
    const std::size_t from_slot = static_cast<std::size_t>(ply);
    if (scratch_valid_ && scratch_key_ == parent_key) {
        if (slot_valid_[from_slot] == 0 || slot_keys_[from_slot] != parent_key ||
            slot_computed_[0][from_slot] == 0 || slot_computed_[1][from_slot] == 0) {
            for (std::size_t index = 0; index < kIncrementalPerspectives; ++index) {
                if (int16_safe_) {
                    std::copy_n(scratch_values_16_data(index), hidden_units_,
                                slot_values_16_data(index) + from_slot * hidden_units_);
                } else {
                    std::copy_n(scratch_values_[index].data(), hidden_units_,
                                slot_values_[index].data() + from_slot * hidden_units_);
                }
                if (halfka_hm_psqt_) {
                    std::copy_n(scratch_psqt_data(index), kKoiNnueOutputBucketCount,
                                slot_psqt_data(index, from_slot));
                }
                slot_buckets_[index][from_slot] = scratch_buckets_[index];
                slot_computed_[index][from_slot] = 1;
            }
            slot_pieces_[from_slot] = scratch_pieces_;
            slot_keys_[from_slot] = parent_key;
            slot_valid_[from_slot] = 1;
        }
        return true;
    }
    if (slot_cursor_ == ply && slot_valid_[from_slot] != 0 &&
        slot_keys_[from_slot] == parent_key) {
        return true;
    }
    slot_valid_[child] = 0;
    slot_cursor_ = -1;
    scratch_valid_ = false;
    ++incremental_fallback_count_;
    return false;
}

template <typename SumT>
void NnueWorker::materialize_slot_perspective_v4_impl(const GameState& state,
                                                      const std::size_t index,
                                                      const std::size_t slot) {
    if (slot_computed_[index][slot] != 0) {
        return;
    }
    auto* values_base = [&]() noexcept -> SumT* {
        if constexpr (std::is_same_v<SumT, std::int16_t>) {
            return slot_values_16_data(index);
        } else {
            return slot_values_[index].data();
        }
    }();
    std::size_t s = slot;
    while (slot_computed_[index][s] == 0) {
        if (s == 0 || slot_buckets_[index][s] != slot_buckets_[index][s - 1U]) {
            const Color real = index == 0U ? Color::white : Color::black;
            refresh_finny_bucket_v4_impl<SumT>(
                state.piece_bitboards(), real, slot_buckets_[index][slot],
                values_base + slot * hidden_units_,
                halfka_hm_psqt_ ? slot_psqt_data(index, slot) : nullptr);
            slot_computed_[index][slot] = 1;
            return;
        }
        --s;
    }
    const Color real = index == 0U ? Color::white : Color::black;
    const std::int16_t* const weight_base = weights_->feature_weights.data();
    const std::size_t count = hidden_units_;
    const bool update_psqt = halfka_hm_psqt_;
    const std::int16_t* const psqt_base = update_psqt ? weights_->psqt_weights.data() : nullptr;
    const std::size_t bucket = slot_buckets_[index][slot];
    const bool hm_v2 = halfka_hm_v9_ || halfka_hm_v10_;
    const std::size_t feat_bucket = hm_v2 ? (bucket >> 1U) : bucket;
    const std::size_t base = feat_bucket * kNnuePieceSquareV1FeatureCount;
    const std::size_t sq_xor = (real == Color::white ? 0U : 56U) ^
        (hm_v2 && (bucket & 1U) != 0U ? 7U : 0U);
    const auto feature_idx = [&](const Piece pc, const Square sq) noexcept -> std::uint16_t {
        const std::size_t type = static_cast<std::size_t>(pc.type);
        const std::size_t plane = pc.color == real ? (type - 1U) : (type + 5U);
        return static_cast<std::uint16_t>(base + plane * 64U + (sq.index() ^ sq_xor));
    };
    const SumT* src_ptr = values_base + s * count;
    const std::int32_t* src_psqt = update_psqt ? slot_psqt_data(index, s) : nullptr;
    for (std::size_t cur = s + 1U; cur <= slot; ++cur) {
        const PendingMoveV4& pm = slot_pending_move_[cur];
        SumT* const target_ptr = values_base + cur * count;
        if (pm.is_null) {
            if (cur < slot) {
                continue;
            }
            std::copy_n(src_ptr, count, target_ptr);
            if (update_psqt) {
                std::copy_n(src_psqt, kKoiNnueOutputBucketCount, slot_psqt_data(index, cur));
            }
        } else {
            const Square from = pm.move.from();
            const Square to = pm.move.to();
            const std::uint16_t sub0 = feature_idx(Piece{pm.moving_piece, pm.mover}, from);
            const PieceType placed = pm.kind == MoveKind::promotion ?
                promotion_piece_type(pm.move.promotion()) : pm.moving_piece;
            const std::uint16_t add0 = feature_idx(Piece{placed, pm.mover}, to);
            if constexpr (std::is_same_v<SumT, std::int16_t>) {
                if (pm.captured_piece != PieceType::none) {
                    const Square captured = pm.kind == MoveKind::en_passant
                        ? en_passant_captured_square(to, pm.mover)
                        : to;
                    const std::uint16_t sub1 = feature_idx(
                        Piece{pm.captured_piece, opposite(pm.mover)}, captured);
                    apply_fused_s16_sub2_add1(
                        weight_base, count, src_ptr, target_ptr, sub0, sub1, add0);
                    if (update_psqt) {
                        std::int32_t* const dst_psqt = slot_psqt_data(index, cur);
                        apply_psqt_sub2_add1(psqt_base, src_psqt, dst_psqt, sub0, sub1, add0);
                        src_psqt = dst_psqt;
                    }
                } else if (pm.kind == MoveKind::castling) [[unlikely]] {
                    const CastlingRookSquares rook = castling_rook_squares(to, pm.mover);
                    const std::uint16_t sub1 = feature_idx(
                        Piece{PieceType::rook, pm.mover}, rook.from);
                    const std::uint16_t add1 = feature_idx(
                        Piece{PieceType::rook, pm.mover}, rook.to);
                    apply_fused_s16_sub2_add2(
                        weight_base, count, src_ptr, target_ptr, sub0, sub1, add0, add1);
                    if (update_psqt) {
                        std::int32_t* const dst_psqt = slot_psqt_data(index, cur);
                        apply_psqt_sub2_add2(psqt_base, src_psqt, dst_psqt, sub0, sub1, add0, add1);
                        src_psqt = dst_psqt;
                    }
                } else {
                    apply_fused_s16_sub1_add1(
                        weight_base, count, src_ptr, target_ptr, sub0, add0);
                    if (update_psqt) {
                        std::int32_t* const dst_psqt = slot_psqt_data(index, cur);
                        apply_psqt_sub1_add1(psqt_base, src_psqt, dst_psqt, sub0, add0);
                        src_psqt = dst_psqt;
                    }
                }
            } else {
                std::array<std::uint16_t, 2> removed{sub0, 0};
                std::array<std::uint16_t, 2> added{add0, 0};
                std::size_t removed_count = 1U;
                std::size_t added_count = 1U;
                if (pm.captured_piece != PieceType::none) {
                    const Square captured = pm.kind == MoveKind::en_passant
                        ? en_passant_captured_square(to, pm.mover)
                        : to;
                    removed[removed_count++] = feature_idx(
                        Piece{pm.captured_piece, opposite(pm.mover)}, captured);
                }
                if (pm.kind == MoveKind::castling) {
                    const CastlingRookSquares rook = castling_rook_squares(to, pm.mover);
                    removed[removed_count++] = feature_idx(
                        Piece{PieceType::rook, pm.mover}, rook.from);
                    added[added_count++] = feature_idx(
                        Piece{PieceType::rook, pm.mover}, rook.to);
                }
                apply_fused_perspective_deltas(
                    src_ptr, target_ptr,
                    std::span<const std::uint16_t>(removed.data(), removed_count),
                    std::span<const std::uint16_t>(added.data(), added_count));
                if (update_psqt) {
                    std::int32_t* const dst_psqt = slot_psqt_data(index, cur);
                    if (removed_count == 2U && added_count == 2U) {
                        apply_psqt_sub2_add2(psqt_base, src_psqt, dst_psqt,
                                             removed[0], removed[1], added[0], added[1]);
                    } else if (removed_count == 2U) {
                        apply_psqt_sub2_add1(psqt_base, src_psqt, dst_psqt,
                                             removed[0], removed[1], added[0]);
                    } else {
                        apply_psqt_sub1_add1(psqt_base, src_psqt, dst_psqt, removed[0], added[0]);
                    }
                    src_psqt = dst_psqt;
                }
            }
            src_ptr = target_ptr;
        }
        slot_computed_[index][cur] = 1;
    }
}

void NnueWorker::materialize_slot_perspective_v4(const GameState& state,
                                                 const std::size_t index,
                                                 const std::size_t slot) {
    materialize_slot_perspective_v4_impl<std::int32_t>(state, index, slot);
}

void NnueWorker::on_make_move(const GameState& child, const MoveMetadata& metadata,
                              const int ply, const std::uint64_t parent_key) {
    if (!supports_incremental()) {
        return;
    }
    on_make_move_with_key(child, metadata, ply, parent_key, child.position_key_and_side());
}

void NnueWorker::on_make_move_with_key(const GameState& child, const MoveMetadata& metadata,
                                       const int ply, const std::uint64_t parent_key,
                                       const PositionKeyAndSide child_ks) {
    if (!supports_incremental()) [[unlikely]] {
        return;
    }
    if (!storage_ready_) [[unlikely]] {
        ensure_incremental_storage();
    }
    const int child_slot = ply + 1;
    if (ply < 0 || static_cast<std::size_t>(child_slot) >= kIncrementalSlotCount) [[unlikely]] {
        slot_cursor_ = -1;
        scratch_valid_ = false;
        ++incremental_fallback_count_;
        return;
    }
    const std::size_t child_idx = static_cast<std::size_t>(child_slot);
    if (!threat_features_) [[likely]] {
        const std::size_t from_slot = static_cast<std::size_t>(ply);
        if (!(!scratch_valid_ && slot_cursor_ == ply &&
              slot_valid_[from_slot] != 0 && slot_keys_[from_slot] == parent_key)) [[unlikely]] {
            if (!prepare_lazy_parent_slot_v4(ply, child_idx, parent_key)) [[unlikely]] {
                return;
            }
        }
        const Color mover = opposite(child_ks.side_to_move);
        const PieceType moving = metadata.moving_piece;
        if (moving == PieceType::king) [[unlikely]] {
            const std::size_t mover_idx = mover == Color::white ? 0U : 1U;
            slot_buckets_[mover_idx][child_idx] =
                static_cast<std::uint8_t>(finny_slot_for_square(metadata.move.to(), mover));
            slot_buckets_[1U - mover_idx][child_idx] =
                slot_buckets_[1U - mover_idx][from_slot];
        } else {
            slot_buckets_[0][child_idx] = slot_buckets_[0][from_slot];
            slot_buckets_[1][child_idx] = slot_buckets_[1][from_slot];
        }
        PendingMoveV4& pm = slot_pending_move_[child_idx];
        pm.move = metadata.move;
        pm.moving_piece = moving;
        pm.captured_piece = metadata.captured_piece;
        pm.kind = metadata.kind;
        pm.mover = mover;
        pm.is_null = false;
        slot_computed_[0][child_idx] = 0;
        slot_computed_[1][child_idx] = 0;
        slot_pieces_[child_idx] = static_cast<std::uint8_t>(
            slot_pieces_[from_slot] -
            static_cast<std::uint8_t>(metadata.captured_piece != PieceType::none));
        slot_keys_[child_idx] = child_ks.position_key;
        slot_valid_[child_idx] = 1;
        slot_cursor_ = child_slot;
        return;
    }
    std::array<const std::int32_t*, kIncrementalPerspectives> parent_values{};
    if (!prepare_child_slot_metadata(ply, child_slot, parent_key, parent_values)) {
        return;
    }
    apply_move_deltas(child, metadata, child_idx, parent_values, opposite(child_ks.side_to_move));
    slot_keys_[child_idx] = child_ks.position_key;
    slot_valid_[child_idx] = 1;
    slot_cursor_ = child_slot;
}

void NnueWorker::on_unmake_move(const int child_ply) {
    if (!supports_incremental()) [[unlikely]] {
        return;
    }
    const int parent = child_ply - 1;
    slot_cursor_ = (parent >= 0 &&
                    static_cast<std::size_t>(parent) < kIncrementalSlotCount &&
                    slot_valid_[static_cast<std::size_t>(parent)] != 0) ? parent : -1;
}

void NnueWorker::on_make_null_move(const GameState& child, const int ply,
                                   const std::uint64_t parent_key) {
    if (!supports_incremental()) {
        return;
    }
    on_make_null_move_with_key(child, ply, parent_key, child.position_key());
}

void NnueWorker::on_make_null_move_with_key(const GameState& /*child*/, const int ply,
                                            const std::uint64_t parent_key,
                                            const std::uint64_t child_key) {
    if (!supports_incremental()) {
        return;
    }
    if (!storage_ready_) [[unlikely]] {
        ensure_incremental_storage();
    }
    const int child_slot = ply + 1;
    if (ply < 0 || static_cast<std::size_t>(child_slot) >= kIncrementalSlotCount) {
        slot_cursor_ = -1;
        scratch_valid_ = false;
        ++incremental_fallback_count_;
        return;
    }
    const std::size_t child_idx = static_cast<std::size_t>(child_slot);
    if (!threat_features_) {
        const std::size_t from_slot = static_cast<std::size_t>(ply);
        if (!(!scratch_valid_ && slot_cursor_ == ply &&
              slot_valid_[from_slot] != 0 && slot_keys_[from_slot] == parent_key)) {
            if (!prepare_lazy_parent_slot_v4(ply, child_idx, parent_key)) {
                return;
            }
        }
        slot_buckets_[0][child_idx] = slot_buckets_[0][from_slot];
        slot_buckets_[1][child_idx] = slot_buckets_[1][from_slot];
        slot_computed_[0][child_idx] = 0;
        slot_computed_[1][child_idx] = 0;
        slot_pending_move_[child_idx].is_null = true;
        slot_pieces_[child_idx] = slot_pieces_[from_slot];
        slot_keys_[child_idx] = child_key;
        slot_valid_[child_idx] = 1;
        slot_cursor_ = child_slot;
        return;
    }
    if (!prepare_child_slot(ply, child_slot, parent_key)) {
        return;
    }
    slot_keys_[child_idx] = child_key;
    slot_valid_[child_idx] = 1;
    slot_cursor_ = child_slot;
}

void NnueWorker::on_unmake_null_move(const int child_ply) {
    on_unmake_move(child_ply);
}

void NnueWorker::prepare_new_search() noexcept {
    slot_valid_.fill(0);
    slot_computed_[0].fill(0);
    slot_computed_[1].fill(0);
    slot_cursor_ = -1;
    scratch_valid_ = false;
}

namespace {

class NnueEvaluatorWorker final : public EvaluatorWorker {
public:
    template <typename Factory>
    explicit NnueEvaluatorWorker(Factory&& factory)
        : worker_(std::forward<Factory>(factory)()) {}

    [[nodiscard]] int evaluate(const GameState& state, const Color perspective) override {
        return worker_.evaluate_score_only(state, perspective);
    }

    [[nodiscard]] int evaluate_with_key(const GameState& state, const Color perspective,
                                        const Color side_to_move,
                                        const std::uint64_t position_key) override {
        return worker_.evaluate_score_only(state, perspective, side_to_move, position_key);
    }

    void on_make_move(const GameState& state, const MoveMetadata& metadata, const int ply,
                      const std::uint64_t parent_key) override {
        worker_.on_make_move(state, metadata, ply, parent_key);
    }
    void on_make_move_with_key(const GameState& state, const MoveMetadata& metadata,
                               const int ply, const std::uint64_t parent_key,
                               const PositionKeyAndSide child_ks) override {
        worker_.on_make_move_with_key(state, metadata, ply, parent_key, child_ks);
    }
    void on_unmake_move(const int child_ply) override {
        worker_.on_unmake_move(child_ply);
    }
    void on_make_null_move(const GameState& state, const int ply,
                           const std::uint64_t parent_key) override {
        worker_.on_make_null_move(state, ply, parent_key);
    }
    void on_make_null_move_with_key(const GameState& state, const int ply,
                                    const std::uint64_t parent_key,
                                    const std::uint64_t child_key) override {
        worker_.on_make_null_move_with_key(state, ply, parent_key, child_key);
    }
    void on_unmake_null_move(const int child_ply) override {
        worker_.on_unmake_null_move(child_ply);
    }
    void prepare_new_search() noexcept override {
        worker_.prepare_new_search();
    }

private:
    NnueWorker worker_;
};

} // namespace

namespace {

// A network is only usable when its manifest and arrays still validate. Missing
// or rejected network files are a boot/option failure (make_evaluator leaves
// `evaluator` null), while the public evaluator seam guards invalid in-memory
// weights by returning 0 rather than fabricating bogus centipawn scores.
bool network_is_usable(const NnueNetwork& network) {
    return detail::nnue_network_is_usable(network);
}

bool compute_overflow_safe(const NnueNetwork& network) noexcept {
    for (const std::int32_t bias : network.hidden_bias) {
        if (bias < -1'000'000'000 || bias > 1'000'000'000) {
            return false;
        }
    }
    return true;
}

} // namespace

NnueEvaluator::NnueEvaluator(std::shared_ptr<const NnueNetwork> weights)
    : weights_(std::move(weights)),
      network_usable_(weights_ && network_is_usable(*weights_)),
      int16_accumulator_safe_(network_usable_
          ? (weights_->derived_safety_known ? weights_->int16_accumulator_safe
                                            : compute_int16_accumulator_safe(*weights_))
          : false),
      overflow_safe_(network_usable_
          ? (weights_->derived_safety_known ? weights_->overflow_safe
                                            : compute_overflow_safe(*weights_))
          : false) {}

int NnueEvaluator::evaluate(const GameState& state, const Color perspective) const {
    // The factory only constructs this evaluator for a loaded, usable network;
    // a missing network under default NNUE selection is a boot error, so this
    // is an unreachable defensive path and must not silently become a score.
    if (!network_usable_) {
        return 0;
    }
    // One-shot evaluation uses the stateless feature overload: the worker is a
    // temporary, so allocating and zeroing the per-ply incremental slots would
    // only add ~1 MB of pointless work to every one-shot evaluation.
    NnueWorker worker(weights_, true, true, int16_accumulator_safe_, true, overflow_safe_);
    return worker.evaluate(EvaluationFeatureExtractor::extract(state), perspective);
}

std::unique_ptr<EvaluatorWorker> NnueEvaluator::create_worker() const {
    if (!network_usable_) {
        return {};
    }
    return std::make_unique<NnueEvaluatorWorker>([this] { return make_worker(); });
}

NnueWorker NnueEvaluator::make_worker() const {
    return NnueWorker(weights_, network_usable_, true, int16_accumulator_safe_, true,
                      overflow_safe_);
}

} // namespace koi
