#pragma once

// NNUE v10 dispatch, v5 L1 activations, and fused incremental accumulator deltas.
// Included by koi/detail/nnue_kernels.hpp after ISA macro setup.

namespace koi::detail {

template <typename SumT, bool WriteAccumulator = true>
[[nodiscard]] int dispatch_finish_inference_v10_t(const NnueNetwork& network,
                                                  std::span<const SumT> own_sums,
                                                  std::span<const SumT> opp_sums,
                                                  const std::size_t bucket,
                                                  NnueAccumulator& accumulator,
                                                  const bool use_avx2,
                                                  const bool use_simd) noexcept {
#if KOI_NNUE_COMPILED_AVX2
    if (use_avx2) {
        return finish_inference_v10_avx2_t<SumT, WriteAccumulator>(
            network, own_sums, opp_sums, bucket, accumulator);
    }
#else
    (void)use_avx2;
#endif
#if KOI_NNUE_COMPILED_NEON
    if (use_simd) {
        return finish_inference_v10_neon_t<SumT, WriteAccumulator>(
            network, own_sums, opp_sums, bucket, accumulator);
    }
#else
    (void)use_simd;
#endif
    return finish_inference_v10_scalar_t<SumT, WriteAccumulator>(
        network, own_sums, opp_sums, bucket, accumulator);
}

[[nodiscard]] inline int infer_network_sparse_v10(const NnueNetwork& network,
                                                  std::span<const std::uint16_t> own_active,
                                                  std::span<const std::uint16_t> opp_active,
                                                  const std::size_t bucket,
                                                  NnueAccumulator& accumulator,
                                                  const bool use_avx2,
                                                  const bool use_simd = true) noexcept {
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    if (!arrays_match_manifest(network) || bucket >= network.manifest.layer_sizes[2]) {
        accumulator.values.clear();
        accumulator.bottleneck_values.clear();
        return 0;
    }
    accumulator.values.assign(hidden_units * 2U, 0);
    accumulator.bottleneck_values.clear();
    std::vector<std::int32_t> own_sums(hidden_units, 0);
    std::vector<std::int32_t> opp_sums(hidden_units, 0);
#if KOI_NNUE_COMPILED_AVX2
    if (use_avx2) {
        accumulate_hidden_sparse_avx2(network, own_active, own_sums);
        accumulate_hidden_sparse_avx2(network, opp_active, opp_sums);
    } else
#endif
#if KOI_NNUE_COMPILED_NEON
    if (use_simd) {
        accumulate_hidden_sparse_neon(network, own_active, own_sums);
        accumulate_hidden_sparse_neon(network, opp_active, opp_sums);
    } else
#endif
    {
        accumulate_hidden_sparse_scalar(network, own_active, own_sums);
        accumulate_hidden_sparse_scalar(network, opp_active, opp_sums);
    }
    const int nn_score = dispatch_finish_inference_v10_t<std::int32_t, true>(
        network, own_sums, opp_sums, bucket, accumulator, use_avx2, use_simd);
    if (!uses_halfka_hm_psqt(network.manifest)) {
        return nn_score;
    }
    std::array<std::int32_t, kKoiNnueOutputBucketCount> own_psqt{};
    std::array<std::int32_t, kKoiNnueOutputBucketCount> opp_psqt{};
    accumulate_psqt_sparse(network, own_active, own_psqt.data());
    accumulate_psqt_sparse(network, opp_active, opp_psqt.data());
    return apply_psqt_score(nn_score, own_psqt.data(), opp_psqt.data(), bucket);
}

// v5 inference: both perspective accumulators feed cross-perspective pair
// products p[j] = a_own[j] * a_opp[j], then one CReLU hidden layer and a
// linear head selected by the piece-count bucket.  The scalar path is the
// correctness boundary; the AVX2 helpers below must agree with it exactly.
constexpr void fill_v5_activations(std::span<const std::int32_t> hidden_sums,
                                   std::span<std::int16_t> values) noexcept {
    for (std::size_t hidden = 0; hidden < hidden_sums.size(); ++hidden) {
        values[hidden] = static_cast<std::int16_t>(std::clamp<std::int32_t>(
            hidden_sums[hidden], 0, kKoiNnueClippedReluMaximum));
    }
}

constexpr void compute_cross_pair_products(std::span<const std::int16_t> own,
                                           std::span<const std::int16_t> opp,
                                           std::span<std::int16_t> pairs) noexcept {
    for (std::size_t pair = 0; pair < pairs.size(); ++pair) {
        pairs[pair] = static_cast<std::int16_t>(own[pair] * opp[pair]);
    }
}

// v6 antisymmetric channel: both activations are clipped to [0, 127], so the
// difference fits int16 (-127..127) without saturation.
constexpr void compute_activation_diff(std::span<const std::int16_t> own,
                                       std::span<const std::int16_t> opp,
                                       std::span<std::int16_t> diff) noexcept {
    for (std::size_t index = 0; index < diff.size(); ++index) {
        diff[index] = static_cast<std::int16_t>(own[index] - opp[index]);
    }
}

static_assert([]() constexpr {
    constexpr std::array<std::int32_t, 4> own_raw{-50, 0, 64, 500};
    constexpr std::array<std::int32_t, 4> opp_raw{127, 200, 10, -5};
    std::array<std::int16_t, 4> own{};
    std::array<std::int16_t, 4> opp{};
    std::array<std::int16_t, 4> pairs{};
    std::array<std::int16_t, 4> diff{};
    fill_v5_activations(own_raw, own);
    fill_v5_activations(opp_raw, opp);
    compute_cross_pair_products(own, opp, pairs);
    compute_activation_diff(own, opp, diff);
    return own[0] == 0 && own[1] == 0 && own[2] == 64 && own[3] == kKoiNnueClippedReluMaximum &&
           opp[0] == kKoiNnueClippedReluMaximum && opp[1] == kKoiNnueClippedReluMaximum &&
           opp[2] == 10 && opp[3] == 0 &&
           pairs[0] == 0 && pairs[2] == 640 && pairs[3] == 0 &&
           diff[0] == -kKoiNnueClippedReluMaximum && diff[2] == 54 &&
           diff[3] == kKoiNnueClippedReluMaximum;
}(), "v5/v6 CReLU clamping, pair product, and activation diff invariants failed");

// v6 L1 stage.  The head consumes cross-perspective pair products and the
// activation difference through two int8 matrices; two container layouts share
// the same feature path:
//   * Legacy (l1_diff_shift == 0: v5 containers and pre-split v6 fixtures):
//     `(pair_sum + diff_sum + bias) >> l1_shift`, with the stored int32 bias
//     pre-shifted at the 127 * 2^l1_shift scale.
//   * Split (l1_diff_shift != 0, written by the separate-shift trainer):
//     `(pair_sum >> l1_shift) + (diff_sum >> l1_diff_shift) + bias`, with the
//     stored int32 bias at the plain 127 scale.
// Quantization correspondence for the split layout, with sp = l1_shift and
// sd = l1_diff_shift:
//   l1_weights_q      = round(w * 2^sp / 127)
//   l1_diff_weights_q = round(w * 2^sd)
//   l1_bias_q         = round(bias * 127)
// Both accumulators are int64 (`127 * 127` per pair term) and the arithmetic
// right shifts floor, matching the trainer's numpy int64 `>>`.
inline void l1_activations_scalar(const NnueNetwork& network,
                           std::span<const std::int16_t> pairs,
                           std::span<const std::int16_t> diff,
                           std::span<std::int32_t> activations) noexcept {
    const std::size_t pair_count = pairs.size();
    const bool use_diff = !diff.empty();
    const bool split = use_diff && network.l1_diff_shift > 0;
    for (std::size_t unit = 0; unit < activations.size(); ++unit) {
        const std::int8_t* weights = network.l1_weights.data() + unit * pair_count;
        const std::int8_t* diff_weights = use_diff ?
            network.l1_diff_weights.data() + unit * pair_count : nullptr;
        std::int64_t pair_sum = 0;
        std::int64_t diff_sum = 0;
        for (std::size_t pair = 0; pair < pair_count; ++pair) {
            pair_sum += static_cast<std::int64_t>(weights[pair]) * pairs[pair];
            if (use_diff) {
                diff_sum += static_cast<std::int64_t>(diff_weights[pair]) * diff[pair];
            }
        }
        std::int64_t sum;
        if (split) {
            sum = (pair_sum >> network.l1_shift) +
                (diff_sum >> network.l1_diff_shift) + network.l1_bias[unit];
        } else {
            sum = pair_sum;
            if (use_diff) {
                sum += diff_sum;
            }
            sum += network.l1_bias[unit];
            if (network.l1_shift > 0) {
                sum >>= network.l1_shift;
            }
        }
        activations[unit] = static_cast<std::int32_t>(std::clamp<std::int64_t>(
            sum, 0, kKoiNnueClippedReluMaximum));
    }
}

[[nodiscard]] inline int finish_inference_v5_scalar(const NnueNetwork& network,
                                             std::span<const std::int32_t> own_sums,
                                             std::span<const std::int32_t> opp_sums,
                                             const std::size_t bucket,
                                             NnueAccumulator& accumulator) noexcept {
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    const std::size_t pair_count = hidden_units;
    const std::size_t l1_units = network.manifest.layer_sizes[3];
    const bool use_diff = is_halfka_threat_v6(network.manifest) ||
        is_halfka_threat_v8(network.manifest);
    accumulator.values.resize(hidden_units);
    accumulator.bottleneck_values.resize(pair_count);
    std::array<std::int16_t, 1536> opp_stack{};
    std::vector<std::int16_t> opp_heap;
    std::span<std::int16_t> opp_values;
    if (hidden_units <= opp_stack.size()) {
        opp_values = std::span<std::int16_t>(opp_stack.data(), hidden_units);
    } else {
        opp_heap.resize(hidden_units);
        opp_values = opp_heap;
    }
    fill_v5_activations(own_sums, accumulator.values);
    fill_v5_activations(opp_sums, opp_values);
    compute_cross_pair_products(accumulator.values, opp_values,
                                accumulator.bottleneck_values);
    std::array<std::int16_t, 1536> diff_stack{};
    std::vector<std::int16_t> diff_heap;
    std::span<std::int16_t> diff_values;
    if (use_diff) {
        if (hidden_units <= diff_stack.size()) {
            diff_values = std::span<std::int16_t>(diff_stack.data(), hidden_units);
        } else {
            diff_heap.resize(hidden_units);
            diff_values = diff_heap;
        }
        compute_activation_diff(accumulator.values, opp_values, diff_values);
    }
    std::array<std::int32_t, kKoiNnueMaximumL1Units> l1_stack{};
    std::vector<std::int32_t> l1_heap;
    std::span<std::int32_t> l1;
    if (l1_units <= l1_stack.size()) {
        l1 = std::span<std::int32_t>(l1_stack.data(), l1_units);
    } else {
        l1_heap.resize(l1_units);
        l1 = l1_heap;
    }
    l1_activations_scalar(network, accumulator.bottleneck_values, diff_values, l1);
    std::int64_t output = network.bottleneck_bias[bucket];
    const std::int8_t* head = network.bottleneck_weights.data() + bucket * l1_units;
    for (std::size_t unit = 0; unit < l1_units; ++unit) {
        output += static_cast<std::int64_t>(head[unit]) * l1[unit];
    }
    if (network.output_shift > 0) {
        output >>= network.output_shift;
    }
    return clamp_score(output);
}

#if KOI_NNUE_COMPILED_AVX2
inline void compute_activation_diff_avx2(std::span<const std::int16_t> own,
                                  std::span<const std::int16_t> opp,
                                  std::span<std::int16_t> diff) noexcept {
    const std::size_t count = diff.size();
    std::size_t index = 0;
    for (; index + 16U <= count; index += 16U) {
        const __m256i own_values = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(own.data() + index));
        const __m256i opp_values = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(opp.data() + index));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(diff.data() + index),
                            _mm256_sub_epi16(own_values, opp_values));
    }
    for (; index < count; ++index) {
        diff[index] = static_cast<std::int16_t>(own[index] - opp[index]);
    }
}

inline void compute_cross_pair_products_avx2(std::span<const std::int16_t> own,
                                      std::span<const std::int16_t> opp,
                                      std::span<std::int16_t> pairs) noexcept {
    const std::size_t pair_count = pairs.size();
    std::size_t pair = 0;
    for (; pair + 16U <= pair_count; pair += 16U) {
        const __m256i own_values = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(own.data() + pair));
        const __m256i opp_values = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(opp.data() + pair));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(pairs.data() + pair),
                            _mm256_mullo_epi16(own_values, opp_values));
    }
    for (; pair < pair_count; ++pair) {
        pairs[pair] = static_cast<std::int16_t>(own[pair] * opp[pair]);
    }
}

inline void l1_activations_avx2(const NnueNetwork& network,
                         std::span<const std::int16_t> pairs,
                         std::span<const std::int16_t> diff,
                         std::span<std::int32_t> activations) noexcept {
    const std::size_t pair_count = pairs.size();
    const bool use_diff = !diff.empty();
    const bool split = use_diff && network.l1_diff_shift > 0;
    // The pair and diff channels keep separate int32 lane vectors so each lane
    // stays within the v5 worst case: (pair_count / 16 + 1) blocks of two
    // products bounded by 127 * (127 * 127).  The split head cannot merge the
    // channels before the per-channel shifts, and the legacy head merges them
    // only after the lanes are widened to int64 (exact addition).  Fall back to
    // the int64 scalar path when a channel's worst case cannot fit, so the
    // vector path is always equivalent to the scalar reference.
    const std::int64_t lane_worst_case =
        static_cast<std::int64_t>(pair_count / 16U + 1U) * 2 * 128 * (127 * 127);
    if (lane_worst_case > std::numeric_limits<std::int32_t>::max()) {
        l1_activations_scalar(network, pairs, diff, activations);
        return;
    }
    alignas(32) std::array<std::int32_t, 8> lanes{};
    for (std::size_t unit = 0; unit < activations.size(); ++unit) {
        const std::int8_t* weights = network.l1_weights.data() + unit * pair_count;
        const std::int8_t* diff_weights = use_diff ?
            network.l1_diff_weights.data() + unit * pair_count : nullptr;
        __m256i pair_accumulator = _mm256_setzero_si256();
        __m256i diff_accumulator = _mm256_setzero_si256();
        std::size_t pair = 0;
        for (; pair + 16U <= pair_count; pair += 16U) {
            const __m256i pair_values = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(pairs.data() + pair));
            const __m128i weight_bytes = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(weights + pair));
            const __m256i weight_values = _mm256_cvtepi8_epi16(weight_bytes);
            pair_accumulator = _mm256_add_epi32(
                pair_accumulator, _mm256_madd_epi16(pair_values, weight_values));
            if (use_diff) {
                const __m256i diff_values = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(diff.data() + pair));
                const __m128i diff_weight_bytes = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(diff_weights + pair));
                const __m256i diff_weight_values = _mm256_cvtepi8_epi16(diff_weight_bytes);
                diff_accumulator = _mm256_add_epi32(
                    diff_accumulator, _mm256_madd_epi16(diff_values, diff_weight_values));
            }
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes.data()), pair_accumulator);
        std::int64_t pair_sum = 0;
        for (const std::int32_t lane : lanes) {
            pair_sum += lane;
        }
        std::int64_t diff_sum = 0;
        if (use_diff) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(lanes.data()), diff_accumulator);
            for (const std::int32_t lane : lanes) {
                diff_sum += lane;
            }
        }
        for (; pair < pair_count; ++pair) {
            pair_sum += static_cast<std::int64_t>(weights[pair]) * pairs[pair];
            if (use_diff) {
                diff_sum += static_cast<std::int64_t>(diff_weights[pair]) * diff[pair];
            }
        }
        std::int64_t sum;
        if (split) {
            sum = (pair_sum >> network.l1_shift) +
                (diff_sum >> network.l1_diff_shift) + network.l1_bias[unit];
        } else {
            sum = pair_sum;
            if (use_diff) {
                sum += diff_sum;
            }
            sum += network.l1_bias[unit];
            if (network.l1_shift > 0) {
                sum >>= network.l1_shift;
            }
        }
        activations[unit] = static_cast<std::int32_t>(std::clamp<std::int64_t>(
            sum, 0, kKoiNnueClippedReluMaximum));
    }
}

[[nodiscard]] inline int finish_inference_v5_avx2(const NnueNetwork& network,
                                           std::span<const std::int32_t> own_sums,
                                           std::span<const std::int32_t> opp_sums,
                                           const std::size_t bucket,
                                           NnueAccumulator& accumulator) noexcept {
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    const std::size_t pair_count = hidden_units;
    const std::size_t l1_units = network.manifest.layer_sizes[3];
    const bool use_diff = is_halfka_threat_v6(network.manifest) ||
        is_halfka_threat_v8(network.manifest);
    accumulator.values.resize(hidden_units);
    accumulator.bottleneck_values.resize(pair_count);
    std::array<std::int16_t, 1536> opp_stack{};
    std::vector<std::int16_t> opp_heap;
    std::span<std::int16_t> opp_values;
    if (hidden_units <= opp_stack.size()) {
        opp_values = std::span<std::int16_t>(opp_stack.data(), hidden_units);
    } else {
        opp_heap.resize(hidden_units);
        opp_values = opp_heap;
    }
    fill_v4_activations_avx2(own_sums, accumulator.values);
    fill_v4_activations_avx2(opp_sums, opp_values);
    compute_cross_pair_products_avx2(accumulator.values, opp_values,
                                     accumulator.bottleneck_values);
    std::array<std::int16_t, 1536> diff_stack{};
    std::vector<std::int16_t> diff_heap;
    std::span<std::int16_t> diff_values;
    if (use_diff) {
        if (hidden_units <= diff_stack.size()) {
            diff_values = std::span<std::int16_t>(diff_stack.data(), hidden_units);
        } else {
            diff_heap.resize(hidden_units);
            diff_values = diff_heap;
        }
        compute_activation_diff_avx2(accumulator.values, opp_values, diff_values);
    }
    std::array<std::int32_t, kKoiNnueMaximumL1Units> l1_stack{};
    std::vector<std::int32_t> l1_heap;
    std::span<std::int32_t> l1;
    if (l1_units <= l1_stack.size()) {
        l1 = std::span<std::int32_t>(l1_stack.data(), l1_units);
    } else {
        l1_heap.resize(l1_units);
        l1 = l1_heap;
    }
    l1_activations_avx2(network, accumulator.bottleneck_values, diff_values, l1);
    std::int64_t output = network.bottleneck_bias[bucket];
    const std::int8_t* head = network.bottleneck_weights.data() + bucket * l1_units;
    for (std::size_t unit = 0; unit < l1_units; ++unit) {
        output += static_cast<std::int64_t>(head[unit]) * l1[unit];
    }
    if (network.output_shift > 0) {
        output >>= network.output_shift;
    }
    return clamp_score(output);
}
#endif

[[nodiscard]] inline int infer_network_sparse_v5(const NnueNetwork& network,
                                          std::span<const std::uint16_t> own_active,
                                          std::span<const std::uint16_t> opp_active,
                                          const std::size_t bucket,
                                          NnueAccumulator& accumulator,
                                          const bool use_avx2) noexcept {
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    if (!arrays_match_manifest(network) || bucket >= network.manifest.layer_sizes[2]) {
        accumulator.values.clear();
        accumulator.bottleneck_values.clear();
        return 0;
    }
    std::vector<std::int32_t> own_sums(hidden_units, 0);
    std::vector<std::int32_t> opp_sums(hidden_units, 0);
#if KOI_NNUE_COMPILED_AVX2
    if (use_avx2) {
        accumulate_hidden_sparse_avx2(network, own_active, own_sums);
        accumulate_hidden_sparse_avx2(network, opp_active, opp_sums);
        return finish_inference_v5_avx2(network, own_sums, opp_sums, bucket, accumulator);
    }
#else
    (void)use_avx2;
#endif
    accumulate_hidden_sparse_scalar(network, own_active, own_sums);
    accumulate_hidden_sparse_scalar(network, opp_active, opp_sums);
    return finish_inference_v5_scalar(network, own_sums, opp_sums, bucket, accumulator);
}

inline void apply_fused_sub1_add1_scalar(const std::int32_t* const parent,
                                         std::int32_t* const target,
                                         const std::int16_t* const w_sub0,
                                         const std::int16_t* const w_add0,
                                         const std::size_t count) noexcept {
    constexpr std::int32_t kSafeLimit =
        std::numeric_limits<std::int32_t>::max() - 131072;
    for (std::size_t hidden = 0; hidden < count; ++hidden) {
        const std::int32_t p = parent[hidden];
        const std::int32_t delta =
            static_cast<std::int32_t>(w_add0[hidden]) - static_cast<std::int32_t>(w_sub0[hidden]);
        if (p > -kSafeLimit && p < kSafeLimit) [[likely]] {
            target[hidden] = p + delta;
        } else {
            const std::int64_t v = static_cast<std::int64_t>(p) + delta;
            target[hidden] = static_cast<std::int32_t>(std::clamp<std::int64_t>(
                v, std::numeric_limits<std::int32_t>::min(),
                std::numeric_limits<std::int32_t>::max()));
        }
    }
}

inline void apply_fused_sub2_add1_scalar(const std::int32_t* const parent,
                                         std::int32_t* const target,
                                         const std::int16_t* const w_sub0,
                                         const std::int16_t* const w_sub1,
                                         const std::int16_t* const w_add0,
                                         const std::size_t count) noexcept {
    constexpr std::int32_t kSafeLimit =
        std::numeric_limits<std::int32_t>::max() - 131072;
    for (std::size_t hidden = 0; hidden < count; ++hidden) {
        const std::int32_t p = parent[hidden];
        const std::int32_t delta = static_cast<std::int32_t>(w_add0[hidden]) -
            static_cast<std::int32_t>(w_sub0[hidden]) - static_cast<std::int32_t>(w_sub1[hidden]);
        if (p > -kSafeLimit && p < kSafeLimit) [[likely]] {
            target[hidden] = p + delta;
        } else {
            const std::int64_t v = static_cast<std::int64_t>(p) + delta;
            target[hidden] = static_cast<std::int32_t>(std::clamp<std::int64_t>(
                v, std::numeric_limits<std::int32_t>::min(),
                std::numeric_limits<std::int32_t>::max()));
        }
    }
}

inline void apply_fused_sub2_add2_scalar(const std::int32_t* const parent,
                                         std::int32_t* const target,
                                         const std::int16_t* const w_sub0,
                                         const std::int16_t* const w_sub1,
                                         const std::int16_t* const w_add0,
                                         const std::int16_t* const w_add1,
                                         const std::size_t count) noexcept {
    constexpr std::int32_t kSafeLimit =
        std::numeric_limits<std::int32_t>::max() - 131072;
    for (std::size_t hidden = 0; hidden < count; ++hidden) {
        const std::int32_t p = parent[hidden];
        const std::int32_t delta =
            (static_cast<std::int32_t>(w_add0[hidden]) +
             static_cast<std::int32_t>(w_add1[hidden])) -
            (static_cast<std::int32_t>(w_sub0[hidden]) +
             static_cast<std::int32_t>(w_sub1[hidden]));
        if (p > -kSafeLimit && p < kSafeLimit) [[likely]] {
            target[hidden] = p + delta;
        } else {
            const std::int64_t v = static_cast<std::int64_t>(p) + delta;
            target[hidden] = static_cast<std::int32_t>(std::clamp<std::int64_t>(
                v, std::numeric_limits<std::int32_t>::min(),
                std::numeric_limits<std::int32_t>::max()));
        }
    }
}

#if KOI_NNUE_COMPILED_AVX2
// Applies one feature row to a perspective accumulator with 8 int32 lanes.
// The scalar path accumulates in int64 and clamps to int32; the vector path
// uses int32 lanes and redoes an 8-lane block scalar only when the addition
// would have overflowed (same-sign operands with a changed result sign).
inline void apply_delta_avx2(std::int32_t* values, const std::int16_t* weights,
                      const std::size_t count, const int sign) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    std::size_t index = 0;
    for (; index + 8U <= count; index += 8U) {
        const __m256i current =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(values + index));
        __m256i delta = _mm256_cvtepi16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(weights + index)));
        if (sign < 0) {
            delta = _mm256_sub_epi32(zero, delta);
        }
        const __m256i sum = _mm256_add_epi32(current, delta);
        const __m256i differing_operands =
            _mm256_cmpgt_epi32(zero, _mm256_xor_si256(current, delta));
        const __m256i differing_result =
            _mm256_cmpgt_epi32(zero, _mm256_xor_si256(current, sum));
        const __m256i overflow = _mm256_andnot_si256(differing_operands, differing_result);
        if (_mm256_movemask_epi8(overflow) != 0) {
            for (std::size_t lane = index; lane < index + 8U; ++lane) {
                const std::int64_t updated = static_cast<std::int64_t>(values[lane]) +
                    static_cast<std::int64_t>(sign) * static_cast<std::int64_t>(weights[lane]);
                values[lane] = static_cast<std::int32_t>(std::clamp<std::int64_t>(
                    updated, std::numeric_limits<std::int32_t>::min(),
                    std::numeric_limits<std::int32_t>::max()));
            }
            continue;
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(values + index), sum);
    }
    for (; index < count; ++index) {
        const std::int64_t updated = static_cast<std::int64_t>(values[index]) +
            static_cast<std::int64_t>(sign) * static_cast<std::int64_t>(weights[index]);
        values[index] = static_cast<std::int32_t>(std::clamp<std::int64_t>(
            updated, std::numeric_limits<std::int32_t>::min(),
            std::numeric_limits<std::int32_t>::max()));
    }
}

inline void apply_fused_sub1_add1_avx2(const std::int32_t* parent, std::int32_t* target,
                                const std::int16_t* w_sub0,
                                const std::int16_t* w_add0,
                                const std::size_t count) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    std::size_t index = 0;
    for (; index + 8U <= count; index += 8U) {
        const __m256i cur =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(parent + index));
        const __m256i s0 = _mm256_cvtepi16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_sub0 + index)));
        const __m256i a0 = _mm256_cvtepi16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_add0 + index)));
        const __m256i delta = _mm256_sub_epi32(a0, s0);
        const __m256i sum = _mm256_add_epi32(cur, delta);
        const __m256i differing_operands =
            _mm256_cmpgt_epi32(zero, _mm256_xor_si256(cur, delta));
        const __m256i differing_result =
            _mm256_cmpgt_epi32(zero, _mm256_xor_si256(cur, sum));
        const __m256i overflow = _mm256_andnot_si256(differing_operands, differing_result);
        if (_mm256_movemask_epi8(overflow) != 0) {
            for (std::size_t lane = index; lane < index + 8U; ++lane) {
                const std::int64_t v = static_cast<std::int64_t>(parent[lane]) +
                    (static_cast<std::int64_t>(w_add0[lane]) -
                     static_cast<std::int64_t>(w_sub0[lane]));
                target[lane] = static_cast<std::int32_t>(std::clamp<std::int64_t>(
                    v, std::numeric_limits<std::int32_t>::min(),
                    std::numeric_limits<std::int32_t>::max()));
            }
            continue;
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(target + index), sum);
    }
    if (index < count) {
        apply_fused_sub1_add1_scalar(parent + index, target + index, w_sub0 + index,
                                     w_add0 + index, count - index);
    }
}

inline void apply_fused_sub2_add1_avx2(const std::int32_t* parent, std::int32_t* target,
                                const std::int16_t* w_sub0,
                                const std::int16_t* w_sub1,
                                const std::int16_t* w_add0,
                                const std::size_t count) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    std::size_t index = 0;
    for (; index + 8U <= count; index += 8U) {
        const __m256i cur =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(parent + index));
        const __m256i s0 = _mm256_cvtepi16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_sub0 + index)));
        const __m256i s1 = _mm256_cvtepi16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_sub1 + index)));
        const __m256i a0 = _mm256_cvtepi16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_add0 + index)));
        const __m256i delta = _mm256_sub_epi32(_mm256_sub_epi32(a0, s0), s1);
        const __m256i sum = _mm256_add_epi32(cur, delta);
        const __m256i differing_operands =
            _mm256_cmpgt_epi32(zero, _mm256_xor_si256(cur, delta));
        const __m256i differing_result =
            _mm256_cmpgt_epi32(zero, _mm256_xor_si256(cur, sum));
        const __m256i overflow = _mm256_andnot_si256(differing_operands, differing_result);
        if (_mm256_movemask_epi8(overflow) != 0) {
            for (std::size_t lane = index; lane < index + 8U; ++lane) {
                const std::int64_t v = static_cast<std::int64_t>(parent[lane]) +
                    (static_cast<std::int64_t>(w_add0[lane]) -
                     static_cast<std::int64_t>(w_sub0[lane]) -
                     static_cast<std::int64_t>(w_sub1[lane]));
                target[lane] = static_cast<std::int32_t>(std::clamp<std::int64_t>(
                    v, std::numeric_limits<std::int32_t>::min(),
                    std::numeric_limits<std::int32_t>::max()));
            }
            continue;
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(target + index), sum);
    }
    if (index < count) {
        apply_fused_sub2_add1_scalar(parent + index, target + index, w_sub0 + index,
                                     w_sub1 + index, w_add0 + index, count - index);
    }
}

inline void apply_fused_sub2_add2_avx2(const std::int32_t* parent, std::int32_t* target,
                                const std::int16_t* w_sub0,
                                const std::int16_t* w_sub1,
                                const std::int16_t* w_add0,
                                const std::int16_t* w_add1,
                                const std::size_t count) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    std::size_t index = 0;
    for (; index + 8U <= count; index += 8U) {
        const __m256i cur =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(parent + index));
        const __m256i s0 = _mm256_cvtepi16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_sub0 + index)));
        const __m256i s1 = _mm256_cvtepi16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_sub1 + index)));
        const __m256i a0 = _mm256_cvtepi16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_add0 + index)));
        const __m256i a1 = _mm256_cvtepi16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_add1 + index)));
        const __m256i delta =
            _mm256_sub_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(s0, s1));
        const __m256i sum = _mm256_add_epi32(cur, delta);
        const __m256i differing_operands =
            _mm256_cmpgt_epi32(zero, _mm256_xor_si256(cur, delta));
        const __m256i differing_result =
            _mm256_cmpgt_epi32(zero, _mm256_xor_si256(cur, sum));
        const __m256i overflow = _mm256_andnot_si256(differing_operands, differing_result);
        if (_mm256_movemask_epi8(overflow) != 0) {
            for (std::size_t lane = index; lane < index + 8U; ++lane) {
                const std::int64_t v = static_cast<std::int64_t>(parent[lane]) +
                    ((static_cast<std::int64_t>(w_add0[lane]) +
                      static_cast<std::int64_t>(w_add1[lane])) -
                     (static_cast<std::int64_t>(w_sub0[lane]) +
                      static_cast<std::int64_t>(w_sub1[lane])));
                target[lane] = static_cast<std::int32_t>(std::clamp<std::int64_t>(
                    v, std::numeric_limits<std::int32_t>::min(),
                    std::numeric_limits<std::int32_t>::max()));
            }
            continue;
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(target + index), sum);
    }
    if (index < count) {
        apply_fused_sub2_add2_scalar(parent + index, target + index, w_sub0 + index,
                                     w_sub1 + index, w_add0 + index, w_add1 + index,
                                     count - index);
    }
}
#endif

#if KOI_NNUE_COMPILED_NEON
// Overflow-safe ARM64/ARMv7 NEON int32 delta kernels for the int32 fallback
// and v5/v6 threat accumulator paths. Callers guarantee `overflow_safe` holds.
inline void apply_delta_neon_safe(std::int32_t* const values,
                                  const std::int16_t* const weights,
                                  const std::size_t count,
                                  const int sign) noexcept {
    std::size_t i = 0;
    if (sign >= 0) {
        for (; i + 8U <= count; i += 8U) {
            const int16x8_t w = vld1q_s16(weights + i);
            const int32x4_t lo = vaddw_s16(vld1q_s32(values + i), vget_low_s16(w));
#if defined(__aarch64__)
            const int32x4_t hi = vaddw_high_s16(vld1q_s32(values + i + 4U), w);
#else
            const int32x4_t hi = vaddw_s16(vld1q_s32(values + i + 4U), vget_high_s16(w));
#endif
            vst1q_s32(values + i, lo);
            vst1q_s32(values + i + 4U, hi);
        }
        for (; i < count; ++i) {
            values[i] += weights[i];
        }
    } else {
        for (; i + 8U <= count; i += 8U) {
            const int16x8_t w = vld1q_s16(weights + i);
            const int32x4_t lo = vsubw_s16(vld1q_s32(values + i), vget_low_s16(w));
#if defined(__aarch64__)
            const int32x4_t hi = vsubw_high_s16(vld1q_s32(values + i + 4U), w);
#else
            const int32x4_t hi = vsubw_s16(vld1q_s32(values + i + 4U), vget_high_s16(w));
#endif
            vst1q_s32(values + i, lo);
            vst1q_s32(values + i + 4U, hi);
        }
        for (; i < count; ++i) {
            values[i] -= weights[i];
        }
    }
}

inline void apply_fused_sub1_add1_neon_safe(const std::int32_t* const parent,
                                            std::int32_t* const target,
                                            const std::int16_t* const w_sub0,
                                            const std::int16_t* const w_add0,
                                            const std::size_t count) noexcept {
    std::size_t i = 0;
    for (; i + 8U <= count; i += 8U) {
        const int16x8_t s0 = vld1q_s16(w_sub0 + i);
        const int16x8_t a0 = vld1q_s16(w_add0 + i);
        int32x4_t lo = vsubw_s16(vld1q_s32(parent + i), vget_low_s16(s0));
        lo = vaddw_s16(lo, vget_low_s16(a0));
#if defined(__aarch64__)
        int32x4_t hi = vsubw_high_s16(vld1q_s32(parent + i + 4U), s0);
        hi = vaddw_high_s16(hi, a0);
#else
        int32x4_t hi = vsubw_s16(vld1q_s32(parent + i + 4U), vget_high_s16(s0));
        hi = vaddw_s16(hi, vget_high_s16(a0));
#endif
        vst1q_s32(target + i, lo);
        vst1q_s32(target + i + 4U, hi);
    }
    for (; i < count; ++i) {
        target[i] = parent[i] - w_sub0[i] + w_add0[i];
    }
}

inline void apply_fused_sub2_add1_neon_safe(const std::int32_t* const parent,
                                            std::int32_t* const target,
                                            const std::int16_t* const w_sub0,
                                            const std::int16_t* const w_sub1,
                                            const std::int16_t* const w_add0,
                                            const std::size_t count) noexcept {
    std::size_t i = 0;
    for (; i + 8U <= count; i += 8U) {
        const int16x8_t s0 = vld1q_s16(w_sub0 + i);
        const int16x8_t s1 = vld1q_s16(w_sub1 + i);
        const int16x8_t a0 = vld1q_s16(w_add0 + i);
        int32x4_t lo = vsubw_s16(vld1q_s32(parent + i), vget_low_s16(s0));
        lo = vsubw_s16(lo, vget_low_s16(s1));
        lo = vaddw_s16(lo, vget_low_s16(a0));
#if defined(__aarch64__)
        int32x4_t hi = vsubw_high_s16(vld1q_s32(parent + i + 4U), s0);
        hi = vsubw_high_s16(hi, s1);
        hi = vaddw_high_s16(hi, a0);
#else
        int32x4_t hi = vsubw_s16(vld1q_s32(parent + i + 4U), vget_high_s16(s0));
        hi = vsubw_s16(hi, vget_high_s16(s1));
        hi = vaddw_s16(hi, vget_high_s16(a0));
#endif
        vst1q_s32(target + i, lo);
        vst1q_s32(target + i + 4U, hi);
    }
    for (; i < count; ++i) {
        target[i] = parent[i] - w_sub0[i] - w_sub1[i] + w_add0[i];
    }
}

inline void apply_fused_sub2_add2_neon_safe(const std::int32_t* const parent,
                                            std::int32_t* const target,
                                            const std::int16_t* const w_sub0,
                                            const std::int16_t* const w_sub1,
                                            const std::int16_t* const w_add0,
                                            const std::int16_t* const w_add1,
                                            const std::size_t count) noexcept {
    std::size_t i = 0;
    for (; i + 8U <= count; i += 8U) {
        const int16x8_t s0 = vld1q_s16(w_sub0 + i);
        const int16x8_t s1 = vld1q_s16(w_sub1 + i);
        const int16x8_t a0 = vld1q_s16(w_add0 + i);
        const int16x8_t a1 = vld1q_s16(w_add1 + i);
        int32x4_t lo = vsubw_s16(vld1q_s32(parent + i), vget_low_s16(s0));
        lo = vsubw_s16(lo, vget_low_s16(s1));
        lo = vaddw_s16(lo, vget_low_s16(a0));
        lo = vaddw_s16(lo, vget_low_s16(a1));
#if defined(__aarch64__)
        int32x4_t hi = vsubw_high_s16(vld1q_s32(parent + i + 4U), s0);
        hi = vsubw_high_s16(hi, s1);
        hi = vaddw_high_s16(hi, a0);
        hi = vaddw_high_s16(hi, a1);
#else
        int32x4_t hi = vsubw_s16(vld1q_s32(parent + i + 4U), vget_high_s16(s0));
        hi = vsubw_s16(hi, vget_high_s16(s1));
        hi = vaddw_s16(hi, vget_high_s16(a0));
        hi = vaddw_s16(hi, vget_high_s16(a1));
#endif
        vst1q_s32(target + i, lo);
        vst1q_s32(target + i + 4U, hi);
    }
    for (; i < count; ++i) {
        target[i] = parent[i] - w_sub0[i] + w_add0[i] - w_sub1[i] + w_add1[i];
    }
}
#endif

} // namespace koi::detail
