#pragma once

// NNUE v4, v6, and v9 activation and fused-perspective kernels (scalar, NEON, AVX2).
// Included by koi/detail/nnue_kernels.hpp after ISA macro setup.

namespace koi::detail {

#if KOI_NNUE_COMPILED_AVX2
template <typename SumT>
void fill_v4_activations_avx2_t(std::span<const SumT> hidden_sums,
                                std::span<std::int16_t> values) noexcept {
    std::size_t hidden = 0;
    const __m256i zero = _mm256_setzero_si256();
    if constexpr (std::is_same_v<SumT, std::int16_t>) {
        const __m256i maximum =
            _mm256_set1_epi16(static_cast<std::int16_t>(kKoiNnueClippedReluMaximum));
        for (; hidden + 16U <= hidden_sums.size(); hidden += 16U) {
            __m256i v = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(hidden_sums.data() + hidden));
            v = _mm256_min_epi16(_mm256_max_epi16(v, zero), maximum);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(values.data() + hidden), v);
        }
    } else {
        const __m256i maximum = _mm256_set1_epi32(kKoiNnueClippedReluMaximum);
        for (; hidden + 16U <= hidden_sums.size(); hidden += 16U) {
            __m256i low = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(hidden_sums.data() + hidden));
            __m256i high = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(hidden_sums.data() + hidden + 8U));
            low = _mm256_min_epi32(_mm256_max_epi32(low, zero), maximum);
            high = _mm256_min_epi32(_mm256_max_epi32(high, zero), maximum);
            __m256i packed = _mm256_packs_epi32(low, high);
            packed = _mm256_permute4x64_epi64(packed, _MM_SHUFFLE(3, 1, 2, 0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(values.data() + hidden), packed);
        }
    }
    for (; hidden < hidden_sums.size(); ++hidden) {
        values[hidden] = static_cast<std::int16_t>(std::clamp<std::int32_t>(
            hidden_sums[hidden], 0, kKoiNnueClippedReluMaximum));
    }
}

inline void fill_v4_activations_avx2(std::span<const std::int32_t> hidden_sums,
                              std::span<std::int16_t> values) noexcept {
    fill_v4_activations_avx2_t<std::int32_t>(hidden_sums, values);
}
#endif

#if KOI_NNUE_COMPILED_NEON
inline void fill_v4_activations_neon(std::span<const std::int32_t> hidden_sums,
                              std::span<std::int16_t> values) noexcept {
    std::size_t hidden = 0;
    const int32x4_t zero = vdupq_n_s32(0);
    const int32x4_t maximum = vdupq_n_s32(kKoiNnueClippedReluMaximum);
    for (; hidden + 8U <= hidden_sums.size(); hidden += 8U) {
        int32x4_t low = vld1q_s32(hidden_sums.data() + hidden);
        int32x4_t high = vld1q_s32(hidden_sums.data() + hidden + 4U);
        low = vminq_s32(vmaxq_s32(low, zero), maximum);
        high = vminq_s32(vmaxq_s32(high, zero), maximum);
        const int16x8_t packed = vcombine_s16(vqmovn_s32(low), vqmovn_s32(high));
        vst1q_s16(values.data() + hidden, packed);
    }
    for (; hidden < hidden_sums.size(); ++hidden) {
        values[hidden] = static_cast<std::int16_t>(std::clamp<std::int32_t>(
            hidden_sums[hidden], 0, kKoiNnueClippedReluMaximum));
    }
}

inline void fill_v4_activations_neon_16(std::span<const std::int16_t> hidden_sums,
                                 std::span<std::int16_t> values) noexcept {
    std::size_t hidden = 0;
    const int16x8_t zero = vdupq_n_s16(0);
    const int16x8_t maximum =
        vdupq_n_s16(static_cast<std::int16_t>(kKoiNnueClippedReluMaximum));
    for (; hidden + 8U <= hidden_sums.size(); hidden += 8U) {
        vst1q_s16(values.data() + hidden,
                  vminq_s16(vmaxq_s16(vld1q_s16(hidden_sums.data() + hidden), zero),
                            maximum));
    }
    for (; hidden < hidden_sums.size(); ++hidden) {
        values[hidden] = static_cast<std::int16_t>(std::clamp<std::int32_t>(
            hidden_sums[hidden], 0, kKoiNnueClippedReluMaximum));
    }
}
#endif

template <typename SumT>
void fill_v4_activations_span_t(std::span<const SumT> hidden_sums,
                                std::span<std::int16_t> values) noexcept {
#if KOI_NNUE_COMPILED_NEON
    if constexpr (std::is_same_v<SumT, std::int16_t>) {
        fill_v4_activations_neon_16(hidden_sums, values);
    } else {
        fill_v4_activations_neon(hidden_sums, values);
    }
    return;
#endif
#if KOI_NNUE_COMPILED_AVX2
    if (avx2_available()) {
        fill_v4_activations_avx2_t<SumT>(hidden_sums, values);
        return;
    }
#endif
    for (std::size_t hidden = 0; hidden < hidden_sums.size(); ++hidden) {
        values[hidden] = static_cast<std::int16_t>(std::clamp<std::int32_t>(
            hidden_sums[hidden], 0, kKoiNnueClippedReluMaximum));
    }
}

template <typename SumT>
void fill_v4_activations_t(std::span<const SumT> hidden_sums,
                           NnueAccumulator& accumulator) noexcept {
    fill_v4_activations_span_t<SumT>(hidden_sums, accumulator.values);
}

template <typename SumT, bool WriteAccumulator = true>
[[nodiscard]] int finish_inference_v4_scalar_t(const NnueNetwork& network,
                                               std::span<const SumT> hidden_sums,
                                               const std::size_t bucket,
                                               NnueAccumulator& accumulator) noexcept {
    const std::size_t pair_count = network.manifest.layer_sizes[1] / 2U;
    if constexpr (WriteAccumulator) {
        fill_v4_activations_t<SumT>(hidden_sums, accumulator);
    }
    const auto* weights = network.bottleneck_weights.data() + bucket * pair_count;
    std::int64_t output = network.bottleneck_bias[bucket];
    for (std::size_t pair = 0; pair < pair_count; ++pair) {
        std::int16_t pair_product = 0;
        if constexpr (WriteAccumulator) {
            pair_product = static_cast<std::int16_t>(
                accumulator.values[pair] * accumulator.values[pair + pair_count]);
            accumulator.bottleneck_values[pair] = pair_product;
        } else {
            const std::int16_t a0 = static_cast<std::int16_t>(std::clamp<std::int32_t>(
                hidden_sums[pair], 0, kKoiNnueClippedReluMaximum));
            const std::int16_t a1 = static_cast<std::int16_t>(std::clamp<std::int32_t>(
                hidden_sums[pair + pair_count], 0, kKoiNnueClippedReluMaximum));
            pair_product = static_cast<std::int16_t>(a0 * a1);
        }
        output += static_cast<std::int64_t>(weights[pair]) * pair_product;
    }
    if (network.output_shift > 0) {
        output >>= network.output_shift;
    }
    return clamp_score(output);
}

[[nodiscard]] inline int finish_inference_v4_scalar(const NnueNetwork& network,
                                             std::span<const std::int32_t> hidden_sums,
                                             const std::size_t bucket,
                                             NnueAccumulator& accumulator) noexcept {
    return finish_inference_v4_scalar_t<std::int32_t>(
        network, hidden_sums, bucket, accumulator);
}

template <typename SumT, bool WriteAccumulator = true>
[[nodiscard]] int finish_inference_v4_dual_scalar_t(const NnueNetwork& network,
                                                    std::span<const SumT> own_sums,
                                                    std::span<const SumT> opp_sums,
                                                    const std::size_t bucket,
                                                    NnueAccumulator& accumulator) noexcept {
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    const std::size_t pair_count = hidden_units / 2U;
    std::span<std::int16_t> own_act;
    std::span<std::int16_t> opp_act;
    if constexpr (WriteAccumulator) {
        own_act = std::span<std::int16_t>(accumulator.values.data(), hidden_units);
        opp_act = std::span<std::int16_t>(accumulator.values.data() + hidden_units, hidden_units);
        fill_v4_activations_span_t<SumT>(own_sums, own_act);
        fill_v4_activations_span_t<SumT>(opp_sums, opp_act);
    }
    const auto* weights = network.bottleneck_weights.data() + bucket * hidden_units;
    std::int64_t output = network.bottleneck_bias[bucket];
    for (std::size_t pair = 0; pair < pair_count; ++pair) {
        std::int16_t own_product = 0;
        std::int16_t opp_product = 0;
        if constexpr (WriteAccumulator) {
            own_product = static_cast<std::int16_t>(own_act[pair] * own_act[pair + pair_count]);
            opp_product = static_cast<std::int16_t>(opp_act[pair] * opp_act[pair + pair_count]);
            accumulator.bottleneck_values[pair] = own_product;
            accumulator.bottleneck_values[pair + pair_count] = opp_product;
        } else {
            const std::int16_t oa0 = static_cast<std::int16_t>(std::clamp<std::int32_t>(
                own_sums[pair], 0, kKoiNnueClippedReluMaximum));
            const std::int16_t oa1 = static_cast<std::int16_t>(std::clamp<std::int32_t>(
                own_sums[pair + pair_count], 0, kKoiNnueClippedReluMaximum));
            const std::int16_t pa0 = static_cast<std::int16_t>(std::clamp<std::int32_t>(
                opp_sums[pair], 0, kKoiNnueClippedReluMaximum));
            const std::int16_t pa1 = static_cast<std::int16_t>(std::clamp<std::int32_t>(
                opp_sums[pair + pair_count], 0, kKoiNnueClippedReluMaximum));
            own_product = static_cast<std::int16_t>(oa0 * oa1);
            opp_product = static_cast<std::int16_t>(pa0 * pa1);
        }
        output += static_cast<std::int64_t>(weights[pair]) * own_product;
        output += static_cast<std::int64_t>(weights[pair + pair_count]) * opp_product;
    }
    if (network.output_shift > 0) {
        output >>= network.output_shift;
    }
    return clamp_score(output);
}

[[nodiscard]] inline int finish_inference_v4_dual_scalar(const NnueNetwork& network,
                                                  std::span<const std::int32_t> own_sums,
                                                  std::span<const std::int32_t> opp_sums,
                                                  const std::size_t bucket,
                                                  NnueAccumulator& accumulator) noexcept {
    return finish_inference_v4_dual_scalar_t<std::int32_t>(
        network, own_sums, opp_sums, bucket, accumulator);
}

#if KOI_NNUE_COMPILED_NEON
#if defined(__clang__) || defined(__GNUC__)
#define KOI_NNUE_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define KOI_NNUE_ALWAYS_INLINE inline
#endif

template <typename SumT, bool WriteAccumulator = true>
KOI_NNUE_ALWAYS_INLINE void accumulate_v4_perspective_fused_neon_t(
    std::span<const SumT> sums,
    const std::int8_t* weights,
    const std::size_t pair_count,
    std::span<std::int16_t> activations,
    std::span<std::int16_t> pairs,
    int32x4_t& acc_low,
    int32x4_t& acc_high,
    std::int64_t& acc_tail) noexcept {
    std::size_t pair = 0;
    if constexpr (std::is_same_v<SumT, std::int16_t>) {
        const int16x8_t zero = vdupq_n_s16(0);
        const int16x8_t maximum =
            vdupq_n_s16(static_cast<std::int16_t>(kKoiNnueClippedReluMaximum));
        if constexpr (!WriteAccumulator) {
            int32x4_t acc2 = vdupq_n_s32(0);
            int32x4_t acc3 = vdupq_n_s32(0);
            for (; pair + 16U <= pair_count; pair += 16U) {
                const int16x8_t act0_lo =
                    vminq_s16(vmaxq_s16(vld1q_s16(sums.data() + pair), zero), maximum);
                const int16x8_t act0_hi =
                    vminq_s16(vmaxq_s16(vld1q_s16(sums.data() + pair + 8U), zero), maximum);
                const int16x8_t act1_lo =
                    vminq_s16(vmaxq_s16(vld1q_s16(sums.data() + pair + pair_count), zero), maximum);
                const int16x8_t act1_hi =
                    vminq_s16(vmaxq_s16(vld1q_s16(sums.data() + pair + pair_count + 8U), zero), maximum);
                const int16x8_t prod_lo = vmulq_s16(act0_lo, act1_lo);
                const int16x8_t prod_hi = vmulq_s16(act0_hi, act1_hi);
                const int8x16_t weight_bytes = vld1q_s8(weights + pair);
                const int16x8_t w_lo = vmovl_s8(vget_low_s8(weight_bytes));
#if defined(__aarch64__)
                const int16x8_t w_hi = vmovl_high_s8(weight_bytes);
                acc_low = vmlal_s16(acc_low, vget_low_s16(prod_lo), vget_low_s16(w_lo));
                acc_high = vmlal_high_s16(acc_high, prod_lo, w_lo);
                acc2 = vmlal_s16(acc2, vget_low_s16(prod_hi), vget_low_s16(w_hi));
                acc3 = vmlal_high_s16(acc3, prod_hi, w_hi);
#else
                const int16x8_t w_hi = vmovl_s8(vget_high_s8(weight_bytes));
                acc_low = vmlal_s16(acc_low, vget_low_s16(prod_lo), vget_low_s16(w_lo));
                acc_high = vmlal_s16(acc_high, vget_high_s16(prod_lo), vget_high_s16(w_lo));
                acc2 = vmlal_s16(acc2, vget_low_s16(prod_hi), vget_low_s16(w_hi));
                acc3 = vmlal_s16(acc3, vget_high_s16(prod_hi), vget_high_s16(w_hi));
#endif
            }
            acc_low = vaddq_s32(acc_low, acc2);
            acc_high = vaddq_s32(acc_high, acc3);
        }
        for (; pair + 8U <= pair_count; pair += 8U) {
            const int16x8_t act0 =
                vminq_s16(vmaxq_s16(vld1q_s16(sums.data() + pair), zero), maximum);
            const int16x8_t act1 =
                vminq_s16(vmaxq_s16(vld1q_s16(sums.data() + pair + pair_count), zero), maximum);
            if constexpr (WriteAccumulator) {
                vst1q_s16(activations.data() + pair, act0);
                vst1q_s16(activations.data() + pair + pair_count, act1);
            }
            const int16x8_t prod = vmulq_s16(act0, act1);
            if constexpr (WriteAccumulator) {
                vst1q_s16(pairs.data() + pair, prod);
            }
            const int16x8_t weight_values = vmovl_s8(vld1_s8(weights + pair));
            acc_low = vmlal_s16(acc_low, vget_low_s16(prod), vget_low_s16(weight_values));
            acc_high = vmlal_s16(acc_high, vget_high_s16(prod), vget_high_s16(weight_values));
        }
    } else {
        const int32x4_t zero = vdupq_n_s32(0);
        const int32x4_t maximum = vdupq_n_s32(kKoiNnueClippedReluMaximum);
        for (; pair + 8U <= pair_count; pair += 8U) {
            int32x4_t low0 = vld1q_s32(sums.data() + pair);
            int32x4_t high0 = vld1q_s32(sums.data() + pair + 4U);
            int32x4_t low1 = vld1q_s32(sums.data() + pair + pair_count);
            int32x4_t high1 = vld1q_s32(sums.data() + pair + pair_count + 4U);
            low0 = vminq_s32(vmaxq_s32(low0, zero), maximum);
            high0 = vminq_s32(vmaxq_s32(high0, zero), maximum);
            low1 = vminq_s32(vmaxq_s32(low1, zero), maximum);
            high1 = vminq_s32(vmaxq_s32(high1, zero), maximum);
            const int16x8_t act0 = vcombine_s16(vqmovn_s32(low0), vqmovn_s32(high0));
            const int16x8_t act1 = vcombine_s16(vqmovn_s32(low1), vqmovn_s32(high1));
            if constexpr (WriteAccumulator) {
                vst1q_s16(activations.data() + pair, act0);
                vst1q_s16(activations.data() + pair + pair_count, act1);
            }
            const int16x8_t prod = vmulq_s16(act0, act1);
            if constexpr (WriteAccumulator) {
                vst1q_s16(pairs.data() + pair, prod);
            }
            const int16x8_t weight_values = vmovl_s8(vld1_s8(weights + pair));
            acc_low = vmlal_s16(acc_low, vget_low_s16(prod), vget_low_s16(weight_values));
            acc_high = vmlal_s16(acc_high, vget_high_s16(prod), vget_high_s16(weight_values));
        }
    }
    for (; pair < pair_count; ++pair) {
        const std::int16_t a0 = static_cast<std::int16_t>(std::clamp<std::int32_t>(
            sums[pair], 0, kKoiNnueClippedReluMaximum));
        const std::int16_t a1 = static_cast<std::int16_t>(std::clamp<std::int32_t>(
            sums[pair + pair_count], 0, kKoiNnueClippedReluMaximum));
        if constexpr (WriteAccumulator) {
            activations[pair] = a0;
            activations[pair + pair_count] = a1;
        }
        const std::int16_t product = static_cast<std::int16_t>(a0 * a1);
        if constexpr (WriteAccumulator) {
            pairs[pair] = product;
        }
        acc_tail += static_cast<std::int64_t>(weights[pair]) * product;
    }
}

template <typename SumT, bool WriteAccumulator = true>
[[nodiscard]] int finish_inference_v4_neon_t(const NnueNetwork& network,
                                             std::span<const SumT> hidden_sums,
                                             const std::size_t bucket,
                                             NnueAccumulator& accumulator) noexcept {
    const std::size_t pair_count = network.manifest.layer_sizes[1] / 2U;
    constexpr std::int64_t kMaximumPairProduct = 127 * 127;
    if ((hidden_sums.size() & 1U) != 0 ||
        static_cast<std::int64_t>(pair_count) * 127 * kMaximumPairProduct >
            std::numeric_limits<std::int32_t>::max()) {
        return finish_inference_v4_scalar_t<SumT, WriteAccumulator>(
            network, hidden_sums, bucket, accumulator);
    }
    const auto* weights = network.bottleneck_weights.data() + bucket * pair_count;
    int32x4_t acc_low = vdupq_n_s32(0);
    int32x4_t acc_high = vdupq_n_s32(0);
    std::int64_t acc_tail = 0;
    accumulate_v4_perspective_fused_neon_t<SumT, WriteAccumulator>(
        hidden_sums, weights, pair_count, accumulator.values,
        accumulator.bottleneck_values, acc_low, acc_high, acc_tail);
    std::int64_t output = network.bottleneck_bias[bucket] +
        static_cast<std::int64_t>(vaddvq_s32(vaddq_s32(acc_low, acc_high))) +
        acc_tail;
    if (network.output_shift > 0) {
        output >>= network.output_shift;
    }
    return clamp_score(output);
}

[[nodiscard]] inline int finish_inference_v4_neon(const NnueNetwork& network,
                                           std::span<const std::int32_t> hidden_sums,
                                           const std::size_t bucket,
                                           NnueAccumulator& accumulator) noexcept {
    return finish_inference_v4_neon_t<std::int32_t>(
        network, hidden_sums, bucket, accumulator);
}

template <typename SumT, bool WriteAccumulator = true>
[[nodiscard]] int finish_inference_v4_dual_neon_t(const NnueNetwork& network,
                                                  std::span<const SumT> own_sums,
                                                  std::span<const SumT> opp_sums,
                                                  const std::size_t bucket,
                                                  NnueAccumulator& accumulator) noexcept {
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    const std::size_t pair_count = hidden_units / 2U;
    const std::size_t total_pairs = hidden_units;
    constexpr std::int64_t kMaximumPairProduct = 127 * 127;
    if ((hidden_units & 1U) != 0 ||
        static_cast<std::int64_t>(total_pairs) * 127 * kMaximumPairProduct >
            std::numeric_limits<std::int32_t>::max()) {
        return finish_inference_v4_dual_scalar_t<SumT, WriteAccumulator>(
            network, own_sums, opp_sums, bucket, accumulator);
    }
    const auto* weights = network.bottleneck_weights.data() + bucket * total_pairs;
    std::span<std::int16_t> own_act;
    std::span<std::int16_t> opp_act;
    std::span<std::int16_t> own_pairs;
    std::span<std::int16_t> opp_pairs;
    if constexpr (WriteAccumulator) {
        own_act = std::span<std::int16_t>(accumulator.values.data(), hidden_units);
        opp_act = std::span<std::int16_t>(accumulator.values.data() + hidden_units, hidden_units);
        own_pairs = std::span<std::int16_t>(accumulator.bottleneck_values.data(), pair_count);
        opp_pairs = std::span<std::int16_t>(
            accumulator.bottleneck_values.data() + pair_count, pair_count);
    }
    int32x4_t acc_low = vdupq_n_s32(0);
    int32x4_t acc_high = vdupq_n_s32(0);
    std::int64_t acc_tail = 0;
    accumulate_v4_perspective_fused_neon_t<SumT, WriteAccumulator>(
        own_sums, weights, pair_count, own_act, own_pairs, acc_low, acc_high, acc_tail);
    accumulate_v4_perspective_fused_neon_t<SumT, WriteAccumulator>(
        opp_sums, weights + pair_count, pair_count, opp_act, opp_pairs, acc_low, acc_high, acc_tail);
    std::int64_t output = network.bottleneck_bias[bucket] +
        static_cast<std::int64_t>(vaddvq_s32(vaddq_s32(acc_low, acc_high))) +
        acc_tail;
    if (network.output_shift > 0) {
        output >>= network.output_shift;
    }
    return clamp_score(output);
}

[[nodiscard]] inline int finish_inference_v4_dual_neon(const NnueNetwork& network,
                                                std::span<const std::int32_t> own_sums,
                                                std::span<const std::int32_t> opp_sums,
                                                const std::size_t bucket,
                                                NnueAccumulator& accumulator) noexcept {
    return finish_inference_v4_dual_neon_t<std::int32_t>(
        network, own_sums, opp_sums, bucket, accumulator);
}
#undef KOI_NNUE_ALWAYS_INLINE
#endif

#if KOI_NNUE_COMPILED_AVX2
template <typename SumT, bool WriteAccumulator = true>
inline void accumulate_v4_perspective_fused_avx2_t(
    std::span<const SumT> sums,
    const std::int8_t* weights,
    const std::size_t pair_count,
    std::span<std::int16_t> activations,
    std::span<std::int16_t> pairs,
    __m256i& acc0,
    __m256i& acc1,
    std::int64_t& acc_tail) noexcept {
    std::size_t pair = 0;
    const __m256i zero = _mm256_setzero_si256();
    if constexpr (std::is_same_v<SumT, std::int16_t>) {
        const __m256i maximum =
            _mm256_set1_epi16(static_cast<std::int16_t>(kKoiNnueClippedReluMaximum));
        for (; pair + 32U <= pair_count; pair += 32U) {
            const __m256i act0_lo = _mm256_min_epi16(_mm256_max_epi16(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sums.data() + pair)),
                zero), maximum);
            const __m256i act0_hi = _mm256_min_epi16(_mm256_max_epi16(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sums.data() + pair + 16U)),
                zero), maximum);
            const __m256i act1_lo = _mm256_min_epi16(_mm256_max_epi16(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                    sums.data() + pair + pair_count)),
                zero), maximum);
            const __m256i act1_hi = _mm256_min_epi16(_mm256_max_epi16(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                    sums.data() + pair + pair_count + 16U)),
                zero), maximum);
            if constexpr (WriteAccumulator) {
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(activations.data() + pair), act0_lo);
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(activations.data() + pair + 16U), act0_hi);
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(activations.data() + pair + pair_count), act1_lo);
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(activations.data() + pair + pair_count + 16U),
                    act1_hi);
            }
            const __m256i prod_lo = _mm256_mullo_epi16(act0_lo, act1_lo);
            const __m256i prod_hi = _mm256_mullo_epi16(act0_hi, act1_hi);
            if constexpr (WriteAccumulator) {
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(pairs.data() + pair), prod_lo);
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(pairs.data() + pair + 16U), prod_hi);
            }
            const __m256i w_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                reinterpret_cast<const __m128i*>(weights + pair)));
            const __m256i w_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                reinterpret_cast<const __m128i*>(weights + pair + 16U)));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(prod_lo, w_lo));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(prod_hi, w_hi));
        }
        for (; pair + 16U <= pair_count; pair += 16U) {
            const __m256i act0 = _mm256_min_epi16(_mm256_max_epi16(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sums.data() + pair)),
                zero), maximum);
            const __m256i act1 = _mm256_min_epi16(_mm256_max_epi16(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                    sums.data() + pair + pair_count)),
                zero), maximum);
            if constexpr (WriteAccumulator) {
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(activations.data() + pair), act0);
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(activations.data() + pair + pair_count), act1);
            }
            const __m256i prod = _mm256_mullo_epi16(act0, act1);
            if constexpr (WriteAccumulator) {
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(pairs.data() + pair), prod);
            }
            const __m256i w = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                reinterpret_cast<const __m128i*>(weights + pair)));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(prod, w));
        }
    } else {
        const __m256i maximum = _mm256_set1_epi32(kKoiNnueClippedReluMaximum);
        for (; pair + 16U <= pair_count; pair += 16U) {
            __m256i lo0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(sums.data() + pair));
            __m256i hi0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(sums.data() + pair + 8U));
            lo0 = _mm256_min_epi32(_mm256_max_epi32(lo0, zero), maximum);
            hi0 = _mm256_min_epi32(_mm256_max_epi32(hi0, zero), maximum);
            __m256i act0 = _mm256_permute4x64_epi64(
                _mm256_packs_epi32(lo0, hi0), _MM_SHUFFLE(3, 1, 2, 0));

            __m256i lo1 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(sums.data() + pair + pair_count));
            __m256i hi1 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(sums.data() + pair + pair_count + 8U));
            lo1 = _mm256_min_epi32(_mm256_max_epi32(lo1, zero), maximum);
            hi1 = _mm256_min_epi32(_mm256_max_epi32(hi1, zero), maximum);
            __m256i act1 = _mm256_permute4x64_epi64(
                _mm256_packs_epi32(lo1, hi1), _MM_SHUFFLE(3, 1, 2, 0));

            if constexpr (WriteAccumulator) {
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(activations.data() + pair), act0);
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(activations.data() + pair + pair_count), act1);
            }
            const __m256i prod = _mm256_mullo_epi16(act0, act1);
            if constexpr (WriteAccumulator) {
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(pairs.data() + pair), prod);
            }
            const __m256i w = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                reinterpret_cast<const __m128i*>(weights + pair)));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(prod, w));
        }
    }
    for (; pair < pair_count; ++pair) {
        const std::int16_t a0 = static_cast<std::int16_t>(std::clamp<std::int32_t>(
            sums[pair], 0, kKoiNnueClippedReluMaximum));
        const std::int16_t a1 = static_cast<std::int16_t>(std::clamp<std::int32_t>(
            sums[pair + pair_count], 0, kKoiNnueClippedReluMaximum));
        if constexpr (WriteAccumulator) {
            activations[pair] = a0;
            activations[pair + pair_count] = a1;
        }
        const std::int16_t product = static_cast<std::int16_t>(a0 * a1);
        if constexpr (WriteAccumulator) {
            pairs[pair] = product;
        }
        acc_tail += static_cast<std::int64_t>(weights[pair]) * product;
    }
}

template <typename SumT, bool WriteAccumulator = true>
[[nodiscard]] int finish_inference_v4_avx2_t(const NnueNetwork& network,
                                             std::span<const SumT> hidden_sums,
                                             const std::size_t bucket,
                                             NnueAccumulator& accumulator) noexcept {
    const std::size_t pair_count = network.manifest.layer_sizes[1] / 2U;
    constexpr std::int64_t kMaximumPairProduct = 127 * 127;
    if ((hidden_sums.size() & 1U) != 0 ||
        static_cast<std::int64_t>(pair_count) * 127 * kMaximumPairProduct >
            std::numeric_limits<std::int32_t>::max()) {
        return finish_inference_v4_scalar_t<SumT, WriteAccumulator>(
            network, hidden_sums, bucket, accumulator);
    }
    const auto* weights = network.bottleneck_weights.data() + bucket * pair_count;
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    std::int64_t acc_tail = 0;
    accumulate_v4_perspective_fused_avx2_t<SumT, WriteAccumulator>(
        hidden_sums, weights, pair_count, accumulator.values,
        accumulator.bottleneck_values, acc0, acc1, acc_tail);
    alignas(32) std::array<std::int32_t, 8> lanes{};
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes.data()),
                       _mm256_add_epi32(acc0, acc1));
    std::int64_t output = network.bottleneck_bias[bucket] + acc_tail;
    for (const std::int32_t lane : lanes) {
        output += lane;
    }
    if (network.output_shift > 0) {
        output >>= network.output_shift;
    }
    return clamp_score(output);
}

[[nodiscard]] inline int finish_inference_v4_avx2(const NnueNetwork& network,
                                           std::span<const std::int32_t> hidden_sums,
                                           const std::size_t bucket,
                                           NnueAccumulator& accumulator) noexcept {
    return finish_inference_v4_avx2_t<std::int32_t>(
        network, hidden_sums, bucket, accumulator);
}

template <typename SumT, bool WriteAccumulator = true>
[[nodiscard]] int finish_inference_v4_dual_avx2_t(const NnueNetwork& network,
                                                  std::span<const SumT> own_sums,
                                                  std::span<const SumT> opp_sums,
                                                  const std::size_t bucket,
                                                  NnueAccumulator& accumulator) noexcept {
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    const std::size_t pair_count = hidden_units / 2U;
    const std::size_t total_pairs = hidden_units;
    constexpr std::int64_t kMaximumPairProduct = 127 * 127;
    if ((hidden_units & 1U) != 0 ||
        static_cast<std::int64_t>(total_pairs) * 127 * kMaximumPairProduct >
            std::numeric_limits<std::int32_t>::max()) {
        return finish_inference_v4_dual_scalar_t<SumT, WriteAccumulator>(
            network, own_sums, opp_sums, bucket, accumulator);
    }
    const auto* weights = network.bottleneck_weights.data() + bucket * total_pairs;
    std::span<std::int16_t> own_act;
    std::span<std::int16_t> opp_act;
    std::span<std::int16_t> own_pairs;
    std::span<std::int16_t> opp_pairs;
    if constexpr (WriteAccumulator) {
        own_act = std::span<std::int16_t>(accumulator.values.data(), hidden_units);
        opp_act = std::span<std::int16_t>(accumulator.values.data() + hidden_units, hidden_units);
        own_pairs = std::span<std::int16_t>(accumulator.bottleneck_values.data(), pair_count);
        opp_pairs = std::span<std::int16_t>(
            accumulator.bottleneck_values.data() + pair_count, pair_count);
    }
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    std::int64_t acc_tail = 0;
    accumulate_v4_perspective_fused_avx2_t<SumT, WriteAccumulator>(
        own_sums, weights, pair_count, own_act, own_pairs, acc0, acc1, acc_tail);
    accumulate_v4_perspective_fused_avx2_t<SumT, WriteAccumulator>(
        opp_sums, weights + pair_count, pair_count, opp_act, opp_pairs, acc0, acc1, acc_tail);
    alignas(32) std::array<std::int32_t, 8> lanes{};
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes.data()),
                       _mm256_add_epi32(acc0, acc1));
    std::int64_t output = network.bottleneck_bias[bucket] + acc_tail;
    for (const std::int32_t lane : lanes) {
        output += lane;
    }
    if (network.output_shift > 0) {
        output >>= network.output_shift;
    }
    return clamp_score(output);
}

[[nodiscard]] inline int finish_inference_v4_dual_avx2(const NnueNetwork& network,
                                                std::span<const std::int32_t> own_sums,
                                                std::span<const std::int32_t> opp_sums,
                                                const std::size_t bucket,
                                                NnueAccumulator& accumulator) noexcept {
    return finish_inference_v4_dual_avx2_t<std::int32_t>(
        network, own_sums, opp_sums, bucket, accumulator);
}
#endif

[[nodiscard]] inline int infer_network_sparse_v4(const NnueNetwork& network,
                                          std::span<const std::uint16_t> active,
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
    accumulator.values.assign(hidden_units, 0);
    accumulator.bottleneck_values.assign(hidden_units / 2U, 0);
    std::vector<std::int32_t> hidden_sums(hidden_units, 0);
#if KOI_NNUE_COMPILED_AVX2
    if (use_avx2) {
        accumulate_hidden_sparse_avx2(network, active, hidden_sums);
        return finish_inference_v4_avx2(network, hidden_sums, bucket, accumulator);
    }
#else
    (void)use_avx2;
#endif
#if KOI_NNUE_COMPILED_NEON
    if (use_simd) {
        accumulate_hidden_sparse_neon(network, active, hidden_sums);
        return finish_inference_v4_neon(network, hidden_sums, bucket, accumulator);
    }
#else
    (void)use_simd;
#endif
    accumulate_hidden_sparse_scalar(network, active, hidden_sums);
    return finish_inference_v4_scalar(network, hidden_sums, bucket, accumulator);
}

[[nodiscard]] inline int infer_network_sparse_v4_dual(const NnueNetwork& network,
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
    accumulator.bottleneck_values.assign(hidden_units, 0);
    std::vector<std::int32_t> own_sums(hidden_units, 0);
    std::vector<std::int32_t> opp_sums(hidden_units, 0);
#if KOI_NNUE_COMPILED_AVX2
    if (use_avx2) {
        accumulate_hidden_sparse_avx2(network, own_active, own_sums);
        accumulate_hidden_sparse_avx2(network, opp_active, opp_sums);
        return finish_inference_v4_dual_avx2(network, own_sums, opp_sums, bucket, accumulator);
    }
#else
    (void)use_avx2;
#endif
#if KOI_NNUE_COMPILED_NEON
    if (use_simd) {
        accumulate_hidden_sparse_neon(network, own_active, own_sums);
        accumulate_hidden_sparse_neon(network, opp_active, opp_sums);
        return finish_inference_v4_dual_neon(network, own_sums, opp_sums, bucket, accumulator);
    }
#else
    (void)use_simd;
#endif
    accumulate_hidden_sparse_scalar(network, own_active, own_sums);
    accumulate_hidden_sparse_scalar(network, opp_active, opp_sums);
    return finish_inference_v4_dual_scalar(network, own_sums, opp_sums, bucket, accumulator);
}

// v9 inference (`halfka-hm-v2`): 10 horizontally-mirrored king buckets,
// dual-perspective SCReLU clipped to [0, qa], int8 head weights (qb),
// scaled by eval_scale / (qa * qa * qb) via truncating integer division.
[[nodiscard]] inline int scale_v9_output(const NnueNetwork& network,
                                  const std::size_t bucket,
                                  const std::int64_t dot_sum) noexcept {
    const std::int64_t total =
        static_cast<std::int64_t>(network.bottleneck_bias[bucket]) + dot_sum;
    const std::int64_t denom =
        static_cast<std::int64_t>(network.qa) * network.qa * network.qb;
    return clamp_score((total * static_cast<std::int64_t>(network.eval_scale)) / denom);
}

template <typename SumT, bool WriteAccumulator = true>
[[nodiscard]] int finish_inference_v9_scalar_t(const NnueNetwork& network,
                                               std::span<const SumT> own_sums,
                                               std::span<const SumT> opp_sums,
                                               const std::size_t bucket,
                                               NnueAccumulator& accumulator) noexcept {
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    const std::int32_t qa = static_cast<std::int32_t>(network.qa);
    const auto* const own_weights =
        network.bottleneck_weights.data() + bucket * (2U * hidden_units);
    const auto* const opp_weights = own_weights + hidden_units;
    std::int64_t dot_sum = 0;
    for (std::size_t i = 0; i < hidden_units; ++i) {
        const std::int32_t a = std::clamp<std::int32_t>(own_sums[i], 0, qa);
        if constexpr (WriteAccumulator) {
            accumulator.values[i] = static_cast<std::int16_t>(a);
        }
        dot_sum += static_cast<std::int64_t>(a) * a * own_weights[i];
    }
    for (std::size_t i = 0; i < hidden_units; ++i) {
        const std::int32_t a = std::clamp<std::int32_t>(opp_sums[i], 0, qa);
        if constexpr (WriteAccumulator) {
            accumulator.values[i + hidden_units] = static_cast<std::int16_t>(a);
        }
        dot_sum += static_cast<std::int64_t>(a) * a * opp_weights[i];
    }
    return scale_v9_output(network, bucket, dot_sum);
}

#if KOI_NNUE_COMPILED_NEON
#if defined(__clang__) || defined(__GNUC__)
#define KOI_V9_NEON_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define KOI_V9_NEON_ALWAYS_INLINE inline
#endif

template <typename SumT, bool WriteAccumulator>
KOI_V9_NEON_ALWAYS_INLINE void accum_v9_persp_neon(
    const std::size_t hidden_units,
    const std::int32_t qa_i32,
    const int16x8_t zero_16,
    const int16x8_t max_16,
    const int32x4_t zero_32,
    const int32x4_t max_32,
    std::span<const SumT> sums,
    const std::int8_t* weights,
    std::span<std::int16_t> out_act,
    int32x4_t& acc0,
    int32x4_t& acc1,
    int32x4_t& acc2,
    int32x4_t& acc3,
    std::int64_t& acc_tail) noexcept {
    std::size_t hidden = 0;
    for (; hidden + 16U <= hidden_units; hidden += 16U) {
        int16x8_t a_lo;
        int16x8_t a_hi;
        if constexpr (std::is_same_v<SumT, std::int16_t>) {
            a_lo = vminq_s16(vmaxq_s16(vld1q_s16(sums.data() + hidden), zero_16), max_16);
            a_hi = vminq_s16(vmaxq_s16(vld1q_s16(sums.data() + hidden + 8U), zero_16), max_16);
        } else {
            const int32x4_t s0 = vminq_s32(vmaxq_s32(vld1q_s32(sums.data() + hidden), zero_32), max_32);
            const int32x4_t s1 = vminq_s32(vmaxq_s32(vld1q_s32(sums.data() + hidden + 4U), zero_32), max_32);
            const int32x4_t s2 = vminq_s32(vmaxq_s32(vld1q_s32(sums.data() + hidden + 8U), zero_32), max_32);
            const int32x4_t s3 = vminq_s32(vmaxq_s32(vld1q_s32(sums.data() + hidden + 12U), zero_32), max_32);
            a_lo = vcombine_s16(vqmovn_s32(s0), vqmovn_s32(s1));
            a_hi = vcombine_s16(vqmovn_s32(s2), vqmovn_s32(s3));
        }
        if constexpr (WriteAccumulator) {
            vst1q_s16(out_act.data() + hidden, a_lo);
            vst1q_s16(out_act.data() + hidden + 8U, a_hi);
        }
        const int8x16_t wb = vld1q_s8(weights + hidden);
        const int16x8_t w_lo = vmovl_s8(vget_low_s8(wb));
#if defined(__aarch64__)
        const int16x8_t w_hi = vmovl_high_s8(wb);
#else
        const int16x8_t w_hi = vmovl_s8(vget_high_s8(wb));
#endif
        const int16x8_t aw_lo = vmulq_s16(a_lo, w_lo);
        const int16x8_t aw_hi = vmulq_s16(a_hi, w_hi);
        acc0 = vmlal_s16(acc0, vget_low_s16(aw_lo), vget_low_s16(a_lo));
        acc2 = vmlal_s16(acc2, vget_low_s16(aw_hi), vget_low_s16(a_hi));
#if defined(__aarch64__)
        acc1 = vmlal_high_s16(acc1, aw_lo, a_lo);
        acc3 = vmlal_high_s16(acc3, aw_hi, a_hi);
#else
        acc1 = vmlal_s16(acc1, vget_high_s16(aw_lo), vget_high_s16(a_lo));
        acc3 = vmlal_s16(acc3, vget_high_s16(aw_hi), vget_high_s16(a_hi));
#endif
    }
    for (; hidden < hidden_units; ++hidden) {
        const std::int32_t a = std::clamp<std::int32_t>(sums[hidden], 0, qa_i32);
        if constexpr (WriteAccumulator) {
            out_act[hidden] = static_cast<std::int16_t>(a);
        }
        acc_tail += static_cast<std::int64_t>(a) * a * weights[hidden];
    }
}

#if defined(__aarch64__)
KOI_V9_NEON_ALWAYS_INLINE void accum_v9_persp_256_s16_neon(
    const int16x8_t zero_16,
    const int16x8_t max_16,
    const std::int16_t* const sums,
    const std::int8_t* const weights,
    int32x4_t& acc0,
    int32x4_t& acc1,
    int32x4_t& acc2,
    int32x4_t& acc3,
    int32x4_t& acc4,
    int32x4_t& acc5,
    int32x4_t& acc6,
    int32x4_t& acc7) noexcept {
    for (std::size_t hidden = 0; hidden < 256U; hidden += 32U) {
        const int16x8_t a0 = vminq_s16(vmaxq_s16(vld1q_s16(sums + hidden), zero_16), max_16);
        const int16x8_t a1 = vminq_s16(vmaxq_s16(vld1q_s16(sums + hidden + 8U), zero_16), max_16);
        const int16x8_t a2 = vminq_s16(vmaxq_s16(vld1q_s16(sums + hidden + 16U), zero_16), max_16);
        const int16x8_t a3 = vminq_s16(vmaxq_s16(vld1q_s16(sums + hidden + 24U), zero_16), max_16);
        const int8x16_t wb0 = vld1q_s8(weights + hidden);
        const int8x16_t wb1 = vld1q_s8(weights + hidden + 16U);
        const int16x8_t aw0 = vmulq_s16(a0, vmovl_s8(vget_low_s8(wb0)));
        const int16x8_t aw1 = vmulq_s16(a1, vmovl_high_s8(wb0));
        const int16x8_t aw2 = vmulq_s16(a2, vmovl_s8(vget_low_s8(wb1)));
        const int16x8_t aw3 = vmulq_s16(a3, vmovl_high_s8(wb1));
        acc0 = vmlal_s16(acc0, vget_low_s16(aw0), vget_low_s16(a0));
        acc1 = vmlal_high_s16(acc1, aw0, a0);
        acc2 = vmlal_s16(acc2, vget_low_s16(aw1), vget_low_s16(a1));
        acc3 = vmlal_high_s16(acc3, aw1, a1);
        acc4 = vmlal_s16(acc4, vget_low_s16(aw2), vget_low_s16(a2));
        acc5 = vmlal_high_s16(acc5, aw2, a2);
        acc6 = vmlal_s16(acc6, vget_low_s16(aw3), vget_low_s16(a3));
        acc7 = vmlal_high_s16(acc7, aw3, a3);
    }
}
#endif

template <typename SumT, bool WriteAccumulator = true>
[[nodiscard]] int finish_inference_v9_neon_t(const NnueNetwork& network,
                                             std::span<const SumT> own_sums,
                                             std::span<const SumT> opp_sums,
                                             const std::size_t bucket,
                                             NnueAccumulator& accumulator) noexcept {
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    const std::int32_t qa_i32 = static_cast<std::int32_t>(network.qa);
    const std::int64_t terms_per_lane =
        static_cast<std::int64_t>((2U * hidden_units + 15U) / 16U);
    if (qa_i32 > 255 ||
        terms_per_lane * qa_i32 * qa_i32 * 128 > std::numeric_limits<std::int32_t>::max()) {
        return finish_inference_v9_scalar_t<SumT, WriteAccumulator>(
            network, own_sums, opp_sums, bucket, accumulator);
    }
    const std::int16_t qa_16 = static_cast<std::int16_t>(network.qa);
    const int16x8_t zero_16 = vdupq_n_s16(0);
    const int16x8_t max_16 = vdupq_n_s16(qa_16);
    const std::int8_t* const own_weights =
        network.bottleneck_weights.data() + bucket * (2U * hidden_units);
    const std::int8_t* const opp_weights = own_weights + hidden_units;

#if defined(__aarch64__)
    if constexpr (std::is_same_v<SumT, std::int16_t> && !WriteAccumulator) {
        if (hidden_units == 256U) {
            int32x4_t acc0 = vdupq_n_s32(0);
            int32x4_t acc1 = vdupq_n_s32(0);
            int32x4_t acc2 = vdupq_n_s32(0);
            int32x4_t acc3 = vdupq_n_s32(0);
            int32x4_t acc4 = vdupq_n_s32(0);
            int32x4_t acc5 = vdupq_n_s32(0);
            int32x4_t acc6 = vdupq_n_s32(0);
            int32x4_t acc7 = vdupq_n_s32(0);
            accum_v9_persp_256_s16_neon(
                zero_16, max_16, own_sums.data(), own_weights,
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
            accum_v9_persp_256_s16_neon(
                zero_16, max_16, opp_sums.data(), opp_weights,
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
            const std::int64_t dot_sum =
                static_cast<std::int64_t>(vaddlvq_s32(acc0)) +
                static_cast<std::int64_t>(vaddlvq_s32(acc1)) +
                static_cast<std::int64_t>(vaddlvq_s32(acc2)) +
                static_cast<std::int64_t>(vaddlvq_s32(acc3)) +
                static_cast<std::int64_t>(vaddlvq_s32(acc4)) +
                static_cast<std::int64_t>(vaddlvq_s32(acc5)) +
                static_cast<std::int64_t>(vaddlvq_s32(acc6)) +
                static_cast<std::int64_t>(vaddlvq_s32(acc7));
            return scale_v9_output(network, bucket, dot_sum);
        }
    }
#endif

    const int32x4_t zero_32 = vdupq_n_s32(0);
    const int32x4_t max_32 = vdupq_n_s32(qa_i32);
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    int32x4_t acc2 = vdupq_n_s32(0);
    int32x4_t acc3 = vdupq_n_s32(0);
    std::int64_t acc_tail = 0;

    std::span<std::int16_t> own_act;
    std::span<std::int16_t> opp_act;
    if constexpr (WriteAccumulator) {
        own_act = std::span<std::int16_t>(accumulator.values.data(), hidden_units);
        opp_act = std::span<std::int16_t>(accumulator.values.data() + hidden_units, hidden_units);
    }
    accum_v9_persp_neon<SumT, WriteAccumulator>(
        hidden_units, qa_i32, zero_16, max_16, zero_32, max_32,
        own_sums, own_weights, own_act, acc0, acc1, acc2, acc3, acc_tail);
    accum_v9_persp_neon<SumT, WriteAccumulator>(
        hidden_units, qa_i32, zero_16, max_16, zero_32, max_32,
        opp_sums, opp_weights, opp_act, acc0, acc1, acc2, acc3, acc_tail);

#if defined(__aarch64__)
    const std::int64_t dot_sum =
        static_cast<std::int64_t>(vaddlvq_s32(acc0)) +
        static_cast<std::int64_t>(vaddlvq_s32(acc1)) +
        static_cast<std::int64_t>(vaddlvq_s32(acc2)) +
        static_cast<std::int64_t>(vaddlvq_s32(acc3)) + acc_tail;
#else
    const auto sum_lanes_64 = [](const int32x4_t v) noexcept -> std::int64_t {
        std::array<std::int32_t, 4> tmp{};
        vst1q_s32(tmp.data(), v);
        return static_cast<std::int64_t>(tmp[0]) + tmp[1] + tmp[2] + tmp[3];
    };
    const std::int64_t dot_sum =
        sum_lanes_64(acc0) + sum_lanes_64(acc1) +
        sum_lanes_64(acc2) + sum_lanes_64(acc3) + acc_tail;
#endif
    return scale_v9_output(network, bucket, dot_sum);
}
#endif

#if KOI_NNUE_COMPILED_AVX2
template <typename SumT, bool WriteAccumulator = true>
[[nodiscard]] int finish_inference_v9_avx2_t(const NnueNetwork& network,
                                             std::span<const SumT> own_sums,
                                             std::span<const SumT> opp_sums,
                                             const std::size_t bucket,
                                             NnueAccumulator& accumulator) noexcept {
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    const std::int32_t qa_i32 = static_cast<std::int32_t>(network.qa);
    const std::int64_t terms_per_lane =
        static_cast<std::int64_t>((2U * hidden_units + 15U) / 16U) * 2;
    if (qa_i32 > 255 ||
        terms_per_lane * qa_i32 * qa_i32 * 128 > std::numeric_limits<std::int32_t>::max()) {
        return finish_inference_v9_scalar_t<SumT, WriteAccumulator>(
            network, own_sums, opp_sums, bucket, accumulator);
    }
    const std::int16_t qa_16 = static_cast<std::int16_t>(network.qa);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i max_16 = _mm256_set1_epi16(qa_16);
    const __m256i max_32 = _mm256_set1_epi32(qa_i32);
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    std::int64_t acc_tail = 0;

    const auto accum_16 = [&](std::span<const SumT> sums,
                              const std::int8_t* weights,
                              [[maybe_unused]] std::span<std::int16_t> out_act,
                              const std::size_t hidden,
                              __m256i& acc) noexcept {
        __m256i a;
        if constexpr (std::is_same_v<SumT, std::int16_t>) {
            const __m256i raw = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(sums.data() + hidden));
            a = _mm256_min_epi16(_mm256_max_epi16(raw, zero), max_16);
        } else {
            __m256i lo = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(sums.data() + hidden));
            __m256i hi = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(sums.data() + hidden + 8U));
            lo = _mm256_min_epi32(_mm256_max_epi32(lo, zero), max_32);
            hi = _mm256_min_epi32(_mm256_max_epi32(hi, zero), max_32);
            a = _mm256_packs_epi32(lo, hi);
            a = _mm256_permute4x64_epi64(a, _MM_SHUFFLE(3, 1, 2, 0));
        }
        if constexpr (WriteAccumulator) {
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(out_act.data() + hidden), a);
        }
        const __m256i w = _mm256_cvtepi8_epi16(_mm_loadu_si128(
            reinterpret_cast<const __m128i*>(weights + hidden)));
        const __m256i aw = _mm256_mullo_epi16(a, w);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(aw, a));
    };

    const auto accum_persp = [&](std::span<const SumT> sums,
                                 const std::int8_t* weights,
                                 std::span<std::int16_t> out_act) noexcept {
        std::size_t hidden = 0;
        for (; hidden + 32U <= hidden_units; hidden += 32U) {
            accum_16(sums, weights, out_act, hidden, acc0);
            accum_16(sums, weights, out_act, hidden + 16U, acc1);
        }
        if (hidden + 16U <= hidden_units) {
            accum_16(sums, weights, out_act, hidden, acc0);
            hidden += 16U;
        }
        for (; hidden < hidden_units; ++hidden) {
            const std::int32_t a = std::clamp<std::int32_t>(sums[hidden], 0, qa_i32);
            if constexpr (WriteAccumulator) {
                out_act[hidden] = static_cast<std::int16_t>(a);
            }
            acc_tail += static_cast<std::int64_t>(a) * a * weights[hidden];
        }
    };

    const std::int8_t* const own_weights =
        network.bottleneck_weights.data() + bucket * (2U * hidden_units);
    const std::int8_t* const opp_weights = own_weights + hidden_units;
    std::span<std::int16_t> own_act;
    std::span<std::int16_t> opp_act;
    if constexpr (WriteAccumulator) {
        own_act = std::span<std::int16_t>(accumulator.values.data(), hidden_units);
        opp_act = std::span<std::int16_t>(accumulator.values.data() + hidden_units, hidden_units);
    }
    accum_persp(own_sums, own_weights, own_act);
    accum_persp(opp_sums, opp_weights, opp_act);

    alignas(32) std::array<std::int32_t, 8> lanes{};
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes.data()),
                       _mm256_add_epi32(acc0, acc1));
    std::int64_t dot_sum = acc_tail;
    for (const std::int32_t lane : lanes) {
        dot_sum += lane;
    }
    return scale_v9_output(network, bucket, dot_sum);
}
#endif

template <typename SumT, bool WriteAccumulator = true>
[[nodiscard]] int dispatch_finish_inference_v9_t(const NnueNetwork& network,
                                                 std::span<const SumT> own_sums,
                                                 std::span<const SumT> opp_sums,
                                                 const std::size_t bucket,
                                                 NnueAccumulator& accumulator,
                                                 const bool use_avx2,
                                                 const bool use_simd) noexcept {
#if KOI_NNUE_COMPILED_AVX2
    if (use_avx2) {
        return finish_inference_v9_avx2_t<SumT, WriteAccumulator>(
            network, own_sums, opp_sums, bucket, accumulator);
    }
#else
    (void)use_avx2;
#endif
#if KOI_NNUE_COMPILED_NEON
    if (use_simd) {
        return finish_inference_v9_neon_t<SumT, WriteAccumulator>(
            network, own_sums, opp_sums, bucket, accumulator);
    }
#else
    (void)use_simd;
#endif
    return finish_inference_v9_scalar_t<SumT, WriteAccumulator>(
        network, own_sums, opp_sums, bucket, accumulator);
}

[[nodiscard]] inline int infer_network_sparse_v9(const NnueNetwork& network,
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
    return dispatch_finish_inference_v9_t<std::int32_t, true>(
        network, own_sums, opp_sums, bucket, accumulator, use_avx2, use_simd);
}

} // namespace koi::detail
