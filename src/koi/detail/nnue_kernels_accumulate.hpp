#pragma once

// NNUE feature accumulation, overflow guards, and helper utilities.
// Included by koi/detail/nnue_kernels.hpp after ISA macro setup.

namespace koi::detail {

[[nodiscard]] inline bool arrays_match_manifest(const NnueNetwork& network) noexcept {
    return nnue_arrays_match_manifest(network);
}

[[nodiscard]] constexpr int clamp_score(std::int64_t score) noexcept {
    return static_cast<int>(std::clamp<std::int64_t>(
        score, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()));
}

static_assert(clamp_score(0) == 0);
static_assert(clamp_score(static_cast<std::int64_t>(std::numeric_limits<int>::max()) + 10) ==
              std::numeric_limits<int>::max());
static_assert(clamp_score(static_cast<std::int64_t>(std::numeric_limits<int>::min()) - 10) ==
              std::numeric_limits<int>::min());

[[nodiscard]] inline bool compute_int16_accumulator_safe(const NnueNetwork& network) noexcept {
    if (uses_halfka_threat_features(network.manifest) ||
        network.hidden_bias.empty() || network.feature_weights.empty()) {
        return false;
    }
    std::int64_t min_bias = std::numeric_limits<std::int64_t>::max();
    std::int64_t max_bias = std::numeric_limits<std::int64_t>::min();
    for (const std::int32_t bias : network.hidden_bias) {
        min_bias = std::min<std::int64_t>(min_bias, bias);
        max_bias = std::max<std::int64_t>(max_bias, bias);
    }
    std::int16_t min_w = std::numeric_limits<std::int16_t>::max();
    std::int16_t max_w = std::numeric_limits<std::int16_t>::min();
    for (const std::int16_t w : network.feature_weights) {
        if (w < min_w) min_w = w;
        if (w > max_w) max_w = w;
    }
    constexpr std::int64_t kMaxActivePlusDeltaTerms = 34;
    // Clamp the per-feature extrema at 0 before scaling: every partial sum from
    // the initial bias through kMaxActivePlusDeltaTerms additions must remain
    // representable in int16_t even when all weights share the same sign.
    const std::int64_t min_delta_w = std::min<std::int16_t>(0, min_w);
    const std::int64_t max_delta_w = std::max<std::int16_t>(0, max_w);
    return min_bias + kMaxActivePlusDeltaTerms * min_delta_w >=
            std::numeric_limits<std::int16_t>::min() &&
        max_bias + kMaxActivePlusDeltaTerms * max_delta_w <=
            std::numeric_limits<std::int16_t>::max();
}

[[nodiscard]] inline bool avx2_available() noexcept {
#if KOI_NNUE_COMPILED_AVX2
    return cpu_supports_avx2();
#else
    return false;
#endif
}

inline void accumulate_hidden_scalar(const NnueNetwork& network,
                              std::span<const std::int8_t> encoded,
                              std::vector<std::int32_t>& sums) noexcept {
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    for (std::size_t hidden = 0; hidden < hidden_units; ++hidden) {
        std::int64_t activation = network.hidden_bias[hidden];
        for (std::size_t feature = 0; feature < encoded.size(); ++feature) {
            activation += static_cast<std::int64_t>(encoded[feature]) *
                network.feature_weights[feature * hidden_units + hidden];
        }
        activation = std::clamp<std::int64_t>(
            activation, std::numeric_limits<std::int32_t>::min(),
            std::numeric_limits<std::int32_t>::max());
        sums[hidden] = static_cast<std::int32_t>(activation);
    }
}

#if KOI_NNUE_COMPILED_AVX2
inline void accumulate_hidden_avx2(const NnueNetwork& network,
                            std::span<const std::int8_t> encoded,
                            std::vector<std::int32_t>& sums) noexcept {
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    if (hidden_units % 16U != 0) {
        accumulate_hidden_scalar(network, encoded, sums);
        return;
    }
    std::size_t active_features = 0;
    for (const std::int8_t feature : encoded) {
        if (feature == 0) {
            continue;
        }
        if (feature != 1) {
            accumulate_hidden_scalar(network, encoded, sums);
            return;
        }
        ++active_features;
    }
    const std::int64_t minimum_delta = static_cast<std::int64_t>(active_features) *
        std::numeric_limits<std::int16_t>::min();
    const std::int64_t maximum_delta = static_cast<std::int64_t>(active_features) *
        std::numeric_limits<std::int16_t>::max();
    for (const std::int32_t bias : network.hidden_bias) {
        const std::int64_t minimum = static_cast<std::int64_t>(bias) + minimum_delta;
        const std::int64_t maximum = static_cast<std::int64_t>(bias) + maximum_delta;
        if (minimum < std::numeric_limits<std::int32_t>::min() ||
            maximum > std::numeric_limits<std::int32_t>::max()) {
            accumulate_hidden_scalar(network, encoded, sums);
            return;
        }
    }
    for (std::size_t hidden = 0; hidden < hidden_units; hidden += 16U) {
        __m256i low = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(network.hidden_bias.data() + hidden));
        __m256i high = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(network.hidden_bias.data() + hidden + 8U));
        for (std::size_t feature = 0; feature < encoded.size(); ++feature) {
            if (encoded[feature] == 0) {
                continue;
            }
            const auto* feature_weights = network.feature_weights.data() +
                feature * hidden_units + hidden;
            const __m256i weights = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(feature_weights));
            const __m128i low_weights = _mm256_castsi256_si128(weights);
            const __m128i high_weights = _mm256_extracti128_si256(weights, 1);
            low = _mm256_add_epi32(low, _mm256_cvtepi16_epi32(low_weights));
            high = _mm256_add_epi32(high, _mm256_cvtepi16_epi32(high_weights));
        }
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(sums.data() + hidden), low);
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(sums.data() + hidden + 8U), high);
    }
}
#endif

inline void accumulate_hidden_sparse_scalar(const NnueNetwork& network,
                                     std::span<const std::uint16_t> active,
                                     std::span<std::int32_t> sums) noexcept {
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    for (std::size_t hidden = 0; hidden < hidden_units; ++hidden) {
        std::int64_t activation = network.hidden_bias[hidden];
        for (const std::uint16_t feature : active) {
            activation += network.feature_weights[
                static_cast<std::size_t>(feature) * hidden_units + hidden];
        }
        activation = std::clamp<std::int64_t>(
            activation, std::numeric_limits<std::int32_t>::min(),
            std::numeric_limits<std::int32_t>::max());
        sums[hidden] = static_cast<std::int32_t>(activation);
    }
}

inline void accumulate_hidden_sparse_16(const NnueNetwork& network,
                                 std::span<const std::uint16_t> active,
                                 std::span<std::int16_t> sums) noexcept {
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    const std::int32_t* const bias = network.hidden_bias.data();
    const std::int16_t* const bias16 =
        network.hidden_bias_16.size() == hidden_units ? network.hidden_bias_16.data() : nullptr;
    const std::int16_t* const w_base = network.feature_weights.data();
    std::int16_t* const dst = sums.data();
    constexpr std::size_t kMaxPrecomputedRows = 64U;
    const std::size_t active_n = active.size();
    if (active_n > kMaxPrecomputedRows) [[unlikely]] {
        for (std::size_t hidden = 0; hidden < hidden_units; ++hidden) {
            std::int16_t acc = bias16 != nullptr ? bias16[hidden]
                                                 : static_cast<std::int16_t>(bias[hidden]);
            for (const std::uint16_t feature : active) {
                acc = static_cast<std::int16_t>(
                    acc + w_base[static_cast<std::size_t>(feature) * hidden_units + hidden]);
            }
            dst[hidden] = acc;
        }
        return;
    }
    std::array<const std::int16_t*, kMaxPrecomputedRows> feat_rows;
    for (std::size_t i = 0; i < active_n; ++i) {
        feat_rows[i] = w_base + static_cast<std::size_t>(active[i]) * hidden_units;
    }
    std::size_t hidden = 0;
#if KOI_NNUE_COMPILED_NEON
    const auto load_bias16_neon = [bias, bias16](const std::size_t off) noexcept -> int16x8_t {
        if (bias16 != nullptr) [[likely]] {
            return vld1q_s16(bias16 + off);
        }
        return vcombine_s16(
            vmovn_s32(vld1q_s32(bias + off)),
            vmovn_s32(vld1q_s32(bias + off + 4U)));
    };
    for (; hidden + 128U <= hidden_units; hidden += 128U) {
        int16x8_t s0 = load_bias16_neon(hidden);
        int16x8_t s1 = load_bias16_neon(hidden + 8U);
        int16x8_t s2 = load_bias16_neon(hidden + 16U);
        int16x8_t s3 = load_bias16_neon(hidden + 24U);
        int16x8_t s4 = load_bias16_neon(hidden + 32U);
        int16x8_t s5 = load_bias16_neon(hidden + 40U);
        int16x8_t s6 = load_bias16_neon(hidden + 48U);
        int16x8_t s7 = load_bias16_neon(hidden + 56U);
        int16x8_t s8 = load_bias16_neon(hidden + 64U);
        int16x8_t s9 = load_bias16_neon(hidden + 72U);
        int16x8_t s10 = load_bias16_neon(hidden + 80U);
        int16x8_t s11 = load_bias16_neon(hidden + 88U);
        int16x8_t s12 = load_bias16_neon(hidden + 96U);
        int16x8_t s13 = load_bias16_neon(hidden + 104U);
        int16x8_t s14 = load_bias16_neon(hidden + 112U);
        int16x8_t s15 = load_bias16_neon(hidden + 120U);
        for (std::size_t i = 0; i < active_n; ++i) {
            const std::int16_t* const fw = feat_rows[i] + hidden;
            s0 = vaddq_s16(s0, vld1q_s16(fw));
            s1 = vaddq_s16(s1, vld1q_s16(fw + 8U));
            s2 = vaddq_s16(s2, vld1q_s16(fw + 16U));
            s3 = vaddq_s16(s3, vld1q_s16(fw + 24U));
            s4 = vaddq_s16(s4, vld1q_s16(fw + 32U));
            s5 = vaddq_s16(s5, vld1q_s16(fw + 40U));
            s6 = vaddq_s16(s6, vld1q_s16(fw + 48U));
            s7 = vaddq_s16(s7, vld1q_s16(fw + 56U));
            s8 = vaddq_s16(s8, vld1q_s16(fw + 64U));
            s9 = vaddq_s16(s9, vld1q_s16(fw + 72U));
            s10 = vaddq_s16(s10, vld1q_s16(fw + 80U));
            s11 = vaddq_s16(s11, vld1q_s16(fw + 88U));
            s12 = vaddq_s16(s12, vld1q_s16(fw + 96U));
            s13 = vaddq_s16(s13, vld1q_s16(fw + 104U));
            s14 = vaddq_s16(s14, vld1q_s16(fw + 112U));
            s15 = vaddq_s16(s15, vld1q_s16(fw + 120U));
        }
        vst1q_s16(dst + hidden, s0);
        vst1q_s16(dst + hidden + 8U, s1);
        vst1q_s16(dst + hidden + 16U, s2);
        vst1q_s16(dst + hidden + 24U, s3);
        vst1q_s16(dst + hidden + 32U, s4);
        vst1q_s16(dst + hidden + 40U, s5);
        vst1q_s16(dst + hidden + 48U, s6);
        vst1q_s16(dst + hidden + 56U, s7);
        vst1q_s16(dst + hidden + 64U, s8);
        vst1q_s16(dst + hidden + 72U, s9);
        vst1q_s16(dst + hidden + 80U, s10);
        vst1q_s16(dst + hidden + 88U, s11);
        vst1q_s16(dst + hidden + 96U, s12);
        vst1q_s16(dst + hidden + 104U, s13);
        vst1q_s16(dst + hidden + 112U, s14);
        vst1q_s16(dst + hidden + 120U, s15);
    }
    for (; hidden + 32U <= hidden_units; hidden += 32U) {
        int16x8_t s0 = load_bias16_neon(hidden);
        int16x8_t s1 = load_bias16_neon(hidden + 8U);
        int16x8_t s2 = load_bias16_neon(hidden + 16U);
        int16x8_t s3 = load_bias16_neon(hidden + 24U);
        for (std::size_t i = 0; i < active_n; ++i) {
            const std::int16_t* const fw = feat_rows[i] + hidden;
            s0 = vaddq_s16(s0, vld1q_s16(fw));
            s1 = vaddq_s16(s1, vld1q_s16(fw + 8U));
            s2 = vaddq_s16(s2, vld1q_s16(fw + 16U));
            s3 = vaddq_s16(s3, vld1q_s16(fw + 24U));
        }
        vst1q_s16(dst + hidden, s0);
        vst1q_s16(dst + hidden + 8U, s1);
        vst1q_s16(dst + hidden + 16U, s2);
        vst1q_s16(dst + hidden + 24U, s3);
    }
    for (; hidden + 8U <= hidden_units; hidden += 8U) {
        int16x8_t s0 = load_bias16_neon(hidden);
        for (std::size_t i = 0; i < active_n; ++i) {
            s0 = vaddq_s16(s0, vld1q_s16(feat_rows[i] + hidden));
        }
        vst1q_s16(dst + hidden, s0);
    }
#elif KOI_NNUE_COMPILED_AVX2
    if (avx2_available()) {
        const auto load_bias16 = [bias](const std::size_t off) noexcept -> __m256i {
            return _mm256_permute4x64_epi64(
                _mm256_packs_epi32(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bias + off)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bias + off + 8U))),
                _MM_SHUFFLE(3, 1, 2, 0));
        };
        for (; hidden + 128U <= hidden_units; hidden += 128U) {
            __m256i s0 = load_bias16(hidden);
            __m256i s1 = load_bias16(hidden + 16U);
            __m256i s2 = load_bias16(hidden + 32U);
            __m256i s3 = load_bias16(hidden + 48U);
            __m256i s4 = load_bias16(hidden + 64U);
            __m256i s5 = load_bias16(hidden + 80U);
            __m256i s6 = load_bias16(hidden + 96U);
            __m256i s7 = load_bias16(hidden + 112U);
            for (std::size_t i = 0; i < active_n; ++i) {
                const std::int16_t* const fw = feat_rows[i] + hidden;
                s0 = _mm256_add_epi16(s0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fw)));
                s1 = _mm256_add_epi16(s1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fw + 16U)));
                s2 = _mm256_add_epi16(s2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fw + 32U)));
                s3 = _mm256_add_epi16(s3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fw + 48U)));
                s4 = _mm256_add_epi16(s4, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fw + 64U)));
                s5 = _mm256_add_epi16(s5, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fw + 80U)));
                s6 = _mm256_add_epi16(s6, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fw + 96U)));
                s7 = _mm256_add_epi16(s7, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fw + 112U)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + hidden), s0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + hidden + 16U), s1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + hidden + 32U), s2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + hidden + 48U), s3);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + hidden + 64U), s4);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + hidden + 80U), s5);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + hidden + 96U), s6);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + hidden + 112U), s7);
        }
        for (; hidden + 32U <= hidden_units; hidden += 32U) {
            __m256i s0 = load_bias16(hidden);
            __m256i s1 = load_bias16(hidden + 16U);
            for (std::size_t i = 0; i < active_n; ++i) {
                const std::int16_t* const fw = feat_rows[i] + hidden;
                s0 = _mm256_add_epi16(s0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fw)));
                s1 = _mm256_add_epi16(
                    s1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fw + 16U)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + hidden), s0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + hidden + 16U), s1);
        }
        for (; hidden + 16U <= hidden_units; hidden += 16U) {
            __m256i s0 = load_bias16(hidden);
            for (std::size_t i = 0; i < active_n; ++i) {
                s0 = _mm256_add_epi16(
                    s0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                            feat_rows[i] + hidden)));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + hidden), s0);
        }
    }
#endif
    for (; hidden < hidden_units; ++hidden) {
        std::int16_t acc = bias16 != nullptr ? bias16[hidden]
                                             : static_cast<std::int16_t>(bias[hidden]);
        for (std::size_t i = 0; i < active_n; ++i) {
            acc = static_cast<std::int16_t>(acc + feat_rows[i][hidden]);
        }
        dst[hidden] = acc;
    }
}

#if KOI_NNUE_COMPILED_NEON
inline void accumulate_hidden_sparse_neon(const NnueNetwork& network,
                                   std::span<const std::uint16_t> active,
                                   std::span<std::int32_t> sums) noexcept {
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    if ((hidden_units & 7U) != 0U) {
        accumulate_hidden_sparse_scalar(network, active, sums);
        return;
    }
    const std::int64_t minimum_delta = static_cast<std::int64_t>(active.size()) *
        std::numeric_limits<std::int16_t>::min();
    const std::int64_t maximum_delta = static_cast<std::int64_t>(active.size()) *
        std::numeric_limits<std::int16_t>::max();
    if (!(network.derived_safety_known && network.overflow_safe && active.size() <= 160U)) {
        for (const std::int32_t bias : network.hidden_bias) {
            if (static_cast<std::int64_t>(bias) + minimum_delta <
                    std::numeric_limits<std::int32_t>::min() ||
                static_cast<std::int64_t>(bias) + maximum_delta >
                    std::numeric_limits<std::int32_t>::max()) {
                accumulate_hidden_sparse_scalar(network, active, sums);
                return;
            }
        }
    }
    const std::int32_t* const bias = network.hidden_bias.data();
    const std::int16_t* const w_base = network.feature_weights.data();
    std::int32_t* const dst = sums.data();
    std::size_t hidden = 0;
    for (; hidden + 32U <= hidden_units; hidden += 32U) {
        int32x4_t s0 = vld1q_s32(bias + hidden);
        int32x4_t s1 = vld1q_s32(bias + hidden + 4U);
        int32x4_t s2 = vld1q_s32(bias + hidden + 8U);
        int32x4_t s3 = vld1q_s32(bias + hidden + 12U);
        int32x4_t s4 = vld1q_s32(bias + hidden + 16U);
        int32x4_t s5 = vld1q_s32(bias + hidden + 20U);
        int32x4_t s6 = vld1q_s32(bias + hidden + 24U);
        int32x4_t s7 = vld1q_s32(bias + hidden + 28U);
        for (const std::uint16_t feature : active) {
            const std::int16_t* const fw =
                w_base + static_cast<std::size_t>(feature) * hidden_units + hidden;
            const int16x8_t w0 = vld1q_s16(fw);
            const int16x8_t w1 = vld1q_s16(fw + 8U);
            const int16x8_t w2 = vld1q_s16(fw + 16U);
            const int16x8_t w3 = vld1q_s16(fw + 24U);
            s0 = vaddw_s16(s0, vget_low_s16(w0));
            s2 = vaddw_s16(s2, vget_low_s16(w1));
            s4 = vaddw_s16(s4, vget_low_s16(w2));
            s6 = vaddw_s16(s6, vget_low_s16(w3));
#if defined(__aarch64__)
            s1 = vaddw_high_s16(s1, w0);
            s3 = vaddw_high_s16(s3, w1);
            s5 = vaddw_high_s16(s5, w2);
            s7 = vaddw_high_s16(s7, w3);
#else
            s1 = vaddw_s16(s1, vget_high_s16(w0));
            s3 = vaddw_s16(s3, vget_high_s16(w1));
            s5 = vaddw_s16(s5, vget_high_s16(w2));
            s7 = vaddw_s16(s7, vget_high_s16(w3));
#endif
        }
        vst1q_s32(dst + hidden, s0);
        vst1q_s32(dst + hidden + 4U, s1);
        vst1q_s32(dst + hidden + 8U, s2);
        vst1q_s32(dst + hidden + 12U, s3);
        vst1q_s32(dst + hidden + 16U, s4);
        vst1q_s32(dst + hidden + 20U, s5);
        vst1q_s32(dst + hidden + 24U, s6);
        vst1q_s32(dst + hidden + 28U, s7);
    }
    for (; hidden + 8U <= hidden_units; hidden += 8U) {
        int32x4_t lo = vld1q_s32(bias + hidden);
        int32x4_t hi = vld1q_s32(bias + hidden + 4U);
        for (const std::uint16_t feature : active) {
            const int16x8_t w = vld1q_s16(
                w_base + static_cast<std::size_t>(feature) * hidden_units + hidden);
            lo = vaddw_s16(lo, vget_low_s16(w));
#if defined(__aarch64__)
            hi = vaddw_high_s16(hi, w);
#else
            hi = vaddw_s16(hi, vget_high_s16(w));
#endif
        }
        vst1q_s32(dst + hidden, lo);
        vst1q_s32(dst + hidden + 4U, hi);
    }
}
#endif

#if KOI_NNUE_COMPILED_AVX2
inline void accumulate_hidden_sparse_avx2(const NnueNetwork& network,
                                   std::span<const std::uint16_t> active,
                                   std::span<std::int32_t> sums) noexcept {
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    if (hidden_units % 16U != 0) {
        accumulate_hidden_sparse_scalar(network, active, sums);
        return;
    }
    // The active features are binary inputs, so the first layer is a sum of
    // weight rows.  Bounding the accumulated delta keeps the int32 arithmetic
    // in range exactly like the dense path; the active list is tiny (tens of
    // entries), so this is safe for any realistic network here.
    const std::int64_t minimum_delta = static_cast<std::int64_t>(active.size()) *
        std::numeric_limits<std::int16_t>::min();
    const std::int64_t maximum_delta = static_cast<std::int64_t>(active.size()) *
        std::numeric_limits<std::int16_t>::max();
    for (const std::int32_t bias : network.hidden_bias) {
        if (static_cast<std::int64_t>(bias) + minimum_delta <
                std::numeric_limits<std::int32_t>::min() ||
            static_cast<std::int64_t>(bias) + maximum_delta >
                std::numeric_limits<std::int32_t>::max()) {
            accumulate_hidden_sparse_scalar(network, active, sums);
            return;
        }
    }
    for (std::size_t hidden = 0; hidden < hidden_units; hidden += 16U) {
        __m256i low = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(network.hidden_bias.data() + hidden));
        __m256i high = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(network.hidden_bias.data() + hidden + 8U));
        for (const std::uint16_t feature : active) {
            const auto* feature_weights = network.feature_weights.data() +
                static_cast<std::size_t>(feature) * hidden_units + hidden;
            const __m256i weights = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(feature_weights));
            const __m128i low_weights = _mm256_castsi256_si128(weights);
            const __m128i high_weights = _mm256_extracti128_si256(weights, 1);
            low = _mm256_add_epi32(low, _mm256_cvtepi16_epi32(low_weights));
            high = _mm256_add_epi32(high, _mm256_cvtepi16_epi32(high_weights));
        }
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(sums.data() + hidden), low);
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(sums.data() + hidden + 8U), high);
    }
}
#endif

[[nodiscard]] inline int complete_inference(const NnueNetwork& network,
                                     std::span<const std::int32_t> hidden_sums,
                                     NnueAccumulator& accumulator) noexcept {
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    const std::size_t bottleneck_units = network.manifest.layer_sizes[2];
    for (std::size_t hidden = 0; hidden < hidden_units; ++hidden) {
        accumulator.values[hidden] = static_cast<std::int16_t>(std::clamp<std::int32_t>(
            hidden_sums[hidden], 0, kKoiNnueClippedReluMaximum));
    }

    std::int64_t output = network.output_bias;
#if KOI_NNUE_COMPILED_AVX2
    if (bottleneck_units == 8U && avx2_available()) {
        __m256i sums = _mm256_setzero_si256();
        for (std::size_t hidden = 0; hidden < hidden_units; ++hidden) {
            const std::int32_t value = accumulator.values[hidden];
            const __m128i weights8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(
                network.bottleneck_weights.data() + hidden * bottleneck_units));
            const __m256i weights = _mm256_cvtepi8_epi32(weights8);
            sums = _mm256_add_epi32(
                sums, _mm256_mullo_epi32(_mm256_set1_epi32(value), weights));
        }
        std::int32_t lanes[8];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), sums);
        for (std::size_t bottleneck = 0; bottleneck < bottleneck_units; ++bottleneck) {
            std::int64_t activation = lanes[bottleneck];
            if (network.bottleneck_shift > 0) {
                activation >>= network.bottleneck_shift;
            }
            activation += network.bottleneck_bias[bottleneck];
            activation = std::clamp<std::int64_t>(activation, 0, kKoiNnueClippedReluMaximum);
            accumulator.bottleneck_values[bottleneck] = static_cast<std::int16_t>(activation);
            output += activation * network.output_weights[bottleneck];
        }
        if (network.output_shift > 0) {
            output >>= network.output_shift;
        }
        return clamp_score(output);
    }
#endif
    for (std::size_t bottleneck = 0; bottleneck < bottleneck_units; ++bottleneck) {
        std::int64_t activation = 0;
        for (std::size_t hidden = 0; hidden < hidden_units; ++hidden) {
            activation += static_cast<std::int64_t>(accumulator.values[hidden]) *
                network.bottleneck_weights[hidden * bottleneck_units + bottleneck];
        }
        if (network.bottleneck_shift > 0) {
            activation >>= network.bottleneck_shift;
        }
        activation += network.bottleneck_bias[bottleneck];
        activation = std::clamp<std::int64_t>(activation, 0, kKoiNnueClippedReluMaximum);
        accumulator.bottleneck_values[bottleneck] = static_cast<std::int16_t>(activation);
        output += activation * network.output_weights[bottleneck];
    }
    if (network.output_shift > 0) {
        output >>= network.output_shift;
    }
    return clamp_score(output);
}

[[nodiscard]] inline int infer_network(const NnueNetwork& network,
                                std::span<const std::int8_t> encoded,
                                NnueAccumulator& accumulator,
                                const bool use_avx2) noexcept {
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    const std::size_t bottleneck_units = network.manifest.layer_sizes[2];
    if (encoded.size() != network.manifest.layer_sizes[0] || !arrays_match_manifest(network)) {
        accumulator.values.clear();
        accumulator.bottleneck_values.clear();
        return 0;
    }

    accumulator.values.assign(hidden_units, 0);
    accumulator.bottleneck_values.assign(bottleneck_units, 0);
    std::vector<std::int32_t> hidden_sums(hidden_units, 0);
#if KOI_NNUE_COMPILED_AVX2
    if (use_avx2) {
        accumulate_hidden_avx2(network, encoded, hidden_sums);
    } else {
        accumulate_hidden_scalar(network, encoded, hidden_sums);
    }
#else
    (void)use_avx2;
    accumulate_hidden_scalar(network, encoded, hidden_sums);
#endif
    return complete_inference(network, hidden_sums, accumulator);
}

[[nodiscard]] inline int infer_network_sparse(const NnueNetwork& network,
                                       std::span<const std::uint16_t> active,
                                       NnueAccumulator& accumulator,
                                       const bool use_avx2) noexcept {
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    const std::size_t bottleneck_units = network.manifest.layer_sizes[2];
    if (!arrays_match_manifest(network)) {
        accumulator.values.clear();
        accumulator.bottleneck_values.clear();
        return 0;
    }

    accumulator.values.assign(hidden_units, 0);
    accumulator.bottleneck_values.assign(bottleneck_units, 0);
    std::vector<std::int32_t> hidden_sums(hidden_units, 0);
#if KOI_NNUE_COMPILED_AVX2
    if (use_avx2) {
        accumulate_hidden_sparse_avx2(network, active, hidden_sums);
    } else {
        accumulate_hidden_sparse_scalar(network, active, hidden_sums);
    }
#else
    (void)use_avx2;
    accumulate_hidden_sparse_scalar(network, active, hidden_sums);
#endif
    return complete_inference(network, hidden_sums, accumulator);
}

// v4 inference: the hidden layer is still a sum of binary feature rows, then
// the clipped activations feed pair products p[j] = a[j] * a[j + hidden/2]
// and one linear head selected by the piece-count bucket.
[[nodiscard]] inline std::size_t output_bucket_for_pieces(const std::size_t pieces) noexcept {
    const std::size_t missing = 32U - std::min<std::size_t>(32U, pieces);
    return std::min<std::size_t>(7U, missing / 4U);
}

[[nodiscard]] inline std::size_t piece_count_of(const EvaluationFeatures& features) noexcept {
    std::size_t pieces = 0;
    for (const Piece& piece : features.position.board) {
        if (!piece.empty()) {
            ++pieces;
        }
    }
    return pieces;
}

[[nodiscard]] inline std::size_t piece_count_bucket(const EvaluationFeatures& features) noexcept {
    return output_bucket_for_pieces(piece_count_of(features));
}

[[nodiscard]] inline constexpr PieceType promotion_piece_type(const Promotion promotion) noexcept {
    switch (promotion) {
        case Promotion::knight: return PieceType::knight;
        case Promotion::bishop: return PieceType::bishop;
        case Promotion::rook: return PieceType::rook;
        case Promotion::queen: return PieceType::queen;
        default: return PieceType::pawn;
    }
}

} // namespace koi::detail
