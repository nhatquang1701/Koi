#pragma once

// Stateless NNUE inference, activation, and incremental accumulator SIMD/scalar
// kernels separated from container I/O (detail/nnue_io.cpp) and evaluator
// worker/cache orchestration (nnue.cpp).

#include "koi/nnue.hpp"
#include "koi/detail/nnue_manifest.hpp"
#include "koi/cpu_features.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

// The AVX2 kernel exists only on x86-64; on arm64 (Apple Silicon, ARM Linux)
// NEON kernels handle v4 incremental deltas and hidden-layer inference, with
// scalar fallback on other targets or non-v4 formats.
#if (defined(_M_AVX2) || defined(__AVX2__)) && \
    (defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define KOI_NNUE_COMPILED_AVX2 1
#else
#define KOI_NNUE_COMPILED_AVX2 0
#endif

// NEON kernels for arm64 (Apple Silicon, ARM Linux): v4 fused int16 accumulator
// deltas, CReLU clamp/pack, and hidden-layer inference (scalar fallback
// otherwise).
#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && (defined(__aarch64__) || defined(__arm__))
#include <arm_neon.h>
#define KOI_NNUE_COMPILED_NEON 1
#else
#define KOI_NNUE_COMPILED_NEON 0
#endif

namespace koi::detail {

[[nodiscard]] inline bool arrays_match_manifest(const NnueNetwork& network) noexcept {
    return nnue_arrays_match_manifest(network);
}

[[nodiscard]] inline int clamp_score(std::int64_t score) noexcept {
    return static_cast<int>(std::clamp<std::int64_t>(
        score, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()));
}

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
    const std::int16_t* const w_base = network.feature_weights.data();
    std::int16_t* const dst = sums.data();
    constexpr std::size_t kMaxPrecomputedRows = 64U;
    const std::size_t active_n = active.size();
    if (active_n > kMaxPrecomputedRows) [[unlikely]] {
        for (std::size_t hidden = 0; hidden < hidden_units; ++hidden) {
            std::int16_t acc = static_cast<std::int16_t>(bias[hidden]);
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
    for (; hidden + 128U <= hidden_units; hidden += 128U) {
        int16x8_t s0 = vcombine_s16(
            vmovn_s32(vld1q_s32(bias + hidden)),
            vmovn_s32(vld1q_s32(bias + hidden + 4U)));
        int16x8_t s1 = vcombine_s16(
            vmovn_s32(vld1q_s32(bias + hidden + 8U)),
            vmovn_s32(vld1q_s32(bias + hidden + 12U)));
        int16x8_t s2 = vcombine_s16(
            vmovn_s32(vld1q_s32(bias + hidden + 16U)),
            vmovn_s32(vld1q_s32(bias + hidden + 20U)));
        int16x8_t s3 = vcombine_s16(
            vmovn_s32(vld1q_s32(bias + hidden + 24U)),
            vmovn_s32(vld1q_s32(bias + hidden + 28U)));
        int16x8_t s4 = vcombine_s16(
            vmovn_s32(vld1q_s32(bias + hidden + 32U)),
            vmovn_s32(vld1q_s32(bias + hidden + 36U)));
        int16x8_t s5 = vcombine_s16(
            vmovn_s32(vld1q_s32(bias + hidden + 40U)),
            vmovn_s32(vld1q_s32(bias + hidden + 44U)));
        int16x8_t s6 = vcombine_s16(
            vmovn_s32(vld1q_s32(bias + hidden + 48U)),
            vmovn_s32(vld1q_s32(bias + hidden + 52U)));
        int16x8_t s7 = vcombine_s16(
            vmovn_s32(vld1q_s32(bias + hidden + 56U)),
            vmovn_s32(vld1q_s32(bias + hidden + 60U)));
        int16x8_t s8 = vcombine_s16(
            vmovn_s32(vld1q_s32(bias + hidden + 64U)),
            vmovn_s32(vld1q_s32(bias + hidden + 68U)));
        int16x8_t s9 = vcombine_s16(
            vmovn_s32(vld1q_s32(bias + hidden + 72U)),
            vmovn_s32(vld1q_s32(bias + hidden + 76U)));
        int16x8_t s10 = vcombine_s16(
            vmovn_s32(vld1q_s32(bias + hidden + 80U)),
            vmovn_s32(vld1q_s32(bias + hidden + 84U)));
        int16x8_t s11 = vcombine_s16(
            vmovn_s32(vld1q_s32(bias + hidden + 88U)),
            vmovn_s32(vld1q_s32(bias + hidden + 92U)));
        int16x8_t s12 = vcombine_s16(
            vmovn_s32(vld1q_s32(bias + hidden + 96U)),
            vmovn_s32(vld1q_s32(bias + hidden + 100U)));
        int16x8_t s13 = vcombine_s16(
            vmovn_s32(vld1q_s32(bias + hidden + 104U)),
            vmovn_s32(vld1q_s32(bias + hidden + 108U)));
        int16x8_t s14 = vcombine_s16(
            vmovn_s32(vld1q_s32(bias + hidden + 112U)),
            vmovn_s32(vld1q_s32(bias + hidden + 116U)));
        int16x8_t s15 = vcombine_s16(
            vmovn_s32(vld1q_s32(bias + hidden + 120U)),
            vmovn_s32(vld1q_s32(bias + hidden + 124U)));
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
        int16x8_t s0 = vcombine_s16(
            vmovn_s32(vld1q_s32(bias + hidden)),
            vmovn_s32(vld1q_s32(bias + hidden + 4U)));
        int16x8_t s1 = vcombine_s16(
            vmovn_s32(vld1q_s32(bias + hidden + 8U)),
            vmovn_s32(vld1q_s32(bias + hidden + 12U)));
        int16x8_t s2 = vcombine_s16(
            vmovn_s32(vld1q_s32(bias + hidden + 16U)),
            vmovn_s32(vld1q_s32(bias + hidden + 20U)));
        int16x8_t s3 = vcombine_s16(
            vmovn_s32(vld1q_s32(bias + hidden + 24U)),
            vmovn_s32(vld1q_s32(bias + hidden + 28U)));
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
        int16x8_t s0 = vcombine_s16(
            vmovn_s32(vld1q_s32(bias + hidden)),
            vmovn_s32(vld1q_s32(bias + hidden + 4U)));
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
        std::int16_t acc = static_cast<std::int16_t>(bias[hidden]);
        for (std::size_t i = 0; i < active_n; ++i) {
            acc = static_cast<std::int16_t>(acc + feat_rows[i][hidden]);
        }
        dst[hidden] = acc;
    }
}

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
    accumulate_hidden_sparse_scalar(network, active, hidden_sums);
#if KOI_NNUE_COMPILED_NEON
    if (use_simd) {
        return finish_inference_v4_neon(network, hidden_sums, bucket, accumulator);
    }
#else
    (void)use_simd;
#endif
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
    accumulate_hidden_sparse_scalar(network, own_active, own_sums);
    accumulate_hidden_sparse_scalar(network, opp_active, opp_sums);
#if KOI_NNUE_COMPILED_NEON
    if (use_simd) {
        return finish_inference_v4_dual_neon(network, own_sums, opp_sums, bucket, accumulator);
    }
#else
    (void)use_simd;
#endif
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
    {
        accumulate_hidden_sparse_scalar(network, own_active, own_sums);
        accumulate_hidden_sparse_scalar(network, opp_active, opp_sums);
    }
    return dispatch_finish_inference_v9_t<std::int32_t, true>(
        network, own_sums, opp_sums, bucket, accumulator, use_avx2, use_simd);
}

// v10/v11/v12 inference (`halfka-hm-v2` + bucketed SCReLU residual head):
// v10 extends v9's exact dual-perspective SCReLU linear skip (`2*H -> 1`) with
// a quantized bucketed residual head (`2*H SCReLU -> L1 SCReLU -> 1`).
// v11 adds a second bucketed dual-activation residual layer consuming
// `[SCReLU(L1), CReLU(L1)]` (both scaled to `qa^2 / 512` in `[0, 127]`) into
// `L2 SCReLU -> 1`, accumulated into `res_dot` at the exact same `qa^2 * qb`
// scale. v12 replaces per-neuron SCReLU (`2*H` inputs) with pairwise CReLU
// multiplication (`a_i * a_{i + H/2}` per perspective, `H` head inputs) while
// keeping the exact same `qa^2 / 512` quantization and dual-L2 residual head.
// Inputs `x_q` and `l2_in` stay in `[0, 127]` (valid as both signed int8
// and unsigned uint8), so AVX2 `_mm256_maddubs_epi16` never saturates
// (`2 * 127 * 128 = 32512 <= 32767`) and NEON `SDOT` is exact.
[[nodiscard]] inline int scale_v10_output(const NnueNetwork& network,
                                          const std::size_t bucket,
                                          const std::int64_t skip_dot,
                                          const std::int64_t res_dot) noexcept {
    const std::int64_t total =
        static_cast<std::int64_t>(network.bottleneck_bias[bucket]) + skip_dot + res_dot;
    const std::int64_t denom =
        static_cast<std::int64_t>(network.qa) * network.qa * network.qb;
    return clamp_score((total * static_cast<std::int64_t>(network.eval_scale)) / denom);
}

inline void accumulate_psqt_sparse(const NnueNetwork& network,
                                   const std::span<const std::uint16_t> active,
                                   std::int32_t* const dst) noexcept {
    static_assert(kKoiNnueOutputBucketCount == 8U);
    for (std::size_t b = 0; b < kKoiNnueOutputBucketCount; ++b) {
        dst[b] = 0;
    }
    const std::int16_t* const psqt = network.psqt_weights.data();
    const std::size_t total = network.psqt_weights.size();
    for (const std::uint16_t feature : active) {
        const std::size_t offset = static_cast<std::size_t>(feature) * kKoiNnueOutputBucketCount;
        if (offset + kKoiNnueOutputBucketCount > total) {
            continue;
        }
        const std::int16_t* const row = psqt + offset;
        for (std::size_t b = 0; b < kKoiNnueOutputBucketCount; ++b) {
            dst[b] += static_cast<std::int32_t>(row[b]);
        }
    }
}

[[nodiscard]] inline int apply_psqt_score(const int nn_score,
                                          const std::int32_t* const own_psqt,
                                          const std::int32_t* const opp_psqt,
                                          const std::size_t bucket) noexcept {
    const std::int64_t diff =
        static_cast<std::int64_t>(own_psqt[bucket]) - static_cast<std::int64_t>(opp_psqt[bucket]);
    const std::int64_t psqt_cp = diff / (2 * static_cast<std::int64_t>(kKoiNnuePsqtQuantScale));
    return clamp_score(static_cast<std::int64_t>(nn_score) + psqt_cp);
}

inline void build_v11_dual_l2_inputs(const std::size_t l1_units,
                                     const std::uint32_t qa,
                                     const std::int32_t* const c_vals,
                                     std::int8_t* const l2_in) noexcept {
    for (std::size_t u = 0; u < l1_units; ++u) {
        const std::uint32_t cu = static_cast<std::uint32_t>(c_vals[u]);
        l2_in[u] = static_cast<std::int8_t>((cu * cu) >> 9U);
        l2_in[l1_units + u] = static_cast<std::int8_t>((cu * qa) >> 9U);
    }
}

[[nodiscard]] inline std::int64_t finish_v11_dual_l2_scalar(
    const NnueNetwork& network,
    const std::size_t bucket,
    const std::size_t l1_units,
    const std::int32_t* const c_vals) noexcept {
    const std::size_t l2_units = halfka_v11_l2_units(network.manifest);
    const std::size_t two_l1 = 2U * l1_units;
    const std::int64_t qa = static_cast<std::int64_t>(network.qa);
    const std::int64_t denom_l2 = qa * static_cast<std::int64_t>(network.qb);
    const bool fast_qa255_qb64 = network.qa == 255U && network.qb == 64U;

    alignas(32) std::int8_t l2_in[2U * kKoiNnueMaximumL1Units];
    build_v11_dual_l2_inputs(l1_units, static_cast<std::uint32_t>(network.qa), c_vals, l2_in);

    const std::int8_t* const l2_w_bucket =
        network.l2_weights.data() + bucket * l2_units * two_l1;
    const std::int32_t* const l2_b_bucket =
        network.l2_bias.data() + bucket * l2_units;
    const std::int16_t* const res2_w_bucket =
        network.res2_out_weights.data() + bucket * l2_units;
    std::int64_t res2_dot = 0;
    for (std::size_t v = 0; v < l2_units; ++v) {
        const std::int8_t* const row = l2_w_bucket + v * two_l1;
        std::int64_t acc = l2_b_bucket[v];
        for (std::size_t k = 0; k < two_l1; ++k) {
            acc += static_cast<std::int64_t>(l2_in[k]) * row[k];
        }
        if (acc > 0) {
            const std::int64_t c2 = fast_qa255_qb64
                ? std::min<std::int64_t>((acc * 8) / 255, 255)
                : std::min<std::int64_t>((acc * 512) / denom_l2, qa);
            res2_dot += c2 * c2 * static_cast<std::int64_t>(res2_w_bucket[v]);
        }
    }
    return res2_dot;
}

#if KOI_NNUE_COMPILED_NEON
[[nodiscard]] inline std::int64_t finish_v11_dual_l2_neon(
    const NnueNetwork& network,
    const std::size_t bucket,
    const std::size_t l1_units,
    const std::int32_t* const c_vals) noexcept {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    if ((l1_units & 7U) == 0U && l1_units <= kKoiNnueMaximumL1Units) {
        const std::size_t l2_units = halfka_v11_l2_units(network.manifest);
        const std::size_t two_l1 = 2U * l1_units;
        const std::int64_t qa = static_cast<std::int64_t>(network.qa);
        const std::int64_t denom_l2 = qa * static_cast<std::int64_t>(network.qb);
        const bool fast_qa255_qb64 = network.qa == 255U && network.qb == 64U;

        alignas(16) std::int8_t l2_in[2U * kKoiNnueMaximumL1Units];
        build_v11_dual_l2_inputs(l1_units, static_cast<std::uint32_t>(network.qa), c_vals, l2_in);

        const int32x4_t zero = vdupq_n_s32(0);
        const std::int8_t* const l2_w_bucket =
            network.l2_weights.data() + bucket * l2_units * two_l1;
        const std::int32_t* const l2_b_bucket =
            network.l2_bias.data() + bucket * l2_units;
        const std::int16_t* const res2_w_bucket =
            network.res2_out_weights.data() + bucket * l2_units;
        std::int64_t res2_dot = 0;

        std::size_t v = 0;
        for (; v + 4U <= l2_units; v += 4U) {
            const std::int8_t* const w0 = l2_w_bucket + (v + 0U) * two_l1;
            const std::int8_t* const w1 = l2_w_bucket + (v + 1U) * two_l1;
            const std::int8_t* const w2 = l2_w_bucket + (v + 2U) * two_l1;
            const std::int8_t* const w3 = l2_w_bucket + (v + 3U) * two_l1;
            int32x4_t s0 = zero;
            int32x4_t s1 = zero;
            int32x4_t s2 = zero;
            int32x4_t s3 = zero;
            for (std::size_t k = 0; k < two_l1; k += 16U) {
                const int8x16_t in_k = vld1q_s8(l2_in + k);
                s0 = vdotq_s32(s0, in_k, vld1q_s8(w0 + k));
                s1 = vdotq_s32(s1, in_k, vld1q_s8(w1 + k));
                s2 = vdotq_s32(s2, in_k, vld1q_s8(w2 + k));
                s3 = vdotq_s32(s3, in_k, vld1q_s8(w3 + k));
            }
            const int32x4_t sums = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
            alignas(16) std::int32_t d[4];
            vst1q_s32(d, sums);
            for (std::size_t j = 0; j < 4U; ++j) {
                const std::int64_t acc = static_cast<std::int64_t>(l2_b_bucket[v + j]) + d[j];
                const std::int64_t pos = acc > 0 ? acc : 0;
                const std::int64_t c2 = fast_qa255_qb64
                    ? std::min<std::int64_t>((pos * 8) / 255, 255)
                    : std::min<std::int64_t>((pos * 512) / denom_l2, qa);
                res2_dot += c2 * c2 * static_cast<std::int64_t>(res2_w_bucket[v + j]);
            }
        }
        for (; v < l2_units; ++v) {
            const std::int8_t* const row = l2_w_bucket + v * two_l1;
            std::int64_t acc = l2_b_bucket[v];
            for (std::size_t k = 0; k < two_l1; ++k) {
                acc += static_cast<std::int64_t>(l2_in[k]) * row[k];
            }
            if (acc > 0) {
                const std::int64_t c2 = fast_qa255_qb64
                    ? std::min<std::int64_t>((acc * 8) / 255, 255)
                    : std::min<std::int64_t>((acc * 512) / denom_l2, qa);
                res2_dot += c2 * c2 * static_cast<std::int64_t>(res2_w_bucket[v]);
            }
        }
        return res2_dot;
    }
#endif
    return finish_v11_dual_l2_scalar(network, bucket, l1_units, c_vals);
}
#endif

#if KOI_NNUE_COMPILED_AVX2
[[nodiscard]] inline std::int64_t finish_v11_dual_l2_avx2(
    const NnueNetwork& network,
    const std::size_t bucket,
    const std::size_t l1_units,
    const std::int32_t* const c_vals) noexcept {
    if ((l1_units & 7U) == 0U && l1_units <= kKoiNnueMaximumL1Units) {
        const std::size_t l2_units = halfka_v11_l2_units(network.manifest);
        const std::size_t two_l1 = 2U * l1_units;
        const std::int64_t qa = static_cast<std::int64_t>(network.qa);
        const std::int64_t denom_l2 = qa * static_cast<std::int64_t>(network.qb);
        const bool fast_qa255_qb64 = network.qa == 255U && network.qb == 64U;

        alignas(32) std::int8_t l2_in[2U * kKoiNnueMaximumL1Units];
        build_v11_dual_l2_inputs(l1_units, static_cast<std::uint32_t>(network.qa), c_vals, l2_in);

        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m128i ones16_128 = _mm_set1_epi16(1);
        const std::int8_t* const l2_w_bucket =
            network.l2_weights.data() + bucket * l2_units * two_l1;
        const std::int32_t* const l2_b_bucket =
            network.l2_bias.data() + bucket * l2_units;
        const std::int16_t* const res2_w_bucket =
            network.res2_out_weights.data() + bucket * l2_units;
        std::int64_t res2_dot = 0;

        for (std::size_t v = 0; v < l2_units; ++v) {
            const std::int8_t* const row = l2_w_bucket + v * two_l1;
            __m256i sum256 = _mm256_setzero_si256();
            std::size_t k = 0;
            for (; k + 32U <= two_l1; k += 32U) {
                const __m256i vx = _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(l2_in + k));
                const __m256i vw = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(row + k));
                sum256 = _mm256_add_epi32(
                    sum256, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, vw), ones16));
            }
            __m128i s128 = _mm_add_epi32(
                _mm256_castsi256_si128(sum256), _mm256_extracti128_si256(sum256, 1));
            if (k + 16U <= two_l1) {
                const __m128i vx = _mm_load_si128(
                    reinterpret_cast<const __m128i*>(l2_in + k));
                const __m128i vw = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(row + k));
                s128 = _mm_add_epi32(
                    s128, _mm_madd_epi16(_mm_maddubs_epi16(vx, vw), ones16_128));
            }
            s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
            s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(2, 3, 0, 1)));
            const std::int64_t acc =
                static_cast<std::int64_t>(l2_b_bucket[v]) + _mm_cvtsi128_si32(s128);
            const std::int64_t pos = acc > 0 ? acc : 0;
            const std::int64_t c2 = fast_qa255_qb64
                ? std::min<std::int64_t>((pos * 8) / 255, 255)
                : std::min<std::int64_t>((pos * 512) / denom_l2, qa);
            res2_dot += c2 * c2 * static_cast<std::int64_t>(res2_w_bucket[v]);
        }
        return res2_dot;
    }
    return finish_v11_dual_l2_scalar(network, bucket, l1_units, c_vals);
}
#endif

template <typename SumT, bool WriteAccumulator = true>
[[nodiscard]] int finish_inference_v10_scalar_t(const NnueNetwork& network,
                                                std::span<const SumT> own_sums,
                                                std::span<const SumT> opp_sums,
                                                const std::size_t bucket,
                                                NnueAccumulator& accumulator) noexcept {
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    const bool is_pairwise = is_halfka_hm_v12(network.manifest);
    const std::size_t head_in = is_pairwise ? hidden_units : (2U * hidden_units);
    const std::size_t persp_out = head_in / 2U;
    const std::size_t l1_units = halfka_hm_l1_units(network.manifest);
    const bool has_v11_l2 = uses_halfka_hm_v11_l2(network.manifest);
    const std::int32_t qa = static_cast<std::int32_t>(network.qa);
    const std::int64_t denom_l1 = static_cast<std::int64_t>(network.qa) * network.qb;
    const auto* const own_skip = network.bottleneck_weights.data() + bucket * head_in;
    const auto* const opp_skip = own_skip + persp_out;

    std::array<std::int8_t, 2048> x_q_stack{};
    std::vector<std::int8_t> x_q_heap;
    std::int8_t* x_q = x_q_stack.data();
    if (head_in > x_q_stack.size()) {
        x_q_heap.resize(head_in);
        x_q = x_q_heap.data();
    }

    std::int64_t skip_dot = 0;
    if (is_pairwise) {
        for (std::size_t i = 0; i < persp_out; ++i) {
            const std::int32_t a = std::clamp<std::int32_t>(own_sums[i], 0, qa);
            const std::int32_t b = std::clamp<std::int32_t>(own_sums[i + persp_out], 0, qa);
            if constexpr (WriteAccumulator) {
                accumulator.values[i] = static_cast<std::int16_t>(a);
                accumulator.values[i + persp_out] = static_cast<std::int16_t>(b);
            }
            const std::uint32_t prod =
                static_cast<std::uint32_t>(a) * static_cast<std::uint32_t>(b);
            skip_dot += static_cast<std::int64_t>(prod) * own_skip[i];
            x_q[i] = static_cast<std::int8_t>(prod >> 9U);
        }
        for (std::size_t i = 0; i < persp_out; ++i) {
            const std::int32_t a = std::clamp<std::int32_t>(opp_sums[i], 0, qa);
            const std::int32_t b = std::clamp<std::int32_t>(opp_sums[i + persp_out], 0, qa);
            if constexpr (WriteAccumulator) {
                accumulator.values[hidden_units + i] = static_cast<std::int16_t>(a);
                accumulator.values[hidden_units + i + persp_out] = static_cast<std::int16_t>(b);
            }
            const std::uint32_t prod =
                static_cast<std::uint32_t>(a) * static_cast<std::uint32_t>(b);
            skip_dot += static_cast<std::int64_t>(prod) * opp_skip[i];
            x_q[persp_out + i] = static_cast<std::int8_t>(prod >> 9U);
        }
    } else {
        for (std::size_t i = 0; i < hidden_units; ++i) {
            const std::int32_t a = std::clamp<std::int32_t>(own_sums[i], 0, qa);
            if constexpr (WriteAccumulator) {
                accumulator.values[i] = static_cast<std::int16_t>(a);
            }
            const std::uint32_t a_sq =
                static_cast<std::uint32_t>(a) * static_cast<std::uint32_t>(a);
            skip_dot += static_cast<std::int64_t>(a_sq) * own_skip[i];
            x_q[i] = static_cast<std::int8_t>(a_sq >> 9U);
        }
        for (std::size_t i = 0; i < hidden_units; ++i) {
            const std::int32_t a = std::clamp<std::int32_t>(opp_sums[i], 0, qa);
            if constexpr (WriteAccumulator) {
                accumulator.values[i + hidden_units] = static_cast<std::int16_t>(a);
            }
            const std::uint32_t a_sq =
                static_cast<std::uint32_t>(a) * static_cast<std::uint32_t>(a);
            skip_dot += static_cast<std::int64_t>(a_sq) * opp_skip[i];
            x_q[i + hidden_units] = static_cast<std::int8_t>(a_sq >> 9U);
        }
    }

    const std::int8_t* const l1_w_bucket =
        network.l1_weights.data() + bucket * l1_units * head_in;
    const std::int32_t* const l1_b_bucket =
        network.l1_bias.data() + bucket * l1_units;
    const std::int16_t* const res_w_bucket =
        network.res_out_weights.data() + bucket * l1_units;
    std::array<std::int32_t, kKoiNnueMaximumL1Units> c_vals{};
    std::int64_t res_dot = 0;
    for (std::size_t u = 0; u < l1_units; ++u) {
        const std::int8_t* const row = l1_w_bucket + u * head_in;
        std::int64_t l1_acc = l1_b_bucket[u];
        for (std::size_t k = 0; k < head_in; ++k) {
            l1_acc += static_cast<std::int64_t>(x_q[k]) * row[k];
        }
        if (l1_acc > 0) {
            const std::int64_t c = std::min<std::int64_t>(
                (l1_acc * 512) / denom_l1, static_cast<std::int64_t>(qa));
            c_vals[u] = static_cast<std::int32_t>(c);
            res_dot += c * c * static_cast<std::int64_t>(res_w_bucket[u]);
        }
    }
    if (has_v11_l2) {
        res_dot += finish_v11_dual_l2_scalar(network, bucket, l1_units, c_vals.data());
    }
    return scale_v10_output(network, bucket, skip_dot, res_dot);
}

template <std::size_t L1Units, int SimdMode = 0>
[[nodiscard]] inline std::int64_t finish_v10_l1_dots(
    const NnueNetwork& network,
    const std::size_t bucket,
    const std::int32_t* const dots) noexcept {
    const std::int32_t* const l1_b = network.l1_bias.data() + bucket * L1Units;
    const std::int16_t* const res_w = network.res_out_weights.data() + bucket * L1Units;
    std::int32_t c_vals[L1Units];
    std::int64_t res_dot = 0;
    if (network.qa == 255U && network.qb == 64U) {
        for (std::size_t u = 0; u < L1Units; ++u) {
            const std::int64_t acc = static_cast<std::int64_t>(l1_b[u]) + dots[u];
            const std::int64_t pos = acc > 0 ? acc : 0;
            const std::int64_t c = std::min<std::int64_t>((pos * 8) / 255, 255);
            c_vals[u] = static_cast<std::int32_t>(c);
            res_dot += c * c * static_cast<std::int64_t>(res_w[u]);
        }
    } else {
        const std::int64_t qa = static_cast<std::int64_t>(network.qa);
        const std::int64_t denom_l1 = qa * static_cast<std::int64_t>(network.qb);
        for (std::size_t u = 0; u < L1Units; ++u) {
            const std::int64_t acc = static_cast<std::int64_t>(l1_b[u]) + dots[u];
            const std::int64_t pos = acc > 0 ? acc : 0;
            const std::int64_t c = std::min<std::int64_t>((pos * 512) / denom_l1, qa);
            c_vals[u] = static_cast<std::int32_t>(c);
            res_dot += c * c * static_cast<std::int64_t>(res_w[u]);
        }
    }
    if (uses_halfka_hm_v11_l2(network.manifest)) {
#if KOI_NNUE_COMPILED_NEON
        if constexpr (SimdMode == 1) {
            res_dot += finish_v11_dual_l2_neon(network, bucket, L1Units, c_vals);
            return res_dot;
        }
#endif
#if KOI_NNUE_COMPILED_AVX2
        if constexpr (SimdMode == 2) {
            res_dot += finish_v11_dual_l2_avx2(network, bucket, L1Units, c_vals);
            return res_dot;
        }
#endif
        res_dot += finish_v11_dual_l2_scalar(network, bucket, L1Units, c_vals);
    }
    return res_dot;
}

template <int SimdMode = 0>
[[nodiscard]] inline std::int64_t finish_v10_l1_16_dots(
    const NnueNetwork& network,
    const std::size_t bucket,
    const std::int32_t* const dots) noexcept {
    return finish_v10_l1_dots<16U, SimdMode>(network, bucket, dots);
}

#if KOI_NNUE_COMPILED_NEON
#if defined(__clang__) || defined(__GNUC__)
#define KOI_V10_NEON_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define KOI_V10_NEON_ALWAYS_INLINE inline
#endif

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
// Branchless exact SCReLU activation + int64 dot product for 16 units at QA=255, QB=64:
// Since max |dot| <= 8.32M << 2^30, saturating add `vqaddq_s32(bias, d)` matches int64
// for every possible int32 bias. Clamping `pos` to [0, 8129] bounds `x = pos * 8` to
// [0, 65032] (uint16), where `((x + 1) + ((x + 1) >> 8)) >> 8` equals `min((pos * 8) / 255, 255)`
// identically for every integer.
[[nodiscard]] KOI_V10_NEON_ALWAYS_INLINE std::int64_t activate_16_qa255_qb64_neon(
    const int32x4_t d0,
    const int32x4_t d1,
    const int32x4_t d2,
    const int32x4_t d3,
    const std::int32_t* const bias,
    const std::int16_t* const out_w,
    uint16x8_t& c01,
    uint16x8_t& c23,
    uint16x8_t& csq01,
    uint16x8_t& csq23) noexcept {
    const int32x4_t zero32 = vdupq_n_s32(0);
    const int32x4_t cap32 = vdupq_n_s32(8129);
    const uint16x8_t one16 = vdupq_n_u16(1);

    const int32x4_t p0 = vminq_s32(vmaxq_s32(vqaddq_s32(vld1q_s32(bias + 0U), d0), zero32), cap32);
    const int32x4_t p1 = vminq_s32(vmaxq_s32(vqaddq_s32(vld1q_s32(bias + 4U), d1), zero32), cap32);
    const int32x4_t p2 = vminq_s32(vmaxq_s32(vqaddq_s32(vld1q_s32(bias + 8U), d2), zero32), cap32);
    const int32x4_t p3 = vminq_s32(vmaxq_s32(vqaddq_s32(vld1q_s32(bias + 12U), d3), zero32), cap32);

    const uint16x8_t p01 = vcombine_u16(
        vmovn_u32(vreinterpretq_u32_s32(p0)), vmovn_u32(vreinterpretq_u32_s32(p1)));
    const uint16x8_t p23 = vcombine_u16(
        vmovn_u32(vreinterpretq_u32_s32(p2)), vmovn_u32(vreinterpretq_u32_s32(p3)));

    const uint16x8_t y01 = vaddq_u16(vshlq_n_u16(p01, 3), one16);
    const uint16x8_t y23 = vaddq_u16(vshlq_n_u16(p23, 3), one16);
    c01 = vshrq_n_u16(vaddq_u16(y01, vshrq_n_u16(y01, 8)), 8);
    c23 = vshrq_n_u16(vaddq_u16(y23, vshrq_n_u16(y23, 8)), 8);

    csq01 = vmulq_u16(c01, c01);
    csq23 = vmulq_u16(c23, c23);

    const int16x8_t rw01 = vld1q_s16(out_w + 0U);
    const int16x8_t rw23 = vld1q_s16(out_w + 8U);

    const int32x4_t s0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(csq01)));
    const int32x4_t s1 = vreinterpretq_s32_u32(vmovl_high_u16(csq01));
    const int32x4_t s2 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(csq23)));
    const int32x4_t s3 = vreinterpretq_s32_u32(vmovl_high_u16(csq23));

    const int32x4_t w0 = vmovl_s16(vget_low_s16(rw01));
    const int32x4_t w1 = vmovl_high_s16(rw01);
    const int32x4_t w2 = vmovl_s16(vget_low_s16(rw23));
    const int32x4_t w3 = vmovl_high_s16(rw23);

    int64x2_t acc0 = vmull_s32(vget_low_s32(s0), vget_low_s32(w0));
    int64x2_t acc1 = vmull_high_s32(s0, w0);
    acc0 = vmlal_s32(acc0, vget_low_s32(s1), vget_low_s32(w1));
    acc1 = vmlal_high_s32(acc1, s1, w1);
    acc0 = vmlal_s32(acc0, vget_low_s32(s2), vget_low_s32(w2));
    acc1 = vmlal_high_s32(acc1, s2, w2);
    acc0 = vmlal_s32(acc0, vget_low_s32(s3), vget_low_s32(w3));
    acc1 = vmlal_high_s32(acc1, s3, w3);
    return static_cast<std::int64_t>(vaddvq_s64(vaddq_s64(acc0, acc1)));
}

[[nodiscard]] KOI_V10_NEON_ALWAYS_INLINE std::int64_t activate_8_qa255_qb64_neon(
    const int32x4_t d0,
    const int32x4_t d1,
    const std::int32_t* const bias,
    const std::int16_t* const out_w,
    uint16x8_t& c01,
    uint16x8_t& csq01) noexcept {
    const int32x4_t zero32 = vdupq_n_s32(0);
    const int32x4_t cap32 = vdupq_n_s32(8129);
    const uint16x8_t one16 = vdupq_n_u16(1);

    const int32x4_t p0 = vminq_s32(vmaxq_s32(vqaddq_s32(vld1q_s32(bias + 0U), d0), zero32), cap32);
    const int32x4_t p1 = vminq_s32(vmaxq_s32(vqaddq_s32(vld1q_s32(bias + 4U), d1), zero32), cap32);
    const uint16x8_t p01 = vcombine_u16(
        vmovn_u32(vreinterpretq_u32_s32(p0)), vmovn_u32(vreinterpretq_u32_s32(p1)));

    const uint16x8_t y01 = vaddq_u16(vshlq_n_u16(p01, 3), one16);
    c01 = vshrq_n_u16(vaddq_u16(y01, vshrq_n_u16(y01, 8)), 8);
    csq01 = vmulq_u16(c01, c01);

    const int16x8_t rw01 = vld1q_s16(out_w + 0U);
    const int32x4_t s0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(csq01)));
    const int32x4_t s1 = vreinterpretq_s32_u32(vmovl_high_u16(csq01));
    const int32x4_t w0 = vmovl_s16(vget_low_s16(rw01));
    const int32x4_t w1 = vmovl_high_s16(rw01);

    int64x2_t acc0 = vmull_s32(vget_low_s32(s0), vget_low_s32(w0));
    int64x2_t acc1 = vmull_high_s32(s0, w0);
    acc0 = vmlal_s32(acc0, vget_low_s32(s1), vget_low_s32(w1));
    acc1 = vmlal_high_s32(acc1, s1, w1);
    return static_cast<std::int64_t>(vaddvq_s64(vaddq_s64(acc0, acc1)));
}

template <std::size_t L2Units>
[[nodiscard]] KOI_V10_NEON_ALWAYS_INLINE std::int64_t finish_v11_dual_l2_transposed_neon(
    const NnueNetwork& network,
    const std::size_t bucket,
    const int8x16_t* const in_vecs,
    const std::size_t num_in_vecs) noexcept {
    static_assert(L2Units == 16U || L2Units == 24U || L2Units == 32U);
    constexpr std::size_t kVecs = L2Units / 4U;
    constexpr std::size_t kChunkBytes = L2Units * 4U;
    const std::size_t l2_chunks = num_in_vecs * 4U;
    const std::int8_t* wt =
        network.l2_weights_transposed.data() + bucket * l2_chunks * kChunkBytes;

    const int32x4_t zero = vdupq_n_s32(0);
    int32x4_t d[kVecs];
    for (std::size_t g = 0; g < kVecs; ++g) {
        d[g] = zero;
    }
    for (std::size_t v = 0; v < num_in_vecs; ++v, wt += 4U * kChunkBytes) {
        const int8x16_t in_v = in_vecs[v];
        for (std::size_t g = 0; g < kVecs; ++g) {
            d[g] = vdotq_laneq_s32(d[g], vld1q_s8(wt + 0U * kChunkBytes + g * 16U), in_v, 0);
        }
        for (std::size_t g = 0; g < kVecs; ++g) {
            d[g] = vdotq_laneq_s32(d[g], vld1q_s8(wt + 1U * kChunkBytes + g * 16U), in_v, 1);
        }
        for (std::size_t g = 0; g < kVecs; ++g) {
            d[g] = vdotq_laneq_s32(d[g], vld1q_s8(wt + 2U * kChunkBytes + g * 16U), in_v, 2);
        }
        for (std::size_t g = 0; g < kVecs; ++g) {
            d[g] = vdotq_laneq_s32(d[g], vld1q_s8(wt + 3U * kChunkBytes + g * 16U), in_v, 3);
        }
    }
    const std::int32_t* const l2_b = network.l2_bias.data() + bucket * L2Units;
    const std::int16_t* const res2_w = network.res2_out_weights.data() + bucket * L2Units;
    uint16x8_t c2_01{};
    uint16x8_t c2_23{};
    uint16x8_t c2sq_01{};
    uint16x8_t c2sq_23{};
    std::int64_t res2_dot = activate_16_qa255_qb64_neon(
        d[0], d[1], d[2], d[3], l2_b, res2_w, c2_01, c2_23, c2sq_01, c2sq_23);
    if constexpr (L2Units == 24U) {
        res2_dot += activate_8_qa255_qb64_neon(
            d[4], d[5], l2_b + 16U, res2_w + 16U, c2_01, c2sq_01);
    } else if constexpr (L2Units == 32U) {
        res2_dot += activate_16_qa255_qb64_neon(
            d[4], d[5], d[6], d[7], l2_b + 16U, res2_w + 16U, c2_01, c2_23, c2sq_01, c2sq_23);
    }
    return res2_dot;
}

[[nodiscard]] KOI_V10_NEON_ALWAYS_INLINE std::int64_t finish_v10_l1_16_dots_neon(
    const NnueNetwork& network,
    const std::size_t bucket,
    const int32x4_t d0,
    const int32x4_t d1,
    const int32x4_t d2,
    const int32x4_t d3) noexcept {
    if (network.qa == 255U && network.qb == 64U) {
        uint16x8_t c01{};
        uint16x8_t c23{};
        uint16x8_t csq01{};
        uint16x8_t csq23{};
        std::int64_t res_dot = activate_16_qa255_qb64_neon(
            d0, d1, d2, d3,
            network.l1_bias.data() + bucket * 16U,
            network.res_out_weights.data() + bucket * 16U,
            c01, c23, csq01, csq23);
        if (uses_halfka_hm_v11_l2(network.manifest)) {
            const std::size_t l2_units = halfka_v11_l2_units(network.manifest);
            if (l2_units == 16U && !network.l2_weights_transposed.empty()) {
                // Dual activation inputs: in0 = (c*c) >> 9, in1 = (c*255) >> 9 == sat_sub(c, 1) >> 1.
                const int8x16_t in0 = vreinterpretq_s8_u8(vshrq_n_u8(
                    vcombine_u8(vshrn_n_u16(csq01, 8), vshrn_n_u16(csq23, 8)), 1));
                const uint8x16_t c_u8 = vcombine_u8(vmovn_u16(c01), vmovn_u16(c23));
                const int8x16_t in1 = vreinterpretq_s8_u8(
                    vshrq_n_u8(vqsubq_u8(c_u8, vdupq_n_u8(1)), 1));

                const std::int8_t* const wt =
                    network.l2_weights_transposed.data() + bucket * (8U * 64U);
                const int32x4_t zero = vdupq_n_s32(0);
                int32x4_t a0 = vdotq_laneq_s32(zero, vld1q_s8(wt + 0U), in0, 0);
                int32x4_t a1 = vdotq_laneq_s32(zero, vld1q_s8(wt + 16U), in0, 0);
                int32x4_t a2 = vdotq_laneq_s32(zero, vld1q_s8(wt + 32U), in0, 0);
                int32x4_t a3 = vdotq_laneq_s32(zero, vld1q_s8(wt + 48U), in0, 0);

                int32x4_t b0 = vdotq_laneq_s32(zero, vld1q_s8(wt + 256U), in1, 0);
                int32x4_t b1 = vdotq_laneq_s32(zero, vld1q_s8(wt + 272U), in1, 0);
                int32x4_t b2 = vdotq_laneq_s32(zero, vld1q_s8(wt + 288U), in1, 0);
                int32x4_t b3 = vdotq_laneq_s32(zero, vld1q_s8(wt + 304U), in1, 0);

                a0 = vdotq_laneq_s32(a0, vld1q_s8(wt + 64U), in0, 1);
                a1 = vdotq_laneq_s32(a1, vld1q_s8(wt + 80U), in0, 1);
                a2 = vdotq_laneq_s32(a2, vld1q_s8(wt + 96U), in0, 1);
                a3 = vdotq_laneq_s32(a3, vld1q_s8(wt + 112U), in0, 1);

                b0 = vdotq_laneq_s32(b0, vld1q_s8(wt + 320U), in1, 1);
                b1 = vdotq_laneq_s32(b1, vld1q_s8(wt + 336U), in1, 1);
                b2 = vdotq_laneq_s32(b2, vld1q_s8(wt + 352U), in1, 1);
                b3 = vdotq_laneq_s32(b3, vld1q_s8(wt + 368U), in1, 1);

                a0 = vdotq_laneq_s32(a0, vld1q_s8(wt + 128U), in0, 2);
                a1 = vdotq_laneq_s32(a1, vld1q_s8(wt + 144U), in0, 2);
                a2 = vdotq_laneq_s32(a2, vld1q_s8(wt + 160U), in0, 2);
                a3 = vdotq_laneq_s32(a3, vld1q_s8(wt + 176U), in0, 2);

                b0 = vdotq_laneq_s32(b0, vld1q_s8(wt + 384U), in1, 2);
                b1 = vdotq_laneq_s32(b1, vld1q_s8(wt + 400U), in1, 2);
                b2 = vdotq_laneq_s32(b2, vld1q_s8(wt + 416U), in1, 2);
                b3 = vdotq_laneq_s32(b3, vld1q_s8(wt + 432U), in1, 2);

                a0 = vdotq_laneq_s32(a0, vld1q_s8(wt + 192U), in0, 3);
                a1 = vdotq_laneq_s32(a1, vld1q_s8(wt + 208U), in0, 3);
                a2 = vdotq_laneq_s32(a2, vld1q_s8(wt + 224U), in0, 3);
                a3 = vdotq_laneq_s32(a3, vld1q_s8(wt + 240U), in0, 3);

                b0 = vdotq_laneq_s32(b0, vld1q_s8(wt + 448U), in1, 3);
                b1 = vdotq_laneq_s32(b1, vld1q_s8(wt + 464U), in1, 3);
                b2 = vdotq_laneq_s32(b2, vld1q_s8(wt + 480U), in1, 3);
                b3 = vdotq_laneq_s32(b3, vld1q_s8(wt + 496U), in1, 3);

                uint16x8_t c2_01{};
                uint16x8_t c2_23{};
                uint16x8_t c2sq_01{};
                uint16x8_t c2sq_23{};
                res_dot += activate_16_qa255_qb64_neon(
                    vaddq_s32(a0, b0), vaddq_s32(a1, b1), vaddq_s32(a2, b2), vaddq_s32(a3, b3),
                    network.l2_bias.data() + bucket * 16U,
                    network.res2_out_weights.data() + bucket * 16U,
                    c2_01, c2_23, c2sq_01, c2sq_23);
                return res_dot;
            }
            if ((l2_units == 24U || l2_units == 32U) && !network.l2_weights_transposed.empty()) {
                const int8x16_t in0 = vreinterpretq_s8_u8(vshrq_n_u8(
                    vcombine_u8(vshrn_n_u16(csq01, 8), vshrn_n_u16(csq23, 8)), 1));
                const uint8x16_t c_u8 = vcombine_u8(vmovn_u16(c01), vmovn_u16(c23));
                const int8x16_t in1 = vreinterpretq_s8_u8(
                    vshrq_n_u8(vqsubq_u8(c_u8, vdupq_n_u8(1)), 1));
                const int8x16_t in_vecs[2] = {in0, in1};
                res_dot += l2_units == 24U
                    ? finish_v11_dual_l2_transposed_neon<24U>(network, bucket, in_vecs, 2U)
                    : finish_v11_dual_l2_transposed_neon<32U>(network, bucket, in_vecs, 2U);
                return res_dot;
            }
            alignas(16) std::int32_t c_vals[16];
            vst1q_s32(c_vals + 0U, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(c01))));
            vst1q_s32(c_vals + 4U, vreinterpretq_s32_u32(vmovl_high_u16(c01)));
            vst1q_s32(c_vals + 8U, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(c23))));
            vst1q_s32(c_vals + 12U, vreinterpretq_s32_u32(vmovl_high_u16(c23)));
            res_dot += finish_v11_dual_l2_neon(network, bucket, 16U, c_vals);
        }
        return res_dot;
    }
    alignas(16) std::int32_t dots[16];
    vst1q_s32(dots + 0U, d0);
    vst1q_s32(dots + 4U, d1);
    vst1q_s32(dots + 8U, d2);
    vst1q_s32(dots + 12U, d3);
    return finish_v10_l1_16_dots<1>(network, bucket, dots);
}

// Specialized v10 inference for H=256, L1=16 using transposed 4-byte-chunk
// L1 weights (`[bucket][chunk][unit][4]`) and 16 independent int32x4 SDOT
// accumulators to hide ARM64 SDOT latency with zero stack x_q traffic.
[[nodiscard]] KOI_V10_NEON_ALWAYS_INLINE int finish_inference_v10_256_l16_neon(
    const NnueNetwork& network,
    const std::int16_t* const own_sums,
    const std::int16_t* const opp_sums,
    const std::size_t bucket) noexcept {
    const int16x8_t zero_16 = vdupq_n_s16(0);
    const int16x8_t max_16 = vdupq_n_s16(static_cast<std::int16_t>(network.qa));
    const std::int8_t* const own_w = network.bottleneck_weights.data() + bucket * 512U;
    const std::int8_t* const opp_w = own_w + 256U;
    const std::int8_t* const l1_wt =
        network.l1_weights_transposed.data() + bucket * (128U * 64U);

    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    int32x4_t acc2 = vdupq_n_s32(0);
    int32x4_t acc3 = vdupq_n_s32(0);
    int32x4_t a0_l1 = vdupq_n_s32(0);
    int32x4_t a1_l1 = vdupq_n_s32(0);
    int32x4_t a2_l1 = vdupq_n_s32(0);
    int32x4_t a3_l1 = vdupq_n_s32(0);
    int32x4_t b0_l1 = vdupq_n_s32(0);
    int32x4_t b1_l1 = vdupq_n_s32(0);
    int32x4_t b2_l1 = vdupq_n_s32(0);
    int32x4_t b3_l1 = vdupq_n_s32(0);
    int32x4_t c0_l1 = vdupq_n_s32(0);
    int32x4_t c1_l1 = vdupq_n_s32(0);
    int32x4_t c2_l1 = vdupq_n_s32(0);
    int32x4_t c3_l1 = vdupq_n_s32(0);
    int32x4_t d0_l1 = vdupq_n_s32(0);
    int32x4_t d1_l1 = vdupq_n_s32(0);
    int32x4_t d2_l1 = vdupq_n_s32(0);
    int32x4_t d3_l1 = vdupq_n_s32(0);

    const auto run_persp = [&](const std::int16_t* const sums,
                               const std::int8_t* const skip_w,
                               const std::int8_t* wt) noexcept {
        for (std::size_t h = 0; h < 256U; h += 16U, wt += 256U) {
            const int16x8_t a0 =
                vminq_s16(vmaxq_s16(vld1q_s16(sums + h), zero_16), max_16);
            const int16x8_t a1 =
                vminq_s16(vmaxq_s16(vld1q_s16(sums + h + 8U), zero_16), max_16);
            const int8x16_t wb = vld1q_s8(skip_w + h);
            const int16x8_t aw0 = vmulq_s16(a0, vmovl_s8(vget_low_s8(wb)));
            const int16x8_t aw1 = vmulq_s16(a1, vmovl_high_s8(wb));
            acc0 = vmlal_s16(acc0, vget_low_s16(aw0), vget_low_s16(a0));
            acc1 = vmlal_high_s16(acc1, aw0, a0);
            acc2 = vmlal_s16(acc2, vget_low_s16(aw1), vget_low_s16(a1));
            acc3 = vmlal_high_s16(acc3, aw1, a1);

            const uint16x8_t u0 = vreinterpretq_u16_s16(a0);
            const uint16x8_t u1 = vreinterpretq_u16_s16(a1);
            const uint8x8_t q0 = vshrn_n_u16(vmulq_u16(u0, u0), 8);
            const uint8x8_t q1 = vshrn_n_u16(vmulq_u16(u1, u1), 8);
            const int8x16_t xq =
                vreinterpretq_s8_u8(vshrq_n_u8(vcombine_u8(q0, q1), 1));

            a0_l1 = vdotq_laneq_s32(a0_l1, vld1q_s8(wt + 0U), xq, 0);
            a1_l1 = vdotq_laneq_s32(a1_l1, vld1q_s8(wt + 16U), xq, 0);
            a2_l1 = vdotq_laneq_s32(a2_l1, vld1q_s8(wt + 32U), xq, 0);
            a3_l1 = vdotq_laneq_s32(a3_l1, vld1q_s8(wt + 48U), xq, 0);

            b0_l1 = vdotq_laneq_s32(b0_l1, vld1q_s8(wt + 64U), xq, 1);
            b1_l1 = vdotq_laneq_s32(b1_l1, vld1q_s8(wt + 80U), xq, 1);
            b2_l1 = vdotq_laneq_s32(b2_l1, vld1q_s8(wt + 96U), xq, 1);
            b3_l1 = vdotq_laneq_s32(b3_l1, vld1q_s8(wt + 112U), xq, 1);

            c0_l1 = vdotq_laneq_s32(c0_l1, vld1q_s8(wt + 128U), xq, 2);
            c1_l1 = vdotq_laneq_s32(c1_l1, vld1q_s8(wt + 144U), xq, 2);
            c2_l1 = vdotq_laneq_s32(c2_l1, vld1q_s8(wt + 160U), xq, 2);
            c3_l1 = vdotq_laneq_s32(c3_l1, vld1q_s8(wt + 176U), xq, 2);

            d0_l1 = vdotq_laneq_s32(d0_l1, vld1q_s8(wt + 192U), xq, 3);
            d1_l1 = vdotq_laneq_s32(d1_l1, vld1q_s8(wt + 208U), xq, 3);
            d2_l1 = vdotq_laneq_s32(d2_l1, vld1q_s8(wt + 224U), xq, 3);
            d3_l1 = vdotq_laneq_s32(d3_l1, vld1q_s8(wt + 240U), xq, 3);
        }
    };
    run_persp(own_sums, own_w, l1_wt);
    run_persp(opp_sums, opp_w, l1_wt + 64U * 64U);

    const std::int64_t skip_dot =
        static_cast<std::int64_t>(vaddlvq_s32(acc0)) +
        static_cast<std::int64_t>(vaddlvq_s32(acc1)) +
        static_cast<std::int64_t>(vaddlvq_s32(acc2)) +
        static_cast<std::int64_t>(vaddlvq_s32(acc3));
    const int32x4_t l1_d0 = vaddq_s32(vaddq_s32(a0_l1, b0_l1), vaddq_s32(c0_l1, d0_l1));
    const int32x4_t l1_d1 = vaddq_s32(vaddq_s32(a1_l1, b1_l1), vaddq_s32(c1_l1, d1_l1));
    const int32x4_t l1_d2 = vaddq_s32(vaddq_s32(a2_l1, b2_l1), vaddq_s32(c2_l1, d2_l1));
    const int32x4_t l1_d3 = vaddq_s32(vaddq_s32(a3_l1, b3_l1), vaddq_s32(c3_l1, d3_l1));
    return scale_v10_output(
        network, bucket, skip_dot,
        finish_v10_l1_16_dots_neon(network, bucket, l1_d0, l1_d1, l1_d2, l1_d3));
}

template <std::size_t L1Units>
[[nodiscard]] KOI_V10_NEON_ALWAYS_INLINE std::int64_t finish_v10_l1_wide_dots_neon(
    const NnueNetwork& network,
    const std::size_t bucket,
    const int32x4_t* const d) noexcept {
    static_assert(L1Units == 24U || L1Units == 32U);
    constexpr std::size_t kL1Vecs = L1Units / 4U;
    if (network.qa == 255U && network.qb == 64U) {
        const std::int32_t* const l1_b = network.l1_bias.data() + bucket * L1Units;
        const std::int16_t* const res_w = network.res_out_weights.data() + bucket * L1Units;
        uint16x8_t c01{};
        uint16x8_t c23{};
        uint16x8_t csq01{};
        uint16x8_t csq23{};
        std::int64_t res_dot = activate_16_qa255_qb64_neon(
            d[0], d[1], d[2], d[3], l1_b, res_w, c01, c23, csq01, csq23);

        uint16x8_t c45{};
        uint16x8_t c67{};
        uint16x8_t csq45{};
        uint16x8_t csq67{};
        if constexpr (L1Units == 24U) {
            res_dot += activate_8_qa255_qb64_neon(
                d[4], d[5], l1_b + 16U, res_w + 16U, c45, csq45);
        } else {
            res_dot += activate_16_qa255_qb64_neon(
                d[4], d[5], d[6], d[7], l1_b + 16U, res_w + 16U, c45, c67, csq45, csq67);
        }

        if (uses_halfka_hm_v11_l2(network.manifest)) {
            const std::size_t l2_units = halfka_v11_l2_units(network.manifest);
            if ((l2_units == 16U || l2_units == 24U || l2_units == 32U) &&
                !network.l2_weights_transposed.empty()) {
                const uint8x16_t one_u8 = vdupq_n_u8(1);
                const int8x16_t sc0 = vreinterpretq_s8_u8(vshrq_n_u8(
                    vcombine_u8(vshrn_n_u16(csq01, 8), vshrn_n_u16(csq23, 8)), 1));
                const uint8x16_t c0_u8 = vcombine_u8(vmovn_u16(c01), vmovn_u16(c23));
                const int8x16_t cr0 = vreinterpretq_s8_u8(
                    vshrq_n_u8(vqsubq_u8(c0_u8, one_u8), 1));
                if constexpr (L1Units == 24U) {
                    const int8x8_t sc1 = vreinterpret_s8_u8(
                        vshr_n_u8(vshrn_n_u16(csq45, 8), 1));
                    const int8x8_t cr1 = vreinterpret_s8_u8(
                        vshr_n_u8(vqsub_u8(vmovn_u16(c45), vdup_n_u8(1)), 1));
                    const int8x16_t in_vecs[3] = {
                        sc0,
                        vcombine_s8(sc1, vget_low_s8(cr0)),
                        vcombine_s8(vget_high_s8(cr0), cr1),
                    };
                    if (l2_units == 16U) {
                        res_dot += finish_v11_dual_l2_transposed_neon<16U>(
                            network, bucket, in_vecs, 3U);
                    } else if (l2_units == 24U) {
                        res_dot += finish_v11_dual_l2_transposed_neon<24U>(
                            network, bucket, in_vecs, 3U);
                    } else {
                        res_dot += finish_v11_dual_l2_transposed_neon<32U>(
                            network, bucket, in_vecs, 3U);
                    }
                } else {
                    const int8x16_t sc1 = vreinterpretq_s8_u8(vshrq_n_u8(
                        vcombine_u8(vshrn_n_u16(csq45, 8), vshrn_n_u16(csq67, 8)), 1));
                    const uint8x16_t c1_u8 = vcombine_u8(vmovn_u16(c45), vmovn_u16(c67));
                    const int8x16_t cr1 = vreinterpretq_s8_u8(
                        vshrq_n_u8(vqsubq_u8(c1_u8, one_u8), 1));
                    const int8x16_t in_vecs[4] = {sc0, sc1, cr0, cr1};
                    if (l2_units == 16U) {
                        res_dot += finish_v11_dual_l2_transposed_neon<16U>(
                            network, bucket, in_vecs, 4U);
                    } else if (l2_units == 24U) {
                        res_dot += finish_v11_dual_l2_transposed_neon<24U>(
                            network, bucket, in_vecs, 4U);
                    } else {
                        res_dot += finish_v11_dual_l2_transposed_neon<32U>(
                            network, bucket, in_vecs, 4U);
                    }
                }
                return res_dot;
            }
            alignas(16) std::int32_t c_vals[L1Units];
            vst1q_s32(c_vals + 0U, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(c01))));
            vst1q_s32(c_vals + 4U, vreinterpretq_s32_u32(vmovl_high_u16(c01)));
            vst1q_s32(c_vals + 8U, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(c23))));
            vst1q_s32(c_vals + 12U, vreinterpretq_s32_u32(vmovl_high_u16(c23)));
            vst1q_s32(c_vals + 16U, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(c45))));
            vst1q_s32(c_vals + 20U, vreinterpretq_s32_u32(vmovl_high_u16(c45)));
            if constexpr (L1Units == 32U) {
                vst1q_s32(c_vals + 24U, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(c67))));
                vst1q_s32(c_vals + 28U, vreinterpretq_s32_u32(vmovl_high_u16(c67)));
            }
            res_dot += finish_v11_dual_l2_neon(network, bucket, L1Units, c_vals);
        }
        return res_dot;
    }
    alignas(16) std::int32_t dots[L1Units];
    for (std::size_t g = 0; g < kL1Vecs; ++g) {
        vst1q_s32(dots + g * 4U, d[g]);
    }
    return finish_v10_l1_dots<L1Units, 1>(network, bucket, dots);
}

// Specialized fused v10/v11 inference for H=256 with wide L1 (24 or 32) using
// transposed 4-byte-chunk L1 weights and register-resident SDOT accumulators
// with zero x_q stack traffic. Kept out of line with a plain two-perspective
// loop (no capturing lambda) so Clang keeps all NEON accumulators in registers
// and never inflates the H=256 L1=16 fast path's icache footprint.
template <std::size_t L1Units>
[[nodiscard]]
#if defined(__clang__) || defined(__GNUC__)
__attribute__((noinline))
#endif
inline int finish_inference_v10_256_wide_neon(
    const NnueNetwork& network,
    const std::int16_t* const own_sums,
    const std::int16_t* const opp_sums,
    const std::size_t bucket) noexcept {
    static_assert(L1Units == 24U || L1Units == 32U);
    constexpr std::size_t kL1Vecs = L1Units / 4U;
    constexpr std::size_t kChunkBytes = L1Units * 4U;

    const int16x8_t zero_16 = vdupq_n_s16(0);
    const int16x8_t max_16 = vdupq_n_s16(static_cast<std::int16_t>(network.qa));
    const std::int8_t* const own_w = network.bottleneck_weights.data() + bucket * 512U;
    const std::int8_t* const l1_wt_base =
        network.l1_weights_transposed.data() + bucket * (128U * kChunkBytes);

    const int32x4_t zero = vdupq_n_s32(0);
    int32x4_t acc0 = zero;
    int32x4_t acc1 = zero;
    int32x4_t d0 = zero;
    int32x4_t d1 = zero;
    int32x4_t d2 = zero;
    int32x4_t d3 = zero;
    int32x4_t d4 = zero;
    int32x4_t d5 = zero;
    int32x4_t d6 = zero;
    int32x4_t d7 = zero;

    const std::int16_t* const persp_sums[2] = {own_sums, opp_sums};
    for (std::size_t persp = 0; persp < 2U; ++persp) {
        const std::int16_t* const sums = persp_sums[persp];
        const std::int8_t* const skip_w = own_w + persp * 256U;
        const std::int8_t* wt = l1_wt_base + persp * (64U * kChunkBytes);
        for (std::size_t h = 0; h < 256U; h += 16U, wt += 4U * kChunkBytes) {
            const int16x8_t a0 =
                vminq_s16(vmaxq_s16(vld1q_s16(sums + h), zero_16), max_16);
            const int16x8_t a1 =
                vminq_s16(vmaxq_s16(vld1q_s16(sums + h + 8U), zero_16), max_16);
            const int8x16_t wb = vld1q_s8(skip_w + h);
            const int16x8_t aw0 = vmulq_s16(a0, vmovl_s8(vget_low_s8(wb)));
            const int16x8_t aw1 = vmulq_s16(a1, vmovl_high_s8(wb));
            acc0 = vmlal_s16(acc0, vget_low_s16(aw0), vget_low_s16(a0));
            acc1 = vmlal_high_s16(acc1, aw0, a0);
            acc0 = vmlal_s16(acc0, vget_low_s16(aw1), vget_low_s16(a1));
            acc1 = vmlal_high_s16(acc1, aw1, a1);

            const uint16x8_t u0 = vreinterpretq_u16_s16(a0);
            const uint16x8_t u1 = vreinterpretq_u16_s16(a1);
            const uint8x8_t q0 = vshrn_n_u16(vmulq_u16(u0, u0), 8);
            const uint8x8_t q1 = vshrn_n_u16(vmulq_u16(u1, u1), 8);
            const int8x16_t xq =
                vreinterpretq_s8_u8(vshrq_n_u8(vcombine_u8(q0, q1), 1));

            const std::int8_t* const w0 = wt;
            d0 = vdotq_laneq_s32(d0, vld1q_s8(w0 + 0U), xq, 0);
            d1 = vdotq_laneq_s32(d1, vld1q_s8(w0 + 16U), xq, 0);
            d2 = vdotq_laneq_s32(d2, vld1q_s8(w0 + 32U), xq, 0);
            d3 = vdotq_laneq_s32(d3, vld1q_s8(w0 + 48U), xq, 0);
            d4 = vdotq_laneq_s32(d4, vld1q_s8(w0 + 64U), xq, 0);
            d5 = vdotq_laneq_s32(d5, vld1q_s8(w0 + 80U), xq, 0);
            if constexpr (L1Units == 32U) {
                d6 = vdotq_laneq_s32(d6, vld1q_s8(w0 + 96U), xq, 0);
                d7 = vdotq_laneq_s32(d7, vld1q_s8(w0 + 112U), xq, 0);
            }

            const std::int8_t* const w1 = wt + kChunkBytes;
            d0 = vdotq_laneq_s32(d0, vld1q_s8(w1 + 0U), xq, 1);
            d1 = vdotq_laneq_s32(d1, vld1q_s8(w1 + 16U), xq, 1);
            d2 = vdotq_laneq_s32(d2, vld1q_s8(w1 + 32U), xq, 1);
            d3 = vdotq_laneq_s32(d3, vld1q_s8(w1 + 48U), xq, 1);
            d4 = vdotq_laneq_s32(d4, vld1q_s8(w1 + 64U), xq, 1);
            d5 = vdotq_laneq_s32(d5, vld1q_s8(w1 + 80U), xq, 1);
            if constexpr (L1Units == 32U) {
                d6 = vdotq_laneq_s32(d6, vld1q_s8(w1 + 96U), xq, 1);
                d7 = vdotq_laneq_s32(d7, vld1q_s8(w1 + 112U), xq, 1);
            }

            const std::int8_t* const w2 = wt + 2U * kChunkBytes;
            d0 = vdotq_laneq_s32(d0, vld1q_s8(w2 + 0U), xq, 2);
            d1 = vdotq_laneq_s32(d1, vld1q_s8(w2 + 16U), xq, 2);
            d2 = vdotq_laneq_s32(d2, vld1q_s8(w2 + 32U), xq, 2);
            d3 = vdotq_laneq_s32(d3, vld1q_s8(w2 + 48U), xq, 2);
            d4 = vdotq_laneq_s32(d4, vld1q_s8(w2 + 64U), xq, 2);
            d5 = vdotq_laneq_s32(d5, vld1q_s8(w2 + 80U), xq, 2);
            if constexpr (L1Units == 32U) {
                d6 = vdotq_laneq_s32(d6, vld1q_s8(w2 + 96U), xq, 2);
                d7 = vdotq_laneq_s32(d7, vld1q_s8(w2 + 112U), xq, 2);
            }

            const std::int8_t* const w3 = wt + 3U * kChunkBytes;
            d0 = vdotq_laneq_s32(d0, vld1q_s8(w3 + 0U), xq, 3);
            d1 = vdotq_laneq_s32(d1, vld1q_s8(w3 + 16U), xq, 3);
            d2 = vdotq_laneq_s32(d2, vld1q_s8(w3 + 32U), xq, 3);
            d3 = vdotq_laneq_s32(d3, vld1q_s8(w3 + 48U), xq, 3);
            d4 = vdotq_laneq_s32(d4, vld1q_s8(w3 + 64U), xq, 3);
            d5 = vdotq_laneq_s32(d5, vld1q_s8(w3 + 80U), xq, 3);
            if constexpr (L1Units == 32U) {
                d6 = vdotq_laneq_s32(d6, vld1q_s8(w3 + 96U), xq, 3);
                d7 = vdotq_laneq_s32(d7, vld1q_s8(w3 + 112U), xq, 3);
            }
        }
    }

    const std::int64_t skip_dot =
        static_cast<std::int64_t>(vaddlvq_s32(acc0)) +
        static_cast<std::int64_t>(vaddlvq_s32(acc1));
    int32x4_t l1_d[kL1Vecs];
    l1_d[0] = d0;
    l1_d[1] = d1;
    l1_d[2] = d2;
    l1_d[3] = d3;
    l1_d[4] = d4;
    l1_d[5] = d5;
    if constexpr (L1Units == 32U) {
        l1_d[6] = d6;
        l1_d[7] = d7;
    }
    return scale_v10_output(
        network, bucket, skip_dot,
        finish_v10_l1_wide_dots_neon<L1Units>(network, bucket, l1_d));
}

// Specialized v12 pairwise inference for H=512 (256x2 pairwise -> 512 head
// inputs), L1=16 using transposed 4-byte-chunk L1 weights and 16 independent
// int32x4 SDOT accumulators with zero stack x_q traffic.
[[nodiscard]] KOI_V10_NEON_ALWAYS_INLINE int finish_inference_v12_512_l16_neon(
    const NnueNetwork& network,
    const std::int16_t* const own_sums,
    const std::int16_t* const opp_sums,
    const std::size_t bucket) noexcept {
    const int16x8_t zero_16 = vdupq_n_s16(0);
    const int16x8_t max_16 = vdupq_n_s16(static_cast<std::int16_t>(network.qa));
    const std::int8_t* const own_w = network.bottleneck_weights.data() + bucket * 512U;
    const std::int8_t* const opp_w = own_w + 256U;
    const std::int8_t* const l1_wt =
        network.l1_weights_transposed.data() + bucket * (128U * 64U);

    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    int32x4_t acc2 = vdupq_n_s32(0);
    int32x4_t acc3 = vdupq_n_s32(0);
    int32x4_t a0_l1 = vdupq_n_s32(0);
    int32x4_t a1_l1 = vdupq_n_s32(0);
    int32x4_t a2_l1 = vdupq_n_s32(0);
    int32x4_t a3_l1 = vdupq_n_s32(0);
    int32x4_t b0_l1 = vdupq_n_s32(0);
    int32x4_t b1_l1 = vdupq_n_s32(0);
    int32x4_t b2_l1 = vdupq_n_s32(0);
    int32x4_t b3_l1 = vdupq_n_s32(0);
    int32x4_t c0_l1 = vdupq_n_s32(0);
    int32x4_t c1_l1 = vdupq_n_s32(0);
    int32x4_t c2_l1 = vdupq_n_s32(0);
    int32x4_t c3_l1 = vdupq_n_s32(0);
    int32x4_t d0_l1 = vdupq_n_s32(0);
    int32x4_t d1_l1 = vdupq_n_s32(0);
    int32x4_t d2_l1 = vdupq_n_s32(0);
    int32x4_t d3_l1 = vdupq_n_s32(0);

    const auto run_persp = [&](const std::int16_t* const sums,
                               const std::int8_t* const skip_w,
                               const std::int8_t* wt) noexcept {
        for (std::size_t h = 0; h < 256U; h += 16U, wt += 256U) {
            const int16x8_t a0 =
                vminq_s16(vmaxq_s16(vld1q_s16(sums + h), zero_16), max_16);
            const int16x8_t a1 =
                vminq_s16(vmaxq_s16(vld1q_s16(sums + h + 8U), zero_16), max_16);
            const int16x8_t b0 =
                vminq_s16(vmaxq_s16(vld1q_s16(sums + 256U + h), zero_16), max_16);
            const int16x8_t b1 =
                vminq_s16(vmaxq_s16(vld1q_s16(sums + 256U + h + 8U), zero_16), max_16);
            const int8x16_t wb = vld1q_s8(skip_w + h);
            const int16x8_t aw0 = vmulq_s16(a0, vmovl_s8(vget_low_s8(wb)));
            const int16x8_t aw1 = vmulq_s16(a1, vmovl_high_s8(wb));
            acc0 = vmlal_s16(acc0, vget_low_s16(aw0), vget_low_s16(b0));
            acc1 = vmlal_high_s16(acc1, aw0, b0);
            acc2 = vmlal_s16(acc2, vget_low_s16(aw1), vget_low_s16(b1));
            acc3 = vmlal_high_s16(acc3, aw1, b1);

            const uint8x8_t q0 = vshrn_n_u16(
                vmulq_u16(vreinterpretq_u16_s16(a0), vreinterpretq_u16_s16(b0)), 8);
            const uint8x8_t q1 = vshrn_n_u16(
                vmulq_u16(vreinterpretq_u16_s16(a1), vreinterpretq_u16_s16(b1)), 8);
            const int8x16_t xq =
                vreinterpretq_s8_u8(vshrq_n_u8(vcombine_u8(q0, q1), 1));

            a0_l1 = vdotq_laneq_s32(a0_l1, vld1q_s8(wt + 0U), xq, 0);
            a1_l1 = vdotq_laneq_s32(a1_l1, vld1q_s8(wt + 16U), xq, 0);
            a2_l1 = vdotq_laneq_s32(a2_l1, vld1q_s8(wt + 32U), xq, 0);
            a3_l1 = vdotq_laneq_s32(a3_l1, vld1q_s8(wt + 48U), xq, 0);

            b0_l1 = vdotq_laneq_s32(b0_l1, vld1q_s8(wt + 64U), xq, 1);
            b1_l1 = vdotq_laneq_s32(b1_l1, vld1q_s8(wt + 80U), xq, 1);
            b2_l1 = vdotq_laneq_s32(b2_l1, vld1q_s8(wt + 96U), xq, 1);
            b3_l1 = vdotq_laneq_s32(b3_l1, vld1q_s8(wt + 112U), xq, 1);

            c0_l1 = vdotq_laneq_s32(c0_l1, vld1q_s8(wt + 128U), xq, 2);
            c1_l1 = vdotq_laneq_s32(c1_l1, vld1q_s8(wt + 144U), xq, 2);
            c2_l1 = vdotq_laneq_s32(c2_l1, vld1q_s8(wt + 160U), xq, 2);
            c3_l1 = vdotq_laneq_s32(c3_l1, vld1q_s8(wt + 176U), xq, 2);

            d0_l1 = vdotq_laneq_s32(d0_l1, vld1q_s8(wt + 192U), xq, 3);
            d1_l1 = vdotq_laneq_s32(d1_l1, vld1q_s8(wt + 208U), xq, 3);
            d2_l1 = vdotq_laneq_s32(d2_l1, vld1q_s8(wt + 224U), xq, 3);
            d3_l1 = vdotq_laneq_s32(d3_l1, vld1q_s8(wt + 240U), xq, 3);
        }
    };
    run_persp(own_sums, own_w, l1_wt);
    run_persp(opp_sums, opp_w, l1_wt + 64U * 64U);

    const std::int64_t skip_dot =
        static_cast<std::int64_t>(vaddlvq_s32(acc0)) +
        static_cast<std::int64_t>(vaddlvq_s32(acc1)) +
        static_cast<std::int64_t>(vaddlvq_s32(acc2)) +
        static_cast<std::int64_t>(vaddlvq_s32(acc3));
    const int32x4_t l1_d0 = vaddq_s32(vaddq_s32(a0_l1, b0_l1), vaddq_s32(c0_l1, d0_l1));
    const int32x4_t l1_d1 = vaddq_s32(vaddq_s32(a1_l1, b1_l1), vaddq_s32(c1_l1, d1_l1));
    const int32x4_t l1_d2 = vaddq_s32(vaddq_s32(a2_l1, b2_l1), vaddq_s32(c2_l1, d2_l1));
    const int32x4_t l1_d3 = vaddq_s32(vaddq_s32(a3_l1, b3_l1), vaddq_s32(c3_l1, d3_l1));
    return scale_v10_output(
        network, bucket, skip_dot,
        finish_v10_l1_16_dots_neon(network, bucket, l1_d0, l1_d1, l1_d2, l1_d3));
}
#endif

template <typename SumT, bool WriteAccumulator>
KOI_V10_NEON_ALWAYS_INLINE void accum_v10_persp_neon(
    const std::size_t hidden_units,
    const std::int32_t qa_i32,
    const int16x8_t zero_16,
    const int16x8_t max_16,
    const int32x4_t zero_32,
    const int32x4_t max_32,
    std::span<const SumT> sums,
    const std::int8_t* weights,
    std::span<std::int16_t> out_act,
    std::int8_t* out_xq,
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
        const uint16x8_t a_lo_u = vreinterpretq_u16_s16(a_lo);
        const uint16x8_t a_hi_u = vreinterpretq_u16_s16(a_hi);
        // vshrn_n_u16 accepts shifts in [1, 8]; shift by 8 while narrowing
        // (a*a <= 65025, so (a*a)>>8 <= 254 fits uint8) then shift right by 1
        // across all 16 bytes for exact (a*a)>>9 in [0, 127].
        const uint8x8_t xq_lo = vshrn_n_u16(vmulq_u16(a_lo_u, a_lo_u), 8);
        const uint8x8_t xq_hi = vshrn_n_u16(vmulq_u16(a_hi_u, a_hi_u), 8);
        const uint8x16_t xq_u8 = vshrq_n_u8(vcombine_u8(xq_lo, xq_hi), 1);
        vst1q_s8(out_xq + hidden, vreinterpretq_s8_u8(xq_u8));
    }
    for (; hidden < hidden_units; ++hidden) {
        const std::int32_t a = std::clamp<std::int32_t>(sums[hidden], 0, qa_i32);
        if constexpr (WriteAccumulator) {
            out_act[hidden] = static_cast<std::int16_t>(a);
        }
        const std::uint32_t a_sq =
            static_cast<std::uint32_t>(a) * static_cast<std::uint32_t>(a);
        acc_tail += static_cast<std::int64_t>(a_sq) * weights[hidden];
        out_xq[hidden] = static_cast<std::int8_t>(a_sq >> 9U);
    }
}

template <typename SumT, bool WriteAccumulator>
KOI_V10_NEON_ALWAYS_INLINE void accum_v12_persp_neon(
    const std::size_t half_units,
    const std::int32_t qa_i32,
    const int16x8_t zero_16,
    const int16x8_t max_16,
    const int32x4_t zero_32,
    const int32x4_t max_32,
    std::span<const SumT> sums,
    const std::int8_t* weights,
    std::span<std::int16_t> out_act,
    std::int8_t* out_xq,
    int32x4_t& acc0,
    int32x4_t& acc1,
    int32x4_t& acc2,
    int32x4_t& acc3,
    std::int64_t& acc_tail) noexcept {
    std::size_t i = 0;
    for (; i + 16U <= half_units; i += 16U) {
        int16x8_t a_lo;
        int16x8_t a_hi;
        int16x8_t b_lo;
        int16x8_t b_hi;
        if constexpr (std::is_same_v<SumT, std::int16_t>) {
            a_lo = vminq_s16(vmaxq_s16(vld1q_s16(sums.data() + i), zero_16), max_16);
            a_hi = vminq_s16(vmaxq_s16(vld1q_s16(sums.data() + i + 8U), zero_16), max_16);
            b_lo = vminq_s16(vmaxq_s16(vld1q_s16(sums.data() + half_units + i), zero_16), max_16);
            b_hi = vminq_s16(vmaxq_s16(vld1q_s16(sums.data() + half_units + i + 8U), zero_16), max_16);
        } else {
            const int32x4_t sa0 = vminq_s32(vmaxq_s32(vld1q_s32(sums.data() + i), zero_32), max_32);
            const int32x4_t sa1 = vminq_s32(vmaxq_s32(vld1q_s32(sums.data() + i + 4U), zero_32), max_32);
            const int32x4_t sa2 = vminq_s32(vmaxq_s32(vld1q_s32(sums.data() + i + 8U), zero_32), max_32);
            const int32x4_t sa3 = vminq_s32(vmaxq_s32(vld1q_s32(sums.data() + i + 12U), zero_32), max_32);
            a_lo = vcombine_s16(vqmovn_s32(sa0), vqmovn_s32(sa1));
            a_hi = vcombine_s16(vqmovn_s32(sa2), vqmovn_s32(sa3));
            const int32x4_t sb0 = vminq_s32(vmaxq_s32(vld1q_s32(sums.data() + half_units + i), zero_32), max_32);
            const int32x4_t sb1 = vminq_s32(vmaxq_s32(vld1q_s32(sums.data() + half_units + i + 4U), zero_32), max_32);
            const int32x4_t sb2 = vminq_s32(vmaxq_s32(vld1q_s32(sums.data() + half_units + i + 8U), zero_32), max_32);
            const int32x4_t sb3 = vminq_s32(vmaxq_s32(vld1q_s32(sums.data() + half_units + i + 12U), zero_32), max_32);
            b_lo = vcombine_s16(vqmovn_s32(sb0), vqmovn_s32(sb1));
            b_hi = vcombine_s16(vqmovn_s32(sb2), vqmovn_s32(sb3));
        }
        if constexpr (WriteAccumulator) {
            vst1q_s16(out_act.data() + i, a_lo);
            vst1q_s16(out_act.data() + i + 8U, a_hi);
            vst1q_s16(out_act.data() + half_units + i, b_lo);
            vst1q_s16(out_act.data() + half_units + i + 8U, b_hi);
        }
        const int8x16_t wb = vld1q_s8(weights + i);
        const int16x8_t w_lo = vmovl_s8(vget_low_s8(wb));
#if defined(__aarch64__)
        const int16x8_t w_hi = vmovl_high_s8(wb);
#else
        const int16x8_t w_hi = vmovl_s8(vget_high_s8(wb));
#endif
        const int16x8_t aw_lo = vmulq_s16(a_lo, w_lo);
        const int16x8_t aw_hi = vmulq_s16(a_hi, w_hi);
        acc0 = vmlal_s16(acc0, vget_low_s16(aw_lo), vget_low_s16(b_lo));
        acc2 = vmlal_s16(acc2, vget_low_s16(aw_hi), vget_low_s16(b_hi));
#if defined(__aarch64__)
        acc1 = vmlal_high_s16(acc1, aw_lo, b_lo);
        acc3 = vmlal_high_s16(acc3, aw_hi, b_hi);
#else
        acc1 = vmlal_s16(acc1, vget_high_s16(aw_lo), vget_high_s16(b_lo));
        acc3 = vmlal_s16(acc3, vget_high_s16(aw_hi), vget_high_s16(b_hi));
#endif
        const uint8x8_t xq_lo = vshrn_n_u16(
            vmulq_u16(vreinterpretq_u16_s16(a_lo), vreinterpretq_u16_s16(b_lo)), 8);
        const uint8x8_t xq_hi = vshrn_n_u16(
            vmulq_u16(vreinterpretq_u16_s16(a_hi), vreinterpretq_u16_s16(b_hi)), 8);
        const uint8x16_t xq_u8 = vshrq_n_u8(vcombine_u8(xq_lo, xq_hi), 1);
        vst1q_s8(out_xq + i, vreinterpretq_s8_u8(xq_u8));
    }
    for (; i < half_units; ++i) {
        const std::int32_t a = std::clamp<std::int32_t>(sums[i], 0, qa_i32);
        const std::int32_t b = std::clamp<std::int32_t>(sums[half_units + i], 0, qa_i32);
        if constexpr (WriteAccumulator) {
            out_act[i] = static_cast<std::int16_t>(a);
            out_act[half_units + i] = static_cast<std::int16_t>(b);
        }
        const std::uint32_t prod =
            static_cast<std::uint32_t>(a) * static_cast<std::uint32_t>(b);
        acc_tail += static_cast<std::int64_t>(prod) * weights[i];
        out_xq[i] = static_cast<std::int8_t>(prod >> 9U);
    }
}

template <typename SumT, bool WriteAccumulator = true>
[[nodiscard]] int finish_inference_v10_neon_t(const NnueNetwork& network,
                                              std::span<const SumT> own_sums,
                                              std::span<const SumT> opp_sums,
                                              const std::size_t bucket,
                                              NnueAccumulator& accumulator) noexcept {
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    const bool is_pairwise = is_halfka_hm_v12(network.manifest);
    const std::size_t head_in = is_pairwise ? hidden_units : (2U * hidden_units);
    const std::size_t persp_out = head_in / 2U;
    const std::size_t l1_units = halfka_hm_l1_units(network.manifest);
    const bool has_v11_l2 = uses_halfka_hm_v11_l2(network.manifest);
    const std::int32_t qa_i32 = static_cast<std::int32_t>(network.qa);
    const std::int64_t terms_per_lane =
        static_cast<std::int64_t>((head_in + 15U) / 16U);
    if (qa_i32 > 255 || head_in > 2048U ||
        terms_per_lane * qa_i32 * qa_i32 * 128 > std::numeric_limits<std::int32_t>::max()) {
        return finish_inference_v10_scalar_t<SumT, WriteAccumulator>(
            network, own_sums, opp_sums, bucket, accumulator);
    }

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    if constexpr (std::is_same_v<SumT, std::int16_t> && !WriteAccumulator) {
        if (!is_pairwise && hidden_units == 256U && !network.l1_weights_transposed.empty()) {
            if (l1_units == 16U) {
                return finish_inference_v10_256_l16_neon(
                    network, own_sums.data(), opp_sums.data(), bucket);
            }
            if (l1_units == 24U) {
                return finish_inference_v10_256_wide_neon<24U>(
                    network, own_sums.data(), opp_sums.data(), bucket);
            }
            if (l1_units == 32U) {
                return finish_inference_v10_256_wide_neon<32U>(
                    network, own_sums.data(), opp_sums.data(), bucket);
            }
        }
        if (is_pairwise && hidden_units == 512U && l1_units == 16U &&
            !network.l1_weights_transposed.empty()) {
            return finish_inference_v12_512_l16_neon(
                network, own_sums.data(), opp_sums.data(), bucket);
        }
    }
#endif
    alignas(16) std::int8_t x_q_buf[2048];
    const std::span<std::int8_t> x_q(x_q_buf, head_in);
    const std::int16_t qa_16 = static_cast<std::int16_t>(network.qa);
    const int16x8_t zero_16 = vdupq_n_s16(0);
    const int16x8_t max_16 = vdupq_n_s16(qa_16);
    const int32x4_t zero_32 = vdupq_n_s32(0);
    const int32x4_t max_32 = vdupq_n_s32(qa_i32);
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    int32x4_t acc2 = vdupq_n_s32(0);
    int32x4_t acc3 = vdupq_n_s32(0);
    std::int64_t acc_tail = 0;

    const std::int8_t* const own_weights =
        network.bottleneck_weights.data() + bucket * head_in;
    const std::int8_t* const opp_weights = own_weights + persp_out;
    std::span<std::int16_t> own_act;
    std::span<std::int16_t> opp_act;
    if constexpr (WriteAccumulator) {
        own_act = std::span<std::int16_t>(accumulator.values.data(), hidden_units);
        opp_act = std::span<std::int16_t>(accumulator.values.data() + hidden_units, hidden_units);
    }
    if (is_pairwise) {
        accum_v12_persp_neon<SumT, WriteAccumulator>(
            persp_out, qa_i32, zero_16, max_16, zero_32, max_32,
            own_sums, own_weights, own_act, x_q.data(), acc0, acc1, acc2, acc3, acc_tail);
        accum_v12_persp_neon<SumT, WriteAccumulator>(
            persp_out, qa_i32, zero_16, max_16, zero_32, max_32,
            opp_sums, opp_weights, opp_act, x_q.data() + persp_out,
            acc0, acc1, acc2, acc3, acc_tail);
    } else {
        accum_v10_persp_neon<SumT, WriteAccumulator>(
            hidden_units, qa_i32, zero_16, max_16, zero_32, max_32,
            own_sums, own_weights, own_act, x_q.data(), acc0, acc1, acc2, acc3, acc_tail);
        accum_v10_persp_neon<SumT, WriteAccumulator>(
            hidden_units, qa_i32, zero_16, max_16, zero_32, max_32,
            opp_sums, opp_weights, opp_act, x_q.data() + hidden_units,
            acc0, acc1, acc2, acc3, acc_tail);
    }

    const auto sum_lanes_64 = [](const int32x4_t v) noexcept -> std::int64_t {
#if defined(__aarch64__)
        return static_cast<std::int64_t>(vaddlvq_s32(v));
#else
        std::array<std::int32_t, 4> tmp{};
        vst1q_s32(tmp.data(), v);
        return static_cast<std::int64_t>(tmp[0]) + tmp[1] + tmp[2] + tmp[3];
#endif
    };
    const std::int64_t skip_dot =
        sum_lanes_64(acc0) + sum_lanes_64(acc1) +
        sum_lanes_64(acc2) + sum_lanes_64(acc3) + acc_tail;

    const std::int8_t* const l1_w_bucket =
        network.l1_weights.data() + bucket * l1_units * head_in;
    const std::int32_t* const l1_b_bucket =
        network.l1_bias.data() + bucket * l1_units;
    const std::int16_t* const res_w_bucket =
        network.res_out_weights.data() + bucket * l1_units;
    const std::int64_t denom_l1 = static_cast<std::int64_t>(network.qa) * network.qb;
    std::array<std::int32_t, kKoiNnueMaximumL1Units> c_vals{};
    std::int64_t res_dot = 0;

    const bool fast_qa255_qb64 = network.qa == 255U && network.qb == 64U;
    const auto finish_l1_unit = [&](const std::size_t row_idx,
                                    const std::int64_t l1_acc) noexcept {
        const std::int64_t pos = l1_acc > 0 ? l1_acc : 0;
        const std::int64_t c = fast_qa255_qb64
            ? std::min<std::int64_t>((pos * 8) / 255, 255)
            : std::min<std::int64_t>((pos * 512) / denom_l1, static_cast<std::int64_t>(qa_i32));
        c_vals[row_idx] = static_cast<std::int32_t>(c);
        res_dot += c * c * static_cast<std::int64_t>(res_w_bucket[row_idx]);
    };

    std::size_t u = 0;
    for (; u + 4U <= l1_units; u += 4U) {
        const std::int8_t* const r0 = l1_w_bucket + (u + 0U) * head_in;
        const std::int8_t* const r1 = l1_w_bucket + (u + 1U) * head_in;
        const std::int8_t* const r2 = l1_w_bucket + (u + 2U) * head_in;
        const std::int8_t* const r3 = l1_w_bucket + (u + 3U) * head_in;
        int32x4_t s0 = vdupq_n_s32(0);
        int32x4_t s1 = vdupq_n_s32(0);
        int32x4_t s2 = vdupq_n_s32(0);
        int32x4_t s3 = vdupq_n_s32(0);
        std::size_t k = 0;
#if defined(__ARM_FEATURE_DOTPROD)
        for (; k + 32U <= head_in; k += 32U) {
            const int8x16_t vx0 = vld1q_s8(x_q.data() + k);
            const int8x16_t vx1 = vld1q_s8(x_q.data() + k + 16U);
            s0 = vdotq_s32(s0, vx0, vld1q_s8(r0 + k));
            s1 = vdotq_s32(s1, vx0, vld1q_s8(r1 + k));
            s2 = vdotq_s32(s2, vx0, vld1q_s8(r2 + k));
            s3 = vdotq_s32(s3, vx0, vld1q_s8(r3 + k));
            s0 = vdotq_s32(s0, vx1, vld1q_s8(r0 + k + 16U));
            s1 = vdotq_s32(s1, vx1, vld1q_s8(r1 + k + 16U));
            s2 = vdotq_s32(s2, vx1, vld1q_s8(r2 + k + 16U));
            s3 = vdotq_s32(s3, vx1, vld1q_s8(r3 + k + 16U));
        }
        for (; k + 16U <= head_in; k += 16U) {
            const int8x16_t vx = vld1q_s8(x_q.data() + k);
            s0 = vdotq_s32(s0, vx, vld1q_s8(r0 + k));
            s1 = vdotq_s32(s1, vx, vld1q_s8(r1 + k));
            s2 = vdotq_s32(s2, vx, vld1q_s8(r2 + k));
            s3 = vdotq_s32(s3, vx, vld1q_s8(r3 + k));
        }
#else
        for (; k + 16U <= head_in; k += 16U) {
            const int8x16_t vx = vld1q_s8(x_q.data() + k);
            const int8x8_t vx_lo = vget_low_s8(vx);
            const int8x8_t vx_hi = vget_high_s8(vx);
            const int8x16_t w0 = vld1q_s8(r0 + k);
            const int8x16_t w1 = vld1q_s8(r1 + k);
            const int8x16_t w2 = vld1q_s8(r2 + k);
            const int8x16_t w3 = vld1q_s8(r3 + k);
            s0 = vpadalq_s16(s0, vmull_s8(vx_lo, vget_low_s8(w0)));
            s0 = vpadalq_s16(s0, vmull_s8(vx_hi, vget_high_s8(w0)));
            s1 = vpadalq_s16(s1, vmull_s8(vx_lo, vget_low_s8(w1)));
            s1 = vpadalq_s16(s1, vmull_s8(vx_hi, vget_high_s8(w1)));
            s2 = vpadalq_s16(s2, vmull_s8(vx_lo, vget_low_s8(w2)));
            s2 = vpadalq_s16(s2, vmull_s8(vx_hi, vget_high_s8(w2)));
            s3 = vpadalq_s16(s3, vmull_s8(vx_lo, vget_low_s8(w3)));
            s3 = vpadalq_s16(s3, vmull_s8(vx_hi, vget_high_s8(w3)));
        }
#endif
        std::int64_t d0 = static_cast<std::int64_t>(l1_b_bucket[u + 0U]) + sum_lanes_64(s0);
        std::int64_t d1 = static_cast<std::int64_t>(l1_b_bucket[u + 1U]) + sum_lanes_64(s1);
        std::int64_t d2 = static_cast<std::int64_t>(l1_b_bucket[u + 2U]) + sum_lanes_64(s2);
        std::int64_t d3 = static_cast<std::int64_t>(l1_b_bucket[u + 3U]) + sum_lanes_64(s3);
        for (; k < head_in; ++k) {
            const std::int64_t xk = x_q[k];
            d0 += xk * r0[k];
            d1 += xk * r1[k];
            d2 += xk * r2[k];
            d3 += xk * r3[k];
        }
        finish_l1_unit(u + 0U, d0);
        finish_l1_unit(u + 1U, d1);
        finish_l1_unit(u + 2U, d2);
        finish_l1_unit(u + 3U, d3);
    }
    for (; u < l1_units; ++u) {
        const std::int8_t* const row = l1_w_bucket + u * head_in;
        std::int64_t l1_acc = l1_b_bucket[u];
        for (std::size_t k = 0; k < head_in; ++k) {
            l1_acc += static_cast<std::int64_t>(x_q[k]) * row[k];
        }
        finish_l1_unit(u, l1_acc);
    }
    if (has_v11_l2) {
        res_dot += finish_v11_dual_l2_neon(network, bucket, l1_units, c_vals.data());
    }
    return scale_v10_output(network, bucket, skip_dot, res_dot);
}
#undef KOI_V10_NEON_ALWAYS_INLINE
#endif

#if KOI_NNUE_COMPILED_AVX2
[[nodiscard]] inline std::int64_t activate_16_qa255_qb64_avx2(
    const __m256i d0,
    const __m256i d1,
    const std::int32_t* const bias,
    const std::int16_t* const out_w,
    __m256i& c16,
    __m256i& csq16) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    // Clamp int32 bias to +-64M before adding int32 dot (|dot| <= 33.3M for 2H <= 2048)
    // so bias + dot never overflows int32 while preserving exact [0, 8129] clamping
    // for every possible int32 bias.
    const __m256i bias_min = _mm256_set1_epi32(-64'000'000);
    const __m256i bias_max = _mm256_set1_epi32(64'000'000);
    const __m256i cap32 = _mm256_set1_epi32(8129);
    const __m256i one16 = _mm256_set1_epi16(1);

    const __m256i b0 = _mm256_min_epi32(
        _mm256_max_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bias)), bias_min),
        bias_max);
    const __m256i b1 = _mm256_min_epi32(
        _mm256_max_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bias + 8U)), bias_min),
        bias_max);
    const __m256i p0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(b0, d0), zero), cap32);
    const __m256i p1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(b1, d1), zero), cap32);

    const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(p0, p1), _MM_SHUFFLE(3, 1, 2, 0));
    const __m256i y16 = _mm256_add_epi16(_mm256_slli_epi16(p16, 3), one16);
    c16 = _mm256_srli_epi16(_mm256_add_epi16(y16, _mm256_srli_epi16(y16, 8)), 8);
    csq16 = _mm256_mullo_epi16(c16, c16);

    const __m256i csq_lo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(csq16));
    const __m256i csq_hi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(csq16, 1));
    const __m256i w_lo = _mm256_cvtepi16_epi32(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(out_w)));
    const __m256i w_hi = _mm256_cvtepi16_epi32(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(out_w + 8U)));

    const __m256i prod0 = _mm256_mul_epi32(csq_lo, w_lo);
    const __m256i prod1 = _mm256_mul_epi32(
        _mm256_srli_epi64(csq_lo, 32), _mm256_srli_epi64(w_lo, 32));
    const __m256i prod2 = _mm256_mul_epi32(csq_hi, w_hi);
    const __m256i prod3 = _mm256_mul_epi32(
        _mm256_srli_epi64(csq_hi, 32), _mm256_srli_epi64(w_hi, 32));
    const __m256i sum64 = _mm256_add_epi64(
        _mm256_add_epi64(prod0, prod1), _mm256_add_epi64(prod2, prod3));
    alignas(32) std::int64_t lanes[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum64);
    return lanes[0] + lanes[1] + lanes[2] + lanes[3];
}

[[nodiscard]] inline std::int64_t activate_8_qa255_qb64_avx2(
    const __m256i d0,
    const std::int32_t* const bias,
    const std::int16_t* const out_w,
    __m128i& c8_16,
    __m128i& csq8_16) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i bias_min = _mm256_set1_epi32(-64'000'000);
    const __m256i bias_max = _mm256_set1_epi32(64'000'000);
    const __m256i cap32 = _mm256_set1_epi32(8129);
    const __m128i one16 = _mm_set1_epi16(1);

    const __m256i b0 = _mm256_min_epi32(
        _mm256_max_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bias)), bias_min),
        bias_max);
    const __m256i p0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(b0, d0), zero), cap32);

    const __m128i p16 = _mm_packus_epi32(
        _mm256_castsi256_si128(p0), _mm256_extracti128_si256(p0, 1));
    const __m128i y16 = _mm_add_epi16(_mm_slli_epi16(p16, 3), one16);
    c8_16 = _mm_srli_epi16(_mm_add_epi16(y16, _mm_srli_epi16(y16, 8)), 8);
    csq8_16 = _mm_mullo_epi16(c8_16, c8_16);

    const __m256i csq_lo = _mm256_cvtepu16_epi32(csq8_16);
    const __m256i w_lo = _mm256_cvtepi16_epi32(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(out_w)));
    const __m256i prod0 = _mm256_mul_epi32(csq_lo, w_lo);
    const __m256i prod1 = _mm256_mul_epi32(
        _mm256_srli_epi64(csq_lo, 32), _mm256_srli_epi64(w_lo, 32));
    const __m256i sum64 = _mm256_add_epi64(prod0, prod1);
    alignas(32) std::int64_t lanes[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum64);
    return lanes[0] + lanes[1] + lanes[2] + lanes[3];
}

template <std::size_t L2Units>
[[nodiscard]] inline std::int64_t finish_v11_dual_l2_transposed_avx2(
    const NnueNetwork& network,
    const std::size_t bucket,
    const std::size_t l1_units,
    const std::int8_t* const l2_in_bytes) noexcept {
    static_assert(L2Units == 16U || L2Units == 24U || L2Units == 32U);
    constexpr std::size_t kVecs = L2Units / 8U;
    constexpr std::size_t kChunkBytes = L2Units * 4U;
    const std::size_t l2_chunks = (2U * l1_units) / 4U;
    const std::int8_t* const wt =
        network.l2_weights_transposed.data() + bucket * l2_chunks * kChunkBytes;

    const __m256i zero = _mm256_setzero_si256();
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i a[kVecs];
    __m256i b[kVecs];
    for (std::size_t g = 0; g < kVecs; ++g) {
        a[g] = zero;
        b[g] = zero;
    }
    for (std::size_t c = 0; c < l2_chunks; c += 2U) {
        std::int32_t v0 = 0;
        std::int32_t v1 = 0;
        std::memcpy(&v0, l2_in_bytes + c * 4U, sizeof(v0));
        std::memcpy(&v1, l2_in_bytes + (c + 1U) * 4U, sizeof(v1));
        const __m256i vx0 = _mm256_set1_epi32(v0);
        const __m256i vx1 = _mm256_set1_epi32(v1);
        const std::int8_t* const w0 = wt + c * kChunkBytes;
        const std::int8_t* const w1 = w0 + kChunkBytes;
        for (std::size_t g = 0; g < kVecs; ++g) {
            const __m256i p0 = _mm256_maddubs_epi16(
                vx0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + g * 32U)));
            const __m256i p1 = _mm256_maddubs_epi16(
                vx1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + g * 32U)));
            a[g] = _mm256_add_epi32(a[g], _mm256_madd_epi16(p0, ones16));
            b[g] = _mm256_add_epi32(b[g], _mm256_madd_epi16(p1, ones16));
        }
    }
    const std::int32_t* const l2_b = network.l2_bias.data() + bucket * L2Units;
    const std::int16_t* const res2_w = network.res2_out_weights.data() + bucket * L2Units;
    __m256i c2_16{};
    __m256i c2sq_16{};
    std::int64_t res2_dot = activate_16_qa255_qb64_avx2(
        _mm256_add_epi32(a[0], b[0]), _mm256_add_epi32(a[1], b[1]),
        l2_b, res2_w, c2_16, c2sq_16);
    if constexpr (L2Units == 24U) {
        __m128i c2_8{};
        __m128i c2sq_8{};
        res2_dot += activate_8_qa255_qb64_avx2(
            _mm256_add_epi32(a[2], b[2]),
            l2_b + 16U, res2_w + 16U, c2_8, c2sq_8);
    } else if constexpr (L2Units == 32U) {
        res2_dot += activate_16_qa255_qb64_avx2(
            _mm256_add_epi32(a[2], b[2]), _mm256_add_epi32(a[3], b[3]),
            l2_b + 16U, res2_w + 16U, c2_16, c2sq_16);
    }
    return res2_dot;
}

[[nodiscard]] inline std::int64_t finish_v10_l1_16_dots_avx2(
    const NnueNetwork& network,
    const std::size_t bucket,
    const __m256i d0,
    const __m256i d1) noexcept {
    if (network.qa == 255U && network.qb == 64U) {
        __m256i c16{};
        __m256i csq16{};
        std::int64_t res_dot = activate_16_qa255_qb64_avx2(
            d0, d1,
            network.l1_bias.data() + bucket * 16U,
            network.res_out_weights.data() + bucket * 16U,
            c16, csq16);
        if (uses_halfka_hm_v11_l2(network.manifest)) {
            const std::size_t l2_units = halfka_v11_l2_units(network.manifest);
            if (l2_units == 16U && !network.l2_weights_transposed.empty()) {
                const __m256i one16 = _mm256_set1_epi16(1);
                const __m256i in0_16 = _mm256_srli_epi16(csq16, 9);
                const __m256i in1_16 = _mm256_srli_epi16(_mm256_subs_epu16(c16, one16), 1);
                const __m256i l2_in = _mm256_permute4x64_epi64(
                    _mm256_packus_epi16(in0_16, in1_16), _MM_SHUFFLE(3, 1, 2, 0));
                alignas(32) std::int32_t chunks32[8];
                _mm256_store_si256(reinterpret_cast<__m256i*>(chunks32), l2_in);

                const std::int8_t* const wt =
                    network.l2_weights_transposed.data() + bucket * (8U * 64U);
                const __m256i zero = _mm256_setzero_si256();
                __m256i a0 = zero;
                __m256i a1 = zero;
                __m256i b0 = zero;
                __m256i b1 = zero;
                for (std::size_t c = 0; c < 8U; c += 2U) {
                    const __m256i vx0 = _mm256_set1_epi32(chunks32[c]);
                    const __m256i vx1 = _mm256_set1_epi32(chunks32[c + 1U]);
                    const std::int8_t* const w0 = wt + c * 64U;
                    const std::int8_t* const w1 = w0 + 64U;
                    const __m256i p00 = _mm256_maddubs_epi16(
                        vx0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0)));
                    const __m256i p01 = _mm256_maddubs_epi16(
                        vx0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + 32U)));
                    const __m256i p10 = _mm256_maddubs_epi16(
                        vx1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1)));
                    const __m256i p11 = _mm256_maddubs_epi16(
                        vx1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + 32U)));
                    a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(p00, one16));
                    a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(p01, one16));
                    b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(p10, one16));
                    b1 = _mm256_add_epi32(b1, _mm256_madd_epi16(p11, one16));
                }
                __m256i c2_16{};
                __m256i c2sq_16{};
                res_dot += activate_16_qa255_qb64_avx2(
                    _mm256_add_epi32(a0, b0), _mm256_add_epi32(a1, b1),
                    network.l2_bias.data() + bucket * 16U,
                    network.res2_out_weights.data() + bucket * 16U,
                    c2_16, c2sq_16);
                return res_dot;
            }
            if ((l2_units == 24U || l2_units == 32U) && !network.l2_weights_transposed.empty()) {
                const __m256i one16 = _mm256_set1_epi16(1);
                const __m256i in0_16 = _mm256_srli_epi16(csq16, 9);
                const __m256i in1_16 = _mm256_srli_epi16(_mm256_subs_epu16(c16, one16), 1);
                const __m256i l2_in = _mm256_permute4x64_epi64(
                    _mm256_packus_epi16(in0_16, in1_16), _MM_SHUFFLE(3, 1, 2, 0));
                alignas(32) std::int8_t l2_bytes[32];
                _mm256_store_si256(reinterpret_cast<__m256i*>(l2_bytes), l2_in);
                res_dot += l2_units == 24U
                    ? finish_v11_dual_l2_transposed_avx2<24U>(network, bucket, 16U, l2_bytes)
                    : finish_v11_dual_l2_transposed_avx2<32U>(network, bucket, 16U, l2_bytes);
                return res_dot;
            }
            alignas(32) std::int32_t c_vals[16];
            _mm256_store_si256(
                reinterpret_cast<__m256i*>(c_vals),
                _mm256_cvtepu16_epi32(_mm256_castsi256_si128(c16)));
            _mm256_store_si256(
                reinterpret_cast<__m256i*>(c_vals + 8U),
                _mm256_cvtepu16_epi32(_mm256_extracti128_si256(c16, 1)));
            res_dot += finish_v11_dual_l2_avx2(network, bucket, 16U, c_vals);
        }
        return res_dot;
    }
    alignas(32) std::int32_t dots[16];
    _mm256_store_si256(reinterpret_cast<__m256i*>(dots), d0);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dots + 8U), d1);
    return finish_v10_l1_16_dots<2>(network, bucket, dots);
}

template <std::size_t L1Units>
[[nodiscard]] inline std::int64_t finish_v10_l1_wide_dots_avx2(
    const NnueNetwork& network,
    const std::size_t bucket,
    const __m256i* const d) noexcept {
    static_assert(L1Units == 24U || L1Units == 32U);
    constexpr std::size_t kVecs = L1Units / 8U;
    if (network.qa == 255U && network.qb == 64U) {
        const std::int32_t* const l1_b = network.l1_bias.data() + bucket * L1Units;
        const std::int16_t* const res_w = network.res_out_weights.data() + bucket * L1Units;
        __m256i c0_16{};
        __m256i csq0_16{};
        std::int64_t res_dot = activate_16_qa255_qb64_avx2(
            d[0], d[1], l1_b, res_w, c0_16, csq0_16);

        __m128i c2_8{};
        __m128i csq2_8{};
        __m256i c1_16{};
        __m256i csq1_16{};
        if constexpr (L1Units == 24U) {
            res_dot += activate_8_qa255_qb64_avx2(
                d[2], l1_b + 16U, res_w + 16U, c2_8, csq2_8);
        } else {
            res_dot += activate_16_qa255_qb64_avx2(
                d[2], d[3], l1_b + 16U, res_w + 16U, c1_16, csq1_16);
        }

        if (uses_halfka_hm_v11_l2(network.manifest)) {
            const std::size_t l2_units = halfka_v11_l2_units(network.manifest);
            if ((l2_units == 16U || l2_units == 24U || l2_units == 32U) &&
                !network.l2_weights_transposed.empty()) {
                const __m256i one16 = _mm256_set1_epi16(1);
                const __m256i sc0_16 = _mm256_srli_epi16(csq0_16, 9);
                const __m256i cr0_16 = _mm256_srli_epi16(_mm256_subs_epu16(c0_16, one16), 1);
                alignas(32) std::int8_t l2_bytes[2U * L1Units];
                if constexpr (L1Units == 24U) {
                    const __m256i pair0 = _mm256_permute4x64_epi64(
                        _mm256_packus_epi16(sc0_16, cr0_16), _MM_SHUFFLE(3, 1, 2, 0));
                    _mm_store_si128(
                        reinterpret_cast<__m128i*>(l2_bytes + 0U),
                        _mm256_castsi256_si128(pair0));
                    _mm_storeu_si128(
                        reinterpret_cast<__m128i*>(l2_bytes + 24U),
                        _mm256_extracti128_si256(pair0, 1));
                    const __m128i one16_128 = _mm_set1_epi16(1);
                    const __m128i sc2 = _mm_srli_epi16(csq2_8, 9);
                    const __m128i cr2 = _mm_srli_epi16(_mm_subs_epu16(c2_8, one16_128), 1);
                    const __m128i tail = _mm_packus_epi16(sc2, cr2);
                    _mm_storel_epi64(reinterpret_cast<__m128i*>(l2_bytes + 16U), tail);
                    _mm_storel_epi64(
                        reinterpret_cast<__m128i*>(l2_bytes + 40U),
                        _mm_srli_si128(tail, 8));
                } else {
                    const __m256i sc1_16 = _mm256_srli_epi16(csq1_16, 9);
                    const __m256i cr1_16 = _mm256_srli_epi16(_mm256_subs_epu16(c1_16, one16), 1);
                    const __m256i sc_vec = _mm256_permute4x64_epi64(
                        _mm256_packus_epi16(sc0_16, sc1_16), _MM_SHUFFLE(3, 1, 2, 0));
                    const __m256i cr_vec = _mm256_permute4x64_epi64(
                        _mm256_packus_epi16(cr0_16, cr1_16), _MM_SHUFFLE(3, 1, 2, 0));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(l2_bytes + 0U), sc_vec);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(l2_bytes + 32U), cr_vec);
                }
                if (l2_units == 16U) {
                    res_dot += finish_v11_dual_l2_transposed_avx2<16U>(
                        network, bucket, L1Units, l2_bytes);
                } else if (l2_units == 24U) {
                    res_dot += finish_v11_dual_l2_transposed_avx2<24U>(
                        network, bucket, L1Units, l2_bytes);
                } else {
                    res_dot += finish_v11_dual_l2_transposed_avx2<32U>(
                        network, bucket, L1Units, l2_bytes);
                }
                return res_dot;
            }
            alignas(32) std::int32_t c_vals[L1Units];
            _mm256_store_si256(
                reinterpret_cast<__m256i*>(c_vals + 0U),
                _mm256_cvtepu16_epi32(_mm256_castsi256_si128(c0_16)));
            _mm256_store_si256(
                reinterpret_cast<__m256i*>(c_vals + 8U),
                _mm256_cvtepu16_epi32(_mm256_extracti128_si256(c0_16, 1)));
            if constexpr (L1Units == 24U) {
                _mm256_store_si256(
                    reinterpret_cast<__m256i*>(c_vals + 16U), _mm256_cvtepu16_epi32(c2_8));
            } else {
                _mm256_store_si256(
                    reinterpret_cast<__m256i*>(c_vals + 16U),
                    _mm256_cvtepu16_epi32(_mm256_castsi256_si128(c1_16)));
                _mm256_store_si256(
                    reinterpret_cast<__m256i*>(c_vals + 24U),
                    _mm256_cvtepu16_epi32(_mm256_extracti128_si256(c1_16, 1)));
            }
            res_dot += finish_v11_dual_l2_avx2(network, bucket, L1Units, c_vals);
        }
        return res_dot;
    }
    alignas(32) std::int32_t dots[L1Units];
    for (std::size_t g = 0; g < kVecs; ++g) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(dots + g * 8U), d[g]);
    }
    return finish_v10_l1_dots<L1Units, 2>(network, bucket, dots);
}

template <typename SumT, bool WriteAccumulator = true>
[[nodiscard]] int finish_inference_v10_avx2_t(const NnueNetwork& network,
                                              std::span<const SumT> own_sums,
                                              std::span<const SumT> opp_sums,
                                              const std::size_t bucket,
                                              NnueAccumulator& accumulator) noexcept {
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    const bool is_pairwise = is_halfka_hm_v12(network.manifest);
    const std::size_t head_in = is_pairwise ? hidden_units : (2U * hidden_units);
    const std::size_t persp_out = head_in / 2U;
    const std::size_t l1_units = halfka_hm_l1_units(network.manifest);
    const bool has_v11_l2 = uses_halfka_hm_v11_l2(network.manifest);
    const std::int32_t qa_i32 = static_cast<std::int32_t>(network.qa);
    const std::int64_t terms_per_lane =
        static_cast<std::int64_t>((head_in + 15U) / 16U) * 2;
    if (qa_i32 > 255 || head_in > 2048U ||
        terms_per_lane * qa_i32 * qa_i32 * 128 > std::numeric_limits<std::int32_t>::max()) {
        return finish_inference_v10_scalar_t<SumT, WriteAccumulator>(
            network, own_sums, opp_sums, bucket, accumulator);
    }

    alignas(32) std::int8_t x_q_buf[2048];
    const std::span<std::int8_t> x_q(x_q_buf, head_in);
    const std::int16_t qa_16 = static_cast<std::int16_t>(network.qa);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i max_16 = _mm256_set1_epi16(qa_16);
    const __m256i max_32 = _mm256_set1_epi32(qa_i32);
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    std::int64_t acc_tail = 0;

    const auto load_clamp_16 = [&](std::span<const SumT> sums,
                                   const std::size_t hidden) noexcept -> __m256i {
        if constexpr (std::is_same_v<SumT, std::int16_t>) {
            const __m256i raw = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(sums.data() + hidden));
            return _mm256_min_epi16(_mm256_max_epi16(raw, zero), max_16);
        } else {
            __m256i lo = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(sums.data() + hidden));
            __m256i hi = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(sums.data() + hidden + 8U));
            lo = _mm256_min_epi32(_mm256_max_epi32(lo, zero), max_32);
            hi = _mm256_min_epi32(_mm256_max_epi32(hi, zero), max_32);
            return _mm256_permute4x64_epi64(
                _mm256_packs_epi32(lo, hi), _MM_SHUFFLE(3, 1, 2, 0));
        }
    };

    const auto accum_persp = [&](std::span<const SumT> sums,
                                 const std::int8_t* weights,
                                 [[maybe_unused]] std::span<std::int16_t> out_act,
                                 std::int8_t* out_xq) noexcept {
        std::size_t hidden = 0;
        for (; hidden + 32U <= hidden_units; hidden += 32U) {
            const __m256i a0 = load_clamp_16(sums, hidden);
            const __m256i a1 = load_clamp_16(sums, hidden + 16U);
            if constexpr (WriteAccumulator) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_act.data() + hidden), a0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_act.data() + hidden + 16U), a1);
            }
            const __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                reinterpret_cast<const __m128i*>(weights + hidden)));
            const __m256i w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                reinterpret_cast<const __m128i*>(weights + hidden + 16U)));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_mullo_epi16(a0, w0), a0));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_mullo_epi16(a1, w1), a1));
            const __m256i sq0 = _mm256_srli_epi16(_mm256_mullo_epi16(a0, a0), 9);
            const __m256i sq1 = _mm256_srli_epi16(_mm256_mullo_epi16(a1, a1), 9);
            const __m256i xq = _mm256_permute4x64_epi64(
                _mm256_packus_epi16(sq0, sq1), _MM_SHUFFLE(3, 1, 2, 0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_xq + hidden), xq);
        }
        if (hidden + 16U <= hidden_units) {
            const __m256i a0 = load_clamp_16(sums, hidden);
            if constexpr (WriteAccumulator) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_act.data() + hidden), a0);
            }
            const __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                reinterpret_cast<const __m128i*>(weights + hidden)));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_mullo_epi16(a0, w0), a0));
            const __m256i sq0 = _mm256_srli_epi16(_mm256_mullo_epi16(a0, a0), 9);
            const __m256i xq = _mm256_permute4x64_epi64(
                _mm256_packus_epi16(sq0, zero), _MM_SHUFFLE(3, 1, 2, 0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out_xq + hidden),
                             _mm256_castsi256_si128(xq));
            hidden += 16U;
        }
        for (; hidden < hidden_units; ++hidden) {
            const std::int32_t a = std::clamp<std::int32_t>(sums[hidden], 0, qa_i32);
            if constexpr (WriteAccumulator) {
                out_act[hidden] = static_cast<std::int16_t>(a);
            }
            const std::uint32_t a_sq =
                static_cast<std::uint32_t>(a) * static_cast<std::uint32_t>(a);
            acc_tail += static_cast<std::int64_t>(a_sq) * weights[hidden];
            out_xq[hidden] = static_cast<std::int8_t>(a_sq >> 9U);
        }
    };

    const auto accum_persp_pairwise = [&](std::span<const SumT> sums,
                                          const std::int8_t* weights,
                                          [[maybe_unused]] std::span<std::int16_t> out_act,
                                          std::int8_t* out_xq) noexcept {
        std::size_t i = 0;
        for (; i + 32U <= persp_out; i += 32U) {
            const __m256i a0 = load_clamp_16(sums, i);
            const __m256i a1 = load_clamp_16(sums, i + 16U);
            const __m256i b0 = load_clamp_16(sums, persp_out + i);
            const __m256i b1 = load_clamp_16(sums, persp_out + i + 16U);
            if constexpr (WriteAccumulator) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_act.data() + i), a0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_act.data() + i + 16U), a1);
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(out_act.data() + persp_out + i), b0);
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(out_act.data() + persp_out + i + 16U), b1);
            }
            const __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                reinterpret_cast<const __m128i*>(weights + i)));
            const __m256i w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                reinterpret_cast<const __m128i*>(weights + i + 16U)));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_mullo_epi16(a0, w0), b0));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_mullo_epi16(a1, w1), b1));
            const __m256i p0 = _mm256_srli_epi16(_mm256_mullo_epi16(a0, b0), 9);
            const __m256i p1 = _mm256_srli_epi16(_mm256_mullo_epi16(a1, b1), 9);
            const __m256i xq = _mm256_permute4x64_epi64(
                _mm256_packus_epi16(p0, p1), _MM_SHUFFLE(3, 1, 2, 0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_xq + i), xq);
        }
        if (i + 16U <= persp_out) {
            const __m256i a0 = load_clamp_16(sums, i);
            const __m256i b0 = load_clamp_16(sums, persp_out + i);
            if constexpr (WriteAccumulator) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_act.data() + i), a0);
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(out_act.data() + persp_out + i), b0);
            }
            const __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                reinterpret_cast<const __m128i*>(weights + i)));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_mullo_epi16(a0, w0), b0));
            const __m256i p0 = _mm256_srli_epi16(_mm256_mullo_epi16(a0, b0), 9);
            const __m256i xq = _mm256_permute4x64_epi64(
                _mm256_packus_epi16(p0, zero), _MM_SHUFFLE(3, 1, 2, 0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out_xq + i),
                             _mm256_castsi256_si128(xq));
            i += 16U;
        }
        for (; i < persp_out; ++i) {
            const std::int32_t a = std::clamp<std::int32_t>(sums[i], 0, qa_i32);
            const std::int32_t b = std::clamp<std::int32_t>(sums[persp_out + i], 0, qa_i32);
            if constexpr (WriteAccumulator) {
                out_act[i] = static_cast<std::int16_t>(a);
                out_act[persp_out + i] = static_cast<std::int16_t>(b);
            }
            const std::uint32_t prod =
                static_cast<std::uint32_t>(a) * static_cast<std::uint32_t>(b);
            acc_tail += static_cast<std::int64_t>(prod) * weights[i];
            out_xq[i] = static_cast<std::int8_t>(prod >> 9U);
        }
    };

    const std::int8_t* const own_weights =
        network.bottleneck_weights.data() + bucket * head_in;
    const std::int8_t* const opp_weights = own_weights + persp_out;
    std::span<std::int16_t> own_act;
    std::span<std::int16_t> opp_act;
    if constexpr (WriteAccumulator) {
        own_act = std::span<std::int16_t>(accumulator.values.data(), hidden_units);
        opp_act = std::span<std::int16_t>(accumulator.values.data() + hidden_units, hidden_units);
    }
    if (is_pairwise) {
        accum_persp_pairwise(own_sums, own_weights, own_act, x_q.data());
        accum_persp_pairwise(opp_sums, opp_weights, opp_act, x_q.data() + persp_out);
    } else {
        accum_persp(own_sums, own_weights, own_act, x_q.data());
        accum_persp(opp_sums, opp_weights, opp_act, x_q.data() + hidden_units);
    }

    const auto hsum_avx2_64 = [](const __m256i v) noexcept -> std::int64_t {
        alignas(32) std::array<std::int32_t, 8> lanes{};
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes.data()), v);
        std::int64_t total = 0;
        for (const std::int32_t lane : lanes) {
            total += lane;
        }
        return total;
    };
    const std::int64_t skip_dot = hsum_avx2_64(_mm256_add_epi32(acc0, acc1)) + acc_tail;
    const __m256i ones16 = _mm256_set1_epi16(1);

    if (l1_units == 16U && (head_in & 3U) == 0U && !network.l1_weights_transposed.empty()) {
        const std::size_t chunks = head_in / 4U;
        const std::int8_t* const l1_wt =
            network.l1_weights_transposed.data() + bucket * chunks * 64U;
        __m256i a0 = zero;
        __m256i a1 = zero;
        __m256i b0 = zero;
        __m256i b1 = zero;
        std::size_t c = 0;
        for (; c + 2U <= chunks; c += 2U) {
            std::int32_t v0 = 0;
            std::int32_t v1 = 0;
            std::memcpy(&v0, x_q.data() + c * 4U, sizeof(v0));
            std::memcpy(&v1, x_q.data() + (c + 1U) * 4U, sizeof(v1));
            const __m256i vx0 = _mm256_set1_epi32(v0);
            const __m256i vx1 = _mm256_set1_epi32(v1);
            const std::int8_t* const w0 = l1_wt + c * 64U;
            const std::int8_t* const w1 = w0 + 64U;
            const __m256i p00 = _mm256_maddubs_epi16(
                vx0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0)));
            const __m256i p01 = _mm256_maddubs_epi16(
                vx0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + 32U)));
            const __m256i p10 = _mm256_maddubs_epi16(
                vx1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1)));
            const __m256i p11 = _mm256_maddubs_epi16(
                vx1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + 32U)));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(p00, ones16));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(p01, ones16));
            b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(p10, ones16));
            b1 = _mm256_add_epi32(b1, _mm256_madd_epi16(p11, ones16));
        }
        a0 = _mm256_add_epi32(a0, b0);
        a1 = _mm256_add_epi32(a1, b1);
        if (c < chunks) {
            std::int32_t v0 = 0;
            std::memcpy(&v0, x_q.data() + c * 4U, sizeof(v0));
            const __m256i vx0 = _mm256_set1_epi32(v0);
            const std::int8_t* const w0 = l1_wt + c * 64U;
            const __m256i p00 = _mm256_maddubs_epi16(
                vx0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0)));
            const __m256i p01 = _mm256_maddubs_epi16(
                vx0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + 32U)));
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(p00, ones16));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(p01, ones16));
        }
        return scale_v10_output(
            network, bucket, skip_dot, finish_v10_l1_16_dots_avx2(network, bucket, a0, a1));
    }

    if ((l1_units == 24U || l1_units == 32U) && (head_in & 3U) == 0U &&
        !network.l1_weights_transposed.empty()) {
        const auto run_wide_l1 = [&]<std::size_t L1Units>() noexcept -> int {
            constexpr std::size_t kVecs = L1Units / 8U;
            constexpr std::size_t kChunkBytes = L1Units * 4U;
            const std::size_t chunks = head_in / 4U;
            const std::int8_t* const l1_wt =
                network.l1_weights_transposed.data() + bucket * chunks * kChunkBytes;
            __m256i a[kVecs];
            __m256i b[kVecs];
            for (std::size_t g = 0; g < kVecs; ++g) {
                a[g] = zero;
                b[g] = zero;
            }
            std::size_t c = 0;
            for (; c + 2U <= chunks; c += 2U) {
                std::int32_t v0 = 0;
                std::int32_t v1 = 0;
                std::memcpy(&v0, x_q.data() + c * 4U, sizeof(v0));
                std::memcpy(&v1, x_q.data() + (c + 1U) * 4U, sizeof(v1));
                const __m256i vx0 = _mm256_set1_epi32(v0);
                const __m256i vx1 = _mm256_set1_epi32(v1);
                const std::int8_t* const w0 = l1_wt + c * kChunkBytes;
                const std::int8_t* const w1 = w0 + kChunkBytes;
                for (std::size_t g = 0; g < kVecs; ++g) {
                    const __m256i p0 = _mm256_maddubs_epi16(
                        vx0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + g * 32U)));
                    const __m256i p1 = _mm256_maddubs_epi16(
                        vx1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + g * 32U)));
                    a[g] = _mm256_add_epi32(a[g], _mm256_madd_epi16(p0, ones16));
                    b[g] = _mm256_add_epi32(b[g], _mm256_madd_epi16(p1, ones16));
                }
            }
            for (std::size_t g = 0; g < kVecs; ++g) {
                a[g] = _mm256_add_epi32(a[g], b[g]);
            }
            if (c < chunks) {
                std::int32_t v0 = 0;
                std::memcpy(&v0, x_q.data() + c * 4U, sizeof(v0));
                const __m256i vx0 = _mm256_set1_epi32(v0);
                const std::int8_t* const w0 = l1_wt + c * kChunkBytes;
                for (std::size_t g = 0; g < kVecs; ++g) {
                    const __m256i p0 = _mm256_maddubs_epi16(
                        vx0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + g * 32U)));
                    a[g] = _mm256_add_epi32(a[g], _mm256_madd_epi16(p0, ones16));
                }
            }
            return scale_v10_output(
                network, bucket, skip_dot,
                finish_v10_l1_wide_dots_avx2<L1Units>(network, bucket, a));
        };
        return l1_units == 24U ? run_wide_l1.template operator()<24U>()
                               : run_wide_l1.template operator()<32U>();
    }

    const std::int8_t* const l1_w_bucket =
        network.l1_weights.data() + bucket * l1_units * head_in;
    const std::int32_t* const l1_b_bucket =
        network.l1_bias.data() + bucket * l1_units;
    const std::int16_t* const res_w_bucket =
        network.res_out_weights.data() + bucket * l1_units;
    const std::int64_t denom_l1 = static_cast<std::int64_t>(network.qa) * network.qb;
    std::array<std::int32_t, kKoiNnueMaximumL1Units> c_vals{};
    std::int64_t res_dot = 0;

    const bool fast_qa255_qb64 = network.qa == 255U && network.qb == 64U;
    const auto finish_l1_unit = [&](const std::size_t row_idx,
                                    const std::int64_t l1_acc) noexcept {
        const std::int64_t pos = l1_acc > 0 ? l1_acc : 0;
        const std::int64_t c = fast_qa255_qb64
            ? std::min<std::int64_t>((pos * 8) / 255, 255)
            : std::min<std::int64_t>((pos * 512) / denom_l1, static_cast<std::int64_t>(qa_i32));
        c_vals[row_idx] = static_cast<std::int32_t>(c);
        res_dot += c * c * static_cast<std::int64_t>(res_w_bucket[row_idx]);
    };

    std::size_t u = 0;
    for (; u + 4U <= l1_units; u += 4U) {
        const std::int8_t* const r0 = l1_w_bucket + (u + 0U) * head_in;
        const std::int8_t* const r1 = l1_w_bucket + (u + 1U) * head_in;
        const std::int8_t* const r2 = l1_w_bucket + (u + 2U) * head_in;
        const std::int8_t* const r3 = l1_w_bucket + (u + 3U) * head_in;
        __m256i s0 = zero;
        __m256i s1 = zero;
        __m256i s2 = zero;
        __m256i s3 = zero;
        std::size_t k = 0;
        for (; k + 32U <= head_in; k += 32U) {
            const __m256i vx = _mm256_load_si256(
                reinterpret_cast<const __m256i*>(x_q.data() + k));
            const __m256i p0 = _mm256_maddubs_epi16(
                vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + k)));
            const __m256i p1 = _mm256_maddubs_epi16(
                vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + k)));
            const __m256i p2 = _mm256_maddubs_epi16(
                vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r2 + k)));
            const __m256i p3 = _mm256_maddubs_epi16(
                vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r3 + k)));
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(p0, ones16));
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(p1, ones16));
            s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(p2, ones16));
            s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(p3, ones16));
        }
        std::int64_t d0 = static_cast<std::int64_t>(l1_b_bucket[u + 0U]) + hsum_avx2_64(s0);
        std::int64_t d1 = static_cast<std::int64_t>(l1_b_bucket[u + 1U]) + hsum_avx2_64(s1);
        std::int64_t d2 = static_cast<std::int64_t>(l1_b_bucket[u + 2U]) + hsum_avx2_64(s2);
        std::int64_t d3 = static_cast<std::int64_t>(l1_b_bucket[u + 3U]) + hsum_avx2_64(s3);
        for (; k < head_in; ++k) {
            const std::int64_t xk = x_q[k];
            d0 += xk * r0[k];
            d1 += xk * r1[k];
            d2 += xk * r2[k];
            d3 += xk * r3[k];
        }
        finish_l1_unit(u + 0U, d0);
        finish_l1_unit(u + 1U, d1);
        finish_l1_unit(u + 2U, d2);
        finish_l1_unit(u + 3U, d3);
    }
    for (; u < l1_units; ++u) {
        const std::int8_t* const row = l1_w_bucket + u * head_in;
        std::int64_t l1_acc = l1_b_bucket[u];
        for (std::size_t k = 0; k < head_in; ++k) {
            l1_acc += static_cast<std::int64_t>(x_q[k]) * row[k];
        }
        finish_l1_unit(u, l1_acc);
    }
    if (has_v11_l2) {
        res_dot += finish_v11_dual_l2_avx2(network, bucket, l1_units, c_vals.data());
    }
    return scale_v10_output(network, bucket, skip_dot, res_dot);
}
#endif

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
inline void fill_v5_activations(std::span<const std::int32_t> hidden_sums,
                         std::span<std::int16_t> values) noexcept {
    for (std::size_t hidden = 0; hidden < hidden_sums.size(); ++hidden) {
        values[hidden] = static_cast<std::int16_t>(std::clamp<std::int32_t>(
            hidden_sums[hidden], 0, kKoiNnueClippedReluMaximum));
    }
}

inline void compute_cross_pair_products(std::span<const std::int16_t> own,
                                 std::span<const std::int16_t> opp,
                                 std::span<std::int16_t> pairs) noexcept {
    for (std::size_t pair = 0; pair < pairs.size(); ++pair) {
        pairs[pair] = static_cast<std::int16_t>(own[pair] * opp[pair]);
    }
}

// v6 antisymmetric channel: both activations are clipped to [0, 127], so the
// difference fits int16 (-127..127) without saturation.
inline void compute_activation_diff(std::span<const std::int16_t> own,
                             std::span<const std::int16_t> opp,
                             std::span<std::int16_t> diff) noexcept {
    for (std::size_t index = 0; index < diff.size(); ++index) {
        diff[index] = static_cast<std::int16_t>(own[index] - opp[index]);
    }
}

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

} // namespace koi::detail
