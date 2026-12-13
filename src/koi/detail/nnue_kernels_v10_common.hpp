#pragma once

// NNUE v10-v14 shared PSQT, L1/L2 residual, and scalar inference kernels.
// Included by koi/detail/nnue_kernels.hpp after ISA macro setup.

namespace koi::detail {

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
    const std::int16_t* const psqt = network.psqt_weights.data();
    const std::size_t total = network.psqt_weights.size();
#if KOI_NNUE_COMPILED_NEON
    int32x4_t lo = vdupq_n_s32(0);
    int32x4_t hi = vdupq_n_s32(0);
    for (const std::uint16_t feature : active) {
        const std::size_t offset = static_cast<std::size_t>(feature) * kKoiNnueOutputBucketCount;
        if (offset + kKoiNnueOutputBucketCount > total) [[unlikely]] {
            continue;
        }
        const int16x8_t w = vld1q_s16(psqt + offset);
        lo = vaddw_s16(lo, vget_low_s16(w));
#if defined(__aarch64__)
        hi = vaddw_high_s16(hi, w);
#else
        hi = vaddw_s16(hi, vget_high_s16(w));
#endif
    }
    vst1q_s32(dst, lo);
    vst1q_s32(dst + 4U, hi);
#else
    for (std::size_t b = 0; b < kKoiNnueOutputBucketCount; ++b) {
        dst[b] = 0;
    }
    for (const std::uint16_t feature : active) {
        const std::size_t offset = static_cast<std::size_t>(feature) * kKoiNnueOutputBucketCount;
        if (offset + kKoiNnueOutputBucketCount > total) [[unlikely]] {
            continue;
        }
        const std::int16_t* const row = psqt + offset;
        for (std::size_t b = 0; b < kKoiNnueOutputBucketCount; ++b) {
            dst[b] += static_cast<std::int32_t>(row[b]);
        }
    }
#endif
}

// Exact division-free `min((pos * 8) / 255, 255)` for non-negative `pos`
// (used when QA=255, QB=64). Clamping `pos` to 8129 keeps `x = pos * 8 + 1 <= 65033`.
[[nodiscard]] constexpr std::int64_t activate_qa255_qb64_scalar(const std::int64_t pos) noexcept {
    if (pos <= 0) {
        return 0;
    }
    const std::uint32_t clamped =
        static_cast<std::uint32_t>(pos < 8129 ? pos : 8129);
    const std::uint32_t x = (clamped << 3U) + 1U;
    return static_cast<std::int64_t>((x + (x >> 8U)) >> 8U);
}

static_assert([]() constexpr -> bool {
    for (std::int64_t p = 0; p <= 8200; ++p) {
        const std::int64_t exact = std::min<std::int64_t>((p * 8) / 255, 255);
        if (activate_qa255_qb64_scalar(p) != exact) {
            return false;
        }
    }
    return activate_qa255_qb64_scalar(-1) == 0 &&
           activate_qa255_qb64_scalar(1'000'000) == 255;
}(), "division-free QA=255/QB=64 activation must match integer division exactly");

[[nodiscard]] constexpr int apply_psqt_score(const int nn_score,
                                             const std::int32_t* const own_psqt,
                                             const std::int32_t* const opp_psqt,
                                             const std::size_t bucket) noexcept {
    const std::int64_t diff =
        static_cast<std::int64_t>(own_psqt[bucket]) - static_cast<std::int64_t>(opp_psqt[bucket]);
    const std::int64_t psqt_cp = diff / (2 * static_cast<std::int64_t>(kKoiNnuePsqtQuantScale));
    return clamp_score(static_cast<std::int64_t>(nn_score) + psqt_cp);
}

constexpr void build_v11_dual_l2_inputs(const std::size_t l1_units,
                                        const std::uint32_t qa,
                                        const std::int32_t* const c_vals,
                                        std::int8_t* const l2_in) noexcept {
    for (std::size_t u = 0; u < l1_units; ++u) {
        const std::uint32_t cu = static_cast<std::uint32_t>(c_vals[u]);
        l2_in[u] = static_cast<std::int8_t>((cu * cu) >> 9U);
        l2_in[l1_units + u] = static_cast<std::int8_t>((cu * qa) >> 9U);
    }
}

static_assert([]() constexpr {
    constexpr std::int32_t kFourCpRaw = 4 * 2 * kKoiNnuePsqtQuantScale;
    constexpr std::array<std::int32_t, 8> own{kFourCpRaw, 0, 0, 0, 0, 0, 0, 0};
    constexpr std::array<std::int32_t, 8> opp{0, kFourCpRaw, 0, 0, 0, 0, 0, 0};
    const int pos = apply_psqt_score(100, own.data(), opp.data(), 0);
    const int neg = apply_psqt_score(100, opp.data(), own.data(), 0);
    const int eq = apply_psqt_score(100, own.data(), own.data(), 0);
    constexpr std::array<std::int32_t, 3> c_vals{0, 128, 255};
    std::array<std::int8_t, 6> l2_in{};
    build_v11_dual_l2_inputs(3U, 255U, c_vals.data(), l2_in.data());
    return eq == 100 && (pos - 100) == -(neg - 100) && pos == 104 &&
           l2_in[0] == 0 && l2_in[3] == 0 &&
           l2_in[1] == 32 && l2_in[4] == 63 &&
           l2_in[2] == 127 && l2_in[5] == 127 &&
           (2 * static_cast<int>(l2_in[2]) * 128 <= 32767);
}(), "PSQT scoring symmetry and v11 dual L2 input quantization invariants failed");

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
                ? activate_qa255_qb64_scalar(acc)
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
                const std::int64_t c2 = fast_qa255_qb64
                    ? activate_qa255_qb64_scalar(acc)
                    : (acc > 0 ? std::min<std::int64_t>((acc * 512) / denom_l2, qa) : 0);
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
                    ? activate_qa255_qb64_scalar(acc)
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
            const std::int64_t c = activate_qa255_qb64_scalar(acc);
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

} // namespace koi::detail
