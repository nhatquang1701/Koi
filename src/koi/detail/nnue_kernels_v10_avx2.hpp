#pragma once

// NNUE v10-v14 x86-64 AVX2 inference kernels.
// Included by koi/detail/nnue_kernels.hpp after ISA macro setup.

namespace koi::detail {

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

} // namespace koi::detail
