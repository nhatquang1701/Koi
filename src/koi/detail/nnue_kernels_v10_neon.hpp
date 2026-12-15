#pragma once

// NNUE v10-v14 ARM NEON and dot-product inference kernels.
// Included by koi/detail/nnue_kernels.hpp after ISA macro setup.

namespace koi::detail {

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

    // Dual independent accumulator banks (even vs odd 4-byte chunks) halve the
    // SDOT dependency chain length across Apple Silicon M4 execution pipes.
    const int32x4_t zero = vdupq_n_s32(0);
    int32x4_t a[kVecs];
    int32x4_t b[kVecs];
    for (std::size_t g = 0; g < kVecs; ++g) {
        a[g] = zero;
        b[g] = zero;
    }
    for (std::size_t v = 0; v < num_in_vecs; ++v, wt += 4U * kChunkBytes) {
        const int8x16_t in_v = in_vecs[v];
        for (std::size_t g = 0; g < kVecs; ++g) {
            a[g] = vdotq_laneq_s32(a[g], vld1q_s8(wt + 0U * kChunkBytes + g * 16U), in_v, 0);
        }
        for (std::size_t g = 0; g < kVecs; ++g) {
            b[g] = vdotq_laneq_s32(b[g], vld1q_s8(wt + 1U * kChunkBytes + g * 16U), in_v, 1);
        }
        for (std::size_t g = 0; g < kVecs; ++g) {
            a[g] = vdotq_laneq_s32(a[g], vld1q_s8(wt + 2U * kChunkBytes + g * 16U), in_v, 2);
        }
        for (std::size_t g = 0; g < kVecs; ++g) {
            b[g] = vdotq_laneq_s32(b[g], vld1q_s8(wt + 3U * kChunkBytes + g * 16U), in_v, 3);
        }
    }
    int32x4_t d[kVecs];
    for (std::size_t g = 0; g < kVecs; ++g) {
        d[g] = vaddq_s32(a[g], b[g]);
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
            if ((l2_units == 16U || l2_units == 24U || l2_units == 32U) &&
                !network.l2_weights_transposed.empty()) {
                // Dual activation inputs: in0 = (c*c) >> 9, in1 = (c*255) >> 9 == sat_sub(c, 1) >> 1.
                const int8x16_t in0 = vreinterpretq_s8_u8(vshrq_n_u8(
                    vcombine_u8(vshrn_n_u16(csq01, 8), vshrn_n_u16(csq23, 8)), 1));
                const uint8x16_t c_u8 = vcombine_u8(vmovn_u16(c01), vmovn_u16(c23));
                const int8x16_t in1 = vreinterpretq_s8_u8(
                    vshrq_n_u8(vqsubq_u8(c_u8, vdupq_n_u8(1)), 1));
                const int8x16_t in_vecs[2] = {in0, in1};
                if (l2_units == 16U) {
                    res_dot += finish_v11_dual_l2_transposed_neon<16U>(network, bucket, in_vecs, 2U);
                } else if (l2_units == 24U) {
                    res_dot += finish_v11_dual_l2_transposed_neon<24U>(network, bucket, in_vecs, 2U);
                } else {
                    res_dot += finish_v11_dual_l2_transposed_neon<32U>(network, bucket, in_vecs, 2U);
                }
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

// Parameterized v10/v11/v12/v13/v14 L1=16 inference using transposed
// 4-byte-chunk L1 weights (`[bucket][chunk][unit][4]`) and 16 independent
// int32x4 SDOT accumulators to hide ARM64 SDOT latency with zero stack x_q
// traffic.  Non-pairwise nets square each hidden unit (`kPerspOut =
// HiddenUnits`); pairwise v12 nets multiply the two halves of each perspective
// (`kPerspOut = HiddenUnits / 2`).
template <std::size_t HiddenUnits, bool IsPairwise>
[[nodiscard]] KOI_V10_NEON_ALWAYS_INLINE int finish_inference_v10_l16_neon_impl(
    const NnueNetwork& network,
    const std::int16_t* const own_sums,
    const std::int16_t* const opp_sums,
    const std::size_t bucket) noexcept {
    static_assert(!IsPairwise || (HiddenUnits % 32U) == 0U);
    constexpr std::size_t kPerspOut = IsPairwise ? (HiddenUnits / 2U) : HiddenUnits;
    static_assert((kPerspOut % 16U) == 0U && kPerspOut >= 16U && kPerspOut <= 512U);
    constexpr std::size_t kHeadIn = 2U * kPerspOut;
    constexpr std::size_t kChunksPerPersp = kPerspOut / 4U;
    constexpr std::size_t kBucketBytes = 2U * kChunksPerPersp * 64U;

    const int16x8_t zero_16 = vdupq_n_s16(0);
    const int16x8_t max_16 = vdupq_n_s16(static_cast<std::int16_t>(network.qa));
    const std::int8_t* const own_w = network.bottleneck_weights.data() + bucket * kHeadIn;
    const std::int8_t* const opp_w = own_w + kPerspOut;
    const std::int8_t* const l1_wt =
        network.l1_weights_transposed.data() + bucket * kBucketBytes;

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

    const std::int16_t* const persp_sums[2] = {own_sums, opp_sums};
    const std::int8_t* const persp_skip_w[2] = {own_w, opp_w};
    const std::int8_t* const persp_l1_wt[2] = {l1_wt, l1_wt + kChunksPerPersp * 64U};
    for (std::size_t persp = 0; persp < 2U; ++persp) {
        const std::int16_t* const sums = persp_sums[persp];
        const std::int8_t* const skip_w = persp_skip_w[persp];
        const std::int8_t* wt = persp_l1_wt[persp];
        for (std::size_t h = 0; h < kPerspOut; h += 16U, wt += 256U) {
            const int16x8_t a0 =
                vminq_s16(vmaxq_s16(vld1q_s16(sums + h), zero_16), max_16);
            const int16x8_t a1 =
                vminq_s16(vmaxq_s16(vld1q_s16(sums + h + 8U), zero_16), max_16);
            int16x8_t b0 = a0;
            int16x8_t b1 = a1;
            if constexpr (IsPairwise) {
                b0 = vminq_s16(vmaxq_s16(vld1q_s16(sums + kPerspOut + h), zero_16), max_16);
                b1 = vminq_s16(vmaxq_s16(vld1q_s16(sums + kPerspOut + h + 8U), zero_16), max_16);
            }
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
    }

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

[[nodiscard]] KOI_V10_NEON_ALWAYS_INLINE int finish_inference_v10_256_l16_neon(
    const NnueNetwork& network,
    const std::int16_t* const own_sums,
    const std::int16_t* const opp_sums,
    const std::size_t bucket) noexcept {
    return finish_inference_v10_l16_neon_impl<256U, false>(
        network, own_sums, opp_sums, bucket);
}

// Wider hidden-layer L1=16 variants stay out of line so they never inflate the
// H=256 fast path's icache footprint.
template <std::size_t HiddenUnits, bool IsPairwise>
[[nodiscard]]
#if defined(__clang__) || defined(__GNUC__)
__attribute__((noinline))
#endif
inline int finish_inference_v10_wide_hidden_l16_neon(
    const NnueNetwork& network,
    const std::int16_t* const own_sums,
    const std::int16_t* const opp_sums,
    const std::size_t bucket) noexcept {
    return finish_inference_v10_l16_neon_impl<HiddenUnits, IsPairwise>(
        network, own_sums, opp_sums, bucket);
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
        [[maybe_unused]] uint16x8_t c67{};
        uint16x8_t csq45{};
        [[maybe_unused]] uint16x8_t csq67{};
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

// Parameterized fused v10/v11/v12/v13/v14 inference for wide L1 (24 or 32)
// across both non-pairwise (`H=256/384/512`) and pairwise v12 (`H=256/512/768/1024`)
// networks using transposed 4-byte-chunk L1 weights and dual-bank register-resident
// SDOT accumulators (halving critical-path SDOT latency on Apple Silicon M4).
template <std::size_t HiddenUnits, std::size_t L1Units, bool IsPairwise>
[[nodiscard]]
#if defined(__clang__) || defined(__GNUC__)
__attribute__((noinline))
#endif
inline int finish_inference_v10_wide_l1_neon(
    const NnueNetwork& network,
    const std::int16_t* const own_sums,
    const std::int16_t* const opp_sums,
    const std::size_t bucket) noexcept {
    static_assert(L1Units == 24U || L1Units == 32U);
    static_assert(!IsPairwise || (HiddenUnits % 32U) == 0U);
    constexpr std::size_t kPerspOut = IsPairwise ? (HiddenUnits / 2U) : HiddenUnits;
    static_assert((kPerspOut % 16U) == 0U && kPerspOut >= 16U && kPerspOut <= 512U);
    constexpr std::size_t kHeadIn = 2U * kPerspOut;
    constexpr std::size_t kChunksPerPersp = kPerspOut / 4U;
    constexpr std::size_t kL1Vecs = L1Units / 4U;
    constexpr std::size_t kChunkBytes = L1Units * 4U;

    const int16x8_t zero_16 = vdupq_n_s16(0);
    const int16x8_t max_16 = vdupq_n_s16(static_cast<std::int16_t>(network.qa));
    const std::int8_t* const own_w = network.bottleneck_weights.data() + bucket * kHeadIn;
    const std::int8_t* const l1_wt_base =
        network.l1_weights_transposed.data() + bucket * (2U * kChunksPerPersp * kChunkBytes);

    const int32x4_t zero = vdupq_n_s32(0);
    int32x4_t acc0 = zero;
    int32x4_t acc1 = zero;
    int32x4_t acc2 = zero;
    int32x4_t acc3 = zero;
    int32x4_t ea0 = zero;
    int32x4_t ea1 = zero;
    int32x4_t ea2 = zero;
    int32x4_t ea3 = zero;
    int32x4_t ea4 = zero;
    int32x4_t ea5 = zero;
    [[maybe_unused]] int32x4_t ea6 = zero;
    [[maybe_unused]] int32x4_t ea7 = zero;
    int32x4_t eb0 = zero;
    int32x4_t eb1 = zero;
    int32x4_t eb2 = zero;
    int32x4_t eb3 = zero;
    int32x4_t eb4 = zero;
    int32x4_t eb5 = zero;
    [[maybe_unused]] int32x4_t eb6 = zero;
    [[maybe_unused]] int32x4_t eb7 = zero;

    const std::int16_t* const persp_sums[2] = {own_sums, opp_sums};
    for (std::size_t persp = 0; persp < 2U; ++persp) {
        const std::int16_t* const sums = persp_sums[persp];
        const std::int8_t* const skip_w = own_w + persp * kPerspOut;
        const std::int8_t* wt = l1_wt_base + persp * (kChunksPerPersp * kChunkBytes);
        for (std::size_t h = 0; h < kPerspOut; h += 16U, wt += 4U * kChunkBytes) {
            const int16x8_t a0 =
                vminq_s16(vmaxq_s16(vld1q_s16(sums + h), zero_16), max_16);
            const int16x8_t a1 =
                vminq_s16(vmaxq_s16(vld1q_s16(sums + h + 8U), zero_16), max_16);
            int16x8_t b0 = a0;
            int16x8_t b1 = a1;
            if constexpr (IsPairwise) {
                b0 = vminq_s16(vmaxq_s16(vld1q_s16(sums + kPerspOut + h), zero_16), max_16);
                b1 = vminq_s16(vmaxq_s16(vld1q_s16(sums + kPerspOut + h + 8U), zero_16), max_16);
            }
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

            const std::int8_t* const w0 = wt;
            ea0 = vdotq_laneq_s32(ea0, vld1q_s8(w0 + 0U), xq, 0);
            ea1 = vdotq_laneq_s32(ea1, vld1q_s8(w0 + 16U), xq, 0);
            ea2 = vdotq_laneq_s32(ea2, vld1q_s8(w0 + 32U), xq, 0);
            ea3 = vdotq_laneq_s32(ea3, vld1q_s8(w0 + 48U), xq, 0);
            ea4 = vdotq_laneq_s32(ea4, vld1q_s8(w0 + 64U), xq, 0);
            ea5 = vdotq_laneq_s32(ea5, vld1q_s8(w0 + 80U), xq, 0);
            if constexpr (L1Units == 32U) {
                ea6 = vdotq_laneq_s32(ea6, vld1q_s8(w0 + 96U), xq, 0);
                ea7 = vdotq_laneq_s32(ea7, vld1q_s8(w0 + 112U), xq, 0);
            }

            const std::int8_t* const w1 = wt + kChunkBytes;
            eb0 = vdotq_laneq_s32(eb0, vld1q_s8(w1 + 0U), xq, 1);
            eb1 = vdotq_laneq_s32(eb1, vld1q_s8(w1 + 16U), xq, 1);
            eb2 = vdotq_laneq_s32(eb2, vld1q_s8(w1 + 32U), xq, 1);
            eb3 = vdotq_laneq_s32(eb3, vld1q_s8(w1 + 48U), xq, 1);
            eb4 = vdotq_laneq_s32(eb4, vld1q_s8(w1 + 64U), xq, 1);
            eb5 = vdotq_laneq_s32(eb5, vld1q_s8(w1 + 80U), xq, 1);
            if constexpr (L1Units == 32U) {
                eb6 = vdotq_laneq_s32(eb6, vld1q_s8(w1 + 96U), xq, 1);
                eb7 = vdotq_laneq_s32(eb7, vld1q_s8(w1 + 112U), xq, 1);
            }

            const std::int8_t* const w2 = wt + 2U * kChunkBytes;
            ea0 = vdotq_laneq_s32(ea0, vld1q_s8(w2 + 0U), xq, 2);
            ea1 = vdotq_laneq_s32(ea1, vld1q_s8(w2 + 16U), xq, 2);
            ea2 = vdotq_laneq_s32(ea2, vld1q_s8(w2 + 32U), xq, 2);
            ea3 = vdotq_laneq_s32(ea3, vld1q_s8(w2 + 48U), xq, 2);
            ea4 = vdotq_laneq_s32(ea4, vld1q_s8(w2 + 64U), xq, 2);
            ea5 = vdotq_laneq_s32(ea5, vld1q_s8(w2 + 80U), xq, 2);
            if constexpr (L1Units == 32U) {
                ea6 = vdotq_laneq_s32(ea6, vld1q_s8(w2 + 96U), xq, 2);
                ea7 = vdotq_laneq_s32(ea7, vld1q_s8(w2 + 112U), xq, 2);
            }

            const std::int8_t* const w3 = wt + 3U * kChunkBytes;
            eb0 = vdotq_laneq_s32(eb0, vld1q_s8(w3 + 0U), xq, 3);
            eb1 = vdotq_laneq_s32(eb1, vld1q_s8(w3 + 16U), xq, 3);
            eb2 = vdotq_laneq_s32(eb2, vld1q_s8(w3 + 32U), xq, 3);
            eb3 = vdotq_laneq_s32(eb3, vld1q_s8(w3 + 48U), xq, 3);
            eb4 = vdotq_laneq_s32(eb4, vld1q_s8(w3 + 64U), xq, 3);
            eb5 = vdotq_laneq_s32(eb5, vld1q_s8(w3 + 80U), xq, 3);
            if constexpr (L1Units == 32U) {
                eb6 = vdotq_laneq_s32(eb6, vld1q_s8(w3 + 96U), xq, 3);
                eb7 = vdotq_laneq_s32(eb7, vld1q_s8(w3 + 112U), xq, 3);
            }
        }
    }

    const std::int64_t skip_dot =
        static_cast<std::int64_t>(vaddlvq_s32(acc0)) +
        static_cast<std::int64_t>(vaddlvq_s32(acc1)) +
        static_cast<std::int64_t>(vaddlvq_s32(acc2)) +
        static_cast<std::int64_t>(vaddlvq_s32(acc3));
    int32x4_t l1_d[kL1Vecs];
    l1_d[0] = vaddq_s32(ea0, eb0);
    l1_d[1] = vaddq_s32(ea1, eb1);
    l1_d[2] = vaddq_s32(ea2, eb2);
    l1_d[3] = vaddq_s32(ea3, eb3);
    l1_d[4] = vaddq_s32(ea4, eb4);
    l1_d[5] = vaddq_s32(ea5, eb5);
    if constexpr (L1Units == 32U) {
        l1_d[6] = vaddq_s32(ea6, eb6);
        l1_d[7] = vaddq_s32(ea7, eb7);
    }
    return scale_v10_output(
        network, bucket, skip_dot,
        finish_v10_l1_wide_dots_neon<L1Units>(network, bucket, l1_d));
}

template <std::size_t L1Units>
[[nodiscard]] KOI_V10_NEON_ALWAYS_INLINE int finish_inference_v10_256_wide_neon(
    const NnueNetwork& network,
    const std::int16_t* const own_sums,
    const std::int16_t* const opp_sums,
    const std::size_t bucket) noexcept {
    return finish_inference_v10_wide_l1_neon<256U, L1Units, false>(
        network, own_sums, opp_sums, bucket);
}

[[nodiscard]] KOI_V10_NEON_ALWAYS_INLINE int finish_inference_v12_512_l16_neon(
    const NnueNetwork& network,
    const std::int16_t* const own_sums,
    const std::int16_t* const opp_sums,
    const std::size_t bucket) noexcept {
    return finish_inference_v10_l16_neon_impl<512U, true>(
        network, own_sums, opp_sums, bucket);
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
        if (!network.l1_weights_transposed.empty()) {
            if (!is_pairwise) {
                if (hidden_units == 256U) {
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
                } else if (hidden_units == 384U) {
                    if (l1_units == 16U) {
                        return finish_inference_v10_wide_hidden_l16_neon<384U, false>(
                            network, own_sums.data(), opp_sums.data(), bucket);
                    }
                    if (l1_units == 24U) {
                        return finish_inference_v10_wide_l1_neon<384U, 24U, false>(
                            network, own_sums.data(), opp_sums.data(), bucket);
                    }
                    if (l1_units == 32U) {
                        return finish_inference_v10_wide_l1_neon<384U, 32U, false>(
                            network, own_sums.data(), opp_sums.data(), bucket);
                    }
                } else if (hidden_units == 512U) {
                    if (l1_units == 16U) {
                        return finish_inference_v10_wide_hidden_l16_neon<512U, false>(
                            network, own_sums.data(), opp_sums.data(), bucket);
                    }
                    if (l1_units == 24U) {
                        return finish_inference_v10_wide_l1_neon<512U, 24U, false>(
                            network, own_sums.data(), opp_sums.data(), bucket);
                    }
                    if (l1_units == 32U) {
                        return finish_inference_v10_wide_l1_neon<512U, 32U, false>(
                            network, own_sums.data(), opp_sums.data(), bucket);
                    }
                }
            } else {
                if (hidden_units == 512U) {
                    if (l1_units == 16U) {
                        return finish_inference_v12_512_l16_neon(
                            network, own_sums.data(), opp_sums.data(), bucket);
                    }
                    if (l1_units == 24U) {
                        return finish_inference_v10_wide_l1_neon<512U, 24U, true>(
                            network, own_sums.data(), opp_sums.data(), bucket);
                    }
                    if (l1_units == 32U) {
                        return finish_inference_v10_wide_l1_neon<512U, 32U, true>(
                            network, own_sums.data(), opp_sums.data(), bucket);
                    }
                } else if (hidden_units == 256U) {
                    if (l1_units == 16U) {
                        return finish_inference_v10_wide_hidden_l16_neon<256U, true>(
                            network, own_sums.data(), opp_sums.data(), bucket);
                    }
                    if (l1_units == 24U) {
                        return finish_inference_v10_wide_l1_neon<256U, 24U, true>(
                            network, own_sums.data(), opp_sums.data(), bucket);
                    }
                    if (l1_units == 32U) {
                        return finish_inference_v10_wide_l1_neon<256U, 32U, true>(
                            network, own_sums.data(), opp_sums.data(), bucket);
                    }
                } else if (hidden_units == 768U) {
                    if (l1_units == 16U) {
                        return finish_inference_v10_wide_hidden_l16_neon<768U, true>(
                            network, own_sums.data(), opp_sums.data(), bucket);
                    }
                    if (l1_units == 24U) {
                        return finish_inference_v10_wide_l1_neon<768U, 24U, true>(
                            network, own_sums.data(), opp_sums.data(), bucket);
                    }
                    if (l1_units == 32U) {
                        return finish_inference_v10_wide_l1_neon<768U, 32U, true>(
                            network, own_sums.data(), opp_sums.data(), bucket);
                    }
                } else if (hidden_units == 1024U) {
                    if (l1_units == 16U) {
                        return finish_inference_v10_wide_hidden_l16_neon<1024U, true>(
                            network, own_sums.data(), opp_sums.data(), bucket);
                    }
                    if (l1_units == 24U) {
                        return finish_inference_v10_wide_l1_neon<1024U, 24U, true>(
                            network, own_sums.data(), opp_sums.data(), bucket);
                    }
                    if (l1_units == 32U) {
                        return finish_inference_v10_wide_l1_neon<1024U, 32U, true>(
                            network, own_sums.data(), opp_sums.data(), bucket);
                    }
                }
            }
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
        const std::int64_t c = fast_qa255_qb64
            ? activate_qa255_qb64_scalar(l1_acc)
            : (l1_acc > 0 ? std::min<std::int64_t>((l1_acc * 512) / denom_l1,
                                                   static_cast<std::int64_t>(qa_i32))
                          : 0);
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
#if defined(__aarch64__)
        const int32x4_t sums4 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
        alignas(16) std::int32_t lane_dots[4];
        vst1q_s32(lane_dots, sums4);
        std::int64_t d0 = static_cast<std::int64_t>(l1_b_bucket[u + 0U]) + lane_dots[0];
        std::int64_t d1 = static_cast<std::int64_t>(l1_b_bucket[u + 1U]) + lane_dots[1];
        std::int64_t d2 = static_cast<std::int64_t>(l1_b_bucket[u + 2U]) + lane_dots[2];
        std::int64_t d3 = static_cast<std::int64_t>(l1_b_bucket[u + 3U]) + lane_dots[3];
#else
        std::int64_t d0 = static_cast<std::int64_t>(l1_b_bucket[u + 0U]) + sum_lanes_64(s0);
        std::int64_t d1 = static_cast<std::int64_t>(l1_b_bucket[u + 1U]) + sum_lanes_64(s1);
        std::int64_t d2 = static_cast<std::int64_t>(l1_b_bucket[u + 2U]) + sum_lanes_64(s2);
        std::int64_t d3 = static_cast<std::int64_t>(l1_b_bucket[u + 3U]) + sum_lanes_64(s3);
#endif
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

} // namespace koi::detail
