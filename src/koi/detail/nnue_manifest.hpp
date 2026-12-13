#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

#include "koi/nnue.hpp"

namespace koi::detail {

// True for every container that uses the halfka-only layout: the historical v4
// container and, from 1.1.4, the version-8 container.  Version 8 carries either
// layout, so the input width decides: 9216 inputs is the halfka-only form, and
// `is_halfka_threat_v8` claims the 36864-input threat form.  Both predicates are
// used while parsing the header, before the feature-set string is available, so
// they must only consult the version and the layer sizes.
[[nodiscard]] constexpr bool is_halfka_king_bucket_v1(
    const NnueManifest& manifest) noexcept {
    if (manifest.version == kKoiNnueHalfkaKingBucketV1FormatVersion) {
        return true;
    }
    return manifest.version == kKoiNnueHalfkaThreatV8FormatVersion &&
        manifest.layer_sizes[0] == kKoiNnueHalfkaKingBucketV1FeatureCount;
}

// Dual-perspective HalfKA v4 (`layer_sizes[3] == 2`): concatenates the
// side-to-move's `hidden / 2` CReLU pair products and the opponent's
// `hidden / 2` CReLU pair products into a `hidden`-wide vector feeding the
// 8 piece-count output buckets.
[[nodiscard]] constexpr bool is_halfka_dual_v4(
    const NnueManifest& manifest) noexcept {
    return is_halfka_king_bucket_v1(manifest) && manifest.layer_sizes[3] == 2U;
}

[[nodiscard]] constexpr std::size_t halfka_v4_head_inputs(
    const NnueManifest& manifest) noexcept {
    const std::size_t hidden_units = manifest.layer_sizes[1];
    return is_halfka_dual_v4(manifest) ? hidden_units : (hidden_units / 2U);
}

[[nodiscard]] constexpr bool is_halfka_threat_v5(
    const NnueManifest& manifest) noexcept {
    return manifest.version == kKoiNnueHalfkaThreatV5FormatVersion;
}

[[nodiscard]] constexpr bool is_halfka_threat_v6(
    const NnueManifest& manifest) noexcept {
    return manifest.version == kKoiNnueHalfkaThreatV6FormatVersion;
}

// The version-8 container carries either layout; only the 36864-input form has
// the threat-pair inputs and the antisymmetric diff head.
[[nodiscard]] constexpr bool is_halfka_threat_v8(
    const NnueManifest& manifest) noexcept {
    return manifest.version == kKoiNnueHalfkaThreatV8FormatVersion &&
        manifest.layer_sizes[0] == kKoiNnueHalfkaThreatV5FeatureCount;
}

[[nodiscard]] constexpr bool is_halfka_hm_v9(
    const NnueManifest& manifest) noexcept {
    return manifest.version == kKoiNnueHalfkaHmV9FormatVersion;
}

[[nodiscard]] constexpr bool is_halfka_hm_v10(
    const NnueManifest& manifest) noexcept {
    return manifest.version == kKoiNnueHalfkaHmV10FormatVersion;
}

[[nodiscard]] constexpr bool is_halfka_hm_v11(
    const NnueManifest& manifest) noexcept {
    return manifest.version == kKoiNnueHalfkaHmV11FormatVersion;
}

[[nodiscard]] constexpr bool is_halfka_hm_v12(
    const NnueManifest& manifest) noexcept {
    return manifest.version == kKoiNnueHalfkaHmV12FormatVersion;
}

[[nodiscard]] constexpr bool is_halfka_hm_v13(
    const NnueManifest& manifest) noexcept {
    return manifest.version == kKoiNnueHalfkaHmV13FormatVersion;
}

[[nodiscard]] constexpr bool is_halfka_hm32_v14(
    const NnueManifest& manifest) noexcept {
    return manifest.version == kKoiNnueHalfkaHm32V14FormatVersion;
}

[[nodiscard]] constexpr bool uses_halfka_hm_psqt(
    const NnueManifest& manifest) noexcept {
    return is_halfka_hm_v13(manifest);
}

[[nodiscard]] constexpr bool uses_halfka_hm_v11_l2(
    const NnueManifest& manifest) noexcept {
    return is_halfka_hm_v11(manifest) || is_halfka_hm_v12(manifest) ||
        is_halfka_hm_v13(manifest) || is_halfka_hm32_v14(manifest);
}

[[nodiscard]] constexpr bool uses_halfka_hm_residual(
    const NnueManifest& manifest) noexcept {
    return is_halfka_hm_v10(manifest) || is_halfka_hm_v11(manifest) ||
        is_halfka_hm_v12(manifest) || is_halfka_hm_v13(manifest) ||
        is_halfka_hm32_v14(manifest);
}

[[nodiscard]] constexpr std::size_t halfka_hm_head_inputs(
    const NnueManifest& manifest) noexcept {
    const std::size_t hidden_units = manifest.layer_sizes[1];
    return is_halfka_hm_v12(manifest) ? hidden_units : (2U * hidden_units);
}

[[nodiscard]] constexpr std::uint32_t halfka_v11_l1_units(
    const NnueManifest& manifest) noexcept {
    return manifest.layer_sizes[3] & 0xFFFFU;
}

[[nodiscard]] constexpr std::uint32_t halfka_v11_l2_units(
    const NnueManifest& manifest) noexcept {
    return (manifest.layer_sizes[3] >> 16U) & 0xFFFFU;
}

[[nodiscard]] constexpr std::uint32_t pack_halfka_v11_head_word(
    const std::uint32_t l1_units, const std::uint32_t l2_units) noexcept {
    return (l2_units << 16U) | (l1_units & 0xFFFFU);
}

[[nodiscard]] constexpr std::uint32_t halfka_hm_l1_units(
    const NnueManifest& manifest) noexcept {
    return uses_halfka_hm_v11_l2(manifest) ? halfka_v11_l1_units(manifest) : manifest.layer_sizes[3];
}

[[nodiscard]] constexpr bool uses_halfka_hm_v2(
    const NnueManifest& manifest) noexcept {
    return is_halfka_hm_v9(manifest) || uses_halfka_hm_residual(manifest);
}

// Versions 5 and 6 share the feature set, the header skeleton, and the
// incremental path; only the L1 stage and the payload size differ.
[[nodiscard]] constexpr bool uses_halfka_threat_features(
    const NnueManifest& manifest) noexcept {
    return is_halfka_threat_v5(manifest) || is_halfka_threat_v6(manifest) ||
        is_halfka_threat_v8(manifest);
}

struct NnueTensorLayout {
    std::size_t feature_weights = 0;
    std::size_t hidden_bias = 0;
    std::size_t l1_weights = 0;
    std::size_t l1_diff_weights = 0;
    std::size_t l1_bias = 0;
    std::size_t bottleneck_weights = 0;
    std::size_t bottleneck_bias = 0;
    std::size_t res_out_weights = 0;
    std::size_t l2_weights = 0;
    std::size_t l2_bias = 0;
    std::size_t res2_out_weights = 0;
    std::size_t psqt_weights = 0;
    std::size_t output_weights = 0;
    bool has_output_bias = false;
    bool requires_halfka_hm_scale = false;

    [[nodiscard]] constexpr std::size_t payload_bytes() const noexcept {
        return feature_weights * sizeof(std::int16_t) +
            hidden_bias * sizeof(std::int32_t) +
            l1_weights * sizeof(std::int8_t) +
            l1_diff_weights * sizeof(std::int8_t) +
            l1_bias * sizeof(std::int32_t) +
            bottleneck_weights * sizeof(std::int8_t) +
            bottleneck_bias * sizeof(std::int32_t) +
            res_out_weights * sizeof(std::int16_t) +
            l2_weights * sizeof(std::int8_t) +
            l2_bias * sizeof(std::int32_t) +
            res2_out_weights * sizeof(std::int16_t) +
            psqt_weights * sizeof(std::int16_t) +
            output_weights * sizeof(std::int8_t) +
            (has_output_bias ? sizeof(std::int32_t) : std::size_t{0});
    }
};

[[nodiscard]] NnueTensorLayout compute_tensor_layout(const NnueManifest& manifest) noexcept;
[[nodiscard]] std::optional<std::size_t> payload_size_for(const NnueManifest& manifest) noexcept;

[[nodiscard]] constexpr bool is_supported_container_version(const std::uint32_t version) noexcept {
    switch (version) {
        case kKoiNnueFormatVersion:
        case kKoiNnuePerspectiveV3FormatVersion:
        case kKoiNnueHalfkaKingBucketV1FormatVersion:
        case kKoiNnueHalfkaThreatV5FormatVersion:
        case kKoiNnueHalfkaThreatV6FormatVersion:
        case kKoiNnueHalfkaThreatV8FormatVersion:
        case kKoiNnueHalfkaHmV9FormatVersion:
        case kKoiNnueHalfkaHmV10FormatVersion:
        case kKoiNnueHalfkaHmV11FormatVersion:
        case kKoiNnueHalfkaHmV12FormatVersion:
        case kKoiNnueHalfkaHmV13FormatVersion:
        case kKoiNnueHalfkaHm32V14FormatVersion:
            return true;
        default:
            return false;
    }
}

static_assert([]() constexpr -> bool {
    if (!is_supported_container_version(kKoiNnueFormatVersion) ||
        !is_supported_container_version(kKoiNnueHalfkaHm32V14FormatVersion) ||
        is_supported_container_version(0U) ||
        is_supported_container_version(1U) ||
        is_supported_container_version(7U) ||
        is_supported_container_version(15U)) {
        return false;
    }
    const std::uint32_t packed = pack_halfka_v11_head_word(16U, 32U);
    NnueManifest v11{};
    v11.version = kKoiNnueHalfkaHmV11FormatVersion;
    v11.layer_sizes = {kKoiNnueHalfkaHmV2FeatureCount, 256U, kKoiNnueOutputBucketCount, packed};
    NnueManifest v8_halfka{};
    v8_halfka.version = kKoiNnueHalfkaThreatV8FormatVersion;
    v8_halfka.layer_sizes = {kKoiNnueHalfkaKingBucketV1FeatureCount, 128U, kKoiNnueOutputBucketCount, 2U};
    NnueManifest v8_threat{};
    v8_threat.version = kKoiNnueHalfkaThreatV8FormatVersion;
    v8_threat.layer_sizes = {kKoiNnueHalfkaThreatV5FeatureCount, 128U, kKoiNnueOutputBucketCount, 16U};
    NnueTensorLayout layout{};
    layout.feature_weights = 10U;
    layout.hidden_bias = 2U;
    layout.has_output_bias = true;
    return halfka_v11_l1_units(v11) == 16U &&
        halfka_v11_l2_units(v11) == 32U &&
        halfka_hm_l1_units(v11) == 16U &&
        halfka_hm_head_inputs(v11) == 512U &&
        is_halfka_king_bucket_v1(v8_halfka) && !is_halfka_threat_v8(v8_halfka) &&
        is_halfka_dual_v4(v8_halfka) && halfka_v4_head_inputs(v8_halfka) == 128U &&
        is_halfka_threat_v8(v8_threat) && !is_halfka_king_bucket_v1(v8_threat) &&
        layout.payload_bytes() == 10U * 2U + 2U * 4U + 4U;
}());

[[nodiscard]] std::optional<NnueError> validate_nnue_manifest(const NnueManifest& manifest);
[[nodiscard]] bool nnue_arrays_match_manifest(const NnueNetwork& network) noexcept;
[[nodiscard]] bool nnue_network_is_usable(const NnueNetwork& network);

} // namespace koi::detail
