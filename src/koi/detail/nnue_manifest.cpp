#include "koi/detail/nnue_manifest.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace koi::detail {
namespace {

NnueError make_error(NnueErrorCode code, std::string message) {
    return NnueError{code, std::move(message)};
}

[[nodiscard]] constexpr bool manifest_feature_set_matches(const NnueManifest& manifest) noexcept {
    if (is_halfka_hm32_v14(manifest)) {
        return manifest.feature_set == kKoiNnueHalfkaHm32V1FeatureSet;
    }
    if (uses_halfka_hm_v2(manifest)) {
        return manifest.feature_set == kKoiNnueHalfkaHmV2FeatureSet;
    }
    if (uses_halfka_threat_features(manifest)) {
        return manifest.feature_set == kKoiNnueHalfkaThreatV5FeatureSet;
    }
    if (is_halfka_king_bucket_v1(manifest)) {
        return manifest.feature_set == kKoiNnueHalfkaKingBucketV1FeatureSet;
    }
    if (manifest.feature_set == kKoiNnueFeatureSet) {
        return manifest.layer_sizes == kKoiNnueLayerSizes;
    }
    if (manifest.feature_set == kKoiNnuePieceSquareKingPawnV2FeatureSet) {
        return manifest.layer_sizes == kKoiNnuePieceSquareKingPawnV2LayerSizes;
    }
    return false;
}

[[nodiscard]] constexpr bool is_valid_even_hidden_units(const std::uint32_t hidden_units) noexcept {
    return hidden_units >= kKoiNnueMinimumHiddenUnits &&
        hidden_units <= kKoiNnueMaximumHiddenUnits &&
        hidden_units % 2U == 0U;
}

[[nodiscard]] constexpr bool is_valid_layer_units(const std::uint32_t units,
                                                  const std::uint32_t minimum,
                                                  const std::uint32_t maximum,
                                                  const std::uint32_t alignment) noexcept {
    return units >= minimum && units <= maximum && units % alignment == 0U;
}

static_assert([]() constexpr -> bool {
    if (!is_valid_even_hidden_units(kKoiNnueMinimumHiddenUnits) ||
        !is_valid_even_hidden_units(kKoiNnueMaximumHiddenUnits) ||
        is_valid_even_hidden_units(kKoiNnueMinimumHiddenUnits - 2U) ||
        is_valid_even_hidden_units(kKoiNnueMinimumHiddenUnits + 1U) ||
        is_valid_even_hidden_units(kKoiNnueMaximumHiddenUnits + 2U)) {
        return false;
    }
    if (!is_valid_layer_units(8U, kKoiNnueMinimumL1Units, kKoiNnueMaximumL1Units, 4U) ||
        !is_valid_layer_units(128U, kKoiNnueMinimumL1Units, kKoiNnueMaximumL1Units, 4U) ||
        is_valid_layer_units(10U, kKoiNnueMinimumL1Units, kKoiNnueMaximumL1Units, 4U) ||
        is_valid_layer_units(4U, kKoiNnueMinimumL1Units, kKoiNnueMaximumL1Units, 4U)) {
        return false;
    }
    NnueManifest v14{};
    v14.version = kKoiNnueHalfkaHm32V14FormatVersion;
    v14.feature_set = kKoiNnueHalfkaHm32V1FeatureSet;
    NnueManifest v14_wrong = v14;
    v14_wrong.feature_set = kKoiNnueHalfkaHmV2FeatureSet;
    NnueManifest v11{};
    v11.version = kKoiNnueHalfkaHmV11FormatVersion;
    v11.feature_set = kKoiNnueHalfkaHmV2FeatureSet;
    NnueManifest v4{};
    v4.version = kKoiNnueHalfkaKingBucketV1FormatVersion;
    v4.feature_set = kKoiNnueHalfkaKingBucketV1FeatureSet;
    return manifest_feature_set_matches(v14) &&
        !manifest_feature_set_matches(v14_wrong) &&
        manifest_feature_set_matches(v11) &&
        manifest_feature_set_matches(v4);
}());

[[nodiscard]] std::optional<NnueError> validate_halfka_hm_manifest(const NnueManifest& manifest) {
    const std::uint32_t hidden_units = manifest.layer_sizes[1];
    const bool is_hm32 = is_halfka_hm32_v14(manifest);
    const std::uint32_t expected_inputs =
        is_hm32 ? kKoiNnueHalfkaHm32V1FeatureCount : kKoiNnueHalfkaHmV2FeatureCount;
    const std::string_view expected_feature_set =
        is_hm32 ? kKoiNnueHalfkaHm32V1FeatureSet : kKoiNnueHalfkaHmV2FeatureSet;
    const bool base_dims_ok = manifest.layer_sizes[0] == expected_inputs &&
        manifest.layer_sizes[2] == kKoiNnueOutputBucketCount &&
        is_valid_even_hidden_units(hidden_units);

    if (uses_halfka_hm_v11_l2(manifest)) {
        if (manifest.feature_set != expected_feature_set) {
            return make_error(NnueErrorCode::unsupported_feature_set,
                              is_hm32 ? "NNUE v14 requires the halfka-hm32-v1 feature set" :
                                        "NNUE v11/v12/v13 requires the halfka-hm-v2 feature set");
        }
        if (!base_dims_ok ||
            !is_valid_layer_units(halfka_v11_l1_units(manifest),
                                  kKoiNnueMinimumL1Units, kKoiNnueMaximumL1Units, 4U) ||
            !is_valid_layer_units(halfka_v11_l2_units(manifest),
                                  kKoiNnueMinimumL2Units, kKoiNnueMaximumL2Units, 4U)) {
            return make_error(
                NnueErrorCode::invalid_dimensions,
                is_hm32 ?
                    "NNUE v14 layer manifest must be 24576 inputs, even hidden units in [32, 8192], "
                    "8 output buckets, and packed L1/L2 units in [8, 128] divisible by 4" :
                    "NNUE v11/v12/v13 layer manifest must be 7680 inputs, even hidden units in [32, 8192], "
                    "8 output buckets, and packed L1/L2 units in [8, 128] divisible by 4");
        }
        return std::nullopt;
    }
    if (is_halfka_hm_v10(manifest)) {
        if (manifest.feature_set != kKoiNnueHalfkaHmV2FeatureSet) {
            return make_error(NnueErrorCode::unsupported_feature_set,
                              "NNUE v10 requires the halfka-hm-v2 feature set");
        }
        if (!base_dims_ok ||
            !is_valid_layer_units(manifest.layer_sizes[3],
                                  kKoiNnueMinimumL1Units, kKoiNnueMaximumL1Units, 4U)) {
            return make_error(
                NnueErrorCode::invalid_dimensions,
                "NNUE v10 layer manifest must be 7680 inputs, even hidden units in [32, 8192], "
                "8 output buckets, and L1 units in [8, 128] divisible by 4");
        }
        return std::nullopt;
    }
    if (manifest.feature_set != kKoiNnueHalfkaHmV2FeatureSet) {
        return make_error(NnueErrorCode::unsupported_feature_set,
                          "NNUE v9 requires the halfka-hm-v2 feature set");
    }
    if (!base_dims_ok || manifest.layer_sizes[3] != 1U) {
        return make_error(
            NnueErrorCode::invalid_dimensions,
            "NNUE v9 layer manifest must be 7680 inputs, even hidden units in [32, 8192], "
            "8 output buckets, and perspective count 1");
    }
    return std::nullopt;
}

[[nodiscard]] std::optional<NnueError> validate_halfka_king_bucket_manifest(
    const NnueManifest& manifest) {
    const std::uint32_t hidden_units = manifest.layer_sizes[1];
    if (uses_halfka_threat_features(manifest)) {
        if (manifest.feature_set != kKoiNnueHalfkaThreatV5FeatureSet) {
            return make_error(NnueErrorCode::unsupported_feature_set,
                              "NNUE v5/v6 requires the halfka-king-bucket-v1+threat-pairs-v1 feature set");
        }
        if (manifest.layer_sizes[0] != kKoiNnueHalfkaThreatV5FeatureCount ||
            manifest.layer_sizes[2] != kKoiNnueOutputBucketCount ||
            !is_valid_even_hidden_units(hidden_units) ||
            !is_valid_layer_units(manifest.layer_sizes[3],
                                  kKoiNnueMinimumL1Units, kKoiNnueMaximumL1Units, 1U)) {
            return make_error(
                NnueErrorCode::invalid_dimensions,
                "NNUE v5/v6 layer manifest must be 36864 inputs, even hidden units in [32, 8192], "
                "8 output buckets, and 8..128 L1 units");
        }
        return std::nullopt;
    }
    if (manifest.feature_set != kKoiNnueHalfkaKingBucketV1FeatureSet) {
        return make_error(NnueErrorCode::unsupported_feature_set,
                          "NNUE v4 requires the halfka-king-bucket-v1 feature set");
    }
    if (manifest.layer_sizes[0] != kKoiNnueHalfkaKingBucketV1FeatureCount ||
        manifest.layer_sizes[2] != kKoiNnueOutputBucketCount ||
        (manifest.layer_sizes[3] != 0 && manifest.layer_sizes[3] != 2U) ||
        !is_valid_even_hidden_units(hidden_units)) {
        return make_error(
            NnueErrorCode::invalid_dimensions,
            "NNUE v4 layer manifest must be 9216 inputs, even hidden units in [32, 8192], "
            "8 output buckets, and a 0 (single) or 2 (dual-perspective) head word");
    }
    return std::nullopt;
}

[[nodiscard]] std::optional<NnueError> validate_legacy_manifest(const NnueManifest& manifest) {
    if (manifest.version == kKoiNnuePerspectiveV3FormatVersion &&
        manifest.feature_set != kKoiNnuePieceSquareKingPawnV2FeatureSet) {
        return make_error(NnueErrorCode::unsupported_feature_set,
                          "NNUE v3 requires the piece-square-king-pawn-v2 feature set");
    }
    if (manifest.feature_set != kKoiNnueFeatureSet &&
        manifest.feature_set != kKoiNnuePieceSquareKingPawnV2FeatureSet) {
        return make_error(NnueErrorCode::unsupported_feature_set,
                          "unsupported Koi NNUE feature set");
    }
    const NnueLayerSizes expected = manifest.feature_set == kKoiNnueFeatureSet ?
        kKoiNnueLayerSizes : kKoiNnuePieceSquareKingPawnV2LayerSizes;
    if (manifest.layer_sizes != expected) {
        return make_error(
            NnueErrorCode::invalid_dimensions,
            manifest.feature_set == kKoiNnueFeatureSet ?
                "NNUE v1 layer dimensions must be 768, 128, 32, 1" :
                "NNUE v2 layer dimensions must be 960, 256, 32, 1");
    }
    return std::nullopt;
}

} // namespace

// Single source of truth for per-tensor element counts across every container
// version. Shared by payload sizing, in-memory manifest verification, and load.
NnueTensorLayout compute_tensor_layout(const NnueManifest& manifest) noexcept {
    NnueTensorLayout layout;
    const std::size_t input_units = manifest.layer_sizes[0];
    const std::size_t hidden_units = manifest.layer_sizes[1];
    const std::size_t output_units = manifest.layer_sizes[2];
    layout.feature_weights = input_units * hidden_units;
    layout.hidden_bias = hidden_units;
    layout.bottleneck_bias = output_units;

    if (uses_halfka_hm_v2(manifest)) {
        const std::size_t head_inputs = halfka_hm_head_inputs(manifest);
        layout.bottleneck_weights = output_units * head_inputs;
        layout.requires_halfka_hm_scale = true;
        if (uses_halfka_hm_residual(manifest)) {
            const std::size_t l1_units = halfka_hm_l1_units(manifest);
            layout.l1_weights = output_units * l1_units * head_inputs;
            layout.l1_bias = output_units * l1_units;
            layout.res_out_weights = output_units * l1_units;
            if (uses_halfka_hm_v11_l2(manifest)) {
                const std::size_t l2_units = halfka_v11_l2_units(manifest);
                layout.l2_weights = output_units * l2_units * (2U * l1_units);
                layout.l2_bias = output_units * l2_units;
                layout.res2_out_weights = output_units * l2_units;
            }
            if (uses_halfka_hm_psqt(manifest)) {
                layout.psqt_weights = input_units * output_units;
            }
        }
        return layout;
    }
    if (uses_halfka_threat_features(manifest)) {
        const std::size_t l1_units = manifest.layer_sizes[3];
        const bool has_split_diff = is_halfka_threat_v6(manifest) ||
            is_halfka_threat_v8(manifest);
        layout.l1_weights = l1_units * hidden_units;
        layout.l1_diff_weights = has_split_diff ? l1_units * hidden_units : std::size_t{0};
        layout.l1_bias = l1_units;
        layout.bottleneck_weights = output_units * l1_units;
        return layout;
    }
    if (is_halfka_king_bucket_v1(manifest)) {
        layout.bottleneck_weights = output_units * halfka_v4_head_inputs(manifest);
        return layout;
    }

    layout.bottleneck_weights = hidden_units * output_units;
    layout.output_weights = output_units;
    layout.has_output_bias = true;
    return layout;
}

std::optional<std::size_t> payload_size_for(const NnueManifest& manifest) noexcept {
    if (!manifest_feature_set_matches(manifest)) {
        return std::nullopt;
    }
    return compute_tensor_layout(manifest).payload_bytes();
}

std::optional<NnueError> validate_nnue_manifest(const NnueManifest& manifest) {
    if (manifest.magic != kKoiNnueMagic) {
        return make_error(NnueErrorCode::bad_magic, "NNUE container magic is not KOI-NNUE");
    }
    if (!is_supported_container_version(manifest.version)) {
        return make_error(NnueErrorCode::unsupported_version, "unsupported Koi NNUE container version");
    }

    std::optional<NnueError> family_error;
    if (uses_halfka_hm_v2(manifest)) {
        family_error = validate_halfka_hm_manifest(manifest);
    } else if (uses_halfka_threat_features(manifest) || is_halfka_king_bucket_v1(manifest)) {
        family_error = validate_halfka_king_bucket_manifest(manifest);
    } else {
        family_error = validate_legacy_manifest(manifest);
    }
    if (family_error.has_value()) {
        return family_error;
    }

    if (manifest.quantization != kKoiNnueQuantization) {
        return make_error(NnueErrorCode::unsupported_quantization,
                          "only int16/int8 Koi NNUE quantization is supported");
    }
    return std::nullopt;
}

bool nnue_arrays_match_manifest(const NnueNetwork& network) noexcept {
    const NnueTensorLayout layout = compute_tensor_layout(network.manifest);
    if (layout.requires_halfka_hm_scale &&
        (network.qa < 1U || network.qb < 1U ||
         network.eval_scale < 1U || network.eval_scale > kKoiNnueMaximumEvalScale)) {
        return false;
    }
    const bool base_match =
        network.feature_weights.size() == layout.feature_weights &&
        network.hidden_bias.size() == layout.hidden_bias &&
        network.bottleneck_weights.size() == layout.bottleneck_weights &&
        network.bottleneck_bias.size() == layout.bottleneck_bias &&
        network.output_weights.size() == layout.output_weights;
    if (!base_match) {
        return false;
    }
    if (uses_halfka_hm_v2(network.manifest)) {
        return network.l1_weights.size() == layout.l1_weights &&
            network.l1_diff_weights.size() == layout.l1_diff_weights &&
            network.l1_bias.size() == layout.l1_bias &&
            network.res_out_weights.size() == layout.res_out_weights &&
            network.l2_weights.size() == layout.l2_weights &&
            network.l2_bias.size() == layout.l2_bias &&
            network.res2_out_weights.size() == layout.res2_out_weights &&
            network.psqt_weights.size() == layout.psqt_weights;
    }
    if (uses_halfka_threat_features(network.manifest)) {
        return network.l1_weights.size() == layout.l1_weights &&
            network.l1_diff_weights.size() == layout.l1_diff_weights &&
            network.l1_bias.size() == layout.l1_bias;
    }
    return true;
}

bool nnue_network_is_usable(const NnueNetwork& network) {
    return !validate_nnue_manifest(network.manifest).has_value() &&
        nnue_arrays_match_manifest(network);
}

} // namespace koi::detail
