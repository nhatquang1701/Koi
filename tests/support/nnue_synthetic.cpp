// Test-only synthetic NNUE fixtures.
//
// These factories used to live in the shipped engine (src/koi/nnue.cpp) even
// though only tests and the koi-nnue-fixture development tool use them.  They
// are defined here so the engine library contains no synthetic-network code;
// the member declarations remain in nnue.hpp for source compatibility.

#include <cstddef>
#include <cstdint>
#include <string>

#include "koi/nnue.hpp"

namespace koi::test {

NnueNetwork synthetic_network() {
    NnueNetwork network;
    network.manifest.magic = std::string(kKoiNnueMagic);
    network.manifest.version = kKoiNnueFormatVersion;
    network.manifest.layer_sizes = kKoiNnueLayerSizes;
    network.manifest.feature_set = std::string(kKoiNnueFeatureSet);
    network.manifest.quantization = std::string(kKoiNnueQuantization);
    const std::size_t input_units = kKoiNnueLayerSizes[0];
    const std::size_t hidden_units = kKoiNnueLayerSizes[1];
    const std::size_t bottleneck_units = kKoiNnueLayerSizes[2];
    network.feature_weights.resize(input_units * hidden_units);
    network.hidden_bias.resize(hidden_units);
    network.bottleneck_weights.resize(hidden_units * bottleneck_units);
    network.bottleneck_bias.resize(bottleneck_units);
    network.output_weights.resize(bottleneck_units);
    for (std::size_t index = 0; index < network.feature_weights.size(); ++index) {
        network.feature_weights[index] = static_cast<std::int16_t>(static_cast<int>(index % 5U) - 2);
    }
    for (std::size_t index = 0; index < network.hidden_bias.size(); ++index) {
        network.hidden_bias[index] = static_cast<std::int32_t>(index) - 1;
    }
    for (std::size_t index = 0; index < network.bottleneck_weights.size(); ++index) {
        network.bottleneck_weights[index] = static_cast<std::int8_t>(static_cast<int>(index % 3U) - 1);
    }
    for (std::size_t index = 0; index < network.bottleneck_bias.size(); ++index) {
        network.bottleneck_bias[index] = static_cast<std::int32_t>(index) - 1;
        network.output_weights[index] = static_cast<std::int8_t>((index % 3U) + 1U);
    }
    return network;
}

NnueNetwork synthetic_network_v2() {
    NnueNetwork network = synthetic_network();
    network.manifest.layer_sizes = kKoiNnuePieceSquareKingPawnV2LayerSizes;
    network.manifest.feature_set = std::string(kKoiNnuePieceSquareKingPawnV2FeatureSet);
    const std::size_t input_units = network.manifest.layer_sizes[0];
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    const std::size_t bottleneck_units = network.manifest.layer_sizes[2];
    network.feature_weights.resize(input_units * hidden_units);
    network.hidden_bias.resize(hidden_units);
    network.bottleneck_weights.resize(hidden_units * bottleneck_units);
    network.bottleneck_bias.resize(bottleneck_units);
    network.output_weights.resize(bottleneck_units);
    for (std::size_t index = 0; index < network.feature_weights.size(); ++index) {
        network.feature_weights[index] = static_cast<std::int16_t>(static_cast<int>(index % 5U) - 2);
    }
    for (std::size_t index = 0; index < network.hidden_bias.size(); ++index) {
        network.hidden_bias[index] = static_cast<std::int32_t>(index) - 1;
    }
    for (std::size_t index = 0; index < network.bottleneck_weights.size(); ++index) {
        network.bottleneck_weights[index] = static_cast<std::int8_t>(static_cast<int>(index % 3U) - 1);
    }
    for (std::size_t index = 0; index < network.bottleneck_bias.size(); ++index) {
        network.bottleneck_bias[index] = static_cast<std::int32_t>(index) - 1;
        network.output_weights[index] = static_cast<std::int8_t>((index % 3U) + 1U);
    }
    return network;
}

NnueNetwork synthetic_network_v4() {
    NnueNetwork network;
    network.manifest.magic = std::string(kKoiNnueMagic);
    network.manifest.version = kKoiNnueHalfkaKingBucketV1FormatVersion;
    network.manifest.layer_sizes = {
        kKoiNnueHalfkaKingBucketV1FeatureCount, 32, kKoiNnueOutputBucketCount, 0};
    network.manifest.feature_set = std::string(kKoiNnueHalfkaKingBucketV1FeatureSet);
    network.manifest.quantization = std::string(kKoiNnueQuantization);
    network.hidden_shift = 7;
    network.output_shift = 15;
    const std::size_t input_units = network.manifest.layer_sizes[0];
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    const std::size_t output_buckets = network.manifest.layer_sizes[2];
    network.feature_weights.resize(input_units * hidden_units);
    network.hidden_bias.resize(hidden_units);
    network.bottleneck_weights.resize(output_buckets * (hidden_units / 2U));
    network.bottleneck_bias.resize(output_buckets);
    for (std::size_t index = 0; index < network.feature_weights.size(); ++index) {
        network.feature_weights[index] = static_cast<std::int16_t>(static_cast<int>(index % 5U) - 2);
    }
    for (std::size_t index = 0; index < network.hidden_bias.size(); ++index) {
        network.hidden_bias[index] = static_cast<std::int32_t>(index) - 1;
    }
    for (std::size_t index = 0; index < network.bottleneck_weights.size(); ++index) {
        network.bottleneck_weights[index] = static_cast<std::int8_t>(static_cast<int>(index % 3U) - 1);
    }
    for (std::size_t index = 0; index < network.bottleneck_bias.size(); ++index) {
        network.bottleneck_bias[index] = static_cast<std::int32_t>(index) - 1;
    }
    return network;
}

NnueNetwork synthetic_network_v5() {
    NnueNetwork network;
    network.manifest.magic = std::string(kKoiNnueMagic);
    network.manifest.version = kKoiNnueHalfkaThreatV5FormatVersion;
    network.manifest.layer_sizes = {
        kKoiNnueHalfkaThreatV5FeatureCount, 32, kKoiNnueOutputBucketCount, 8};
    network.manifest.feature_set = std::string(kKoiNnueHalfkaThreatV5FeatureSet);
    network.manifest.quantization = std::string(kKoiNnueQuantization);
    network.hidden_shift = 7;
    network.l1_shift = 6;
    network.output_shift = 12;
    const std::size_t input_units = network.manifest.layer_sizes[0];
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    const std::size_t output_buckets = network.manifest.layer_sizes[2];
    const std::size_t l1_units = network.manifest.layer_sizes[3];
    network.feature_weights.resize(input_units * hidden_units);
    network.hidden_bias.resize(hidden_units);
    network.l1_weights.resize(l1_units * hidden_units);
    network.l1_bias.resize(l1_units);
    network.bottleneck_weights.resize(output_buckets * l1_units);
    network.bottleneck_bias.resize(output_buckets);
    for (std::size_t index = 0; index < network.feature_weights.size(); ++index) {
        network.feature_weights[index] = static_cast<std::int16_t>(static_cast<int>(index % 5U) - 2);
    }
    for (std::size_t index = 0; index < network.hidden_bias.size(); ++index) {
        network.hidden_bias[index] = static_cast<std::int32_t>(index) - 1;
    }
    for (std::size_t index = 0; index < network.l1_weights.size(); ++index) {
        network.l1_weights[index] = static_cast<std::int8_t>(static_cast<int>(index % 3U) - 1);
    }
    for (std::size_t index = 0; index < network.l1_bias.size(); ++index) {
        network.l1_bias[index] = static_cast<std::int32_t>(index) - 1;
    }
    for (std::size_t index = 0; index < network.bottleneck_weights.size(); ++index) {
        network.bottleneck_weights[index] = static_cast<std::int8_t>(static_cast<int>(index % 3U) - 1);
    }
    for (std::size_t index = 0; index < network.bottleneck_bias.size(); ++index) {
        network.bottleneck_bias[index] = static_cast<std::int32_t>(index) - 1;
    }
    return network;
}

NnueNetwork synthetic_network_v6() {
    NnueNetwork network = synthetic_network_v5();
    network.manifest.version = kKoiNnueHalfkaThreatV6FormatVersion;
    network.l1_diff_weights.resize(network.l1_weights.size());
    for (std::size_t index = 0; index < network.l1_diff_weights.size(); ++index) {
        network.l1_diff_weights[index] =
            static_cast<std::int8_t>((index % 2U == 0U) ? 1 : -1);
    }
    return network;
}

NnueNetwork synthetic_network_v9(const std::uint32_t hidden_units) {
    NnueNetwork network;
    network.manifest.magic = std::string(kKoiNnueMagic);
    network.manifest.version = kKoiNnueHalfkaHmV9FormatVersion;
    network.manifest.layer_sizes = {
        kKoiNnueHalfkaHmV2FeatureCount, hidden_units, kKoiNnueOutputBucketCount, 1};
    network.manifest.feature_set = std::string(kKoiNnueHalfkaHmV2FeatureSet);
    network.manifest.quantization = std::string(kKoiNnueQuantization);
    network.qa = 255;
    network.qb = 64;
    network.eval_scale = 400;
    const std::size_t input_units = network.manifest.layer_sizes[0];
    const std::size_t output_buckets = network.manifest.layer_sizes[2];
    network.feature_weights.resize(input_units * hidden_units);
    network.hidden_bias.resize(hidden_units);
    network.bottleneck_weights.resize(output_buckets * (2U * hidden_units));
    network.bottleneck_bias.resize(output_buckets);
    for (std::size_t index = 0; index < network.feature_weights.size(); ++index) {
        network.feature_weights[index] =
            static_cast<std::int16_t>(static_cast<int>((index * 17U) % 101U) - 50);
    }
    for (std::size_t index = 0; index < network.hidden_bias.size(); ++index) {
        network.hidden_bias[index] = static_cast<std::int32_t>(index % 31U) - 10;
    }
    for (std::size_t index = 0; index < network.bottleneck_weights.size(); ++index) {
        network.bottleneck_weights[index] =
            static_cast<std::int8_t>(static_cast<int>((index * 29U) % 121U) - 60);
    }
    for (std::size_t index = 0; index < network.bottleneck_bias.size(); ++index) {
        network.bottleneck_bias[index] = static_cast<std::int32_t>(index * 4096) - 8192;
    }
    return network;
}

NnueNetwork synthetic_network_v10(const std::uint32_t hidden_units,
                                  const std::uint32_t l1_units) {
    NnueNetwork network = synthetic_network_v9(hidden_units);
    network.manifest.version = kKoiNnueHalfkaHmV10FormatVersion;
    network.manifest.layer_sizes = {
        kKoiNnueHalfkaHmV2FeatureCount, hidden_units, kKoiNnueOutputBucketCount, l1_units};
    const std::size_t output_buckets = network.manifest.layer_sizes[2];
    const std::size_t two_h = 2U * hidden_units;
    network.l1_weights.resize(output_buckets * l1_units * two_h);
    network.l1_bias.resize(output_buckets * l1_units);
    network.res_out_weights.resize(output_buckets * l1_units);
    for (std::size_t index = 0; index < network.l1_weights.size(); ++index) {
        // Cover the full signed int8 range including -128 edge values.
        const int v = static_cast<int>((index * 37U) % 256U) - 128;
        network.l1_weights[index] = static_cast<std::int8_t>(v);
    }
    for (std::size_t index = 0; index < network.l1_bias.size(); ++index) {
        network.l1_bias[index] =
            static_cast<std::int32_t>((index * 193U) % 4001U) - 1200;
    }
    for (std::size_t index = 0; index < network.res_out_weights.size(); ++index) {
        network.res_out_weights[index] =
            static_cast<std::int16_t>(static_cast<int>((index * 53U) % 301U) - 150);
    }
    return network;
}

NnueNetwork synthetic_network_v11(const std::uint32_t hidden_units,
                                  const std::uint32_t l1_units,
                                  const std::uint32_t l2_units) {
    NnueNetwork network = synthetic_network_v10(hidden_units, l1_units);
    network.manifest.version = kKoiNnueHalfkaHmV11FormatVersion;
    network.manifest.layer_sizes = {
        kKoiNnueHalfkaHmV2FeatureCount, hidden_units, kKoiNnueOutputBucketCount,
        (l2_units << 16U) | (l1_units & 0xFFFFU)};
    const std::size_t output_buckets = network.manifest.layer_sizes[2];
    const std::size_t two_l1 = 2U * l1_units;
    network.l2_weights.resize(output_buckets * l2_units * two_l1);
    network.l2_bias.resize(output_buckets * l2_units);
    network.res2_out_weights.resize(output_buckets * l2_units);
    for (std::size_t index = 0; index < network.l2_weights.size(); ++index) {
        // Cover the full signed int8 range including -128 edge values.
        const int v = static_cast<int>((index * 43U) % 256U) - 128;
        network.l2_weights[index] = static_cast<std::int8_t>(v);
    }
    for (std::size_t index = 0; index < network.l2_bias.size(); ++index) {
        network.l2_bias[index] =
            static_cast<std::int32_t>((index * 211U) % 4001U) - 1000;
    }
    for (std::size_t index = 0; index < network.res2_out_weights.size(); ++index) {
        network.res2_out_weights[index] =
            static_cast<std::int16_t>(static_cast<int>((index * 61U) % 301U) - 150);
    }
    return network;
}

NnueNetwork synthetic_network_v12(const std::uint32_t hidden_units,
                                  const std::uint32_t l1_units,
                                  const std::uint32_t l2_units) {
    NnueNetwork network;
    network.manifest.magic = std::string(kKoiNnueMagic);
    network.manifest.version = kKoiNnueHalfkaHmV12FormatVersion;
    network.manifest.layer_sizes = {
        kKoiNnueHalfkaHmV2FeatureCount, hidden_units, kKoiNnueOutputBucketCount,
        (l2_units << 16U) | (l1_units & 0xFFFFU)};
    network.manifest.feature_set = std::string(kKoiNnueHalfkaHmV2FeatureSet);
    network.manifest.quantization = std::string(kKoiNnueQuantization);
    network.qa = 255;
    network.qb = 64;
    network.eval_scale = 400;
    const std::size_t input_units = network.manifest.layer_sizes[0];
    const std::size_t output_buckets = network.manifest.layer_sizes[2];
    const std::size_t head_inputs = hidden_units;
    const std::size_t two_l1 = 2U * l1_units;
    network.feature_weights.resize(input_units * hidden_units);
    network.hidden_bias.resize(hidden_units);
    network.bottleneck_weights.resize(output_buckets * head_inputs);
    network.bottleneck_bias.resize(output_buckets);
    network.l1_weights.resize(output_buckets * l1_units * head_inputs);
    network.l1_bias.resize(output_buckets * l1_units);
    network.res_out_weights.resize(output_buckets * l1_units);
    network.l2_weights.resize(output_buckets * l2_units * two_l1);
    network.l2_bias.resize(output_buckets * l2_units);
    network.res2_out_weights.resize(output_buckets * l2_units);
    for (std::size_t index = 0; index < network.feature_weights.size(); ++index) {
        network.feature_weights[index] =
            static_cast<std::int16_t>(static_cast<int>((index * 19U) % 101U) - 50);
    }
    for (std::size_t index = 0; index < network.hidden_bias.size(); ++index) {
        network.hidden_bias[index] = static_cast<std::int32_t>(index % 37U) - 10;
    }
    for (std::size_t index = 0; index < network.bottleneck_weights.size(); ++index) {
        network.bottleneck_weights[index] =
            static_cast<std::int8_t>(static_cast<int>((index * 29U) % 121U) - 60);
    }
    for (std::size_t index = 0; index < network.bottleneck_bias.size(); ++index) {
        network.bottleneck_bias[index] = static_cast<std::int32_t>(index * 4096) - 8192;
    }
    for (std::size_t index = 0; index < network.l1_weights.size(); ++index) {
        const int v = static_cast<int>((index * 37U) % 256U) - 128;
        network.l1_weights[index] = static_cast<std::int8_t>(v);
    }
    for (std::size_t index = 0; index < network.l1_bias.size(); ++index) {
        network.l1_bias[index] =
            static_cast<std::int32_t>((index * 193U) % 4001U) - 1200;
    }
    for (std::size_t index = 0; index < network.res_out_weights.size(); ++index) {
        network.res_out_weights[index] =
            static_cast<std::int16_t>(static_cast<int>((index * 53U) % 301U) - 150);
    }
    for (std::size_t index = 0; index < network.l2_weights.size(); ++index) {
        const int v = static_cast<int>((index * 43U) % 256U) - 128;
        network.l2_weights[index] = static_cast<std::int8_t>(v);
    }
    for (std::size_t index = 0; index < network.l2_bias.size(); ++index) {
        network.l2_bias[index] =
            static_cast<std::int32_t>((index * 211U) % 4001U) - 1000;
    }
    for (std::size_t index = 0; index < network.res2_out_weights.size(); ++index) {
        network.res2_out_weights[index] =
            static_cast<std::int16_t>(static_cast<int>((index * 61U) % 301U) - 150);
    }
    return network;
}

NnueNetwork synthetic_network_v13(const std::uint32_t hidden_units,
                                  const std::uint32_t l1_units,
                                  const std::uint32_t l2_units) {
    NnueNetwork network = synthetic_network_v11(hidden_units, l1_units, l2_units);
    network.manifest.version = kKoiNnueHalfkaHmV13FormatVersion;
    const std::size_t input_units = network.manifest.layer_sizes[0];
    const std::size_t output_buckets = network.manifest.layer_sizes[2];
    network.psqt_weights.resize(input_units * output_buckets);
    for (std::size_t index = 0; index < network.psqt_weights.size(); ++index) {
        // Cover realistic piece-square centipawn magnitudes at Q_PSQT = 16 (+/- 1200 cp).
        network.psqt_weights[index] =
            static_cast<std::int16_t>(static_cast<int>((index * 173U) % 38'401U) - 19'200);
    }
    return network;
}

NnueNetwork synthetic_network_v14(const std::uint32_t hidden_units,
                                  const std::uint32_t l1_units,
                                  const std::uint32_t l2_units) {
    NnueNetwork network = synthetic_network_v11(hidden_units, l1_units, l2_units);
    network.manifest.version = kKoiNnueHalfkaHm32V14FormatVersion;
    network.manifest.feature_set = std::string(kKoiNnueHalfkaHm32V1FeatureSet);
    network.manifest.layer_sizes[0] = kKoiNnueHalfkaHm32V1FeatureCount;
    network.feature_weights.resize(
        static_cast<std::size_t>(kKoiNnueHalfkaHm32V1FeatureCount) * hidden_units);
    for (std::size_t index = 0; index < network.feature_weights.size(); ++index) {
        network.feature_weights[index] =
            static_cast<std::int16_t>(static_cast<int>((index * 37U + 11U) % 31U) - 15);
    }
    return network;
}

} // namespace koi::test
