#include <filesystem>
#include <fstream>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "../../support/material_evaluator.hpp"
#include "koi/detail/nnue_kernels.hpp"
#include "koi/detail/nnue_manifest.hpp"
#include "koi/detail/uci_support.hpp"
#include "koi/evaluation_features.hpp"
#include "koi/nnue.hpp"
#include "../../support/nnue_synthetic.hpp"

#include "koi_test_support.hpp"

namespace {

using koi::test::require;

std::optional<std::filesystem::path> external_container_path;

std::string hex_digest(const std::array<std::uint8_t, 32>& digest) {
    static constexpr char kDigits[] = "0123456789abcdef";
    std::string text;
    text.reserve(64);
    for (const std::uint8_t byte : digest) {
        text.push_back(kDigits[byte >> 4]);
        text.push_back(kDigits[byte & 0x0FU]);
    }
    return text;
}

constexpr std::array<std::uint8_t, 32> kExpectedV5Digest{
    0xd9, 0x10, 0x2b, 0x1c, 0x9e, 0x30, 0x11, 0xb2,
    0x2f, 0x98, 0x15, 0x09, 0x1e, 0xff, 0x54, 0xb1,
    0x37, 0x69, 0xb8, 0x1e, 0x3b, 0x2d, 0xea, 0xeb,
    0xbe, 0x58, 0x2a, 0xb8, 0x57, 0x0a, 0x68, 0xdb};

// SHA-256 of the synthetic_v6 payload (feature weights, hidden bias,
// l1_weights, l1_diff_weights, l1_bias, head weights, head bias).
constexpr std::array<std::uint8_t, 32> kExpectedV6Digest{
    0x70, 0xe7, 0x4a, 0x3b, 0xb7, 0x1a, 0x08, 0x6e,
    0xb2, 0x58, 0xe6, 0xfc, 0xda, 0x56, 0x82, 0x21,
    0xe5, 0x6d, 0x53, 0x57, 0xae, 0xfa, 0x2d, 0xc9,
    0xa7, 0x2c, 0xeb, 0xd6, 0x29, 0x19, 0xc2, 0xf3};

// Pinned integer score of the synthetic_v6 fixture on the startpos, computed
// by the v6 formula in reference_v6_score.
constexpr int kExpectedV6GoldenScore = -1;

koi::GameState require_state(std::string_view fen) {
    return koi::test::require_value(koi::GameState::from_fen(fen),
                                    "test FEN must construct a game state");
}

void test_container_round_trip_and_validation() {
    const koi::NnueNetwork network = koi::test::synthetic_network();
    const auto encoded = koi::NnueLoader::serialize(network);
    require(encoded.has_value(), "synthetic NNUE network must serialize");

    const auto decoded = koi::NnueLoader::load(*encoded);
    require(decoded.has_value(), "serialized NNUE network must load");
    require(decoded->manifest.layer_sizes[0] == koi::kKoiNnueFeatureCount &&
                decoded->manifest.layer_sizes == koi::NnueLayerSizes{768, 128, 32, 1} &&
                decoded->manifest.feature_set == "piece-square-v1" &&
                decoded->manifest.quantization == "int16/int8" &&
                decoded->manifest.network_sha256 == std::array<std::uint8_t, 32>{
                    0xe8, 0x11, 0xb6, 0x99, 0x4a, 0x49, 0xe9, 0xd6,
                    0xc0, 0x08, 0x90, 0x1f, 0x71, 0xa4, 0x7f, 0x86,
                    0x9f, 0x58, 0xb0, 0xc5, 0xfe, 0x19, 0x51, 0x6b,
                    0x89, 0x09, 0x75, 0x30, 0x03, 0x0b, 0x77, 0x60},
            "NNUE manifest dimensions, feature set, and quantization must survive a round trip");

    std::vector<std::uint8_t> corrupt = *encoded;
    corrupt[0] ^= 0xFFU;
    const auto malformed = koi::NnueLoader::load(corrupt);
    require(!malformed.has_value() && malformed.error().code == koi::NnueErrorCode::bad_magic,
            "NNUE loader must reject malformed magic");

    std::vector<std::uint8_t> checksum_corrupt = *encoded;
    checksum_corrupt.back() ^= 0x01U;
    const auto checksum_failure = koi::NnueLoader::load(checksum_corrupt);
    require(!checksum_failure.has_value() &&
                checksum_failure.error().code == koi::NnueErrorCode::checksum_mismatch,
            "NNUE loader must reject a payload checksum mismatch");
}

void test_v8_halfka_container_round_trip() {
    // The version-8 container carries either layout.  In the halfka-only form
    // only the version word differs from v4, so the payload size, the manifest
    // layout, and every evaluation must stay identical.
    const koi::NnueNetwork v4 = koi::test::synthetic_network_v4();
    koi::NnueNetwork v8 = koi::test::synthetic_network_v4();
    v8.manifest.version = koi::kKoiNnueHalfkaThreatV8FormatVersion;

    const auto v4_encoded = koi::NnueLoader::serialize(v4);
    const auto v8_encoded = koi::NnueLoader::serialize(v8);
    require(v4_encoded.has_value() && v8_encoded.has_value(),
            "both the v4 and the v8 halfka-only containers must serialize");
    require((*v8_encoded)[8] == 8 && (*v4_encoded)[8] == 4,
            "the version-8 halfka-only container must carry the version-8 word");
    require(v8_encoded->size() == v4_encoded->size(),
            "the version-8 halfka-only container must keep the v4 payload size");

    const auto decoded = koi::NnueLoader::load(*v8_encoded);
    require(decoded.has_value(), "the v8 halfka-only container must load");
    require(decoded->manifest.version == koi::kKoiNnueHalfkaThreatV8FormatVersion &&
                decoded->manifest.layer_sizes == v4.manifest.layer_sizes &&
                decoded->manifest.feature_set == koi::kKoiNnueHalfkaKingBucketV1FeatureSet,
            "the v8 halfka-only container must keep the v4 layout and feature set");

    const koi::GameState state = require_state(
        "r3k2r/pp3ppp/2n1bn2/2bpp3/4P3/2NP1N2/PPPB1PPP/R2Q1RK1 w kq - 2 10");
    const koi::EvaluationFeatures features = koi::EvaluationFeatureExtractor::extract(state);
    const auto v4_weights = std::make_shared<const koi::NnueNetwork>(std::move(v4));
    const auto v8_weights = std::make_shared<const koi::NnueNetwork>(std::move(*decoded));
    koi::NnueWorker v4_worker(v4_weights);
    koi::NnueWorker v8_worker(v8_weights);
    require(v4_worker.evaluate(features, koi::Color::white, koi::NnueInferencePath::scalar) ==
                v8_worker.evaluate(features, koi::Color::white, koi::NnueInferencePath::scalar),
            "the v8 halfka-only container must evaluate exactly like v4");
}

void test_v8_container_rejects_layout_mismatch() {
    // The input width selects the v8 layout: a manifest that claims the halfka
    // feature set with the threat input width is malformed.
    koi::NnueNetwork wrong = koi::test::synthetic_network_v6();
    wrong.manifest.version = koi::kKoiNnueHalfkaThreatV8FormatVersion;
    wrong.manifest.feature_set = koi::kKoiNnueHalfkaKingBucketV1FeatureSet;
    const auto encoded = koi::NnueLoader::serialize(wrong);
    require(!encoded.has_value() &&
                encoded.error().code == koi::NnueErrorCode::unsupported_feature_set,
            "a v8 manifest with threat-width inputs and the halfka feature set must be rejected");
}

void test_container_rejects_nonstandard_layer_shape() {
    koi::NnueNetwork network = koi::test::synthetic_network();
    network.manifest.layer_sizes[1] = 64;
    const auto encoded = koi::NnueLoader::serialize(network);
    require(!encoded.has_value() && encoded.error().code == koi::NnueErrorCode::invalid_dimensions,
            "NNUE serialization must reject a nonstandard Koi layer shape");
}

void test_malformed_or_absent_network_requires_a_network() {
    const koi::GameState state = require_state("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    const koi::test::TempDirectory scratch;

    // Without a network under make_evaluator(), NNUE selection must fail
    // explicitly instead of silently falling back to another evaluator.
    const koi::EvaluatorSelection absent = koi::make_evaluator(std::nullopt);
    require(!absent.nnue_enabled && !absent.evaluator && absent.nnue_error.has_value(),
            "absent NNUE must leave the evaluator unset and report an error");

    const std::filesystem::path malformed_path = scratch.file("koi-task4-malformed.nnue");
    {
        std::ofstream output(malformed_path, std::ios::binary | std::ios::trunc);
        output << "not a Koi NNUE";
    }
    const koi::EvaluatorSelection malformed = koi::make_evaluator(malformed_path);
    std::filesystem::remove(malformed_path);
    require(!malformed.nnue_enabled && malformed.nnue_error.has_value() && !malformed.evaluator,
            "malformed NNUE must be rejected without an evaluator fallback");

    const std::filesystem::path valid_path = scratch.file("koi-v2-opt-in.nnue");
    const auto encoded = koi::NnueLoader::serialize(koi::test::synthetic_network_v2());
    require(encoded.has_value(), "valid NNUE opt-in fixture must serialize");
    {
        std::ofstream output(valid_path, std::ios::binary | std::ios::trunc);
        output.write(reinterpret_cast<const char*>(encoded->data()),
                     static_cast<std::streamsize>(encoded->size()));
    }
    const koi::EvaluatorSelection valid = koi::make_evaluator(valid_path);
    std::filesystem::remove(valid_path);
    require(valid.nnue_enabled && valid.evaluator && !valid.nnue_error.has_value() &&
                valid.evaluator->evaluate(state, koi::Color::white) ==
                    koi::NnueWorker(std::make_shared<const koi::NnueNetwork>(
                        koi::test::synthetic_network_v2())).evaluate(
                        koi::EvaluationFeatureExtractor::extract(state), koi::Color::white),
            "a valid NNUE path must opt in without changing the no-path default");
}

void test_workers_keep_immutable_weights_and_private_accumulators() {
    const auto network = std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network());
    const koi::NnueEvaluator evaluator(network);
    koi::NnueWorker first = evaluator.make_worker();
    koi::NnueWorker second = evaluator.make_worker();
    const koi::EvaluationFeatures opening =
        koi::EvaluationFeatureExtractor::extract(koi::GameState::startpos());

    require(first.evaluate(opening, koi::Color::white) ==
                second.evaluate(opening, koi::Color::white),
            "independent NNUE workers must be deterministic");
    const auto first_accumulator = first.accumulator().values;
    const auto endgame = koi::EvaluationFeatureExtractor::extract(
        require_state("4k3/8/8/8/8/8/P7/4K3 w - - 0 1"));
    (void)second.evaluate(endgame, koi::Color::white);
    require(first.accumulator().values == first_accumulator,
            "one worker's accumulator must not be mutated by another worker");
}

void test_v2_feature_vector_has_stable_king_and_pawn_context() {
    const koi::GameState state = require_state(
        "4k3/7p/8/8/8/P7/P7/4K3 w - - 0 1");
    const koi::EvaluationFeatures features =
        koi::EvaluationFeatureExtractor::extract(state);
    const auto encoded =
        koi::EvaluationFeatureExtractor::encode_piece_square_king_pawn_v2(features);

    require(encoded.size() == 960, "v2 NNUE encoding must contain 960 inputs");
    require(encoded[8] == 1 && encoded[16] == 1,
            "v2 must preserve the white pawn-square planes");
    require(encoded[768 + 4] == 1 && encoded[768 + 64 + 60] == 1,
            "v2 must encode white and black king squares");

    const std::size_t white_a_file = 896;
    require(encoded[white_a_file] == 1 && encoded[white_a_file + 1] == 1 &&
                encoded[white_a_file + 2] == 1 && encoded[white_a_file + 3] == 1,
            "white a-file must be present, doubled, isolated, and passed");
    const std::size_t black_h_file = 896 + 32 + 7 * 4;
    require(encoded[black_h_file] == 1 && encoded[black_h_file + 1] == 0 &&
                encoded[black_h_file + 2] == 1 && encoded[black_h_file + 3] == 1,
            "black h-file must expose all deterministic pawn flags");
    require(std::count(encoded.begin(), encoded.end(), std::int8_t{1}) == 12,
            "v2 golden fixture must have exactly twelve active inputs");
}

void test_v2_container_round_trip_is_deterministic() {
    const koi::NnueNetwork network = koi::test::synthetic_network_v2();
    const auto encoded = koi::NnueLoader::serialize(network);
    require(encoded.has_value(), "synthetic v2 NNUE network must serialize");
    const auto repeated = koi::NnueLoader::serialize(network);
    require(repeated.has_value() && *encoded == *repeated,
            "v2 NNUE serialization must be byte deterministic");

    const auto decoded = koi::NnueLoader::load(*encoded);
    require(decoded.has_value(), "serialized v2 NNUE network must load");
    require(decoded->manifest.feature_set == koi::kKoiNnuePieceSquareKingPawnV2FeatureSet &&
                decoded->manifest.layer_sizes == koi::kKoiNnuePieceSquareKingPawnV2LayerSizes &&
                decoded->feature_weights.size() == 960U * 256U &&
                decoded->manifest.payload_size > 0 &&
                decoded->manifest.network_sha256 == std::array<std::uint8_t, 32>{
                    0x31, 0xc8, 0xe2, 0x2b, 0xba, 0xcd, 0x22, 0x0c,
                    0x51, 0x0a, 0x8e, 0x22, 0xb5, 0x14, 0xef, 0xe9,
                    0x17, 0x5a, 0x90, 0x12, 0xd9, 0xab, 0xff, 0x84,
                    0xde, 0x84, 0x08, 0x1f, 0xc7, 0xc4, 0x09, 0x33} &&
                std::any_of(decoded->manifest.network_sha256.begin(),
                            decoded->manifest.network_sha256.end(),
                            [](std::uint8_t byte) { return byte != 0; }),
            "v2 manifest and checksum must survive a deterministic round trip");
}

void test_external_v2_container() {
    if (!external_container_path.has_value()) {
        koi::test::skip("no external container path provided");
    }
    const auto decoded = koi::NnueLoader::load_file(*external_container_path);
    require(decoded.has_value(), "external NNUE exporter output must load in Koi");
    require(decoded->manifest.feature_set == koi::kKoiNnuePieceSquareKingPawnV2FeatureSet &&
                decoded->manifest.layer_sizes == koi::kKoiNnuePieceSquareKingPawnV2LayerSizes,
            "external NNUE exporter output must use the Koi v2 manifest");
}

void test_v2_manifest_validation_rejects_mismatches() {
    koi::NnueNetwork unknown = koi::test::synthetic_network_v2();
    unknown.manifest.feature_set = "unknown-feature-set";
    const auto unknown_result = koi::NnueLoader::serialize(unknown);
    require(!unknown_result.has_value() &&
                unknown_result.error().code == koi::NnueErrorCode::unsupported_feature_set,
            "unknown NNUE feature sets must be rejected");

    koi::NnueNetwork wrong_shape = koi::test::synthetic_network_v2();
    wrong_shape.manifest.layer_sizes[1] = 128;
    const auto wrong_shape_result = koi::NnueLoader::serialize(wrong_shape);
    require(!wrong_shape_result.has_value() &&
                wrong_shape_result.error().code == koi::NnueErrorCode::invalid_dimensions,
            "v2 networks with the legacy hidden width must be rejected");

    koi::NnueNetwork wrong_quantization = koi::test::synthetic_network_v2();
    wrong_quantization.manifest.quantization = "float32";
    const auto wrong_quantization_result = koi::NnueLoader::serialize(wrong_quantization);
    require(!wrong_quantization_result.has_value() &&
                wrong_quantization_result.error().code == koi::NnueErrorCode::unsupported_quantization,
            "unsupported NNUE quantization must be rejected");

    const auto encoded = koi::NnueLoader::serialize(koi::test::synthetic_network_v2());
    require(encoded.has_value(), "v2 validation fixture must serialize");
    std::vector<std::uint8_t> wrong_header = *encoded;
    wrong_header[12] = 0xBF;
    wrong_header[13] = 0x03;
    wrong_header[14] = 0;
    wrong_header[15] = 0;
    const auto wrong_header_result = koi::NnueLoader::load(wrong_header);
    require(!wrong_header_result.has_value() &&
                wrong_header_result.error().code == koi::NnueErrorCode::invalid_dimensions,
            "serialized v2 networks with a mismatched input count must be rejected");

    std::vector<std::uint8_t> truncated = *encoded;
    truncated.pop_back();
    const auto truncated_result = koi::NnueLoader::load(truncated);
    require(!truncated_result.has_value() &&
                truncated_result.error().code == koi::NnueErrorCode::invalid_file_size,
            "truncated NNUE payloads must be rejected before inference");
}

void test_v2_golden_vector_and_inference_paths() {
    koi::NnueNetwork network = koi::test::synthetic_network_v2();
    std::fill(network.feature_weights.begin(), network.feature_weights.end(), std::int16_t{0});
    std::fill(network.hidden_bias.begin(), network.hidden_bias.end(), std::int32_t{0});
    std::fill(network.bottleneck_weights.begin(), network.bottleneck_weights.end(), std::int8_t{0});
    std::fill(network.bottleneck_bias.begin(), network.bottleneck_bias.end(), std::int32_t{0});
    std::fill(network.output_weights.begin(), network.output_weights.end(), std::int8_t{0});
    network.output_bias = 5;

    constexpr std::size_t hidden = 256;
    network.feature_weights[8 * hidden] = 3;
    network.feature_weights[(768 + 4) * hidden] = 4;
    network.feature_weights[896 * hidden + 1] = 200;
    network.bottleneck_weights[0] = 2;
    network.bottleneck_weights[32] = 1;
    network.output_weights[0] = 2;

    const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(network));
    koi::NnueWorker worker(weights);
    const koi::EvaluationFeatures features = koi::EvaluationFeatureExtractor::extract(
        require_state("4k3/7p/8/8/8/P7/P7/4K3 w - - 0 1"));
    const int scalar = worker.evaluate(features, koi::Color::white,
                                       koi::NnueInferencePath::scalar);
    require(scalar == 259 && worker.accumulator().values[0] == 7 &&
                worker.accumulator().values[1] == 127 &&
                worker.accumulator().bottleneck_values[0] == 127,
            "v2 golden vector must apply clipped ReLU and output scaling exactly: score=" +
                std::to_string(scalar) + " hidden0=" +
                std::to_string(worker.accumulator().values[0]) + " hidden1=" +
                std::to_string(worker.accumulator().values[1]) + " bottleneck0=" +
                std::to_string(worker.accumulator().bottleneck_values[0]));
    const auto scalar_accumulator = worker.accumulator();
    const int avx2 = worker.evaluate(features, koi::Color::white,
                                     koi::NnueInferencePath::avx2_compatible);
    require(avx2 == scalar && worker.accumulator().values == scalar_accumulator.values &&
                worker.accumulator().bottleneck_values == scalar_accumulator.bottleneck_values,
            "scalar and AVX2-compatible NNUE paths must be deterministic and equal");
    require(worker.evaluate(features, koi::Color::black,
                            koi::NnueInferencePath::scalar) == -scalar,
            "NNUE perspective sign must be deterministic");
}

void test_avx2_compatible_path_preserves_wide_accumulation() {
    koi::NnueNetwork network = koi::test::synthetic_network_v2();
    std::fill(network.feature_weights.begin(), network.feature_weights.end(), std::int16_t{0});
    std::fill(network.hidden_bias.begin(), network.hidden_bias.end(), std::int32_t{0});
    std::fill(network.bottleneck_weights.begin(), network.bottleneck_weights.end(), std::int8_t{0});
    std::fill(network.bottleneck_bias.begin(), network.bottleneck_bias.end(), std::int32_t{0});
    std::fill(network.output_weights.begin(), network.output_weights.end(), std::int8_t{0});
    network.hidden_bias[0] = std::numeric_limits<std::int32_t>::max();
    network.feature_weights[8U * 256U] = 1;
    network.bottleneck_weights[0] = 1;
    network.output_weights[0] = 1;

    const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(network));
    const koi::EvaluationFeatures features = koi::EvaluationFeatureExtractor::extract(
        require_state("4k3/8/8/8/8/8/P7/4K3 w - - 0 1"));
    koi::NnueWorker scalar_worker(weights);
    koi::NnueWorker avx2_worker(weights);
    const int scalar = scalar_worker.evaluate(features, koi::Color::white,
                                              koi::NnueInferencePath::scalar);
    const int avx2 = avx2_worker.evaluate(features, koi::Color::white,
                                          koi::NnueInferencePath::avx2_compatible);
    require(scalar == 127 && avx2 == scalar &&
                avx2_worker.accumulator().values[0] == scalar_worker.accumulator().values[0],
            "AVX2-compatible NNUE inference must preserve wide accumulation before clipping");
}

void test_invalid_network_does_not_allocate_worker_accumulators() {
    koi::NnueNetwork invalid = koi::test::synthetic_network_v2();
    invalid.manifest.layer_sizes[1] = 128;
    const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(invalid));
    koi::NnueWorker worker(weights);
    require(worker.accumulator().values.empty() && worker.accumulator().bottleneck_values.empty(),
            "invalid NNUE manifests must not size worker accumulators before validation");
}

void test_v3_shift_explicit_inference_and_container() {
    koi::NnueNetwork network = koi::test::synthetic_network_v2();
    std::fill(network.feature_weights.begin(), network.feature_weights.end(), std::int16_t{0});
    std::fill(network.hidden_bias.begin(), network.hidden_bias.end(), std::int32_t{0});
    std::fill(network.bottleneck_weights.begin(), network.bottleneck_weights.end(), std::int8_t{0});
    std::fill(network.bottleneck_bias.begin(), network.bottleneck_bias.end(), std::int32_t{0});
    std::fill(network.output_weights.begin(), network.output_weights.end(), std::int8_t{0});
    network.output_bias = 0;
    network.manifest.version = koi::kKoiNnuePerspectiveV3FormatVersion;
    network.hidden_shift = 7;
    network.bottleneck_shift = 7;
    network.output_shift = 5;
    network.feature_weights[8U * 256U] = 128;
    network.bottleneck_weights[0] = 127;
    network.output_weights[0] = 25;

    const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(network));
    koi::NnueWorker worker(weights);
    const koi::EvaluationFeatures features = koi::EvaluationFeatureExtractor::extract(
        require_state("4k3/8/8/8/8/8/P7/4K3 w - - 0 1"));
    const int scalar = worker.evaluate(features, koi::Color::white,
                                       koi::NnueInferencePath::scalar);
    require(scalar == 98 && worker.accumulator().values[0] == 127 &&
                worker.accumulator().bottleneck_values[0] == 126,
            "v3 shift-explicit inference must apply arithmetic shifts exactly: score=" +
                std::to_string(scalar) + " hidden0=" +
                std::to_string(worker.accumulator().values[0]) + " bottleneck0=" +
                std::to_string(worker.accumulator().bottleneck_values[0]));
    const auto scalar_accumulator = worker.accumulator();
    const int avx2 = worker.evaluate(features, koi::Color::white,
                                     koi::NnueInferencePath::avx2_compatible);
    require(avx2 == scalar && worker.accumulator().values == scalar_accumulator.values &&
                worker.accumulator().bottleneck_values == scalar_accumulator.bottleneck_values,
            "v3 scalar and AVX2-compatible paths must agree");
    require(worker.evaluate(features, koi::Color::black,
                            koi::NnueInferencePath::scalar) == -scalar,
            "v3 perspective sign must match the v2 contract");

    const auto v2_reference = koi::NnueLoader::serialize(koi::test::synthetic_network_v2());
    require(v2_reference.has_value(), "v2 reference network must serialize");
    const auto encoded = koi::NnueLoader::serialize(*weights);
    require(encoded.has_value(), "v3 network must serialize");
    require(encoded->size() == v2_reference->size() + 4,
            "v3 containers must add exactly the four shift bytes");
    const auto decoded = koi::NnueLoader::load(*encoded);
    require(decoded.has_value(), "v3 container must load");
    require(decoded->manifest.version == koi::kKoiNnuePerspectiveV3FormatVersion &&
                decoded->hidden_shift == 7 && decoded->bottleneck_shift == 7 &&
                decoded->output_shift == 5 &&
                decoded->manifest.layer_sizes == weights->manifest.layer_sizes,
            "v3 shifts must survive the container round trip");
}

std::size_t reference_v4_bucket(const koi::EvaluationFeatures& features) {
    std::size_t pieces = 0;
    for (const koi::Piece& piece : features.position.board) {
        if (!piece.empty()) {
            ++pieces;
        }
    }
    return std::min<std::size_t>(7U, (32U - std::min<std::size_t>(32U, pieces)) / 4U);
}

int reference_v4_score(const koi::NnueNetwork& network,
                       const koi::NnueSparseFeaturesV4& sparse,
                       std::size_t bucket) {
    const std::size_t hidden = network.manifest.layer_sizes[1];
    const std::size_t pair_count = hidden / 2U;
    std::vector<int> activations(hidden, 0);
    for (std::size_t hidden_index = 0; hidden_index < hidden; ++hidden_index) {
        std::int64_t value = network.hidden_bias[hidden_index];
        for (std::size_t index = 0; index < sparse.count; ++index) {
            value += network.feature_weights[
                static_cast<std::size_t>(sparse.indices[index]) * hidden + hidden_index];
        }
        value = std::clamp<std::int64_t>(value, std::numeric_limits<std::int32_t>::min(),
                                         std::numeric_limits<std::int32_t>::max());
        activations[hidden_index] = std::clamp<int>(static_cast<int>(value), 0,
                                                    koi::kKoiNnueClippedReluMaximum);
    }
    std::int64_t output = network.bottleneck_bias[bucket];
    for (std::size_t pair = 0; pair < pair_count; ++pair) {
        output += static_cast<std::int64_t>(
                      network.bottleneck_weights[bucket * pair_count + pair]) *
            activations[pair] * activations[pair + pair_count];
    }
    if (network.output_shift > 0) {
        output >>= network.output_shift;
    }
    return static_cast<int>(std::clamp<std::int64_t>(
        output, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()));
}

void test_v4_golden_pair_product_score() {
    koi::NnueNetwork network = koi::test::synthetic_network_v4();
    std::fill(network.feature_weights.begin(), network.feature_weights.end(), std::int16_t{0});
    std::fill(network.hidden_bias.begin(), network.hidden_bias.end(), std::int32_t{0});
    std::fill(network.bottleneck_weights.begin(), network.bottleneck_weights.end(), std::int8_t{0});
    std::fill(network.bottleneck_bias.begin(), network.bottleneck_bias.end(), std::int32_t{0});
    const koi::EvaluationFeatures features =
        koi::EvaluationFeatureExtractor::extract(koi::GameState::startpos());
    const koi::NnueSparseFeaturesV4 sparse =
        koi::EvaluationFeatureExtractor::encode_sparse_v4(features);
    require(sparse.count == 32, "the v4 golden fixture must use the thirty-two startpos inputs");

    constexpr std::size_t kHidden = 32;
    for (std::size_t index = 0; index < 10; ++index) {
        network.feature_weights[static_cast<std::size_t>(sparse.indices[index]) * kHidden] = 10;
    }
    for (std::size_t index = 10; index < 17; ++index) {
        network.feature_weights[
            static_cast<std::size_t>(sparse.indices[index]) * kHidden + kHidden / 2U] = 20;
    }
    for (std::size_t bucket = 0; bucket < network.bottleneck_bias.size(); ++bucket) {
        network.bottleneck_weights[bucket * (kHidden / 2U)] = 127;
    }

    const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(network));
    koi::NnueWorker worker(weights);
    const int scalar = worker.evaluate(features, koi::Color::white,
                                       koi::NnueInferencePath::scalar);
    require(scalar == 49 && worker.accumulator().values[0] == 100 &&
                worker.accumulator().values[16] == 127 &&
                worker.accumulator().bottleneck_values[0] == 12700,
            "v4 golden pair-product inference must apply clipping and shifts exactly: score=" +
                std::to_string(scalar) + " hidden0=" +
                std::to_string(worker.accumulator().values[0]) + " hidden16=" +
                std::to_string(worker.accumulator().values[16]) + " pair0=" +
                std::to_string(worker.accumulator().bottleneck_values[0]));
    const int avx2 = worker.evaluate(features, koi::Color::white,
                                     koi::NnueInferencePath::avx2_compatible);
    require(avx2 == scalar, "v4 AVX2 pair products must reproduce the golden scalar score");
}

void test_v4_scalar_matches_independent_reference() {
    const auto weights =
        std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network_v4());
    koi::NnueWorker worker(weights);
    const std::vector<koi::GameState> states{
        koi::GameState::startpos(),
        require_state("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4"),
        require_state("4k3/8/8/8/8/8/P7/4K3 w - - 0 1"),
        require_state("4k3/8/8/8/8/8/8/4K3 w - - 0 1"),
    };
    for (const koi::GameState& state : states) {
        const koi::EvaluationFeatures features =
            koi::EvaluationFeatureExtractor::extract(state);
        const koi::NnueSparseFeaturesV4 sparse =
            koi::EvaluationFeatureExtractor::encode_sparse_v4(features);
        const int expected = reference_v4_score(*weights, sparse, reference_v4_bucket(features));
        const koi::Color mover = features.position.side_to_move;
        const int scalar = worker.evaluate(features, mover, koi::NnueInferencePath::scalar);
        require(scalar == expected,
                "v4 scalar inference must match the independent reference: " +
                    std::to_string(scalar) + " != " + std::to_string(expected));
        require(worker.evaluate(features, koi::opposite(mover),
                                koi::NnueInferencePath::scalar) == -scalar,
                "v4 perspective sign must mirror the caller's perspective");
    }
}

void test_v4_inference_paths_agree_on_random_weights() {
    koi::NnueNetwork network = koi::test::synthetic_network_v4();
    for (std::size_t index = 0; index < network.feature_weights.size(); ++index) {
        network.feature_weights[index] =
            static_cast<std::int16_t>(static_cast<int>(index * 37U % 2001U) - 1000);
    }
    for (std::size_t index = 0; index < network.hidden_bias.size(); ++index) {
        network.hidden_bias[index] =
            static_cast<std::int32_t>(static_cast<int>(index * 97U % 251U) - 125);
    }
    for (std::size_t index = 0; index < network.bottleneck_weights.size(); ++index) {
        network.bottleneck_weights[index] =
            static_cast<std::int8_t>(static_cast<int>(index * 29U % 255U) - 127);
    }
    for (std::size_t index = 0; index < network.bottleneck_bias.size(); ++index) {
        network.bottleneck_bias[index] =
            static_cast<std::int32_t>(static_cast<int>(index * 13U) - 50);
    }
    network.output_shift = 12;

    const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(network));
    koi::NnueWorker scalar_worker(weights);
    koi::NnueWorker avx2_worker(weights);
    const std::vector<koi::GameState> states{
        koi::GameState::startpos(),
        require_state("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4"),
        require_state("4k3/8/8/8/8/8/P7/4K3 w - - 0 1"),
    };
    for (const koi::GameState& state : states) {
        const koi::EvaluationFeatures features =
            koi::EvaluationFeatureExtractor::extract(state);
        const koi::NnueSparseFeaturesV4 sparse =
            koi::EvaluationFeatureExtractor::encode_sparse_v4(features);
        const int expected = reference_v4_score(*weights, sparse, reference_v4_bucket(features));
        const koi::Color mover = features.position.side_to_move;
        const int scalar = scalar_worker.evaluate(features, mover,
                                                  koi::NnueInferencePath::scalar);
        const int avx2 = avx2_worker.evaluate(features, mover,
                                              koi::NnueInferencePath::avx2_compatible);
        require(scalar == expected && avx2 == expected &&
                    avx2_worker.accumulator().values == scalar_worker.accumulator().values &&
                    avx2_worker.accumulator().bottleneck_values ==
                        scalar_worker.accumulator().bottleneck_values,
                "v4 scalar and AVX2 paths must agree on wide random weights: " +
                    std::to_string(scalar) + "/" + std::to_string(avx2) + " != " +
                    std::to_string(expected));
    }
}

void test_v4_piece_count_bucket_selects_the_head() {
    koi::NnueNetwork network = koi::test::synthetic_network_v4();
    std::fill(network.feature_weights.begin(), network.feature_weights.end(), std::int16_t{0});
    std::fill(network.hidden_bias.begin(), network.hidden_bias.end(), std::int32_t{0});
    std::fill(network.bottleneck_weights.begin(), network.bottleneck_weights.end(), std::int8_t{0});
    std::fill(network.bottleneck_bias.begin(), network.bottleneck_bias.end(), std::int32_t{0});
    constexpr std::size_t kHidden = 32;
    network.hidden_bias[0] = 100;
    network.hidden_bias[kHidden / 2U] = 100;
    network.bottleneck_weights[0] = 127;

    const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(network));
    koi::NnueWorker worker(weights);
    const koi::EvaluationFeatures startpos =
        koi::EvaluationFeatureExtractor::extract(koi::GameState::startpos());
    require(reference_v4_bucket(startpos) == 0, "a full board must select the first v4 head");
    const int full_board = worker.evaluate(startpos, koi::Color::white,
                                           koi::NnueInferencePath::scalar);
    require(full_board == (127 * 100 * 100) >> 15,
            "the first v4 head must produce the pair-product score");

    const koi::EvaluationFeatures sparse_board = koi::EvaluationFeatureExtractor::extract(
        require_state("4k3/8/8/8/8/8/P7/4K3 w - - 0 1"));
    require(reference_v4_bucket(sparse_board) == 7,
            "a three-piece board must select the last v4 head");
    require(worker.evaluate(sparse_board, koi::Color::white,
                            koi::NnueInferencePath::scalar) == 0,
            "an empty piece-count head must score zero regardless of the hidden layer");
}

void test_v4_wide_accumulation_preserves_clipping() {
    koi::NnueNetwork network = koi::test::synthetic_network_v4();
    std::fill(network.feature_weights.begin(), network.feature_weights.end(), std::int16_t{0});
    std::fill(network.hidden_bias.begin(), network.hidden_bias.end(), std::int32_t{0});
    std::fill(network.bottleneck_weights.begin(), network.bottleneck_weights.end(), std::int8_t{0});
    std::fill(network.bottleneck_bias.begin(), network.bottleneck_bias.end(), std::int32_t{0});
    constexpr std::size_t kHidden = 32;
    network.hidden_bias[0] = std::numeric_limits<std::int32_t>::max();
    network.hidden_bias[1] = std::numeric_limits<std::int32_t>::min();
    network.hidden_bias[kHidden / 2U] = 20;
    network.bottleneck_weights[0] = 127;

    const koi::EvaluationFeatures features =
        koi::EvaluationFeatureExtractor::extract(koi::GameState::startpos());
    const koi::NnueSparseFeaturesV4 sparse =
        koi::EvaluationFeatureExtractor::encode_sparse_v4(features);
    const std::size_t first = sparse.indices[0];
    network.feature_weights[first * kHidden] = 32767;
    network.feature_weights[first * kHidden + 1] = -5;

    const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(network));
    koi::NnueWorker scalar_worker(weights);
    koi::NnueWorker avx2_worker(weights);
    const int scalar = scalar_worker.evaluate(features, koi::Color::white,
                                              koi::NnueInferencePath::scalar);
    const int avx2 = avx2_worker.evaluate(features, koi::Color::white,
                                          koi::NnueInferencePath::avx2_compatible);
    require(scalar == avx2 && scalar == 9 && scalar_worker.accumulator().values[0] == 127 &&
                scalar_worker.accumulator().values[1] == 0 &&
                scalar_worker.accumulator().values[kHidden / 2U] == 20,
            "v4 inference must clamp wide hidden sums before the pair products");
}

int reference_threat_score(const koi::NnueNetwork& network,
                           const koi::EvaluationFeatures& features,
                           koi::Color perspective, const bool use_diff) {
    const std::size_t hidden = network.manifest.layer_sizes[1];
    const std::size_t pair_count = hidden;
    const std::size_t l1_units = network.manifest.layer_sizes[3];
    const auto activations_for = [&](koi::Color side) {
        const koi::NnueSparseFeaturesV5 sparse =
            koi::EvaluationFeatureExtractor::encode_sparse_v5(features, side);
        std::vector<int> values(hidden, 0);
        for (std::size_t hidden_index = 0; hidden_index < hidden; ++hidden_index) {
            std::int64_t value = network.hidden_bias[hidden_index];
            for (std::size_t index = 0; index < sparse.count; ++index) {
                value += network.feature_weights[
                    static_cast<std::size_t>(sparse.indices[index]) * hidden + hidden_index];
            }
            value = std::clamp<std::int64_t>(value, std::numeric_limits<std::int32_t>::min(),
                                             std::numeric_limits<std::int32_t>::max());
            values[hidden_index] = std::clamp<int>(static_cast<int>(value), 0,
                                                   koi::kKoiNnueClippedReluMaximum);
        }
        return values;
    };
    const koi::Color mover = features.position.side_to_move;
    const std::vector<int> own = activations_for(mover);
    const std::vector<int> opp = activations_for(koi::opposite(mover));
    std::vector<int> l1(l1_units, 0);
    for (std::size_t unit = 0; unit < l1_units; ++unit) {
        std::int64_t pair_sum = 0;
        std::int64_t diff_sum = 0;
        for (std::size_t pair = 0; pair < pair_count; ++pair) {
            pair_sum += static_cast<std::int64_t>(network.l1_weights[unit * pair_count + pair]) *
                own[pair] * opp[pair];
            if (use_diff) {
                diff_sum += static_cast<std::int64_t>(
                                network.l1_diff_weights[unit * pair_count + pair]) *
                    (own[pair] - opp[pair]);
            }
        }
        std::int64_t sum;
        if (use_diff && network.l1_diff_shift > 0) {
            // Split head: each channel shifts on its own scale, then the L1
            // bias (stored at the 127 scale) is added; both shifts floor.
            sum = (pair_sum >> network.l1_shift) +
                (diff_sum >> network.l1_diff_shift) + network.l1_bias[unit];
        } else {
            // Legacy combined head: the stored L1 bias is pre-shifted at the
            // 127 * 2^l1_shift scale.
            sum = pair_sum;
            if (use_diff) {
                sum += diff_sum;
            }
            sum += network.l1_bias[unit];
            if (network.l1_shift > 0) {
                sum >>= network.l1_shift;
            }
        }
        l1[unit] = std::clamp<int>(static_cast<int>(sum), 0, koi::kKoiNnueClippedReluMaximum);
    }
    const std::size_t bucket = reference_v4_bucket(features);
    std::int64_t output = network.bottleneck_bias[bucket];
    for (std::size_t unit = 0; unit < l1_units; ++unit) {
        output += static_cast<std::int64_t>(
                      network.bottleneck_weights[bucket * l1_units + unit]) *
            l1[unit];
    }
    if (network.output_shift > 0) {
        output >>= network.output_shift;
    }
    const int score = static_cast<int>(std::clamp<std::int64_t>(
        output, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()));
    return perspective == mover ? score : -score;
}

int reference_v5_score(const koi::NnueNetwork& network,
                       const koi::EvaluationFeatures& features,
                       koi::Color perspective) {
    return reference_threat_score(network, features, perspective, false);
}

int reference_v6_score(const koi::NnueNetwork& network,
                       const koi::EvaluationFeatures& features,
                       koi::Color perspective) {
    return reference_threat_score(network, features, perspective, true);
}

void test_v5_scalar_matches_independent_reference() {
    const auto weights =
        std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network_v5());
    koi::NnueWorker worker(weights);
    const std::vector<koi::GameState> states{
        koi::GameState::startpos(),
        require_state("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4"),
        require_state("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R w KQkq - 0 1"),
        require_state("4k3/8/8/8/8/8/P7/4K3 w - - 0 1"),
    };
    for (const koi::GameState& state : states) {
        const koi::EvaluationFeatures features =
            koi::EvaluationFeatureExtractor::extract(state);
        const koi::Color mover = features.position.side_to_move;
        const int expected = reference_v5_score(*weights, features, mover);
        const int scalar = worker.evaluate(features, mover, koi::NnueInferencePath::scalar);
        require(scalar == expected,
                "v5 scalar inference must match the independent reference: " +
                    std::to_string(scalar) + " != " + std::to_string(expected));
        require(worker.evaluate(features, koi::opposite(mover),
                                koi::NnueInferencePath::scalar) == -scalar,
                "v5 perspective sign must mirror the caller's perspective");
        require(worker.accumulator().values.size() == 32 &&
                    worker.accumulator().bottleneck_values.size() == 32,
                "v5 accumulator must expose the hidden activations and pair products");
    }
}

void test_v5_inference_paths_agree_on_random_weights() {
    koi::NnueNetwork network = koi::test::synthetic_network_v5();
    for (std::size_t index = 0; index < network.feature_weights.size(); ++index) {
        network.feature_weights[index] =
            static_cast<std::int16_t>(static_cast<int>(index * 37U % 2001U) - 1000);
    }
    for (std::size_t index = 0; index < network.hidden_bias.size(); ++index) {
        network.hidden_bias[index] =
            static_cast<std::int32_t>(static_cast<int>(index * 97U % 251U) - 125);
    }
    for (std::size_t index = 0; index < network.l1_weights.size(); ++index) {
        network.l1_weights[index] =
            static_cast<std::int8_t>(static_cast<int>(index * 29U % 255U) - 127);
    }
    for (std::size_t index = 0; index < network.l1_bias.size(); ++index) {
        network.l1_bias[index] =
            static_cast<std::int32_t>(static_cast<int>(index * 13U) - 50);
    }
    for (std::size_t index = 0; index < network.bottleneck_weights.size(); ++index) {
        network.bottleneck_weights[index] =
            static_cast<std::int8_t>(static_cast<int>(index * 43U % 255U) - 127);
    }
    for (std::size_t index = 0; index < network.bottleneck_bias.size(); ++index) {
        network.bottleneck_bias[index] =
            static_cast<std::int32_t>(static_cast<int>(index * 17U) - 60);
    }
    network.l1_shift = 6;
    network.output_shift = 12;

    const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(network));
    koi::NnueWorker scalar_worker(weights);
    koi::NnueWorker avx2_worker(weights);
    const std::vector<koi::GameState> states{
        koi::GameState::startpos(),
        require_state("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4"),
        require_state("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R w KQkq - 0 1"),
        require_state("4k3/8/8/8/8/8/P7/4K3 w - - 0 1"),
    };
    for (const koi::GameState& state : states) {
        const koi::EvaluationFeatures features =
            koi::EvaluationFeatureExtractor::extract(state);
        const koi::Color mover = features.position.side_to_move;
        const int expected = reference_v5_score(*weights, features, mover);
        const int scalar = scalar_worker.evaluate(features, mover,
                                                  koi::NnueInferencePath::scalar);
        const int avx2 = avx2_worker.evaluate(features, mover,
                                              koi::NnueInferencePath::avx2_compatible);
        require(scalar == expected && avx2 == expected &&
                    avx2_worker.accumulator().values == scalar_worker.accumulator().values &&
                    avx2_worker.accumulator().bottleneck_values ==
                        scalar_worker.accumulator().bottleneck_values,
                "v5 scalar and AVX2 paths must agree on wide random weights: " +
                    std::to_string(scalar) + "/" + std::to_string(avx2) + " != " +
                    std::to_string(expected));
    }
}

void test_v5_golden_score() {
    const auto weights =
        std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network_v5());
    koi::NnueWorker worker(weights);
    const koi::EvaluationFeatures features =
        koi::EvaluationFeatureExtractor::extract(koi::GameState::startpos());
    const int scalar = worker.evaluate(features, koi::Color::white,
                                       koi::NnueInferencePath::scalar);
    const int avx2 = worker.evaluate(features, koi::Color::white,
                                     koi::NnueInferencePath::avx2_compatible);
    require(scalar == -1 && avx2 == -1,
            "v5 golden startpos score must stay pinned: score=" + std::to_string(scalar) +
                " avx2=" + std::to_string(avx2));
}

void test_v4_container_round_trip_and_validation() {
    const koi::NnueNetwork network = koi::test::synthetic_network_v4();
    const auto encoded = koi::NnueLoader::serialize(network);
    require(encoded.has_value(), "synthetic v4 NNUE network must serialize");
    const auto repeated = koi::NnueLoader::serialize(network);
    require(repeated.has_value() && *encoded == *repeated,
            "v4 NNUE serialization must be byte deterministic");

    constexpr std::size_t kInputUnits = 9216;
    constexpr std::size_t kHiddenUnits = 32;
    constexpr std::size_t kOutputBuckets = 8;
    constexpr std::size_t kPayloadSize = kInputUnits * kHiddenUnits * 2 +
        kHiddenUnits * 4 + kOutputBuckets * (kHiddenUnits / 2) + kOutputBuckets * 4;
    const std::size_t strings = koi::kKoiNnueQuantization.size() +
        koi::kKoiNnueHalfkaKingBucketV1FeatureSet.size();
    require(encoded->size() == 76 + strings + kPayloadSize,
            "v4 container size must match the manifest, strings and payload formula");

    const auto decoded = koi::NnueLoader::load(*encoded);
    require(decoded.has_value(), "serialized v4 NNUE network must load");
    require(decoded->manifest.version == koi::kKoiNnueHalfkaKingBucketV1FormatVersion &&
                decoded->manifest.layer_sizes == koi::NnueLayerSizes{9216, 32, 8, 0} &&
                decoded->manifest.feature_set == "halfka-king-bucket-v1" &&
                decoded->manifest.quantization == "int16/int8" &&
                decoded->hidden_shift == 7 && decoded->output_shift == 15 &&
                decoded->bottleneck_shift == 0 &&
                decoded->feature_weights.size() == kInputUnits * kHiddenUnits &&
                decoded->bottleneck_weights.size() == kOutputBuckets * (kHiddenUnits / 2) &&
                decoded->bottleneck_bias.size() == kOutputBuckets &&
                decoded->output_weights.empty(),
            "v4 manifest, shifts and per-bucket arrays must survive a round trip");
    require(decoded->manifest.network_sha256 == std::array<std::uint8_t, 32>{
                0x7d, 0x60, 0x17, 0x21, 0xc6, 0xaf, 0xb8, 0xcf,
                0xaf, 0x31, 0xb7, 0xb6, 0x8b, 0xd8, 0xa0, 0x57,
                0x78, 0xdb, 0x38, 0xfa, 0x33, 0x4e, 0x0a, 0x58,
                0x34, 0x35, 0xba, 0x5a, 0x66, 0x83, 0x00, 0xe8},
            "v4 payload checksum must be stable");
}

void test_v4_manifest_validation_rejects_mismatches() {
    koi::NnueNetwork legacy_features = koi::test::synthetic_network_v4();
    legacy_features.manifest.feature_set = "piece-square-king-pawn-v2";
    const auto legacy_features_result = koi::NnueLoader::serialize(legacy_features);
    require(!legacy_features_result.has_value() &&
                legacy_features_result.error().code ==
                    koi::NnueErrorCode::unsupported_feature_set,
            "v4 networks must reject the legacy feature sets");

    koi::NnueNetwork unknown = koi::test::synthetic_network_v4();
    unknown.manifest.feature_set = "unknown-feature-set";
    const auto unknown_result = koi::NnueLoader::serialize(unknown);
    require(!unknown_result.has_value() &&
                unknown_result.error().code == koi::NnueErrorCode::unsupported_feature_set,
            "v4 networks must reject unknown feature sets");

    koi::NnueNetwork odd_hidden = koi::test::synthetic_network_v4();
    odd_hidden.manifest.layer_sizes[1] = 31;
    const auto odd_hidden_result = koi::NnueLoader::serialize(odd_hidden);
    require(!odd_hidden_result.has_value() &&
                odd_hidden_result.error().code == koi::NnueErrorCode::invalid_dimensions,
            "v4 networks must reject odd hidden widths");

    koi::NnueNetwork narrow_hidden = koi::test::synthetic_network_v4();
    narrow_hidden.manifest.layer_sizes[1] = 16;
    const auto narrow_hidden_result = koi::NnueLoader::serialize(narrow_hidden);
    require(!narrow_hidden_result.has_value() &&
                narrow_hidden_result.error().code == koi::NnueErrorCode::invalid_dimensions,
            "v4 networks must reject hidden widths below the named minimum");

    koi::NnueNetwork wide_hidden = koi::test::synthetic_network_v4();
    wide_hidden.manifest.layer_sizes[1] = 8194;
    const auto wide_hidden_result = koi::NnueLoader::serialize(wide_hidden);
    require(!wide_hidden_result.has_value() &&
                wide_hidden_result.error().code == koi::NnueErrorCode::invalid_dimensions,
            "v4 networks must reject hidden widths above the named maximum");

    koi::NnueNetwork wrong_buckets = koi::test::synthetic_network_v4();
    wrong_buckets.manifest.layer_sizes[2] = 4;
    const auto wrong_buckets_result = koi::NnueLoader::serialize(wrong_buckets);
    require(!wrong_buckets_result.has_value() &&
                wrong_buckets_result.error().code == koi::NnueErrorCode::invalid_dimensions,
            "v4 networks must use exactly eight output buckets");

    koi::NnueNetwork reserved_word = koi::test::synthetic_network_v4();
    reserved_word.manifest.layer_sizes[3] = 1;
    const auto reserved_word_result = koi::NnueLoader::serialize(reserved_word);
    require(!reserved_word_result.has_value() &&
                reserved_word_result.error().code == koi::NnueErrorCode::invalid_dimensions,
            "v4 networks must keep the reserved layer word zero");

    koi::NnueNetwork bad_shift = koi::test::synthetic_network_v4();
    bad_shift.hidden_shift = 21;
    const auto bad_shift_result = koi::NnueLoader::serialize(bad_shift);
    require(!bad_shift_result.has_value() &&
                bad_shift_result.error().code == koi::NnueErrorCode::malformed_manifest,
            "v4 serialization must reject shifts above the named limit");

    koi::NnueNetwork bad_bottleneck = koi::test::synthetic_network_v4();
    bad_bottleneck.bottleneck_shift = 1;
    const auto bad_bottleneck_result = koi::NnueLoader::serialize(bad_bottleneck);
    require(!bad_bottleneck_result.has_value() &&
                bad_bottleneck_result.error().code == koi::NnueErrorCode::malformed_manifest,
            "v4 serialization must reject a nonzero bottleneck shift");
}

void test_v4_container_rejects_corruption_and_legacy_versions() {
    const auto encoded = koi::NnueLoader::serialize(koi::test::synthetic_network_v4());
    require(encoded.has_value(), "v4 corruption fixture must serialize");

    std::vector<std::uint8_t> reserved_bytes = *encoded;
    reserved_bytes[30] = 1;
    const auto reserved_bytes_result = koi::NnueLoader::load(reserved_bytes);
    require(!reserved_bytes_result.has_value() &&
                reserved_bytes_result.error().code == koi::NnueErrorCode::malformed_manifest,
            "nonzero v4 reserved scale bytes must be rejected");

    std::vector<std::uint8_t> reserved_layer = *encoded;
    reserved_layer[24] = 1;
    const auto reserved_layer_result = koi::NnueLoader::load(reserved_layer);
    require(!reserved_layer_result.has_value() &&
                reserved_layer_result.error().code == koi::NnueErrorCode::invalid_dimensions,
            "a nonzero v4 reserved layer word must be rejected");

    std::vector<std::uint8_t> corrupt_shift = *encoded;
    corrupt_shift[28] = 21;
    const auto corrupt_shift_result = koi::NnueLoader::load(corrupt_shift);
    require(!corrupt_shift_result.has_value() &&
                corrupt_shift_result.error().code == koi::NnueErrorCode::malformed_manifest,
            "v4 shifts above the named limit must be rejected before inference");

    std::vector<std::uint8_t> truncated = *encoded;
    truncated.pop_back();
    const auto truncated_result = koi::NnueLoader::load(truncated);
    require(!truncated_result.has_value() &&
                truncated_result.error().code == koi::NnueErrorCode::invalid_file_size,
            "truncated v4 payloads must be rejected");

    const std::vector<std::uint8_t> empty;
    const auto empty_result = koi::NnueLoader::load(empty);
    require(!empty_result.has_value() &&
                empty_result.error().code == koi::NnueErrorCode::empty_container,
            "an empty v4 container must be rejected");

    const std::vector<std::uint8_t> tiny(4, 0);
    const auto tiny_result = koi::NnueLoader::load(tiny);
    require(!tiny_result.has_value() &&
                tiny_result.error().code == koi::NnueErrorCode::invalid_file_size,
            "a container below the header minimum must be rejected");

    koi::NnueNetwork future = koi::test::synthetic_network_v2();
    future.manifest.version = 7;
    const auto future_result = koi::NnueLoader::serialize(future);
    require(!future_result.has_value() &&
                future_result.error().code == koi::NnueErrorCode::unsupported_version,
            "future container versions must be rejected");

    koi::NnueNetwork v3 = koi::test::synthetic_network_v2();
    v3.manifest.version = koi::kKoiNnuePerspectiveV3FormatVersion;
    v3.hidden_shift = 7;
    v3.bottleneck_shift = 7;
    v3.output_shift = 7;
    const auto v3_encoded = koi::NnueLoader::serialize(v3);
    require(v3_encoded.has_value(), "v3 corruption fixture must serialize");
    std::vector<std::uint8_t> v3_corrupt_shift = *v3_encoded;
    v3_corrupt_shift[28] = 21;
    const auto v3_corrupt_shift_result = koi::NnueLoader::load(v3_corrupt_shift);
    require(!v3_corrupt_shift_result.has_value() &&
                v3_corrupt_shift_result.error().code == koi::NnueErrorCode::malformed_manifest,
            "v3 shifts above the named limit must be rejected");
    std::vector<std::uint8_t> v3_corrupt_reserved = *v3_encoded;
    v3_corrupt_reserved[31] = 1;
    const auto v3_corrupt_reserved_result = koi::NnueLoader::load(v3_corrupt_reserved);
    require(!v3_corrupt_reserved_result.has_value() &&
                v3_corrupt_reserved_result.error().code == koi::NnueErrorCode::malformed_manifest,
            "v3 containers with a nonzero reserved header byte must be rejected");

    const koi::test::TempDirectory scratch;
    const auto missing = koi::NnueLoader::load_file(scratch.file("koi-missing.nnue"));
    require(!missing.has_value() && missing.error().code == koi::NnueErrorCode::io_error,
            "a missing NNUE file must report an IO error");
}

void test_v5_container_round_trip_and_validation() {
    const koi::NnueNetwork network = koi::test::synthetic_network_v5();
    const auto encoded = koi::NnueLoader::serialize(network);
    require(encoded.has_value(), "synthetic v5 NNUE network must serialize");
    const auto repeated = koi::NnueLoader::serialize(network);
    require(repeated.has_value() && *encoded == *repeated,
            "v5 NNUE serialization must be byte deterministic");

    constexpr std::size_t kInputUnits = 36864;
    constexpr std::size_t kHiddenUnits = 32;
    constexpr std::size_t kOutputBuckets = 8;
    constexpr std::size_t kL1Units = 8;
    constexpr std::size_t kPayloadSize = kInputUnits * kHiddenUnits * 2 +
        kHiddenUnits * 4 + kL1Units * kHiddenUnits + kL1Units * 4 +
        kOutputBuckets * kL1Units + kOutputBuckets * 4;
    const std::size_t strings = koi::kKoiNnueQuantization.size() +
        koi::kKoiNnueHalfkaThreatV5FeatureSet.size();
    require(encoded->size() == 76 + strings + kPayloadSize,
            "v5 container size must match the manifest, strings and payload formula");

    const auto decoded = koi::NnueLoader::load(*encoded);
    require(decoded.has_value(), "serialized v5 NNUE network must load");
    require(decoded->manifest.version == koi::kKoiNnueHalfkaThreatV5FormatVersion &&
                decoded->manifest.layer_sizes == koi::NnueLayerSizes{36864, 32, 8, 8} &&
                decoded->manifest.feature_set == "halfka-king-bucket-v1+threat-pairs-v1" &&
                decoded->manifest.quantization == "int16/int8" &&
                decoded->hidden_shift == 7 && decoded->l1_shift == 6 &&
                decoded->output_shift == 12 && decoded->bottleneck_shift == 0 &&
                decoded->feature_weights.size() == kInputUnits * kHiddenUnits &&
                decoded->l1_weights.size() == kL1Units * kHiddenUnits &&
                decoded->l1_bias.size() == kL1Units &&
                decoded->bottleneck_weights.size() == kOutputBuckets * kL1Units &&
                decoded->bottleneck_bias.size() == kOutputBuckets &&
                decoded->output_weights.empty(),
            "v5 manifest, shifts and L1 arrays must survive a round trip");
    require(decoded->manifest.network_sha256 == kExpectedV5Digest,
            "v5 payload checksum must be stable: " +
                hex_digest(decoded->manifest.network_sha256));
    require(decoded->l1_weights == network.l1_weights &&
                decoded->l1_bias == network.l1_bias,
            "v5 L1 weights and biases must round trip exactly");
}

void test_v5_manifest_validation_rejects_mismatches() {
    koi::NnueNetwork legacy_features = koi::test::synthetic_network_v5();
    legacy_features.manifest.feature_set = "piece-square-king-pawn-v2";
    const auto legacy_features_result = koi::NnueLoader::serialize(legacy_features);
    require(!legacy_features_result.has_value() &&
                legacy_features_result.error().code ==
                    koi::NnueErrorCode::unsupported_feature_set,
            "v5 networks must reject the legacy feature sets");

    koi::NnueNetwork wrong_input = koi::test::synthetic_network_v5();
    wrong_input.manifest.layer_sizes[0] = 9216;
    const auto wrong_input_result = koi::NnueLoader::serialize(wrong_input);
    require(!wrong_input_result.has_value() &&
                wrong_input_result.error().code == koi::NnueErrorCode::invalid_dimensions,
            "v5 networks must use exactly 36864 input units");

    koi::NnueNetwork odd_hidden = koi::test::synthetic_network_v5();
    odd_hidden.manifest.layer_sizes[1] = 31;
    const auto odd_hidden_result = koi::NnueLoader::serialize(odd_hidden);
    require(!odd_hidden_result.has_value() &&
                odd_hidden_result.error().code == koi::NnueErrorCode::invalid_dimensions,
            "v5 networks must reject odd hidden widths");

    koi::NnueNetwork narrow_hidden = koi::test::synthetic_network_v5();
    narrow_hidden.manifest.layer_sizes[1] = 16;
    const auto narrow_hidden_result = koi::NnueLoader::serialize(narrow_hidden);
    require(!narrow_hidden_result.has_value() &&
                narrow_hidden_result.error().code == koi::NnueErrorCode::invalid_dimensions,
            "v5 networks must reject hidden widths below the named minimum");

    koi::NnueNetwork wide_hidden = koi::test::synthetic_network_v5();
    wide_hidden.manifest.layer_sizes[1] = 8194;
    const auto wide_hidden_result = koi::NnueLoader::serialize(wide_hidden);
    require(!wide_hidden_result.has_value() &&
                wide_hidden_result.error().code == koi::NnueErrorCode::invalid_dimensions,
            "v5 networks must reject hidden widths above the named maximum");

    koi::NnueNetwork wrong_buckets = koi::test::synthetic_network_v5();
    wrong_buckets.manifest.layer_sizes[2] = 4;
    const auto wrong_buckets_result = koi::NnueLoader::serialize(wrong_buckets);
    require(!wrong_buckets_result.has_value() &&
                wrong_buckets_result.error().code == koi::NnueErrorCode::invalid_dimensions,
            "v5 networks must use exactly eight output buckets");

    koi::NnueNetwork narrow_l1 = koi::test::synthetic_network_v5();
    narrow_l1.manifest.layer_sizes[3] = 4;
    const auto narrow_l1_result = koi::NnueLoader::serialize(narrow_l1);
    require(!narrow_l1_result.has_value() &&
                narrow_l1_result.error().code == koi::NnueErrorCode::invalid_dimensions,
            "v5 networks must reject L1 layers below the named minimum");

    koi::NnueNetwork wide_l1 = koi::test::synthetic_network_v5();
    wide_l1.manifest.layer_sizes[3] = 129;
    const auto wide_l1_result = koi::NnueLoader::serialize(wide_l1);
    require(!wide_l1_result.has_value() &&
                wide_l1_result.error().code == koi::NnueErrorCode::invalid_dimensions,
            "v5 networks must reject L1 layers above the named maximum");

    koi::NnueNetwork bad_hidden_shift = koi::test::synthetic_network_v5();
    bad_hidden_shift.hidden_shift = 21;
    const auto bad_hidden_shift_result = koi::NnueLoader::serialize(bad_hidden_shift);
    require(!bad_hidden_shift_result.has_value() &&
                bad_hidden_shift_result.error().code == koi::NnueErrorCode::malformed_manifest,
            "v5 serialization must reject hidden shifts above the named limit");

    koi::NnueNetwork bad_l1_shift = koi::test::synthetic_network_v5();
    bad_l1_shift.l1_shift = 21;
    const auto bad_l1_shift_result = koi::NnueLoader::serialize(bad_l1_shift);
    require(!bad_l1_shift_result.has_value() &&
                bad_l1_shift_result.error().code == koi::NnueErrorCode::malformed_manifest,
            "v5 serialization must reject L1 shifts above the named limit");

    koi::NnueNetwork bad_output_shift = koi::test::synthetic_network_v5();
    bad_output_shift.output_shift = 21;
    const auto bad_output_shift_result = koi::NnueLoader::serialize(bad_output_shift);
    require(!bad_output_shift_result.has_value() &&
                bad_output_shift_result.error().code == koi::NnueErrorCode::malformed_manifest,
            "v5 serialization must reject output shifts above the named limit");

    koi::NnueNetwork bad_bottleneck = koi::test::synthetic_network_v5();
    bad_bottleneck.bottleneck_shift = 1;
    const auto bad_bottleneck_result = koi::NnueLoader::serialize(bad_bottleneck);
    require(!bad_bottleneck_result.has_value() &&
                bad_bottleneck_result.error().code == koi::NnueErrorCode::malformed_manifest,
            "v5 serialization must reject a nonzero bottleneck shift");
}

void test_v5_container_rejects_corruption() {
    const auto encoded = koi::NnueLoader::serialize(koi::test::synthetic_network_v5());
    require(encoded.has_value(), "v5 corruption fixture must serialize");

    std::vector<std::uint8_t> reserved_byte = *encoded;
    reserved_byte[31] = 1;
    const auto reserved_byte_result = koi::NnueLoader::load(reserved_byte);
    require(!reserved_byte_result.has_value() &&
                reserved_byte_result.error().code == koi::NnueErrorCode::malformed_manifest,
            "a nonzero v5 reserved byte must be rejected");

    std::vector<std::uint8_t> corrupt_l1_shift = *encoded;
    corrupt_l1_shift[30] = 21;
    const auto corrupt_l1_shift_result = koi::NnueLoader::load(corrupt_l1_shift);
    require(!corrupt_l1_shift_result.has_value() &&
                corrupt_l1_shift_result.error().code == koi::NnueErrorCode::malformed_manifest,
            "v5 L1 shifts above the named limit must be rejected before inference");

    std::vector<std::uint8_t> future_version = *encoded;
    future_version[8] = 7;
    const auto future_version_result = koi::NnueLoader::load(future_version);
    require(!future_version_result.has_value() &&
                future_version_result.error().code == koi::NnueErrorCode::unsupported_version,
            "a future v5 container version must be rejected");

    std::vector<std::uint8_t> truncated = *encoded;
    truncated.pop_back();
    const auto truncated_result = koi::NnueLoader::load(truncated);
    require(!truncated_result.has_value() &&
                truncated_result.error().code == koi::NnueErrorCode::invalid_file_size,
            "truncated v5 payloads must be rejected");
}

void verify_incremental_against_reference(koi::NnueWorker& incremental,
                                          koi::NnueWorker& reference,
                                          const koi::GameState& state) {
    const koi::Color mover = state.side_to_move();
    const int incremental_score = incremental.evaluate(state, mover);
    const int reference_score = reference.evaluate(state, mover);
    require(incremental_score == reference_score,
            "incremental v4 score must match a full recompute: " +
                std::to_string(incremental_score) + " != " +
                std::to_string(reference_score));
    require(incremental.accumulator().values == reference.accumulator().values &&
                incremental.accumulator().bottleneck_values ==
                    reference.accumulator().bottleneck_values,
            "incremental v4 accumulators must match a full recompute");
    require(incremental.evaluate(state, koi::opposite(mover)) == -incremental_score,
            "incremental v4 evaluation must mirror the requested perspective");
}

void walk_incremental_game(const std::string_view fen, const int plies,
                           const std::uint64_t seed,
                           std::shared_ptr<const koi::NnueNetwork> weights = nullptr) {
    const auto parsed = koi::GameState::from_fen(fen);
    require(parsed.has_value(), "incremental fixture FEN must parse");
    koi::GameState state = *parsed;
    if (!weights) {
        weights = std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network_v4());
    }
    koi::NnueWorker incremental(weights);
    koi::NnueWorker reference(weights);
    std::uint64_t rng = seed;
    const auto next = [&rng]() {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return rng;
    };

    verify_incremental_against_reference(incremental, reference, state);
    const std::uint64_t fallbacks = incremental.incremental_fallback_count();

    std::vector<bool> null_steps;
    for (int ply = 0; ply < plies; ++ply) {
        if ((next() % 7U) == 0U) {
            const std::uint64_t parent_key = state.position_key();
            if (!state.make_null_move()) {
                break;
            }
            incremental.on_make_null_move(state, ply, parent_key);
            null_steps.push_back(true);
            verify_incremental_against_reference(incremental, reference, state);
            continue;
        }
        const std::vector<koi::MoveMetadata> moves = state.legal_moves_with_metadata();
        if (moves.empty()) {
            break;
        }
        const koi::MoveMetadata& metadata =
            moves[static_cast<std::size_t>(next() % moves.size())];
        const std::uint64_t parent_key = state.position_key();
        require(state.make_search_move(metadata), "incremental fixture move must be legal");
        incremental.on_make_move(state, metadata, ply, parent_key);
        null_steps.push_back(false);
        verify_incremental_against_reference(incremental, reference, state);
    }

    for (int index = static_cast<int>(null_steps.size()) - 1; index >= 0; --index) {
        const int child_ply = index + 1;
        if (null_steps[static_cast<std::size_t>(index)]) {
            incremental.on_unmake_null_move(child_ply);
            require(state.unmake_null_move(), "incremental fixture null move must unmake");
        } else {
            incremental.on_unmake_move(child_ply);
            state.unmake_move();
        }
        verify_incremental_against_reference(incremental, reference, state);
    }

    require(incremental.incremental_fallback_count() == fallbacks,
            "provided hooks must never force a full incremental fallback");
}

void test_v4_incremental_matches_full_recompute() {
    walk_incremental_game("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 28,
                          0xA5A5A5A5ULL);
    walk_incremental_game("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", 20,
                          0x123456789ULL);
    walk_incremental_game("4k3/P6p/8/8/8/8/7P/4K3 w - - 0 1", 16, 0xDEADBEEFULL);
    walk_incremental_game("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", 12, 0xC0FFEEULL);
}

void test_v4_incremental_handles_king_bucket_crossing() {
    const auto weights =
        std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network_v4());
    koi::GameState state = koi::GameState::startpos();
    koi::NnueWorker incremental(weights);
    koi::NnueWorker reference(weights);
    verify_incremental_against_reference(incremental, reference, state);
    const std::uint64_t fallbacks = incremental.incremental_fallback_count();

    int ply = 0;
    for (const std::string_view move_text :
         {"d2d4", "e7e5", "e1d2", "e8e7", "d2d3", "e7d6"}) {
        const auto move = koi::Move::parse_uci(move_text);
        require(move.has_value(), "king-bucket fixture move must parse");
        const auto metadata = state.describe_move(*move);
        require(metadata.has_value(), "king-bucket fixture move must describe");
        const std::uint64_t parent_key = state.position_key();
        require(state.make_search_move(*metadata), "king-bucket fixture move must be legal");
        incremental.on_make_move(state, *metadata, ply, parent_key);
        ++ply;
        verify_incremental_against_reference(incremental, reference, state);
    }

    for (int index = ply - 1; index >= 0; --index) {
        incremental.on_unmake_move(index + 1);
        state.unmake_move();
        verify_incremental_against_reference(incremental, reference, state);
    }

    require(incremental.incremental_fallback_count() == fallbacks,
            "a king-bucket crossing must refresh in place without a full fallback");
}

void test_v4_incremental_recovers_from_skipped_hooks() {
    const auto weights =
        std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network_v4());
    koi::GameState state = koi::GameState::startpos();
    koi::NnueWorker incremental(weights);
    koi::NnueWorker reference(weights);
    verify_incremental_against_reference(incremental, reference, state);
    const std::uint64_t after_root = incremental.incremental_fallback_count();

    const auto move = koi::Move::parse_uci("e2e4");
    require(move.has_value(), "recovery fixture move must parse");
    const auto metadata = state.describe_move(*move);
    require(metadata.has_value(), "recovery fixture move must describe");
    require(state.make_search_move(*metadata), "recovery fixture move must be legal");
    verify_incremental_against_reference(incremental, reference, state);
    require(incremental.incremental_fallback_count() == after_root + 1,
            "a skipped make hook must fall back to a full recompute");

    state.unmake_move();
    verify_incremental_against_reference(incremental, reference, state);
    require(incremental.incremental_fallback_count() == after_root + 2,
            "a skipped make hook must also fall back after unmaking");
}

void test_v1_v2_serialization_rejects_nonzero_shifts() {
    koi::NnueNetwork shifted = koi::test::synthetic_network_v2();
    shifted.output_shift = 5;
    const auto rejected = koi::NnueLoader::serialize(shifted);
    require(!rejected.has_value() &&
                rejected.error().code == koi::NnueErrorCode::malformed_manifest,
            "v1/v2 serialization must reject nonzero shifts instead of dropping them");

    const auto encoded = koi::NnueLoader::serialize(koi::test::synthetic_network_v2());
    require(encoded.has_value(), "valid v2 networks still serialize");
    const auto decoded = koi::NnueLoader::load(*encoded);
    require(decoded.has_value(), "valid v2 containers still load");
    const auto repeated = koi::NnueLoader::serialize(*decoded);
    require(repeated.has_value() && *repeated == *encoded,
            "v2 round trips must stay byte-identical");
}

void test_invalid_in_memory_network_is_unusable() {
    koi::NnueNetwork broken = koi::test::synthetic_network_v4();
    broken.manifest.layer_sizes[1] = 31;
    const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(broken));
    const koi::NnueEvaluator evaluator(weights);
    const koi::GameState state = require_state("4k3/8/8/8/8/8/P7/4K3 w - - 0 1");
    // An unusable NNUE network must fail cleanly rather than fabricating scores;
    // the boot path rejects invalid networks instead of substituting HCE.
    require(evaluator.evaluate(state, state.side_to_move()) == 0,
            "an unusable in-memory network must not fall back to a classical score");
    require(evaluator.create_worker() == nullptr,
            "invalid in-memory networks must not create worker state");
}

void test_one_shot_evaluation_matches_stateless_inference() {
    const auto weights =
        std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network_v4());
    const koi::NnueEvaluator evaluator(weights);
    const koi::GameState state =
        require_state("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4");
    koi::NnueWorker worker(weights);
    const koi::EvaluationFeatures features = koi::EvaluationFeatureExtractor::extract(state);
    require(evaluator.evaluate(state, state.side_to_move()) ==
                worker.evaluate(features, state.side_to_move()),
            "one-shot NnueEvaluator::evaluate must match stateless feature inference");
}

void play_scripted_incremental(const std::string& fen,
                               std::initializer_list<std::string_view> moves,
                               std::shared_ptr<const koi::NnueNetwork> weights = nullptr) {
    if (!weights) {
        weights = std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network_v4());
    }
    koi::GameState state = require_state(fen);
    koi::NnueWorker incremental(weights);
    koi::NnueWorker reference(weights);
    verify_incremental_against_reference(incremental, reference, state);
    const std::uint64_t fallbacks = incremental.incremental_fallback_count();

    int ply = 0;
    for (const std::string_view move_text : moves) {
        const auto move = koi::Move::parse_uci(move_text);
        require(move.has_value(),
                std::string("scripted incremental move must parse: ") + std::string(move_text));
        const auto metadata = state.describe_move(*move);
        require(metadata.has_value(),
                std::string("scripted incremental move must describe: ") + std::string(move_text) +
                    " in " + fen);
        const std::uint64_t parent_key = state.position_key();
        require(state.make_search_move(*metadata),
                std::string("scripted incremental move must be legal: ") + std::string(move_text) +
                    " in " + fen);
        incremental.on_make_move(state, *metadata, ply, parent_key);
        ++ply;
        verify_incremental_against_reference(incremental, reference, state);
    }

    for (int index = ply - 1; index >= 0; --index) {
        incremental.on_unmake_move(index + 1);
        state.unmake_move();
        verify_incremental_against_reference(incremental, reference, state);
    }

    require(incremental.incremental_fallback_count() == fallbacks,
            "scripted special moves must not need a full refresh");
}

void test_v4_incremental_scripted_special_moves() {
    // A castled white rook lands on f1/d1 and attacks the black castling
    // squares, so each side's castles are scripted from its own fixture.
    play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", {"e1g1"});
    play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", {"e1c1"});
    play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", {"e8g8"});
    play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", {"e8c8"});
    play_scripted_incremental("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
                              {"e5f6"});
    play_scripted_incremental("rnbqkbnr/pppp1ppp/8/8/3Pp3/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 3",
                              {"e4d3"});
    play_scripted_incremental("n3k3/1P6/8/8/8/8/8/4K3 w - - 0 1", {"b7a8q"});
}

void test_v4_incremental_wide_accumulation_deltas() {
    // Saturating biases plus alternating extreme feature rows push the
    // incremental deltas into int32 overflow, so the AVX2 delta path must fall
    // back to the scalar int64 clamp and still match a full recompute.
    koi::NnueNetwork network = koi::test::synthetic_network_v4();
    const std::size_t hidden = network.manifest.layer_sizes[1];
    for (std::size_t index = 0; index < hidden; ++index) {
        network.hidden_bias[index] = std::numeric_limits<std::int32_t>::max() - 100;
    }
    for (std::size_t index = 0; index < network.feature_weights.size(); ++index) {
        network.feature_weights[index] =
            index % 2U == 0U ? static_cast<std::int16_t>(32767)
                             : static_cast<std::int16_t>(-32768);
    }
    const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(network));
    play_scripted_incremental("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                              {"e2e4", "e7e5", "g1f3", "b8c6", "f1b5"}, weights);
}

void test_v5_incremental_matches_full_recompute() {
    const auto weights =
        std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network_v5());
    walk_incremental_game("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 28,
                          0xA5A5A5A5ULL, weights);
    walk_incremental_game("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", 20,
                          0x123456789ULL, weights);
    walk_incremental_game("4k3/P6p/8/8/8/8/7P/4K3 w - - 0 1", 16, 0xDEADBEEFULL, weights);
    walk_incremental_game("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", 12, 0xC0FFEEULL, weights);
}

void test_v5_incremental_handles_king_bucket_crossing() {
    const auto weights =
        std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network_v5());
    koi::GameState state = koi::GameState::startpos();
    koi::NnueWorker incremental(weights);
    koi::NnueWorker reference(weights);
    verify_incremental_against_reference(incremental, reference, state);
    const std::uint64_t fallbacks = incremental.incremental_fallback_count();

    int ply = 0;
    for (const std::string_view move_text :
         {"d2d4", "e7e5", "e1d2", "e8e7", "d2d3", "e7d6"}) {
        const auto move = koi::Move::parse_uci(move_text);
        require(move.has_value(), "king-bucket fixture move must parse");
        const auto metadata = state.describe_move(*move);
        require(metadata.has_value(), "king-bucket fixture move must describe");
        const std::uint64_t parent_key = state.position_key();
        require(state.make_search_move(*metadata), "king-bucket fixture move must be legal");
        incremental.on_make_move(state, *metadata, ply, parent_key);
        ++ply;
        verify_incremental_against_reference(incremental, reference, state);
    }

    for (int index = ply - 1; index >= 0; --index) {
        incremental.on_unmake_move(index + 1);
        state.unmake_move();
        verify_incremental_against_reference(incremental, reference, state);
    }

    require(incremental.incremental_fallback_count() == fallbacks,
            "a v5 king-bucket crossing must refresh in place without a full fallback");
}

void test_v5_incremental_recovers_from_skipped_hooks() {
    const auto weights =
        std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network_v5());
    koi::GameState state = koi::GameState::startpos();
    koi::NnueWorker incremental(weights);
    koi::NnueWorker reference(weights);
    verify_incremental_against_reference(incremental, reference, state);
    const std::uint64_t after_root = incremental.incremental_fallback_count();

    const auto move = koi::Move::parse_uci("e2e4");
    require(move.has_value(), "recovery fixture move must parse");
    const auto metadata = state.describe_move(*move);
    require(metadata.has_value(), "recovery fixture move must describe");
    require(state.make_search_move(*metadata), "recovery fixture move must be legal");
    verify_incremental_against_reference(incremental, reference, state);
    require(incremental.incremental_fallback_count() == after_root + 1,
            "a skipped v5 make hook must fall back to a full recompute");

    state.unmake_move();
    verify_incremental_against_reference(incremental, reference, state);
    require(incremental.incremental_fallback_count() == after_root + 2,
            "a skipped v5 make hook must also fall back after unmaking");
}

void test_v5_incremental_scripted_special_moves() {
    const auto weights =
        std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network_v5());
    play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", {"e1g1"}, weights);
    play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", {"e1c1"}, weights);
    play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", {"e8g8"}, weights);
    play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", {"e8c8"}, weights);
    play_scripted_incremental("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
                              {"e5f6"}, weights);
    play_scripted_incremental("rnbqkbnr/pppp1ppp/8/8/3Pp3/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 3",
                              {"e4d3"}, weights);
    play_scripted_incremental("n3k3/1P6/8/8/8/8/8/4K3 w - - 0 1", {"b7a8q"}, weights);
}

void test_v5_incremental_wide_accumulation_deltas() {
    koi::NnueNetwork network = koi::test::synthetic_network_v5();
    const std::size_t hidden = network.manifest.layer_sizes[1];
    for (std::size_t index = 0; index < hidden; ++index) {
        network.hidden_bias[index] = std::numeric_limits<std::int32_t>::max() - 100;
    }
    for (std::size_t index = 0; index < network.feature_weights.size(); ++index) {
        network.feature_weights[index] =
            index % 2U == 0U ? static_cast<std::int16_t>(32767)
                             : static_cast<std::int16_t>(-32768);
    }
    const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(network));
    play_scripted_incremental("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                              {"e2e4", "e7e5", "g1f3", "b8c6", "f1b5"}, weights);
}

void test_v6_container_round_trip_and_validation() {
    const koi::NnueNetwork network = koi::test::synthetic_network_v6();
    const auto encoded = koi::NnueLoader::serialize(network);
    require(encoded.has_value(), "synthetic v6 NNUE network must serialize");
    const auto repeated = koi::NnueLoader::serialize(network);
    require(repeated.has_value() && *encoded == *repeated,
            "v6 NNUE serialization must be byte deterministic");

    constexpr std::size_t kInputUnits = 36864;
    constexpr std::size_t kHiddenUnits = 32;
    constexpr std::size_t kOutputBuckets = 8;
    constexpr std::size_t kL1Units = 8;
    constexpr std::size_t kPayloadSize = kInputUnits * kHiddenUnits * 2 +
        kHiddenUnits * 4 + kL1Units * kHiddenUnits + kL1Units * kHiddenUnits + kL1Units * 4 +
        kOutputBuckets * kL1Units + kOutputBuckets * 4;
    const std::size_t strings = koi::kKoiNnueQuantization.size() +
        koi::kKoiNnueHalfkaThreatV5FeatureSet.size();
    require(encoded->size() == 76 + strings + kPayloadSize,
            "v6 container size must match the manifest, strings and payload formula");

    // Explicit payload layout: l1_diff_weights sits between l1_weights and
    // l1_bias, so its first byte is at feature weights + hidden bias + L1
    // weights after the strings.
    const std::size_t l1_weights_start = 76 + strings +
        kInputUnits * kHiddenUnits * 2 + kHiddenUnits * 4;
    const std::size_t l1_diff_start = l1_weights_start + kL1Units * kHiddenUnits;
    require((*encoded)[l1_weights_start] ==
                    static_cast<std::uint8_t>(network.l1_weights[0]) &&
                (*encoded)[l1_diff_start] ==
                    static_cast<std::uint8_t>(network.l1_diff_weights[0]) &&
                (*encoded)[l1_diff_start + kL1Units * kHiddenUnits] ==
                    static_cast<std::uint8_t>(network.l1_bias[0] & 0xFF),
            "v6 payload must place l1_diff_weights between l1_weights and l1_bias");

    // The synthetic fixture stays on the legacy combined head: the formerly
    // reserved byte is zero so the Python cross-language fixture keeps testing
    // the legacy formula.
    require((*encoded)[31] == 0,
            "the legacy v6 fixture must keep the formerly reserved byte zero");

    const auto decoded = koi::NnueLoader::load(*encoded);
    require(decoded.has_value(), "serialized v6 NNUE network must load");
    require(decoded->manifest.version == koi::kKoiNnueHalfkaThreatV6FormatVersion &&
                decoded->manifest.layer_sizes == koi::NnueLayerSizes{36864, 32, 8, 8} &&
                decoded->manifest.feature_set == "halfka-king-bucket-v1+threat-pairs-v1" &&
                decoded->manifest.quantization == "int16/int8" &&
                decoded->hidden_shift == 7 && decoded->l1_shift == 6 &&
                decoded->l1_diff_shift == 0 &&
                decoded->output_shift == 12 && decoded->bottleneck_shift == 0 &&
                decoded->feature_weights.size() == kInputUnits * kHiddenUnits &&
                decoded->l1_weights.size() == kL1Units * kHiddenUnits &&
                decoded->l1_diff_weights.size() == kL1Units * kHiddenUnits &&
                decoded->l1_bias.size() == kL1Units &&
                decoded->bottleneck_weights.size() == kOutputBuckets * kL1Units &&
                decoded->bottleneck_bias.size() == kOutputBuckets &&
                decoded->output_weights.empty(),
            "v6 manifest, shifts and L1 arrays must survive a round trip");
    require(decoded->manifest.network_sha256 == kExpectedV6Digest,
            "v6 payload checksum must be stable: " +
                hex_digest(decoded->manifest.network_sha256));
    require(decoded->l1_weights == network.l1_weights &&
                decoded->l1_diff_weights == network.l1_diff_weights &&
                decoded->l1_bias == network.l1_bias,
            "v6 L1 weights, difference weights and biases must round trip exactly");
}

void test_v6_manifest_validation_rejects_mismatches() {
    koi::NnueNetwork legacy_features = koi::test::synthetic_network_v6();
    legacy_features.manifest.feature_set = "piece-square-king-pawn-v2";
    const auto legacy_features_result = koi::NnueLoader::serialize(legacy_features);
    require(!legacy_features_result.has_value() &&
                legacy_features_result.error().code ==
                    koi::NnueErrorCode::unsupported_feature_set,
            "v6 networks must reject the legacy feature sets");

    koi::NnueNetwork wrong_input = koi::test::synthetic_network_v6();
    wrong_input.manifest.layer_sizes[0] = 9216;
    const auto wrong_input_result = koi::NnueLoader::serialize(wrong_input);
    require(!wrong_input_result.has_value() &&
                wrong_input_result.error().code == koi::NnueErrorCode::invalid_dimensions,
            "v6 networks must use exactly 36864 input units");

    koi::NnueNetwork narrow_l1 = koi::test::synthetic_network_v6();
    narrow_l1.manifest.layer_sizes[3] = 4;
    const auto narrow_l1_result = koi::NnueLoader::serialize(narrow_l1);
    require(!narrow_l1_result.has_value() &&
                narrow_l1_result.error().code == koi::NnueErrorCode::invalid_dimensions,
            "v6 networks must reject L1 layers below the named minimum");

    koi::NnueNetwork bad_l1_shift = koi::test::synthetic_network_v6();
    bad_l1_shift.l1_shift = 21;
    const auto bad_l1_shift_result = koi::NnueLoader::serialize(bad_l1_shift);
    require(!bad_l1_shift_result.has_value() &&
                bad_l1_shift_result.error().code == koi::NnueErrorCode::malformed_manifest,
            "v6 serialization must reject L1 shifts above the named limit");

    koi::NnueNetwork bad_bottleneck = koi::test::synthetic_network_v6();
    bad_bottleneck.bottleneck_shift = 1;
    const auto bad_bottleneck_result = koi::NnueLoader::serialize(bad_bottleneck);
    require(!bad_bottleneck_result.has_value() &&
                bad_bottleneck_result.error().code == koi::NnueErrorCode::malformed_manifest,
            "v6 serialization must reject a nonzero bottleneck shift");

    // The difference matrix is strictly a v6 payload member.
    koi::NnueNetwork v5_with_diff = koi::test::synthetic_network_v5();
    v5_with_diff.l1_diff_weights.assign(8U * 32U, 1);
    const auto v5_with_diff_result = koi::NnueLoader::serialize(v5_with_diff);
    require(!v5_with_diff_result.has_value() &&
                v5_with_diff_result.error().code == koi::NnueErrorCode::invalid_dimensions,
            "v5 networks carrying l1_diff_weights must be rejected");

    koi::NnueNetwork v6_missing_diff = koi::test::synthetic_network_v6();
    v6_missing_diff.l1_diff_weights.clear();
    const auto v6_missing_diff_result = koi::NnueLoader::serialize(v6_missing_diff);
    require(!v6_missing_diff_result.has_value() &&
                v6_missing_diff_result.error().code == koi::NnueErrorCode::invalid_dimensions,
            "v6 networks missing l1_diff_weights must be rejected");
}

void test_v6_container_rejects_corruption() {
    const auto encoded = koi::NnueLoader::serialize(koi::test::synthetic_network_v6());
    require(encoded.has_value(), "v6 corruption fixture must serialize");

    // The formerly reserved byte carries the split diff shift for v6: any
    // value in range selects the split head, values above the shift limit are
    // rejected before inference.
    std::vector<std::uint8_t> split_shift = *encoded;
    split_shift[31] = 1;
    const auto split_shift_result = koi::NnueLoader::load(split_shift);
    require(split_shift_result.has_value() && split_shift_result->l1_diff_shift == 1,
            "a nonzero v6 header byte must select the split pair/diff head");

    std::vector<std::uint8_t> corrupt_diff_shift = *encoded;
    corrupt_diff_shift[31] = 21;
    const auto corrupt_diff_shift_result = koi::NnueLoader::load(corrupt_diff_shift);
    require(!corrupt_diff_shift_result.has_value() &&
                corrupt_diff_shift_result.error().code == koi::NnueErrorCode::malformed_manifest,
            "v6 diff shifts above the named limit must be rejected");

    std::vector<std::uint8_t> corrupt_l1_shift = *encoded;
    corrupt_l1_shift[30] = 21;
    const auto corrupt_l1_shift_result = koi::NnueLoader::load(corrupt_l1_shift);
    require(!corrupt_l1_shift_result.has_value() &&
                corrupt_l1_shift_result.error().code == koi::NnueErrorCode::malformed_manifest,
            "v6 L1 shifts above the named limit must be rejected before inference");

    std::vector<std::uint8_t> future_version = *encoded;
    future_version[8] = 7;
    const auto future_version_result = koi::NnueLoader::load(future_version);
    require(!future_version_result.has_value() &&
                future_version_result.error().code == koi::NnueErrorCode::unsupported_version,
            "a future v6 container version must be rejected");

    // Downgrading the version byte leaves the v6-sized payload behind, so the
    // loader must reject the size instead of misreading the difference matrix.
    std::vector<std::uint8_t> downgraded = *encoded;
    downgraded[8] = 5;
    const auto downgraded_result = koi::NnueLoader::load(downgraded);
    require(!downgraded_result.has_value() &&
                downgraded_result.error().code == koi::NnueErrorCode::invalid_file_size,
            "a v6 payload under a v5 version byte must be rejected");

    std::vector<std::uint8_t> truncated = *encoded;
    truncated.pop_back();
    const auto truncated_result = koi::NnueLoader::load(truncated);
    require(!truncated_result.has_value() &&
                truncated_result.error().code == koi::NnueErrorCode::invalid_file_size,
            "truncated v6 payloads must be rejected");
}

void test_v6_scalar_matches_independent_reference() {
    const auto weights =
        std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network_v6());
    koi::NnueWorker worker(weights);
    const std::vector<koi::GameState> states{
        koi::GameState::startpos(),
        require_state("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4"),
        require_state("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R w KQkq - 0 1"),
        require_state("4k3/8/8/8/8/8/P7/4K3 w - - 0 1"),
    };
    for (const koi::GameState& state : states) {
        const koi::EvaluationFeatures features =
            koi::EvaluationFeatureExtractor::extract(state);
        const koi::Color mover = features.position.side_to_move;
        const int expected = reference_v6_score(*weights, features, mover);
        const int scalar = worker.evaluate(features, mover, koi::NnueInferencePath::scalar);
        require(scalar == expected,
                "v6 scalar inference must match the independent reference: " +
                    std::to_string(scalar) + " != " + std::to_string(expected));
        require(worker.evaluate(features, koi::opposite(mover),
                                koi::NnueInferencePath::scalar) == -scalar,
                "v6 perspective sign must mirror the caller's perspective");
        require(worker.accumulator().values.size() == 32 &&
                    worker.accumulator().bottleneck_values.size() == 32,
                "v6 accumulator must expose the hidden activations and pair products");
    }
}

void test_v6_inference_paths_agree_on_random_weights() {
    koi::NnueNetwork network = koi::test::synthetic_network_v6();
    for (std::size_t index = 0; index < network.feature_weights.size(); ++index) {
        network.feature_weights[index] =
            static_cast<std::int16_t>(static_cast<int>(index * 37U % 2001U) - 1000);
    }
    for (std::size_t index = 0; index < network.hidden_bias.size(); ++index) {
        network.hidden_bias[index] =
            static_cast<std::int32_t>(static_cast<int>(index * 97U % 251U) - 125);
    }
    for (std::size_t index = 0; index < network.l1_weights.size(); ++index) {
        network.l1_weights[index] =
            static_cast<std::int8_t>(static_cast<int>(index * 29U % 255U) - 127);
    }
    for (std::size_t index = 0; index < network.l1_diff_weights.size(); ++index) {
        network.l1_diff_weights[index] =
            static_cast<std::int8_t>(static_cast<int>(index * 53U % 255U) - 127);
    }
    for (std::size_t index = 0; index < network.l1_bias.size(); ++index) {
        network.l1_bias[index] =
            static_cast<std::int32_t>(static_cast<int>(index * 13U) - 50);
    }
    for (std::size_t index = 0; index < network.bottleneck_weights.size(); ++index) {
        network.bottleneck_weights[index] =
            static_cast<std::int8_t>(static_cast<int>(index * 43U % 255U) - 127);
    }
    for (std::size_t index = 0; index < network.bottleneck_bias.size(); ++index) {
        network.bottleneck_bias[index] =
            static_cast<std::int32_t>(static_cast<int>(index * 17U) - 60);
    }
    network.l1_shift = 6;
    network.output_shift = 12;

    const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(network));
    koi::NnueWorker scalar_worker(weights);
    koi::NnueWorker avx2_worker(weights);
    const std::vector<koi::GameState> states{
        koi::GameState::startpos(),
        require_state("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4"),
        require_state("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R w KQkq - 0 1"),
        require_state("4k3/8/8/8/8/8/P7/4K3 w - - 0 1"),
    };
    for (const koi::GameState& state : states) {
        const koi::EvaluationFeatures features =
            koi::EvaluationFeatureExtractor::extract(state);
        const koi::Color mover = features.position.side_to_move;
        const int expected = reference_v6_score(*weights, features, mover);
        const int scalar = scalar_worker.evaluate(features, mover,
                                                  koi::NnueInferencePath::scalar);
        const int avx2 = avx2_worker.evaluate(features, mover,
                                              koi::NnueInferencePath::avx2_compatible);
        require(scalar == expected && avx2 == expected &&
                    avx2_worker.accumulator().values == scalar_worker.accumulator().values &&
                    avx2_worker.accumulator().bottleneck_values ==
                        scalar_worker.accumulator().bottleneck_values,
                "v6 scalar and AVX2 paths must agree on wide random weights: " +
                    std::to_string(scalar) + "/" + std::to_string(avx2) + " != " +
                    std::to_string(expected));
    }
}

void test_v6_golden_score() {
    const auto weights =
        std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network_v6());
    koi::NnueWorker worker(weights);
    const koi::EvaluationFeatures features =
        koi::EvaluationFeatureExtractor::extract(koi::GameState::startpos());
    const int scalar = worker.evaluate(features, koi::Color::white,
                                       koi::NnueInferencePath::scalar);
    const int avx2 = worker.evaluate(features, koi::Color::white,
                                     koi::NnueInferencePath::avx2_compatible);
    require(scalar == kExpectedV6GoldenScore && avx2 == kExpectedV6GoldenScore,
            "v6 golden startpos score must stay pinned: score=" + std::to_string(scalar) +
                " avx2=" + std::to_string(avx2));
}

void test_v6_split_diff_shift_matches_independent_reference() {
    // A v6 container with a nonzero l1_diff_shift takes the split head
    // `(pair_sum >> l1_shift) + (diff_sum >> l1_diff_shift) + bias` while the
    // legacy combined head keeps `(pair_sum + diff_sum + bias) >> l1_shift`.
    koi::NnueNetwork network = koi::test::synthetic_network_v6();
    // Controlled weights: the pair and diff channels are zeroed and a single
    // L1 unit is observed, so the two head formulas land in different
    // (non-saturated) L1 ranges: the split head adds the bias at the raw 127
    // scale while the legacy head shifts the combined sum.  Unit 4 reads
    // bias + 2 vs 0.  (The previous extreme alternating weights saturated
    // every unit to the same 0/127 value in both heads, so the heads could
    // not be distinguished.)
    std::fill(network.l1_weights.begin(), network.l1_weights.end(), std::int8_t{0});
    std::fill(network.l1_diff_weights.begin(), network.l1_diff_weights.end(), std::int8_t{0});
    std::fill(network.bottleneck_weights.begin(), network.bottleneck_weights.end(), std::int8_t{0});
    std::fill(network.bottleneck_bias.begin(), network.bottleneck_bias.end(), std::int32_t{0});
    for (std::size_t index = 0; index < network.l1_bias.size(); ++index) {
        network.l1_bias[index] =
            static_cast<std::int32_t>(static_cast<int>(index * 13U) - 50);
    }
    constexpr std::size_t kObservedUnit = 4;
    for (std::size_t bucket = 0; bucket < network.bottleneck_weights.size() / network.l1_bias.size();
         ++bucket) {
        network.bottleneck_weights[bucket * network.l1_bias.size() + kObservedUnit] = 1;
    }
    network.l1_shift = 6;
    network.l1_diff_shift = 9;
    network.output_shift = 0;

    constexpr std::size_t kInputUnits = 36864;
    constexpr std::size_t kHiddenUnits = 32;
    constexpr std::size_t kOutputBuckets = 8;
    constexpr std::size_t kL1Units = 8;
    constexpr std::size_t kPayloadSize = kInputUnits * kHiddenUnits * 2 +
        kHiddenUnits * 4 + kL1Units * kHiddenUnits + kL1Units * kHiddenUnits + kL1Units * 4 +
        kOutputBuckets * kL1Units + kOutputBuckets * 4;
    const std::size_t strings = koi::kKoiNnueQuantization.size() +
        koi::kKoiNnueHalfkaThreatV5FeatureSet.size();
    const auto encoded = koi::NnueLoader::serialize(network);
    require(encoded.has_value(), "split v6 NNUE network must serialize");
    require(encoded->size() == 76 + strings + kPayloadSize,
            "the split v6 container must keep the v5/v6 header and payload size");
    require((*encoded)[31] == network.l1_diff_shift,
            "the split v6 diff shift must occupy the formerly reserved header byte");

    const auto decoded = koi::NnueLoader::load(*encoded);
    require(decoded.has_value() && decoded->l1_diff_shift == network.l1_diff_shift &&
                decoded->l1_diff_weights == network.l1_diff_weights &&
                decoded->l1_bias == network.l1_bias,
            "the split v6 diff shift, weights and biases must survive a round trip");

    const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(network));
    koi::NnueNetwork legacy_network = *weights;
    legacy_network.l1_diff_shift = 0;
    koi::NnueWorker scalar_worker(weights);
    koi::NnueWorker avx2_worker(weights);
    const std::vector<koi::GameState> states{
        koi::GameState::startpos(),
        require_state("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4"),
        require_state("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R w KQkq - 0 1"),
        require_state("4k3/8/8/8/8/8/P7/4K3 w - - 0 1"),
    };
    bool differs_from_legacy = false;
    for (const koi::GameState& state : states) {
        const koi::EvaluationFeatures features =
            koi::EvaluationFeatureExtractor::extract(state);
        const koi::Color mover = features.position.side_to_move;
        const int expected = reference_v6_score(*weights, features, mover);
        const int scalar = scalar_worker.evaluate(features, mover,
                                                  koi::NnueInferencePath::scalar);
        const int avx2 = avx2_worker.evaluate(features, mover,
                                              koi::NnueInferencePath::avx2_compatible);
        require(scalar == expected && avx2 == expected &&
                    avx2_worker.accumulator().values == scalar_worker.accumulator().values &&
                    avx2_worker.accumulator().bottleneck_values ==
                        scalar_worker.accumulator().bottleneck_values,
                "split v6 scalar and AVX2 paths must match the independent reference: " +
                    std::to_string(scalar) + "/" + std::to_string(avx2) + " != " +
                    std::to_string(expected));
        differs_from_legacy |= reference_v6_score(legacy_network, features, mover) != expected;
    }
    require(differs_from_legacy,
            "the split and combined v6 heads must differ for these weights");

    // The L1 stage is recomputed from the cached hidden sums, so the split head
    // must agree between the incremental and full-recompute workers.
    walk_incremental_game("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 20,
                          0x5EED1234ULL, weights);
    walk_incremental_game("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", 12, 0x0BADF00DULL, weights);
}

void test_v6_diff_channel_is_applied() {
    // A network whose pair channel is zeroed must still score through the
    // antisymmetric channel alone.  Unit 0 accumulates +127 * sum(diff) and
    // unit 1 accumulates -127 * sum(diff), so the head returns +/-127 whenever
    // the own/opponent difference is nonzero in either direction.
    koi::NnueNetwork network = koi::test::synthetic_network_v6();
    std::fill(network.l1_weights.begin(), network.l1_weights.end(), std::int8_t{0});
    std::fill(network.l1_diff_weights.begin(), network.l1_diff_weights.end(), std::int8_t{0});
    std::fill(network.l1_bias.begin(), network.l1_bias.end(), std::int32_t{0});
    std::fill(network.bottleneck_weights.begin(), network.bottleneck_weights.end(), std::int8_t{0});
    std::fill(network.bottleneck_bias.begin(), network.bottleneck_bias.end(), std::int32_t{0});
    network.l1_shift = 0;
    network.output_shift = 0;
    constexpr std::size_t kHidden = 32;
    constexpr std::size_t kL1 = 8;
    for (std::size_t hidden = 0; hidden < kHidden; ++hidden) {
        network.l1_diff_weights[0 * kHidden + hidden] = 127;
        network.l1_diff_weights[1 * kHidden + hidden] = -127;
    }
    for (std::size_t bucket = 0; bucket < 8; ++bucket) {
        network.bottleneck_weights[bucket * kL1 + 0] = 1;
        network.bottleneck_weights[bucket * kL1 + 1] = 1;
    }

    const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(network));
    koi::NnueWorker worker(weights);
    const std::vector<koi::GameState> states{
        koi::GameState::startpos(),
        require_state("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4"),
        require_state("4k3/8/8/8/8/8/P7/4K3 w - - 0 1"),
    };
    int observed = 0;
    for (const koi::GameState& state : states) {
        const koi::EvaluationFeatures features =
            koi::EvaluationFeatureExtractor::extract(state);
        observed = worker.evaluate(features, features.position.side_to_move,
                                   koi::NnueInferencePath::scalar);
        if (observed != 0) {
            break;
        }
    }
    require(observed == 127,
            "the v6 diff channel alone must produce a nonzero clipped score: " +
                std::to_string(observed));
}

void test_v6_incremental_matches_full_recompute() {
    const auto weights =
        std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network_v6());
    walk_incremental_game("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 28,
                          0xA5A5A5A5ULL, weights);
    walk_incremental_game("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", 20,
                          0x123456789ULL, weights);
    walk_incremental_game("4k3/P6p/8/8/8/8/7P/4K3 w - - 0 1", 16, 0xDEADBEEFULL, weights);
    walk_incremental_game("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", 12, 0xC0FFEEULL, weights);
}

void test_v6_incremental_handles_king_bucket_crossing() {
    const auto weights =
        std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network_v6());
    koi::GameState state = koi::GameState::startpos();
    koi::NnueWorker incremental(weights);
    koi::NnueWorker reference(weights);
    verify_incremental_against_reference(incremental, reference, state);
    const std::uint64_t fallbacks = incremental.incremental_fallback_count();

    int ply = 0;
    for (const std::string_view move_text :
         {"d2d4", "e7e5", "e1d2", "e8e7", "d2d3", "e7d6"}) {
        const auto move = koi::Move::parse_uci(move_text);
        require(move.has_value(), "v6 king-bucket fixture move must parse");
        const auto metadata = state.describe_move(*move);
        require(metadata.has_value(), "v6 king-bucket fixture move must describe");
        const std::uint64_t parent_key = state.position_key();
        require(state.make_search_move(*metadata), "v6 king-bucket fixture move must be legal");
        incremental.on_make_move(state, *metadata, ply, parent_key);
        ++ply;
        verify_incremental_against_reference(incremental, reference, state);
    }

    for (int index = ply - 1; index >= 0; --index) {
        incremental.on_unmake_move(index + 1);
        state.unmake_move();
        verify_incremental_against_reference(incremental, reference, state);
    }

    require(incremental.incremental_fallback_count() == fallbacks,
            "a v6 king-bucket crossing must refresh in place without a full fallback");
}

void test_v6_incremental_recovers_from_skipped_hooks() {
    const auto weights =
        std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network_v6());
    koi::GameState state = koi::GameState::startpos();
    koi::NnueWorker incremental(weights);
    koi::NnueWorker reference(weights);
    verify_incremental_against_reference(incremental, reference, state);
    const std::uint64_t after_root = incremental.incremental_fallback_count();

    const auto move = koi::Move::parse_uci("e2e4");
    require(move.has_value(), "v6 recovery fixture move must parse");
    const auto metadata = state.describe_move(*move);
    require(metadata.has_value(), "v6 recovery fixture move must describe");
    require(state.make_search_move(*metadata), "v6 recovery fixture move must be legal");
    verify_incremental_against_reference(incremental, reference, state);
    require(incremental.incremental_fallback_count() == after_root + 1,
            "a skipped v6 make hook must fall back to a full recompute");

    state.unmake_move();
    verify_incremental_against_reference(incremental, reference, state);
    require(incremental.incremental_fallback_count() == after_root + 2,
            "a skipped v6 make hook must also fall back after unmaking");
}

void test_v6_incremental_scripted_special_moves() {
    const auto weights =
        std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network_v6());
    play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", {"e1g1"}, weights);
    play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", {"e1c1"}, weights);
    play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", {"e8g8"}, weights);
    play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", {"e8c8"}, weights);
    play_scripted_incremental("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
                              {"e5f6"}, weights);
    play_scripted_incremental("rnbqkbnr/pppp1ppp/8/8/3Pp3/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 3",
                              {"e4d3"}, weights);
    play_scripted_incremental("n3k3/1P6/8/8/8/8/8/4K3 w - - 0 1", {"b7a8q"}, weights);
}

void test_v6_incremental_wide_accumulation_deltas() {
    // Saturating biases plus alternating extreme feature rows push the
    // incremental deltas into int32 overflow, so the AVX2 delta path must fall
    // back to the scalar int64 clamp and still match a full recompute.  The v6
    // pair/difference head consumes the same hidden sums, so it must stay
    // consistent across the fallback as well.
    koi::NnueNetwork network = koi::test::synthetic_network_v6();
    const std::size_t hidden = network.manifest.layer_sizes[1];
    for (std::size_t index = 0; index < hidden; ++index) {
        network.hidden_bias[index] = std::numeric_limits<std::int32_t>::max() - 100;
    }
    for (std::size_t index = 0; index < network.feature_weights.size(); ++index) {
        network.feature_weights[index] =
            index % 2U == 0U ? static_cast<std::int16_t>(32767)
                             : static_cast<std::int16_t>(-32768);
    }
    const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(network));
    play_scripted_incremental("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                              {"e2e4", "e7e5", "g1f3", "b8c6", "f1b5"}, weights);
}

int reference_v4_dual_score(const koi::NnueNetwork& network,
                            const koi::EvaluationFeatures& features,
                            koi::Color perspective) {
    const std::size_t hidden = network.manifest.layer_sizes[1];
    const std::size_t pair_count = hidden / 2U;
    const auto activations_for = [&](koi::Color side) {
        const koi::NnueSparseFeaturesV4 sparse =
            koi::EvaluationFeatureExtractor::encode_sparse_v4(features, side);
        std::vector<int> activations(hidden, 0);
        for (std::size_t hidden_index = 0; hidden_index < hidden; ++hidden_index) {
            std::int64_t value = network.hidden_bias[hidden_index];
            for (std::size_t index = 0; index < sparse.count; ++index) {
                value += network.feature_weights[
                    static_cast<std::size_t>(sparse.indices[index]) * hidden + hidden_index];
            }
            value = std::clamp<std::int64_t>(value, std::numeric_limits<std::int32_t>::min(),
                                             std::numeric_limits<std::int32_t>::max());
            activations[hidden_index] = std::clamp<int>(static_cast<int>(value), 0,
                                                        koi::kKoiNnueClippedReluMaximum);
        }
        return activations;
    };
    const koi::Color mover = features.position.side_to_move;
    const std::vector<int> own = activations_for(mover);
    const std::vector<int> opp = activations_for(koi::opposite(mover));
    const std::size_t bucket = reference_v4_bucket(features);
    std::int64_t output = network.bottleneck_bias[bucket];
    for (std::size_t pair = 0; pair < pair_count; ++pair) {
        output += static_cast<std::int64_t>(
                      network.bottleneck_weights[bucket * hidden + pair]) *
            own[pair] * own[pair + pair_count];
        output += static_cast<std::int64_t>(
                      network.bottleneck_weights[bucket * hidden + pair_count + pair]) *
            opp[pair] * opp[pair + pair_count];
    }
    if (network.output_shift > 0) {
        output >>= network.output_shift;
    }
    const int score = static_cast<int>(std::clamp<std::int64_t>(
        output, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()));
    return perspective == mover ? score : -score;
}

void test_v4_dual_round_trip_and_incremental_parity() {
    koi::NnueNetwork network = koi::test::synthetic_network_v4();
    network.manifest.layer_sizes[3] = 2U;
    const std::size_t hidden = network.manifest.layer_sizes[1];
    const std::size_t output_buckets = network.manifest.layer_sizes[2];
    for (std::size_t index = 0; index < network.feature_weights.size(); ++index) {
        network.feature_weights[index] =
            static_cast<std::int16_t>(static_cast<int>(index * 37U % 2001U) - 1000);
    }
    for (std::size_t index = 0; index < network.hidden_bias.size(); ++index) {
        network.hidden_bias[index] =
            static_cast<std::int32_t>(static_cast<int>(index * 97U % 251U) - 125);
    }
    network.bottleneck_weights.resize(output_buckets * hidden);
    for (std::size_t index = 0; index < network.bottleneck_weights.size(); ++index) {
        network.bottleneck_weights[index] =
            static_cast<std::int8_t>(static_cast<int>(index * 29U % 255U) - 127);
    }
    for (std::size_t index = 0; index < network.bottleneck_bias.size(); ++index) {
        network.bottleneck_bias[index] =
            static_cast<std::int32_t>(static_cast<int>(index * 13U) - 50);
    }
    network.output_shift = 12;

    const auto encoded = koi::NnueLoader::serialize(network);
    require(encoded.has_value(), "v4-dual NNUE network must serialize");
    const auto decoded = koi::NnueLoader::load(*encoded);
    require(decoded.has_value(), "serialized v4-dual NNUE network must load");
    require(decoded->manifest.layer_sizes == koi::NnueLayerSizes{9216, 32, 8, 2} &&
                decoded->bottleneck_weights == network.bottleneck_weights,
            "v4-dual layer sizes and dual head weights must survive a round trip");

    const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(*decoded));
    koi::NnueWorker scalar_worker(weights);
    koi::NnueWorker avx2_worker(weights);
    const std::vector<koi::GameState> states{
        koi::GameState::startpos(),
        require_state("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4"),
        require_state("4k3/8/8/8/8/8/P7/4K3 w - - 0 1"),
    };
    for (const koi::GameState& state : states) {
        const koi::EvaluationFeatures features =
            koi::EvaluationFeatureExtractor::extract(state);
        const koi::Color mover = features.position.side_to_move;
        const int expected = reference_v4_dual_score(*weights, features, mover);
        const int scalar = scalar_worker.evaluate(features, mover,
                                                  koi::NnueInferencePath::scalar);
        const int avx2 = avx2_worker.evaluate(features, mover,
                                              koi::NnueInferencePath::avx2_compatible);
        require(scalar == expected && avx2 == expected &&
                    scalar_worker.evaluate(features, koi::opposite(mover),
                                           koi::NnueInferencePath::scalar) == -expected &&
                    avx2_worker.accumulator().values == scalar_worker.accumulator().values &&
                    avx2_worker.accumulator().bottleneck_values ==
                        scalar_worker.accumulator().bottleneck_values,
                "v4-dual scalar and SIMD paths must match the independent reference: " +
                    std::to_string(scalar) + "/" + std::to_string(avx2) + " != " +
                    std::to_string(expected));
    }

    walk_incremental_game("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 28,
                          0xA5A5A5A5ULL, weights);
    walk_incremental_game("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", 12, 0xC0FFEEULL, weights);
}

void test_nnue_auto_discovery_prefers_bundled_layout() {
    const std::filesystem::path base =
        std::filesystem::path(KOI_TEST_DATA_DIR) / "nnue-discovery";
    require(!koi::discover_nnue_network(base / "none").has_value(),
            "an empty directory must not auto-discover a network");
    require(koi::discover_nnue_network(base / "exact") == base / "exact" / "koi.nnue",
            "koi.nnue beside the executable must be discovered");
    require(koi::discover_nnue_network(base / "packaged") ==
                base / "packaged" / "nnue" / "koi.nnue",
            "the packaged nnue/koi.nnue layout must be discovered");
    require(koi::discover_nnue_network(base / "single") ==
                base / "single" / "only-network.nnue",
            "a single *.nnue file must be discovered");
    require(!koi::discover_nnue_network(base / "ambiguous").has_value(),
            "two candidate networks must stay ambiguous instead of guessing");
    require(koi::discover_nnue_network(base / "preference") ==
                base / "preference" / "koi.nnue",
            "the exact koi.nnue name must win over other networks");
    require(!koi::discover_nnue_network({}).has_value(),
            "an empty search directory must not discover anything");

    // Case-insensitive .NNUE extension matching (Windows NTFS / mixed-case files).
    const koi::test::TempDirectory temp_dir;
    const std::filesystem::path single_upper = temp_dir.path() / "upper-only";
    std::filesystem::create_directories(single_upper);
    const std::filesystem::path upper_file = single_upper / "CustomNet.NNUE";
    {
        std::ofstream out(upper_file, std::ios::binary);
        out << "stub";
    }
    require(koi::discover_nnue_network(single_upper) == upper_file,
            "a single uppercase .NNUE file must be discovered");

    const std::filesystem::path mixed_ambiguous = temp_dir.path() / "mixed-ambiguous";
    std::filesystem::create_directories(mixed_ambiguous);
    {
        std::ofstream a(mixed_ambiguous / "first.nnue", std::ios::binary);
        a << "a";
        std::ofstream b(mixed_ambiguous / "SECOND.NNUE", std::ios::binary);
        b << "b";
    }
    require(!koi::discover_nnue_network(mixed_ambiguous).has_value(),
            "mixed-case .nnue and .NNUE siblings must be treated as ambiguous");
}

koi::NnueNetwork make_v4_network_with_hidden(const std::uint32_t hidden_units,
                                             const std::uint32_t head_count,
                                             const std::int16_t weight_bound,
                                             const std::int32_t bias_bound) {
    koi::NnueNetwork network = koi::test::synthetic_network_v4();
    network.manifest.layer_sizes = {
        network.manifest.layer_sizes[0],
        hidden_units,
        network.manifest.layer_sizes[2],
        head_count,
    };
    const std::size_t input_count = network.manifest.layer_sizes[0];
    const std::size_t output_buckets = network.manifest.layer_sizes[2];
    const std::size_t pair_count = static_cast<std::size_t>(hidden_units) / 2U;
    const std::size_t effective_heads = head_count == 2U ? 2U : 1U;
    network.feature_weights.resize(input_count * hidden_units);
    network.hidden_bias.resize(hidden_units);
    network.bottleneck_weights.resize(output_buckets * pair_count * effective_heads);
    network.bottleneck_bias.assign(output_buckets, 17);
    network.output_shift = 10;

    for (std::size_t index = 0; index < network.feature_weights.size(); ++index) {
        const int span = 2 * static_cast<int>(weight_bound) + 1;
        const int centered = static_cast<int>((index * 37U) % static_cast<std::size_t>(span)) -
            static_cast<int>(weight_bound);
        network.feature_weights[index] = static_cast<std::int16_t>(centered);
    }
    for (std::size_t index = 0; index < network.hidden_bias.size(); ++index) {
        const std::int64_t span = 2LL * static_cast<std::int64_t>(bias_bound) + 1LL;
        const std::int64_t centered =
            static_cast<std::int64_t>((index * 97U) % static_cast<std::size_t>(span)) -
            static_cast<std::int64_t>(bias_bound);
        network.hidden_bias[index] = static_cast<std::int32_t>(centered);
    }
    for (std::size_t index = 0; index < network.bottleneck_weights.size(); ++index) {
        network.bottleneck_weights[index] =
            static_cast<std::int8_t>(static_cast<int>(index * 29U % 255U) - 127);
    }
    return network;
}

void test_v4_non_multiple_hidden_int16_safe_and_extreme_bias_finny_parity() {
    // 1. int16_safe == true with non-16-multiple even hidden size (34, pair_count 17),
    //    both single-head and dual-head layouts.
    for (const std::uint32_t heads : {0U, 2U}) {
        koi::NnueNetwork net = make_v4_network_with_hidden(34U, heads, 120, 400);
        const auto encoded = koi::NnueLoader::serialize(net);
        require(encoded.has_value(), "v4 hidden=34 int16-safe network must serialize");
        const auto decoded = koi::NnueLoader::load(*encoded);
        require(decoded.has_value() &&
                    decoded->manifest.layer_sizes ==
                        koi::NnueLayerSizes{net.manifest.layer_sizes[0], 34U,
                                            net.manifest.layer_sizes[2], heads},
                "v4 hidden=34 int16-safe network must round-trip cleanly");

        const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(*decoded));
        koi::NnueWorker scalar_worker(weights);
        koi::NnueWorker avx2_worker(weights);
        const std::vector<koi::GameState> states{
            koi::GameState::startpos(),
            require_state("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"),
            require_state("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3"),
        };
        for (const koi::GameState& state : states) {
            const koi::EvaluationFeatures features = koi::EvaluationFeatureExtractor::extract(state);
            const koi::Color mover = state.side_to_move();
            const int expected = heads == 2U
                ? reference_v4_dual_score(*weights, features, mover)
                : reference_v4_score(*weights,
                                     koi::EvaluationFeatureExtractor::encode_sparse_v4(features),
                                     reference_v4_bucket(features));
            const int scalar = scalar_worker.evaluate(features, mover, koi::NnueInferencePath::scalar);
            const int avx2 =
                avx2_worker.evaluate(features, mover, koi::NnueInferencePath::avx2_compatible);
            require(scalar == expected && avx2 == expected &&
                        avx2_worker.accumulator().values == scalar_worker.accumulator().values &&
                        avx2_worker.accumulator().bottleneck_values ==
                            scalar_worker.accumulator().bottleneck_values,
                    "hidden=34 int16-safe scalar and SIMD paths must match independent reference");
        }

        // Exercise king-bucket Finny hits/updates, castling, EP, promotion, and null moves.
        walk_incremental_game("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 24,
                              0x34A1192U, weights);
        walk_incremental_game("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", 16, 0x34F1BB0U, weights);
        play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
                                  {"e1g1", "e8c8", "f1e1", "c8b8"}, weights);
        play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", {"e1c1", "e8g8"},
                                  weights);
        play_scripted_incremental("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
                                  {"e5f6"}, weights);
        play_scripted_incremental("n3k3/1P6/8/8/8/8/8/4K3 w - - 0 1",
                                  {"b7a8q", "e8d7", "e1d2", "d7c7", "d2e1"}, weights);
    }

    // 2. Extreme hidden biases (INT32_MIN / INT32_MAX) and large int16 weights forcing
    //    int32 fallback (int16_safe == false) with hidden_units=34 and Finny bucket crossings.
    koi::NnueNetwork extreme = make_v4_network_with_hidden(34U, 0U, 32767, 100);
    for (std::size_t index = 0; index < extreme.hidden_bias.size(); ++index) {
        if (index % 3U == 0U) {
            extreme.hidden_bias[index] = std::numeric_limits<std::int32_t>::min();
        } else if (index % 3U == 1U) {
            extreme.hidden_bias[index] = std::numeric_limits<std::int32_t>::max() - 50;
        } else {
            extreme.hidden_bias[index] = 0;
        }
    }
    const auto encoded_extreme = koi::NnueLoader::serialize(extreme);
    require(encoded_extreme.has_value(), "v4 extreme-bias hidden=34 network must serialize");
    const auto decoded_extreme = koi::NnueLoader::load(*encoded_extreme);
    require(decoded_extreme.has_value(), "v4 extreme-bias hidden=34 network must load");
    const auto extreme_weights = std::make_shared<const koi::NnueNetwork>(std::move(*decoded_extreme));

    koi::NnueWorker ext_scalar(extreme_weights);
    koi::NnueWorker ext_avx2(extreme_weights);
    const koi::GameState castle_state = require_state("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
    const koi::EvaluationFeatures castle_features =
        koi::EvaluationFeatureExtractor::extract(castle_state);
    const int ext_expected = reference_v4_score(
        *extreme_weights, koi::EvaluationFeatureExtractor::encode_sparse_v4(castle_features),
        reference_v4_bucket(castle_features));
    const int ext_s = ext_scalar.evaluate(castle_features, koi::Color::white,
                                          koi::NnueInferencePath::scalar);
    const int ext_a = ext_avx2.evaluate(castle_features, koi::Color::white,
                                        koi::NnueInferencePath::avx2_compatible);
    require(ext_s == ext_expected && ext_a == ext_expected &&
                ext_avx2.accumulator().values == ext_scalar.accumulator().values,
            "extreme INT32_MIN/MAX hidden_bias with hidden=34 must clamp cleanly without overflow");

    play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
                              {"e1d2", "e8d7", "d2e1", "d7e8", "e1e2", "e8e7"},
                              extreme_weights);
    play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", {"e1g1", "e8c8"},
                              extreme_weights);
    walk_incremental_game("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 16,
                          0xE374E3EULL, extreme_weights);
}

void test_v4_same_sign_weights_with_out_of_range_bias_disables_int16() {
    const koi::GameState bare_kings = require_state("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    const koi::EvaluationFeatures features = koi::EvaluationFeatureExtractor::extract(bare_kings);
    for (const std::int16_t constant_weight : {std::int16_t{500}, std::int16_t{-500}}) {
        koi::NnueNetwork net = make_v4_network_with_hidden(32U, 0U, constant_weight, 10);
        std::fill(net.feature_weights.begin(), net.feature_weights.end(), constant_weight);
        // Same-sign weights + out-of-int16 bias: (bias + 34 * weight) appears
        // inside [-32768, 32767], yet initializing sums[h] in int16_t would wrap.
        const std::int32_t out_of_range_bias = constant_weight > 0 ? -40'000 : 40'000;
        std::fill(net.hidden_bias.begin(), net.hidden_bias.end(), out_of_range_bias);
        const auto encoded = koi::NnueLoader::serialize(net);
        require(encoded.has_value(), "same-sign extreme-bias v4 network must serialize");
        const auto decoded = koi::NnueLoader::load(*encoded);
        require(decoded.has_value(), "same-sign extreme-bias v4 network must load");
        const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(*decoded));

        const int expected = reference_v4_score(
            *weights, koi::EvaluationFeatureExtractor::encode_sparse_v4(features),
            reference_v4_bucket(features));
        koi::NnueWorker scalar_worker(weights);
        koi::NnueWorker avx2_worker(weights);
        const int scalar = scalar_worker.evaluate(features, koi::Color::white,
                                                  koi::NnueInferencePath::scalar);
        const int avx2 = avx2_worker.evaluate(features, koi::Color::white,
                                              koi::NnueInferencePath::avx2_compatible);
        require(scalar == expected && avx2 == expected,
                "same-sign weights with out-of-int16 bias must not take wrapping int16 accumulator");
    }
}

[[nodiscard]] int reference_v9_score(const koi::NnueNetwork& network,
                                     const koi::EvaluationFeatures& features,
                                     const koi::Color perspective) {
    const koi::Color mover = features.position.side_to_move;
    const koi::NnueSparseFeaturesV4 own =
        koi::EvaluationFeatureExtractor::encode_sparse_v9(features, mover);
    const koi::NnueSparseFeaturesV4 opp =
        koi::EvaluationFeatureExtractor::encode_sparse_v9(features, koi::opposite(mover));
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    std::vector<std::int32_t> own_sums(hidden_units, 0);
    std::vector<std::int32_t> opp_sums(hidden_units, 0);
    for (std::size_t h = 0; h < hidden_units; ++h) {
        std::int64_t os = network.hidden_bias[h];
        for (std::size_t idx = 0; idx < own.count; ++idx) {
            os += network.feature_weights[static_cast<std::size_t>(own.indices[idx]) * hidden_units + h];
        }
        std::int64_t ps = network.hidden_bias[h];
        for (std::size_t idx = 0; idx < opp.count; ++idx) {
            ps += network.feature_weights[static_cast<std::size_t>(opp.indices[idx]) * hidden_units + h];
        }
        own_sums[h] = static_cast<std::int32_t>(std::clamp<std::int64_t>(
            os, std::numeric_limits<std::int32_t>::min(), std::numeric_limits<std::int32_t>::max()));
        opp_sums[h] = static_cast<std::int32_t>(std::clamp<std::int64_t>(
            ps, std::numeric_limits<std::int32_t>::min(), std::numeric_limits<std::int32_t>::max()));
    }
    std::size_t piece_count = 0;
    for (const koi::Piece& pc : features.position.board) {
        if (!pc.empty()) {
            ++piece_count;
        }
    }
    const std::size_t missing = 32U - std::min<std::size_t>(32U, piece_count);
    const std::size_t bucket = std::min<std::size_t>(7U, missing / 4U);
    const std::int32_t qa = static_cast<std::int32_t>(network.qa);
    std::int64_t total = network.bottleneck_bias[bucket];
    const auto* const weights =
        network.bottleneck_weights.data() + bucket * (2U * hidden_units);
    for (std::size_t h = 0; h < hidden_units; ++h) {
        const std::int64_t a = std::clamp<std::int32_t>(own_sums[h], 0, qa);
        total += a * a * weights[h];
    }
    for (std::size_t h = 0; h < hidden_units; ++h) {
        const std::int64_t a = std::clamp<std::int32_t>(opp_sums[h], 0, qa);
        total += a * a * weights[h + hidden_units];
    }
    const std::int64_t denom =
        static_cast<std::int64_t>(network.qa) * network.qa * network.qb;
    const int mover_score = static_cast<int>(std::clamp<std::int64_t>(
        (total * static_cast<std::int64_t>(network.eval_scale)) / denom,
        std::numeric_limits<int>::min(), std::numeric_limits<int>::max()));
    return perspective == mover ? mover_score : -mover_score;
}

void test_v9_container_round_trip_and_validation() {
    const koi::NnueNetwork network = koi::test::synthetic_network_v9(64U);
    const auto encoded = koi::NnueLoader::serialize(network);
    require(encoded.has_value(), "synthetic v9 NNUE network must serialize");
    const auto repeated = koi::NnueLoader::serialize(network);
    require(repeated.has_value() && *encoded == *repeated,
            "v9 NNUE serialization must be byte deterministic");

    constexpr std::size_t kInputUnits = 7680;
    constexpr std::size_t kHiddenUnits = 64;
    constexpr std::size_t kOutputBuckets = 8;
    constexpr std::size_t kPayloadSize = kInputUnits * kHiddenUnits * 2 +
        kHiddenUnits * 4 + kOutputBuckets * (2U * kHiddenUnits) + kOutputBuckets * 4;
    const std::size_t strings = koi::kKoiNnueQuantization.size() +
        koi::kKoiNnueHalfkaHmV2FeatureSet.size();
    require(encoded->size() == 76 + strings + kPayloadSize,
            "v9 container size must match manifest, strings and payload formula");
    require((*encoded)[8] == 9 && (*encoded)[28] == 255 && (*encoded)[29] == 64 &&
                (*encoded)[30] == 0x90U && (*encoded)[31] == 0x01U,
            "v9 header must pack version=9, qa=255, qb=64, eval_scale=400");

    const auto decoded = koi::NnueLoader::load(*encoded);
    require(decoded.has_value(), "serialized v9 NNUE network must load");
    require(decoded->manifest.version == koi::kKoiNnueHalfkaHmV9FormatVersion &&
                decoded->manifest.layer_sizes == koi::NnueLayerSizes{7680, 64, 8, 1} &&
                decoded->manifest.feature_set == "halfka-hm-v2" &&
                decoded->qa == 255 && decoded->qb == 64 && decoded->eval_scale == 400 &&
                decoded->feature_weights.size() == kInputUnits * kHiddenUnits &&
                decoded->bottleneck_weights.size() == kOutputBuckets * 2U * kHiddenUnits &&
                decoded->bottleneck_bias.size() == kOutputBuckets &&
                decoded->output_weights.empty(),
            "v9 manifest, scale metadata and arrays must survive a round trip");

    for (const std::size_t bad_offset : {std::size_t{28}, std::size_t{29}}) {
        std::vector<std::uint8_t> bad = *encoded;
        bad[bad_offset] = 0;
        const auto res = koi::NnueLoader::load(bad);
        require(!res.has_value() && res.error().code == koi::NnueErrorCode::malformed_manifest,
                "v9 must reject zero qa/qb");
    }
    std::vector<std::uint8_t> bad_scale_zero = *encoded;
    bad_scale_zero[30] = 0;
    bad_scale_zero[31] = 0;
    require(!koi::NnueLoader::load(bad_scale_zero).has_value(),
            "v9 must reject eval_scale=0");
    std::vector<std::uint8_t> bad_scale_hi = *encoded;
    bad_scale_hi[30] = 0x01U;
    bad_scale_hi[31] = 0x10U;  // 4097
    require(!koi::NnueLoader::load(bad_scale_hi).has_value(),
            "v9 must reject eval_scale above limit");
    std::vector<std::uint8_t> future_container = *encoded;
    future_container[8] = 99U;
    const auto future_container_res = koi::NnueLoader::load(future_container);
    require(!future_container_res.has_value() &&
                future_container_res.error().code == koi::NnueErrorCode::unsupported_version,
            "future container version with high scale bytes must report unsupported_version");

    std::vector<std::uint8_t> bad_magic_container = *encoded;
    bad_magic_container[0] ^= 0xFFU;
    bad_magic_container[28] = 0U;
    const auto bad_magic_res = koi::NnueLoader::load(bad_magic_container);
    require(!bad_magic_res.has_value() &&
                bad_magic_res.error().code == koi::NnueErrorCode::bad_magic,
            "bad magic must be reported before version-specific scale validation");

    std::vector<std::uint8_t> corrupt_crc = *encoded;
    corrupt_crc.back() ^= 1U;
    const auto crc_res = koi::NnueLoader::load(corrupt_crc);
    require(!crc_res.has_value() && crc_res.error().code == koi::NnueErrorCode::checksum_mismatch,
            "v9 must reject checksum mismatch");

    koi::NnueNetwork bad_shift = network;
    bad_shift.output_shift = 1;
    require(!koi::NnueLoader::serialize(bad_shift).has_value(),
            "v9 serialization must reject nonzero shift fields");
    koi::NnueNetwork bad_fset = network;
    bad_fset.manifest.feature_set = "halfka-king-bucket-v1";
    require(!koi::NnueLoader::serialize(bad_fset).has_value(),
            "v9 must reject non-halfka-hm-v2 feature set");
}

void test_v9_horizontal_mirror_invariance_and_reference() {
    const auto weights = std::make_shared<const koi::NnueNetwork>(
        koi::test::synthetic_network_v9(64U));
    koi::NnueWorker worker(weights);
    // Pairs of (position, exact horizontal file mirror).
    const std::array<std::pair<std::string_view, std::string_view>, 4> mirror_pairs{{
        {"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b - - 0 1",
         "rnbkqbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBKQBNR b - - 0 1"},
        {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
         "1kr4r/pppq1pp1/2n1pn1p/1B1p1b2/1b1P1B2/2N1PN1P/PPPQ1PP1/1KR4R w - - 0 10"},
        {"6k1/5ppp/8/8/8/8/5PPP/2Q3K1 w - - 0 40",
         "1k6/ppp5/8/8/8/8/PPP5/1K3Q2 w - - 0 40"},
        {"3k4/8/8/3P4/8/8/8/4K3 w - - 0 1",
         "4k3/8/8/4P3/8/8/8/3K4 w - - 0 1"},
    }};
    for (const auto& [fen_a, fen_b] : mirror_pairs) {
        const koi::GameState sa = require_state(fen_a);
        const koi::GameState sb = require_state(fen_b);
        const koi::EvaluationFeatures fa = koi::EvaluationFeatureExtractor::extract(sa);
        const koi::EvaluationFeatures fb = koi::EvaluationFeatureExtractor::extract(sb);
        const koi::NnueSparseFeaturesV4 oa =
            koi::EvaluationFeatureExtractor::encode_sparse_v9(fa, fa.position.side_to_move);
        const koi::NnueSparseFeaturesV4 ob =
            koi::EvaluationFeatureExtractor::encode_sparse_v9(fb, fb.position.side_to_move);
        require(oa.count == ob.count &&
                    std::equal(oa.indices.begin(), oa.indices.begin() + oa.count, ob.indices.begin()),
                "v9 horizontal mirror must emit identical sparse feature indices");
        const int ref_a = reference_v9_score(*weights, fa, fa.position.side_to_move);
        const int eval_a = worker.evaluate(fa, fa.position.side_to_move, koi::NnueInferencePath::scalar);
        const int eval_b = worker.evaluate(fb, fb.position.side_to_move, koi::NnueInferencePath::scalar);
        require(eval_a == ref_a && eval_b == eval_a,
                "v9 scalar eval must match reference and be horizontally mirror-invariant");
        require(worker.evaluate(fa, koi::opposite(fa.position.side_to_move),
                                koi::NnueInferencePath::scalar) == -eval_a,
                "v9 perspective flip must negate mover score");
    }
}

void test_v9_inference_paths_agree() {
    for (const std::uint32_t hl : {34U, 384U}) {
        koi::NnueNetwork net = koi::test::synthetic_network_v9(hl);
        for (std::size_t idx = 0; idx < net.feature_weights.size(); ++idx) {
            net.feature_weights[idx] =
                static_cast<std::int16_t>(static_cast<int>((idx * 73U) % 1101U) - 550);
        }
        for (const std::int32_t bias_offset : {0, -50'000, 50'000}) {
            koi::NnueNetwork variant = net;
            for (std::int32_t& b : variant.hidden_bias) {
                b += bias_offset;
            }
            const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(variant));
            koi::NnueWorker w_scalar(weights);
            koi::NnueWorker w_auto(weights);
            koi::NnueWorker w_avx2(weights);
            const std::array<std::string_view, 3> fens{{
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
                "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            }};
            for (const std::string_view fen : fens) {
                const koi::GameState state = require_state(fen);
                const koi::EvaluationFeatures features = koi::EvaluationFeatureExtractor::extract(state);
                const int expected = reference_v9_score(*weights, features, state.side_to_move());
                const int s_stateless = w_scalar.evaluate(features, state.side_to_move(), koi::NnueInferencePath::scalar);
                const int a_stateless = w_auto.evaluate(features, state.side_to_move(), koi::NnueInferencePath::automatic);
                const int x_stateless = w_avx2.evaluate(features, state.side_to_move(), koi::NnueInferencePath::avx2_compatible);
                const int s_state = w_scalar.evaluate(state, state.side_to_move(), koi::NnueInferencePath::scalar);
                const int a_state = w_auto.evaluate(state, state.side_to_move(), koi::NnueInferencePath::automatic);
                const int a_score_only = w_auto.evaluate_score_only(state, state.side_to_move(), koi::NnueInferencePath::automatic);
                require(s_stateless == expected && a_stateless == expected &&
                            x_stateless == expected && s_state == expected &&
                            a_state == expected && a_score_only == expected &&
                            w_auto.accumulator().values == w_scalar.accumulator().values &&
                            w_avx2.accumulator().values == w_scalar.accumulator().values,
                        "v9 scalar/NEON/AVX2 paths must agree bit-identically");
            }
        }
    }
}

void test_v9_incremental_and_hm_finny_parity() {
    for (const std::int32_t bias_offset : {0, 45'000}) {
        koi::NnueNetwork net = koi::test::synthetic_network_v9(64U);
        for (std::int32_t& b : net.hidden_bias) {
            b += bias_offset;
        }
        const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(net));
        walk_incremental_game("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 28,
                              0x9A9A9A9AULL, weights);
        walk_incremental_game("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", 16, 0x9B9B9B9BULL, weights);
        // Horizontal-mirror crossing (e1 <-> d1) and king-bucket crossings (d1 -> d2 -> d3 -> e3).
        play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
                                  {"e1d1", "e8d8", "d1e1", "d8e8", "e1d2", "e8d7", "d2d3", "d7d6", "d3e3"},
                                  weights);
        play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", {"e1g1", "e8c8"}, weights);
        play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", {"e1c1", "e8g8"}, weights);
        play_scripted_incremental("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
                                  {"e5f6"}, weights);
        play_scripted_incremental("n3k3/1P6/8/8/8/8/8/4K3 w - - 0 1", {"b7a8q"}, weights);
    }
}

void test_evaluate_score_only_all_versions_and_v9_lazy_accumulator() {
    struct Variant {
        const char* label;
        koi::NnueNetwork net;
        bool is_v9;
    };

    koi::NnueNetwork v9_int32 = koi::test::synthetic_network_v9(64U);
    for (std::int32_t& bias : v9_int32.hidden_bias) {
        bias += 50'000;
    }
    koi::NnueNetwork v10_int32 = koi::test::synthetic_network_v10(64U, 16U);
    for (std::int32_t& bias : v10_int32.hidden_bias) {
        bias += 50'000;
    }
    koi::NnueNetwork v11_int32 = koi::test::synthetic_network_v11(64U, 16U, 16U);
    for (std::int32_t& bias : v11_int32.hidden_bias) {
        bias += 50'000;
    }
    koi::NnueNetwork v12_int32 = koi::test::synthetic_network_v12(64U, 16U, 16U);
    for (std::int32_t& bias : v12_int32.hidden_bias) {
        bias += 50'000;
    }
    koi::NnueNetwork v13_int32 = koi::test::synthetic_network_v13(64U, 16U, 16U);
    for (std::int32_t& bias : v13_int32.hidden_bias) {
        bias += 50'000;
    }

    std::vector<Variant> variants;
    variants.push_back({"v4 single", koi::test::synthetic_network_v4(), false});
    variants.push_back({"v4 dual h34", make_v4_network_with_hidden(34U, 2U, 120, 400), false});
    variants.push_back({"v5 threat", koi::test::synthetic_network_v5(), false});
    variants.push_back({"v6 diff", koi::test::synthetic_network_v6(), false});
    variants.push_back({"v9 int16", koi::test::synthetic_network_v9(64U), true});
    variants.push_back({"v9 int32", std::move(v9_int32), true});
    variants.push_back({"v10 int16", koi::test::synthetic_network_v10(64U, 16U), true});
    variants.push_back({"v10 int32", std::move(v10_int32), true});
    variants.push_back({"v11 int16", koi::test::synthetic_network_v11(64U, 16U, 16U), true});
    variants.push_back({"v11 int32", std::move(v11_int32), true});
    variants.push_back({"v12 int16", koi::test::synthetic_network_v12(64U, 16U, 16U), true});
    variants.push_back({"v12 int32", std::move(v12_int32), true});
    variants.push_back({"v13 int16", koi::test::synthetic_network_v13(64U, 16U, 16U), true});
    variants.push_back({"v13 int32", std::move(v13_int32), true});

    const std::array<koi::GameState, 2> states{{
        koi::GameState::startpos(),
        require_state("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1"),
    }};

    for (Variant& variant : variants) {
        const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(variant.net));
        // Fresh workers without prior evaluate(): v4/v5/v6 scalar/AVX2 paths
        // must still allocate accumulator scratch safely while v9 skips it.
        koi::NnueWorker score_scalar(weights);
        koi::NnueWorker score_auto(weights);
        koi::NnueWorker score_avx2(weights);
        koi::NnueWorker ref_worker(weights);

        for (const koi::GameState& state : states) {
            const koi::Color mover = state.side_to_move();
            const int expected = ref_worker.evaluate(state, mover, koi::NnueInferencePath::scalar);
            const int s_only = score_scalar.evaluate_score_only(
                state, mover, koi::NnueInferencePath::scalar);
            const int a_only = score_auto.evaluate_score_only(
                state, mover, koi::NnueInferencePath::automatic);
            const int x_only = score_avx2.evaluate_score_only(
                state, mover, koi::NnueInferencePath::avx2_compatible);
            require(s_only == expected && a_only == expected && x_only == expected,
                    "evaluate_score_only must match evaluate() across v4/v5/v6/v9 scalar and SIMD paths");
            if (variant.is_v9) {
                require(score_scalar.accumulator().values.empty() &&
                            score_scalar.accumulator().bottleneck_values.empty() &&
                            score_auto.accumulator().values.empty() &&
                            score_auto.accumulator().bottleneck_values.empty() &&
                            score_avx2.accumulator().values.empty() &&
                            score_avx2.accumulator().bottleneck_values.empty(),
                        "v9/v10 evaluate_score_only must keep worker accumulator buffers unallocated");
            }
        }
    }
}

[[nodiscard]] int reference_v10_score(const koi::NnueNetwork& network,
                                      const koi::EvaluationFeatures& features,
                                      const koi::Color perspective) {
    const koi::Color mover = features.position.side_to_move;
    const bool is_v14 = network.manifest.version == koi::kKoiNnueHalfkaHm32V14FormatVersion;
    const koi::NnueSparseFeaturesV4 own = is_v14 ?
        koi::EvaluationFeatureExtractor::encode_sparse_v14(features, mover) :
        koi::EvaluationFeatureExtractor::encode_sparse_v9(features, mover);
    const koi::NnueSparseFeaturesV4 opp = is_v14 ?
        koi::EvaluationFeatureExtractor::encode_sparse_v14(features, koi::opposite(mover)) :
        koi::EvaluationFeatureExtractor::encode_sparse_v9(features, koi::opposite(mover));
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    const bool is_v12 = network.manifest.version == koi::kKoiNnueHalfkaHmV12FormatVersion;
    const bool is_v13 = network.manifest.version == koi::kKoiNnueHalfkaHmV13FormatVersion;
    const bool has_l2 = network.manifest.version == koi::kKoiNnueHalfkaHmV11FormatVersion ||
        is_v12 || is_v13 || is_v14;
    const std::size_t head_in = is_v12 ? hidden_units : (2U * hidden_units);
    const std::size_t persp_out = head_in / 2U;
    const std::size_t l1_units = has_l2 ?
        (network.manifest.layer_sizes[3] & 0xFFFFU) : network.manifest.layer_sizes[3];
    const std::size_t l2_units = has_l2 ?
        ((network.manifest.layer_sizes[3] >> 16U) & 0xFFFFU) : 0U;
    std::vector<std::int32_t> own_sums(hidden_units, 0);
    std::vector<std::int32_t> opp_sums(hidden_units, 0);
    for (std::size_t h = 0; h < hidden_units; ++h) {
        std::int64_t os = network.hidden_bias[h];
        for (std::size_t idx = 0; idx < own.count; ++idx) {
            os += network.feature_weights[static_cast<std::size_t>(own.indices[idx]) * hidden_units + h];
        }
        std::int64_t ps = network.hidden_bias[h];
        for (std::size_t idx = 0; idx < opp.count; ++idx) {
            ps += network.feature_weights[static_cast<std::size_t>(opp.indices[idx]) * hidden_units + h];
        }
        own_sums[h] = static_cast<std::int32_t>(std::clamp<std::int64_t>(
            os, std::numeric_limits<std::int32_t>::min(), std::numeric_limits<std::int32_t>::max()));
        opp_sums[h] = static_cast<std::int32_t>(std::clamp<std::int64_t>(
            ps, std::numeric_limits<std::int32_t>::min(), std::numeric_limits<std::int32_t>::max()));
    }
    std::size_t piece_count = 0;
    for (const koi::Piece& pc : features.position.board) {
        if (!pc.empty()) {
            ++piece_count;
        }
    }
    const std::size_t missing = 32U - std::min<std::size_t>(32U, piece_count);
    const std::size_t bucket = std::min<std::size_t>(7U, missing / 4U);
    const std::int32_t qa = static_cast<std::int32_t>(network.qa);
    const auto* const skip_w = network.bottleneck_weights.data() + bucket * head_in;
    std::vector<std::int64_t> x_q(head_in, 0);
    std::int64_t skip_dot = 0;
    if (is_v12) {
        for (std::size_t h = 0; h < persp_out; ++h) {
            const std::int64_t a = std::clamp<std::int32_t>(own_sums[h], 0, qa);
            const std::int64_t b = std::clamp<std::int32_t>(own_sums[h + persp_out], 0, qa);
            const std::int64_t prod = a * b;
            skip_dot += prod * skip_w[h];
            x_q[h] = prod >> 9;
        }
        for (std::size_t h = 0; h < persp_out; ++h) {
            const std::int64_t a = std::clamp<std::int32_t>(opp_sums[h], 0, qa);
            const std::int64_t b = std::clamp<std::int32_t>(opp_sums[h + persp_out], 0, qa);
            const std::int64_t prod = a * b;
            skip_dot += prod * skip_w[h + persp_out];
            x_q[h + persp_out] = prod >> 9;
        }
    } else {
        for (std::size_t h = 0; h < hidden_units; ++h) {
            const std::int64_t a = std::clamp<std::int32_t>(own_sums[h], 0, qa);
            const std::int64_t a_sq = a * a;
            skip_dot += a_sq * skip_w[h];
            x_q[h] = a_sq >> 9;
        }
        for (std::size_t h = 0; h < hidden_units; ++h) {
            const std::int64_t a = std::clamp<std::int32_t>(opp_sums[h], 0, qa);
            const std::int64_t a_sq = a * a;
            skip_dot += a_sq * skip_w[h + hidden_units];
            x_q[h + hidden_units] = a_sq >> 9;
        }
    }
    const auto* const l1_w = network.l1_weights.data() + bucket * l1_units * head_in;
    const auto* const l1_b = network.l1_bias.data() + bucket * l1_units;
    const auto* const res_w = network.res_out_weights.data() + bucket * l1_units;
    const std::int64_t denom_l1 = static_cast<std::int64_t>(network.qa) * network.qb;
    std::vector<std::int64_t> c_vals(l1_units, 0);
    std::int64_t res_dot = 0;
    for (std::size_t u = 0; u < l1_units; ++u) {
        std::int64_t acc = l1_b[u];
        for (std::size_t k = 0; k < head_in; ++k) {
            acc += x_q[k] * static_cast<std::int64_t>(l1_w[u * head_in + k]);
        }
        if (acc > 0) {
            const std::int64_t c = std::min<std::int64_t>((acc * 512) / denom_l1, qa);
            c_vals[u] = c;
            res_dot += c * c * static_cast<std::int64_t>(res_w[u]);
        }
    }
    if (has_l2) {
        const std::size_t two_l1 = 2U * l1_units;
        std::vector<std::int64_t> l2_in(two_l1, 0);
        for (std::size_t u = 0; u < l1_units; ++u) {
            l2_in[u] = (c_vals[u] * c_vals[u]) >> 9;
            l2_in[l1_units + u] = (c_vals[u] * qa) >> 9;
        }
        const auto* const l2_w = network.l2_weights.data() + bucket * l2_units * two_l1;
        const auto* const l2_b = network.l2_bias.data() + bucket * l2_units;
        const auto* const res2_w = network.res2_out_weights.data() + bucket * l2_units;
        for (std::size_t v = 0; v < l2_units; ++v) {
            std::int64_t acc = l2_b[v];
            for (std::size_t k = 0; k < two_l1; ++k) {
                acc += l2_in[k] * static_cast<std::int64_t>(l2_w[v * two_l1 + k]);
            }
            if (acc > 0) {
                const std::int64_t c2 = std::min<std::int64_t>((acc * 512) / denom_l1, qa);
                res_dot += c2 * c2 * static_cast<std::int64_t>(res2_w[v]);
            }
        }
    }
    const std::int64_t total =
        static_cast<std::int64_t>(network.bottleneck_bias[bucket]) + skip_dot + res_dot;
    const std::int64_t denom =
        static_cast<std::int64_t>(network.qa) * network.qa * network.qb;
    const int nn_score = static_cast<int>(std::clamp<std::int64_t>(
        (total * static_cast<std::int64_t>(network.eval_scale)) / denom,
        std::numeric_limits<int>::min(), std::numeric_limits<int>::max()));
    int mover_score = nn_score;
    if (is_v13) {
        std::int64_t own_psqt = 0;
        for (std::size_t idx = 0; idx < own.count; ++idx) {
            own_psqt += network.psqt_weights[
                static_cast<std::size_t>(own.indices[idx]) * koi::kKoiNnueOutputBucketCount + bucket];
        }
        std::int64_t opp_psqt = 0;
        for (std::size_t idx = 0; idx < opp.count; ++idx) {
            opp_psqt += network.psqt_weights[
                static_cast<std::size_t>(opp.indices[idx]) * koi::kKoiNnueOutputBucketCount + bucket];
        }
        const std::int64_t psqt_cp =
            (own_psqt - opp_psqt) / (2 * static_cast<std::int64_t>(koi::kKoiNnuePsqtQuantScale));
        mover_score = static_cast<int>(std::clamp<std::int64_t>(
            static_cast<std::int64_t>(nn_score) + psqt_cp,
            std::numeric_limits<int>::min(), std::numeric_limits<int>::max()));
    }
    return perspective == mover ? mover_score : -mover_score;
}

void test_v10_container_round_trip_and_validation() {
    const koi::NnueNetwork network = koi::test::synthetic_network_v10(64U, 16U);
    const auto encoded = koi::NnueLoader::serialize(network);
    require(encoded.has_value(), "synthetic v10 NNUE network must serialize");
    const auto repeated = koi::NnueLoader::serialize(network);
    require(repeated.has_value() && *encoded == *repeated,
            "v10 NNUE serialization must be byte deterministic");

    constexpr std::size_t kInputUnits = 7680;
    constexpr std::size_t kHiddenUnits = 64;
    constexpr std::size_t kOutputBuckets = 8;
    constexpr std::size_t kL1Units = 16;
    constexpr std::size_t kPayloadSize =
        kInputUnits * kHiddenUnits * 2 +
        kHiddenUnits * 4 +
        kOutputBuckets * (2U * kHiddenUnits) +
        kOutputBuckets * 4 +
        kOutputBuckets * kL1Units * (2U * kHiddenUnits) +
        kOutputBuckets * kL1Units * 4 +
        kOutputBuckets * kL1Units * 2;
    const std::size_t strings = koi::kKoiNnueQuantization.size() +
        koi::kKoiNnueHalfkaHmV2FeatureSet.size();
    require(encoded->size() == 76 + strings + kPayloadSize,
            "v10 container size must match manifest, strings and payload formula");
    require((*encoded)[8] == 10 && (*encoded)[28] == 255 && (*encoded)[29] == 64 &&
                (*encoded)[30] == 0x90U && (*encoded)[31] == 0x01U,
            "v10 header must pack version=10, qa=255, qb=64, eval_scale=400");

    const auto decoded = koi::NnueLoader::load(*encoded);
    require(decoded.has_value(), "serialized v10 NNUE network must load");
    require(decoded->manifest.version == koi::kKoiNnueHalfkaHmV10FormatVersion &&
                decoded->manifest.layer_sizes == koi::NnueLayerSizes{7680, 64, 8, 16} &&
                decoded->manifest.feature_set == "halfka-hm-v2" &&
                decoded->qa == 255 && decoded->qb == 64 && decoded->eval_scale == 400 &&
                decoded->feature_weights == network.feature_weights &&
                decoded->hidden_bias == network.hidden_bias &&
                decoded->bottleneck_weights == network.bottleneck_weights &&
                decoded->bottleneck_bias == network.bottleneck_bias &&
                decoded->l1_weights == network.l1_weights &&
                decoded->l1_bias == network.l1_bias &&
                decoded->res_out_weights == network.res_out_weights &&
                decoded->output_weights.empty() && decoded->l1_diff_weights.empty(),
            "v10 manifest, scale metadata and residual arrays must survive a round trip");

    for (const std::uint32_t bad_l1 : {4U, 14U, 132U}) {
        koi::NnueNetwork bad = koi::test::synthetic_network_v10(64U, bad_l1);
        require(!koi::NnueLoader::serialize(bad).has_value(),
                "v10 must reject L1 width outside [8, 128] or not divisible by 4");
    }
    for (const std::size_t bad_offset : {std::size_t{28}, std::size_t{29}}) {
        std::vector<std::uint8_t> bad = *encoded;
        bad[bad_offset] = 0;
        const auto res = koi::NnueLoader::load(bad);
        require(!res.has_value() && res.error().code == koi::NnueErrorCode::malformed_manifest,
                "v10 must reject zero qa/qb");
    }
    std::vector<std::uint8_t> future_container = *encoded;
    future_container[8] = 99U;
    const auto future_container_res = koi::NnueLoader::load(future_container);
    require(!future_container_res.has_value() &&
                future_container_res.error().code == koi::NnueErrorCode::unsupported_version,
            "future container version with high scale bytes must report unsupported_version");

    std::vector<std::uint8_t> bad_magic_container = *encoded;
    bad_magic_container[0] ^= 0xFFU;
    bad_magic_container[28] = 0U;
    const auto bad_magic_res = koi::NnueLoader::load(bad_magic_container);
    require(!bad_magic_res.has_value() &&
                bad_magic_res.error().code == koi::NnueErrorCode::bad_magic,
            "bad magic must be reported before version-specific scale validation");

    std::vector<std::uint8_t> corrupt_crc = *encoded;
    corrupt_crc.back() ^= 1U;
    const auto crc_res = koi::NnueLoader::load(corrupt_crc);
    require(!crc_res.has_value() && crc_res.error().code == koi::NnueErrorCode::checksum_mismatch,
            "v10 must reject checksum mismatch");

    koi::NnueNetwork bad_shift = network;
    bad_shift.l1_shift = 1;
    require(!koi::NnueLoader::serialize(bad_shift).has_value(),
            "v10 serialization must reject nonzero shift fields");
    koi::NnueNetwork bad_fset = network;
    bad_fset.manifest.feature_set = "halfka-king-bucket-v1";
    require(!koi::NnueLoader::serialize(bad_fset).has_value(),
            "v10 must reject non-halfka-hm-v2 feature set");
    koi::NnueNetwork v9_with_res = koi::test::synthetic_network_v9(64U);
    v9_with_res.res_out_weights.push_back(1);
    require(!koi::NnueLoader::serialize(v9_with_res).has_value(),
            "v9 serialization must reject non-empty res_out_weights");
}

void test_v10_zero_residual_identity_and_mirror_invariance() {
    const koi::NnueNetwork net_v9 = koi::test::synthetic_network_v9(64U);
    koi::NnueNetwork net_v10_zero = koi::test::synthetic_network_v10(64U, 16U);
    std::fill(net_v10_zero.l1_weights.begin(), net_v10_zero.l1_weights.end(), std::int8_t{0});
    std::fill(net_v10_zero.l1_bias.begin(), net_v10_zero.l1_bias.end(), std::int32_t{0});
    std::fill(net_v10_zero.res_out_weights.begin(), net_v10_zero.res_out_weights.end(), std::int16_t{0});
    const auto w_v9 = std::make_shared<const koi::NnueNetwork>(net_v9);
    const auto w_v10z = std::make_shared<const koi::NnueNetwork>(net_v10_zero);
    const auto w_v10 = std::make_shared<const koi::NnueNetwork>(
        koi::test::synthetic_network_v10(64U, 16U));
    koi::NnueWorker wk_v9(w_v9);
    koi::NnueWorker wk_v10z(w_v10z);
    koi::NnueWorker wk_v10(w_v10);

    const std::array<std::pair<std::string_view, std::string_view>, 4> mirror_pairs{{
        {"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b - - 0 1",
         "rnbkqbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBKQBNR b - - 0 1"},
        {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
         "1kr4r/pppq1pp1/2n1pn1p/1B1p1b2/1b1P1B2/2N1PN1P/PPPQ1PP1/1KR4R w - - 0 10"},
        {"6k1/5ppp/8/8/8/8/5PPP/2Q3K1 w - - 0 40",
         "1k6/ppp5/8/8/8/8/PPP5/1K3Q2 w - - 0 40"},
        {"3k4/8/8/3P4/8/8/8/4K3 w - - 0 1",
         "4k3/8/8/4P3/8/8/8/3K4 w - - 0 1"},
    }};
    bool residual_changed_any = false;
    for (const auto& [fen_a, fen_b] : mirror_pairs) {
        const koi::GameState sa = require_state(fen_a);
        const koi::GameState sb = require_state(fen_b);
        const koi::EvaluationFeatures fa = koi::EvaluationFeatureExtractor::extract(sa);
        const koi::EvaluationFeatures fb = koi::EvaluationFeatureExtractor::extract(sb);
        const int v9_a = wk_v9.evaluate(fa, fa.position.side_to_move, koi::NnueInferencePath::automatic);
        const int v10z_a = wk_v10z.evaluate(fa, fa.position.side_to_move, koi::NnueInferencePath::automatic);
        require(v10z_a == v9_a,
                "v10 with zero residual head must evaluate bit-identically to v9");
        const int ref_a = reference_v10_score(*w_v10, fa, fa.position.side_to_move);
        const int eval_a = wk_v10.evaluate(fa, fa.position.side_to_move, koi::NnueInferencePath::scalar);
        const int eval_b = wk_v10.evaluate(fb, fb.position.side_to_move, koi::NnueInferencePath::scalar);
        require(eval_a == ref_a && eval_b == eval_a,
                "v10 scalar eval must match reference and be horizontally mirror-invariant");
        require(wk_v10.evaluate(fa, koi::opposite(fa.position.side_to_move),
                                koi::NnueInferencePath::scalar) == -eval_a,
                "v10 perspective flip must negate mover score");
        if (eval_a != v9_a) {
            residual_changed_any = true;
        }
    }
    require(residual_changed_any, "non-zero v10 residual head must affect score");
}

void test_v10_inference_paths_agree() {
    for (const std::uint32_t hl : {34U, 48U, 256U}) {
        koi::NnueNetwork net = koi::test::synthetic_network_v10(hl, 16U);
        for (std::size_t idx = 0; idx < net.feature_weights.size(); ++idx) {
            net.feature_weights[idx] =
                static_cast<std::int16_t>(static_cast<int>((idx * 73U) % 1101U) - 550);
        }
        // Stress worst-case signed int8=-128 weights paired with max x_q=127.
        for (std::size_t idx = 0; idx < net.l1_weights.size(); ++idx) {
            net.l1_weights[idx] = (idx % 7U == 0U) ? static_cast<std::int8_t>(-128) :
                ((idx % 7U == 1U) ? static_cast<std::int8_t>(127) : net.l1_weights[idx]);
        }
        for (const std::int32_t bias_offset : {0, -50'000, 50'000}) {
            koi::NnueNetwork variant = net;
            for (std::int32_t& b : variant.hidden_bias) {
                b += bias_offset;
            }
            const auto run_checks = [&](std::shared_ptr<const koi::NnueNetwork> weights) {
                koi::NnueWorker w_scalar(weights);
                koi::NnueWorker w_auto(weights);
                koi::NnueWorker w_avx2(weights);
                const std::array<std::string_view, 3> fens{{
                    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
                    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
                }};
                for (const std::string_view fen : fens) {
                    const koi::GameState state = require_state(fen);
                    const koi::EvaluationFeatures features =
                        koi::EvaluationFeatureExtractor::extract(state);
                    const int expected =
                        reference_v10_score(*weights, features, state.side_to_move());
                    const int s_stateless = w_scalar.evaluate(
                        features, state.side_to_move(), koi::NnueInferencePath::scalar);
                    const int a_stateless = w_auto.evaluate(
                        features, state.side_to_move(), koi::NnueInferencePath::automatic);
                    const int x_stateless = w_avx2.evaluate(
                        features, state.side_to_move(), koi::NnueInferencePath::avx2_compatible);
                    const int s_state = w_scalar.evaluate(
                        state, state.side_to_move(), koi::NnueInferencePath::scalar);
                    const int a_state = w_auto.evaluate(
                        state, state.side_to_move(), koi::NnueInferencePath::automatic);
                    const int a_score_only = w_auto.evaluate_score_only(
                        state, state.side_to_move(), koi::NnueInferencePath::automatic);
                    const int x_score_only = w_avx2.evaluate_score_only(
                        state, state.side_to_move(), koi::NnueInferencePath::avx2_compatible);
                    require(s_stateless == expected && a_stateless == expected &&
                                x_stateless == expected && s_state == expected &&
                                a_state == expected && a_score_only == expected &&
                                x_score_only == expected &&
                                w_auto.accumulator().values == w_scalar.accumulator().values &&
                                w_avx2.accumulator().values == w_scalar.accumulator().values,
                            "v10 scalar/NEON/AVX2 paths must agree bit-identically");
                }
            };
            run_checks(std::make_shared<const koi::NnueNetwork>(variant));
            if (hl == 256U && bias_offset == 0) {
                const auto encoded = koi::NnueLoader::serialize(variant);
                require(encoded.has_value(), "v10 H=256 fixture must serialize");
                const auto loaded = koi::NnueLoader::load(*encoded);
                require(loaded.has_value() && !loaded->l1_weights_transposed.empty(),
                        "loaded v10 H=256 fixture must populate transposed L1 cache");
                run_checks(std::make_shared<const koi::NnueNetwork>(*loaded));
            }
        }
    }
}

void test_v10_incremental_and_hm_finny_parity() {
    for (const std::int32_t bias_offset : {0, 45'000}) {
        koi::NnueNetwork net = koi::test::synthetic_network_v10(64U, 16U);
        for (std::int32_t& b : net.hidden_bias) {
            b += bias_offset;
        }
        const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(net));
        walk_incremental_game("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 28,
                              0xA1A1A1A1ULL, weights);
        walk_incremental_game("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", 16, 0xA2A2A2A2ULL, weights);
        play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
                                  {"e1d1", "e8d8", "d1e1", "d8e8", "e1d2", "e8d7", "d2d3", "d7d6", "d3e3"},
                                  weights);
        play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", {"e1g1", "e8c8"}, weights);
        play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", {"e1c1", "e8g8"}, weights);
        play_scripted_incremental("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
                                  {"e5f6"}, weights);
        play_scripted_incremental("n3k3/1P6/8/8/8/8/8/4K3 w - - 0 1", {"b7a8q"}, weights);
    }
}

void test_v11_container_round_trip_and_validation() {
    const koi::NnueNetwork network = koi::test::synthetic_network_v11(64U, 16U, 16U);
    const auto encoded = koi::NnueLoader::serialize(network);
    require(encoded.has_value(), "synthetic v11 NNUE network must serialize");
    const auto repeated = koi::NnueLoader::serialize(network);
    require(repeated.has_value() && *encoded == *repeated,
            "v11 NNUE serialization must be byte deterministic");

    constexpr std::size_t kInputUnits = 7680;
    constexpr std::size_t kHiddenUnits = 64;
    constexpr std::size_t kOutputBuckets = 8;
    constexpr std::size_t kL1Units = 16;
    constexpr std::size_t kL2Units = 16;
    constexpr std::size_t kPayloadSize =
        kInputUnits * kHiddenUnits * 2 +
        kHiddenUnits * 4 +
        kOutputBuckets * (2U * kHiddenUnits) +
        kOutputBuckets * 4 +
        kOutputBuckets * kL1Units * (2U * kHiddenUnits) +
        kOutputBuckets * kL1Units * 4 +
        kOutputBuckets * kL1Units * 2 +
        kOutputBuckets * kL2Units * (2U * kL1Units) +
        kOutputBuckets * kL2Units * 4 +
        kOutputBuckets * kL2Units * 2;
    const std::size_t strings = koi::kKoiNnueQuantization.size() +
        koi::kKoiNnueHalfkaHmV2FeatureSet.size();
    require(encoded->size() == 76 + strings + kPayloadSize,
            "v11 container size must match manifest, strings and payload formula");
    require((*encoded)[8] == 11 && (*encoded)[28] == 255 && (*encoded)[29] == 64 &&
                (*encoded)[30] == 0x90U && (*encoded)[31] == 0x01U,
            "v11 header must pack version=11, qa=255, qb=64, eval_scale=400");

    const auto decoded = koi::NnueLoader::load(*encoded);
    require(decoded.has_value(), "serialized v11 NNUE network must load");
    require(decoded->manifest.version == koi::kKoiNnueHalfkaHmV11FormatVersion &&
                decoded->manifest.layer_sizes ==
                    koi::NnueLayerSizes{7680, 64, 8, (16U << 16U) | 16U} &&
                decoded->manifest.feature_set == "halfka-hm-v2" &&
                decoded->qa == 255 && decoded->qb == 64 && decoded->eval_scale == 400 &&
                decoded->feature_weights == network.feature_weights &&
                decoded->hidden_bias == network.hidden_bias &&
                decoded->bottleneck_weights == network.bottleneck_weights &&
                decoded->bottleneck_bias == network.bottleneck_bias &&
                decoded->l1_weights == network.l1_weights &&
                decoded->l1_bias == network.l1_bias &&
                decoded->res_out_weights == network.res_out_weights &&
                decoded->l2_weights == network.l2_weights &&
                decoded->l2_bias == network.l2_bias &&
                decoded->res2_out_weights == network.res2_out_weights &&
                decoded->output_weights.empty() && decoded->l1_diff_weights.empty(),
            "v11 manifest, scale metadata and dual L2 residual arrays must survive a round trip");

    for (const std::uint32_t bad_w : {0U, 4U, 14U, 132U}) {
        require(!koi::NnueLoader::serialize(koi::test::synthetic_network_v11(64U, bad_w, 16U))
                     .has_value(),
                "v11 must reject L1 width outside [8, 128] or not divisible by 4");
        require(!koi::NnueLoader::serialize(koi::test::synthetic_network_v11(64U, 16U, bad_w))
                     .has_value(),
                "v11 must reject L2 width outside [8, 128] or not divisible by 4");
    }
    std::vector<std::uint8_t> corrupt_crc = *encoded;
    corrupt_crc.back() ^= 1U;
    const auto crc_res = koi::NnueLoader::load(corrupt_crc);
    require(!crc_res.has_value() && crc_res.error().code == koi::NnueErrorCode::checksum_mismatch,
            "v11 must reject checksum mismatch");

    // Negative container corruption matrix for v11: truncated payload, flipped
    // SHA-256 digest byte, wrong feature-set string, and invalid packed L1/L2 word.
    {
        std::vector<std::uint8_t> truncated = *encoded;
        truncated.pop_back();
        const auto res = koi::NnueLoader::load(truncated);
        require(!res.has_value() && res.error().code == koi::NnueErrorCode::invalid_file_size,
                "v11 must reject truncated payload");
    }
    {
        // Header layout: magic(8) + version(4) + layers(16) + scales(4) +
        // strlens(4) + payload_size(8) = 44 bytes; sha256(32) sits at [44..75].
        std::vector<std::uint8_t> bad_sha = *encoded;
        bad_sha[44] ^= 0xFFU;
        const auto res = koi::NnueLoader::load(bad_sha);
        require(!res.has_value() && res.error().code == koi::NnueErrorCode::checksum_mismatch,
                "v11 must reject flipped SHA-256 digest byte");
    }
    {
        std::vector<std::uint8_t> bad_fs_bytes = *encoded;
        const std::string needle = "halfka-hm-v2";
        const auto it = std::search(bad_fs_bytes.begin(), bad_fs_bytes.end(),
                                    needle.begin(), needle.end());
        require(it != bad_fs_bytes.end(), "v11 container must contain halfka-hm-v2 feature string");
        *it = 'X';
        const auto res = koi::NnueLoader::load(bad_fs_bytes);
        require(!res.has_value() &&
                    res.error().code == koi::NnueErrorCode::unsupported_feature_set,
                "v11 must reject corrupted feature-set string");
    }
    {
        // layer_sizes[3] lives at header bytes [24..27] (little-endian (L2<<16)|L1).
        std::vector<std::uint8_t> bad_l1l2 = *encoded;
        bad_l1l2[24] = 3U; // L1=3 (below minimum 8 and not divisible by 4)
        const auto res = koi::NnueLoader::load(bad_l1l2);
        require(!res.has_value() && res.error().code == koi::NnueErrorCode::invalid_dimensions,
                "v11 must reject invalid packed L1/L2 header word");
    }

    koi::NnueNetwork v10_with_l2 = koi::test::synthetic_network_v10(64U, 16U);
    v10_with_l2.l2_weights.push_back(1);
    require(!koi::NnueLoader::serialize(v10_with_l2).has_value(),
            "v10 serialization must reject non-empty l2_weights");
}

void test_v11_zero_residual_identity_and_mirror_invariance() {
    const koi::NnueNetwork net_v10 = koi::test::synthetic_network_v10(64U, 16U);
    koi::NnueNetwork net_v11_zero_l2 = koi::test::synthetic_network_v11(64U, 16U, 16U);
    std::fill(net_v11_zero_l2.l2_weights.begin(), net_v11_zero_l2.l2_weights.end(), std::int8_t{0});
    std::fill(net_v11_zero_l2.l2_bias.begin(), net_v11_zero_l2.l2_bias.end(), std::int32_t{0});
    std::fill(net_v11_zero_l2.res2_out_weights.begin(), net_v11_zero_l2.res2_out_weights.end(), std::int16_t{0});
    const auto w_v10 = std::make_shared<const koi::NnueNetwork>(net_v10);
    const auto w_v11z = std::make_shared<const koi::NnueNetwork>(net_v11_zero_l2);
    const auto w_v11 = std::make_shared<const koi::NnueNetwork>(
        koi::test::synthetic_network_v11(64U, 16U, 16U));
    koi::NnueWorker wk_v10(w_v10);
    koi::NnueWorker wk_v11z(w_v11z);
    koi::NnueWorker wk_v11(w_v11);

    const std::array<std::pair<std::string_view, std::string_view>, 4> mirror_pairs{{
        {"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b - - 0 1",
         "rnbkqbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBKQBNR b - - 0 1"},
        {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
         "1kr4r/pppq1pp1/2n1pn1p/1B1p1b2/1b1P1B2/2N1PN1P/PPPQ1PP1/1KR4R w - - 0 10"},
        {"6k1/5ppp/8/8/8/8/5PPP/2Q3K1 w - - 0 40",
         "1k6/ppp5/8/8/8/8/PPP5/1K3Q2 w - - 0 40"},
        {"3k4/8/8/3P4/8/8/8/4K3 w - - 0 1",
         "4k3/8/8/4P3/8/8/8/3K4 w - - 0 1"},
    }};
    bool l2_changed_any = false;
    for (const auto& [fen_a, fen_b] : mirror_pairs) {
        const koi::GameState sa = require_state(fen_a);
        const koi::GameState sb = require_state(fen_b);
        const koi::EvaluationFeatures fa = koi::EvaluationFeatureExtractor::extract(sa);
        const koi::EvaluationFeatures fb = koi::EvaluationFeatureExtractor::extract(sb);
        const int v10_a = wk_v10.evaluate(fa, fa.position.side_to_move, koi::NnueInferencePath::automatic);
        const int v11z_a = wk_v11z.evaluate(fa, fa.position.side_to_move, koi::NnueInferencePath::automatic);
        require(v11z_a == v10_a,
                "v11 with zero L2 head must evaluate bit-identically to v10");
        const int ref_a = reference_v10_score(*w_v11, fa, fa.position.side_to_move);
        const int eval_a = wk_v11.evaluate(fa, fa.position.side_to_move, koi::NnueInferencePath::scalar);
        const int eval_b = wk_v11.evaluate(fb, fb.position.side_to_move, koi::NnueInferencePath::scalar);
        require(eval_a == ref_a && eval_b == eval_a,
                "v11 scalar eval must match reference and be horizontally mirror-invariant");
        require(wk_v11.evaluate(fa, koi::opposite(fa.position.side_to_move),
                                koi::NnueInferencePath::scalar) == -eval_a,
                "v11 perspective flip must negate mover score");
        if (eval_a != v10_a) {
            l2_changed_any = true;
        }
    }
    require(l2_changed_any, "non-zero v11 dual L2 residual head must affect score");
}

struct ResidualHeadShape {
    std::uint32_t hl;
    std::uint32_t l1;
    std::uint32_t l2;
    bool verify_transposed_and_extreme;
};

void verify_residual_inference_paths(
    const char* const label,
    const std::initializer_list<ResidualHeadShape> shapes,
    koi::NnueNetwork (*make_network)(std::uint32_t, std::uint32_t, std::uint32_t)) {
    for (const ResidualHeadShape s : shapes) {
        koi::NnueNetwork net = make_network(s.hl, s.l1, s.l2);
        for (std::size_t idx = 0; idx < net.feature_weights.size(); ++idx) {
            net.feature_weights[idx] =
                static_cast<std::int16_t>(static_cast<int>((idx * 73U) % 1101U) - 550);
        }
        for (std::size_t idx = 0; idx < net.l1_weights.size(); ++idx) {
            net.l1_weights[idx] = (idx % 7U == 0U) ? static_cast<std::int8_t>(-128) :
                ((idx % 7U == 1U) ? static_cast<std::int8_t>(127) : net.l1_weights[idx]);
        }
        for (std::size_t idx = 0; idx < net.l2_weights.size(); ++idx) {
            net.l2_weights[idx] = (idx % 5U == 0U) ? static_cast<std::int8_t>(-128) :
                ((idx % 5U == 1U) ? static_cast<std::int8_t>(127) : net.l2_weights[idx]);
        }
        for (const std::int32_t bias_offset : {0, -50'000, 50'000}) {
            koi::NnueNetwork variant = net;
            for (std::int32_t& b : variant.hidden_bias) {
                b += bias_offset;
            }
            const auto run_checks = [&](std::shared_ptr<const koi::NnueNetwork> weights) {
                koi::NnueWorker w_scalar(weights);
                koi::NnueWorker w_auto(weights);
                koi::NnueWorker w_avx2(weights);
                const std::array<std::string_view, 3> fens{{
                    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
                    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
                }};
                for (const std::string_view fen : fens) {
                    const koi::GameState state = require_state(fen);
                    const koi::EvaluationFeatures features =
                        koi::EvaluationFeatureExtractor::extract(state);
                    const int expected =
                        reference_v10_score(*weights, features, state.side_to_move());
                    const int s_stateless = w_scalar.evaluate(
                        features, state.side_to_move(), koi::NnueInferencePath::scalar);
                    const int a_stateless = w_auto.evaluate(
                        features, state.side_to_move(), koi::NnueInferencePath::automatic);
                    const int x_stateless = w_avx2.evaluate(
                        features, state.side_to_move(), koi::NnueInferencePath::avx2_compatible);
                    const int s_state = w_scalar.evaluate(
                        state, state.side_to_move(), koi::NnueInferencePath::scalar);
                    const int a_state = w_auto.evaluate(
                        state, state.side_to_move(), koi::NnueInferencePath::automatic);
                    const int a_score_only = w_auto.evaluate_score_only(
                        state, state.side_to_move(), koi::NnueInferencePath::automatic);
                    const int x_score_only = w_avx2.evaluate_score_only(
                        state, state.side_to_move(), koi::NnueInferencePath::avx2_compatible);
                    require(s_stateless == expected && a_stateless == expected &&
                                x_stateless == expected && s_state == expected &&
                                a_state == expected && a_score_only == expected &&
                                x_score_only == expected &&
                                w_auto.accumulator().values == w_scalar.accumulator().values &&
                                w_avx2.accumulator().values == w_scalar.accumulator().values,
                            std::string(label) + " scalar/NEON/AVX2 paths must agree bit-identically");
                }
            };
            run_checks(std::make_shared<const koi::NnueNetwork>(variant));
            if (s.verify_transposed_and_extreme && bias_offset == 0) {
                const auto encoded = koi::NnueLoader::serialize(variant);
                require(encoded.has_value(), std::string(label) + " fixture must serialize");
                const auto loaded = koi::NnueLoader::load(*encoded);
                require(loaded.has_value() && !loaded->l1_weights_transposed.empty() &&
                            !loaded->l2_weights_transposed.empty(),
                        std::string(label) +
                            " loaded fixture must populate transposed L1 and L2 caches");
                run_checks(std::make_shared<const koi::NnueNetwork>(*loaded));

                // Adversarial bias/weight corners exercising exact branchless SIMD
                // clamping at INT32_MIN/INT32_MAX, +-64M, and exact /255 threshold 8128/8129/8130.
                koi::NnueNetwork extreme = *loaded;
                const std::array<std::int32_t, 16> extreme_biases{{
                    std::numeric_limits<std::int32_t>::min(),
                    std::numeric_limits<std::int32_t>::max(),
                    -64'000'001,
                    64'000'001,
                    -10'000'000,
                    10'000'000,
                    -1,
                    0,
                    1,
                    254,
                    255,
                    8128,
                    8129,
                    8130,
                    -8129,
                    16384,
                }};
                for (std::size_t idx = 0; idx < extreme.l1_bias.size(); ++idx) {
                    extreme.l1_bias[idx] = extreme_biases[idx % extreme_biases.size()];
                }
                for (std::size_t idx = 0; idx < extreme.l2_bias.size(); ++idx) {
                    extreme.l2_bias[idx] = extreme_biases[(idx + 5U) % extreme_biases.size()];
                }
                for (std::size_t idx = 0; idx < extreme.res_out_weights.size(); ++idx) {
                    extreme.res_out_weights[idx] = (idx % 2U == 0U)
                        ? std::numeric_limits<std::int16_t>::max()
                        : std::numeric_limits<std::int16_t>::min();
                }
                for (std::size_t idx = 0; idx < extreme.res2_out_weights.size(); ++idx) {
                    extreme.res2_out_weights[idx] = (idx % 2U == 0U)
                        ? std::numeric_limits<std::int16_t>::min()
                        : std::numeric_limits<std::int16_t>::max();
                }
                run_checks(std::make_shared<const koi::NnueNetwork>(std::move(extreme)));
            }
        }
    }
}

void test_v11_inference_paths_agree() {
    verify_residual_inference_paths(
        "v11",
        {
            ResidualHeadShape{34U, 12U, 12U, false},
            ResidualHeadShape{48U, 16U, 16U, false},
            ResidualHeadShape{256U, 16U, 16U, true},
            ResidualHeadShape{256U, 16U, 24U, true},
            ResidualHeadShape{256U, 16U, 32U, true},
            ResidualHeadShape{256U, 24U, 24U, true},
            ResidualHeadShape{256U, 32U, 16U, true},
            ResidualHeadShape{256U, 32U, 32U, true},
            ResidualHeadShape{384U, 16U, 16U, true},
            ResidualHeadShape{512U, 16U, 16U, true},
        },
        &koi::test::synthetic_network_v11);
}

void test_v11_incremental_and_hm_finny_parity() {
    for (const std::int32_t bias_offset : {0, 45'000}) {
        koi::NnueNetwork net = koi::test::synthetic_network_v11(64U, 16U, 16U);
        for (std::int32_t& b : net.hidden_bias) {
            b += bias_offset;
        }
        const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(net));
        walk_incremental_game("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 28,
                              0xB1B1B1B1ULL, weights);
        walk_incremental_game("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", 16, 0xB2B2B2B2ULL, weights);
        play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
                                  {"e1d1", "e8d8", "d1e1", "d8e8", "e1d2", "e8d7", "d2d3", "d7d6", "d3e3"},
                                  weights);
        play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", {"e1g1", "e8c8"}, weights);
        play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", {"e1c1", "e8g8"}, weights);
        play_scripted_incremental("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
                                  {"e5f6"}, weights);
        play_scripted_incremental("n3k3/1P6/8/8/8/8/8/4K3 w - - 0 1", {"b7a8q"}, weights);
    }
}

void test_v11_wide_hidden_finny_and_fused_delta_tile_parity() {
    // Exercise 128-wide Finny/sparse-accum tiles, 32/16/8-wide and scalar
    // tails (H=178 = 128+32+16+2), and the specialized H=256 fused-delta path.
    for (const std::uint32_t hidden_units : {178U, 256U}) {
        for (const std::int32_t bias_offset : {0, 45'000}) {
            koi::NnueNetwork net = koi::test::synthetic_network_v11(hidden_units, 16U, 16U);
            for (std::int32_t& b : net.hidden_bias) {
                b += bias_offset;
            }
            const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(net));
            walk_incremental_game("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 24,
                                  0xC1C1C1C1ULL ^ hidden_units, weights);
            walk_incremental_game("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                                  20, 0xC2C2C2C2ULL ^ hidden_units, weights);
            play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
                                      {"e1g1", "e8c8", "g1f2", "c8b8", "f2e3", "b8b7",
                                       "e3e4", "b7c6", "e4f5", "c6c5", "f5e5", "c5b5",
                                       "e5f4", "b5c6"},
                                      weights);
            play_scripted_incremental("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
                                      {"e5f6"}, weights);
            play_scripted_incremental("n3k3/1P6/8/8/8/8/8/4K3 w - - 0 1", {"b7a8q"}, weights);
        }
    }
}

void test_v12_container_round_trip_and_validation() {
    const koi::NnueNetwork network = koi::test::synthetic_network_v12(64U, 16U, 16U);
    const auto encoded = koi::NnueLoader::serialize(network);
    require(encoded.has_value(), "synthetic v12 NNUE network must serialize");
    const auto repeated = koi::NnueLoader::serialize(network);
    require(repeated.has_value() && *encoded == *repeated,
            "v12 NNUE serialization must be byte deterministic");

    constexpr std::size_t kInputUnits = 7680;
    constexpr std::size_t kHiddenUnits = 64;
    constexpr std::size_t kHeadInputs = kHiddenUnits;
    constexpr std::size_t kOutputBuckets = 8;
    constexpr std::size_t kL1Units = 16;
    constexpr std::size_t kL2Units = 16;
    constexpr std::size_t kPayloadSize =
        kInputUnits * kHiddenUnits * 2 +
        kHiddenUnits * 4 +
        kOutputBuckets * kHeadInputs +
        kOutputBuckets * 4 +
        kOutputBuckets * kL1Units * kHeadInputs +
        kOutputBuckets * kL1Units * 4 +
        kOutputBuckets * kL1Units * 2 +
        kOutputBuckets * kL2Units * (2U * kL1Units) +
        kOutputBuckets * kL2Units * 4 +
        kOutputBuckets * kL2Units * 2;
    const std::size_t strings = koi::kKoiNnueQuantization.size() +
        koi::kKoiNnueHalfkaHmV2FeatureSet.size();
    require(encoded->size() == 76 + strings + kPayloadSize,
            "v12 container size must match manifest, strings and pairwise payload formula");
    require((*encoded)[8] == 12 && (*encoded)[28] == 255 && (*encoded)[29] == 64 &&
                (*encoded)[30] == 0x90U && (*encoded)[31] == 0x01U,
            "v12 header must pack version=12, qa=255, qb=64, eval_scale=400");

    const auto decoded = koi::NnueLoader::load(*encoded);
    require(decoded.has_value(), "serialized v12 NNUE network must load");
    require(decoded->manifest.version == koi::kKoiNnueHalfkaHmV12FormatVersion &&
                decoded->manifest.layer_sizes ==
                    koi::NnueLayerSizes{7680, 64, 8, (16U << 16U) | 16U} &&
                decoded->manifest.feature_set == "halfka-hm-v2" &&
                decoded->qa == 255 && decoded->qb == 64 && decoded->eval_scale == 400 &&
                decoded->feature_weights == network.feature_weights &&
                decoded->hidden_bias == network.hidden_bias &&
                decoded->bottleneck_weights == network.bottleneck_weights &&
                decoded->bottleneck_bias == network.bottleneck_bias &&
                decoded->l1_weights == network.l1_weights &&
                decoded->l1_bias == network.l1_bias &&
                decoded->res_out_weights == network.res_out_weights &&
                decoded->l2_weights == network.l2_weights &&
                decoded->l2_bias == network.l2_bias &&
                decoded->res2_out_weights == network.res2_out_weights &&
                decoded->output_weights.empty() && decoded->l1_diff_weights.empty(),
            "v12 manifest, scale metadata and pairwise dual-L2 arrays must survive a round trip");

    for (const std::uint32_t bad_w : {0U, 4U, 14U, 132U}) {
        require(!koi::NnueLoader::serialize(koi::test::synthetic_network_v12(64U, bad_w, 16U))
                     .has_value(),
                "v12 must reject L1 width outside [8, 128] or not divisible by 4");
        require(!koi::NnueLoader::serialize(koi::test::synthetic_network_v12(64U, 16U, bad_w))
                     .has_value(),
                "v12 must reject L2 width outside [8, 128] or not divisible by 4");
    }
    require(!koi::NnueLoader::serialize(koi::test::synthetic_network_v12(63U, 16U, 16U))
                 .has_value(),
            "v12 must reject odd hidden width");
    std::vector<std::uint8_t> corrupt_crc = *encoded;
    corrupt_crc.back() ^= 1U;
    const auto crc_res = koi::NnueLoader::load(corrupt_crc);
    require(!crc_res.has_value() && crc_res.error().code == koi::NnueErrorCode::checksum_mismatch,
            "v12 must reject checksum mismatch");
}

void test_v12_pairwise_identity_and_mirror_invariance() {
    // A v12 network with H=128 whose second FT half mirrors its first FT half
    // computes a_i * a_i == SCReLU(a_i), so it must evaluate bit-identically to
    // the corresponding v11 H=64 network with the same head weights.
    const koi::NnueNetwork net_v11 = koi::test::synthetic_network_v11(64U, 16U, 16U);
    koi::NnueNetwork net_v12_dup = net_v11;
    net_v12_dup.manifest.version = koi::kKoiNnueHalfkaHmV12FormatVersion;
    net_v12_dup.manifest.layer_sizes[1] = 128U;
    net_v12_dup.feature_weights.resize(7680U * 128U);
    for (std::size_t inp = 0; inp < 7680U; ++inp) {
        const std::int16_t* const src = net_v11.feature_weights.data() + inp * 64U;
        std::int16_t* const dst = net_v12_dup.feature_weights.data() + inp * 128U;
        std::copy_n(src, 64U, dst);
        std::copy_n(src, 64U, dst + 64U);
    }
    net_v12_dup.hidden_bias.resize(128U);
    std::copy_n(net_v11.hidden_bias.data(), 64U, net_v12_dup.hidden_bias.data());
    std::copy_n(net_v11.hidden_bias.data(), 64U, net_v12_dup.hidden_bias.data() + 64U);

    const auto w_v11 = std::make_shared<const koi::NnueNetwork>(net_v11);
    const auto w_v12_dup = std::make_shared<const koi::NnueNetwork>(std::move(net_v12_dup));
    const auto w_v12 = std::make_shared<const koi::NnueNetwork>(
        koi::test::synthetic_network_v12(64U, 16U, 16U));
    koi::NnueWorker wk_v11(w_v11);
    koi::NnueWorker wk_v12_dup(w_v12_dup);
    koi::NnueWorker wk_v12(w_v12);

    const std::array<std::pair<std::string_view, std::string_view>, 4> mirror_pairs{{
        {"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b - - 0 1",
         "rnbkqbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBKQBNR b - - 0 1"},
        {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
         "1kr4r/pppq1pp1/2n1pn1p/1B1p1b2/1b1P1B2/2N1PN1P/PPPQ1PP1/1KR4R w - - 0 10"},
        {"6k1/5ppp/8/8/8/8/5PPP/2Q3K1 w - - 0 40",
         "1k6/ppp5/8/8/8/8/PPP5/1K3Q2 w - - 0 40"},
        {"3k4/8/8/3P4/8/8/8/4K3 w - - 0 1",
         "4k3/8/8/4P3/8/8/8/3K4 w - - 0 1"},
    }};
    for (const auto& [fen_a, fen_b] : mirror_pairs) {
        const koi::GameState sa = require_state(fen_a);
        const koi::GameState sb = require_state(fen_b);
        const koi::EvaluationFeatures fa = koi::EvaluationFeatureExtractor::extract(sa);
        const koi::EvaluationFeatures fb = koi::EvaluationFeatureExtractor::extract(sb);
        const int v11_a = wk_v11.evaluate(fa, fa.position.side_to_move, koi::NnueInferencePath::automatic);
        const int v12d_a = wk_v12_dup.evaluate(fa, fa.position.side_to_move, koi::NnueInferencePath::automatic);
        require(v12d_a == v11_a,
                "v12 with duplicated FT halves must evaluate bit-identically to v11");
        const int ref_a = reference_v10_score(*w_v12, fa, fa.position.side_to_move);
        const int eval_a = wk_v12.evaluate(fa, fa.position.side_to_move, koi::NnueInferencePath::scalar);
        const int eval_b = wk_v12.evaluate(fb, fb.position.side_to_move, koi::NnueInferencePath::scalar);
        require(eval_a == ref_a && eval_b == eval_a,
                "v12 scalar eval must match reference and be horizontally mirror-invariant");
        require(wk_v12.evaluate(fa, koi::opposite(fa.position.side_to_move),
                                koi::NnueInferencePath::scalar) == -eval_a,
                "v12 perspective flip must negate mover score");
    }
}

void test_v12_inference_paths_agree() {
    verify_residual_inference_paths(
        "v12",
        {
            ResidualHeadShape{34U, 12U, 12U, false},
            ResidualHeadShape{48U, 16U, 16U, false},
            ResidualHeadShape{512U, 16U, 16U, true},
            ResidualHeadShape{768U, 16U, 16U, true},
            ResidualHeadShape{1024U, 16U, 16U, true},
        },
        &koi::test::synthetic_network_v12);
}

void test_v12_incremental_and_hm_finny_parity() {
    for (const std::int32_t bias_offset : {0, 45'000}) {
        koi::NnueNetwork net = koi::test::synthetic_network_v12(64U, 16U, 16U);
        for (std::int32_t& b : net.hidden_bias) {
            b += bias_offset;
        }
        const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(net));
        walk_incremental_game("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 28,
                              0xC1C1C1C1ULL, weights);
        walk_incremental_game("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", 16, 0xC2C2C2C2ULL, weights);
        play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
                                  {"e1d1", "e8d8", "d1e1", "d8e8", "e1d2", "e8d7", "d2d3", "d7d6", "d3e3"},
                                  weights);
        play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", {"e1g1", "e8c8"}, weights);
        play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", {"e1c1", "e8g8"}, weights);
        play_scripted_incremental("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
                                  {"e5f6"}, weights);
        play_scripted_incremental("n3k3/1P6/8/8/8/8/8/4K3 w - - 0 1", {"b7a8q"}, weights);
    }
}

void test_v13_container_round_trip_and_validation() {
    const koi::NnueNetwork network = koi::test::synthetic_network_v13(64U, 16U, 16U);
    const auto encoded = koi::NnueLoader::serialize(network);
    require(encoded.has_value(), "synthetic v13 NNUE network must serialize");
    constexpr std::size_t kHeadInputs = 128U;
    constexpr std::size_t kPayloadSize =
        7680U * 64U * 2U + 64U * 4U + 8U * kHeadInputs + 8U * 4U +
        8U * 16U * kHeadInputs + 8U * 16U * 4U + 8U * 16U * 2U +
        8U * 16U * 32U + 8U * 16U * 4U + 8U * 16U * 2U +
        7680U * 8U * 2U;
    const std::size_t strings = koi::kKoiNnueQuantization.size() +
        koi::kKoiNnueHalfkaHmV2FeatureSet.size();
    require(encoded->size() == 76 + strings + kPayloadSize,
            "v13 container size must match manifest, strings and PSQT + dual-L2 payload formula");
    require((*encoded)[8] == 13 && (*encoded)[28] == 255 && (*encoded)[29] == 64 &&
                (*encoded)[30] == 0x90U && (*encoded)[31] == 0x01U,
            "v13 header must pack version=13, qa=255, qb=64, eval_scale=400");

    const auto decoded = koi::NnueLoader::load(*encoded);
    require(decoded.has_value(), "serialized v13 NNUE network must load");
    require(decoded->manifest.version == koi::kKoiNnueHalfkaHmV13FormatVersion &&
                decoded->manifest.layer_sizes ==
                    koi::NnueLayerSizes{7680, 64, 8, (16U << 16U) | 16U} &&
                decoded->manifest.feature_set == "halfka-hm-v2" &&
                decoded->qa == 255 && decoded->qb == 64 && decoded->eval_scale == 400 &&
                decoded->feature_weights == network.feature_weights &&
                decoded->hidden_bias == network.hidden_bias &&
                decoded->bottleneck_weights == network.bottleneck_weights &&
                decoded->bottleneck_bias == network.bottleneck_bias &&
                decoded->l1_weights == network.l1_weights &&
                decoded->l1_bias == network.l1_bias &&
                decoded->res_out_weights == network.res_out_weights &&
                decoded->l2_weights == network.l2_weights &&
                decoded->l2_bias == network.l2_bias &&
                decoded->res2_out_weights == network.res2_out_weights &&
                decoded->psqt_weights == network.psqt_weights &&
                decoded->output_weights.empty() && decoded->l1_diff_weights.empty(),
            "v13 manifest, scale metadata, dual-L2 and PSQT arrays must survive a round trip");

    koi::NnueNetwork bad_psqt = network;
    bad_psqt.psqt_weights.pop_back();
    require(!koi::NnueLoader::serialize(bad_psqt).has_value(),
            "v13 must reject truncated psqt_weights array");
    std::vector<std::uint8_t> corrupt_crc = *encoded;
    corrupt_crc.back() ^= 1U;
    const auto crc_res = koi::NnueLoader::load(corrupt_crc);
    require(!crc_res.has_value() && crc_res.error().code == koi::NnueErrorCode::checksum_mismatch,
            "v13 must reject checksum mismatch in PSQT payload");
}

void test_v13_zero_psqt_identity_and_mirror_invariance() {
    const koi::NnueNetwork net_v11 = koi::test::synthetic_network_v11(64U, 16U, 16U);
    koi::NnueNetwork net_v13_zero = net_v11;
    net_v13_zero.manifest.version = koi::kKoiNnueHalfkaHmV13FormatVersion;
    net_v13_zero.psqt_weights.assign(7680U * 8U, 0);

    const auto w_v11 = std::make_shared<const koi::NnueNetwork>(net_v11);
    const auto w_v13_zero = std::make_shared<const koi::NnueNetwork>(std::move(net_v13_zero));
    const auto w_v13 = std::make_shared<const koi::NnueNetwork>(
        koi::test::synthetic_network_v13(64U, 16U, 16U));
    koi::NnueWorker wk_v11(w_v11);
    koi::NnueWorker wk_v13_zero(w_v13_zero);
    koi::NnueWorker wk_v13(w_v13);

    const std::array<std::pair<std::string_view, std::string_view>, 4> mirror_pairs{{
        {"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b - - 0 1",
         "rnbkqbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBKQBNR b - - 0 1"},
        {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
         "1kr4r/pppq1pp1/2n1pn1p/1B1p1b2/1b1P1B2/2N1PN1P/PPPQ1PP1/1KR4R w - - 0 10"},
        {"6k1/5ppp/8/8/8/8/5PPP/2Q3K1 w - - 0 40",
         "1k6/ppp5/8/8/8/8/PPP5/1K3Q2 w - - 0 40"},
        {"3k4/8/8/3P4/8/8/8/4K3 w - - 0 1",
         "4k3/8/8/4P3/8/8/8/3K4 w - - 0 1"},
    }};
    for (const auto& [fen_a, fen_b] : mirror_pairs) {
        const koi::GameState sa = require_state(fen_a);
        const koi::GameState sb = require_state(fen_b);
        const koi::EvaluationFeatures fa = koi::EvaluationFeatureExtractor::extract(sa);
        const koi::EvaluationFeatures fb = koi::EvaluationFeatureExtractor::extract(sb);
        const int v11_a = wk_v11.evaluate(fa, fa.position.side_to_move, koi::NnueInferencePath::automatic);
        const int v13z_a = wk_v13_zero.evaluate(fa, fa.position.side_to_move, koi::NnueInferencePath::automatic);
        const int v13z_state = wk_v13_zero.evaluate(sa, sa.side_to_move(), koi::NnueInferencePath::automatic);
        require(v13z_a == v11_a && v13z_state == v11_a,
                "v13 with zero PSQT weights must evaluate bit-identically to v11");
        const int ref_a = reference_v10_score(*w_v13, fa, fa.position.side_to_move);
        const int eval_a = wk_v13.evaluate(fa, fa.position.side_to_move, koi::NnueInferencePath::scalar);
        const int eval_b = wk_v13.evaluate(fb, fb.position.side_to_move, koi::NnueInferencePath::scalar);
        require(eval_a == ref_a && eval_b == eval_a,
                "v13 scalar eval must match reference and be horizontally mirror-invariant");
        require(wk_v13.evaluate(fa, koi::opposite(fa.position.side_to_move),
                                koi::NnueInferencePath::scalar) == -eval_a,
                "v13 perspective flip must negate mover score");
    }
}

void test_v13_inference_paths_agree() {
    struct Shape {
        std::uint32_t hl;
        std::uint32_t l1;
        std::uint32_t l2;
    };
    for (const Shape s : {Shape{48U, 16U, 16U}, Shape{256U, 16U, 16U}}) {
        koi::NnueNetwork net = koi::test::synthetic_network_v13(s.hl, s.l1, s.l2);
        for (const std::int32_t bias_offset : {0, -50'000, 50'000}) {
            koi::NnueNetwork variant = net;
            for (std::int32_t& b : variant.hidden_bias) {
                b += bias_offset;
            }
            const auto encoded = koi::NnueLoader::serialize(variant);
            require(encoded.has_value(), "v13 variant fixture must serialize");
            const auto loaded = koi::NnueLoader::load(*encoded);
            require(loaded.has_value() && !loaded->l1_weights_transposed.empty() &&
                        !loaded->l2_weights_transposed.empty(),
                    "loaded v13 fixture must populate transposed L1 and L2 caches");
            const auto weights = std::make_shared<const koi::NnueNetwork>(*loaded);
            koi::NnueWorker w_scalar(weights);
            koi::NnueWorker w_auto(weights);
            koi::NnueWorker w_avx2(weights);
            const std::array<std::string_view, 3> fens{{
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
                "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            }};
            for (const std::string_view fen : fens) {
                const koi::GameState state = require_state(fen);
                const koi::EvaluationFeatures features =
                    koi::EvaluationFeatureExtractor::extract(state);
                const int expected =
                    reference_v10_score(*weights, features, state.side_to_move());
                const int s_stateless = w_scalar.evaluate(
                    features, state.side_to_move(), koi::NnueInferencePath::scalar);
                const int a_stateless = w_auto.evaluate(
                    features, state.side_to_move(), koi::NnueInferencePath::automatic);
                const int x_stateless = w_avx2.evaluate(
                    features, state.side_to_move(), koi::NnueInferencePath::avx2_compatible);
                const int s_state = w_scalar.evaluate(
                    state, state.side_to_move(), koi::NnueInferencePath::scalar);
                const int a_state = w_auto.evaluate(
                    state, state.side_to_move(), koi::NnueInferencePath::automatic);
                const int a_score_only = w_auto.evaluate_score_only(
                    state, state.side_to_move(), koi::NnueInferencePath::automatic);
                const int x_score_only = w_avx2.evaluate_score_only(
                    state, state.side_to_move(), koi::NnueInferencePath::avx2_compatible);
                require(s_stateless == expected && a_stateless == expected &&
                            x_stateless == expected && s_state == expected &&
                            a_state == expected && a_score_only == expected &&
                            x_score_only == expected &&
                            w_auto.accumulator().values == w_scalar.accumulator().values &&
                            w_avx2.accumulator().values == w_scalar.accumulator().values,
                        "v13 scalar/NEON/AVX2 paths must agree bit-identically");
            }
        }
    }
}

void test_v13_incremental_and_hm_finny_parity() {
    for (const std::int32_t bias_offset : {0, 45'000}) {
        koi::NnueNetwork net = koi::test::synthetic_network_v13(64U, 16U, 16U);
        for (std::int32_t& b : net.hidden_bias) {
            b += bias_offset;
        }
        const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(net));
        walk_incremental_game("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 28,
                              0xD1D1D1D1ULL, weights);
        walk_incremental_game("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", 16, 0xD2D2D2D2ULL, weights);
        play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
                                  {"e1d1", "e8d8", "d1e1", "d8e8", "e1d2", "e8d7", "d2d3", "d7d6", "d3e3"},
                                  weights);
        play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", {"e1g1", "e8c8"}, weights);
        play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", {"e1c1", "e8g8"}, weights);
        play_scripted_incremental("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
                                  {"e5f6"}, weights);
        play_scripted_incremental("n3k3/1P6/8/8/8/8/8/4K3 w - - 0 1", {"b7a8q"}, weights);

        // Explicitly exercise lazy null-move skip + subsequent real-move materialization.
        koi::GameState state = require_state(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
        koi::NnueWorker inc(weights);
        koi::NnueWorker fresh(weights);
        require(inc.evaluate(state, state.side_to_move()) ==
                    fresh.evaluate(koi::EvaluationFeatureExtractor::extract(state),
                                   state.side_to_move()),
                "v13 root scratch evaluation must match fresh");
        const std::uint64_t k0 = state.position_key();
        require(state.make_null_move(), "v13 test null move must succeed");
        inc.on_make_null_move(state, 0, k0);
        const std::uint64_t k1 = state.position_key();
        const std::vector<koi::MoveMetadata> moves1 = state.legal_moves_with_metadata();
        require(!moves1.empty(), "test position after null move must have legal moves");
        require(state.make_search_move(moves1[0]), "v13 test move after null move must succeed");
        inc.on_make_move(state, moves1[0], 1, k1);
        require(inc.evaluate_score_only(state, state.side_to_move()) ==
                    fresh.evaluate(koi::EvaluationFeatureExtractor::extract(state),
                                   state.side_to_move()),
                "v13 null-move + real-move lazy PSQT materialization must match fresh");
        inc.on_unmake_move(2);
        state.unmake_move();
        require(inc.evaluate_score_only(state, state.side_to_move()) ==
                    fresh.evaluate(koi::EvaluationFeatureExtractor::extract(state),
                                   state.side_to_move()),
                "v13 null-move slot evaluation after unmake must match fresh");
        inc.on_unmake_null_move(1);
        require(state.unmake_null_move(), "v13 test null move must unmake");
    }
}

void test_v14_container_round_trip_and_validation() {
    const koi::NnueNetwork network = koi::test::synthetic_network_v14(64U, 16U, 16U);
    const auto encoded = koi::NnueLoader::serialize(network);
    require(encoded.has_value(), "v14 HM32 NNUE network must serialize");
    require((*encoded)[8] == 14U && (*encoded)[28] == 255U && (*encoded)[29] == 64U &&
                (*encoded)[30] == 0x90U && (*encoded)[31] == 0x01U,
            "v14 header must pack version=14, qa=255, qb=64, eval_scale=400");

    const auto decoded = koi::NnueLoader::load(*encoded);
    require(decoded.has_value(), "serialized v14 HM32 NNUE network must load");
    require(decoded->manifest.version == koi::kKoiNnueHalfkaHm32V14FormatVersion &&
                decoded->manifest.layer_sizes ==
                    koi::NnueLayerSizes{24576, 64, 8, (16U << 16U) | 16U} &&
                decoded->manifest.feature_set == "halfka-hm32-v1" &&
                decoded->qa == 255 && decoded->qb == 64 && decoded->eval_scale == 400 &&
                decoded->feature_weights == network.feature_weights &&
                decoded->hidden_bias == network.hidden_bias &&
                decoded->bottleneck_weights == network.bottleneck_weights &&
                decoded->bottleneck_bias == network.bottleneck_bias &&
                decoded->l1_weights == network.l1_weights &&
                decoded->l1_bias == network.l1_bias &&
                decoded->res_out_weights == network.res_out_weights &&
                decoded->l2_weights == network.l2_weights &&
                decoded->l2_bias == network.l2_bias &&
                decoded->res2_out_weights == network.res2_out_weights &&
                decoded->psqt_weights.empty() &&
                decoded->output_weights.empty() && decoded->l1_diff_weights.empty(),
            "v14 manifest, scale metadata, and dual-L2 arrays must survive a round trip");

    koi::NnueNetwork bad_fs = network;
    bad_fs.manifest.feature_set = "halfka-hm-v2";
    require(!koi::NnueLoader::serialize(bad_fs).has_value(),
            "v14 must reject halfka-hm-v2 feature set");
    koi::NnueNetwork bad_inputs = network;
    bad_inputs.manifest.layer_sizes[0] = 7680U;
    require(!koi::NnueLoader::serialize(bad_inputs).has_value(),
            "v14 must reject 7680 input width");
    std::vector<std::uint8_t> corrupt_crc = *encoded;
    corrupt_crc.back() ^= 1U;
    const auto crc_res = koi::NnueLoader::load(corrupt_crc);
    require(!crc_res.has_value() && crc_res.error().code == koi::NnueErrorCode::checksum_mismatch,
            "v14 must reject checksum mismatch");

    // Negative container corruption matrix for v14: truncated payload, flipped
    // SHA-256 digest byte, wrong feature-set string, and invalid packed L1/L2 word.
    {
        std::vector<std::uint8_t> truncated = *encoded;
        truncated.pop_back();
        const auto res = koi::NnueLoader::load(truncated);
        require(!res.has_value() && res.error().code == koi::NnueErrorCode::invalid_file_size,
                "v14 must reject truncated payload");
    }
    {
        std::vector<std::uint8_t> bad_sha = *encoded;
        bad_sha[44] ^= 0x80U;
        const auto res = koi::NnueLoader::load(bad_sha);
        require(!res.has_value() && res.error().code == koi::NnueErrorCode::checksum_mismatch,
                "v14 must reject flipped SHA-256 digest byte");
    }
    {
        std::vector<std::uint8_t> bad_fs_bytes = *encoded;
        const std::string needle = "halfka-hm32-v1";
        const auto it = std::search(bad_fs_bytes.begin(), bad_fs_bytes.end(),
                                    needle.begin(), needle.end());
        require(it != bad_fs_bytes.end(), "v14 container must contain halfka-hm32-v1 feature string");
        *it = 'Z';
        const auto res = koi::NnueLoader::load(bad_fs_bytes);
        require(!res.has_value() &&
                    res.error().code == koi::NnueErrorCode::unsupported_feature_set,
                "v14 must reject corrupted feature-set string");
    }
    {
        std::vector<std::uint8_t> bad_l1l2 = *encoded;
        bad_l1l2[26] = 200U; // L2=200 (above maximum 128)
        const auto res = koi::NnueLoader::load(bad_l1l2);
        require(!res.has_value() && res.error().code == koi::NnueErrorCode::invalid_dimensions,
                "v14 must reject invalid packed L1/L2 header word");
    }
}

void test_v14_hm10_warmstart_identity_and_mirror_invariance() {
    // Replicating v11's 10 king buckets into v14's 32 king buckets must produce
    // bit-identical evaluations across every king square and rank.
    constexpr std::array<std::size_t, 32> kHm32ToHm10{
        0, 1, 2, 3,
        4, 4, 5, 5,
        6, 6, 7, 7,
        6, 6, 7, 7,
        8, 8, 8, 8,
        8, 8, 8, 8,
        9, 9, 9, 9,
        9, 9, 9, 9,
    };
    const koi::NnueNetwork net_v11 = koi::test::synthetic_network_v11(64U, 16U, 16U);
    koi::NnueNetwork net_v14_from_v11 = net_v11;
    net_v14_from_v11.manifest.version = koi::kKoiNnueHalfkaHm32V14FormatVersion;
    net_v14_from_v11.manifest.feature_set = std::string(koi::kKoiNnueHalfkaHm32V1FeatureSet);
    net_v14_from_v11.manifest.layer_sizes[0] = koi::kKoiNnueHalfkaHm32V1FeatureCount;
    net_v14_from_v11.feature_weights.resize(24576U * 64U);
    for (std::size_t b32 = 0; b32 < 32U; ++b32) {
        const std::size_t b10 = kHm32ToHm10[b32];
        std::copy_n(net_v11.feature_weights.data() + b10 * 768U * 64U,
                    768U * 64U,
                    net_v14_from_v11.feature_weights.data() + b32 * 768U * 64U);
    }

    const auto w_v11 = std::make_shared<const koi::NnueNetwork>(net_v11);
    const auto w_v14_ws = std::make_shared<const koi::NnueNetwork>(std::move(net_v14_from_v11));
    const auto w_v14 = std::make_shared<const koi::NnueNetwork>(
        koi::test::synthetic_network_v14(64U, 16U, 16U));
    koi::NnueWorker wk_v11(w_v11);
    koi::NnueWorker wk_v14_ws(w_v14_ws);
    koi::NnueWorker wk_v14(w_v14);

    const std::array<std::pair<std::string_view, std::string_view>, 5> mirror_pairs{{
        {"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b - - 0 1",
         "rnbkqbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBKQBNR b - - 0 1"},
        {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
         "1kr4r/pppq1pp1/2n1pn1p/1B1p1b2/1b1P1B2/2N1PN1P/PPPQ1PP1/1KR4R w - - 0 10"},
        {"6k1/5ppp/8/8/8/8/5PPP/2Q3K1 w - - 0 40",
         "1k6/ppp5/8/8/8/8/PPP5/1K3Q2 w - - 0 40"},
        {"8/1k6/8/3P4/4K3/8/8/8 w - - 0 1",
         "8/6k1/8/4P3/3K4/8/8/8 w - - 0 1"},
        {"8/8/2k5/8/8/5K2/8/8 b - - 0 1",
         "8/8/5k2/8/8/2K5/8/8 b - - 0 1"},
    }};
    for (const auto& [fen_a, fen_b] : mirror_pairs) {
        const koi::GameState sa = require_state(fen_a);
        const koi::GameState sb = require_state(fen_b);
        const koi::EvaluationFeatures fa = koi::EvaluationFeatureExtractor::extract(sa);
        const koi::EvaluationFeatures fb = koi::EvaluationFeatureExtractor::extract(sb);
        const int v11_a = wk_v11.evaluate(fa, fa.position.side_to_move, koi::NnueInferencePath::automatic);
        const int v14ws_a = wk_v14_ws.evaluate(fa, fa.position.side_to_move, koi::NnueInferencePath::automatic);
        const int v14ws_state = wk_v14_ws.evaluate(sa, sa.side_to_move(), koi::NnueInferencePath::automatic);
        require(v14ws_a == v11_a && v14ws_state == v11_a,
                "v14 replicated from v11 king buckets must evaluate bit-identically to v11");
        const int ref_a = reference_v10_score(*w_v14, fa, fa.position.side_to_move);
        const int eval_a = wk_v14.evaluate(fa, fa.position.side_to_move, koi::NnueInferencePath::scalar);
        const int eval_b = wk_v14.evaluate(fb, fb.position.side_to_move, koi::NnueInferencePath::scalar);
        require(eval_a == ref_a && eval_b == eval_a,
                "v14 scalar eval must match reference and be horizontally mirror-invariant");
        require(wk_v14.evaluate(fa, koi::opposite(fa.position.side_to_move),
                                koi::NnueInferencePath::scalar) == -eval_a,
                "v14 perspective flip must negate mover score");
    }
}

void test_v14_inference_paths_agree() {
    struct Shape {
        std::uint32_t hl;
        std::uint32_t l1;
        std::uint32_t l2;
    };
    for (const Shape s : {Shape{48U, 16U, 16U}, Shape{256U, 16U, 16U}}) {
        koi::NnueNetwork net = koi::test::synthetic_network_v14(s.hl, s.l1, s.l2);
        for (const std::int32_t bias_offset : {0, -50'000, 50'000}) {
            koi::NnueNetwork variant = net;
            for (std::int32_t& b : variant.hidden_bias) {
                b += bias_offset;
            }
            const auto encoded = koi::NnueLoader::serialize(variant);
            require(encoded.has_value(), "v14 variant fixture must serialize");
            const auto loaded = koi::NnueLoader::load(*encoded);
            require(loaded.has_value() && !loaded->l1_weights_transposed.empty() &&
                        !loaded->l2_weights_transposed.empty(),
                    "loaded v14 fixture must populate transposed L1 and L2 caches");
            const auto weights = std::make_shared<const koi::NnueNetwork>(*loaded);
            koi::NnueWorker w_scalar(weights);
            koi::NnueWorker w_auto(weights);
            koi::NnueWorker w_avx2(weights);
            const std::array<std::string_view, 3> fens{{
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
                "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            }};
            for (const std::string_view fen : fens) {
                const koi::GameState state = require_state(fen);
                const koi::EvaluationFeatures features =
                    koi::EvaluationFeatureExtractor::extract(state);
                const int expected =
                    reference_v10_score(*weights, features, state.side_to_move());
                const int s_stateless = w_scalar.evaluate(
                    features, state.side_to_move(), koi::NnueInferencePath::scalar);
                const int a_stateless = w_auto.evaluate(
                    features, state.side_to_move(), koi::NnueInferencePath::automatic);
                const int x_stateless = w_avx2.evaluate(
                    features, state.side_to_move(), koi::NnueInferencePath::avx2_compatible);
                const int s_state = w_scalar.evaluate(
                    state, state.side_to_move(), koi::NnueInferencePath::scalar);
                const int a_state = w_auto.evaluate(
                    state, state.side_to_move(), koi::NnueInferencePath::automatic);
                const int a_score_only = w_auto.evaluate_score_only(
                    state, state.side_to_move(), koi::NnueInferencePath::automatic);
                const int x_score_only = w_avx2.evaluate_score_only(
                    state, state.side_to_move(), koi::NnueInferencePath::avx2_compatible);
                require(s_stateless == expected && a_stateless == expected &&
                            x_stateless == expected && s_state == expected &&
                            a_state == expected && a_score_only == expected &&
                            x_score_only == expected &&
                            w_auto.accumulator().values == w_scalar.accumulator().values &&
                            w_avx2.accumulator().values == w_scalar.accumulator().values,
                        "v14 scalar/NEON/AVX2 paths must agree bit-identically");
            }
        }
    }
}

void test_v14_incremental_and_hm32_finny_parity() {
    for (const std::int32_t bias_offset : {0, 45'000}) {
        koi::NnueNetwork net = koi::test::synthetic_network_v14(64U, 16U, 16U);
        for (std::int32_t& b : net.hidden_bias) {
            b += bias_offset;
        }
        const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(net));
        walk_incremental_game("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 28,
                              0xE1E1E1E1ULL, weights);
        walk_incremental_game("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", 16, 0xE2E2E2E2ULL, weights);
        // Walk kings across distinct ranks and horizontal mirror boundaries (all 64 Finny slots).
        play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
                                  {"e1d1", "e8d8", "d1d2", "d8d7", "d2e3", "d7e6", "e3f4", "e6d5", "f4g3", "d5c6"},
                                  weights);
        play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", {"e1g1", "e8c8"}, weights);
        play_scripted_incremental("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", {"e1c1", "e8g8"}, weights);
        play_scripted_incremental("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
                                  {"e5f6"}, weights);
        play_scripted_incremental("n3k3/1P6/8/8/8/8/8/4K3 w - - 0 1", {"b7a8q"}, weights);

        // Exercise lazy null-move skip + subsequent real-move materialization.
        koi::GameState state = require_state(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
        koi::NnueWorker inc(weights);
        koi::NnueWorker fresh(weights);
        require(inc.evaluate(state, state.side_to_move()) ==
                    fresh.evaluate(koi::EvaluationFeatureExtractor::extract(state),
                                   state.side_to_move()),
                "v14 root scratch evaluation must match fresh");
        const std::uint64_t k0 = state.position_key();
        require(state.make_null_move(), "v14 test null move must succeed");
        inc.on_make_null_move(state, 0, k0);
        const std::uint64_t k1 = state.position_key();
        const std::vector<koi::MoveMetadata> moves1 = state.legal_moves_with_metadata();
        require(!moves1.empty(), "test position after null move must have legal moves");
        require(state.make_search_move(moves1[0]), "v14 test move after null move must succeed");
        inc.on_make_move(state, moves1[0], 1, k1);
        require(inc.evaluate_score_only(state, state.side_to_move()) ==
                    fresh.evaluate(koi::EvaluationFeatureExtractor::extract(state),
                                   state.side_to_move()),
                "v14 null-move + real-move lazy materialization must match fresh");
        inc.on_unmake_move(2);
        state.unmake_move();
        require(inc.evaluate_score_only(state, state.side_to_move()) ==
                    fresh.evaluate(koi::EvaluationFeatureExtractor::extract(state),
                                   state.side_to_move()),
                "v14 null-move slot evaluation after unmake must match fresh");
        inc.on_unmake_null_move(1);
        require(state.unmake_null_move(), "v14 test null move must unmake");
    }
}

void test_fused_int32_delta_single_clamp_boundary() {
    constexpr std::int32_t kMax = std::numeric_limits<std::int32_t>::max();
    constexpr std::int32_t kMin = std::numeric_limits<std::int32_t>::min();
    constexpr std::int16_t kMin16 = std::numeric_limits<std::int16_t>::min();
    constexpr std::int16_t kMax16 = std::numeric_limits<std::int16_t>::max();
    constexpr std::size_t kCount = 13;

    // Lanes combine positive/negative overflow triggers alongside boundary
    // lanes whose intermediate step (e.g. kMax - (-1000)) would overflow int32
    // even though the net fused delta stays strictly in range.
    const std::array<std::int32_t, kCount> parent{{
        kMax,           // 0: overflows positively
        kMax,           // 1: intermediate p - s0 overflows, net delta is negative
        kMin,           // 2: overflows negatively
        kMin,           // 3: intermediate p - s0 underflows, net delta is positive
        kMax - 131072,  // 4: exactly at +kSafeLimit boundary
        -(kMax - 131072), // 5: exactly at -kSafeLimit boundary
        kMax - 500,     // 6: near +max, stays in range
        kMin + 500,     // 7: near -min, stays in range
        kMax,           // 8: tail lane (non-multiple of 8), net delta negative
        kMin,           // 9: tail lane, net delta positive
        kMax - 10,      // 10: tail lane, extreme int16 weights
        kMin + 10,      // 11: tail lane, extreme int16 weights
        0,              // 12: neutral zero lane
    }};
    const std::array<std::int16_t, kCount> sub0{{
        -2000, -1000, 2000, 1000, kMin16, kMax16, -2000, 2000, -1500, 1500, kMin16, kMax16, 1234,
    }};
    const std::array<std::int16_t, kCount> sub1{{
        -2000, -1000, 2000, 1000, kMin16, kMax16, -1000, 1000, -1500, 1500, kMin16, kMax16, -567,
    }};
    const std::array<std::int16_t, kCount> add0{{
        -1000, -2000, 1000, 2000, kMax16, kMin16, -3500, 3500, -2500, 2500, kMin16, kMax16, 890,
    }};
    const std::array<std::int16_t, kCount> add1{{
        -1000, -1500, 1000, 1500, kMax16, kMin16, -500, 500, -2000, 2000, kMin16, kMax16, -321,
    }};

    const auto clamp32 = [](std::int64_t value) noexcept {
        return static_cast<std::int32_t>(
            std::clamp<std::int64_t>(value, static_cast<std::int64_t>(kMin),
                                     static_cast<std::int64_t>(kMax)));
    };

    std::array<std::int32_t, kCount> out_s1a1{};
    std::array<std::int32_t, kCount> out_s2a1{};
    std::array<std::int32_t, kCount> out_s2a2{};
    koi::detail::apply_fused_sub1_add1_scalar(
        parent.data(), out_s1a1.data(), sub0.data(), add0.data(), kCount);
    koi::detail::apply_fused_sub2_add1_scalar(
        parent.data(), out_s2a1.data(), sub0.data(), sub1.data(), add0.data(), kCount);
    koi::detail::apply_fused_sub2_add2_scalar(
        parent.data(), out_s2a2.data(), sub0.data(), sub1.data(), add0.data(), add1.data(), kCount);

    require(out_s1a1[1] == kMax - 1000 && out_s1a1[3] == kMin + 1000,
            "sub1_add1 must not clamp intermediate subtraction before fused add");
    require(out_s2a1[1] == kMax && out_s2a1[3] == kMin,
            "sub2_add1 boundary exact delta check");
    require(out_s2a2[1] == kMax - 1500 && out_s2a2[3] == kMin + 1500,
            "sub2_add2 must not clamp intermediate steps before fused net delta");

    for (std::size_t i = 0; i < kCount; ++i) {
        const std::int32_t ref_s1a1 = clamp32(
            static_cast<std::int64_t>(parent[i]) + add0[i] - sub0[i]);
        const std::int32_t ref_s2a1 = clamp32(
            static_cast<std::int64_t>(parent[i]) + add0[i] - sub0[i] - sub1[i]);
        const std::int32_t ref_s2a2 = clamp32(
            static_cast<std::int64_t>(parent[i]) + add0[i] + add1[i] - sub0[i] - sub1[i]);
        require(out_s1a1[i] == ref_s1a1,
                "apply_fused_sub1_add1_scalar must match exact single-clamp int64 delta");
        require(out_s2a1[i] == ref_s2a1,
                "apply_fused_sub2_add1_scalar must match exact single-clamp int64 delta");
        require(out_s2a2[i] == ref_s2a2,
                "apply_fused_sub2_add2_scalar must match exact single-clamp int64 delta");
    }

    // Also pin sub2_add1 negative-net-delta case at INT32_MAX / positive-net-delta at INT32_MIN.
    const std::array<std::int32_t, 8> p_s2a1{{kMax, kMax, kMin, kMin, kMax, kMin, 0, 0}};
    const std::array<std::int16_t, 8> s0_s2a1{{-2000, -1000, 2000, 1000, -1000, 1000, 0, 0}};
    const std::array<std::int16_t, 8> s1_s2a1{{-2000, -1000, 2000, 1000, -1000, 1000, 0, 0}};
    const std::array<std::int16_t, 8> a0_s2a1{{-1000, -3000, 1000, 3000, -2500, 2500, 0, 0}};
    std::array<std::int32_t, 8> o_s2a1{};
    koi::detail::apply_fused_sub2_add1_scalar(
        p_s2a1.data(), o_s2a1.data(), s0_s2a1.data(), s1_s2a1.data(), a0_s2a1.data(), 8);
    require(o_s2a1[0] == kMax && o_s2a1[1] == kMax - 1000 &&
                o_s2a1[2] == kMin && o_s2a1[3] == kMin + 1000 &&
                o_s2a1[4] == kMax - 500 && o_s2a1[5] == kMin + 500,
            "sub2_add1 must accumulate both removals and addition before clamping");

#if KOI_NNUE_COMPILED_AVX2
    if (koi::detail::avx2_available()) {
        std::array<std::int32_t, kCount> avx_s1a1{};
        std::array<std::int32_t, kCount> avx_s2a1{};
        std::array<std::int32_t, kCount> avx_s2a2{};
        koi::detail::apply_fused_sub1_add1_avx2(
            parent.data(), avx_s1a1.data(), sub0.data(), add0.data(), kCount);
        koi::detail::apply_fused_sub2_add1_avx2(
            parent.data(), avx_s2a1.data(), sub0.data(), sub1.data(), add0.data(), kCount);
        koi::detail::apply_fused_sub2_add2_avx2(
            parent.data(), avx_s2a2.data(), sub0.data(), sub1.data(), add0.data(), add1.data(),
            kCount);
        require(avx_s1a1 == out_s1a1 && avx_s2a1 == out_s2a1 && avx_s2a2 == out_s2a2,
                "AVX2 fused delta kernels must match scalar single-clamp semantics across all lanes");
        std::array<std::int32_t, 8> avx_o_s2a1{};
        koi::detail::apply_fused_sub2_add1_avx2(
            p_s2a1.data(), avx_o_s2a1.data(), s0_s2a1.data(), s1_s2a1.data(), a0_s2a1.data(), 8);
        require(avx_o_s2a1 == o_s2a1,
                "AVX2 sub2_add1 overflow fallback must preserve non-overflowing sibling lanes");
    }
#endif
}

void test_nnue_worker_prepare_new_search_finny_reuse_parity() {
    const std::array<std::string_view, 5> fens{{
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 b kq - 5 4",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "4rrk1/1pp2pp1/p1np1n1p/4p3/2B1P3/2NP1N1P/PPP2PP1/R2Q1RK1 w - - 0 12",
    }};
    for (const bool use_v14 : {false, true}) {
        koi::NnueNetwork net = use_v14
            ? koi::test::synthetic_network_v14(64U, 16U, 16U)
            : koi::test::synthetic_network_v11(64U, 16U, 16U);
        const auto weights = std::make_shared<const koi::NnueNetwork>(std::move(net));
        koi::NnueWorker pooled(weights);
        for (const std::string_view fen : fens) {
            pooled.prepare_new_search();
            koi::GameState state = require_state(fen);
            koi::NnueWorker fresh(weights);
            const int pooled_root = pooled.evaluate_score_only(state, state.side_to_move());
            const int fresh_root = fresh.evaluate_score_only(state, state.side_to_move());
            require(pooled_root == fresh_root,
                    "pooled NnueWorker root score after prepare_new_search must match fresh worker");

            // Step through several legal moves and verify incremental updates match fresh.
            const std::vector<koi::MoveMetadata> legal = state.legal_moves_with_metadata();
            const std::size_t limit = std::min<std::size_t>(legal.size(), 6U);
            for (std::size_t i = 0; i < limit; ++i) {
                const std::uint64_t parent_key = state.position_key();
                require(state.make_search_move(legal[i]), "pooled test move must be legal");
                pooled.on_make_move(state, legal[i], 0, parent_key);
                const int pooled_child = pooled.evaluate_score_only(state, state.side_to_move());
                const int fresh_child = fresh.evaluate_score_only(state, state.side_to_move());
                require(pooled_child == fresh_child,
                        "pooled NnueWorker child score after Finny reuse must match fresh worker");
                pooled.on_unmake_move(1);
                require(state.unmake_move(), "pooled test move must unmake");
            }
        }
    }
}

void test_v11_v14_int16_overflow_fallback_and_serialize_byte_identity() {
    // 1. Serialize -> deserialize -> serialize byte identity across v9..v14.
    const std::vector<koi::NnueNetwork> nets{
        koi::test::synthetic_network_v9(64U),
        koi::test::synthetic_network_v10(64U, 16U),
        koi::test::synthetic_network_v11(64U, 16U, 16U),
        koi::test::synthetic_network_v12(64U, 16U, 16U),
        koi::test::synthetic_network_v13(64U, 16U, 16U),
        koi::test::synthetic_network_v14(64U, 16U, 16U),
    };
    for (const koi::NnueNetwork& net : nets) {
        const auto bytes1 = koi::NnueLoader::serialize(net);
        require(bytes1.has_value(), "synthetic v9..v14 network must serialize");
        const auto loaded = koi::NnueLoader::load(*bytes1);
        require(loaded.has_value() && loaded->manifest.version == net.manifest.version,
                "serialized v9..v14 container must deserialize cleanly");
        const auto bytes2 = koi::NnueLoader::serialize(*loaded);
        require(bytes2.has_value() && *bytes2 == *bytes1,
                "v9..v14 serialize -> load_bytes -> serialize must be byte-identical");
    }

    // 2. Wide feature weights exceeding the int16 accumulator proof bound must
    // safely fall back to int32 accumulation and stay exact across special moves.
    const std::array<std::pair<std::string_view, std::string_view>, 4> special_steps{{
        {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", "e1g1"},
        {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", "e1c1"},
        {"rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 2", "d5e6"},
        {"4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q"},
    }};
    for (const bool use_v14 : {false, true}) {
        koi::NnueNetwork wide = use_v14
            ? koi::test::synthetic_network_v14(64U, 16U, 16U)
            : koi::test::synthetic_network_v11(64U, 16U, 16U);
        for (std::size_t i = 0; i < wide.feature_weights.size(); ++i) {
            wide.feature_weights[i] = static_cast<std::int16_t>((i % 2 == 0) ? 1400 : -1350);
        }
        const auto encoded = koi::NnueLoader::serialize(wide);
        require(encoded.has_value(), "wide-weight v11/v14 net must serialize");
        const auto loaded = koi::NnueLoader::load(*encoded);
        require(loaded.has_value(), "wide-weight v11/v14 net must load cleanly");
        const auto shared_net = std::make_shared<const koi::NnueNetwork>(*loaded);

        koi::NnueWorker inc_worker(shared_net);
        koi::NnueWorker ref_worker(shared_net);
        for (const auto& [fen, uci] : special_steps) {
            inc_worker.prepare_new_search();
            koi::GameState state = require_state(fen);
            const int root_inc = inc_worker.evaluate_score_only(state, state.side_to_move());
            const int root_ref = ref_worker.evaluate_score_only(state, state.side_to_move());
            require(root_inc == root_ref,
                    "wide-weight int32-fallback root score must match stateless reference");

            const koi::Move move =
                koi::test::require_value(koi::Move::parse_uci(uci), "special move must parse");
            const koi::MoveMetadata meta =
                koi::test::require_value(state.describe_move(move), "special move metadata");
            const std::uint64_t parent_key = state.position_key();
            require(state.make_move(move), "special move must apply");
            inc_worker.on_make_move(state, meta, 0, parent_key);
            const int child_inc = inc_worker.evaluate_score_only(state, state.side_to_move());
            const int child_ref = ref_worker.evaluate_score_only(state, state.side_to_move());
            require(child_inc == child_ref,
                    "wide-weight int32-fallback incremental special move must match reference");
            require(state.unmake_move(), "special move must unmake");
            inc_worker.on_unmake_move(1);
            require(inc_worker.evaluate_score_only(state, state.side_to_move()) == root_ref,
                    "wide-weight int32-fallback unmake must restore exact root score");
        }
    }
}

void test_v11_v13_v14_concurrent_workers_are_bit_identical() {
    const std::array<std::string_view, 4> fens{{
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    }};
    const std::vector<std::shared_ptr<const koi::NnueNetwork>> networks{
        std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network_v11(64U, 16U, 16U)),
        std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network_v13(64U, 16U, 16U)),
        std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network_v14(64U, 16U, 16U)),
    };
    for (const auto& net : networks) {
        std::vector<int> expected;
        {
            koi::NnueWorker baseline(net);
            for (const std::string_view fen : fens) {
                const koi::GameState state = require_state(fen);
                expected.push_back(baseline.evaluate_score_only(state, state.side_to_move()));
            }
        }
        std::atomic_bool mismatch{false};
        std::array<std::thread, 4> threads;
        for (std::thread& worker_thread : threads) {
            worker_thread = std::thread([&] {
                koi::NnueWorker local(net);
                for (int round = 0; round < 8; ++round) {
                    for (std::size_t idx = 0; idx < fens.size(); ++idx) {
                        local.prepare_new_search();
                        const koi::GameState state = require_state(fens[idx]);
                        if (local.evaluate_score_only(state, state.side_to_move()) != expected[idx]) {
                            mismatch.store(true, std::memory_order_relaxed);
                        }
                    }
                }
            });
        }
        for (std::thread& worker_thread : threads) {
            worker_thread.join();
        }
        require(!mismatch.load(std::memory_order_relaxed),
                "concurrent NnueWorker instances sharing v11/v13/v14 weights must be bit-identical");
    }
}

void test_nnue_manifest_version_layout_and_formatting_contracts() {
    using namespace koi::detail;

    for (const std::uint32_t supported : {
             koi::kKoiNnueFormatVersion,
             koi::kKoiNnuePerspectiveV3FormatVersion,
             koi::kKoiNnueHalfkaKingBucketV1FormatVersion,
             koi::kKoiNnueHalfkaThreatV5FormatVersion,
             koi::kKoiNnueHalfkaThreatV6FormatVersion,
             koi::kKoiNnueHalfkaThreatV8FormatVersion,
             koi::kKoiNnueHalfkaHmV9FormatVersion,
             koi::kKoiNnueHalfkaHmV10FormatVersion,
             koi::kKoiNnueHalfkaHmV11FormatVersion,
             koi::kKoiNnueHalfkaHmV12FormatVersion,
             koi::kKoiNnueHalfkaHmV13FormatVersion,
             koi::kKoiNnueHalfkaHm32V14FormatVersion}) {
        require(is_supported_container_version(supported),
                "every documented NNUE container version must be recognized");
    }
    for (const std::uint32_t unsupported : {0U, 1U, 7U, 15U, 99U, std::numeric_limits<std::uint32_t>::max()}) {
        require(!is_supported_container_version(unsupported),
                "unknown NNUE container versions must be rejected");
    }

    const std::vector<koi::NnueNetwork> all_fixtures{
        koi::test::synthetic_network(),
        koi::test::synthetic_network_v2(),
        koi::test::synthetic_network_v4(),
        koi::test::synthetic_network_v5(),
        koi::test::synthetic_network_v6(),
        koi::test::synthetic_network_v9(64U),
        koi::test::synthetic_network_v10(64U, 16U),
        koi::test::synthetic_network_v11(64U, 16U, 16U),
        koi::test::synthetic_network_v12(64U, 16U, 16U),
        koi::test::synthetic_network_v13(64U, 16U, 16U),
        koi::test::synthetic_network_v14(64U, 16U, 16U),
    };
    for (const koi::NnueNetwork& net : all_fixtures) {
        require(!validate_nnue_manifest(net.manifest).has_value(),
                "synthetic fixture manifest must validate");
        require(nnue_network_is_usable(net),
                "synthetic fixture must pass nnue_network_is_usable");
        const NnueTensorLayout layout = compute_tensor_layout(net.manifest);
        const std::optional<std::size_t> payload_size = payload_size_for(net.manifest);
        require(payload_size.has_value() && *payload_size == layout.payload_bytes() &&
                    *payload_size > 0U,
                "payload_size_for must match compute_tensor_layout().payload_bytes()");

        koi::NnueManifest bad_manifest = net.manifest;
        bad_manifest.feature_set = "unsupported-feature-set";
        require(!payload_size_for(bad_manifest).has_value(),
                "payload_size_for must return nullopt for mismatched feature_set");
    }

    // Verify v8 halfka-only (9216 inputs) vs v8 threat (36864 inputs) formatting distinction.
    koi::NnueNetwork v8_halfka = koi::test::synthetic_network_v4();
    v8_halfka.manifest.version = koi::kKoiNnueHalfkaThreatV8FormatVersion;
    require(is_halfka_king_bucket_v1(v8_halfka.manifest) &&
                !uses_halfka_threat_features(v8_halfka.manifest),
            "9216-input v8 container must classify as halfka-only, not threat");
    const std::string v8_halfka_info = format_nnue_info("v8-halfka.nnue", v8_halfka);
    require(v8_halfka_info.contains("9216 -> 32 -> 8") &&
                !v8_halfka_info.contains("x 2 -> 0 -> 8"),
            "v8 halfka-only formatting must match single-perspective v4 architecture");

    koi::NnueNetwork v8_threat = koi::test::synthetic_network_v6();
    v8_threat.manifest.version = koi::kKoiNnueHalfkaThreatV8FormatVersion;
    require(uses_halfka_threat_features(v8_threat.manifest) &&
                !is_halfka_king_bucket_v1(v8_threat.manifest),
            "36864-input v8 container must classify as threat network");
    const std::string v8_threat_info = format_nnue_info("v8-threat.nnue", v8_threat);
    require(v8_threat_info.contains("36864 -> 32 x 2 -> 8 -> 8"),
            "v8 threat formatting must include L1 and output bucket counts");
}

void test_loader_derived_safety_caches_and_hidden_bias_16() {
    // 1. Standard int16-safe networks populate derived_safety_known,
    //    overflow_safe, int16_accumulator_safe, and narrowed hidden_bias_16 at load time.
    const std::vector<koi::NnueNetwork> safe_nets{
        koi::test::synthetic_network_v4(),
        koi::test::synthetic_network_v9(64U),
        koi::test::synthetic_network_v11(64U, 16U, 16U),
        koi::test::synthetic_network_v12(64U, 16U, 16U),
        koi::test::synthetic_network_v13(64U, 16U, 16U),
        koi::test::synthetic_network_v14(64U, 16U, 16U),
    };
    for (const koi::NnueNetwork& net : safe_nets) {
        const auto bytes = koi::NnueLoader::serialize(net);
        require(bytes.has_value(), "int16-safe fixture must serialize");
        const auto loaded = koi::NnueLoader::load(*bytes);
        require(loaded.has_value(), "int16-safe fixture must load");
        require(loaded->derived_safety_known && loaded->overflow_safe &&
                    loaded->int16_accumulator_safe,
                "loaded int16-safe net must populate derived safety flags");
        require(loaded->hidden_bias_16.size() == loaded->hidden_bias.size(),
                "loaded int16-safe net must populate hidden_bias_16");
        for (std::size_t i = 0; i < loaded->hidden_bias.size(); ++i) {
            require(loaded->hidden_bias_16[i] == static_cast<std::int16_t>(loaded->hidden_bias[i]),
                    "hidden_bias_16 must match hidden_bias exactly");
        }
    }

    // 2. Wide weights disable int16_accumulator_safe while staying overflow_safe.
    koi::NnueNetwork wide_net = koi::test::synthetic_network_v14(64U, 16U, 16U);
    for (std::size_t i = 0; i < wide_net.feature_weights.size(); ++i) {
        wide_net.feature_weights[i] = static_cast<std::int16_t>((i % 2U == 0U) ? 1400 : -1350);
    }
    {
        const auto bytes = koi::NnueLoader::serialize(wide_net);
        require(bytes.has_value(), "wide-weight net must serialize");
        const auto loaded = koi::NnueLoader::load(*bytes);
        require(loaded.has_value(), "wide-weight net must load");
        require(loaded->derived_safety_known && loaded->overflow_safe &&
                    !loaded->int16_accumulator_safe && loaded->hidden_bias_16.empty(),
                "wide-weight net must clear int16_accumulator_safe and hidden_bias_16");
    }

    // 3. Extreme hidden_bias disables both overflow_safe and int16_accumulator_safe
    //    while preserving exact automatic vs scalar evaluation parity.
    koi::NnueNetwork extreme_bias = koi::test::synthetic_network_v11(64U, 16U, 16U);
    extreme_bias.hidden_bias[0] = 1'500'000'000;
    extreme_bias.hidden_bias[1] = -1'500'000'000;
    {
        const auto bytes = koi::NnueLoader::serialize(extreme_bias);
        require(bytes.has_value(), "extreme-bias net must serialize");
        const auto loaded = koi::NnueLoader::load(*bytes);
        require(loaded.has_value(), "extreme-bias net must load");
        require(loaded->derived_safety_known && !loaded->overflow_safe &&
                    !loaded->int16_accumulator_safe && loaded->hidden_bias_16.empty(),
                "extreme-bias net must mark overflow_safe=false and int16_accumulator_safe=false");
        const auto weights = std::make_shared<const koi::NnueNetwork>(*loaded);
        koi::NnueWorker w_auto(weights);
        koi::NnueWorker w_scalar(weights);
        const koi::GameState state = require_state(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
        require(w_auto.evaluate(state, state.side_to_move(), koi::NnueInferencePath::automatic) ==
                    w_scalar.evaluate(state, state.side_to_move(), koi::NnueInferencePath::scalar),
                "extreme-bias net must match between automatic and scalar paths");
        require(w_auto.evaluate_score_only(state, state.side_to_move(), koi::NnueInferencePath::automatic) ==
                    w_scalar.evaluate_score_only(state, state.side_to_move(), koi::NnueInferencePath::scalar),
                "extreme-bias net score-only must match between automatic and scalar paths");
    }

    // 4. Threat (v5) networks never set int16_accumulator_safe.
    {
        const auto bytes = koi::NnueLoader::serialize(koi::test::synthetic_network_v5());
        require(bytes.has_value(), "v5 net must serialize");
        const auto loaded = koi::NnueLoader::load(*bytes);
        require(loaded.has_value(), "v5 net must load");
        require(loaded->derived_safety_known && loaded->overflow_safe &&
                    !loaded->int16_accumulator_safe && loaded->hidden_bias_16.empty(),
                "v5 threat net must never enable int16_accumulator_safe");
    }
}

void test_wide_residual_and_pairwise_l1_l2_simd_parity() {
    // Exercise every wide hidden / L1 / L2 / pairwise / PSQT combination
    // (including transposed L1/L2 SDOT tables populated via NnueLoader::load).
    const std::array<std::string_view, 4> fens{{
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1",
        "r1bqk2r/pp2bppp/2n1pn2/2pp4/3P4/2NBPN2/PPP2PPP/R1BQ1RK1 b kq - 2 7",
    }};

    auto check_net = [&](const koi::NnueNetwork& raw_net, const char* label) {
        const auto bytes = koi::NnueLoader::serialize(raw_net);
        require(bytes.has_value(), label);
        const auto loaded = koi::NnueLoader::load(*bytes);
        require(loaded.has_value(), label);
        require(!loaded->l1_weights_transposed.empty(), label);
        if (koi::detail::uses_halfka_hm_v11_l2(loaded->manifest)) {
            require(!loaded->l2_weights_transposed.empty(), label);
        }
        const auto weights = std::make_shared<const koi::NnueNetwork>(*loaded);
        koi::NnueWorker w_auto(weights);
        koi::NnueWorker w_scalar(weights);
        for (const std::string_view fen : fens) {
            const koi::GameState state = require_state(fen);
            const koi::Color stm = state.side_to_move();
            const koi::EvaluationFeatures features =
                koi::EvaluationFeatureExtractor::extract(state);
            const int ref = w_scalar.evaluate(features, stm, koi::NnueInferencePath::scalar);
            const int auto_feat = w_auto.evaluate(features, stm, koi::NnueInferencePath::automatic);
            const int auto_state = w_auto.evaluate(state, stm, koi::NnueInferencePath::automatic);
            const int auto_fast = w_auto.evaluate_score_only(state, stm, koi::NnueInferencePath::automatic);
            const int scalar_fast = w_scalar.evaluate_score_only(state, stm, koi::NnueInferencePath::scalar);
            require(auto_feat == ref && auto_state == ref &&
                        auto_fast == ref && scalar_fast == ref,
                    label);
        }
    };

    check_net(koi::test::synthetic_network_v11(256U, 24U, 16U), "v11 H=256 L1=24 L2=16 parity");
    check_net(koi::test::synthetic_network_v11(256U, 32U, 24U), "v11 H=256 L1=32 L2=24 parity");
    check_net(koi::test::synthetic_network_v11(384U, 16U, 32U), "v11 H=384 L1=16 L2=32 parity");
    check_net(koi::test::synthetic_network_v11(384U, 24U, 24U), "v11 H=384 L1=24 L2=24 parity");
    check_net(koi::test::synthetic_network_v11(512U, 32U, 32U), "v11 H=512 L1=32 L2=32 parity");
    check_net(koi::test::synthetic_network_v12(256U, 16U, 16U), "v12 H=256 L1=16 L2=16 parity");
    check_net(koi::test::synthetic_network_v12(256U, 24U, 24U), "v12 H=256 L1=24 L2=24 parity");
    check_net(koi::test::synthetic_network_v12(512U, 16U, 32U), "v12 H=512 L1=16 L2=32 parity");
    check_net(koi::test::synthetic_network_v12(512U, 24U, 16U), "v12 H=512 L1=24 L2=16 parity");
    check_net(koi::test::synthetic_network_v12(512U, 32U, 32U), "v12 H=512 L1=32 L2=32 parity");
    check_net(koi::test::synthetic_network_v13(256U, 24U, 32U), "v13 H=256 L1=24 L2=32 parity");
    check_net(koi::test::synthetic_network_v14(256U, 24U, 24U), "v14 H=256 L1=24 L2=24 parity");
    check_net(koi::test::synthetic_network_v14(256U, 32U, 32U), "v14 H=256 L1=32 L2=32 parity");

    // Incremental + Finny + special-move parity on wide v14 (int16-safe and int32-fallback)
    // and wide pairwise v12 across castling, en passant, promotion, and null moves.
    const std::array<std::pair<std::string_view, std::string_view>, 4> special_steps{{
        {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", "e1g1"},
        {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", "e1c1"},
        {"rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 2", "d5e6"},
        {"4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q"},
    }};

    koi::NnueNetwork v14_wide_i32 = koi::test::synthetic_network_v14(256U, 24U, 32U);
    for (std::size_t i = 0; i < v14_wide_i32.feature_weights.size(); ++i) {
        v14_wide_i32.feature_weights[i] =
            static_cast<std::int16_t>((i % 2U == 0U) ? 1400 : -1350);
    }
    const std::vector<koi::NnueNetwork> inc_nets{
        koi::test::synthetic_network_v14(256U, 24U, 24U),
        koi::test::synthetic_network_v12(512U, 32U, 32U),
        std::move(v14_wide_i32),
    };
    for (const koi::NnueNetwork& raw : inc_nets) {
        const auto bytes = koi::NnueLoader::serialize(raw);
        require(bytes.has_value(), "incremental wide net must serialize");
        const auto loaded = koi::NnueLoader::load(*bytes);
        require(loaded.has_value(), "incremental wide net must load");
        const auto weights = std::make_shared<const koi::NnueNetwork>(*loaded);
        koi::NnueWorker inc(weights);
        koi::NnueWorker ref(weights);
        for (const auto& [fen, uci] : special_steps) {
            inc.prepare_new_search();
            koi::GameState state = require_state(fen);
            const int root_ref = ref.evaluate(
                koi::EvaluationFeatureExtractor::extract(state),
                state.side_to_move(), koi::NnueInferencePath::scalar);
            require(inc.evaluate_score_only(state, state.side_to_move()) == root_ref,
                    "wide net root incremental score must match scalar reference");

            const koi::Move move =
                koi::test::require_value(koi::Move::parse_uci(uci), "move must parse");
            const koi::MoveMetadata meta =
                koi::test::require_value(state.describe_move(move), "move metadata");
            const std::uint64_t parent_key = state.position_key();
            require(state.make_move(move), "move must apply");
            inc.on_make_move(state, meta, 0, parent_key);
            const int child_ref = ref.evaluate(
                koi::EvaluationFeatureExtractor::extract(state),
                state.side_to_move(), koi::NnueInferencePath::scalar);
            require(inc.evaluate_score_only(state, state.side_to_move()) == child_ref,
                    "wide net incremental special move must match scalar reference");
            require(state.unmake_move(), "move must unmake");
            inc.on_unmake_move(1);
            require(inc.evaluate_score_only(state, state.side_to_move()) == root_ref,
                    "wide net unmake must restore exact root score");
        }
    }
}

} // namespace

// Test-only seam: serialize a deterministic v4 fixture network and print the
// C++ sparse indices and integer scores for three reference positions.  The
// Python trainer tests invoke this through KOI_NNUE_BOUNDARY_EXE so both
// implementations are compared against the same fixture.
void emit_v4_fixture(const std::filesystem::path& output_path) {
    koi::NnueNetwork network = koi::test::synthetic_network_v4();
    const std::size_t input_units = network.manifest.layer_sizes[0];
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    const std::size_t output_buckets = network.manifest.layer_sizes[2];
    network.hidden_shift = 7;
    network.output_shift = 12;
    network.feature_weights.resize(input_units * hidden_units);
    for (std::size_t index = 0; index < network.feature_weights.size(); ++index) {
        network.feature_weights[index] =
            static_cast<std::int16_t>(static_cast<std::int32_t>(index * 37 % 2001) - 1000);
    }
    network.hidden_bias.resize(hidden_units);
    for (std::size_t h = 0; h < hidden_units; ++h) {
        network.hidden_bias[h] = static_cast<std::int32_t>(h * 97 % 251) - 125;
    }
    network.bottleneck_weights.resize(output_buckets * (hidden_units / 2));
    for (std::size_t index = 0; index < network.bottleneck_weights.size(); ++index) {
        network.bottleneck_weights[index] =
            static_cast<std::int8_t>(static_cast<std::int32_t>(index * 29 % 255) - 127);
    }
    network.bottleneck_bias.resize(output_buckets);
    for (std::size_t bucket = 0; bucket < output_buckets; ++bucket) {
        network.bottleneck_bias[bucket] = static_cast<std::int32_t>(bucket * 13) - 50;
    }
    const auto encoded = koi::NnueLoader::serialize(network);
    if (!encoded.has_value()) {
        std::fputs("v4 fixture serialization failed\n", stderr);
        std::exit(2);
    }
    std::ofstream output(output_path, std::ios::binary | std::ios::trunc);
    output.write(reinterpret_cast<const char*>(encoded->data()),
                 static_cast<std::streamsize>(encoded->size()));
    if (!output.good()) {
        std::fputs("v4 fixture container could not be written\n", stderr);
        std::exit(2);
    }
    output.close();

    const std::array<std::string_view, 3> fens{{
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",
        "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
    }};
    const auto weights = std::make_shared<const koi::NnueNetwork>(network);
    koi::NnueWorker worker(weights);
    std::printf("{\"hidden_units\":%u,\"hidden_shift\":%u,\"output_shift\":%u,\"positions\":[",
                network.manifest.layer_sizes[1], unsigned(network.hidden_shift),
                unsigned(network.output_shift));
    bool first = true;
    for (const std::string_view fen : fens) {
        const koi::GameState state = require_state(fen);
        const koi::EvaluationFeatures features =
            koi::EvaluationFeatureExtractor::extract(state);
        const koi::NnueSparseFeaturesV4 sparse =
            koi::EvaluationFeatureExtractor::encode_sparse_v4(features);
        const int score = worker.evaluate(features, features.position.side_to_move);
        std::printf("%s{\"fen\":\"%s\",\"score\":%d,\"indices\":[", first ? "" : ",",
                    std::string(fen).c_str(), score);
        first = false;
        for (std::size_t index = 0; index < sparse.count; ++index) {
            std::printf("%s%u", index == 0 ? "" : ",", unsigned(sparse.indices[index]));
        }
        std::printf("]}");
    }
    std::printf("]}\n");
}

// Test-only seam: serialize a deterministic v5 fixture network and print the
// C++ sparse indices and integer scores for three reference positions.  The
// Python trainer tests invoke this through KOI_NNUE_BOUNDARY_EXE so both
// implementations are compared against the same fixture.
void emit_v5_fixture(const std::filesystem::path& output_path) {
    koi::NnueNetwork network = koi::test::synthetic_network_v5();
    const std::size_t input_units = network.manifest.layer_sizes[0];
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    const std::size_t output_buckets = network.manifest.layer_sizes[2];
    const std::size_t l1_units = network.manifest.layer_sizes[3];
    network.hidden_shift = 7;
    network.l1_shift = 6;
    network.output_shift = 12;
    network.feature_weights.resize(input_units * hidden_units);
    for (std::size_t index = 0; index < network.feature_weights.size(); ++index) {
        network.feature_weights[index] =
            static_cast<std::int16_t>(static_cast<std::int32_t>(index * 37 % 2001) - 1000);
    }
    network.hidden_bias.resize(hidden_units);
    for (std::size_t h = 0; h < hidden_units; ++h) {
        network.hidden_bias[h] = static_cast<std::int32_t>(h * 97 % 251) - 125;
    }
    network.l1_weights.resize(l1_units * hidden_units);
    for (std::size_t index = 0; index < network.l1_weights.size(); ++index) {
        network.l1_weights[index] =
            static_cast<std::int8_t>(static_cast<std::int32_t>(index * 29 % 255) - 127);
    }
    network.l1_bias.resize(l1_units);
    for (std::size_t unit = 0; unit < l1_units; ++unit) {
        network.l1_bias[unit] = static_cast<std::int32_t>(unit * 13) - 50;
    }
    network.bottleneck_weights.resize(output_buckets * l1_units);
    for (std::size_t index = 0; index < network.bottleneck_weights.size(); ++index) {
        network.bottleneck_weights[index] =
            static_cast<std::int8_t>(static_cast<std::int32_t>(index * 43 % 255) - 127);
    }
    network.bottleneck_bias.resize(output_buckets);
    for (std::size_t bucket = 0; bucket < output_buckets; ++bucket) {
        network.bottleneck_bias[bucket] = static_cast<std::int32_t>(bucket * 17) - 60;
    }
    const auto encoded = koi::NnueLoader::serialize(network);
    if (!encoded.has_value()) {
        std::fputs("v5 fixture serialization failed\n", stderr);
        std::exit(2);
    }
    std::ofstream output(output_path, std::ios::binary | std::ios::trunc);
    output.write(reinterpret_cast<const char*>(encoded->data()),
                 static_cast<std::streamsize>(encoded->size()));
    if (!output.good()) {
        std::fputs("v5 fixture container could not be written\n", stderr);
        std::exit(2);
    }
    output.close();

    const std::array<std::string_view, 3> fens{{
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",
        "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
    }};
    const auto weights = std::make_shared<const koi::NnueNetwork>(network);
    koi::NnueWorker worker(weights);
    std::printf("{\"hidden_units\":%u,\"l1_units\":%u,\"hidden_shift\":%u,"
                "\"l1_shift\":%u,\"output_shift\":%u,\"positions\":[",
                unsigned(network.manifest.layer_sizes[1]), unsigned(l1_units),
                unsigned(network.hidden_shift), unsigned(network.l1_shift),
                unsigned(network.output_shift));
    bool first = true;
    for (const std::string_view fen : fens) {
        const koi::GameState state = require_state(fen);
        const koi::EvaluationFeatures features =
            koi::EvaluationFeatureExtractor::extract(state);
        const koi::Color mover = features.position.side_to_move;
        const koi::NnueSparseFeaturesV5 own =
            koi::EvaluationFeatureExtractor::encode_sparse_v5(features, mover);
        const koi::NnueSparseFeaturesV5 opp =
            koi::EvaluationFeatureExtractor::encode_sparse_v5(features, koi::opposite(mover));
        const int score = worker.evaluate(features, mover);
        std::printf("%s{\"fen\":\"%s\",\"score\":%d,\"own\":[", first ? "" : ",",
                    std::string(fen).c_str(), score);
        first = false;
        for (std::size_t index = 0; index < own.count; ++index) {
            std::printf("%s%u", index == 0 ? "" : ",", unsigned(own.indices[index]));
        }
        std::printf("],\"opp\":[");
        for (std::size_t index = 0; index < opp.count; ++index) {
            std::printf("%s%u", index == 0 ? "" : ",", unsigned(opp.indices[index]));
        }
        std::printf("]}");
    }
    std::printf("]}\n");
}

// Test-only seam: serialize a deterministic v6 fixture network and print the
// C++ sparse indices and integer scores for three reference positions.  The
// Python trainer tests invoke this through KOI_NNUE_BOUNDARY_EXE so both
// implementations are compared against the same fixture, including the
// antisymmetric L1 difference matrix.
void emit_v6_fixture(const std::filesystem::path& output_path) {
    koi::NnueNetwork network = koi::test::synthetic_network_v6();
    const std::size_t input_units = network.manifest.layer_sizes[0];
    const std::size_t hidden_units = network.manifest.layer_sizes[1];
    const std::size_t output_buckets = network.manifest.layer_sizes[2];
    const std::size_t l1_units = network.manifest.layer_sizes[3];
    network.hidden_shift = 7;
    network.l1_shift = 6;
    // Pin the legacy combined head: the Python cross-language test parses the
    // formerly reserved byte as l1_diff_shift, and zero keeps it on the legacy
    // formula shared with pre-split containers.
    network.l1_diff_shift = 0;
    network.output_shift = 12;
    network.feature_weights.resize(input_units * hidden_units);
    for (std::size_t index = 0; index < network.feature_weights.size(); ++index) {
        network.feature_weights[index] =
            static_cast<std::int16_t>(static_cast<std::int32_t>(index * 37 % 2001) - 1000);
    }
    network.hidden_bias.resize(hidden_units);
    for (std::size_t h = 0; h < hidden_units; ++h) {
        network.hidden_bias[h] = static_cast<std::int32_t>(h * 97 % 251) - 125;
    }
    network.l1_weights.resize(l1_units * hidden_units);
    for (std::size_t index = 0; index < network.l1_weights.size(); ++index) {
        network.l1_weights[index] =
            static_cast<std::int8_t>(static_cast<std::int32_t>(index * 29 % 255) - 127);
    }
    network.l1_diff_weights.resize(l1_units * hidden_units);
    for (std::size_t index = 0; index < network.l1_diff_weights.size(); ++index) {
        network.l1_diff_weights[index] =
            static_cast<std::int8_t>(static_cast<std::int32_t>(index * 53 % 255) - 127);
    }
    network.l1_bias.resize(l1_units);
    for (std::size_t unit = 0; unit < l1_units; ++unit) {
        network.l1_bias[unit] = static_cast<std::int32_t>(unit * 13) - 50;
    }
    network.bottleneck_weights.resize(output_buckets * l1_units);
    for (std::size_t index = 0; index < network.bottleneck_weights.size(); ++index) {
        network.bottleneck_weights[index] =
            static_cast<std::int8_t>(static_cast<std::int32_t>(index * 43 % 255) - 127);
    }
    network.bottleneck_bias.resize(output_buckets);
    for (std::size_t bucket = 0; bucket < output_buckets; ++bucket) {
        network.bottleneck_bias[bucket] = static_cast<std::int32_t>(bucket * 17) - 60;
    }
    const auto encoded = koi::NnueLoader::serialize(network);
    if (!encoded.has_value()) {
        std::fputs("v6 fixture serialization failed\n", stderr);
        std::exit(2);
    }
    std::ofstream output(output_path, std::ios::binary | std::ios::trunc);
    output.write(reinterpret_cast<const char*>(encoded->data()),
                 static_cast<std::streamsize>(encoded->size()));
    if (!output.good()) {
        std::fputs("v6 fixture container could not be written\n", stderr);
        std::exit(2);
    }
    output.close();

    const std::array<std::string_view, 3> fens{{
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",
        "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
    }};
    const auto weights = std::make_shared<const koi::NnueNetwork>(network);
    koi::NnueWorker worker(weights);
    std::printf("{\"version\":6,\"hidden_units\":%u,\"l1_units\":%u,\"hidden_shift\":%u,"
                "\"l1_shift\":%u,\"output_shift\":%u,\"positions\":[",
                unsigned(network.manifest.layer_sizes[1]), unsigned(l1_units),
                unsigned(network.hidden_shift), unsigned(network.l1_shift),
                unsigned(network.output_shift));
    bool first = true;
    for (const std::string_view fen : fens) {
        const koi::GameState state = require_state(fen);
        const koi::EvaluationFeatures features =
            koi::EvaluationFeatureExtractor::extract(state);
        const koi::Color mover = features.position.side_to_move;
        const koi::NnueSparseFeaturesV5 own =
            koi::EvaluationFeatureExtractor::encode_sparse_v5(features, mover);
        const koi::NnueSparseFeaturesV5 opp =
            koi::EvaluationFeatureExtractor::encode_sparse_v5(features, koi::opposite(mover));
        const int score = worker.evaluate(features, mover);
        std::printf("%s{\"fen\":\"%s\",\"score\":%d,\"own\":[", first ? "" : ",",
                    std::string(fen).c_str(), score);
        first = false;
        for (std::size_t index = 0; index < own.count; ++index) {
            std::printf("%s%u", index == 0 ? "" : ",", unsigned(own.indices[index]));
        }
        std::printf("],\"opp\":[");
        for (std::size_t index = 0; index < opp.count; ++index) {
            std::printf("%s%u", index == 0 ? "" : ",", unsigned(opp.indices[index]));
        }
        std::printf("]}");
    }
    std::printf("]}\n");
}

void test_constexpr_nnue_kernel_helpers() {
    constexpr auto verify = []() constexpr -> bool {
        if (koi::detail::clamp_score(42) != 42 ||
            koi::detail::clamp_score(static_cast<std::int64_t>(std::numeric_limits<int>::max()) + 99) !=
                std::numeric_limits<int>::max() ||
            koi::detail::clamp_score(static_cast<std::int64_t>(std::numeric_limits<int>::min()) - 99) !=
                std::numeric_limits<int>::min()) {
            return false;
        }

        const std::array<std::int32_t, 8> own_psqt{0, 2 * koi::kKoiNnuePsqtQuantScale * 15, 0, 0, 0, 0, 0, 0};
        const std::array<std::int32_t, 8> opp_psqt{0, 2 * koi::kKoiNnuePsqtQuantScale * 5, 0, 0, 0, 0, 0, 0};
        if (koi::detail::apply_psqt_score(25, own_psqt.data(), opp_psqt.data(), 1U) != 35) {
            return false;
        }

        const std::array<std::int32_t, 2> c_vals{255, 64};
        std::array<std::int8_t, 4> l2_in{};
        koi::detail::build_v11_dual_l2_inputs(2U, 255U, c_vals.data(), l2_in.data());
        if (l2_in[0] != 127 || l2_in[1] != 8 || l2_in[2] != 127 || l2_in[3] != 31) {
            return false;
        }

        const std::array<std::int32_t, 4> raw_sums{-10, 0, 64, 999};
        std::array<std::int16_t, 4> clipped{};
        koi::detail::fill_v5_activations(raw_sums, clipped);
        if (clipped[0] != 0 || clipped[1] != 0 || clipped[2] != 64 ||
            clipped[3] != koi::kKoiNnueClippedReluMaximum) {
            return false;
        }

        const std::array<std::int16_t, 4> own_act{0, 10, 64, 127};
        const std::array<std::int16_t, 4> opp_act{5, 20, 32, 100};
        std::array<std::int16_t, 4> pairs{};
        std::array<std::int16_t, 4> diff{};
        koi::detail::compute_cross_pair_products(own_act, opp_act, pairs);
        koi::detail::compute_activation_diff(own_act, opp_act, diff);
        return pairs[0] == 0 && pairs[1] == 200 && pairs[2] == 2048 && pairs[3] == 12700 &&
            diff[0] == -5 && diff[1] == -10 && diff[2] == 32 && diff[3] == 27 &&
            koi::detail::activate_qa255_qb64_scalar(-5) == 0 &&
            koi::detail::activate_qa255_qb64_scalar(0) == 0 &&
            koi::detail::activate_qa255_qb64_scalar(31) == 0 &&
            koi::detail::activate_qa255_qb64_scalar(32) == 1 &&
            koi::detail::activate_qa255_qb64_scalar(8128) == 254 &&
            koi::detail::activate_qa255_qb64_scalar(8129) == 255 &&
            koi::detail::activate_qa255_qb64_scalar(100000) == 255;
    };

    static_assert(verify());
    require(verify(), "constexpr NNUE kernel helpers must agree at compile time and runtime");
}

int main(int argc, char** argv) {
    if (argc > 2 && argv[1] != nullptr &&
        std::string_view(argv[1]) == "--emit-v4-fixture") {
        emit_v4_fixture(std::filesystem::path(argv[2]));
        return 0;
    }
    if (argc > 2 && argv[1] != nullptr &&
        std::string_view(argv[1]) == "--emit-v5-fixture") {
        emit_v5_fixture(std::filesystem::path(argv[2]));
        return 0;
    }
    if (argc > 2 && argv[1] != nullptr &&
        std::string_view(argv[1]) == "--emit-v6-fixture") {
        emit_v6_fixture(std::filesystem::path(argv[2]));
        return 0;
    }
    for (int index = 1; index < argc; ++index) {
        if (argv[index] == nullptr) {
            continue;
        }
        const std::string_view arg(argv[index]);
        if (arg == "--list" || arg == "--quiet" || arg == "-q" ||
            arg.starts_with("--filter=") || arg.starts_with("--shard=")) {
            continue;
        }
        external_container_path = std::filesystem::path(arg);
        break;
    }

    const std::vector<koi::test::TestCase> tests{
        {"NNUE container", test_container_round_trip_and_validation},
        {"NNUE v8 halfka container", test_v8_halfka_container_round_trip},
        {"NNUE v8 layout validation", test_v8_container_rejects_layout_mismatch},
        {"NNUE layer shape", test_container_rejects_nonstandard_layer_shape},
        {"NNUE network required", test_malformed_or_absent_network_requires_a_network},
        {"NNUE worker isolation", test_workers_keep_immutable_weights_and_private_accumulators},
        {"NNUE v2 features", test_v2_feature_vector_has_stable_king_and_pawn_context},
        {"NNUE v2 container", test_v2_container_round_trip_is_deterministic},
        {"NNUE v2 validation", test_v2_manifest_validation_rejects_mismatches},
        {"NNUE v2 inference", test_v2_golden_vector_and_inference_paths},
        {"NNUE AVX2 wide accumulation", test_avx2_compatible_path_preserves_wide_accumulation},
        {"NNUE invalid worker guard", test_invalid_network_does_not_allocate_worker_accumulators},
        {"NNUE v3 shifts", test_v3_shift_explicit_inference_and_container},
        {"NNUE v4 golden score", test_v4_golden_pair_product_score},
        {"NNUE v4 reference", test_v4_scalar_matches_independent_reference},
        {"NNUE v4 path parity", test_v4_inference_paths_agree_on_random_weights},
        {"NNUE v4 piece bucket", test_v4_piece_count_bucket_selects_the_head},
        {"NNUE v4 wide accumulation", test_v4_wide_accumulation_preserves_clipping},
        {"NNUE v4 container", test_v4_container_round_trip_and_validation},
        {"NNUE v4 validation", test_v4_manifest_validation_rejects_mismatches},
        {"NNUE v4 corruption", test_v4_container_rejects_corruption_and_legacy_versions},
        {"NNUE v4 incremental walk", test_v4_incremental_matches_full_recompute},
        {"NNUE v4 incremental king bucket", test_v4_incremental_handles_king_bucket_crossing},
        {"NNUE v4 incremental recovery", test_v4_incremental_recovers_from_skipped_hooks},
        {"NNUE v4 incremental special moves", test_v4_incremental_scripted_special_moves},
        {"NNUE v4 incremental wide deltas", test_v4_incremental_wide_accumulation_deltas},
        {"NNUE v5 incremental walk", test_v5_incremental_matches_full_recompute},
        {"NNUE v5 incremental king bucket", test_v5_incremental_handles_king_bucket_crossing},
        {"NNUE v5 incremental recovery", test_v5_incremental_recovers_from_skipped_hooks},
        {"NNUE v5 incremental special moves", test_v5_incremental_scripted_special_moves},
        {"NNUE v5 incremental wide deltas", test_v5_incremental_wide_accumulation_deltas},
        {"NNUE v5 container", test_v5_container_round_trip_and_validation},
        {"NNUE v5 validation", test_v5_manifest_validation_rejects_mismatches},
        {"NNUE v5 corruption", test_v5_container_rejects_corruption},
        {"NNUE v5 reference", test_v5_scalar_matches_independent_reference},
        {"NNUE v5 path parity", test_v5_inference_paths_agree_on_random_weights},
        {"NNUE v5 golden score", test_v5_golden_score},
        {"NNUE v6 incremental walk", test_v6_incremental_matches_full_recompute},
        {"NNUE v6 incremental king bucket", test_v6_incremental_handles_king_bucket_crossing},
        {"NNUE v6 incremental recovery", test_v6_incremental_recovers_from_skipped_hooks},
        {"NNUE v6 incremental special moves", test_v6_incremental_scripted_special_moves},
        {"NNUE v6 incremental wide deltas", test_v6_incremental_wide_accumulation_deltas},
        {"NNUE v6 container", test_v6_container_round_trip_and_validation},
        {"NNUE v6 validation", test_v6_manifest_validation_rejects_mismatches},
        {"NNUE v6 corruption", test_v6_container_rejects_corruption},
        {"NNUE v6 reference", test_v6_scalar_matches_independent_reference},
        {"NNUE v6 path parity", test_v6_inference_paths_agree_on_random_weights},
        {"NNUE v6 golden score", test_v6_golden_score},
        {"NNUE v6 diff channel", test_v6_diff_channel_is_applied},
        {"NNUE v6 split head", test_v6_split_diff_shift_matches_independent_reference},
        {"NNUE v2 shifts rejected", test_v1_v2_serialization_rejects_nonzero_shifts},
        {"NNUE invalid network unusable", test_invalid_in_memory_network_is_unusable},
        {"NNUE one-shot stateless", test_one_shot_evaluation_matches_stateless_inference},
        {"NNUE v4 dual perspective", test_v4_dual_round_trip_and_incremental_parity},
        {"external NNUE container", test_external_v2_container},
        {"NNUE auto discovery", test_nnue_auto_discovery_prefers_bundled_layout},
        {"NNUE v4 hidden=34 int16-safe and extreme bias Finny parity",
         test_v4_non_multiple_hidden_int16_safe_and_extreme_bias_finny_parity},
        {"NNUE v4 same-sign extreme bias disables int16",
         test_v4_same_sign_weights_with_out_of_range_bias_disables_int16},
        {"NNUE v9 container round trip and validation",
         test_v9_container_round_trip_and_validation},
        {"NNUE v9 horizontal mirror invariance and reference",
         test_v9_horizontal_mirror_invariance_and_reference},
        {"NNUE v9 inference paths agree", test_v9_inference_paths_agree},
        {"NNUE v9 incremental and HM Finny parity",
         test_v9_incremental_and_hm_finny_parity},
        {"NNUE score-only parity and v9 lazy accumulator",
         test_evaluate_score_only_all_versions_and_v9_lazy_accumulator},
        {"NNUE v10 container round trip and validation",
         test_v10_container_round_trip_and_validation},
        {"NNUE v10 zero residual identity and mirror invariance",
         test_v10_zero_residual_identity_and_mirror_invariance},
        {"NNUE v10 inference paths agree", test_v10_inference_paths_agree},
        {"NNUE v10 incremental and HM Finny parity",
         test_v10_incremental_and_hm_finny_parity},
        {"NNUE v11 container round trip and validation",
         test_v11_container_round_trip_and_validation},
        {"NNUE v11 zero residual identity and mirror invariance",
         test_v11_zero_residual_identity_and_mirror_invariance},
        {"NNUE v11 inference paths agree", test_v11_inference_paths_agree},
        {"NNUE v11 incremental and HM Finny parity",
         test_v11_incremental_and_hm_finny_parity},
        {"NNUE v11 wide-hidden Finny and fused delta tile parity",
         test_v11_wide_hidden_finny_and_fused_delta_tile_parity},
        {"NNUE v12 container round trip and validation",
         test_v12_container_round_trip_and_validation},
        {"NNUE v12 pairwise identity and mirror invariance",
         test_v12_pairwise_identity_and_mirror_invariance},
        {"NNUE v12 inference paths agree", test_v12_inference_paths_agree},
        {"NNUE v12 incremental and HM Finny parity",
         test_v12_incremental_and_hm_finny_parity},
        {"NNUE v13 container round trip and validation",
         test_v13_container_round_trip_and_validation},
        {"NNUE v13 zero PSQT identity and mirror invariance",
         test_v13_zero_psqt_identity_and_mirror_invariance},
        {"NNUE v13 inference paths agree", test_v13_inference_paths_agree},
        {"NNUE v13 incremental and HM Finny parity",
         test_v13_incremental_and_hm_finny_parity},
        {"NNUE v14 container round trip and validation",
         test_v14_container_round_trip_and_validation},
        {"NNUE v14 HM10 warmstart identity and mirror invariance",
         test_v14_hm10_warmstart_identity_and_mirror_invariance},
        {"NNUE v14 inference paths agree", test_v14_inference_paths_agree},
        {"NNUE v14 incremental and HM32 Finny parity",
         test_v14_incremental_and_hm32_finny_parity},
        {"NNUE fused int32 delta single-clamp boundary",
         test_fused_int32_delta_single_clamp_boundary},
        {"NNUE worker prepare_new_search Finny reuse parity",
         test_nnue_worker_prepare_new_search_finny_reuse_parity},
        {"NNUE v11/v14 int16 overflow fallback and v9..v14 serialize roundtrip",
         test_v11_v14_int16_overflow_fallback_and_serialize_byte_identity},
        {"NNUE v11/v13/v14 concurrent workers bit-identical",
         test_v11_v13_v14_concurrent_workers_are_bit_identical},
        {"NNUE manifest version, layout, and v8 formatting contracts",
         test_nnue_manifest_version_layout_and_formatting_contracts},
        {"NNUE loader derived safety caches and hidden_bias_16",
         test_loader_derived_safety_caches_and_hidden_bias_16},
        {"NNUE wide residual and pairwise L1/L2 SIMD parity",
         test_wide_residual_and_pairwise_l1_l2_simd_parity},
        {"NNUE constexpr kernel helpers",
         test_constexpr_nnue_kernel_helpers},
    };
    return koi::test::run_tests(tests, argc, argv);
}
