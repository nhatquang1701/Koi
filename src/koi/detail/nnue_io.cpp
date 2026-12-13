#include "koi/detail/env_var.hpp"
#include "koi/detail/nnue_manifest.hpp"
#include "koi/detail/sha256.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <ios>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace koi {
namespace {

constexpr std::size_t kContainerHeaderBytes = 72;

// The largest supported container is a v5/v6 payload of 36864 inputs x 1536
// hidden int16 weights plus the L1 matrices (about 113 MiB); 256 MiB leaves
// room for a future wider hidden layer while keeping a corrupt, truncated, or
// hostile EvalFile from requesting an unbounded allocation before any
// validation runs.
constexpr std::uintmax_t kMaximumNetworkBytes = 256ull * 1024ull * 1024ull;

NnueError make_error(NnueErrorCode code, std::string message) {
    return NnueError{code, std::move(message)};
}

using detail::sha256;

template <typename Integer>
void append_little_endian(std::vector<std::uint8_t>& output, Integer value) {
    using Unsigned = std::make_unsigned_t<Integer>;
    const Unsigned unsigned_value = static_cast<Unsigned>(value);
    for (std::size_t shift = 0; shift < sizeof(Integer); ++shift) {
        output.push_back(static_cast<std::uint8_t>(unsigned_value >> (shift * 8U)));
    }
}

template <typename Integer>
[[nodiscard]] constexpr bool read_little_endian(std::span<const std::uint8_t> bytes,
                                                std::size_t& offset, Integer& value) noexcept {
    if (offset > bytes.size() || bytes.size() - offset < sizeof(Integer)) {
        return false;
    }
    using Unsigned = std::make_unsigned_t<Integer>;
    Unsigned assembled = 0;
    for (std::size_t shift = 0; shift < sizeof(Integer); ++shift) {
        assembled |= static_cast<Unsigned>(bytes[offset++]) << (shift * 8U);
    }
    value = static_cast<Integer>(assembled);
    return true;
}

static_assert([]() constexpr -> bool {
    constexpr std::array<std::uint8_t, 6> bytes{0x34U, 0x12U, 0xFEU, 0xFFU, 0x01U, 0x00U};
    std::size_t offset = 0;
    std::uint16_t u16 = 0;
    std::int16_t i16 = 0;
    std::uint32_t truncated = 0;
    return read_little_endian(bytes, offset, u16) && u16 == 0x1234U && offset == 2U &&
        read_little_endian(bytes, offset, i16) && i16 == -2 && offset == 4U &&
        !read_little_endian(bytes, offset, truncated) && offset == 4U;
}());

template <typename Integer>
void append_little_endian_span(std::vector<std::uint8_t>& output,
                               const std::span<const Integer> values) {
    if (values.empty()) {
        return;
    }
    if constexpr (std::endian::native == std::endian::little) {
        const auto* raw = reinterpret_cast<const std::uint8_t*>(values.data());
        output.insert(output.end(), raw, raw + values.size_bytes());
    } else {
        for (const Integer value : values) {
            append_little_endian(output, value);
        }
    }
}

template <typename Integer>
[[nodiscard]] bool read_little_endian_span(std::span<const std::uint8_t> bytes,
                                         std::size_t& offset,
                                         const std::span<Integer> destination) noexcept {
    if (destination.empty()) {
        return true;
    }
    if (offset > bytes.size() || bytes.size() - offset < destination.size_bytes()) {
        return false;
    }
    if constexpr (std::endian::native == std::endian::little) {
        std::memcpy(destination.data(), bytes.data() + offset, destination.size_bytes());
        offset += destination.size_bytes();
        return true;
    } else {
        for (Integer& value : destination) {
            if (!read_little_endian(bytes, offset, value)) {
                return false;
            }
        }
        return true;
    }
}

[[nodiscard]] NnueError invalid_file_size_error() {
    return make_error(NnueErrorCode::invalid_file_size, "NNUE container size does not match its manifest");
}

[[nodiscard]] std::optional<NnueError> validate_serialize_metadata(const NnueNetwork& network) {
    if (const auto error = detail::validate_nnue_manifest(network.manifest); error.has_value()) {
        return error;
    }
    if (network.manifest.version < kKoiNnuePerspectiveV3FormatVersion &&
        (network.hidden_shift != 0 || network.bottleneck_shift != 0 ||
         network.output_shift != 0)) {
        return make_error(NnueErrorCode::malformed_manifest,
                          "NNUE v1/v2 containers cannot carry nonzero shifts");
    }
    if (detail::uses_halfka_hm_v2(network.manifest)) {
        if (network.qa == 0 || network.qb == 0 ||
            network.eval_scale == 0 || network.eval_scale > kKoiNnueMaximumEvalScale ||
            network.hidden_shift != 0 || network.bottleneck_shift != 0 ||
            network.output_shift != 0 || network.l1_shift != 0 || network.l1_diff_shift != 0) {
            return make_error(
                NnueErrorCode::malformed_manifest,
                "NNUE v9..v14 must carry valid qa/qb/eval_scale and zero shift fields");
        }
    } else if (detail::uses_halfka_threat_features(network.manifest)) {
        if (network.hidden_shift > kKoiNnueMaximumShift ||
            network.output_shift > kKoiNnueMaximumShift ||
            network.l1_shift > kKoiNnueMaximumShift ||
            network.l1_diff_shift > kKoiNnueMaximumShift ||
            network.bottleneck_shift != 0) {
            return make_error(NnueErrorCode::malformed_manifest,
                              "NNUE v5/v6 shift is out of range");
        }
        // The v6 split shift packs into the byte v5 reserved, so a v5 network
        // must leave it at zero.
        if (!detail::is_halfka_threat_v6(network.manifest) &&
            !detail::is_halfka_threat_v8(network.manifest) && network.l1_diff_shift != 0) {
            return make_error(NnueErrorCode::malformed_manifest,
                              "NNUE v5 containers cannot carry a diff shift");
        }
    } else if (detail::is_halfka_king_bucket_v1(network.manifest)) {
        if (network.hidden_shift > kKoiNnueMaximumShift ||
            network.output_shift > kKoiNnueMaximumShift ||
            network.bottleneck_shift != 0) {
            return make_error(NnueErrorCode::malformed_manifest,
                              "NNUE v4 shift is out of range");
        }
    } else if (network.manifest.version >= kKoiNnuePerspectiveV3FormatVersion &&
               (network.hidden_shift > kKoiNnueMaximumShift ||
                network.bottleneck_shift > kKoiNnueMaximumShift ||
                network.output_shift > kKoiNnueMaximumShift)) {
        return make_error(NnueErrorCode::malformed_manifest,
                          "NNUE v3 shift is out of range");
    }
    if (network.manifest.feature_set.size() > std::numeric_limits<std::uint16_t>::max() ||
        network.manifest.quantization.size() > std::numeric_limits<std::uint16_t>::max()) {
        return make_error(NnueErrorCode::malformed_manifest, "NNUE feature-set name is too long");
    }
    return std::nullopt;
}

[[nodiscard]] std::vector<std::uint8_t> encode_nnue_payload(const NnueNetwork& network,
                                                            const std::size_t expected_size) {
    std::vector<std::uint8_t> payload;
    payload.reserve(expected_size);
    append_little_endian_span<std::int16_t>(payload, network.feature_weights);
    append_little_endian_span<std::int32_t>(payload, network.hidden_bias);
    if (detail::uses_halfka_threat_features(network.manifest)) {
        append_little_endian_span<std::int8_t>(payload, network.l1_weights);
        append_little_endian_span<std::int8_t>(payload, network.l1_diff_weights);
        append_little_endian_span<std::int32_t>(payload, network.l1_bias);
    }
    append_little_endian_span<std::int8_t>(payload, network.bottleneck_weights);
    append_little_endian_span<std::int32_t>(payload, network.bottleneck_bias);
    if (detail::uses_halfka_hm_residual(network.manifest)) {
        append_little_endian_span<std::int8_t>(payload, network.l1_weights);
        append_little_endian_span<std::int32_t>(payload, network.l1_bias);
        append_little_endian_span<std::int16_t>(payload, network.res_out_weights);
        if (detail::uses_halfka_hm_v11_l2(network.manifest)) {
            append_little_endian_span<std::int8_t>(payload, network.l2_weights);
            append_little_endian_span<std::int32_t>(payload, network.l2_bias);
            append_little_endian_span<std::int16_t>(payload, network.res2_out_weights);
        }
        if (detail::uses_halfka_hm_psqt(network.manifest)) {
            append_little_endian_span<std::int16_t>(payload, network.psqt_weights);
        }
    } else if (!detail::is_halfka_king_bucket_v1(network.manifest) &&
               !detail::uses_halfka_threat_features(network.manifest) &&
               !detail::is_halfka_hm_v9(network.manifest)) {
        append_little_endian_span<std::int8_t>(payload, network.output_weights);
        append_little_endian(payload, network.output_bias);
    }
    return payload;
}

void append_nnue_scale_header(std::vector<std::uint8_t>& container, const NnueNetwork& network) {
    if (detail::uses_halfka_hm_v2(network.manifest)) {
        container.push_back(network.qa);
        container.push_back(network.qb);
        append_little_endian(container, network.eval_scale);
    } else if (detail::uses_halfka_threat_features(network.manifest)) {
        container.push_back(network.hidden_shift);
        container.push_back(network.output_shift);
        container.push_back(network.l1_shift);
        // The byte v5 reserved carries the v6 split pair/diff shift (zero
        // keeps the legacy combined head); validation pins it to zero for v5.
        container.push_back(network.l1_diff_shift);
    } else if (detail::is_halfka_king_bucket_v1(network.manifest)) {
        container.push_back(network.hidden_shift);
        container.push_back(network.output_shift);
        container.push_back(0);
        container.push_back(0);
    } else if (network.manifest.version >= kKoiNnuePerspectiveV3FormatVersion) {
        container.push_back(network.hidden_shift);
        container.push_back(network.bottleneck_shift);
        container.push_back(network.output_shift);
        container.push_back(0);
    }
}

} // namespace

std::expected<std::vector<std::uint8_t>, NnueError> NnueLoader::serialize(
    const NnueNetwork& network) {
    if (const auto error = validate_serialize_metadata(network); error.has_value()) {
        return std::unexpected(*error);
    }
    const auto expected_payload_size = detail::payload_size_for(network.manifest);
    if (!expected_payload_size.has_value() || !detail::nnue_arrays_match_manifest(network)) {
        return std::unexpected(make_error(
            NnueErrorCode::invalid_dimensions, "NNUE weight arrays do not match the manifest"));
    }

    const std::vector<std::uint8_t> payload = encode_nnue_payload(network, *expected_payload_size);
    if (payload.size() != *expected_payload_size) {
        return std::unexpected(invalid_file_size_error());
    }
    const auto checksum = sha256(payload);

    std::vector<std::uint8_t> container;
    container.reserve(kContainerHeaderBytes + network.manifest.quantization.size() +
                      network.manifest.feature_set.size() + payload.size());
    container.insert(container.end(), kKoiNnueMagic.begin(), kKoiNnueMagic.end());
    append_little_endian(container, network.manifest.version);
    for (const std::uint32_t layer_size : network.manifest.layer_sizes) {
        append_little_endian(container, layer_size);
    }
    append_nnue_scale_header(container, network);
    append_little_endian(container, static_cast<std::uint16_t>(network.manifest.quantization.size()));
    append_little_endian(container, static_cast<std::uint16_t>(network.manifest.feature_set.size()));
    append_little_endian(container, static_cast<std::uint64_t>(payload.size()));
    container.insert(container.end(), checksum.begin(), checksum.end());
    container.insert(container.end(), network.manifest.quantization.begin(), network.manifest.quantization.end());
    container.insert(container.end(), network.manifest.feature_set.begin(), network.manifest.feature_set.end());
    container.insert(container.end(), payload.begin(), payload.end());
    return container;
}

namespace {

struct NnueScaleMetadata {
    std::uint8_t hidden_shift = 0;
    std::uint8_t bottleneck_shift = 0;
    std::uint8_t output_shift = 0;
    std::uint8_t l1_shift = 0;
    std::uint8_t l1_diff_shift = 0;
    std::uint8_t qa = 0;
    std::uint8_t qb = 0;
    std::uint16_t eval_scale = 0;
};

[[nodiscard]] std::expected<NnueScaleMetadata, NnueError> parse_scale_metadata(
    const std::span<const std::uint8_t> container, std::size_t& offset,
    const NnueManifest& manifest) {
    NnueScaleMetadata meta;
    if (detail::uses_halfka_hm_v2(manifest)) {
        if (container.size() - offset < 4) {
            return std::unexpected(make_error(NnueErrorCode::malformed_manifest,
                                              "NNUE v9..v14 scale metadata is truncated"));
        }
        meta.qa = container[offset++];
        meta.qb = container[offset++];
        if (!read_little_endian(container, offset, meta.eval_scale) ||
            meta.qa == 0 || meta.qb == 0 || meta.eval_scale == 0 ||
            meta.eval_scale > kKoiNnueMaximumEvalScale) {
            return std::unexpected(make_error(NnueErrorCode::malformed_manifest,
                                              "NNUE v9..v14 qa/qb/eval_scale is invalid"));
        }
        return meta;
    }
    if (detail::uses_halfka_threat_features(manifest)) {
        if (container.size() - offset < 4) {
            return std::unexpected(make_error(NnueErrorCode::malformed_manifest,
                                              "NNUE v5/v6 scale metadata is truncated"));
        }
        meta.hidden_shift = container[offset++];
        meta.output_shift = container[offset++];
        meta.l1_shift = container[offset++];
        const std::uint8_t diff_or_reserved = container[offset++];
        if (detail::is_halfka_threat_v6(manifest) || detail::is_halfka_threat_v8(manifest)) {
            // v6/v8 pack the split pair/diff shift into the byte v5 reserved;
            // zero keeps the legacy combined interpretation.
            meta.l1_diff_shift = diff_or_reserved;
        } else if (diff_or_reserved != 0) {
            return std::unexpected(make_error(NnueErrorCode::malformed_manifest,
                                              "NNUE v5 reserved header byte must be zero"));
        }
        if (meta.hidden_shift > kKoiNnueMaximumShift ||
            meta.output_shift > kKoiNnueMaximumShift ||
            meta.l1_shift > kKoiNnueMaximumShift ||
            meta.l1_diff_shift > kKoiNnueMaximumShift) {
            return std::unexpected(make_error(NnueErrorCode::malformed_manifest,
                                              "NNUE v5/v6 shift is out of range"));
        }
        return meta;
    }
    if (detail::is_halfka_king_bucket_v1(manifest)) {
        if (container.size() - offset < 4) {
            return std::unexpected(make_error(NnueErrorCode::malformed_manifest,
                                              "NNUE v4 scale metadata is truncated"));
        }
        meta.hidden_shift = container[offset++];
        meta.output_shift = container[offset++];
        const std::uint8_t reserved_low = container[offset++];
        const std::uint8_t reserved_high = container[offset++];
        if (reserved_low != 0 || reserved_high != 0) {
            return std::unexpected(make_error(NnueErrorCode::malformed_manifest,
                                              "NNUE v4 reserved header bytes must be zero"));
        }
        if (meta.hidden_shift > kKoiNnueMaximumShift ||
            meta.output_shift > kKoiNnueMaximumShift) {
            return std::unexpected(make_error(NnueErrorCode::malformed_manifest,
                                              "NNUE v4 shift is out of range"));
        }
        return meta;
    }
    if (manifest.version == kKoiNnuePerspectiveV3FormatVersion) {
        if (container.size() - offset < 4) {
            return std::unexpected(make_error(NnueErrorCode::malformed_manifest,
                                              "NNUE v3 scale metadata is truncated"));
        }
        meta.hidden_shift = container[offset++];
        meta.bottleneck_shift = container[offset++];
        meta.output_shift = container[offset++];
        const std::uint8_t reserved = container[offset++];
        if (reserved != 0) {
            return std::unexpected(make_error(NnueErrorCode::malformed_manifest,
                                              "NNUE v3 reserved header byte must be zero"));
        }
        if (meta.hidden_shift > kKoiNnueMaximumShift ||
            meta.bottleneck_shift > kKoiNnueMaximumShift ||
            meta.output_shift > kKoiNnueMaximumShift) {
            return std::unexpected(make_error(NnueErrorCode::malformed_manifest,
                                              "NNUE v3 shift is out of range"));
        }
    }
    return meta;
}

template <typename T>
[[nodiscard]] bool read_payload_vector(
    const std::span<const std::uint8_t> payload, std::size_t& payload_offset,
    std::vector<T>& destination, const std::size_t count) {
    destination.resize(count);
    return read_little_endian_span<T>(payload, payload_offset, destination);
}

// Reorders row-major int8 weights [buckets][rows][cols] into 4-byte column
// chunks [buckets][cols/4][rows][4] for ARM64 SDOT / SIMD dot-product kernels.
void transpose_sdot_4byte_chunks(
    const std::vector<std::int8_t>& source, const std::size_t buckets,
    const std::size_t rows, const std::size_t cols,
    std::vector<std::int8_t>& transposed) {
    if ((cols & 3U) != 0U || rows == 0U) {
        return;
    }
    const std::size_t chunks = cols / 4U;
    transposed.resize(buckets * chunks * rows * 4U);
    for (std::size_t b = 0; b < buckets; ++b) {
        const std::int8_t* const src_b = source.data() + b * rows * cols;
        std::int8_t* const dst_b = transposed.data() + b * chunks * rows * 4U;
        for (std::size_t c = 0; c < chunks; ++c) {
            std::int8_t* const dst_c = dst_b + c * rows * 4U;
            const std::size_t col_offset = c * 4U;
            for (std::size_t u = 0; u < rows; ++u) {
                std::memcpy(dst_c + u * 4U, src_b + u * cols + col_offset, 4U);
            }
        }
    }
}

struct ParsedContainerHeader {
    NnueManifest manifest;
    NnueScaleMetadata scale;
    std::span<const std::uint8_t> payload;
};

[[nodiscard]] std::expected<ParsedContainerHeader, NnueError> parse_and_verify_container_header(
    const std::span<const std::uint8_t> container) {
    if (container.empty()) {
        return std::unexpected(make_error(NnueErrorCode::empty_container, "NNUE container is empty"));
    }
    if (container.size() < kContainerHeaderBytes) {
        return std::unexpected(invalid_file_size_error());
    }

    NnueManifest manifest;
    manifest.magic.assign(reinterpret_cast<const char*>(container.data()), kKoiNnueMagic.size());
    if (manifest.magic != kKoiNnueMagic) {
        return std::unexpected(
            make_error(NnueErrorCode::bad_magic, "NNUE container magic is not KOI-NNUE"));
    }
    std::size_t offset = kKoiNnueMagic.size();
    if (!read_little_endian(container, offset, manifest.version)) {
        return std::unexpected(make_error(NnueErrorCode::malformed_manifest, "NNUE manifest is truncated"));
    }
    if (!detail::is_supported_container_version(manifest.version)) {
        return std::unexpected(
            make_error(NnueErrorCode::unsupported_version, "unsupported Koi NNUE container version"));
    }
    for (std::uint32_t& layer_size : manifest.layer_sizes) {
        if (!read_little_endian(container, offset, layer_size)) {
            return std::unexpected(make_error(NnueErrorCode::malformed_manifest,
                                              "NNUE layer manifest is truncated"));
        }
    }

    auto scale = parse_scale_metadata(container, offset, manifest);
    if (!scale.has_value()) {
        return std::unexpected(scale.error());
    }

    std::uint16_t quantization_size = 0;
    std::uint16_t feature_set_size = 0;
    if (!read_little_endian(container, offset, quantization_size) ||
        !read_little_endian(container, offset, feature_set_size)) {
        return std::unexpected(make_error(NnueErrorCode::malformed_manifest,
                                          "NNUE feature-set length is truncated"));
    }
    if (!read_little_endian(container, offset, manifest.payload_size) ||
        container.size() - offset < manifest.network_sha256.size()) {
        return std::unexpected(make_error(NnueErrorCode::malformed_manifest,
                                          "NNUE checksum metadata is truncated"));
    }
    std::ranges::copy(container.subspan(offset, manifest.network_sha256.size()),
                      manifest.network_sha256.begin());
    offset += manifest.network_sha256.size();
    if (container.size() - offset < static_cast<std::size_t>(quantization_size) + feature_set_size) {
        return std::unexpected(invalid_file_size_error());
    }
    manifest.quantization.assign(
        reinterpret_cast<const char*>(container.data() + offset), quantization_size);
    offset += quantization_size;
    manifest.feature_set.assign(
        reinterpret_cast<const char*>(container.data() + offset), feature_set_size);
    offset += feature_set_size;

    if (const auto error = detail::validate_nnue_manifest(manifest); error.has_value()) {
        return std::unexpected(*error);
    }
    const auto expected_payload_size = detail::payload_size_for(manifest);
    if (!expected_payload_size.has_value() || manifest.payload_size != *expected_payload_size ||
        manifest.payload_size != container.size() - offset) {
        return std::unexpected(invalid_file_size_error());
    }
    const auto payload = container.subspan(offset, static_cast<std::size_t>(manifest.payload_size));
    if (sha256(payload) != manifest.network_sha256) {
        return std::unexpected(make_error(NnueErrorCode::checksum_mismatch,
                                          "NNUE payload checksum mismatch"));
    }
    return ParsedContainerHeader{std::move(manifest), *scale, payload};
}

[[nodiscard]] bool decode_residual_head_payload(
    const std::span<const std::uint8_t> payload, std::size_t& payload_offset,
    const detail::NnueTensorLayout& layout, NnueNetwork& network) {
    if (!read_payload_vector<std::int8_t>(
            payload, payload_offset, network.l1_weights, layout.l1_weights) ||
        !read_payload_vector<std::int32_t>(
            payload, payload_offset, network.l1_bias, layout.l1_bias) ||
        !read_payload_vector<std::int16_t>(
            payload, payload_offset, network.res_out_weights, layout.res_out_weights)) {
        return false;
    }
    const bool has_v11_l2 = detail::uses_halfka_hm_v11_l2(network.manifest);
    if (has_v11_l2) {
        if (!read_payload_vector<std::int8_t>(
                payload, payload_offset, network.l2_weights, layout.l2_weights) ||
            !read_payload_vector<std::int32_t>(
                payload, payload_offset, network.l2_bias, layout.l2_bias) ||
            !read_payload_vector<std::int16_t>(
                payload, payload_offset, network.res2_out_weights, layout.res2_out_weights)) {
            return false;
        }
    }
    if (detail::uses_halfka_hm_psqt(network.manifest)) {
        if (!read_payload_vector<std::int16_t>(
                payload, payload_offset, network.psqt_weights, layout.psqt_weights)) {
            return false;
        }
    }
    const std::size_t output_units = network.manifest.layer_sizes[2];
    const std::size_t hm_head_inputs = detail::halfka_hm_head_inputs(network.manifest);
    const std::size_t l1_units = detail::halfka_hm_l1_units(network.manifest);
    transpose_sdot_4byte_chunks(
        network.l1_weights, output_units, l1_units, hm_head_inputs,
        network.l1_weights_transposed);
    if (has_v11_l2) {
        transpose_sdot_4byte_chunks(
            network.l2_weights, output_units, detail::halfka_v11_l2_units(network.manifest),
            2U * l1_units, network.l2_weights_transposed);
    }
    return true;
}

// Populates load-time overflow/int16 proofs and the narrowed int16 hidden bias
// copy in a single pass so evaluator/worker creation never rescans weights.
void populate_derived_network_caches(NnueNetwork& network) {
    bool overflow_safe = true;
    std::int64_t min_bias = std::numeric_limits<std::int64_t>::max();
    std::int64_t max_bias = std::numeric_limits<std::int64_t>::min();
    for (const std::int32_t bias : network.hidden_bias) {
        if (bias < -1'000'000'000 || bias > 1'000'000'000) {
            overflow_safe = false;
        }
        if (bias < min_bias) {
            min_bias = bias;
        }
        if (bias > max_bias) {
            max_bias = bias;
        }
    }

    bool int16_safe = false;
    if (!detail::uses_halfka_threat_features(network.manifest) &&
        !network.hidden_bias.empty() && !network.feature_weights.empty()) {
        std::int16_t min_w = std::numeric_limits<std::int16_t>::max();
        std::int16_t max_w = std::numeric_limits<std::int16_t>::min();
        for (const std::int16_t w : network.feature_weights) {
            if (w < min_w) {
                min_w = w;
            }
            if (w > max_w) {
                max_w = w;
            }
        }
        constexpr std::int64_t kMaxActivePlusDeltaTerms = 34;
        const std::int64_t min_delta_w = std::min<std::int16_t>(0, min_w);
        const std::int64_t max_delta_w = std::max<std::int16_t>(0, max_w);
        int16_safe = min_bias + kMaxActivePlusDeltaTerms * min_delta_w >=
                std::numeric_limits<std::int16_t>::min() &&
            max_bias + kMaxActivePlusDeltaTerms * max_delta_w <=
                std::numeric_limits<std::int16_t>::max();
    }

    network.derived_safety_known = true;
    network.overflow_safe = overflow_safe;
    network.int16_accumulator_safe = int16_safe;
    if (int16_safe) {
        network.hidden_bias_16.resize(network.hidden_bias.size());
        for (std::size_t i = 0; i < network.hidden_bias.size(); ++i) {
            network.hidden_bias_16[i] = static_cast<std::int16_t>(network.hidden_bias[i]);
        }
    } else {
        network.hidden_bias_16.clear();
    }
}

} // namespace

std::expected<NnueNetwork, NnueError> NnueLoader::load(
    const std::span<const std::uint8_t> container) {
    auto header = parse_and_verify_container_header(container);
    if (!header.has_value()) {
        return std::unexpected(header.error());
    }

    NnueNetwork network;
    network.manifest = std::move(header->manifest);
    network.hidden_shift = header->scale.hidden_shift;
    network.bottleneck_shift = header->scale.bottleneck_shift;
    network.output_shift = header->scale.output_shift;
    network.l1_shift = header->scale.l1_shift;
    network.l1_diff_shift = header->scale.l1_diff_shift;
    network.qa = header->scale.qa;
    network.qb = header->scale.qb;
    network.eval_scale = header->scale.eval_scale;

    const std::span<const std::uint8_t> payload = header->payload;
    const detail::NnueTensorLayout layout = detail::compute_tensor_layout(network.manifest);
    std::size_t payload_offset = 0;

    if (!read_payload_vector<std::int16_t>(
            payload, payload_offset, network.feature_weights, layout.feature_weights) ||
        !read_payload_vector<std::int32_t>(
            payload, payload_offset, network.hidden_bias, layout.hidden_bias)) {
        return std::unexpected(invalid_file_size_error());
    }
    if (detail::uses_halfka_threat_features(network.manifest)) {
        if (!read_payload_vector<std::int8_t>(
                payload, payload_offset, network.l1_weights, layout.l1_weights) ||
            (layout.l1_diff_weights > 0U && !read_payload_vector<std::int8_t>(
                payload, payload_offset, network.l1_diff_weights, layout.l1_diff_weights)) ||
            !read_payload_vector<std::int32_t>(
                payload, payload_offset, network.l1_bias, layout.l1_bias)) {
            return std::unexpected(invalid_file_size_error());
        }
    }
    if (!read_payload_vector<std::int8_t>(
            payload, payload_offset, network.bottleneck_weights, layout.bottleneck_weights) ||
        !read_payload_vector<std::int32_t>(
            payload, payload_offset, network.bottleneck_bias, layout.bottleneck_bias)) {
        return std::unexpected(invalid_file_size_error());
    }

    if (detail::uses_halfka_hm_residual(network.manifest)) {
        if (!decode_residual_head_payload(payload, payload_offset, layout, network)) {
            return std::unexpected(invalid_file_size_error());
        }
    } else if (layout.has_output_bias) {
        std::uint32_t output_bias = 0;
        if (!read_payload_vector<std::int8_t>(
                payload, payload_offset, network.output_weights, layout.output_weights) ||
            !read_little_endian(payload, payload_offset, output_bias)) {
            return std::unexpected(invalid_file_size_error());
        }
        network.output_bias = static_cast<std::int32_t>(output_bias);
    }

    if (payload_offset != payload.size()) {
        return std::unexpected(invalid_file_size_error());
    }
    populate_derived_network_caches(network);
    return network;
}

std::expected<NnueNetwork, NnueError> NnueLoader::load_file(const std::filesystem::path& path) {
    // Reject non-regular files before opening: opening a FIFO/named pipe for
    // reading can block indefinitely and would stall the whole UCI loop.
    std::error_code type_error;
    if (!std::filesystem::is_regular_file(path, type_error) || type_error) {
        return std::unexpected(make_error(NnueErrorCode::io_error,
                                          "NNUE container path is not a regular file"));
    }
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        return std::unexpected(make_error(NnueErrorCode::io_error, "unable to open NNUE container"));
    }
    const std::streampos end = input.tellg();
    if (end < 0 || static_cast<std::uintmax_t>(end) > std::numeric_limits<std::size_t>::max()) {
        return std::unexpected(make_error(NnueErrorCode::io_error, "unable to size NNUE container"));
    }
    if (static_cast<std::uintmax_t>(end) > kMaximumNetworkBytes) {
        // Reject before allocating: a bad EvalFile path (or a sparse file) must
        // not be able to exhaust memory from inside the UCI loop.
        return std::unexpected(make_error(NnueErrorCode::io_error,
                                          "NNUE container exceeds the 256 MiB limit"));
    }
    std::vector<std::uint8_t> bytes;
    try {
        bytes.resize(static_cast<std::size_t>(end));
    } catch (const std::exception&) {
        // Surface allocation failure as a load error so the caller can keep the
        // current evaluator instead of terminating on an escaping bad_alloc.
        return std::unexpected(make_error(NnueErrorCode::io_error,
                                          "unable to allocate memory for the NNUE container"));
    }
    input.seekg(0);
    if (!bytes.empty() && !input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
        return std::unexpected(make_error(NnueErrorCode::io_error, "unable to read NNUE container"));
    }
    return load(bytes);
}

std::optional<std::filesystem::path> discover_nnue_network(
    const std::filesystem::path& directory) {
    if (directory.empty()) {
        return std::nullopt;
    }
    if (const std::optional<std::string> disabled = detail::read_env_var("KOI_NNUE_AUTODETECT");
        disabled.has_value() && *disabled == "0") {
        return std::nullopt;
    }
    const auto regular_file = [](const std::filesystem::path& path) {
        std::error_code error;
        const bool file = std::filesystem::is_regular_file(path, error);
        return file && !error;
    };
    const std::filesystem::path nnue_directory = directory / "nnue";
    const std::array<std::filesystem::path, 2> preferred{
        directory / "koi.nnue", nnue_directory / "koi.nnue"};
    for (const std::filesystem::path& candidate : preferred) {
        if (regular_file(candidate)) {
            return candidate;
        }
    }
    const auto has_nnue_extension = [](const std::filesystem::path& path) noexcept {
        const auto ext = path.extension().native();
        constexpr std::string_view kExpected = ".nnue";
        if (ext.size() != kExpected.size()) {
            return false;
        }
        for (std::size_t i = 0; i < kExpected.size(); ++i) {
            const auto code = static_cast<std::uint32_t>(ext[i]);
            if (code > 0x7FU) {
                return false;
            }
            const char ch = static_cast<char>(code);
            const char lower = (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch + ('a' - 'A')) : ch;
            if (lower != kExpected[i]) {
                return false;
            }
        }
        return true;
    };
    const auto single_network = [&regular_file, &has_nnue_extension](
                                    const std::filesystem::path& search)
        -> std::optional<std::filesystem::path> {
        std::error_code error;
        std::optional<std::filesystem::path> found;
        for (std::filesystem::directory_iterator it(search, error), end;
             !error && it != end; it.increment(error)) {
            const std::filesystem::path& path = it->path();
            if (!has_nnue_extension(path) || !regular_file(path)) {
                continue;
            }
            if (found.has_value()) {
                return std::nullopt;  // ambiguous: never guess between networks
            }
            found = path;
        }
        return found;
    };
    if (auto found = single_network(directory)) {
        return found;
    }
    return single_network(nnue_directory);
}

EvaluatorSelection make_evaluator(std::optional<std::filesystem::path> nnue_path) {
    EvaluatorSelection selection;
    // NNUE is the default boot evaluator (`KOI_EVALUATOR=hce` / `EvalMode=hce`
    // select ClassicalEvaluator separately). Missing or rejected network files
    // leave `evaluator` null so the caller reports the failure explicitly.
    if (!nnue_path.has_value()) {
        selection.nnue_error = NnueError{NnueErrorCode::malformed_manifest,
                                          "no network path given"};
        return selection;
    }

    const auto loaded = NnueLoader::load_file(*nnue_path);
    if (!loaded.has_value()) {
        selection.nnue_error = loaded.error();
        return selection;
    }
    const auto network = std::make_shared<const NnueNetwork>(std::move(*loaded));
    selection.evaluator = std::make_shared<NnueEvaluator>(network);
    selection.nnue_enabled = true;
    return selection;
}

} // namespace koi
