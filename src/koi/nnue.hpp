#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "koi/evaluation_features.hpp"
#include "koi/evaluator.hpp"

namespace koi {

inline constexpr std::string_view kKoiNnueMagic = "KOI-NNUE";
inline constexpr std::uint32_t kKoiNnueFormatVersion = 2;
// Version 3 keeps the v2 tensor layout but stores explicit fixed-point shifts
// (hidden, bottleneck, output) in the header.  Trained models whose weight
// magnitudes are far from the activation range can then be quantized without
// collapsing to zero, which the single-scale v2 chain cannot avoid.
inline constexpr std::uint32_t kKoiNnuePerspectiveV3FormatVersion = 3;
// Version 4 replaces the 960-input piece-square features with
// halfka-king-bucket-v1 (9216 inputs), CReLU pair products, and eight
// piece-count output buckets.  It keeps the explicit fixed-point shift idea
// from v3 but stores only the first-layer and output shifts.
inline constexpr std::uint32_t kKoiNnueHalfkaKingBucketV1FormatVersion = 4;
// Version 5 adds the threat-pairs-v1 feature group (36864 inputs total) and a
// two-layer integer head: the two perspective accumulators are paired cross-
// wise, one hidden CReLU layer of `l1_units` units follows, and the eight
// piece-count buckets finish the chain.  It stores three explicit shifts
// (hidden metadata, L1, output) in the same 76-byte header skeleton.
inline constexpr std::uint32_t kKoiNnueHalfkaThreatV5FormatVersion = 5;
// Version 6 keeps the v5 feature set, header skeleton, and incremental path,
// but makes the L1 stage antisymmetric: alongside the cross-perspective pair
// products p[i] = own[i] * opp[i] it consumes the difference d[i] = own[i] -
// opp[i] through a second int8 matrix.  The payload therefore grows by
// l1_units * hidden_units bytes, placed directly after `l1_weights`.  The byte
// v5 reserved carries the separate diff-channel shift `l1_diff_shift` (0 keeps
// the legacy combined head) so the two channels can quantize independently.
inline constexpr std::uint32_t kKoiNnueHalfkaThreatV6FormatVersion = 6;
// Version 8 is a dispatch container: it carries either the v6 halfka+threat
// math (36864 inputs) or the v4 halfka-only layout (9216 inputs), and the CPU
// loader selects the math from the architecture word.
inline constexpr std::uint32_t kKoiNnueHalfkaThreatV8FormatVersion = 8;
// Version 9 uses halfka-hm-v2 (7680 inputs: 10 horizontally-mirrored king
// buckets), dual-perspective SCReLU (QA=255, QB=64, EVAL_SCALE=400 packed in
// header bytes 28..31), and 8 piece-count output buckets.
inline constexpr std::uint32_t kKoiNnueHalfkaHmV9FormatVersion = 9;
// Version 10 extends v9 (`halfka-hm-v2`, 7680 inputs, exact 2*H SCReLU linear
// skip) with a bucketed quantized non-linear residual head
// (`2*H SCReLU -> L1 SCReLU -> 1`, with L1 in [8, 128] divisible by 4, int8 L1
// weights, int32 L1 biases, and int16 residual output weights).
inline constexpr std::uint32_t kKoiNnueHalfkaHmV10FormatVersion = 10;
// Version 11 extends v10 with a second bucketed dual-activation residual layer
// (`L1 -> [SCReLU, CReLU] 2*L1 -> L2 SCReLU -> 1`, with `layer_sizes[3]`
// packing `(L2 << 16) | L1`, both in [8, 128] divisible by 4, int8 L2 weights,
// int32 L2 biases, and int16 L2 residual output weights).
inline constexpr std::uint32_t kKoiNnueHalfkaHmV11FormatVersion = 11;
// Version 12 keeps v11's `halfka-hm-v2` feature set and bucketed dual-L2
// residual head, but replaces per-neuron SCReLU (`2*H` head inputs) with
// pairwise clipped-ReLU multiplication (`a_i * a_{i + H/2}` per perspective,
// `H/2 * 2 = H` head inputs, `x_q = (a * b) >> 9` in `[0, 127]`).
inline constexpr std::uint32_t kKoiNnueHalfkaHmV12FormatVersion = 12;
// Version 13 extends v11 (`halfka-hm-v2`, 7680 inputs, dual-L2 residual head)
// with direct bucketed Piece-Square Table (PSQT) output weights: `7680 x 8`
// `int16` weights quantized at `kKoiNnuePsqtQuantScale` (`16` = 1/16 cp per
// unit), accumulated incrementally in `int32` per perspective and combined
// antisymmetrically as `(own_psqt[bucket] - opp_psqt[bucket]) / 32`.
inline constexpr std::uint32_t kKoiNnueHalfkaHmV13FormatVersion = 13;
inline constexpr std::int32_t kKoiNnuePsqtQuantScale = 16;
// Version 14 upgrades the v11 dual-L2 residual architecture from 10 king
// buckets (`halfka-hm-v2`, 7680 inputs) to 32 horizontally-mirrored king
// buckets (`halfka-hm32-v1`, 24576 inputs, one bucket per mirrored king
// square), reusing the exact v11 SCReLU + L1 + dual-activation L2 head.
inline constexpr std::uint32_t kKoiNnueHalfkaHm32V14FormatVersion = 14;
inline constexpr std::uint32_t kKoiNnueHalfkaKingBucketV1FeatureCount =
    static_cast<std::uint32_t>(kNnueHalfkaKingBucketV1FeatureCount);
inline constexpr std::uint32_t kKoiNnueHalfkaThreatV5FeatureCount =
    static_cast<std::uint32_t>(kNnueHalfkaThreatV5FeatureCount);
inline constexpr std::uint32_t kKoiNnueHalfkaHmV2FeatureCount =
    static_cast<std::uint32_t>(kNnueHalfkaHmV2FeatureCount);
inline constexpr std::uint32_t kKoiNnueHalfkaHm32V1FeatureCount =
    static_cast<std::uint32_t>(kNnueHalfkaHm32V1FeatureCount);
inline constexpr std::uint32_t kKoiNnueOutputBucketCount = 8;
inline constexpr std::uint32_t kKoiNnueMinimumHiddenUnits = 32;
inline constexpr std::uint32_t kKoiNnueMaximumHiddenUnits = 8192;
inline constexpr std::uint32_t kKoiNnueMinimumL1Units = 8;
inline constexpr std::uint32_t kKoiNnueMaximumL1Units = 128;
inline constexpr std::uint32_t kKoiNnueMinimumL2Units = 8;
inline constexpr std::uint32_t kKoiNnueMaximumL2Units = 128;
// Upper bound for every explicit fixed-point right shift stored in a v3/v4
// header.  Values beyond this cannot be expressed meaningfully by the integer
// pipelines the containers target.
inline constexpr std::uint8_t kKoiNnueMaximumShift = 20;
inline constexpr std::uint16_t kKoiNnueMaximumEvalScale = 4096;
inline constexpr std::string_view kKoiNnueHalfkaKingBucketV1FeatureSet =
    kNnueHalfkaKingBucketV1FeatureSet;
inline constexpr std::string_view kKoiNnueHalfkaThreatV5FeatureSet =
    kNnueHalfkaThreatV5FeatureSet;
inline constexpr std::string_view kKoiNnueHalfkaHmV2FeatureSet =
    kNnueHalfkaHmV2FeatureSet;
inline constexpr std::string_view kKoiNnueHalfkaHm32V1FeatureSet =
    kNnueHalfkaHm32V1FeatureSet;
inline constexpr std::uint32_t kKoiNnueFeatureCount =
    static_cast<std::uint32_t>(kNnuePieceSquareV1FeatureCount);
inline constexpr std::uint32_t kKoiNnuePieceSquareKingPawnV2FeatureCount =
    static_cast<std::uint32_t>(kNnuePieceSquareKingPawnV2FeatureCount);
using NnueLayerSizes = std::array<std::uint32_t, 4>;
inline constexpr NnueLayerSizes kKoiNnueLayerSizes{768, 128, 32, 1};
inline constexpr NnueLayerSizes kKoiNnuePieceSquareKingPawnV2LayerSizes{960, 256, 32, 1};
inline constexpr std::string_view kKoiNnueFeatureSet = kNnuePieceSquareV1FeatureSet;
inline constexpr std::string_view kKoiNnuePieceSquareKingPawnV2FeatureSet =
    kNnuePieceSquareKingPawnV2FeatureSet;
inline constexpr std::string_view kKoiNnueQuantization = "int16/int8";
inline constexpr std::int32_t kKoiNnueClippedReluMaximum = 127;

enum class NnueErrorCode : std::uint8_t {
    io_error,
    empty_container,
    bad_magic,
    unsupported_version,
    malformed_manifest,
    invalid_dimensions,
    unsupported_feature_set,
    unsupported_quantization,
    invalid_file_size,
    checksum_mismatch,
};

struct NnueError {
    NnueErrorCode code = NnueErrorCode::malformed_manifest;
    std::string message;
};

struct NnueManifest {
    std::string magic;
    std::uint32_t version = kKoiNnueFormatVersion;
    NnueLayerSizes layer_sizes = kKoiNnueLayerSizes;
    std::string feature_set;
    std::string quantization = std::string(kKoiNnueQuantization);
    std::uint64_t payload_size = 0;
    std::array<std::uint8_t, 32> network_sha256{};
};

struct NnueNetwork {
    NnueManifest manifest;
    std::vector<std::int16_t> feature_weights;
    std::vector<std::int32_t> hidden_bias;
    std::vector<std::int8_t> bottleneck_weights;
    std::vector<std::int32_t> bottleneck_bias;
    std::vector<std::int8_t> output_weights;
    std::int32_t output_bias = 0;
    // Version 5 hidden head layer.  `l1_weights` is unit-major
    // (l1_units x hidden/2) and `l1_bias` holds one int32 per unit; versions
    // 2-4 leave both empty.
    std::vector<std::int8_t> l1_weights;
    std::vector<std::int32_t> l1_bias;
    // Version 6 antisymmetric L1 channel: unit-major (l1_units x hidden)
    // int8 weights applied to the own-minus-opponent activation difference.
    // Versions 2-5 leave it empty.
    std::vector<std::int8_t> l1_diff_weights;

    // Fixed-point right shifts used by the v3+ integer pipelines.  Version 1
    // and version 2 containers leave them at zero, which reproduces the
    // original v2 activation-only quantization exactly.  Version 5 adds
    // `l1_shift` for the hidden head layer; `hidden_shift` stays a
    // quantization-side hint that inference never applies.
    std::uint8_t hidden_shift = 0;
    std::uint8_t bottleneck_shift = 0;
    std::uint8_t output_shift = 0;
    std::uint8_t l1_shift = 0;
    // Version 6 split-head shift for the antisymmetric difference channel.
    // Zero selects the legacy combined
    // `(pair_sum + diff_sum + bias) >> l1_shift` head used by pre-split
    // containers; a nonzero value selects
    // `(pair_sum >> l1_shift) + (diff_sum >> l1_diff_shift) + bias`, whose L1
    // bias is stored at the plain 127 scale.  Versions 2-5 leave it at zero.
    std::uint8_t l1_diff_shift = 0;

    // Version 9/10/11 SCReLU quantization & scaling parameters stored in header
    // bytes 28..31 (`qa`, `qb`, `eval_scale` u16 LE); versions 2-8 leave them zero.
    std::uint8_t qa = 0;
    std::uint8_t qb = 0;
    std::uint16_t eval_scale = 0;
    // Version 10/11 bucketed residual L1 output weights: bucket-major
    // (output_buckets x l1_units) int16 values at scale `qb`. Versions 2-9
    // leave this empty.
    std::vector<std::int16_t> res_out_weights;
    // Version 11/v12/v13 bucketed dual-activation L2 residual head:
    // `l2_weights` is bucket-major, unit-major (output_buckets x l2_units x 2*l1_units)
    // int8 weights at scale `qb` applied to `[SCReLU(L1), CReLU(L1)]` (both scaled to
    // `qa^2 / 512` in `[0, 127]`); `l2_bias` is (output_buckets x l2_units) int32 biases
    // at scale `qa^2 * qb / 512`; `res2_out_weights` is (output_buckets x l2_units)
    // int16 weights at scale `qb`. Versions 2-10 leave all three empty.
    std::vector<std::int8_t> l2_weights;
    std::vector<std::int32_t> l2_bias;
    std::vector<std::int16_t> res2_out_weights;
    // Version 13 direct bucketed PSQT weights: feature-major
    // (input_units x output_buckets) int16 values at scale `kKoiNnuePsqtQuantScale`
    // (1/16 cp). Versions 2-12 leave this empty.
    std::vector<std::int16_t> psqt_weights;
    // Derived load-time cache for v10/v11/v12/v13 transposed 4-byte-chunk L1 weights
    // (`[bucket][chunk][unit][4]` when `head_inputs % 4 == 0`).
    // Not serialized; populated automatically by `NnueLoader::load()`.
    std::vector<std::int8_t> l1_weights_transposed;
    // Derived load-time cache for v11/v12/v13 transposed 4-byte-chunk L2 weights
    // (`[bucket][chunk][unit][4]` when `(2 * l1_units) % 4 == 0`).
    // Not serialized; populated automatically by `NnueLoader::load()`.
    std::vector<std::int8_t> l2_weights_transposed;
    // Derived load-time caches populated by `NnueLoader::load()`: narrowed int16
    // hidden bias copy (when `int16_accumulator_safe` is proven) and precomputed
    // int16/int32 overflow-safety flags so evaluator/worker construction never
    // rescans the weight matrix. Not serialized; zero-initialized otherwise.
    std::vector<std::int16_t> hidden_bias_16;
    bool derived_safety_known = false;
    bool int16_accumulator_safe = false;
    bool overflow_safe = false;

};

class NnueLoader final {
public:
    [[nodiscard]] static std::expected<NnueNetwork, NnueError> load(
        std::span<const std::uint8_t> container);
    [[nodiscard]] static std::expected<NnueNetwork, NnueError> load_file(
        const std::filesystem::path& path);
    [[nodiscard]] static std::expected<std::vector<std::uint8_t>, NnueError> serialize(
        const NnueNetwork& network);
};

struct NnueAccumulator {
    std::vector<std::int16_t> values;
    std::vector<std::int16_t> bottleneck_values;
};

enum class NnueInferencePath : std::uint8_t {
    automatic,
    scalar,
    avx2_compatible,
};

class NnueWorker final {
public:
    explicit NnueWorker(std::shared_ptr<const NnueNetwork> weights);

    [[nodiscard]] int evaluate(const EvaluationFeatures&, Color perspective,
                               NnueInferencePath path = NnueInferencePath::automatic);
    [[nodiscard]] int evaluate(const GameState&, Color perspective,
                               NnueInferencePath path = NnueInferencePath::automatic);
    // Search-only entry point: computes the exact same score as evaluate() while
    // skipping dead scratch stores into accumulator_.
    [[nodiscard]] int evaluate_score_only(const GameState&, Color perspective,
                                          NnueInferencePath path = NnueInferencePath::automatic);
    [[nodiscard]] int evaluate_score_only(const GameState&, Color perspective,
                                          Color side_to_move, std::uint64_t position_key,
                                          NnueInferencePath path = NnueInferencePath::automatic);
    [[nodiscard]] const NnueAccumulator& accumulator() const noexcept { return accumulator_; }

    // Advisory lifecycle hooks.  For v4 networks the worker keeps one hidden
    // accumulator per perspective and updates it with feature deltas instead
    // of recomputing.  Every hook and every evaluation verifies the position
    // key before trusting cached state, so a skipped notification can only
    // force a full refresh, never an incorrect score.
    void on_make_move(const GameState&, const MoveMetadata&, int ply,
                      std::uint64_t parent_key);
    void on_make_move_with_key(const GameState&, const MoveMetadata&, int ply,
                               std::uint64_t parent_key, PositionKeyAndSide child_ks);
    void on_unmake_move(int child_ply);
    void on_make_null_move(const GameState&, int ply, std::uint64_t parent_key);
    void on_make_null_move_with_key(const GameState&, int ply, std::uint64_t parent_key,
                                    std::uint64_t child_key);
    void on_unmake_null_move(int child_ply);
    // Invalidates per-ply incremental stack slots while keeping allocated
    // arenas and Finny king-bucket tables warm across consecutive moves.
    void prepare_new_search() noexcept;

    [[nodiscard]] std::size_t incremental_fallback_count() const noexcept {
        return incremental_fallback_count_;
    }

private:
    friend class NnueEvaluator;

    explicit NnueWorker(std::shared_ptr<const NnueNetwork> weights,
                        bool prevalidated_usable,
                        bool int16_safe_known,
                        bool precomputed_int16_safe,
                        bool overflow_safe_known = false,
                        bool precomputed_overflow_safe = false);

    // Root slot plus the deepest search line the engine can reach.  Slots past
    // the cursor are never trusted, so an overrun only costs a refresh.
    static constexpr std::size_t kIncrementalSlotCount = 132;
    static constexpr std::size_t kIncrementalPerspectives = 2;

    [[nodiscard]] bool supports_incremental() const noexcept {
        return supports_incremental_;
    }
    template <bool WriteAccumulator>
    [[nodiscard]] int evaluate_state_impl(const GameState&, Color perspective,
                                          PositionKeyAndSide ks,
                                          NnueInferencePath path);
    template <bool WriteAccumulator>
    [[nodiscard]] int evaluate_state_fallback_impl(const GameState&, Color perspective,
                                                   PositionKeyAndSide ks,
                                                   NnueInferencePath path);
    void ensure_incremental_storage();
    void ensure_accumulator_storage();
    [[nodiscard]] bool prepare_child_slot(int ply, int child_slot,
                                          std::uint64_t parent_key);
    [[nodiscard]] bool prepare_child_slot_metadata(
        int ply, int child_slot, std::uint64_t parent_key,
        std::array<const std::int32_t*, kIncrementalPerspectives>& parent_values);
    [[nodiscard]] bool prepare_lazy_parent_slot_v4(
        int ply, std::size_t child, std::uint64_t parent_key);
    void copy_slot_forward(std::size_t from_slot, std::size_t to_slot);
    void refresh_slot_perspective(const EvaluationFeatures&, Color perspective,
                                  std::size_t slot);
    void refresh_slot_perspective_v4_finny(const GameState&, Color perspective,
                                           std::size_t slot);
    template <typename SumT>
    void refresh_finny_bucket_v4_impl(
        const std::array<std::array<std::uint64_t, 7>, 2>& current_bbs,
        Color perspective, std::size_t bucket, SumT* target_sums,
        std::int32_t* target_psqt = nullptr);
    void refresh_finny_bucket_v4(
        const std::array<std::array<std::uint64_t, 7>, 2>& current_bbs,
        Color perspective, std::size_t bucket, std::int32_t* target_sums,
        std::int32_t* target_psqt = nullptr);
    void apply_feature_delta(std::size_t perspective, std::size_t slot,
                             std::uint16_t index, int sign);
    void apply_fused_perspective_deltas(const std::int32_t* parent_values,
                                        std::int32_t* target_values,
                                        std::span<const std::uint16_t> removed,
                                        std::span<const std::uint16_t> added);
    template <typename SumT>
    void materialize_slot_perspective_v4_impl(const GameState&, std::size_t index,
                                              std::size_t slot);
    void materialize_slot_perspective_v4(const GameState&, std::size_t index,
                                         std::size_t slot);
    void apply_move_deltas(
        const GameState&, const MoveMetadata&, std::size_t slot,
        const std::array<const std::int32_t*, kIncrementalPerspectives>& parent_values,
        Color mover);
    // v5 only: stores one perspective's sorted group B set for a slot.
    void store_threat_list(std::size_t perspective, std::size_t slot,
                           const NnueSparseFeaturesThreatV1& list);
    // v5 only: recomputes the child's group B set and applies the sorted-list
    // difference against the slot's stored set.
    void apply_threat_deltas(const EvaluationFeatures&, Color perspective,
                             std::size_t slot);

    enum class EvalKind : std::uint8_t {
        none,
        v4_single,
        v4_dual,
        hm_v9,
        hm_v10_residual,
        hm_v13_psqt,
        threat_v5,
    };

    template <typename T, std::size_t Alignment>
    struct AlignedAllocator {
        using value_type = T;
        static_assert(Alignment >= alignof(T) && (Alignment & (Alignment - 1U)) == 0U);
        constexpr AlignedAllocator() noexcept = default;
        template <typename U>
        constexpr AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}
        template <typename U>
        struct rebind {
            using other = AlignedAllocator<U, Alignment>;
        };
        [[nodiscard]] T* allocate(const std::size_t n) const {
            if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
                throw std::bad_alloc();
            }
            return static_cast<T*>(
                ::operator new(n * sizeof(T), std::align_val_t{Alignment}));
        }
        void deallocate(T* const p, const std::size_t) const noexcept {
            ::operator delete(p, std::align_val_t{Alignment});
        }
        template <typename U>
        [[nodiscard]] constexpr bool operator==(
            const AlignedAllocator<U, Alignment>&) const noexcept {
            return true;
        }
    };

    // 128-byte alignment matches Apple Silicon M4 cache lines and is a multiple
    // of x86-64 64-byte cache lines, avoiding split-line loads across slots.
    static constexpr std::size_t kArenaAlignment = 128U;

    struct PendingMoveV4 {
        Move move;
        PieceType moving_piece = PieceType::none;
        PieceType captured_piece = PieceType::none;
        MoveKind kind = MoveKind::quiet;
        Color mover = Color::white;
        bool is_null = false;
    };

    [[nodiscard]] std::int16_t* slot_values_16_data(std::size_t index) noexcept {
        return int16_arena_.data() + index * int16_slot_stride_;
    }
    [[nodiscard]] std::int16_t* scratch_values_16_data(std::size_t index) noexcept {
        return int16_arena_.data() + int16_scratch_offset_ + index * hidden_units_;
    }
    [[nodiscard]] std::int16_t* finny_values_16_data(std::size_t index) noexcept {
        return int16_arena_.data() + int16_finny_offset_ + index * int16_finny_stride_;
    }
    [[nodiscard]] std::int32_t* slot_psqt_data(std::size_t index, std::size_t slot) noexcept {
        return psqt_arena_.data() + index * psqt_slot_stride_ +
            slot * kKoiNnueOutputBucketCount;
    }
    [[nodiscard]] std::int32_t* scratch_psqt_data(std::size_t index) noexcept {
        return psqt_arena_.data() + psqt_scratch_offset_ +
            index * kKoiNnueOutputBucketCount;
    }
    [[nodiscard]] std::int32_t* finny_psqt_data(std::size_t index, std::size_t bucket) noexcept {
        return psqt_arena_.data() + psqt_finny_offset_ + index * psqt_finny_stride_ +
            bucket * kKoiNnueOutputBucketCount;
    }

    // Hot search-path metadata grouped together at the front of the worker.
    std::shared_ptr<const NnueNetwork> weights_;
    std::size_t hidden_units_ = 0;
    std::vector<std::int16_t, AlignedAllocator<std::int16_t, kArenaAlignment>> int16_arena_;
    std::size_t int16_slot_stride_ = 0;
    std::size_t int16_scratch_offset_ = 0;
    std::size_t int16_finny_offset_ = 0;
    std::size_t int16_finny_stride_ = 0;
    int slot_cursor_ = -1;
    EvalKind eval_kind_ = EvalKind::none;
    bool network_usable_ = false;
    bool supports_incremental_ = false;
    bool storage_ready_ = false;
    bool int16_safe_ = false;
    bool int16_safe_known_ = false;
    bool overflow_safe_ = false;
    bool overflow_safe_known_ = false;
    bool threat_features_ = false;
    bool dual_v4_ = false;
    bool halfka_hm_v9_ = false;
    bool halfka_hm_v10_ = false;
    bool halfka_hm_psqt_ = false;
    bool halfka_hm32_ = false;
    bool scratch_valid_ = false;
    std::uint8_t scratch_pieces_ = 0;
    std::array<std::uint8_t, kIncrementalPerspectives> scratch_buckets_{};
    std::uint64_t scratch_key_ = 0;
    std::size_t finny_slots_ = 0;
    std::size_t incremental_fallback_count_ = 0;
    // Contiguous 128-byte aligned arena for v13 incremental PSQT sums
    // (`slot[2][132][8] + scratch[2][8] + finny[2][20][8]`); empty for v2-v12.
    std::vector<std::int32_t, AlignedAllocator<std::int32_t, kArenaAlignment>> psqt_arena_;
    std::size_t psqt_slot_stride_ = 0;
    std::size_t psqt_scratch_offset_ = 0;
    std::size_t psqt_finny_offset_ = 0;
    std::size_t psqt_finny_stride_ = 0;
    // Per-ply incremental metadata arrays.
    std::array<std::uint64_t, kIncrementalSlotCount> slot_keys_{};
    std::array<std::uint8_t, kIncrementalSlotCount> slot_valid_{};
    // Piece count per slot (capped at 32).  Cached so an incremental
    // evaluation can pick the output bucket without rescanning the board.
    std::array<std::uint8_t, kIncrementalSlotCount> slot_pieces_{};
    std::array<std::array<std::uint8_t, kIncrementalSlotCount>, kIncrementalPerspectives> slot_buckets_{};
    std::array<std::array<std::uint8_t, kIncrementalSlotCount>, kIncrementalPerspectives> slot_computed_{};
    std::array<PendingMoveV4, kIncrementalSlotCount> slot_pending_move_{};
    // Cold/fallback storage for int32 accumulators, public accumulator view, and v5 threats.
    NnueAccumulator accumulator_;
    std::array<std::vector<std::int32_t>, kIncrementalPerspectives> slot_values_;
    std::array<std::vector<std::int32_t>, kIncrementalPerspectives> scratch_values_;
    // Finny Table for HalfKA v4/v9+/v14 king-bucket refreshes: caches the
    // accumulator sums and 12 piece bitboards per (perspective, finny_slot).
    // Bitboards are allocated on demand in `ensure_incremental_storage()` so
    // one-shot `NnueEvaluator::evaluate()` calls keep a small stack footprint.
    using FinnyBitboards = std::array<std::array<std::uint64_t, 7>, 2>;
    [[nodiscard]] std::size_t finny_slot_for_square(Square king_sq,
                                                    Color perspective) const noexcept;
    std::array<std::vector<std::int32_t>, kIncrementalPerspectives> finny_values_;
    std::vector<FinnyBitboards> finny_bitboards_;
    std::array<std::array<std::uint8_t, kNnueFinnyBucketCapacity>, kIncrementalPerspectives>
        finny_valid_{};
    // v5 group B sets, flattened per perspective as slot * capacity entries.
    static constexpr std::size_t kThreatListCapacity = 128;
    std::array<std::vector<std::uint16_t>, kIncrementalPerspectives> slot_threats_;
    std::array<std::vector<std::uint8_t>, kIncrementalPerspectives> slot_threat_counts_;
    std::array<std::vector<std::uint16_t>, kIncrementalPerspectives> scratch_threats_;
    std::array<std::uint8_t, kIncrementalPerspectives> scratch_threat_counts_{};
};

class NnueEvaluator final : public Evaluator {
public:
    explicit NnueEvaluator(std::shared_ptr<const NnueNetwork> weights);

    [[nodiscard]] int evaluate(const GameState&, Color perspective) const override;
    [[nodiscard]] bool supports_concurrent_evaluation() const noexcept override { return true; }
    [[nodiscard]] std::unique_ptr<EvaluatorWorker> create_worker() const override;
    [[nodiscard]] NnueWorker make_worker() const;
    [[nodiscard]] bool enabled() const noexcept { return static_cast<bool>(weights_); }
    [[nodiscard]] const NnueNetwork* network() const noexcept { return weights_.get(); }

private:
    std::shared_ptr<const NnueNetwork> weights_;
    bool network_usable_ = false;
    bool int16_accumulator_safe_ = false;
    bool overflow_safe_ = false;
};

// NNUE selection seam used by the engine entry points and by the advertised
// `EvalFile` option. At boot `main.cpp` resolves `KOI_NNUE_PATH` or `koi.nnue`
// beside the executable through `make_evaluator()` unless `KOI_EVALUATOR=hce`
// selects the clean classical evaluator; at runtime `uci_controller.cpp` swaps
// the NNUE evaluator via `EvalFile` and switches evaluators via `EvalMode`. A
// null evaluator means the requested network was missing or rejected, and the
// caller reports it.
struct EvaluatorSelection {
    std::shared_ptr<const Evaluator> evaluator;
    bool nnue_enabled = false;
    std::optional<NnueError> nnue_error;
};

[[nodiscard]] EvaluatorSelection make_evaluator(
    std::optional<std::filesystem::path> nnue_path = std::nullopt);

// Boot-time NNUE auto-discovery in one directory.  Order: `koi.nnue`, then
// `nnue/koi.nnue` (the packaged layout), then a single `*.nnue` file in the
// directory or in its `nnue/` subdirectory.  Ambiguous matches and empty
// directories return nullopt.  `KOI_NNUE_PATH` (explicit) is handled by main and
// wins; `KOI_NNUE_AUTODETECT=0` disables this scan.
[[nodiscard]] std::optional<std::filesystem::path> discover_nnue_network(
    const std::filesystem::path& directory);

} // namespace koi
