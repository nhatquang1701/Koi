#pragma once

// Stateless NNUE inference, activation, and incremental accumulator SIMD/scalar
// kernels separated from container I/O (detail/nnue_io.cpp) and evaluator
// worker/cache orchestration (nnue.cpp).

#include "koi/nnue.hpp"
#include "koi/detail/nnue_manifest.hpp"
#include "koi/cpu_features.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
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


#include "koi/detail/nnue_kernels_accumulate.hpp"
#include "koi/detail/nnue_kernels_v4_v9.hpp"
#include "koi/detail/nnue_kernels_v10_common.hpp"
#include "koi/detail/nnue_kernels_v10_neon.hpp"
#include "koi/detail/nnue_kernels_v10_avx2.hpp"
#include "koi/detail/nnue_kernels_v5_delta.hpp"
