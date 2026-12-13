#include "koi/cpu_features.hpp"

#include <array>
#include <cstdint>

// CPUID/XGETBV exist only on x86.  On arm64 (Apple Silicon, and any other
// non-x86 target) both queries are constants: the instruction sets do not
// exist, and the engine stays on its scalar paths.
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#define KOI_CPU_ARCH_X86 1
#elif (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(__i386__))
#include <cpuid.h>
#define KOI_CPU_ARCH_X86 1
#else
#define KOI_CPU_ARCH_X86 0
#endif

namespace koi {
namespace {

#if KOI_CPU_ARCH_X86
#if defined(__GNUC__) || defined(__clang__)
// Reads XCR0 through inline assembly.  The probe cannot use
// __builtin_cpu_supports(): this translation unit is compiled once per CPU
// flavor, and a compiler may fold that builtin to a constant when the feature
// is enabled by the build flags (Clang does so for -mavx2 and -mavx512*),
// which would report the build's instruction set instead of the host's.
// CPUID/XGETBV always describe the running CPU.
[[nodiscard]] std::uint64_t read_xcr0() noexcept {
    std::uint32_t low = 0;
    std::uint32_t high = 0;
    __asm__ volatile("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
    return (static_cast<std::uint64_t>(high) << 32U) | low;
}
#endif

[[nodiscard]] bool x86_leaf7_ebx_with_xcr0(std::uint64_t required_xcr0_mask,
                                           unsigned int& leaf7_ebx) noexcept {
#if defined(_MSC_VER)
    std::array<int, 4> maximum_leaf{};
    __cpuid(maximum_leaf.data(), 0);
    if (maximum_leaf[0] < 7) {
        return false;
    }

    std::array<int, 4> features{};
    __cpuidex(features.data(), 1, 0);
    const bool osxsave = (features[2] & (1 << 27)) != 0;
    const bool avx = (features[2] & (1 << 28)) != 0;
    if (!osxsave || !avx || (_xgetbv(0) & required_xcr0_mask) != required_xcr0_mask) {
        return false;
    }

    std::array<int, 4> extended_features{};
    __cpuidex(extended_features.data(), 7, 0);
    leaf7_ebx = static_cast<unsigned int>(extended_features[1]);
    return true;
#elif defined(__GNUC__) || defined(__clang__)
    unsigned int eax = 0;
    unsigned int ebx = 0;
    unsigned int ecx = 0;
    unsigned int edx = 0;
    if (__get_cpuid_max(0, nullptr) < 7U) {
        return false;
    }

    __cpuid(1U, eax, ebx, ecx, edx);
    const bool osxsave = (ecx & (1U << 27U)) != 0U;
    const bool avx = (ecx & (1U << 28U)) != 0U;
    if (!osxsave || !avx || (read_xcr0() & required_xcr0_mask) != required_xcr0_mask) {
        return false;
    }

    __cpuid_count(7U, 0U, eax, ebx, ecx, edx);
    leaf7_ebx = ebx;
    return true;
#else
    (void)required_xcr0_mask;
    leaf7_ebx = 0U;
    return false;
#endif
}
#endif

[[nodiscard]] bool detect_avx2_support() noexcept {
#if !KOI_CPU_ARCH_X86
    return false;
#else
    unsigned int ebx = 0U;
    return x86_leaf7_ebx_with_xcr0(0x6ULL, ebx) && (ebx & (1U << 5U)) != 0U;
#endif
}

[[nodiscard]] bool detect_avx512_support() noexcept {
#if !KOI_CPU_ARCH_X86
    return false;
#else
    unsigned int ebx = 0U;
    if (!x86_leaf7_ebx_with_xcr0(0xE6ULL, ebx)) {
        return false;
    }
    constexpr unsigned int kAvx512Foundation = 16U;
    constexpr unsigned int kAvx512DoublewordQuadword = 17U;
    constexpr unsigned int kAvx512ConflictDetection = 28U;
    constexpr unsigned int kAvx512ByteWord = 30U;
    constexpr unsigned int kAvx512VectorLength = 31U;
    constexpr unsigned int kRequired = (1U << kAvx512Foundation) |
                                       (1U << kAvx512DoublewordQuadword) |
                                       (1U << kAvx512ConflictDetection) |
                                       (1U << kAvx512ByteWord) |
                                       (1U << kAvx512VectorLength);
    return (ebx & kRequired) == kRequired;
#endif
}

#if KOI_CPU_ARCH_X86
[[nodiscard]] constexpr bool vendor_has_fast_pext(
    const std::uint32_t ebx0, const std::uint32_t ecx0, const std::uint32_t edx0,
    const std::uint32_t eax1, const std::uint32_t ebx7) noexcept {
    // Leaf 0 returns the 12-byte vendor ID in EBX, EDX, ECX order.
    const bool intel = ebx0 == 0x756E6547U && edx0 == 0x49656E69U && ecx0 == 0x6C65746EU;  // "GenuineIntel"
    const bool amd = ebx0 == 0x68747541U && edx0 == 0x69746E65U && ecx0 == 0x444D4163U;    // "AuthenticAMD"
    if ((ebx7 & (1U << 8U)) == 0U) {  // BMI2
        return false;
    }
    if (intel) {
        return true;
    }
    if (amd) {
        const std::uint32_t base_family = (eax1 >> 8U) & 0xFU;
        const std::uint32_t family = base_family == 0xFU
            ? base_family + ((eax1 >> 20U) & 0xFFU)
            : base_family;
        return family >= 0x19U;  // Zen 3 and newer; Zen 1/2 are family 0x17
    }
    return false;
}

static_assert([]() constexpr {
    constexpr std::uint32_t kBmi2 = 1U << 8U;
    // "GenuineIntel" -> EBX='Genu', EDX='ineI', ECX='ntel'
    constexpr std::uint32_t kIntelEbx = 0x756E6547U;
    constexpr std::uint32_t kIntelEdx = 0x49656E69U;
    constexpr std::uint32_t kIntelEcx = 0x6C65746EU;
    // "AuthenticAMD" -> EBX='Auth', EDX='enti', ECX='cAMD'
    constexpr std::uint32_t kAmdEbx = 0x68747541U;
    constexpr std::uint32_t kAmdEdx = 0x69746E65U;
    constexpr std::uint32_t kAmdEcx = 0x444D4163U;
    constexpr std::uint32_t kZen2Eax1 = (0xFU << 8U) | (0x8U << 20U);  // family 0x17
    constexpr std::uint32_t kZen3Eax1 = (0xFU << 8U) | (0xAU << 20U);  // family 0x19

    return vendor_has_fast_pext(kIntelEbx, kIntelEcx, kIntelEdx, 0U, kBmi2) &&
           !vendor_has_fast_pext(kIntelEbx, kIntelEcx, kIntelEdx, 0U, 0U) &&
           !vendor_has_fast_pext(kAmdEbx, kAmdEcx, kAmdEdx, kZen2Eax1, kBmi2) &&
           vendor_has_fast_pext(kAmdEbx, kAmdEcx, kAmdEdx, kZen3Eax1, kBmi2) &&
           !vendor_has_fast_pext(kAmdEbx, kAmdEcx, kAmdEdx, kZen3Eax1, 0U) &&
           !vendor_has_fast_pext(0U, 0U, 0U, kZen3Eax1, kBmi2);
}());
#endif

[[nodiscard]] bool detect_fast_pext_support() noexcept {
#if !KOI_CPU_ARCH_X86
    return false;
#elif defined(_MSC_VER)
    std::array<int, 4> leaf0{};
    __cpuid(leaf0.data(), 0);
    if (leaf0[0] < 7) {
        return false;
    }
    std::array<int, 4> leaf1{};
    __cpuid(leaf1.data(), 1);
    std::array<int, 4> leaf7{};
    __cpuidex(leaf7.data(), 7, 0);
    return vendor_has_fast_pext(
        static_cast<std::uint32_t>(leaf0[1]),
        static_cast<std::uint32_t>(leaf0[2]),
        static_cast<std::uint32_t>(leaf0[3]),
        static_cast<std::uint32_t>(leaf1[0]),
        static_cast<std::uint32_t>(leaf7[1]));
#else
    unsigned int eax0 = 0;
    unsigned int ebx0 = 0;
    unsigned int ecx0 = 0;
    unsigned int edx0 = 0;
    if (__get_cpuid_max(0, nullptr) < 7U) {
        return false;
    }
    __cpuid(0U, eax0, ebx0, ecx0, edx0);
    unsigned int eax1 = 0;
    unsigned int ebx1 = 0;
    unsigned int ecx1 = 0;
    unsigned int edx1 = 0;
    __cpuid(1U, eax1, ebx1, ecx1, edx1);
    unsigned int eax7 = 0;
    unsigned int ebx7 = 0;
    unsigned int ecx7 = 0;
    unsigned int edx7 = 0;
    __cpuid_count(7U, 0U, eax7, ebx7, ecx7, edx7);
    return vendor_has_fast_pext(ebx0, ecx0, edx0, eax1, ebx7);
#endif
}

} // namespace

bool cpu_supports_avx2() noexcept {
    // CPUID and XGETBV are serializing and can be a hypervisor exit.  The NNUE
    // hot path (feature deltas, accumulator refresh, inference finish) calls
    // this per move and per evaluation, and the answer cannot change for a
    // running process, so detect the host once.
    static const bool supported = detect_avx2_support();
    return supported;
}

bool cpu_supports_avx512() noexcept {
    // Same rationale as cpu_supports_avx2(): detect once per process.
    static const bool supported = detect_avx512_support();
    return supported;
}

bool cpu_supports_fast_pext() noexcept {
    static const bool supported = detect_fast_pext_support();
    return supported;
}

} // namespace koi
