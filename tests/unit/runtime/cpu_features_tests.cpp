#include "koi/cpu_features.hpp"

#include <array>
#include <atomic>
#include <thread>
#include <vector>

#include "koi_test_support.hpp"

namespace {

void test_avx2_cpu_feature_query() {
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
    // The supported x86-64 release targets are AVX2 and AVX-512.  The query
    // must be callable without executing an AVX2 instruction itself.
    koi::test::require(koi::cpu_supports_avx2(),
                       "the configured release test host must support AVX2");
#else
    // AVX2 does not exist on non-x86 hosts (for example macOS arm64): the
    // query must report the scalar baseline instead of probing CPUID.
    koi::test::require(!koi::cpu_supports_avx2(),
                       "a non-x86 host must not report AVX2 support");
#endif
}

void test_avx512_cpu_feature_query() {
    // AVX-512 implies AVX2, never the other way around: Comet Lake, Alder
    // Lake, and Zen 3 expose AVX2 without AVX-512.  The query must be
    // callable without executing an AVX-512 instruction itself, so the test
    // only asserts the implication instead of requiring the host to have it.
    if (koi::cpu_supports_avx512()) {
        koi::test::require(koi::cpu_supports_avx2(),
                           "an AVX-512 host must also report AVX2 support");
    }
}

void test_fast_pext_cpu_feature_query() {
    const bool first = koi::cpu_supports_fast_pext();
    koi::test::require(first == koi::cpu_supports_fast_pext(),
                       "cached fast-PEXT detection must be stable across calls");
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
    if (koi::cpu_supports_avx512()) {
        koi::test::require(first,
                           "every x86 AVX-512 host must report hardware fast-PEXT support");
    }
#else
    koi::test::require(!first,
                       "a non-x86 host must not report x86 fast-PEXT support");
#endif
}

void test_concurrent_cpu_feature_queries_are_consistent() {
    const bool expected_avx2 = koi::cpu_supports_avx2();
    const bool expected_avx512 = koi::cpu_supports_avx512();
    const bool expected_fast_pext = koi::cpu_supports_fast_pext();

    std::atomic_bool mismatch{false};
    std::array<std::thread, 4> threads;
    for (std::thread& worker : threads) {
        worker = std::thread([&] {
            for (int iter = 0; iter < 256; ++iter) {
                if (koi::cpu_supports_avx2() != expected_avx2 ||
                    koi::cpu_supports_avx512() != expected_avx512 ||
                    koi::cpu_supports_fast_pext() != expected_fast_pext) {
                    mismatch.store(true, std::memory_order_relaxed);
                    break;
                }
            }
        });
    }
    for (std::thread& worker : threads) {
        worker.join();
    }
    koi::test::require(!mismatch.load(std::memory_order_relaxed),
                       "concurrent CPU feature queries must remain race-free and stable");
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<koi::test::TestCase> tests{
        {"AVX2 CPU feature query", test_avx2_cpu_feature_query},
        {"AVX-512 CPU feature query", test_avx512_cpu_feature_query},
        {"fast-PEXT CPU feature query", test_fast_pext_cpu_feature_query},
        {"concurrent CPU feature queries", test_concurrent_cpu_feature_queries_are_consistent},
    };
    return koi::test::run_tests(tests, argc, argv);
}
