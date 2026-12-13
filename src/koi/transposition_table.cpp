#include "koi/transposition_table.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <new>
#include <thread>
#include <utility>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sys/sysinfo.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#define KOI_TT_PREFETCH(address) _mm_prefetch(reinterpret_cast<const char*>(address), _MM_HINT_T0)
#elif defined(__GNUC__) || defined(__clang__)
// __builtin_prefetch exists on every GCC/Clang target, including Apple
// Silicon; the backend lowers it to a hint or a no-op as the ISA allows.
#define KOI_TT_PREFETCH(address) __builtin_prefetch(address)
#else
#define KOI_TT_PREFETCH(address) ((void)(address))
#endif

namespace koi {
namespace {

constexpr int kMateThreshold = 99'000;
constexpr std::size_t kBytesPerMegabyte = 1024ULL * 1024ULL;
constexpr std::size_t kSegmentBytes = 32ULL * kBytesPerMegabyte;
constexpr std::size_t kMinimumMegabytes = 1;
constexpr std::size_t kMaximumMegabytes = 4096;
// Keep several entries in each replacement bucket.  The search key includes
// rule-history context, so unrelated reversible paths collide more often than
// a board-only TT would.  A small cluster preserves those useful bounds while
// keeping the probe/store lock and memory layout cache-friendly.
constexpr std::size_t kClusterSize = 4;
// Number of slots inspected by TranspositionTable::hashfull_permill().  The
// UCI value is permill, so 1000 slots is the natural resolution and keeps the
// sampling cost independent of the configured Hash size.
constexpr std::size_t kHashfullSampleSlots = 1000;

// Lockless 16-byte slot backed by two atomic 64-bit words.  Four slots form
// one 64-byte cache-line-aligned cluster (one x86-64 cache line, two clusters
// per 128-byte Apple Silicon cache line with zero straddling).
//
// word1 (stored verbatim):
//   [0..15]  packed_eval  (int16_t)
//   [16..23] packed_depth (int8_t)
//   [24..31] generation   (uint8_t)
//   [32..39] clear_epoch  (uint8_t)
//   [40..55] packed_move  (uint16_t; 0xFFFF == Move::no_move())
//   [56..57] bound        (2 bits: exact=0, lower=1, upper=2)
//   [58]     occupied     (1 bit)
//   [59]     pv           (1 bit)
//   [60..63] tag4         (4-bit key-hash slice checked before reading word0)
//
// word0 (stored XORed with `w1 ^ rotl(w1, 21)` so any torn concurrent write
// across any bit of word1 corrupts tag43):
//   [0..20]  stored_score (signed 21-bit two's complement, [-1'048'576, +1'048'575])
//   [21..63] tag43        (upper 43 bits of mixed 64-bit key hash)
struct AtomicSlot {
    std::atomic<std::uint64_t> word0{0};
    std::atomic<std::uint64_t> word1{0};
};

static_assert(sizeof(AtomicSlot) == 16,
              "AtomicSlot must pack cleanly into 16 bytes");

struct alignas(64) Cluster {
    std::array<AtomicSlot, kClusterSize> slots{};
};

static_assert(sizeof(Cluster) == 64 && alignof(Cluster) == 64,
              "Four-slot TT cluster must align to one 64-byte cache line");

constexpr std::uint64_t kSlotOccupiedEpochMask =
    (std::uint64_t{1} << 58U) | (std::uint64_t{0xFFU} << 32U);
constexpr std::uint64_t kSlotTag4Mask = std::uint64_t{0xFULL} << 60U;
constexpr std::uint64_t kSlotProbeCheckMask = kSlotOccupiedEpochMask | kSlotTag4Mask;
constexpr std::uint64_t kWord0ScoreMask = (std::uint64_t{1} << 21U) - 1U;
constexpr std::uint64_t kWord0Tag43Mask = ~kWord0ScoreMask;
constexpr int kMinPackedScore = -(1 << 20);
constexpr int kMaxPackedScore = (1 << 20) - 1;
constexpr std::uint16_t kPackedNoMove = 0xFFFFU;

[[nodiscard]] constexpr std::uint64_t mix_key_for_tag(std::uint64_t key) noexcept {
    key = (key ^ (key >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    key = (key ^ (key >> 27U)) * 0x94D049BB133111EBULL;
    return key ^ (key >> 31U);
}

[[nodiscard]] constexpr std::uint64_t expected_slot_occupied_epoch(
    const std::uint8_t epoch) noexcept {
    return (std::uint64_t{1} << 58U) | (static_cast<std::uint64_t>(epoch) << 32U);
}

[[nodiscard]] constexpr std::uint64_t key_tag4_bits(const std::uint64_t key_hash) noexcept {
    return ((key_hash >> 17U) & 0xFULL) << 60U;
}

[[nodiscard]] constexpr std::uint64_t key_tag43_bits(const std::uint64_t key_hash) noexcept {
    return key_hash & kWord0Tag43Mask;
}

[[nodiscard]] constexpr std::uint64_t key_tag47_value(const std::uint64_t key_hash) noexcept {
    return key_hash >> 17U;
}

[[nodiscard]] constexpr std::uint64_t slot_tag47_value(
    const std::uint64_t w0_plain, const std::uint64_t w1) noexcept {
    return ((w0_plain & kWord0Tag43Mask) >> 17U) | (w1 >> 60U);
}

[[nodiscard]] constexpr std::uint64_t xor_mask(const std::uint64_t w1) noexcept {
    return w1 ^ std::rotl(w1, 21);
}

[[nodiscard]] constexpr std::uint16_t pack_move(const Move best_move) noexcept {
    return best_move.is_no_move() ? kPackedNoMove :
        static_cast<std::uint16_t>(best_move.raw() & 0x7FFFU);
}

[[nodiscard]] constexpr Move unpack_move(const std::uint16_t bits) noexcept {
    return bits == kPackedNoMove ? Move::no_move() :
        Move::from_raw(static_cast<std::uint32_t>(bits));
}

[[nodiscard]] constexpr std::uint64_t pack_word0(
    const int stored_score, const std::uint64_t tag43_bits) noexcept {
    const std::int32_t clamped = static_cast<std::int32_t>(
        std::clamp(stored_score, kMinPackedScore, kMaxPackedScore));
    return tag43_bits | (static_cast<std::uint64_t>(static_cast<std::uint32_t>(clamped)) &
                         kWord0ScoreMask);
}

[[nodiscard]] constexpr int unpack_score(const std::uint64_t w0_plain) noexcept {
    const std::uint32_t raw21 = static_cast<std::uint32_t>(w0_plain & kWord0ScoreMask);
    return static_cast<int>(static_cast<std::int32_t>(raw21 << 11U) >> 11);
}

[[nodiscard]] constexpr std::uint64_t pack_word1(const std::int16_t packed_eval,
                                                 const std::int8_t packed_depth,
                                                 const std::uint8_t generation,
                                                 const std::uint8_t clear_epoch,
                                                 const Move best_move,
                                                 const TranspositionBound bound,
                                                 const bool pv,
                                                 const std::uint64_t tag4_bits) noexcept {
    return static_cast<std::uint64_t>(static_cast<std::uint16_t>(packed_eval)) |
        (static_cast<std::uint64_t>(static_cast<std::uint8_t>(packed_depth)) << 16U) |
        (static_cast<std::uint64_t>(generation) << 24U) |
        (static_cast<std::uint64_t>(clear_epoch) << 32U) |
        (static_cast<std::uint64_t>(pack_move(best_move)) << 40U) |
        ((static_cast<std::uint64_t>(std::to_underlying(bound)) & 0x3ULL) << 56U) |
        (std::uint64_t{1} << 58U) |
        (static_cast<std::uint64_t>(pv ? 1U : 0U) << 59U) |
        tag4_bits;
}

static_assert([]() constexpr -> bool {
    const std::uint64_t key_hash = mix_key_for_tag(0x123456789ABCDEF0ULL);
    const std::uint64_t w0_pos = pack_word0(12345, key_tag43_bits(key_hash));
    const std::uint64_t w0_neg = pack_word0(-98765, key_tag43_bits(key_hash));
    const std::uint64_t w0_clamped = pack_word0(kMaxPackedScore + 500, key_tag43_bits(key_hash));
    const Move promo(Square::from_index(48), Square::from_index(56), Promotion::queen);
    const std::uint64_t w1 = pack_word1(-321, 14, 7, 3, promo, TranspositionBound::exact, true,
                                        key_tag4_bits(key_hash));
    const std::uint64_t stored_w0 = w0_neg ^ xor_mask(w1);
    const std::uint64_t recovered_w0 = stored_w0 ^ xor_mask(w1);
    return unpack_score(w0_pos) == 12345 &&
        unpack_score(recovered_w0) == -98765 &&
        unpack_score(w0_clamped) == kMaxPackedScore &&
        unpack_move(pack_move(Move::no_move())).is_no_move() &&
        unpack_move(pack_move(promo)) == promo &&
        slot_tag47_value(recovered_w0, w1) == key_tag47_value(key_hash);
}());

void write_slot(AtomicSlot& slot, const std::uint64_t w0_plain,
                const std::uint64_t w1) noexcept {
    slot.word0.store(w0_plain ^ xor_mask(w1), std::memory_order_relaxed);
    slot.word1.store(w1, std::memory_order_relaxed);
}

void clear_slot(AtomicSlot& slot) noexcept {
    slot.word0.store(0, std::memory_order_relaxed);
    slot.word1.store(0, std::memory_order_relaxed);
}

constexpr int score_for_storage(int score, int ply) noexcept {
    if (score >= kMateThreshold) {
        return score + ply;
    }
    if (score <= -kMateThreshold) {
        return score - ply;
    }
    return score;
}

constexpr int score_for_probe(int score, int ply) noexcept {
    if (score >= kMateThreshold) {
        return score - ply;
    }
    if (score <= -kMateThreshold) {
        return score + ply;
    }
    return score;
}

// Entry fields are narrower than the search-domain values that feed them.
// Clamp on the way in so the packed widths stay lossless for every realistic
// depth and evaluation while a stray extreme value cannot wrap around.
constexpr std::int8_t pack_depth(int depth) noexcept {
    return static_cast<std::int8_t>(std::clamp(depth, -128, 127));
}

constexpr std::int16_t pack_eval(int eval) noexcept {
    if (eval == kNoEvaluation) {
        return kNoEvaluation;
    }
    return static_cast<std::int16_t>(std::clamp(eval, -32'767, 32'767));
}

HashMemorySnapshot default_memory_snapshot() noexcept {
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status) != 0) {
        return HashMemorySnapshot{status.ullTotalPhys, status.ullAvailPhys, status.ullAvailPageFile};
    }
#elif defined(__linux__)
    struct sysinfo status {};
    if (::sysinfo(&status) == 0) {
        const std::uint64_t unit = status.mem_unit != 0 ? status.mem_unit : 1;
        const std::uint64_t total = static_cast<std::uint64_t>(status.totalram) * unit;
        const std::uint64_t available = static_cast<std::uint64_t>(status.freeram) * unit;
        const std::uint64_t commit = (static_cast<std::uint64_t>(status.freeram) +
                                      static_cast<std::uint64_t>(status.totalswap)) *
                                     unit;
        return HashMemorySnapshot{total, available, commit};
    }
#elif defined(__APPLE__)
    std::uint64_t total_bytes = 0;
    std::size_t total_size = sizeof(total_bytes);
    if (::sysctlbyname("hw.memsize", &total_bytes, &total_size, nullptr, 0) == 0 &&
        total_bytes > 0) {
        std::uint64_t available_bytes = 0;
        const mach_port_t host = ::mach_host_self();
        vm_size_t page_size = 0;
        vm_statistics64_data_t vm{};
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        if (::host_page_size(host, &page_size) == KERN_SUCCESS &&
            ::host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm),
                                &count) == KERN_SUCCESS) {
            const std::uint64_t free_pages =
                static_cast<std::uint64_t>(vm.free_count) +
                static_cast<std::uint64_t>(vm.inactive_count) +
                static_cast<std::uint64_t>(vm.speculative_count);
            const std::uint64_t page_bytes = static_cast<std::uint64_t>(page_size);
            if (page_bytes != 0 && free_pages <= total_bytes / page_bytes) {
                available_bytes = free_pages * page_bytes;
            } else {
                available_bytes = total_bytes;
            }
        }
        (void)::mach_port_deallocate(::mach_task_self(), host);
        return HashMemorySnapshot{total_bytes, available_bytes, 0};
    }
#endif
    // Fallback for platforms without a memory snapshot provider; a zero
    // snapshot tells resize_locked() to skip the memory caps and honor the
    // requested Hash size.
    return {};
}

constexpr std::size_t megabytes_to_bytes(std::size_t megabytes) noexcept {
    constexpr std::size_t maximum = std::numeric_limits<std::size_t>::max();
    if (megabytes > maximum / kBytesPerMegabyte) {
        return maximum;
    }
    return megabytes * kBytesPerMegabyte;
}

constexpr std::size_t u64_to_size(std::uint64_t value) noexcept {
    const std::uint64_t maximum = std::numeric_limits<std::size_t>::max();
    return static_cast<std::size_t>(std::min(value, maximum));
}

// The cluster index uses multiply-shift hashing (cluster_index below), so the
// cluster count does not have to be a power of two and the allocation can
// track the requested size almost exactly instead of rounding down to the
// next power-of-two cluster count.
[[nodiscard]] constexpr std::size_t round_down_power_of_two(const std::size_t value) noexcept {
    if (value <= 1) {
        return 1;
    }
    return std::bit_floor(value);
}

[[nodiscard]] constexpr std::size_t cluster_index(std::uint64_t key,
                                                  std::size_t cluster_count) noexcept {
    std::uint32_t folded = static_cast<std::uint32_t>(key) ^
        static_cast<std::uint32_t>(key >> 32U);
    folded *= 0x9E3779B9U;
    const std::uint64_t product = static_cast<std::uint64_t>(folded) *
        static_cast<std::uint64_t>(cluster_count);
    return static_cast<std::size_t>(product >> 32U);
}

// Reported size rounds to the nearest megabyte so a request that lands
// slightly below a MiB boundary after clamping still reports the nearest MiB.
[[nodiscard]] constexpr std::size_t bytes_to_reported_megabytes(const std::size_t bytes) noexcept {
    return (bytes + kBytesPerMegabyte / 2) / kBytesPerMegabyte;
}

[[nodiscard]] constexpr std::size_t rounded_size_mb(const std::size_t megabytes) noexcept {
    const std::size_t clusters = std::max<std::size_t>(
        1, megabytes_to_bytes(megabytes) / sizeof(Cluster));
    return std::max<std::size_t>(
        1, bytes_to_reported_megabytes(clusters * sizeof(Cluster)));
}

// Process-wide pool of hazard slots.  A slot index is owned by a thread for
// its whole lifetime (thread_local below), not by an individual access, so the
// acquire/release mutex is touched once per thread instead of once per node.
// The pool is intentionally leaked: thread-local destructors run at thread
// exit and may outlive a function-local static's destruction.
class HazardSlotPool {
public:
    HazardSlotPool() noexcept { words_.fill(~std::uint64_t{0}); }

    [[nodiscard]] std::size_t acquire() noexcept {
        std::lock_guard lock(mutex_);
        for (std::size_t word = 0; word < words_.size(); ++word) {
            if (words_[word] == 0) {
                continue;
            }
            const std::size_t bit = static_cast<std::size_t>(std::countr_zero(words_[word]));
            words_[word] &= words_[word] - 1;
            return word * 64 + bit;
        }
        return kTranspositionHazardSlots;
    }

    void release(const std::size_t index) noexcept {
        if (index >= kTranspositionHazardSlots) {
            return;
        }
        std::lock_guard lock(mutex_);
        words_[index / 64] |= std::uint64_t{1} << (index % 64);
    }

private:
    std::mutex mutex_;
    std::array<std::uint64_t, (kTranspositionHazardSlots + 63) / 64> words_{};
};

[[nodiscard]] HazardSlotPool& hazard_slot_pool() noexcept {
    static HazardSlotPool* const pool = new HazardSlotPool();
    return *pool;
}

} // namespace

std::size_t TranspositionTable::register_thread_hazard_slot() noexcept {
    struct Releaser {
        std::size_t index = kTranspositionHazardSlots;
        ~Releaser() {
            if (index < kTranspositionHazardSlots) {
                hazard_slot_pool().release(index);
            }
        }
    };
    static thread_local Releaser releaser{};
    if (releaser.index >= kTranspositionHazardSlots) {
        // The first acquisition may have failed while the pool was exhausted;
        // retry on later accesses and remember the slot in the thread-local
        // releaser so it is actually returned at thread exit.
        const std::size_t slot = hazard_slot_pool().acquire();
        if (slot < kTranspositionHazardSlots) {
            releaser.index = slot;
        }
        cached_hazard_slot_ = slot;
        return slot;
    }
    cached_hazard_slot_ = releaser.index;
    return releaser.index;
}

struct TranspositionTable::Storage {
    struct Segment {
        explicit Segment(std::size_t count, const HashAllocationFailureProvider& failure)
            : cluster_count(count) {
            const std::size_t bytes = count * sizeof(Cluster);
            if (failure && failure(bytes)) {
                throw std::bad_alloc();
            }
            clusters = std::make_unique<Cluster[]>(count);
        }

        std::unique_ptr<Cluster[]> clusters;
        std::size_t cluster_count = 0;
    };

    explicit Storage(std::size_t megabytes, const HashAllocationFailureProvider& failure)
        : clusters_per_segment(round_down_power_of_two(
              std::max<std::size_t>(1, kSegmentBytes / sizeof(Cluster)))),
          clusters_per_segment_mask(clusters_per_segment - 1),
          cluster_segment_shift(std::countr_zero(clusters_per_segment)) {
        const std::size_t requested_bytes = megabytes_to_bytes(megabytes);
        cluster_count = std::max<std::size_t>(1, requested_bytes / sizeof(Cluster));
        const std::size_t segment_count =
            (cluster_count + clusters_per_segment - 1) / clusters_per_segment;
        segments.reserve(segment_count);
        segment_ptrs.reserve(segment_count);
        std::size_t remaining = cluster_count;
        for (std::size_t index = 0; index < segment_count; ++index) {
            const std::size_t count = std::min(remaining, clusters_per_segment);
            auto segment = std::make_unique<Segment>(count, failure);
            segment_ptrs.push_back(segment->clusters.get());
            segments.push_back(std::move(segment));
            remaining -= count;
        }
        total_slot_count = cluster_count * kClusterSize;
        allocated_bytes = cluster_count * sizeof(Cluster);
        size_mb = std::max<std::size_t>(1, bytes_to_reported_megabytes(allocated_bytes));
    }

    [[nodiscard]] AtomicSlot& at(std::size_t slot) noexcept {
        const std::size_t cluster = slot / kClusterSize;
        return segment_ptrs[cluster >> cluster_segment_shift]
                           [cluster & clusters_per_segment_mask]
                               .slots[slot & (kClusterSize - 1U)];
    }

    [[nodiscard]] const AtomicSlot& at(std::size_t slot) const noexcept {
        const std::size_t cluster = slot / kClusterSize;
        return segment_ptrs[cluster >> cluster_segment_shift]
                           [cluster & clusters_per_segment_mask]
                               .slots[slot & (kClusterSize - 1U)];
    }

    [[nodiscard]] AtomicSlot* cluster_base(std::size_t cluster) noexcept {
        return segment_ptrs[cluster >> cluster_segment_shift]
                           [cluster & clusters_per_segment_mask]
                               .slots.data();
    }

    [[nodiscard]] const AtomicSlot* cluster_base(std::size_t cluster) const noexcept {
        return segment_ptrs[cluster >> cluster_segment_shift]
                           [cluster & clusters_per_segment_mask]
                               .slots.data();
    }

    // Logically invalidates every entry in O(1) via `clear_epoch` and resets
    // `generation` to 1; only the 8-bit `clear_epoch` wraparound sweeps slots.
    void invalidate_entries_locked() noexcept {
        const std::uint8_t epoch = clear_epoch.load(std::memory_order_relaxed);
        if (epoch == std::numeric_limits<std::uint8_t>::max()) {
            // Sweep all slots before wrapping clear_epoch back to 0 so
            // untouched entries from 256 epochs ago cannot briefly resurrect
            // for concurrent probes, and any store racing behind the sweep is
            // invalidated on flip.
            for (const auto& segment : segments) {
                for (std::size_t cluster = 0; cluster < segment->cluster_count; ++cluster) {
                    for (AtomicSlot& slot : segment->clusters[cluster].slots) {
                        clear_slot(slot);
                    }
                }
            }
            clear_epoch.store(0, std::memory_order_release);
        } else {
            clear_epoch.store(static_cast<std::uint8_t>(epoch + 1U),
                              std::memory_order_release);
        }
        generation.store(1, std::memory_order_release);
    }

    std::vector<std::unique_ptr<Segment>> segments;
    std::vector<Cluster*> segment_ptrs;
    const std::size_t clusters_per_segment;
    const std::size_t clusters_per_segment_mask;
    const std::size_t cluster_segment_shift;
    std::size_t allocated_bytes = 0;
    std::size_t total_slot_count = 0;
    std::size_t cluster_count = 0;
    std::size_t size_mb = 0;
    std::atomic<std::uint8_t> generation{1};
    // `clear_epoch` invalidates entries logically on Clear Hash without sweeping
    // multi-gigabyte tables except on 8-bit wraparound.
    std::atomic<std::uint8_t> clear_epoch{0};
};

TranspositionTable::TranspositionTable(std::size_t megabytes, HashMemoryPolicy policy)
    : memory_policy_(std::move(policy)) {
    std::lock_guard lock(maintenance_mutex_);
    (void)resize_locked(megabytes);
}

#ifndef NDEBUG
bool TranspositionTable::try_claim_exclusive_session() noexcept {
    // At most one exclusive session may exist per table at a time; callers
    // that allow overlapping SearchHandles fall back to a shared session pin
    // when another thread already owns the exclusive claim.
    std::thread::id expected{};
    return exclusive_session_owner_.compare_exchange_strong(
        expected, std::this_thread::get_id(), std::memory_order_acq_rel,
        std::memory_order_relaxed);
}

void TranspositionTable::claim_exclusive_session() noexcept {
    const bool claimed = try_claim_exclusive_session();
    assert(claimed && "at most one exclusive TT session may exist at a time");
    (void)claimed;
}

void TranspositionTable::release_exclusive_session() noexcept {
    exclusive_session_owner_.store(std::thread::id{}, std::memory_order_release);
}

void TranspositionTable::assert_exclusive_session_owner() const noexcept {
    assert(exclusive_session_owner_.load(std::memory_order_acquire) ==
               std::this_thread::get_id() &&
           "exclusive TT access must run on the session's claiming thread");
}
#endif

void TranspositionTable::Lease::adopt_snapshot(const TranspositionTable& table) noexcept {
    std::lock_guard lock(table.maintenance_mutex_);
    fallback_ = table.storage_;
    storage_ = fallback_.get();
}

namespace {

template <typename HazardArray, typename StoragePtr>
[[nodiscard]] bool has_hazard_reference(const HazardArray& hazards,
                                        const StoragePtr* target) noexcept {
    return std::ranges::any_of(hazards, [target](const auto& hazard) noexcept {
        return hazard.storage.load(std::memory_order_seq_cst) == target;
    });
}

template <typename HazardArray, typename StoragePtr>
void wait_for_hazard_drain(const HazardArray& hazards, const StoragePtr* target) noexcept {
    for (const auto& hazard : hazards) {
        while (hazard.storage.load(std::memory_order_seq_cst) == target) {
            std::this_thread::yield();
        }
    }
}

template <typename StorageType>
void populate_storage_stats(HashResizeResult& result, const StorageType* storage) noexcept {
    result.effective_mb = storage == nullptr ? 0 : storage->size_mb;
    result.allocated_bytes = storage == nullptr ? 0 : storage->allocated_bytes;
    result.segment_count = storage == nullptr ? 0 : storage->segments.size();
}

[[nodiscard]] std::size_t compute_allowed_hash_bytes(const std::size_t requested_bytes,
                                                     const std::size_t current_bytes,
                                                     const HashMemoryPolicy& policy,
                                                     HashResizeResult& result) noexcept {
    HashMemorySnapshot memory;
    try {
        memory = policy.memory_provider ? policy.memory_provider() : default_memory_snapshot();
    } catch (...) {
        memory = {};
    }
    result.total_physical_bytes = memory.total_physical_bytes;
    result.available_physical_bytes = memory.available_physical_bytes;
    result.available_commit_bytes = memory.available_commit_bytes;

    std::size_t allowed_bytes = requested_bytes;
    if (memory.total_physical_bytes != 0) {
        const std::size_t physical_cap = u64_to_size(memory.total_physical_bytes / 4ULL);
        if (physical_cap < allowed_bytes) {
            allowed_bytes = physical_cap;
            result.reason = HashResizeReason::physical_memory_cap;
        }
    }
    if (memory.available_commit_bytes != 0) {
        const std::size_t available_commit = u64_to_size(memory.available_commit_bytes);
        const std::size_t available_after_old =
            available_commit > current_bytes ? available_commit - current_bytes : 0;
        const std::size_t commit_cap = available_after_old / 2;
        if (commit_cap < allowed_bytes) {
            allowed_bytes = commit_cap;
            result.reason = HashResizeReason::commit_cap;
        }
    }
    return allowed_bytes;
}

} // namespace

std::size_t TranspositionTable::normalized_size_mb(std::size_t megabytes) noexcept {
    return std::clamp(megabytes, kMinimumMegabytes, kMaximumMegabytes);
}

HashResizeResult TranspositionTable::set_size_mb(std::size_t megabytes) noexcept {
    reap_deferred_storage();
    std::shared_ptr<Storage> retired;
    HashResizeResult result;
    {
        std::lock_guard lock(maintenance_mutex_);
        result = resize_locked(megabytes, &retired);
    }
    // Wait for readers of the retired storage *outside* the maintenance lock.
    // A search thread that owns a session pin reports info/hashfull from its own
    // callback; if the resizer held the lock while spinning on that pin, the
    // callback would block on the same mutex and the resize would deadlock.
    if (retired != nullptr) {
        wait_for_hazard_drain(hazards_, retired.get());
    }
    return result;
}

void TranspositionTable::reap_deferred_storage() noexcept {
    for (;;) {
        std::shared_ptr<Storage> drained;
        {
            std::lock_guard lock(maintenance_mutex_);
            for (std::size_t index = 0; index < deferred_retired_.size(); ++index) {
                if (!has_hazard_reference(hazards_, deferred_retired_[index].get())) {
                    drained = std::move(deferred_retired_[index]);
                    deferred_retired_[index] = std::move(deferred_retired_.back());
                    deferred_retired_.pop_back();
                    break;
                }
            }
        }
        if (!drained) {
            return;
        }
        // Drop outside maintenance_mutex_ so releasing multi-gigabyte storage
        // never blocks concurrent hashfull_permill() or size_mb() readers.
        drained.reset();
    }
}

HashResizeResult TranspositionTable::try_set_size_mb(std::size_t megabytes) noexcept {
    reap_deferred_storage();
    std::shared_ptr<Storage> retired;
    HashResizeResult result;
    {
        std::lock_guard lock(maintenance_mutex_);
        result = resize_locked(megabytes, &retired);
    }
    if (retired != nullptr && has_hazard_reference(hazards_, retired.get())) {
        // A reader still pins the old storage.  Keep the shared_ptr alive;
        // readers only dereference after revalidating the live pointer, so
        // a stale slot is safe, and reclamation waits for it to drain.
        bool queued = false;
        try {
            std::lock_guard lock(maintenance_mutex_);
            deferred_retired_.emplace_back(retired);
            queued = true;
        } catch (...) {
            // Under memory exhaustion, avoid std::terminate inside noexcept
            // by draining the pin synchronously outside maintenance_mutex_.
            queued = false;
        }
        if (queued) {
            retired.reset();
            result.reclamation_deferred = true;
        } else {
            wait_for_hazard_drain(hazards_, retired.get());
        }
    }
    return result;
}

HashResizeResult TranspositionTable::resize_locked(std::size_t megabytes,
                                                   std::shared_ptr<Storage>* retired_out) noexcept {
    HashResizeResult result;
    result.requested_mb = megabytes;
    const std::size_t normalized = normalized_size_mb(megabytes);
    const bool request_was_clamped = normalized != megabytes;
    std::shared_ptr<Storage> current = storage_;
    const std::size_t current_bytes = current == nullptr ? 0 : current->allocated_bytes;
    const std::size_t allowed_bytes = compute_allowed_hash_bytes(
        megabytes_to_bytes(normalized), current_bytes, memory_policy_, result);

    if (allowed_bytes < kBytesPerMegabyte) {
        populate_storage_stats(result, current.get());
        result.status = current == nullptr ? HashResizeStatus::disabled : HashResizeStatus::unchanged;
        if (result.reason == HashResizeReason::none) {
            result.reason = current == nullptr ? HashResizeReason::startup_unavailable :
                HashResizeReason::commit_cap;
        }
        return result;
    }

    // The allocation tracks the requested size (multiply-shift cluster
    // indexing); the reported size matches the storage.
    const std::size_t candidate_mb = rounded_size_mb(
        std::max<std::size_t>(1, bytes_to_reported_megabytes(allowed_bytes)));
    if (current != nullptr && current->size_mb == candidate_mb) {
        populate_storage_stats(result, current.get());
        result.status = candidate_mb < normalized || request_was_clamped ?
            HashResizeStatus::reduced : HashResizeStatus::unchanged;
        if (result.reason == HashResizeReason::none && request_was_clamped) {
            result.reason = HashResizeReason::request_clamped;
        }
        return result;
    }

    try {
        auto replacement = std::make_shared<Storage>(candidate_mb, memory_policy_.allocation_failure);
        populate_storage_stats(result, replacement.get());
        result.status = candidate_mb < normalized || request_was_clamped ?
            HashResizeStatus::reduced : HashResizeStatus::applied;
        if (result.reason == HashResizeReason::none && request_was_clamped) {
            result.reason = HashResizeReason::request_clamped;
        }
        // Publish the replacement first so no new reader can lease the retired
        // storage.  The caller drains or defers `retired_out` outside the
        // maintenance mutex so hashfull/size queries never stall.
        Storage* const raw = replacement.get();
        storage_ = std::move(replacement);
        hot_storage_.store(raw, std::memory_order_seq_cst);
        if (retired_out != nullptr) {
            *retired_out = std::move(current);
        }
        return result;
    } catch (...) {
        populate_storage_stats(result, current.get());
        result.status = current == nullptr ? HashResizeStatus::disabled : HashResizeStatus::unchanged;
        result.reason = HashResizeReason::allocation_failed;
        return result;
    }
}

std::size_t TranspositionTable::size_mb() const noexcept {
    std::lock_guard lock(maintenance_mutex_);
    return storage_ == nullptr ? 0 : storage_->size_mb;
}

std::size_t TranspositionTable::hashfull_permill() const noexcept {
    std::shared_ptr<Storage> storage;
    {
        std::lock_guard lock(maintenance_mutex_);
        storage = storage_;
    }
    if (storage == nullptr || storage->total_slot_count == 0) {
        return 0;
    }

    const std::uint8_t epoch = storage->clear_epoch.load(std::memory_order_relaxed);
    const std::uint64_t expected_occupied_epoch = expected_slot_occupied_epoch(epoch);
    const std::size_t sample_slots = std::min(kHashfullSampleSlots, storage->total_slot_count);
    std::size_t used = 0;
    for (std::size_t sampled = 0; sampled < sample_slots; ++sampled) {
        // Evenly spaced samples cover the whole allocation; the old
        // stride-and-stop loop never reached the tail of small tables.
        const std::size_t slot = sampled * storage->total_slot_count / sample_slots;
        const std::uint64_t w1 = storage->at(slot).word1.load(std::memory_order_relaxed);
        if ((w1 & kSlotOccupiedEpochMask) == expected_occupied_epoch) {
            ++used;
        }
    }
    return sample_slots == 0 ? 0 : used * 1000 / sample_slots;
}

void TranspositionTable::clear() noexcept {
    reap_deferred_storage();
    std::lock_guard maintenance_lock(maintenance_mutex_);
    const std::shared_ptr<Storage> storage = storage_;
    if (storage == nullptr || storage->total_slot_count == 0) {
        return;
    }

    storage->invalidate_entries_locked();
}

void TranspositionTable::new_generation() noexcept {
    // Advance the per-search replacement epoch.  This counter is internal to
    // the table; it is neither the UCI protocol generation nor a search
    // request identity (see transposition_table.hpp).
    reap_deferred_storage();
    std::lock_guard maintenance_lock(maintenance_mutex_);
    const std::shared_ptr<Storage> storage = storage_;
    if (storage == nullptr || storage->total_slot_count == 0) {
        return;
    }

    const std::uint8_t gen = storage->generation.load(std::memory_order_relaxed);
    if (gen == std::numeric_limits<std::uint8_t>::max()) {
        // Bump clear_epoch in O(1) instead of sweeping every slot on every
        // 255th search; only the full 256-epoch wraparound requires a sweep.
        storage->invalidate_entries_locked();
    } else {
        storage->generation.store(static_cast<std::uint8_t>(gen + 1U),
                                  std::memory_order_relaxed);
    }
}

void TranspositionTable::store_storage(Storage* storage, std::uint64_t key, int depth, int score,
                                       TranspositionBound bound, Move best_move, int ply, bool pv,
                                       int eval) noexcept {
    if (storage == nullptr || storage->cluster_count == 0) {
        return;
    }

    const std::uint8_t gen = storage->generation.load(std::memory_order_relaxed);
    const std::uint8_t epoch = storage->clear_epoch.load(std::memory_order_relaxed);
    const std::uint64_t expected_occupied_epoch = expected_slot_occupied_epoch(epoch);
    const std::uint64_t key_hash = mix_key_for_tag(key);
    const std::uint64_t tag4_bits = key_tag4_bits(key_hash);
    const std::uint64_t tag43_bits = key_tag43_bits(key_hash);
    const std::uint64_t tag47 = key_tag47_value(key_hash);
    const std::size_t cluster = cluster_index(key, storage->cluster_count);
    AtomicSlot* const cluster_entries = storage->cluster_base(cluster);

    const std::size_t offset_start = static_cast<std::size_t>(key) & (kClusterSize - 1U);
    std::size_t empty_offset = kClusterSize;
    std::size_t replacement_offset = 0;
    std::uint64_t replacement_tag = 0;
    std::int8_t replacement_depth = 0;
    std::uint8_t replacement_generation = 0;
    std::uint32_t replacement_priority = std::numeric_limits<std::uint32_t>::max();
    for (std::size_t step = 0; step < kClusterSize; ++step) {
        const std::size_t offset = (offset_start + step) & (kClusterSize - 1U);
        const AtomicSlot& slot = cluster_entries[offset];
        const std::uint64_t w1 = slot.word1.load(std::memory_order_relaxed);
        const bool valid = (w1 & kSlotOccupiedEpochMask) == expected_occupied_epoch;
        if (!valid) {
            if (empty_offset == kClusterSize) {
                empty_offset = offset;
            }
            continue;
        }
        const bool tag4_match = (w1 & kSlotTag4Mask) == tag4_bits;
        std::uint64_t w0_plain = 0;
        bool w0_loaded = false;
        if (tag4_match) {
            w0_plain = slot.word0.load(std::memory_order_relaxed) ^ xor_mask(w1);
            w0_loaded = true;
            if ((w0_plain & kWord0Tag43Mask) == tag43_bits) {
                const std::int8_t slot_depth =
                    static_cast<std::int8_t>(static_cast<std::uint8_t>(w1 >> 16U));
                const bool keeps_deeper_entry = slot_depth > depth;
                bool keeps_equal_exact_entry = false;
                if (!keeps_deeper_entry && slot_depth == depth &&
                    bound != TranspositionBound::exact) {
                    const std::uint8_t bound_raw = static_cast<std::uint8_t>((w1 >> 56U) & 0x3ULL);
                    keeps_equal_exact_entry =
                        bound_raw <= std::to_underlying(TranspositionBound::upper) &&
                        static_cast<TranspositionBound>(bound_raw) == TranspositionBound::exact;
                }
                if (keeps_deeper_entry || keeps_equal_exact_entry) {
                    const std::uint8_t slot_gen = static_cast<std::uint8_t>(w1 >> 24U);
                    if (slot_gen != gen) {
                        const std::uint64_t refreshed_w1 =
                            (w1 & ~(std::uint64_t{0xFFU} << 24U)) |
                            (static_cast<std::uint64_t>(gen) << 24U);
                        write_slot(cluster_entries[offset], w0_plain, refreshed_w1);
                    }
                    return;
                }
                const std::uint64_t new_w0 = pack_word0(score_for_storage(score, ply), tag43_bits);
                const std::uint64_t new_w1 = pack_word1(
                    pack_eval(eval), pack_depth(depth), gen, epoch, best_move, bound, pv, tag4_bits);
                write_slot(cluster_entries[offset], new_w0, new_w1);
                return;
            }
        }

        if (empty_offset != kClusterSize) {
            continue;
        }
        // Prefer stale generations, then shallow entries.  Only load and decode
        // word0 when (age_rank, depth_rank) can beat or tie the current victim.
        const std::uint8_t slot_gen = static_cast<std::uint8_t>(w1 >> 24U);
        const std::int8_t slot_depth =
            static_cast<std::int8_t>(static_cast<std::uint8_t>(w1 >> 16U));
        const std::uint32_t age_rank = (slot_gen == gen) ? 1U : 0U;
        const std::uint32_t depth_rank =
            slot_depth > 0 ? static_cast<std::uint32_t>(slot_depth) : 0U;
        const std::uint32_t base_priority = (age_rank << 24U) | (depth_rank << 8U);
        if (base_priority > (replacement_priority & ~std::uint32_t{0xFFU})) {
            continue;
        }
        if (!w0_loaded) {
            w0_plain = slot.word0.load(std::memory_order_relaxed) ^ xor_mask(w1);
        }
        const std::uint64_t slot_tag = slot_tag47_value(w0_plain, w1);
        const std::uint32_t priority =
            base_priority | (static_cast<std::uint32_t>(slot_tag) & 0xFFU);
        if (priority < replacement_priority) {
            replacement_priority = priority;
            replacement_offset = offset;
            replacement_generation = slot_gen;
            replacement_depth = slot_depth;
            replacement_tag = slot_tag;
        }
    }

    const std::size_t target_offset = empty_offset != kClusterSize ?
        empty_offset : replacement_offset;
    if (empty_offset == kClusterSize) {
        const bool older_generation = replacement_generation != gen;
        const bool deeper = depth > replacement_depth;
        const bool deterministic_tie_break =
            depth == replacement_depth && tag47 < replacement_tag;
        if (!older_generation && !deeper && !deterministic_tie_break) {
            return;
        }
    }
    const std::uint64_t new_w0 = pack_word0(score_for_storage(score, ply), tag43_bits);
    const std::uint64_t new_w1 = pack_word1(
        pack_eval(eval), pack_depth(depth), gen, epoch, best_move, bound, pv, tag4_bits);
    write_slot(cluster_entries[target_offset], new_w0, new_w1);
}

void TranspositionTable::store_exclusive(Storage* storage, std::uint64_t key, int depth,
                                         int score, TranspositionBound bound, Move best_move,
                                         int ply, bool pv, int eval) noexcept {
#ifndef NDEBUG
    assert_exclusive_session_owner();
#endif
    store_storage(storage, key, depth, score, bound, best_move, ply, pv, eval);
}

void TranspositionTable::store_pinned(Storage* storage, std::uint64_t key, int depth,
                                      int score, TranspositionBound bound, Move best_move,
                                      int ply, bool pv, int eval) noexcept {
    store_storage(storage, key, depth, score, bound, best_move, ply, pv, eval);
}

void TranspositionTable::store(std::uint64_t key, int depth, int score, TranspositionBound bound,
                               Move best_move, int ply, bool pv, int eval,
                               TranspositionAccessMode mode) noexcept {
#ifndef NDEBUG
    if (mode == TranspositionAccessMode::exclusive) {
        assert_exclusive_session_owner();
    }
#else
    (void)mode;
#endif
    const Lease lease(*this);
    store_storage(lease.storage(), key, depth, score, bound, best_move, ply, pv, eval);
}

std::optional<TranspositionEntry> TranspositionTable::probe_storage(
    const Storage* storage, std::uint64_t key, int ply) noexcept {
    if (storage == nullptr || storage->cluster_count == 0) {
        return std::nullopt;
    }

    const std::uint8_t epoch = storage->clear_epoch.load(std::memory_order_relaxed);
    const std::uint64_t key_hash = mix_key_for_tag(key);
    const std::uint64_t expected_probe = expected_slot_occupied_epoch(epoch) |
        key_tag4_bits(key_hash);
    const std::uint64_t expected_tag43 = key_tag43_bits(key_hash);
    const std::size_t cluster = cluster_index(key, storage->cluster_count);
    const AtomicSlot* const cluster_entries = storage->cluster_base(cluster);

    const std::size_t offset_start = static_cast<std::size_t>(key) & (kClusterSize - 1U);
    for (std::size_t step = 0; step < kClusterSize; ++step) {
        const std::size_t offset = (offset_start + step) & (kClusterSize - 1U);
        const AtomicSlot& slot = cluster_entries[offset];
        const std::uint64_t w1 = slot.word1.load(std::memory_order_relaxed);
        if ((w1 & kSlotProbeCheckMask) != expected_probe) {
            continue;
        }
        const std::uint64_t w0_plain =
            slot.word0.load(std::memory_order_relaxed) ^ xor_mask(w1);
        if ((w0_plain & kWord0Tag43Mask) != expected_tag43) {
            continue;
        }
        const std::uint8_t gen = storage->generation.load(std::memory_order_relaxed);
        TranspositionEntry result;
        result.key = key;
        result.score = score_for_probe(unpack_score(w0_plain), ply);
        result.best_move = unpack_move(static_cast<std::uint16_t>((w1 >> 40U) & 0xFFFFULL));
        result.eval = static_cast<std::int16_t>(static_cast<std::uint16_t>(w1 & 0xFFFFULL));
        result.depth = static_cast<std::int8_t>(static_cast<std::uint8_t>((w1 >> 16U) & 0xFFULL));
        const std::uint8_t slot_gen = static_cast<std::uint8_t>((w1 >> 24U) & 0xFFULL);
        result.generation = slot_gen;
        result.generation_age = static_cast<std::uint8_t>(gen - slot_gen);
        const std::uint8_t bound_raw = static_cast<std::uint8_t>((w1 >> 56U) & 0x3ULL);
        result.bound = bound_raw <= std::to_underlying(TranspositionBound::upper) ?
            static_cast<TranspositionBound>(bound_raw) :
            TranspositionBound::exact;
        result.occupied = true;
        result.pv = ((w1 >> 59U) & 0x1ULL) != 0U;
        return result;
    }
    return std::nullopt;
}

std::optional<TranspositionEntry> TranspositionTable::probe_exclusive(
    Storage* storage, std::uint64_t key, int ply) const noexcept {
#ifndef NDEBUG
    assert_exclusive_session_owner();
#endif
    return probe_storage(storage, key, ply);
}

std::optional<TranspositionEntry> TranspositionTable::probe_pinned(
    Storage* storage, std::uint64_t key, int ply) const noexcept {
    return probe_storage(storage, key, ply);
}

std::optional<TranspositionEntry> TranspositionTable::probe(
    std::uint64_t key, int ply, TranspositionAccessMode mode) const noexcept {
#ifndef NDEBUG
    if (mode == TranspositionAccessMode::exclusive) {
        assert_exclusive_session_owner();
    }
#else
    (void)mode;
#endif
    const Lease lease(*this);
    return probe_storage(lease.storage(), key, ply);
}

void TranspositionTable::prefetch_storage(const Storage* storage, std::uint64_t key) noexcept {
    if (storage == nullptr || storage->cluster_count == 0) {
        return;
    }
    const std::size_t cluster = cluster_index(key, storage->cluster_count);
    KOI_TT_PREFETCH(storage->cluster_base(cluster));
}

void TranspositionTable::prefetch(std::uint64_t key) const noexcept {
    // Resolve the address under the same hazard lease as the probe: a resize
    // may run during a concurrent search, so a lease-free read could touch
    // retired storage.
    const Lease lease(*this);
    prefetch_storage(lease.storage(), key);
}

void TranspositionTable::prefetch_exclusive(Storage* storage, std::uint64_t key) const noexcept {
    prefetch_storage(storage, key);
}

void TranspositionTable::prefetch_pinned(Storage* storage, std::uint64_t key) const noexcept {
    prefetch_storage(storage, key);
}

} // namespace koi
