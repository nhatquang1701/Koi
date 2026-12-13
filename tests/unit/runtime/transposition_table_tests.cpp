// Focused unit coverage for the striped transposition table: entry round trips,
// mate-score normalisation, replacement generational ordering, Clear Hash and
// resizing.  These behaviours are otherwise only reachable through a full
// search, where failures are hard to localise.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>

#include "koi/detail/search_table_access.hpp"
#include "koi/move.hpp"
#include "koi/transposition_table.hpp"
#include "koi_test_support.hpp"

namespace {

using koi::Move;
using koi::TranspositionBound;
using koi::TranspositionTable;
using koi::detail::SearchTableAccess;
using koi::test::require;

[[nodiscard]] Move parse_move(std::string_view text) {
    return koi::test::require_value(Move::parse_uci(text), "test move must parse");
}

void test_store_and_probe_round_trip() {
    TranspositionTable table(1);
    const Move move = parse_move("e2e4");

    table.store(0x1234ULL, 7, 42, TranspositionBound::exact, move, 0, true);

    const auto entry =
        koi::test::require_value(table.probe(0x1234ULL), "a stored entry must probe");
    require(entry.key == 0x1234ULL, "probe must return the stored key");
    require(entry.depth == 7, "probe must return the stored depth");
    require(entry.score == 42, "probe must return the stored score");
    require(entry.bound == TranspositionBound::exact, "probe must return the stored bound");
    require(entry.best_move.uci() == "e2e4", "probe must return the stored move");
    require(entry.occupied, "a probed entry must be occupied");
    require(entry.pv, "probe must return the stored PV flag");
    require(entry.generation_age == 0, "an entry stored in the current epoch must have age zero");
    require(!table.probe(0x9999ULL).has_value(), "unknown keys must not probe");
}

void test_mate_scores_are_normalised_by_ply() {
    TranspositionTable table(1);
    const Move move = parse_move("a1a2");

    // Mate scores are stored relative to the root and restored at probe time, so
    // a probe at the storing ply must return exactly the stored score.
    table.store(11, 5, 99997, TranspositionBound::exact, move, 2);
    require(koi::test::require_value(table.probe(11, 2), "the mate entry must probe").score == 99997,
            "a mate score must round trip at its own ply");
    require(koi::test::require_value(table.probe(11, 0), "the mate entry must probe").score == 99999,
            "the root-relative mate score must grow with the storing ply");

    table.store(12, 5, -99997, TranspositionBound::exact, move, 3);
    require(koi::test::require_value(table.probe(12, 3), "the losing mate entry must probe").score ==
                -99997,
            "a negative mate score must round trip at its own ply");
    require(koi::test::require_value(table.probe(12, 0), "the losing mate entry must probe").score ==
                -100000,
            "the root-relative losing mate score must move away from zero");
}

void test_deeper_entries_survive_shallower_stores() {
    TranspositionTable table(1);
    const Move move = parse_move("e2e4");

    table.store(7, 3, 10, TranspositionBound::exact, move);
    table.store(7, 5, 20, TranspositionBound::exact, move);
    require(koi::test::require_value(table.probe(7), "the deeper entry must probe").depth == 5,
            "a deeper store must replace a shallower entry");

    table.store(7, 4, 30, TranspositionBound::exact, move);
    const auto entry = koi::test::require_value(table.probe(7), "the deeper entry must survive");
    require(entry.depth == 5 && entry.score == 20,
            "a shallower store must not displace a deeper exact entry");
}

void test_new_generation_ages_entries() {
    TranspositionTable table(1);
    const Move move = parse_move("e2e4");

    table.store(21, 4, 1, TranspositionBound::lower, move);
    require(koi::test::require_value(table.probe(21), "the entry must probe").generation_age == 0,
            "an entry stored this epoch must start at age zero");

    table.new_generation();
    require(koi::test::require_value(table.probe(21), "the entry must survive a new epoch")
                .generation_age == 1,
            "a new search epoch must age the entry by one");

    table.new_generation();
    require(koi::test::require_value(table.probe(21), "the entry must survive two epochs")
                .generation_age == 2,
            "each search epoch must age the entry further");
}

void test_clear_invalidates_entries_and_resets_hashfull() {
    TranspositionTable table(1);
    const Move move = parse_move("e2e4");

    // Writing far more keys than the one-megabyte table has slots guarantees
    // every sampled slot holds a current-epoch entry.
    for (std::uint64_t key = 0; key < 131072; ++key) {
        table.store(key, 1, 0, TranspositionBound::exact, move);
    }
    require(table.hashfull_permill() == 1000,
            "a fully populated table must report full hashfull occupancy");

    table.clear();
    require(table.hashfull_permill() == 0, "Clear Hash must reset the reported occupancy");
    require(!table.probe(0).has_value(), "Clear Hash must invalidate stored entries");
}

void test_resize_changes_the_reported_size() {
    TranspositionTable table(1);
    require(table.size_mb() == 1, "the table must start at the requested size");

    (void)table.set_size_mb(2);
    require(table.size_mb() == 2, "a larger request must be applied");

    (void)table.set_size_mb(0);
    require(table.size_mb() == 1, "requests below the minimum must clamp to one megabyte");
}

void test_size_tracks_the_request() {
    // The allocation tracks the requested size; the reported size rounds to
    // the nearest megabyte so it matches the request even when non-power-of-two
    // 64-byte cluster counts land slightly under a whole megabyte.
    TranspositionTable table(3);
    require(table.size_mb() == 3, "a three megabyte request must be applied");

    (void)table.set_size_mb(5);
    require(table.size_mb() == 5, "a five megabyte request must be applied");

    (void)table.set_size_mb(7);
    require(table.size_mb() == 7, "a seven megabyte request must be applied");

    // A prefetch is advisory: it must be safe before a probe and must not
    // change what the probe finds.
    const Move move = parse_move("e2e4");
    table.prefetch(0xABCDULL);
    table.store(0xABCDULL, 6, 12, TranspositionBound::exact, move);
    table.prefetch(0xABCDULL);
    require(koi::test::require_value(table.probe(0xABCDULL),
                                     "prefetch must not disturb a probe")
                .score == 12,
            "a prefetched probe must return the stored entry");
}

void test_cluster_masking_covers_every_slot() {
    TranspositionTable table(2);
    const Move move = parse_move("e2e4");

    // Fewer keys than clusters, so every stored key must survive without a
    // replacement collision; this catches a mask/segment-address mistake.
    for (std::uint64_t key = 0; key < 4096; ++key) {
        table.store(key, 2, static_cast<int>(key), TranspositionBound::exact, move);
    }
    for (std::uint64_t key = 0; key < 4096; ++key) {
        require(table.probe(key).has_value(), "every stored key must probe");
    }
}

void test_concurrent_store_and_probe_is_safe() {
    TranspositionTable table(1);
    const Move move = parse_move("e2e4");
    constexpr std::uint64_t kThreads = 4;
    constexpr std::uint64_t kPerThread = 512;

    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (std::uint64_t thread = 0; thread < kThreads; ++thread) {
        workers.emplace_back([&table, move, thread]() {
            const std::uint64_t base = 0x100000ULL * (thread + 1);
            for (std::uint64_t index = 0; index < kPerThread; ++index) {
                table.store(base + index, 2, static_cast<int>(index), TranspositionBound::lower,
                            move);
                (void)table.probe(base + index);
            }
        });
    }
    for (std::thread& worker : workers) {
        worker.join();
    }

    for (std::uint64_t thread = 0; thread < kThreads; ++thread) {
        const std::uint64_t base = 0x100000ULL * (thread + 1);
        require(table.probe(base).has_value(), "concurrently stored entries must survive");
    }
}

void test_exclusive_access_round_trips_through_the_session_pin() {
    TranspositionTable table(1);
    SearchTableAccess access(table);
    const Move move = parse_move("e2e4");

    // Exclusive mode must behave like locked mode for entry values while it
    // serves accesses from its session pin instead of a per-access lease.
    access.set_exclusive(true);
    access.store(0xE4E4ULL, 6, 55, TranspositionBound::lower, move, 1, true, 321);
    const auto entry = koi::test::require_value(access.probe(0xE4E4ULL, 1),
                                                "an exclusive session must probe its stores");
    require(entry.key == 0xE4E4ULL, "the pinned probe must return the stored key");
    require(entry.depth == 6 && entry.score == 55,
            "the pinned probe must return the stored depth and score");
    require(entry.bound == TranspositionBound::lower, "the pinned probe must return the bound");
    require(entry.best_move.uci() == "e2e4", "the pinned probe must return the stored move");
    require(entry.eval == 321, "the pinned probe must return the stored evaluation");
    require(entry.pv, "the pinned probe must return the stored PV flag");
    require(entry.generation_age == 0, "an entry stored in the current epoch must have age zero");

    // Releasing the session must leave the entries behind for locked readers.
    access.set_exclusive(false);
    require(koi::test::require_value(table.probe(0xE4E4ULL, 1),
                                     "a released session must leave its entries behind")
                .depth == 6,
            "entries stored through the pin must remain visible through the locked path");
}

void test_try_resize_defers_reclamation_while_pinned() {
    TranspositionTable table(1);
    SearchTableAccess access(table);
    const Move move = parse_move("e2e4");

    access.set_exclusive(true);
    access.store(0x61ULL, 4, 12, TranspositionBound::exact, move, 0, false, 7);

    // The non-blocking resize publishes the new storage immediately; the old
    // storage stays alive because the session pin still references it.
    const koi::HashResizeResult deferred = table.try_set_size_mb(2);
    require(deferred.reclamation_deferred,
            "a pinned reader must defer retired-storage reclamation");
    require(table.size_mb() == 2, "the new storage must be live immediately");

    // The pinned view still reads its own (retained) storage safely.
    const auto pinned_entry = access.probe(0x61ULL);
    require(pinned_entry.has_value() && pinned_entry->depth == 4,
            "the pinned reader must remain valid on the retired storage");

    access.set_exclusive(false);
    const koi::HashResizeResult reaped = table.try_set_size_mb(2);
    require(!reaped.reclamation_deferred,
            "reclamation must complete once the pinned reader is released");
    require(table.size_mb() == 2, "the table must remain usable after reclamation");

    table.store(0x62ULL, 5, 20, TranspositionBound::exact, move, 0, false, 9);
    const auto entry = table.probe(0x62ULL);
    require(entry.has_value() && entry->depth == 5,
            "the resized table must accept new entries after reclamation");
}

void test_repeated_deferred_resizes_are_safe() {
    TranspositionTable table(1);
    const Move move = parse_move("e2e4");

    // Re-pin the live storage for each resize: every generation then has a
    // reader, so every resize must defer reclamation of that generation.
    for (int generation = 0; generation < 8; ++generation) {
        SearchTableAccess access(table);
        access.set_exclusive(true);
        const std::uint64_t key = 0x100ULL + static_cast<std::uint64_t>(generation);
        access.store(key, generation + 1, 12, TranspositionBound::exact, move, 0, false, 7);

        const std::size_t megabytes = 2 + static_cast<std::size_t>(generation % 3);
        const koi::HashResizeResult result = table.try_set_size_mb(megabytes);
        require(result.reclamation_deferred,
                "a pinned generation must defer retired-storage reclamation");
        require(table.size_mb() == megabytes,
                "each non-blocking resize must publish its requested size");
        const auto entry = access.probe(key);
        require(entry.has_value() && entry->depth == generation + 1,
                "the pinned view must remain valid across repeated resizes");
        access.set_exclusive(false);
    }

    // With no reader left, the next maintenance call drains every retained
    // generation without blocking.
    const koi::HashResizeResult drained = table.try_set_size_mb(2);
    require(!drained.reclamation_deferred,
            "reclamation must drain once the pinned readers are released");
    table.store(0x200ULL, 5, 20, TranspositionBound::exact, move, 0, false, 9);
    const auto entry = table.probe(0x200ULL);
    require(entry.has_value() && entry->depth == 5,
            "the table must remain usable after multi-generation reclamation");
}

void test_exclusive_session_pin_blocks_resize_until_release() {
    TranspositionTable table(1);
    SearchTableAccess access(table);
    const Move move = parse_move("e2e4");

    access.set_exclusive(true);
    access.store(0x51ULL, 4, 12, TranspositionBound::exact, move, 0, false, 7);

    // A resize publishes the replacement storage and then waits for the
    // retired storage to leave every hazard slot; the session pin holds its
    // slot, so the resize cannot complete while the session is pinned.
    std::atomic<bool> resize_started = false;
    std::atomic<bool> resize_finished = false;
    std::thread resizer([&table, &resize_started, &resize_finished]() {
        resize_started.store(true, std::memory_order_release);
        (void)table.set_size_mb(2);
        resize_finished.store(true, std::memory_order_release);
    });
    while (!resize_started.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    const auto blocked_deadline = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(100);
    while (!resize_finished.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < blocked_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const bool blocked_while_pinned = !resize_finished.load(std::memory_order_acquire);

    // Releasing the pin clears the hazard slot, so the waiting resize can
    // complete; the wait bound below is generous, not a timing assertion.
    access.set_exclusive(false);
    const auto completion_deadline = std::chrono::steady_clock::now() +
        std::chrono::seconds(2);
    while (!resize_finished.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < completion_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    resizer.join();

    require(blocked_while_pinned,
            "a resize must not complete while an exclusive session pin is held");
    require(resize_finished.load(std::memory_order_acquire),
            "the resize must complete once the exclusive session pin is released");
    require(table.size_mb() == 2, "the completed resize must report the new size");
    require(!table.probe(0x51ULL).has_value(),
            "the resized table must remain usable after the session");
}

void test_nested_locked_access_preserves_session_pin() {
    TranspositionTable table(1);
    SearchTableAccess access(table);
    const Move move = parse_move("e2e4");

    access.set_exclusive(true);
    access.store(0x71ULL, 5, 19, TranspositionBound::exact, move, 0, false, 7);

    // Locked probe/prefetch/store on the same thread construct temporary Lease
    // guards while the outer SessionLease owns the thread's hazard slot.
    // Tearing down those nested leases must leave the outer session pin intact.
    table.prefetch(0x71ULL);
    const auto nested_probe = table.probe(0x71ULL);
    require(nested_probe.has_value() && nested_probe->depth == 5,
            "nested locked probe while pinned must observe the active table");
    table.store(0x72ULL, 3, -9, TranspositionBound::lower, move);

    const koi::HashResizeResult deferred = table.try_set_size_mb(2);
    require(deferred.reclamation_deferred,
            "nested locked Lease teardown must not clear an active SessionLease pin");

    access.set_exclusive(false);
    table.new_generation();
    table.clear();
    const koi::HashResizeResult drained = table.try_set_size_mb(3);
    require(!drained.reclamation_deferred,
            "drained retired storages must reap cleanly once the session ends");
    table.store(0x73ULL, 4, 21, TranspositionBound::exact, move);
    const auto post = table.probe(0x73ULL);
    require(post.has_value() && post->score == 21,
            "the table must remain usable after nested-lease resize and reaping");
}

void test_default_memory_snapshot_populates_host_ram() {
    TranspositionTable table(1);
    const koi::HashResizeResult result = table.set_size_mb(1);
#if defined(_WIN32) || defined(__linux__) || defined(__APPLE__)
    require(result.total_physical_bytes > 0,
            "default memory snapshot must report physical RAM on desktop platforms");
#else
    (void)result;
#endif
}

void test_scoped_session_pin_refreshes_across_concurrent_resize() {
    TranspositionTable table(1);
    const Move move = parse_move("e2e4");
    std::atomic<bool> invalid_entry{false};
    std::vector<std::thread> workers;
    constexpr std::uint64_t kWorkers = 3;
    for (std::uint64_t worker = 0; worker < kWorkers; ++worker) {
        workers.emplace_back([&table, &invalid_entry, move, worker] {
            SearchTableAccess access(table);
            SearchTableAccess::ScopedSessionPin pin(access);
            for (std::uint64_t iter = 0; iter < 2'000; ++iter) {
                if ((iter & 15ULL) == 0ULL) {
                    access.refresh_pin_if_resized();
                }
                const std::uint64_t key = (worker + 11ULL) * 0x100000001b3ULL + iter;
                access.store(key, static_cast<int>(iter % 7), static_cast<int>(worker),
                             TranspositionBound::exact, move);
                if (const auto entry = access.probe(key);
                    entry.has_value() && entry->key != key) {
                    invalid_entry.store(true, std::memory_order_relaxed);
                }
            }
        });
    }
    for (int resize = 0; resize < 16; ++resize) {
        const std::size_t megabytes = resize % 2 == 0 ? 1 : 2;
        (void)table.set_size_mb(megabytes);
        require(table.size_mb() == megabytes,
                "concurrent ScopedSessionPin must refresh promptly during blocking resize");
    }
    for (std::thread& worker : workers) {
        worker.join();
    }
    require(!invalid_entry.load(std::memory_order_relaxed),
            "concurrent ScopedSessionPin probes must never observe mismatched keys");
    table.store(0x9999ULL, 3, 42, TranspositionBound::exact, move);
    const auto post = table.probe(0x9999ULL);
    require(post.has_value() && post->score == 42,
            "table must remain usable after pinned workers drain across resizes");
}

void test_clear_and_generation_wraparound_purge_stale_entries() {
    TranspositionTable table(1);
    const Move move = parse_move("e2e4");

    // Populate entries in epoch 0 / generation 1, then wrap clear_epoch a full
    // 8-bit cycle (256 clears) and verify no epoch-0 entry resurrects.
    for (std::uint64_t key = 1; key <= 512; ++key) {
        table.store(key, 4, static_cast<int>(key), TranspositionBound::exact, move);
    }
    for (int i = 0; i < 256; ++i) {
        table.clear();
    }
    require(table.hashfull_permill() == 0,
            "256 clears wrapping clear_epoch to 0 must keep hashfull at zero");
    for (std::uint64_t key = 1; key <= 512; ++key) {
        require(!table.probe(key).has_value(),
                "clear_epoch wraparound must not resurrect stale epoch-0 entries");
    }

    // Wrap generation across 255 -> 1 and verify stale gen-1 entries are purged
    // while new stores start fresh at generation_age == 0.
    table.store(0xCAFEULL, 5, 77, TranspositionBound::exact, move);
    for (int i = 0; i < 255; ++i) {
        table.new_generation();
    }
    require(!table.probe(0xCAFEULL).has_value(),
            "generation wraparound must invalidate stale entries before resetting to 1");
    require(table.hashfull_permill() == 0,
            "generation wraparound must reset hashfull to zero");
    table.store(0xBEEFULL, 6, 88, TranspositionBound::exact, move);
    const auto fresh = koi::test::require_value(
        table.probe(0xBEEFULL), "post-wraparound store must probe cleanly");
    require(fresh.score == 88 && fresh.generation == 1 && fresh.generation_age == 0,
            "post-wraparound entry must report score, generation 1, and zero age");

    // Verify generation wraparound crossing clear_epoch 255 -> 0 also sweeps
    // stale epoch-0 entries without resurrecting them.
    TranspositionTable epoch_wrap_table(1);
    for (std::uint64_t key = 1; key <= 128; ++key) {
        epoch_wrap_table.store(key, 4, static_cast<int>(key), TranspositionBound::exact, move);
    }
    for (int i = 0; i < 255; ++i) {
        epoch_wrap_table.clear();
    }
    // Now clear_epoch == 255 and generation == 1; 255 new_generation() calls wrap
    // both generation (255 -> 1) and clear_epoch (255 -> 0).
    for (int i = 0; i < 255; ++i) {
        epoch_wrap_table.new_generation();
    }
    require(epoch_wrap_table.hashfull_permill() == 0,
            "generation wraparound crossing clear_epoch 255 -> 0 must leave hashfull at zero");
    for (std::uint64_t key = 1; key <= 128; ++key) {
        require(!epoch_wrap_table.probe(key).has_value(),
                "generation wraparound crossing clear_epoch 255 -> 0 must not resurrect epoch-0 entries");
    }

    // Clear Hash must also reset the generation counter back to 1 so fresh
    // games never inherit a near-wraparound generation from prior games.
    for (int i = 0; i < 40; ++i) {
        table.new_generation();
    }
    table.clear();
    table.store(0xFACEULL, 5, 19, TranspositionBound::exact, move);
    const auto after_clear = koi::test::require_value(
        table.probe(0xFACEULL), "post-clear store must probe cleanly");
    require(after_clear.generation == 1 && after_clear.generation_age == 0,
            "clear must reset generation back to 1");
}

void test_packed_field_boundaries_and_clamping() {
    TranspositionTable table(1);
    constexpr int kMinScore = -(1 << 20);
    constexpr int kMaxScore = (1 << 20) - 1;

    // Move::no_move() (0xFFFF sentinel) and all four promotion encodings.
    const std::array<Move, 5> moves{{
        Move::no_move(),
        parse_move("a7a8n"),
        parse_move("a7a8b"),
        parse_move("a7a8r"),
        parse_move("a7a8q"),
    }};
    for (std::size_t idx = 0; idx < moves.size(); ++idx) {
        const std::uint64_t key = 0x5000ULL + idx;
        const TranspositionBound bound = idx % 3 == 0 ? TranspositionBound::exact :
            (idx % 3 == 1 ? TranspositionBound::lower : TranspositionBound::upper);
        const bool pv = (idx & 1U) != 0U;
        table.store(key, 4, 17, bound, moves[idx], 0, pv, koi::kNoEvaluation);
        const auto probed = koi::test::require_value(
            table.probe(key, 0), "packed move/bound/pv boundary entry must probe");
        require(probed.best_move == moves[idx], "packed move must round-trip losslessly");
        require(probed.bound == bound, "packed TranspositionBound must round-trip losslessly");
        require(probed.pv == pv, "packed PV flag must round-trip losslessly");
        require(probed.eval == koi::kNoEvaluation,
                "kNoEvaluation sentinel must round-trip losslessly");
    }

    // 21-bit signed score min/max and clamping at ply == 0.
    table.store(0x5100ULL, 1, kMinScore, TranspositionBound::upper, Move::no_move(), 0, false,
                -32'767);
    table.store(0x5101ULL, 1, kMaxScore, TranspositionBound::lower, Move::no_move(), 0, true,
                32'767);
    table.store(0x5102ULL, 1, kMinScore - 500'000, TranspositionBound::upper, Move::no_move(), 0,
                false, -40'000);
    table.store(0x5103ULL, 1, kMaxScore + 500'000, TranspositionBound::lower, Move::no_move(), 0,
                true, 40'000);
    const auto s_min = koi::test::require_value(table.probe(0x5100ULL, 0), "min score must probe");
    const auto s_max = koi::test::require_value(table.probe(0x5101ULL, 0), "max score must probe");
    const auto s_low = koi::test::require_value(table.probe(0x5102ULL, 0), "clamped low score must probe");
    const auto s_hi = koi::test::require_value(table.probe(0x5103ULL, 0), "clamped high score must probe");
    require(s_min.score == kMinScore && s_min.eval == -32'767,
            "minimum 21-bit score and -32767 eval must round-trip");
    require(s_max.score == kMaxScore && s_max.eval == 32'767,
            "maximum 21-bit score and +32767 eval must round-trip");
    require(s_low.score == kMinScore && s_low.eval == -32'767,
            "below-range score and eval must clamp instead of wrapping");
    require(s_hi.score == kMaxScore && s_hi.eval == 32'767,
            "above-range score and eval must clamp instead of wrapping");

    // int8_t depth boundaries and clamping.
    table.store(0x5200ULL, -128, 0, TranspositionBound::exact, Move::no_move());
    table.store(0x5201ULL, 0, 0, TranspositionBound::exact, Move::no_move());
    table.store(0x5202ULL, 127, 0, TranspositionBound::exact, Move::no_move());
    table.store(0x5203ULL, -200, 0, TranspositionBound::exact, Move::no_move());
    table.store(0x5204ULL, 200, 0, TranspositionBound::exact, Move::no_move());
    require(koi::test::require_value(table.probe(0x5200ULL), "depth -128").depth == -128 &&
                koi::test::require_value(table.probe(0x5201ULL), "depth 0").depth == 0 &&
                koi::test::require_value(table.probe(0x5202ULL), "depth 127").depth == 127 &&
                koi::test::require_value(table.probe(0x5203ULL), "depth -200").depth == -128 &&
                koi::test::require_value(table.probe(0x5204ULL), "depth 200").depth == 127,
            "packed depth must preserve [-128, 127] and clamp out-of-range values");
}

void test_same_key_replacement_and_cluster_eviction_policy() {
    TranspositionTable table(1);
    const Move e2e4 = parse_move("e2e4");
    const Move d2d4 = parse_move("d2d4");

    // Same-key equal-depth exact entry must survive lower/upper bounds while
    // refreshing its generation age, whereas equal-depth exact must overwrite.
    constexpr std::uint64_t exact_key = 0x7777ULL;
    table.store(exact_key, 6, 100, TranspositionBound::exact, e2e4);
    table.new_generation();
    require(koi::test::require_value(table.probe(exact_key), "aged exact").generation_age == 1,
            "entry must age after new_generation");

    table.store(exact_key, 6, 200, TranspositionBound::lower, d2d4);
    const auto after_lower = koi::test::require_value(table.probe(exact_key), "exact after lower");
    require(after_lower.bound == TranspositionBound::exact && after_lower.score == 100 &&
                after_lower.best_move == e2e4 && after_lower.generation_age == 0,
            "equal-depth lower bound must preserve exact entry and refresh generation");

    table.new_generation();
    table.store(exact_key, 6, -200, TranspositionBound::upper, d2d4);
    const auto after_upper = koi::test::require_value(table.probe(exact_key), "exact after upper");
    require(after_upper.bound == TranspositionBound::exact && after_upper.score == 100 &&
                after_upper.generation_age == 0,
            "equal-depth upper bound must preserve exact entry and refresh generation");

    table.store(exact_key, 6, 300, TranspositionBound::exact, d2d4);
    const auto after_exact = koi::test::require_value(table.probe(exact_key), "exact overwrite");
    require(after_exact.score == 300 && after_exact.best_move == d2d4,
            "equal-depth exact store must replace prior exact entry");

    // Keys with (lo32 ^ hi32) == 0 all hash to cluster 0 regardless of table
    // size, while mix_key_for_tag produces distinct 47-bit tags.
    const auto same_cluster_key = [](const std::uint64_t id) noexcept {
        return (id << 32U) | id;
    };
    TranspositionTable cluster_table(1);
    const std::uint64_t k1 = same_cluster_key(1);
    const std::uint64_t k2 = same_cluster_key(2);
    const std::uint64_t k3 = same_cluster_key(3);
    const std::uint64_t k4 = same_cluster_key(4);
    const std::uint64_t k5 = same_cluster_key(5);
    const std::uint64_t k6 = same_cluster_key(6);
    const std::uint64_t k7 = same_cluster_key(7);

    // Fill all 4 cluster slots: k1 is deep (depth 8) from the prior epoch,
    // k2/k3/k4 are current-epoch entries at depths 4/6/5.
    cluster_table.store(k1, 8, 10, TranspositionBound::exact, e2e4);
    cluster_table.new_generation();
    cluster_table.store(k2, 4, 20, TranspositionBound::exact, e2e4);
    cluster_table.store(k3, 6, 30, TranspositionBound::exact, e2e4);
    cluster_table.store(k4, 5, 40, TranspositionBound::exact, e2e4);

    // k5 (depth 2, current epoch) must evict stale k1 rather than any fresher entry.
    cluster_table.store(k5, 2, 50, TranspositionBound::exact, e2e4);
    require(!cluster_table.probe(k1).has_value(),
            "cluster eviction must prefer a stale-generation slot over current-generation slots");
    require(cluster_table.probe(k2).has_value() && cluster_table.probe(k3).has_value() &&
                cluster_table.probe(k4).has_value() && cluster_table.probe(k5).has_value(),
            "current-generation cluster entries must survive stale-slot eviction");

    // All 4 slots are now current-epoch (depths 4, 6, 5, 2); k6 (depth 3) must
    // evict the shallowest slot (k5, depth 2).
    cluster_table.store(k6, 3, 60, TranspositionBound::exact, e2e4);
    require(!cluster_table.probe(k5).has_value() && cluster_table.probe(k6).has_value() &&
                cluster_table.probe(k2).has_value() && cluster_table.probe(k3).has_value() &&
                cluster_table.probe(k4).has_value(),
            "among current-generation slots, eviction must target the shallowest entry");

    // Now all 4 slots are current-epoch with depths >= 3; a shallower depth-1
    // store must be rejected without disturbing any existing slot.
    cluster_table.store(k7, 1, 70, TranspositionBound::exact, e2e4);
    require(!cluster_table.probe(k7).has_value() && cluster_table.probe(k2).has_value() &&
                cluster_table.probe(k3).has_value() && cluster_table.probe(k4).has_value() &&
                cluster_table.probe(k6).has_value(),
            "a shallower current-generation store must not evict deeper current-generation entries");
}

void test_hash_memory_policy_caps_and_allocation_failures() {
    constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
    const Move e2e4 = parse_move("e2e4");

    // Physical memory cap: total RAM = 16 MiB => 25% cap = 4 MiB.
    {
        koi::HashMemoryPolicy phys_policy;
        phys_policy.memory_provider = [] {
            return koi::HashMemorySnapshot{16ULL * kMiB, 16ULL * kMiB, 64ULL * kMiB};
        };
        TranspositionTable table(1, phys_policy);
        const koi::HashResizeResult res = table.set_size_mb(16);
        require(res.status == koi::HashResizeStatus::reduced &&
                    res.reason == koi::HashResizeReason::physical_memory_cap &&
                    res.effective_mb == 4 && table.size_mb() == 4,
                "physical memory cap must reduce oversized resize to 25% of total RAM");
    }

    // Commit cap: available commit = 7 MiB with 1 MiB currently allocated =>
    // (7 - 1) / 2 = 3 MiB cap.
    {
        koi::HashMemoryPolicy commit_policy;
        commit_policy.memory_provider = [] {
            return koi::HashMemorySnapshot{1024ULL * kMiB, 1024ULL * kMiB, 7ULL * kMiB};
        };
        TranspositionTable table(1, commit_policy);
        const koi::HashResizeResult res = table.set_size_mb(16);
        require(res.status == koi::HashResizeStatus::reduced &&
                    res.reason == koi::HashResizeReason::commit_cap &&
                    res.effective_mb == 3 && table.size_mb() == 3,
                "commit cap must limit resize to half of remaining available commit");
    }

    // Allocation failure on resize preserves existing storage and entries.
    {
        bool fail_alloc = false;
        koi::HashMemoryPolicy fail_policy;
        fail_policy.memory_provider = [] {
            return koi::HashMemorySnapshot{1024ULL * kMiB, 1024ULL * kMiB, 1024ULL * kMiB};
        };
        fail_policy.allocation_failure = [&fail_alloc](std::size_t) { return fail_alloc; };
        TranspositionTable table(1, fail_policy);
        table.store(0xA110CULL, 5, 42, TranspositionBound::exact, e2e4);
        fail_alloc = true;
        const koi::HashResizeResult res = table.set_size_mb(4);
        require(res.status == koi::HashResizeStatus::unchanged &&
                    res.reason == koi::HashResizeReason::allocation_failed &&
                    res.effective_mb == 1 && table.size_mb() == 1,
                "allocation failure during resize must report unchanged/allocation_failed");
        const auto survived = table.probe(0xA110CULL);
        require(survived.has_value() && survived->score == 42,
                "allocation failure must preserve existing transposition entries");
    }

    // Startup allocation failure leaves table safely disabled.
    {
        koi::HashMemoryPolicy startup_fail;
        startup_fail.memory_provider = [] {
            return koi::HashMemorySnapshot{1024ULL * kMiB, 1024ULL * kMiB, 1024ULL * kMiB};
        };
        startup_fail.allocation_failure = [](std::size_t) { return true; };
        TranspositionTable table(2, startup_fail);
        require(table.size_mb() == 0 && table.hashfull_permill() == 0 &&
                    !table.probe(0x1ULL).has_value(),
                "startup allocation failure must leave table cleanly disabled");
        const koi::HashResizeResult res = table.set_size_mb(2);
        require(res.status == koi::HashResizeStatus::disabled &&
                    res.reason == koi::HashResizeReason::allocation_failed,
                "subsequent failing resize on a disabled table must report disabled/allocation_failed");
        table.prefetch(0x1ULL); // prefetch on disabled table must be a safe no-op
    }
}

void test_no_move_entries_pv_bit_and_zero_size_clamping() {
    TranspositionTable table(1);
    const Move e2e4 = parse_move("e2e4");

    // 1. Eval-only entry with Move::no_move() preserves eval, score, and no_move.
    table.store(0xF00DULL, 4, 35, TranspositionBound::lower, Move::no_move(), 0, false, 128);
    const auto eval_only = table.probe(0xF00DULL, 0);
    require(eval_only.has_value() && eval_only->best_move.is_no_move() &&
                eval_only->score == 35 && eval_only->eval == 128 &&
                eval_only->bound == TranspositionBound::lower && !eval_only->pv,
            "Move::no_move() TT entry must round-trip eval, bound, and pv=false");

    // 2. PV bit distinguishes pv=true vs pv=false on distinct entries.
    table.store(0xBEEFULL, 6, -15, TranspositionBound::exact, e2e4, 0, true, -20);
    const auto pv_entry = table.probe(0xBEEFULL, 0);
    require(pv_entry.has_value() && pv_entry->best_move == e2e4 && pv_entry->pv &&
                pv_entry->eval == -20,
            "PV bit and negative eval must round-trip cleanly");

    // 3. Zero-MB resize request clamps to minimum (1 MiB) and reports request_clamped.
    const koi::HashResizeResult zero_req = table.set_size_mb(0);
    require(zero_req.effective_mb == 1 && table.size_mb() == 1 &&
                zero_req.reason == koi::HashResizeReason::request_clamped,
            "zero-MB resize request must clamp to 1 MiB with request_clamped reason");
}

void test_try_set_exclusive_falls_back_cleanly_under_contention() {
    TranspositionTable table(1);
    const Move e2e4 = parse_move("e2e4");
    const Move d2d4 = parse_move("d2d4");

    SearchTableAccess owner(table);
    require(owner.try_set_exclusive(), "first try_set_exclusive must succeed");
    require(owner.try_set_exclusive(), "repeated try_set_exclusive on owner must stay idempotent");
    owner.store(0x1111ULL, 5, 42, TranspositionBound::exact, e2e4, 0, true, 40);

    std::atomic<bool> second_probed{false};
    std::atomic<bool> second_claimed_during_hold{false};
    std::atomic<bool> owner_released{false};
    std::atomic<bool> second_claimed_after_release{false};
    std::atomic<bool> concurrent_round_trip_ok{false};

    std::thread contender([&]() {
        SearchTableAccess other(table);
        const bool claimed_now = other.try_set_exclusive();
        second_claimed_during_hold.store(claimed_now, std::memory_order_release);
        if (!claimed_now) {
            other.set_session_pin(true);
        }
        other.store(0x2222ULL, 4, -18, TranspositionBound::lower, d2d4, 0, false, -15);
        const auto seen_owner = other.probe(0x1111ULL, 0);
        const auto seen_self = other.probe(0x2222ULL, 0);
        concurrent_round_trip_ok.store(
            seen_owner.has_value() && seen_owner->best_move == e2e4 &&
                seen_self.has_value() && seen_self->best_move == d2d4,
            std::memory_order_release);
        other.set_exclusive(false);
        other.set_session_pin(false);
        second_probed.store(true, std::memory_order_release);

        while (!owner_released.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        second_claimed_after_release.store(other.try_set_exclusive(), std::memory_order_release);
        other.set_exclusive(false);
    });

    while (!second_probed.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    owner.set_exclusive(false);
    owner_released.store(true, std::memory_order_release);
    contender.join();

#ifndef NDEBUG
    require(!second_claimed_during_hold.load(std::memory_order_acquire),
            "debug try_set_exclusive must return false while another thread holds exclusive claim");
#endif
    require(concurrent_round_trip_ok.load(std::memory_order_acquire),
            "contending session fallback must read and write TT safely concurrently");
    require(second_claimed_after_release.load(std::memory_order_acquire),
            "try_set_exclusive must succeed after the prior exclusive owner releases");
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<koi::test::TestCase> tests = {
        {"transposition store and probe", test_store_and_probe_round_trip},
        {"transposition mate normalisation", test_mate_scores_are_normalised_by_ply},
        {"transposition replacement depth", test_deeper_entries_survive_shallower_stores},
        {"transposition generation ageing", test_new_generation_ages_entries},
        {"transposition clear and hashfull", test_clear_invalidates_entries_and_resets_hashfull},
        {"transposition resize bounds", test_resize_changes_the_reported_size},
        {"transposition size tracking", test_size_tracks_the_request},
        {"transposition cluster masking", test_cluster_masking_covers_every_slot},
        {"transposition concurrent access", test_concurrent_store_and_probe_is_safe},
        {"transposition exclusive round trip", test_exclusive_access_round_trips_through_the_session_pin},
        {"transposition try resize defers reclamation", test_try_resize_defers_reclamation_while_pinned},
        {"transposition repeated deferred resizes", test_repeated_deferred_resizes_are_safe},
        {"transposition exclusive pin blocks resize", test_exclusive_session_pin_blocks_resize_until_release},
        {"transposition nested locked lease preserves pin", test_nested_locked_access_preserves_session_pin},
        {"default memory snapshot populates host RAM", test_default_memory_snapshot_populates_host_ram},
        {"transposition scoped session pin concurrent resize",
         test_scoped_session_pin_refreshes_across_concurrent_resize},
        {"transposition clear and generation wraparound",
         test_clear_and_generation_wraparound_purge_stale_entries},
        {"transposition packed field boundaries and clamping",
         test_packed_field_boundaries_and_clamping},
        {"transposition same-key replacement and cluster eviction",
         test_same_key_replacement_and_cluster_eviction_policy},
        {"transposition HashMemoryPolicy caps and allocation failures",
         test_hash_memory_policy_caps_and_allocation_failures},
        {"transposition no-move entries, PV bit, and zero-MB clamping",
         test_no_move_entries_pv_bit_and_zero_size_clamping},
        {"transposition try_set_exclusive contention fallback",
         test_try_set_exclusive_falls_back_cleanly_under_contention},
    };
    return koi::test::run_tests(tests, argc, argv);
}
