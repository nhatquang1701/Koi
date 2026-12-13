#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

#include "koi/detail/root_coordinator.hpp"
#include "koi/detail/search_context.hpp"
#include "koi/detail/search_session.hpp"
#include "koi/detail/search_stack.hpp"
#include "koi/detail/search_stats_support.hpp"
#include "koi/detail/search_table_access.hpp"
#include "koi/detail/thread_stack.hpp"
#include "koi/transposition_table.hpp"

#include "koi_test_support.hpp"

namespace {

using koi::test::require;

koi::Move require_move(std::string_view uci) {
    return koi::test::require_value(koi::Move::parse_uci(uci), "test move must parse");
}

void test_stack_is_fixed_capacity_and_restores_frames() {
    koi::detail::SearchStack stack;
    require(stack.capacity() == koi::detail::SearchStack::kCapacity,
            "search stack capacity must be explicit");
    require(stack.capacity() >= 64,
            "search stack must cover the configured search depth");
    auto& frame = stack.frame(7);
    frame.current_move = require_move("e2e4");
    frame.move_count = 3;
    stack.reset();
    require(stack.frame(7).current_move.is_no_move() && stack.frame(7).move_count == 0,
            "reset must clear transient per-ply state");
}

void test_root_ranking_is_score_then_stable_index() {
    std::vector<koi::detail::RootLine> lines(3);
    lines[0].completed = true;
    lines[0].score = 20;
    lines[0].stable_index = 2;
    lines[1].completed = true;
    lines[1].score = 20;
    lines[1].stable_index = 0;
    lines[2].completed = true;
    lines[2].score = 30;
    lines[2].stable_index = 1;
    const auto ranked = koi::detail::RootCoordinator::rank(lines);
    require(ranked == std::vector<std::size_t>{2, 1, 0},
            "root ranking must be deterministic for equal scores");

    require(koi::detail::RootCoordinator::rank({}).empty(),
            "empty root line span must rank empty");

    std::array<koi::detail::RootLine, 4> mixed{};
    mixed[0].completed = false;
    mixed[0].score = 9999; // incomplete lines must be excluded even with a high score
    mixed[0].stable_index = 0;
    mixed[1].completed = true;
    mixed[1].exact = false;
    mixed[1].score = 50;
    mixed[1].stable_index = 1;
    mixed[2].completed = true;
    mixed[2].exact = true;
    mixed[2].score = 50;
    mixed[2].stable_index = 2;
    mixed[3].completed = true;
    mixed[3].exact = true;
    mixed[3].score = 50;
    mixed[3].stable_index = 0;
    const auto ranked_array = koi::detail::RootCoordinator::rank(mixed);
    require(ranked_array == std::vector<std::size_t>{3, 2, 1},
            "rank must skip incomplete lines and tie-break exactness before stable_index");
}

void test_root_ranking_prefers_higher_score_over_lower_exact_line() {
    std::vector<koi::detail::RootLine> lines(3);
    lines[0].completed = true;
    lines[0].score = 1037;
    lines[0].exact = false;
    lines[0].selective_bound = true;
    lines[0].stable_index = 0;
    lines[1].completed = true;
    lines[1].score = 533;
    lines[1].exact = true;
    lines[1].stable_index = 1;
    lines[2].completed = true;
    lines[2].score = 533;
    lines[2].exact = false;
    lines[2].selective_bound = true;
    lines[2].stable_index = 0;
    const auto ranked = koi::detail::RootCoordinator::rank(lines);
    require(ranked == std::vector<std::size_t>{0, 1, 2},
            "higher score must beat lower exact lines while equal scores still prefer exact lines");
}

void test_session_snapshot_and_completion_are_single_owner_operations() {
    koi::GameState root = koi::GameState::startpos();
    koi::SearchLimits limits;
    limits.depth = 2;
    koi::SearchOptions options;
    options.generation = 41;
    auto session = std::make_shared<koi::detail::SearchSession>(
        std::move(root), limits, options);
    require(session->generation() == 41,
            "session must own the request generation");
    require(session->root().position_key() != 0,
            "session must own the root snapshot");

    int completions = 0;
    koi::SearchEventSink sink;
    sink.on_complete = [&completions](const koi::SearchResult&) { ++completions; };
    koi::SearchResult result;
    (void)session->publish_completion(sink, result);
    (void)session->publish_completion(sink, result);
    require(completions == 1,
            "session must publish completion exactly once");
}

void test_search_context_exposes_fixed_stack_boundary() {
    require(koi::detail::SearchContext::stack_capacity() ==
                koi::detail::SearchStack::kCapacity,
            "search context must own the fixed-capacity search stack");
}

// Consumes a real stack frame per level so the worker body cannot be collapsed
// into a leaf call. The depth exceeds Darwin's 512 KiB pthread default, so on
// Apple the case only passes because spawn_worker_thread reserves the explicit
// worker stack; Linux (8 MiB RLIMIT_STACK) and Windows (16 MiB image reserve)
// cover the same depth with their ordinary worker budgets.
int consume_worker_stack(const int depth) {
    volatile char frame[64] = {};
    frame[0] = static_cast<char>(depth);
    if (depth <= 0) {
        return frame[0];
    }
    return consume_worker_stack(depth - 1) + 1;
}

void test_worker_thread_spawns_joinable_workers_with_stack_headroom() {
    require(koi::detail::kWorkerStackBytes >= std::size_t{16} * 1024 * 1024,
            "worker stack budget must not shrink below the Linux/Windows 16 MiB");
    constexpr int kWorkerCount = 4;
    // At least 1 MiB of touched frames, comfortably above the 512 KiB default.
    constexpr int kRecursionDepth = 16'384;
    std::atomic<int> completed{0};
    std::vector<koi::detail::WorkerThread> workers;
    workers.reserve(kWorkerCount);
    try {
        for (int index = 0; index < kWorkerCount; ++index) {
            auto worker = koi::detail::spawn_worker_thread([&completed, index] {
                if (consume_worker_stack(kRecursionDepth + index) > 0) {
                    completed.fetch_add(1, std::memory_order_relaxed);
                }
            });
            require(worker.joinable(), "spawned worker must be joinable");
            require(worker.get_id() != std::this_thread::get_id(),
                    "spawned worker must run on another thread");
            workers.push_back(std::move(worker));
            require(!worker.joinable(), "moved-from worker must not be joinable");
        }
    } catch (...) {
        for (auto& worker : workers) {
            if (worker.joinable()) {
                worker.join();
            }
        }
        throw;
    }
    for (auto& worker : workers) {
        worker.join();
        require(!worker.joinable(), "joined worker must not be joinable");
    }
    require(completed.load(std::memory_order_relaxed) == kWorkerCount,
            "every spawned worker must complete its work");
}

void test_search_transposition_key_clock_and_null_domain_separation() {
    const std::uint64_t base_key = 0x123456789ABCDEF0ULL;

    // Halfmove clocks 0..79 must map to the identical key so quiet transpositions hit TT.
    const std::uint64_t key0 = koi::detail::search_transposition_key(base_key, 0, false);
    for (int h = 1; h < 80; ++h) {
        require(koi::detail::search_transposition_key(base_key, h, false) == key0,
                "halfmove clocks below 80 must share the normalized search TT key");
    }

    // Halfmove clocks 80..150 must all separate from key0 and from one another.
    std::unordered_set<std::uint64_t> late_keys;
    late_keys.insert(key0);
    for (int h = 80; h <= 150; ++h) {
        const std::uint64_t late = koi::detail::search_transposition_key(base_key, h, false);
        require(late_keys.insert(late).second,
                "each halfmove clock >= 80 must produce a distinct search TT key");
    }

    // Null-move suppression must isolate its domain across both early and late clocks.
    for (const int h : {0, 42, 79, 80, 100, 150}) {
        const std::uint64_t legal = koi::detail::search_transposition_key(base_key, h, false);
        const std::uint64_t null_dom = koi::detail::search_transposition_key(base_key, h, true);
        require(legal != null_dom,
                "null-move suppressed branch must never collide with regular search TT domain");
    }
}

void test_search_table_access_modes_pins_and_resize_refresh() {
    koi::TranspositionTable table(1);
    const std::uint64_t key = 0xCAFEBABE11223344ULL;
    const koi::Move e2e4 = require_move("e2e4");
    const koi::Move d2d4 = require_move("d2d4");

    // Disabled view must be a strict no-op.
    {
        koi::detail::SearchTableAccess disabled(table, false);
        require(!disabled.enabled(), "disabled view must report enabled() == false");
        disabled.new_generation();
        disabled.prefetch(key);
        disabled.store(key, 4, 120, koi::TranspositionBound::exact, e2e4, 0, true, 110);
        require(!disabled.probe(key, 0).has_value(), "disabled probe must always return nullopt");
        require(!table.probe(key, 0).has_value(), "disabled store must not mutate the shared table");
    }

    // Exclusive mode round-trips entries and releases its pin cleanly for subsequent resize.
    {
        koi::detail::SearchTableAccess exclusive(table, true);
        exclusive.set_exclusive(true);
        require(exclusive.is_session_pinned(), "exclusive mode must hold a session pin");
        exclusive.prefetch(key);
        exclusive.store(key, 6, 85, koi::TranspositionBound::exact, e2e4, 0, true, 70);
        const auto hit = exclusive.probe(key, 0);
        require(hit.has_value() && hit->score == 85 && hit->best_move == e2e4 && hit->pv,
                "exclusive mode must round-trip stored entries");
        exclusive.set_exclusive(false);
        require(!exclusive.is_session_pinned(), "disabling exclusive mode must drop the pin");
    }
    const auto resize_after_excl = table.set_size_mb(2);
    require(resize_after_excl.status == koi::HashResizeStatus::applied &&
                resize_after_excl.effective_mb == 2,
            "table resize must succeed once exclusive pin is released");

    // ScopedSessionPin nesting + refresh_pin_if_resized across a live resize.
    {
        koi::detail::SearchTableAccess shared(table, true);
        {
            koi::detail::SearchTableAccess::ScopedSessionPin outer(shared);
            require(shared.is_session_pinned(), "outer ScopedSessionPin must pin the view");
            {
                koi::detail::SearchTableAccess::ScopedSessionPin inner(shared);
                require(shared.is_session_pinned(), "nested ScopedSessionPin must keep pin active");
            }
            require(shared.is_session_pinned(), "inner destructor must not drop outer pin");
            shared.store(key, 5, -40, koi::TranspositionBound::lower, d2d4, 0, false, -50);
            const auto before = shared.probe(key, 0);
            require(before.has_value() && before->best_move == d2d4,
                    "pinned shared view must serve probes/stores");
            // Non-blocking resize publishes new storage while old storage stays pinned.
            const auto resize_res = table.try_set_size_mb(1);
            require(resize_res.status == koi::HashResizeStatus::applied &&
                        resize_res.effective_mb == 1 && resize_res.reclamation_deferred,
                    "try_set_size_mb must succeed and defer reclamation under an active shared pin");
            shared.refresh_pin_if_resized();
            shared.store(key, 7, 15, koi::TranspositionBound::exact, e2e4, 0, true, 12);
            const auto after = shared.probe(key, 0);
            require(after.has_value() && after->depth == 7 && after->best_move == e2e4,
                    "refresh_pin_if_resized must migrate worker pin to the resized storage");
        }
        require(!shared.is_session_pinned(), "outer ScopedSessionPin destructor must release pin");
    }
}

void test_principal_variation_saturation_stack_clamp_and_failure_names() {
    koi::detail::PrincipalVariation child;
    const koi::Move e2e4 = require_move("e2e4");
    const koi::Move e7e5 = require_move("e7e5");
    for (std::size_t i = 0; i < koi::detail::kPrincipalVariationCapacity; ++i) {
        child.moves[i] = (i % 2 == 0) ? e2e4 : e7e5;
    }
    child.length = static_cast<std::uint8_t>(koi::detail::kPrincipalVariationCapacity);

    // Prepending onto a full 64-move PV must clamp at kPrincipalVariationCapacity without overflow.
    koi::detail::PrincipalVariation parent;
    parent.prepend(require_move("d2d4"), child);
    require(parent.length == koi::detail::kPrincipalVariationCapacity,
            "PV prepend must saturate cleanly at capacity");
    require(parent.moves[0] == require_move("d2d4") && parent.moves[1] == e2e4,
            "PV prepend must shift child prefix accurately");

    koi::detail::PrincipalVariation copied(parent);
    koi::detail::PrincipalVariation moved(std::move(copied));
    require(moved.to_vector() == parent.to_vector(),
            "PrincipalVariation copy and move constructors must preserve live prefix");
    moved.clear();
    require(moved.length == 0 && moved.to_vector().empty(),
            "PrincipalVariation::clear must reset length to zero");

    // SearchStack out-of-bounds ply clamps defensively to kCapacity - 1.
    koi::detail::SearchStack stack;
    stack.frame(koi::detail::SearchStack::kCapacity + 50).move_count = 17;
    require(stack.frame(koi::detail::SearchStack::kCapacity - 1).move_count == 17,
            "out-of-bounds SearchStack::frame must clamp to kCapacity - 1");

    // Failure reason strings must cover every enum variant.
    require(std::string_view(koi::search_failure_reason_name(koi::SearchFailureReason::none)) == "none" &&
                std::string_view(koi::search_failure_reason_name(koi::SearchFailureReason::setup_failed)) == "setup_failed" &&
                std::string_view(koi::search_failure_reason_name(koi::SearchFailureReason::helper_failed)) == "helper_failed" &&
                std::string_view(koi::search_failure_reason_name(koi::SearchFailureReason::internal_error)) == "internal_error",
            "search_failure_reason_name must map every SearchFailureReason cleanly");
}

void test_accumulate_stats_merges_all_counters_and_max_seldepth() {
    koi::SearchStats total{};
    total.nodes = 1000;
    total.qnodes = 400;
    total.qsearch_cache_hits = 12;
    total.qsearch_tt_cutoffs = 8;
    total.qsearch_move_generations = 40;
    total.qsearch_stand_pat_cutoffs = 25;
    total.has_legal_move_calls = 3;
    total.position_feature_extractions = 4;
    total.lmr_parent_feature_reuses = 5;
    total.evaluation_cache_hits = 60;
    total.evaluation_cache_misses = 30;
    total.evaluation_feature_cache_misses = 2;
    total.correction_history_updates = 7;
    total.tt_hits = 90;
    total.pvs_searches = 50;
    total.pvs_researches = 6;
    total.root_pvs_searches = 11;
    total.root_pvs_researches = 1;
    total.root_selective_candidates = 2;
    total.root_selective_researches = 1;
    total.short_fallback_invocations = 1;
    total.short_fallback_candidates = 3;
    total.short_fallback_overdue_candidates = 1;
    total.quiet_forcing_extensions = 2;
    total.aspiration_researches = 4;
    total.check_extensions = 9;
    total.king_safety_extensions = 1;
    total.qchecks = 15;
    total.see_prunes = 22;
    total.delta_prunes = 18;
    total.null_cutoffs = 14;
    total.null_verifications = 2;
    total.null_repetition_skips = 3;
    total.lmr_reductions = 33;
    total.lmr_verifications = 7;
    total.lmr_king_zone_exclusions = 2;
    total.lmr_high_history_exclusions = 4;
    total.quiet_futility_prunes = 19;
    total.reverse_futility_prunes = 21;
    total.razoring_prunes = 6;
    total.internal_iterative_deepening = 5;
    total.probcut_searches = 8;
    total.probcut_cutoffs = 3;
    total.singular_searches = 4;
    total.singular_extensions = 2;
    total.multi_cut_prunes = 1;
    total.capture_history_updates = 13;
    total.quiet_history_updates = 41;
    total.continuation_history_updates = 29;
    total.tbhits = 17;
    total.seldepth = 18;

    koi::SearchStats delta = total;
    delta.seldepth = 12;
    koi::detail::accumulate_stats(total, delta);
    require(total.nodes == 2000 && total.qnodes == 800 &&
                total.qsearch_cache_hits == 24 && total.qsearch_tt_cutoffs == 16 &&
                total.qsearch_move_generations == 80 && total.qsearch_stand_pat_cutoffs == 50 &&
                total.correction_history_updates == 14 && total.tt_hits == 180 &&
                total.pvs_searches == 100 && total.pvs_researches == 12 &&
                total.short_fallback_overdue_candidates == 2 && total.lmr_reductions == 66 &&
                total.probcut_cutoffs == 6 && total.singular_extensions == 4 &&
                total.multi_cut_prunes == 2 && total.continuation_history_updates == 58 &&
                total.tbhits == 34 && total.seldepth == 18,
            "accumulate_stats must add every counter while keeping max seldepth");

    delta.seldepth = 27;
    koi::detail::accumulate_stats(total, delta);
    require(total.nodes == 3000 && total.seldepth == 27,
            "accumulate_stats must raise seldepth when partial exceeds total");
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<koi::test::TestCase> tests{
        {"fixed search stack", test_stack_is_fixed_capacity_and_restores_frames},
        {"deterministic root ranking", test_root_ranking_is_score_then_stable_index},
        {"root ranking score precedence", test_root_ranking_prefers_higher_score_over_lower_exact_line},
        {"session ownership", test_session_snapshot_and_completion_are_single_owner_operations},
        {"context stack boundary", test_search_context_exposes_fixed_stack_boundary},
        {"worker thread spawn", test_worker_thread_spawns_joinable_workers_with_stack_headroom},
        {"search TT key clock and null domains", test_search_transposition_key_clock_and_null_domain_separation},
        {"search table access modes and resize refresh", test_search_table_access_modes_pins_and_resize_refresh},
        {"PV saturation, stack clamp, and failure names", test_principal_variation_saturation_stack_clamp_and_failure_names},
        {"accumulate_stats merges counters and max seldepth", test_accumulate_stats_merges_all_counters_and_max_seldepth},
    };
    return koi::test::run_tests(tests, argc, argv);
}
