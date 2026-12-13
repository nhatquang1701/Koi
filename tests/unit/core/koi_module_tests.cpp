import koi;

#include <cstdint>
#include <vector>

#include "koi/move.hpp"
#include "koi/search_types.hpp"
#include "koi_test_support.hpp"

namespace {

using koi::test::require;

void test_module_contracts() {
    // The optional module layer mirrors native value contracts.  Keep the
    // SearchOptions defaults in lock-step so a native default change cannot
    // silently drift away from the module contract.  (SearchOptions owns
    // std::function seams, so this comparison is a runtime assertion.)
    {
        const koi::SearchOptions native{};
        const koi::module_api::SearchOptionsContract contract{};
        require(contract.hash_mb == native.hash_mb, "module hash_mb default drifted");
        require(contract.threads == native.threads, "module threads default drifted");
        require(contract.multi_pv == native.multi_pv, "module multi_pv default drifted");
        require(contract.analyse_mode == native.analyse_mode,
                "module analyse_mode default drifted");
        require(contract.show_wdl == native.show_wdl, "module show_wdl default drifted");
        require(contract.move_overhead_ms == native.move_overhead_ms,
                "module move_overhead_ms default drifted");
        require(contract.slow_mover_percent == native.slow_mover_percent,
                "module slow_mover_percent default drifted");
        require(contract.dynamic_move_overhead == native.dynamic_move_overhead,
                "module dynamic_move_overhead default drifted");
        require(contract.contempt_cp == native.contempt_cp,
                "module contempt_cp default drifted");
        require(contract.random_seed == native.random_seed,
                "module random_seed default drifted");
        require(contract.syzygy_interior_depth == native.syzygy_interior_depth,
                "module syzygy_interior_depth default drifted");
        require(koi::module_api::PackedMove::kNoMove == koi::Move::no_move().raw(),
                "module PackedMove::kNoMove sentinel drifted from koi::Move::no_move()");
        const koi::module_api::PackedMove empty_move{};
        const koi::module_api::PackedMove valid_move{0U};
        require(empty_move.is_null() && !valid_move.is_null(),
                "PackedMove::is_null() must distinguish sentinel from zero move encoding");
    }
    require(koi::module_api::architecture_version == 1,
            "module architecture version must be stable");
    require(koi::module_api::types_boundary_version == 1 &&
                koi::module_api::position_boundary_version == 1 &&
                koi::module_api::evaluation_boundary_version == 1 &&
                koi::module_api::tablebase_boundary_version == 2 &&
                koi::module_api::search_boundary_version == 1 &&
                koi::module_api::runtime_boundary_version == 1,
            "all partition boundary versions must remain stable");
    const koi::module_api::TablebaseContract tb{};
    require(tb.probe_limit == 7 && tb.probe_depth == 1 && tb.interior_depth == 0 &&
                tb.large_table_limit == 0 && !tb.enabled && tb.fifty_move_rule && tb.hits == 0,
            "tablebase contract defaults must stay aligned with Syzygy policy");
    const koi::module_api::EvaluationContract eval_contract{};
    require(eval_contract.score_cp == 0 && !eval_contract.insufficient_material,
            "evaluation contract must default-initialize cleanly");
    const koi::module_api::UciRuntimeContract runtime_contract{};
    require(runtime_contract.architecture_version == koi::module_api::architecture_version &&
                runtime_contract.protocol_clean && runtime_contract.single_completion &&
                runtime_contract.supports_ponder && runtime_contract.supports_multi_pv &&
                runtime_contract.diagnostics_are_out_of_band,
            "runtime contract invariants must hold");
    require(koi::module_api::MoveKind::quiet != koi::module_api::MoveKind::capture &&
                koi::module_api::MoveKind::en_passant != koi::module_api::MoveKind::castling &&
                koi::module_api::MoveKind::promotion != koi::module_api::MoveKind::quiet,
            "module MoveKind variants must stay distinct");

    koi::module_api::PositionContract position{};
    require(position.en_passant_square == koi::Square::kInvalid &&
                position.fullmove_number == 1 && !position.in_check && !position.terminal,
            "position contract defaults must match invalid ep square and move 1");
    position.zobrist_key = 0x1234;
    position.piece_count = 32;
    require(position.zobrist_key == 0x1234 && position.piece_count == 32,
            "position contract must be value-oriented");

    koi::module_api::SearchSessionContract session{};
    require(!session.running && !session.completion_emitted && !session.cancelled &&
                session.thread_count == 1,
            "search session contract must default to idle single-threaded state");
    koi::module_api::SearchLimitsContract limits{};
    require(!limits.has_depth && !limits.has_node_budget && !limits.has_movetime &&
                !limits.infinite && !limits.ponder,
            "search limits contract must default to unbounded non-ponder state");
    limits.depth = 12;
    limits.node_budget = 50'000;
    require(limits.depth == 12 && limits.node_budget == 50'000,
            "search limits contract must carry deterministic limits");
    koi::module_api::SearchWorkerContextContract worker{};
    require(!worker.cancelled && worker.nodes == 0 && worker.qnodes == 0,
            "worker context contract must default to zeroed active state");
    worker.worker_id = 2;
    worker.nodes = 128;
    require(worker.worker_id == 2 && worker.nodes == 128,
            "worker context contract must expose local counters");
    koi::module_api::RootCoordinatorContract coordinator{};
    require(coordinator.multi_pv == 1 && coordinator.deterministic_tiebreak &&
                coordinator.full_window_root_search,
            "root coordinator contract must default to deterministic full-window single-PV");
    coordinator.root_move_count = 20;
    require(coordinator.root_move_count == 20 && coordinator.deterministic_tiebreak,
            "root coordinator contract must expose stable ordering");
    koi::module_api::SearchResultContract result{};
    require(result.best_move.is_null() && !result.has_best_move &&
                result.statistics.nodes == 0 && result.statistics.seldepth == 0,
            "search result contract must default to empty move and zeroed stats");
    result.score_cp = 34;
    result.completed_depth = 8;
    require(result.score_cp == 34 && result.completed_depth == 8,
            "search result contract must expose completed iteration data");
    require(koi::module_api::aggregate_boundary_version == 1,
            "aggregate module boundary version must be stable");
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<koi::test::TestCase> tests{
        {"module contracts", test_module_contracts},
    };
    return koi::test::run_tests(tests, argc, argv);
}
