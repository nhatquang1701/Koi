#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "koi/position.hpp"
#include "koi/classical_evaluator.hpp"
#include "koi/detail/debug_log.hpp"
#include "koi/detail/uci_format_helpers.hpp"
#include "koi/detail/uci_support.hpp"
#include "koi/nnue.hpp"
#include "../../support/material_evaluator.hpp"
#include "../../support/nnue_synthetic.hpp"
#include "koi/time_manager.hpp"
#include "koi/uci_controller.hpp"

#include "../../support/uci_controller_test_support.hpp"

#include "koi_test_support.hpp"
#include "polyglot_book_support.hpp"

#ifndef KOI_ENGINE_BUILD_VERSION
#define KOI_ENGINE_BUILD_VERSION "unknown"
#endif
#ifndef KOI_ENGINE_BUILD_COMMIT
#define KOI_ENGINE_BUILD_COMMIT "unknown"
#endif

namespace {

using koi::Position;
using koi::UciController;
using koi::test::book::BookRecord;
using koi::test::book::polyglot_move;
using koi::test::book::write_book;

struct ControllerResult {
    int exit_code;
    std::string output;
    std::string diagnostics;
};

using koi::test::require;

void test_network_overhead_estimator_tracks_gui_latency() {
    using koi::uci::derive_network_overhead_ms;
    // No latency: the clock moved exactly by Koi's search time.
    require(derive_network_overhead_ms(60'000, 0, 1'000, 59'000, 0) == 0,
            "a clean clock must not invent overhead");
    // 200 ms disappeared outside search: learn it.
    require(derive_network_overhead_ms(60'000, 0, 1'000, 58'800, 0) == 200,
            "a GUI/network stall must raise the overhead estimate");
    // Keep the largest recent observation.
    require(derive_network_overhead_ms(60'000, 0, 1'000, 58'700, 200) == 300,
            "a larger stall must dominate the estimate");
    // Clock rounding/noise must not invent overhead from zero, sustained low
    // latency must decay monotonically (even below 300 ms), and a negative
    // delta must decay.
    require(derive_network_overhead_ms(60'000, 0, 1'000, 58'990, 0) == 0,
            "sub-25 ms clock noise must not invent overhead");
    require(derive_network_overhead_ms(60'000, 0, 1'000, 58'990, 200) == 177,
            "sustained sub-25 ms latency must decay a 200 ms spike monotonically");
    require(derive_network_overhead_ms(60'000, 0, 1'000, 59'500, 200) == 175,
            "a negative delta must decay the estimate");
    // Increment is refunded before the latency estimate.
    require(derive_network_overhead_ms(5'000, 1'000, 500, 5'500, 0) == 0,
            "the increment must be accounted for before comparing clocks");
    // Pathological stalls stay bounded, and sustained low RTT decays transient spikes.
    require(derive_network_overhead_ms(60'000, 0, 1'000, 10'000, 0) == 1'500,
            "the learned overhead must stay bounded");
    require(derive_network_overhead_ms(60'000, 0, 1'000, 58'850, 200) == 200,
            "small latency jitter near the existing peak must keep the estimate steady");
    require(derive_network_overhead_ms(60'000, 0, 1'000, 58'960, 1'200) == 1'055,
            "sustained low latency after a transient lag spike must decay gradually");
    require(derive_network_overhead_ms(60'000, 0, 1'000, 58'990, 1'200) == 1'052,
            "sub-noise-floor positive RTT after a transient lag spike must decay gradually");
    // A transient <300 ms spike must recover under repeated clean moves instead
    // of plateauing forever, and the estimator must stay monotone in observed lag.
    std::uint32_t recovering = 295;
    for (int move = 0; move < 25; ++move) {
        recovering = derive_network_overhead_ms(60'000, 0, 1'000, 58'990, recovering);
    }
    require(recovering <= 30,
            "a transient 295 ms spike must recover near the noise floor on clean moves");
    std::uint32_t prev_out = 0;
    for (std::int64_t excess : {0, 1, 10, 24, 25, 50, 100, 101, 150, 200, 300}) {
        const std::uint32_t out =
            derive_network_overhead_ms(60'000, 0, 1'000, 59'000 - excess, 200);
        require(out >= prev_out,
                "derived overhead must be monotonically non-decreasing in observed latency");
        prev_out = out;
    }
    // A transient WAN spike (e.g. 600 ms) must decay under steady 300 ms RTT
    // rather than pinning at 600 ms for the rest of the game.
    require(derive_network_overhead_ms(60'000, 0, 1'000, 58'700, 600) < 600,
            "steady 300 ms WAN RTT must decay a prior 600 ms spike");
    std::uint32_t wan_recover = 600;
    for (int move = 0; move < 16; ++move) {
        wan_recover = derive_network_overhead_ms(60'000, 0, 1'000, 58'700, wan_recover);
    }
    require(wan_recover <= 460,
            "sustained 300 ms WAN moves must pull a 600 ms spike back toward steady RTT");

    // Extreme INT64_MAX clocks must never trigger signed overflow UB.
    constexpr std::int64_t kMaxMs = std::numeric_limits<std::int64_t>::max();
    require(derive_network_overhead_ms(kMaxMs, 1'000, 500, kMaxMs, 0) == 500,
            "INT64_MAX remaining + increment must compute exact overhead without signed overflow");
    require(derive_network_overhead_ms(kMaxMs, kMaxMs, 0, 0, 0) == 1'500,
            "INT64_MAX remaining + INT64_MAX increment must clamp cleanly to maximum overhead");
    require(derive_network_overhead_ms(0, 0, kMaxMs, kMaxMs, 400) == 350,
            "extreme observed clock values must decay cleanly without signed overflow");
}


std::size_t maximum_threads() {
    const unsigned hardware = std::thread::hardware_concurrency();
    return std::max<std::size_t>(1, std::min<std::size_t>(64, hardware == 0 ? 1 : hardware));
}

ControllerResult run_controller(std::string_view transcript) {
    std::istringstream input{std::string(transcript)};
    std::ostringstream output;
    std::ostringstream diagnostics;
    auto controller_holder = koi::test::make_uci_controller(input, output, diagnostics);
    UciController& controller = *controller_holder;
    return {controller.run(), output.str(), diagnostics.str()};
}

ControllerResult run_controller_in_directory(std::string_view transcript,
                                              const std::filesystem::path& directory) {
    std::istringstream input{std::string(transcript)};
    std::ostringstream output;
    std::ostringstream diagnostics;
    UciController controller(input, output, diagnostics, koi::SearchService{
        std::make_shared<koi::test::MaterialEvaluator>(), {}, 1}, directory);
    return {controller.run(), output.str(), diagnostics.str()};
}

ControllerResult run_controller_with_autodiscovery(std::string_view transcript,
                                                    bool autodiscovered) {
    std::istringstream input{std::string(transcript)};
    std::ostringstream output;
    std::ostringstream diagnostics;
    UciController controller(input, output, diagnostics, koi::SearchService{
        std::make_shared<koi::test::MaterialEvaluator>(), {}, 1}, {}, autodiscovered);
    return {controller.run(), output.str(), diagnostics.str()};
}
koi::GameState position_after(const std::vector<std::string_view>& moves) {
    koi::GameState state = koi::GameState::startpos();
    for (const std::string_view uci : moves) {
        const auto move = koi::Move::parse_uci(uci);
        require(move.has_value() && state.make_move(*move), "test move sequence must be legal");
    }
    return state;
}

std::string join_moves(const std::vector<std::string_view>& moves) {
    std::string joined;
    for (const std::string_view move : moves) {
        if (!joined.empty()) {
            joined += ' ';
        }
        joined += move;
    }
    return joined;
}

std::vector<std::string> output_lines(std::string_view output) {
    std::vector<std::string> lines;
    std::istringstream stream{std::string(output)};
    for (std::string line; std::getline(stream, line);) {
        lines.push_back(std::move(line));
    }
    return lines;
}

std::vector<std::string> lines_starting_with(const std::vector<std::string>& lines,
                                             std::string_view prefix) {
    std::vector<std::string> matches;
    for (const std::string& line : lines) {
        if (line.starts_with(prefix)) {
            matches.push_back(line);
        }
    }
    return matches;
}

std::size_t line_index(const std::vector<std::string>& lines, std::string_view expected) {
    for (std::size_t index = 0; index < lines.size(); ++index) {
        if (lines[index] == expected) {
            return index;
        }
    }
    return std::numeric_limits<std::size_t>::max();
}

bool is_legal_move(const Position& position, std::string_view uci) {
    for (const auto& move : position.legal_moves()) {
        if (move.uci() == uci) {
            return true;
        }
    }
    return false;
}

// A bestmove line may carry the optional ponder reply. Tests that only care
// about the played move read the first token after the keyword.
std::string first_bestmove_move(std::string_view bestmove_line) {
    std::istringstream stream{std::string(bestmove_line)};
    std::string keyword;
    std::string move;
    if (stream >> keyword >> move && keyword == "bestmove") {
        return move;
    }
    return {};
}

bool is_valid_search_info(std::string_view line) {
    std::istringstream stream{std::string(line)};
    std::string info;
    std::string depth_name;
    int depth = 0;
    std::string seldepth_name;
    int seldepth = 0;
    std::string multipv_name;
    int multipv = 0;
    std::string score_kind;
    int score = 0;
    std::string nodes_name;
    std::uint64_t nodes = 0;
    std::string nps_name;
    std::uint64_t nps = 0;
    std::string hashfull_name;
    std::uint64_t hashfull = 0;
    std::string time_name;
    std::uint64_t time = 0;
    std::string pv_name;

    std::string next_name;
    if (!(stream >> info >> depth_name >> depth >> seldepth_name >> seldepth >> multipv_name >> multipv >>
          next_name)) {
        return false;
    }
    if (next_name == "score") {
        if (!(stream >> score_kind >> score >> next_name) ||
            (score_kind != "cp" && score_kind != "mate")) {
            return false;
        }
        if (next_name == "lowerbound" || next_name == "upperbound") {
            if (!(stream >> next_name)) {
                return false;
            }
        }
    }
    // A complete selective iteration may publish legal PV progress without a
    // score; a model estimate may still include its separately identified WDL.
    if (next_name == "wdl") {
        int win = 0;
        int draw = 0;
        int loss = 0;
        if (!(stream >> win >> draw >> loss >> next_name) ||
            win < 0 || draw < 0 || loss < 0 || win + draw + loss != 1000) {
            return false;
        }
    }
    nodes_name = next_name;
    if (!(stream >> nodes >> nps_name >> nps >> hashfull_name >> hashfull >>
          time_name >> time >> pv_name)) {
        return false;
    }
    if (info != "info" || depth_name != "depth" || depth <= 0 || seldepth_name != "seldepth" ||
        seldepth < depth || multipv_name != "multipv" || multipv < 1 || multipv > 16 ||
        nodes_name != "nodes" ||
        nps_name != "nps" || hashfull_name != "hashfull" || hashfull > 1000 ||
        time_name != "time" || pv_name != "pv") {
        return false;
    }

    for (std::string move; stream >> move;) {
        if (move == "tbhits") {
            std::uint64_t hits = 0;
            std::string extra;
            return static_cast<bool>(stream >> hits) && !(stream >> extra);
        }
        if (move.size() != 4 && move.size() != 5) {
            return false;
        }
    }
    return true;
}

class FlushTrackingBuffer final : public std::stringbuf {
public:
    int sync() override {
        sync_count_.fetch_add(1, std::memory_order_relaxed);
        return std::stringbuf::sync();
    }

    [[nodiscard]] int sync_count() const noexcept {
        return sync_count_.load(std::memory_order_relaxed);
    }

private:
    std::atomic_int sync_count_ = 0;
};

[[nodiscard]] std::chrono::milliseconds scale_test_wait_timeout(
    std::chrono::milliseconds timeout) noexcept {
#if !defined(NDEBUG) || defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    return timeout * 4;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
    return timeout * 4;
#else
    return timeout;
#endif
#else
    return timeout;
#endif
}

class GatedInputBuffer final : public std::streambuf {
public:
    GatedInputBuffer(std::string prefix, std::string suffix)
        : prefix_(std::move(prefix)), suffix_(std::move(suffix)) {}

    void release() {
        {
            std::lock_guard lock(mutex_);
            released_ = true;
        }
        condition_.notify_all();
    }

    void mark_marker() {
        {
            std::lock_guard lock(mutex_);
            marker_seen_ = true;
            released_ = true;
        }
        condition_.notify_all();
    }

    [[nodiscard]] bool wait_for_marker(std::chrono::milliseconds timeout) {
        std::unique_lock lock(mutex_);
        return condition_.wait_for(lock, scale_test_wait_timeout(timeout),
                                   [this] { return marker_seen_; });
    }

protected:
    int_type underflow() override {
        std::unique_lock lock(mutex_);
        if (prefix_position_ < prefix_.size()) {
            current_character_ = prefix_[prefix_position_++];
            setg(&current_character_, &current_character_, &current_character_ + 1);
            return traits_type::to_int_type(current_character_);
        }

        condition_.wait(lock, [this] { return released_; });
        if (suffix_position_ >= suffix_.size()) {
            return traits_type::eof();
        }

        current_character_ = suffix_[suffix_position_++];
        setg(&current_character_, &current_character_, &current_character_ + 1);
        return traits_type::to_int_type(current_character_);
    }

private:
    std::string prefix_;
    std::string suffix_;
    std::size_t prefix_position_ = 0;
    std::size_t suffix_position_ = 0;
    char current_character_ = '\0';
    std::mutex mutex_;
    std::condition_variable condition_;
    bool released_ = false;
    bool marker_seen_ = false;
};

class ReleaseOnMultiPvBuffer final : public std::stringbuf {
public:
    explicit ReleaseOnMultiPvBuffer(GatedInputBuffer& input) : input_(input) {}

    int sync() override {
        if (str().find(" multipv 3 ") != std::string::npos) {
            input_.mark_marker();
        }
        return std::stringbuf::sync();
    }

private:
    GatedInputBuffer& input_;
};

class ReleaseOnMultiPvOrBookBuffer final : public std::stringbuf {
public:
    explicit ReleaseOnMultiPvOrBookBuffer(GatedInputBuffer& input) : input_(input) {}

    int sync() override {
        const std::string output = str();
        if (output.find(" multipv 3 ") != std::string::npos ||
            output.find("info string book move ") != std::string::npos) {
            input_.mark_marker();
        }
        return std::stringbuf::sync();
    }

private:
    GatedInputBuffer& input_;
};

class ReleaseOnSubstringBuffer final : public std::stringbuf {
public:
    ReleaseOnSubstringBuffer(GatedInputBuffer& input, std::string needle)
        : input_(input), needle_(std::move(needle)) {}

    int sync() override {
        if (str().find(needle_) != std::string::npos) {
            input_.mark_marker();
        }
        return std::stringbuf::sync();
    }

private:
    GatedInputBuffer& input_;
    std::string needle_;
};

class ReleaseOnDepthBuffer final : public std::stringbuf {
public:
    ReleaseOnDepthBuffer(GatedInputBuffer& input, int depth) : input_(input), depth_(depth) {}

    int sync() override {
        if (str().find("info depth " + std::to_string(depth_) + " ") != std::string::npos) {
            input_.mark_marker();
        }
        return std::stringbuf::sync();
    }

private:
    GatedInputBuffer& input_;
    int depth_;
};

// Streams a transcript in stages so a gated command is sent only after the
// previous search has finished publishing its best move. Stage 0 is available
// immediately; each release_stage() call makes the next stage readable.
class StagedGatedInputBuffer final : public std::streambuf {
public:
    explicit StagedGatedInputBuffer(std::vector<std::string> stages) : stages_(std::move(stages)) {}

    void release_stage() {
        {
            std::lock_guard lock(mutex_);
            if (released_stages_ < stages_.size()) {
                ++released_stages_;
            }
        }
        condition_.notify_all();
    }

    void release_all() {
        {
            std::lock_guard lock(mutex_);
            released_stages_ = stages_.size();
        }
        condition_.notify_all();
    }

    [[nodiscard]] bool wait_for_release_count(std::size_t count,
                                              std::chrono::milliseconds timeout) {
        std::unique_lock lock(mutex_);
        return condition_.wait_for(lock, scale_test_wait_timeout(timeout),
                                   [this, count] { return released_stages_ >= count; });
    }

protected:
    int_type underflow() override {
        std::unique_lock lock(mutex_);
        for (;;) {
            if (stage_index_ >= stages_.size()) {
                return traits_type::eof();
            }
            const std::string& stage = stages_[stage_index_];
            if (position_ < stage.size()) {
                current_character_ = stage[position_++];
                setg(&current_character_, &current_character_, &current_character_ + 1);
                return traits_type::to_int_type(current_character_);
            }
            if (released_stages_ > stage_index_ + 1 || released_stages_ >= stages_.size()) {
                ++stage_index_;
                position_ = 0;
                continue;
            }
            condition_.wait(lock, [this] { return released_stages_ > stage_index_ + 1; });
        }
    }

private:
    std::vector<std::string> stages_;
    std::size_t stage_index_ = 0;
    std::size_t position_ = 0;
    std::size_t released_stages_ = 1;
    char current_character_ = '\0';
    std::mutex mutex_;
    std::condition_variable condition_;
};

// Releases one input stage for every bestmove that appears in the captured
// output, so a follow-up command cannot race the search that precedes it.
class ReleaseOnBestmoveCountBuffer final : public std::stringbuf {
public:
    ReleaseOnBestmoveCountBuffer(StagedGatedInputBuffer& input, std::size_t count)
        : input_(input), expected_(count) {}

    int sync() override {
        const std::string text = str();
        std::size_t seen = 0;
        for (std::size_t position = text.find("bestmove ");
             position != std::string::npos;
             position = text.find("bestmove ", position + 1)) {
            ++seen;
        }
        while (released_ < seen && released_ < expected_) {
            ++released_;
            input_.release_stage();
        }
        return std::stringbuf::sync();
    }

private:
    StagedGatedInputBuffer& input_;
    std::size_t expected_;
    std::size_t released_ = 0;
};

class PonderGateEvaluator final : public koi::Evaluator {
public:
    explicit PonderGateEvaluator(GatedInputBuffer& input) : input_(input) {}

    [[nodiscard]] bool supports_concurrent_evaluation() const noexcept override { return true; }

    [[nodiscard]] int evaluate(const koi::GameState&, koi::Color) const override {
        {
            std::lock_guard lock(mutex_);
            started_ = true;
        }
        started_condition_.notify_one();
        input_.release();
        std::unique_lock lock(mutex_);
        release_condition_.wait(lock, [this] { return released_; });
        return 0;
    }

    [[nodiscard]] bool wait_for_started(std::chrono::milliseconds timeout) const {
        std::unique_lock lock(mutex_);
        return started_condition_.wait_for(lock, scale_test_wait_timeout(timeout),
                                           [this] { return started_; });
    }

    void release() const {
        {
            std::lock_guard lock(mutex_);
            released_ = true;
        }
        release_condition_.notify_all();
    }

private:
    GatedInputBuffer& input_;
    mutable std::mutex mutex_;
    mutable std::condition_variable started_condition_;
    mutable std::condition_variable release_condition_;
    mutable bool started_ = false;
    mutable bool released_ = false;
};

// The handshake contract lives in tests/data/uci/handshake.txt so the unit
// test and the PowerShell process test assert the same bytes.  {max_threads}
// is host dependent and {empty} keeps the trailing space of an empty string
// default visible instead of relying on editors to preserve it.
std::string expected_handshake() {
    std::ifstream input(koi::test::fixture_path("uci/handshake.txt"));
    require(input.good(), "the handshake fixture must exist");
    std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());

    std::string normalized;
    normalized.reserve(text.size());
    for (const char character : text) {
        if (character != '\r') {
            normalized.push_back(character);
        }
    }

    const auto replace_all = [&normalized](std::string_view needle, std::string_view value) {
        std::size_t position = normalized.find(needle);
        while (position != std::string::npos) {
            normalized.replace(position, needle.size(), value);
            position = normalized.find(needle, position + value.size());
        }
    };
    replace_all("{max_threads}", std::to_string(maximum_threads()));
    replace_all("{empty}", "");
    replace_all("{build_version}", KOI_ENGINE_BUILD_VERSION);
    replace_all("{build_commit}", KOI_ENGINE_BUILD_COMMIT);
    return normalized;
}

void test_uci_handshake_has_identity_and_supported_options_in_order() {
    const ControllerResult result = run_controller("uci\nquit\n");
    const std::string expected = expected_handshake();

    require(result.exit_code == 0, "quit must cause a normal shutdown");
    require(result.output == expected,
            "uci response must match tests/data/uci/handshake.txt");
}

void test_evalfile_load_after_hce_reports_nnue_mode() {
    const std::optional<std::string> network_path = koi::test::environment_value("KOI_NNUE_PATH");
    if (!network_path.has_value()) {
        return;  // direct runs without the CTest network environment
    }
    const std::string transcript =
        "uci\n"
        "setoption name EvalMode value hce\n"
        "setoption name EvalFile value " + *network_path + "\n"
        "position startpos\n"
        "go depth 1\n"
        "stop\n"
        "quit\n";
    const ControllerResult result = run_controller(transcript);
    require(result.exit_code == 0 && result.diagnostics.empty(),
            "EvalFile after EvalMode=hce must leave the protocol clean");
    require(result.output.find("info string evaluator hce") != std::string::npos,
            "EvalMode=hce must report its mode");
    require(result.output.find("info string NNUE enabled from") != std::string::npos,
            "EvalFile must load the network after HCE mode");
    require(result.output.find("info string evaluator nnue") != std::string::npos,
            "a successful EvalFile load must restore/report NNUE mode");
    const std::vector<std::string> bestmoves =
        lines_starting_with(output_lines(result.output), "bestmove ");
    require(bestmoves.size() == 1 &&
                is_legal_move(Position{}, first_bestmove_move(bestmoves[0])),
            "the search after the evaluator transition must complete legally");
}

void test_eval_mode_switch_during_search_and_rejected_evalfile() {
    const ControllerResult result = run_controller(
        "uci\n"
        "position startpos\n"
        "go infinite\n"
        "setoption name EvalMode value hce\n"
        "position startpos\n"
        "go depth 1\n"
        "stop\n"
        "setoption name EvalFile value definitely-not-a-network.nnue\n"
        "position startpos\n"
        "go depth 1\n"
        "stop\n"
        "quit\n");
    require(result.exit_code == 0 && result.diagnostics.empty(),
            "EvalMode/EvalFile transitions must keep the protocol clean");
    const std::vector<std::string> lines = output_lines(result.output);
    const std::vector<std::string> bestmoves = lines_starting_with(lines, "bestmove ");
    require(bestmoves.size() == 2,
            "each completed post-transition search must emit exactly one bestmove");
    for (const std::string& bestmove : bestmoves) {
        require(is_legal_move(Position{}, first_bestmove_move(bestmove)),
                "post-transition searches must return legal moves");
    }
    require(result.output.find("info string evaluator hce") != std::string::npos,
            "the HCE mode switch must be reported");
    require(result.output.find("info string EvalFile rejected") != std::string::npos,
            "a rejected EvalFile in HCE mode must be diagnosed");
}

void test_eval_mode_switches_between_hce_and_the_boot_evaluator() {
    const ControllerResult result = run_controller(
        "uci\n"
        "setoption name EvalMode value hce\n"
        "position startpos\n"
        "go depth 1\n"
        "stop\n"
        "setoption name EvalMode value nnue\n"
        "position startpos\n"
        "go depth 1\n"
        "stop\n"
        "setoption name EvalMode value nonsense\n"
        "position startpos\n"
        "go depth 1\n"
        "stop\n"
        "quit\n");
    require(result.exit_code == 0 && result.diagnostics.empty(),
            "EvalMode changes must leave the UCI stdio clean");
    const std::vector<std::string> lines = output_lines(result.output);
    const std::vector<std::string> bestmoves = lines_starting_with(lines, "bestmove ");
    require(bestmoves.size() == 3,
            "each stop-bounded search must complete exactly once across EvalMode changes");
    for (const std::string& bestmove : bestmoves) {
        require(is_legal_move(Position{}, first_bestmove_move(bestmove)),
                "an EvalMode search must return a legal bestmove");
    }
    require(result.output.find("info string evaluator hce") != std::string::npos,
            "selecting HCE must report the active evaluator");
    require(result.output.find("info string evaluator nnue") != std::string::npos,
            "restoring NNUE must report the active evaluator");
    require(result.output.find("option name EvalMode type combo default nnue var nnue var hce") !=
                std::string::npos,
            "EvalMode must be advertised as an nnue/hce combo");
}

void test_syzygy_options_accept_valid_values_and_ignore_invalid_values() {
    const ControllerResult result = run_controller(
        "uci\n"
        "setoption name SyzygyPath value definitely-missing-syzygy-path\n"
        "setoption name SyzygyPath value\n"
        "setoption name SyzygyProbeDepth value 1\n"
        "setoption name SyzygyProbeDepth value 0\n"
        "setoption name SyzygyProbeDepth value 101\n"
        "setoption name SyzygyProbeLimit value 5\n"
        "setoption name SyzygyProbeLimit value 6\n"
        "setoption name SyzygyInteriorDepth value 3\n"
        "setoption name SyzygyInteriorDepth value 0\n"
        "setoption name SyzygyInteriorDepth value 101\n"
        "setoption name Syzygy50MoveRule value false\n"
        "setoption name Syzygy50MoveRule value invalid\n"
        "position fen 4k3/8/8/8/8/8/8/4K3 w - - 0 1\n"
        "go depth 1\n"
        "stop\n"
        "quit\n");
    require(result.exit_code == 0, "invalid Syzygy options must not crash the controller");
    require(result.output.find("bestmove ") != std::string::npos,
            "an absent Syzygy path must fall back to ordinary search");
    require(result.diagnostics.empty(), "Syzygy option handling must keep diagnostics clean");
}

void test_legacy_strength_options_are_not_advertised() {
    const ControllerResult result = run_controller("uci\nquit\n");
    require(result.output.find("option name UCI_LimitStrength ") == std::string::npos,
            "the uncalibrated UCI_LimitStrength option must not be advertised");
    require(result.output.find("option name UCI_Elo ") == std::string::npos,
            "the uncalibrated UCI_Elo option must not be advertised");
    require(result.output.find("option name StrengthMode ") == std::string::npos,
            "the removed StrengthMode no-op option must not be advertised");
}

void test_legacy_strength_options_are_quiet_unknown_options() {
    const ControllerResult result = run_controller(
        "setoption name UCI_LimitStrength value true\n"
        "setoption name UCI_Elo value 3190\n"
        "setoption name StrengthMode value true\n"
        "position startpos\n"
        "go depth 1\n"
        "stop\n"
        "quit\n");
    require(result.exit_code == 0, "unknown legacy options must not crash the controller");
    require(lines_starting_with(output_lines(result.output), "bestmove ").size() == 1,
            "unknown legacy options must leave ordinary searches usable");
    require(result.diagnostics.empty(), "unknown legacy options must remain quiet");
}

void test_surviving_uci_strength_options_accept_valid_and_ignore_invalid_values() {
    const ControllerResult result = run_controller(
        "setoption name UCI_ShowWDL value true\n"
        "setoption name UCI_ShowWDL value invalid\n"
        "setoption name Move Overhead value 5000\n"
        "setoption name Move Overhead value 5001\n"
        "setoption name Slow Mover value 10\n"
        "setoption name Slow Mover value 9\n"
        "position startpos\n"
        "go depth 1\n"
        "stop\n"
        "quit\n");
    require(result.exit_code == 0,
            "valid and invalid values for surviving UCI options must not crash the controller");
    require(lines_starting_with(output_lines(result.output), "bestmove ").size() == 1,
            "surviving option values must leave ordinary searches usable");
    require(result.diagnostics.empty(),
            "valid and invalid values for surviving UCI options must remain quiet");
}

void test_en_croissant_option_names_are_case_insensitive() {
    koi::test::TempDirectory files;
    const std::filesystem::path book = files.path() / "en-croissant-book.bin";
    write_book(book, {{koi::GameState::startpos().polyglot_key(),
                       polyglot_move("e2", "e4"), 100, 0}});

    const ControllerResult book_file = run_controller_in_directory(
        "setoption name OwnBook value true\n"
        "setoption name bookfile value en-croissant-book.bin\n"
        "position startpos\n"
        "go depth 1\n"
        "quit\n",
        files.path());
    require(book_file.exit_code == 0 && book_file.diagnostics.empty() &&
                book_file.output.find("info string book move e2e4") != std::string::npos,
            "lowercase bookfile must be accepted by the En Croissant UCI workflow");

    const ControllerResult multipv = run_controller_in_directory(
        "setoption name BookFile value en-croissant-book.bin\n"
        "setoption name multipv value 2\n"
        "position startpos\n"
        "go depth 1\n"
        "stop\n"
        "quit\n",
        files.path());
    require(multipv.output.find("info string book move ") == std::string::npos,
            "lowercase multipv must bypass the opening book for analysis variations");

    const ControllerResult analysis = run_controller_in_directory(
        "setoption name BookFile value en-croissant-book.bin\n"
        "setoption name uci_analysemode value true\n"
        "position startpos\n"
        "go depth 1\n"
        "stop\n"
        "quit\n",
        files.path());
    const std::vector<std::string> bestmoves =
        lines_starting_with(output_lines(analysis.output), "bestmove ");
    require(analysis.exit_code == 0 && analysis.diagnostics.empty() &&
                analysis.output.find("info string book move ") == std::string::npos &&
                bestmoves.size() == 1 && is_legal_move(Position{}, bestmoves.front().substr(9)),
            "lowercase uci_analysemode must bypass the book and return one legal move");
}

void test_task1_wdl_output_is_optional_and_mate_scores_are_converted() {
    const ControllerResult omitted = run_controller(
        "setoption name OwnBook value false\n"
        "position startpos\n"
        "go infinite\nstop\nquit\n");
    for (const std::string& line : output_lines(omitted.output)) {
        if (line.starts_with("info depth ")) {
            require(line.find(" wdl ") == std::string::npos,
                    "WDL must be omitted when UCI_ShowWDL is disabled");
        }
    }

    GatedInputBuffer shown_input(
        "setoption name UCI_ShowWDL value true\n"
        "setoption name OwnBook value false\n"
        "position fen 7k/5Q2/6K1/8/8/8/8/8 w - - 0 1\n"
        "go infinite searchmoves f7e8\n", "stop\nquit\n");
    std::istream shown_input_stream(&shown_input);
    ReleaseOnDepthBuffer shown_output_buffer(shown_input, 1);
    std::ostream shown_output_stream(&shown_output_buffer);
    std::ostringstream shown_diagnostics;
    int shown_exit_code = -1;
    std::thread shown_controller_thread([&] {
        auto controller_holder = koi::test::make_uci_controller(shown_input_stream, shown_output_stream, shown_diagnostics);
        UciController& controller = *controller_holder;
        shown_exit_code = controller.run();
    });
    const bool shown_marker = shown_input.wait_for_marker(std::chrono::seconds(5));
    shown_input.release();
    shown_controller_thread.join();
    const std::string shown_output = shown_output_buffer.str();
    bool saw_wdl = false;
    bool saw_mate_wdl = false;
    require(shown_marker && shown_exit_code == 0 && shown_diagnostics.str().empty(),
            "the mate WDL transcript must complete cleanly after its first info line");
    for (const std::string& line : output_lines(shown_output)) {
        if (!line.starts_with("info depth ")) {
            continue;
        }
        const std::size_t wdl = line.find(" wdl ");
        require(wdl != std::string::npos,
                "enabled WDL output must contain a wdl triplet: " + shown_output);
        saw_wdl = true;
        saw_mate_wdl = saw_mate_wdl || line.find(" wdl 1000 0 0") != std::string::npos;
    }
    require(saw_wdl && saw_mate_wdl,
            "mate scores must use the deterministic winning WDL conversion: " + shown_output);
}

void test_task1_hidden_debug_file_is_relative_rotated_and_off_stdio() {
    koi::test::TempDirectory files;
    const std::filesystem::path log = files.path() / "koi-debug.log";
    {
        std::ofstream existing(log, std::ios::binary | std::ios::trunc);
        std::string block(1024 * 1024, 'x');
        for (int index = 0; index < 8; ++index) {
            existing.write(block.data(), static_cast<std::streamsize>(block.size()));
        }
    }
    for (int backup = 1; backup <= 3; ++backup) {
        std::ofstream existing(files.path() / ("koi-debug.log." + std::to_string(backup)),
                               std::ios::binary | std::ios::trunc);
        existing << "backup " << backup << '\n';
    }
    const ControllerResult result = run_controller_in_directory(
        "setoption name Debug value true\n"
        "setoption name DebugFile value relative-debug.log\n"
        "position startpos\n"
        "go depth 1\nquit\n", files.path());
    require(result.exit_code == 0 && result.diagnostics.empty(),
            "hidden diagnostics must not write to stderr");
    require(result.output.find("debug") == std::string::npos,
            "hidden diagnostics must not write arbitrary text to UCI stdout");
    require(std::filesystem::exists(files.path() / "relative-debug.log"),
            "relative DebugFile paths must resolve beside the executable");
    std::ifstream relative_log(files.path() / "relative-debug.log", std::ios::binary);
    const std::string relative_contents((std::istreambuf_iterator<char>(relative_log)), {});
    require(relative_contents.find("command position startpos") != std::string::npos &&
                relative_contents.find("search start generation") != std::string::npos &&
                relative_contents.find("search root generation") != std::string::npos &&
                relative_contents.find("position_record ") != std::string::npos &&
                relative_contents.find("legal_digest=") != std::string::npos &&
                relative_contents.find("go_record ") != std::string::npos &&
                relative_contents.find("completion_record ") != std::string::npos,
            "debug files must include structured position, search, and completion records");

    const ControllerResult defaulted = run_controller_in_directory(
        "setoption name Debug value true\nquit\n", files.path());
    require(defaulted.exit_code == 0 && std::filesystem::exists(log),
            "Debug with an empty path must create koi-debug.log beside the executable");
    require(std::filesystem::exists(files.path() / "koi-debug.log.1"),
            "debug logs must rotate at 8 MiB");
    require(std::filesystem::exists(files.path() / "koi-debug.log.2") &&
                std::filesystem::exists(files.path() / "koi-debug.log.3"),
            "debug rotation must retain the three newest backup files");
    require(!std::filesystem::exists(files.path() / "koi-debug.log.4"),
            "debug rotation must not create a fourth backup file");
}

void test_public_option_change_emits_exactly_one_bestmove() {
    const ControllerResult result = run_controller(
        "setoption name OwnBook value false\n"
        "position startpos\n"
        "go infinite\n"
        "setoption name Move Overhead value 20\n"
        "setoption name Slow Mover value 200\n"
        "go depth 1\n"
        "stop\nquit\n");
    require(lines_starting_with(output_lines(result.output), "bestmove ").size() == 1,
            "changing public options must stop and join the replaced search once");
}

void test_book_options_emit_one_seeded_marker_and_bestmove_for_normal_play() {
    koi::test::TempDirectory files;
    const std::filesystem::path book = files.path() / "controller-book.bin";
    const koi::GameState start = koi::GameState::startpos();
    write_book(book, {
        {start.polyglot_key(), polyglot_move("e2", "e4"), 1, 0},
        {start.polyglot_key(), polyglot_move("d2", "d4"), 100, 0},
    });

    const ControllerResult result = run_controller(
        "setoption name RandomSeed value 29\n"
        "setoption name OwnBook value false\n"
        "setoption name OwnBook value true\n"
        "setoption name OwnBook value invalid\n"
        "setoption name BookFile value " + koi::detail::path_to_utf8(book) + "\n"
        "setoption name BookDepth value 0\n"
        "setoption name BookDepth value 41\n"
        "position startpos\n"
        "go depth 1\n"
        "go depth 1\n"
        "quit\n");
    const std::vector<std::string> lines = output_lines(result.output);
    const std::vector<std::string> markers = lines_starting_with(lines, "info string book move ");
    const std::vector<std::string> bestmoves = lines_starting_with(lines, "bestmove ");

    require(result.exit_code == 0 && result.diagnostics.empty(),
            "valid and invalid book options must leave a normal transcript clean");
    require(markers.size() == 2 && bestmoves.size() == 2,
            "each normal book hit must emit exactly one marker and one bestmove");
    require(lines.size() == 4 && lines[0] == markers[0] && lines[1] == bestmoves[0] &&
                lines[2] == markers[1] && lines[3] == bestmoves[1],
            "each book marker must be immediately followed by its one bestmove");
    require(markers[0] == markers[1], "a nonzero RandomSeed must choose the same book move at the same root");
    require(markers[0].starts_with("info string book move ") && markers[0].ends_with(" depth 0"),
            "a valid unlimited BookDepth must survive an invalid replacement");
    const std::string move = markers[0].substr(std::string("info string book move ").size(), 4);
    require(bestmoves[0] == "bestmove " + move && bestmoves[1] == "bestmove " + move,
            "every book bestmove must be the legal selected move");
}

// A book shipped beside the executable is used without the GUI enabling
// OwnBook, but an explicit `OwnBook false` must still win.
void test_opening_book_is_auto_detected() {
    koi::test::TempDirectory files;
    const std::filesystem::path book = files.path() / "book.bin";
    const koi::GameState start = koi::GameState::startpos();
    write_book(book, {{start.polyglot_key(), polyglot_move("e2", "e4"), 1, 0}});

    const ControllerResult automatic = run_controller_in_directory(
        "setoption name BookFile value book.bin\n"
        "position startpos\n"
        "go depth 1\n"
        "stop\n"
        "quit\n",
        files.path());
    const std::vector<std::string> automatic_lines = output_lines(automatic.output);
    require(automatic.exit_code == 0 && automatic.diagnostics.empty(),
            "a default search with an available book must remain protocol-clean");
    require(lines_starting_with(automatic_lines, "info string book move ").size() == 1,
            "an available book must be used when OwnBook was never set");
    require(lines_starting_with(automatic_lines, "info string book detected: ").size() == 1,
            "the automatic book selection must be announced once");

    const ControllerResult refused = run_controller_in_directory(
        "setoption name BookFile value book.bin\n"
        "setoption name OwnBook value false\n"
        "position startpos\n"
        "go depth 1\n"
        "stop\n"
        "quit\n",
        files.path());
    const std::vector<std::string> refused_lines = output_lines(refused.output);
    require(refused.exit_code == 0 && refused.diagnostics.empty(),
            "an explicit OwnBook false search must remain protocol-clean");
    require(lines_starting_with(refused_lines, "info string book move ").empty(),
            "an explicit OwnBook false must disable the auto-detected book");
    require(lines_starting_with(refused_lines, "bestmove ").size() == 1,
            "the search must still return one bestmove");
}

void test_invalid_book_is_not_announced_as_detected() {
    koi::test::TempDirectory files;
    const std::filesystem::path book = files.path() / "book.bin";
    {
        // 40 bytes: not a whole number of 16-byte Polyglot records, so the
        // loader will reject it and detection must not claim otherwise.
        std::ofstream stream(book, std::ios::binary);
        const std::string bytes(40, '\0');
        stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }

    const ControllerResult result = run_controller_in_directory(
        "setoption name BookFile value book.bin\n"
        "position startpos\n"
        "go depth 1\n"
        "stop\n"
        "quit\n",
        files.path());
    const std::vector<std::string> lines = output_lines(result.output);
    require(result.exit_code == 0 && result.diagnostics.empty(),
            "a rejected book must leave the transcript protocol-clean");
    require(lines_starting_with(lines, "info string book detected: ").empty(),
            "a file the loader rejects must not be announced as a detected book");
    require(lines_starting_with(lines, "info string book move ").empty(),
            "a rejected book must not produce book moves");
    require(lines_starting_with(lines, "bestmove ").size() == 1,
            "the search must still return exactly one bestmove");
}

void test_book_random_option_accepts_valid_values_and_ignores_invalid_values() {
    koi::test::TempDirectory files;
    const std::filesystem::path book = files.path() / "deterministic-controller-book.bin";
    const koi::GameState start = koi::GameState::startpos();
    write_book(book, {
        {start.polyglot_key(), polyglot_move("e2", "e4"), 1, 0},
        {start.polyglot_key(), polyglot_move("d2", "d4"), 100, 0},
    });

    const ControllerResult result = run_controller(
        "setoption name BookFile value " + koi::detail::path_to_utf8(book) + "\n"
        "setoption name OwnBook value true\n"
        "setoption name BookRandom value false\n"
        "setoption name BookRandom value invalid\n"
        "position startpos\n"
        "go depth 1\n"
        "quit\n");
    const std::vector<std::string> lines = output_lines(result.output);
    const std::vector<std::string> markers = lines_starting_with(lines, "info string book move ");
    const std::vector<std::string> bestmoves = lines_starting_with(lines, "bestmove ");

    require(result.exit_code == 0 && result.diagnostics.empty(),
            "valid and invalid BookRandom values must remain protocol-clean");
    require(markers.size() == 1 && markers[0] == "info string book move d2d4 depth 0",
            "BookRandom false and an invalid replacement must retain deterministic selection");
    require(bestmoves.size() == 1 && bestmoves[0] == "bestmove d2d4",
            "deterministic book selection must emit the selected legal move");
}

void test_book_safety_options_reject_poisoned_moves_and_fallback_to_search() {
    koi::test::TempDirectory files;
    const auto unsafe_position = koi::GameState::from_fen(
        "k3r3/8/8/8/4Q3/8/8/K7 w - - 0 1");
    require(unsafe_position.has_value(), "the book-safety fixture FEN must be valid");
    const koi::GameState unsafe = *unsafe_position;
    const std::filesystem::path book = files.path() / "unsafe-controller-book.bin";
    write_book(book, {{unsafe.polyglot_key(), polyglot_move("e4", "e3"), 100, 0}});

    const ControllerResult safe = run_controller(
        "setoption name BookFile value " + koi::detail::path_to_utf8(book) + "\n"
        "setoption name OwnBook value true\n"
        "setoption name BookSafety value true\n"
        "setoption name BookSafetyDepth value 2\n"
        "position fen k3r3/8/8/8/4Q3/8/8/K7 w - - 0 1\n"
        "go depth 1\n"
        "stop\n"
        "quit\n");
    const ControllerResult disabled = run_controller(
        "setoption name BookFile value " + koi::detail::path_to_utf8(book) + "\n"
        "setoption name OwnBook value true\n"
        "setoption name BookSafety value false\n"
        "setoption name BookSafetyDepth value 9\n"
        "position fen k3r3/8/8/8/4Q3/8/8/K7 w - - 0 1\n"
        "go depth 1\n"
        "quit\n");

    require(safe.exit_code == 0 && safe.diagnostics.empty() &&
                lines_starting_with(output_lines(safe.output), "info string book move ").empty(),
            "BookSafety must reject a poisoned move and fall back silently to search");
    require(disabled.exit_code == 0 && disabled.diagnostics.empty() &&
                disabled.output.find("info string book move e4e3") != std::string::npos &&
                disabled.output.find("bestmove e4e3") != std::string::npos,
            "BookSafety=false must preserve the legal configured book move");
}

void test_book_fallback_and_analysis_style_commands_search_without_markers() {
    koi::test::TempDirectory files;
    const std::filesystem::path book = files.path() / "controller-book.bin";
    const koi::GameState start = koi::GameState::startpos();
    write_book(book, {{start.polyglot_key(), polyglot_move("e2", "e4"), 1, 0}});

    const std::filesystem::path malformed = files.path() / "malformed.bin";
    {
        std::ofstream stream(malformed, std::ios::binary);
        stream.put('x');
    }
    const ControllerResult missing_fallback = run_controller(
        "setoption name BookFile value " + koi::detail::path_to_utf8(files.path() / "missing.bin") + "\n"
        "position startpos\n"
        "go depth 1\n"
        "stop\n"
        "quit\n");
    const ControllerResult malformed_fallback = run_controller(
        "setoption name BookFile value " + koi::detail::path_to_utf8(malformed) + "\n"
        "position startpos\n"
        "go depth 1\n"
        "stop\n"
        "quit\n");
    for (const ControllerResult* fallback : {&missing_fallback, &malformed_fallback}) {
        const std::vector<std::string> lines = output_lines(fallback->output);
        const std::vector<std::string> bestmoves = lines_starting_with(lines, "bestmove ");
        require(fallback->exit_code == 0 && fallback->diagnostics.empty(),
                "unusable books must leave normal-play fallback transcripts clean");
        require(lines_starting_with(lines, "info string book move ").empty(),
                "a missing or malformed book must silently fall back to search");
        require(bestmoves.size() == 1 && is_legal_move(Position{}, first_bestmove_move(bestmoves[0])),
                "unusable book fallback must emit one legal normal-search bestmove");
    }

    const ControllerResult bypass = run_controller(
        "setoption name BookFile value " + koi::detail::path_to_utf8(book) + "\n"
        "setoption name UCI_AnalyseMode value true\n"
        "position startpos\n"
        "go depth 1\n"
        "stop\n"
        "setoption name UCI_AnalyseMode value false\n"
        "go infinite\n"
        "stop\n"
        "go ponder depth 1\n"
        "stop\n"
        "go searchmoves e2e4 depth 1\n"
        "stop\n"
        "quit\n");
    const std::vector<std::string> markers =
        lines_starting_with(output_lines(bypass.output), "info string book move ");
    const std::vector<std::string> bestmoves =
        lines_starting_with(output_lines(bypass.output), "bestmove ");
    require(bypass.exit_code == 0 && bypass.diagnostics.empty(),
            "analysis-style book bypass commands must leave stderr clean");
    require(markers.empty(), "analysis, infinite, ponder, and searchmoves commands must bypass the book");
    require(bestmoves.size() == 4 && bestmoves.back() == "bestmove e2e4",
            "every bypassed command must preserve its exactly-once search completion");
}

void test_multipv_search_bypasses_a_matching_book_without_analysis_mode() {
    koi::test::TempDirectory files;
    const std::filesystem::path book = files.path() / "multipv-book.bin";
    const koi::GameState start = koi::GameState::startpos();
    write_book(book, {{start.polyglot_key(), polyglot_move("e2", "e4"), 1, 0}});

    GatedInputBuffer input(
        "setoption name BookFile value " + koi::detail::path_to_utf8(book) + "\n"
        "setoption name MultiPV value 3\n"
        "position startpos\n"
        "go depth 1\n",
        "stop\nquit\n");
    std::istream input_stream(&input);
    ReleaseOnMultiPvOrBookBuffer output_buffer(input);
    std::ostream output(&output_buffer);
    std::ostringstream diagnostics;
    int exit_code = -1;
    std::thread controller_thread([&] {
        auto controller_holder = koi::test::make_uci_controller(input_stream, output, diagnostics);
        UciController& controller = *controller_holder;
        exit_code = controller.run();
    });
    const bool marker_seen = input.wait_for_marker(std::chrono::seconds(5));
    if (!marker_seen) {
        input.release();
    }
    controller_thread.join();

    const std::vector<std::string> lines = output_lines(output_buffer.str());
    const std::vector<std::string> infos = lines_starting_with(lines, "info depth ");
    const std::vector<std::string> bestmoves = lines_starting_with(lines, "bestmove ");

    require(marker_seen, "MultiPV search must reach its third variation rather than stop at a book hit");
    require(exit_code == 0 && diagnostics.str().empty(),
            "a normal MultiPV transcript with a matching book must remain protocol-clean");
    require(lines_starting_with(lines, "info string book move ").empty(),
            "MultiPV greater than one must bypass a matching opening-book entry");
    bool saw_multipv_one = false;
    bool saw_multipv_two = false;
    bool saw_multipv_three = false;
    for (const std::string& info : infos) {
        require(is_valid_search_info(info), "MultiPV book bypass must emit valid search info");
        saw_multipv_one = saw_multipv_one || info.find(" multipv 1 ") != std::string::npos;
        saw_multipv_two = saw_multipv_two || info.find(" multipv 2 ") != std::string::npos;
        saw_multipv_three = saw_multipv_three || info.find(" multipv 3 ") != std::string::npos;
    }
    require(saw_multipv_one && saw_multipv_two && saw_multipv_three,
            "MultiPV book bypass must retain all requested ranked search variations");
    require(bestmoves.size() == 1 && is_legal_move(Position{}, first_bestmove_move(bestmoves[0])),
            "MultiPV book bypass must retain exactly one legal search completion");
}

void test_ponderhit_keeps_the_entire_ponder_workflow_out_of_the_book() {
    koi::test::TempDirectory files;
    const std::filesystem::path book = files.path() / "ponder-book.bin";
    const koi::GameState start = koi::GameState::startpos();
    write_book(book, {{start.polyglot_key(), polyglot_move("e2", "e4"), 1, 0}});

    GatedInputBuffer input(
        "setoption name BookFile value " + koi::detail::path_to_utf8(book) + "\n"
        "position startpos\n"
        "go ponder depth 2\n",
        "ponderhit\n"
        "stop\n"
        "quit\n");
    std::istream input_stream(&input);
    ReleaseOnDepthBuffer output_buffer(input, 2);
    std::ostream output(&output_buffer);
    std::ostringstream diagnostics;
    int exit_code = -1;
    std::thread controller_thread([&] {
        auto controller_holder = koi::test::make_uci_controller(input_stream, output, diagnostics);
        UciController& controller = *controller_holder;
        exit_code = controller.run();
    });
    const bool marker_seen = input.wait_for_marker(std::chrono::seconds(5));
    if (!marker_seen) {
        input.release();
    }
    controller_thread.join();

    const std::vector<std::string> lines = output_lines(output_buffer.str());
    const std::vector<std::string> bestmoves = lines_starting_with(lines, "bestmove ");

    require(marker_seen, "ponderhit book bypass must observe a completed ponder PV");
    require(exit_code == 0 && diagnostics.str().empty(),
            "a ponderhit transcript must shut down cleanly");
    require(lines_starting_with(lines, "info string book move ").empty(),
            "ponderhit must not turn a ponder workflow into a book search");
    std::vector<koi::Move> expected_pv;
    for (const std::string& line : lines) {
        if (!line.starts_with("info depth ") || line.find(" multipv 1 ") == std::string::npos) {
            continue;
        }
        const std::size_t pv_start = line.find(" pv ");
        if (pv_start == std::string::npos) {
            continue;
        }
        std::istringstream pv_stream(line.substr(pv_start + 4));
        for (std::string move; pv_stream >> move;) {
            const auto parsed = koi::Move::parse_uci(move);
            require(parsed.has_value(), "ponder book bypass PV must contain coordinate moves");
            expected_pv.push_back(*parsed);
        }
        if (expected_pv.size() >= 2) {
            break;
        }
        expected_pv.clear();
    }
    require(expected_pv.size() >= 2, "ponderhit book bypass must retain an expected reply");
    const auto continued_bestmove = bestmoves.size() == 1 ?
        koi::Move::parse_uci(first_bestmove_move(bestmoves[0])) : std::nullopt;
    require(bestmoves.size() == 1 && continued_bestmove.has_value() &&
                Position{}.is_legal(*continued_bestmove),
            "ponderhit must retain one legal search completion outside the book");
}

void test_book_depth_boundaries_and_invalid_values_preserve_the_previous_limit() {
    koi::test::TempDirectory files;
    const std::filesystem::path book = files.path() / "depth-book.bin";
    const std::vector<std::string_view> first_fifteen{
        "g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8",
        "g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1",
    };
    const std::vector<std::string_view> first_sixteen{
        "g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8",
        "g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8",
    };
    const koi::GameState ply_fifteen = position_after(first_fifteen);
    const koi::GameState ply_sixteen = position_after(first_sixteen);
    write_book(book, {
        {ply_fifteen.polyglot_key(), polyglot_move("e7", "e5"), 1, 0},
        {ply_sixteen.polyglot_key(), polyglot_move("e2", "e4"), 1, 0},
    });

    const ControllerResult result = run_controller(
        "setoption name BookFile value " + koi::detail::path_to_utf8(book) + "\n"
        "setoption name OwnBook value true\n"
        "setoption name BookDepth value 16\n"
        "position startpos moves " + join_moves(first_fifteen) + "\n"
        "go depth 1\n"
        "position startpos moves " + join_moves(first_sixteen) + "\n"
        "go depth 1\n"
        "stop\n"
        "setoption name BookDepth value 0\n"
        "position startpos moves " + join_moves(first_sixteen) + "\n"
        "go depth 1\n"
        "setoption name BookDepth value 41\n"
        "position startpos moves " + join_moves(first_sixteen) + "\n"
        "go depth 1\n"
        "quit\n");
    const std::vector<std::string> markers =
        lines_starting_with(output_lines(result.output), "info string book move ");

    require(result.exit_code == 0 && result.diagnostics.empty(),
            "book-depth boundary commands must leave a clean transcript");
    require(markers.size() == 3, "BookDepth 16 must exclude ply 16 while zero remains unlimited");
    require(markers[0] == "info string book move e7e5 depth 15",
            "BookDepth 16 must still use a book move at ply 15");
    require(markers[1] == "info string book move e2e4 depth 16" &&
                markers[2] == "info string book move e2e4 depth 16",
            "unlimited BookDepth and an invalid replacement must both retain ply-16 book use");
}

void test_book_option_changes_suppress_active_search_generations() {
    const ControllerResult result = run_controller(
        "position startpos\n"
        "go infinite\n"
        "setoption name OwnBook value false\n"
        "go infinite\n"
        "setoption name BookRandom value true\n"
        "go infinite\n"
        "setoption name BookRandom value invalid\n"
        "go infinite\n"
        "setoption name BookFile value missing.bin\n"
        "go infinite\n"
        "setoption name BookDepth value 0\n"
        "go infinite\n"
        "stop\n"
        "stop\n"
        "quit\n");
    const std::vector<std::string> bestmoves =
        lines_starting_with(output_lines(result.output), "bestmove ");

    require(result.exit_code == 0 && result.diagnostics.empty(),
            "book option changes during search must leave a clean transcript");
    require(bestmoves.size() == 1 && is_legal_move(Position{}, first_bestmove_move(bestmoves[0])),
            "each book option change must suppress stale searches and leave one current completion");
}

void test_hash_options_preserve_the_contract_and_never_advertise_threads() {
    const ControllerResult result = run_controller(
        "uci\n"
        "setoption name Hash value 1\n"
        "setoption name Hash value 0\n"
        "setoption name Hash value 4097\n"
        "setoption name Clear Hash\n"
        "isready\n"
        "quit\n");

    require(result.exit_code == 0, "Hash and Clear Hash commands must leave the controller usable");
    require(result.output.find("option name Hash type spin default 512 min 1 max 4096\n") != std::string::npos,
            "the Hash option must retain its documented default and bounds");
    require(result.output.find("option name Clear Hash type button\n") != std::string::npos,
            "Clear Hash must remain a UCI button option");
    require(result.output.find("option name Threads type spin default 1 min 1 max ") != std::string::npos,
            "Threads must remain a valid advertised UCI option");
    require(result.output.find("option name UCI_AnalyseMode type check default false\n") != std::string::npos,
            "UCI_AnalyseMode must be advertised for Lucas Chess");
    require(result.output.find("option name MultiPV type spin default 1 min 1 max 16\n") != std::string::npos,
            "MultiPV must retain its Lucas Chess range");
    require(result.output.find("option name Ponder type check default false\n") != std::string::npos,
            "Ponder must be advertised for Lucas Chess");
    require(result.output.ends_with("readyok\n"), "Hash option changes and Clear Hash must not disrupt isready");
}

void test_threads_option_accepts_valid_values_and_ignores_invalid_values() {
    const std::string valid_threads = std::to_string(maximum_threads());
    const ControllerResult result = run_controller(
        "setoption name Threads value " + valid_threads + "\n"
        "setoption name Threads value 0\n"
        "setoption name Threads value 65\n"
        "position startpos\n"
        "go depth 1\n"
        "stop\n"
        "quit\n");
    const std::vector<std::string> bestmoves =
        lines_starting_with(output_lines(result.output), "bestmove ");
    require(result.exit_code == 0, "valid and invalid Threads options must not crash the controller");
    require(bestmoves.size() == 1 && bestmoves[0].starts_with("bestmove "),
            "the accepted option must leave the controller able to search");
}

void test_threads_and_move_overhead_changes_suppress_the_active_generation() {
    const std::string valid_threads = std::to_string(std::min<std::size_t>(2, maximum_threads()));
    const ControllerResult result = run_controller(
        "position startpos\n"
        "go infinite\n"
        "setoption name Threads value " + valid_threads + "\n"
        "go infinite\n"
        "setoption name Move Overhead value 50\n"
        "go infinite\n"
        "stop\n"
        "quit\n");
    const std::vector<std::string> bestmoves =
        lines_starting_with(output_lines(result.output), "bestmove ");
    require(bestmoves.size() == 1, "changing Threads or Move Overhead must suppress the replaced search result");
    require(is_legal_move(Position{}, first_bestmove_move(bestmoves[0])),
            "the surviving search after an option change must return a legal move");
}

void test_lucas_analysis_options_accept_valid_values_ignore_invalid_values_and_emit_multipv() {
    GatedInputBuffer input(
        "setoption name UCI_AnalyseMode value TRUE\n"
        "setoption name MultiPV value 3\n"
        "setoption name Ponder value TrUe\n"
        "setoption name MultiPV value 0\n"
        "setoption name MultiPV value 17\n"
        "setoption name Ponder value maybe\n"
        "position startpos\n"
        "go depth 1\n",
        "stop\nquit\n");
    std::istream input_stream(&input);
    ReleaseOnMultiPvBuffer output_buffer(input);
    std::ostream output(&output_buffer);
    std::ostringstream diagnostics;
    int exit_code = -1;
    std::thread controller_thread([&] {
        auto controller_holder = koi::test::make_uci_controller(input_stream, output, diagnostics);
        UciController& controller = *controller_holder;
        exit_code = controller.run();
    });
    const bool marker_seen = input.wait_for_marker(std::chrono::seconds(5));
    if (!marker_seen) {
        input.release();
    }
    controller_thread.join();

    const std::vector<std::string> lines = output_lines(output_buffer.str());
    const std::vector<std::string> infos = lines_starting_with(lines, "info ");
    const std::vector<std::string> bestmoves = lines_starting_with(lines, "bestmove ");

    require(marker_seen, "MultiPV must produce an observable third principal variation");
    require(exit_code == 0 && diagnostics.str().empty(),
            "valid and invalid Lucas analysis options must leave the controller usable and quiet");
    require(infos.size() >= 3, "MultiPV must emit at least three info lines");
    bool saw_multipv_one = false;
    bool saw_multipv_two = false;
    bool saw_multipv_three = false;
    for (const std::string& info : infos) {
        require(is_valid_search_info(info),
                "every search info line must include a valid multipv field between seldepth and score");
        saw_multipv_one = saw_multipv_one || info.find(" multipv 1 ") != std::string::npos;
        saw_multipv_two = saw_multipv_two || info.find(" multipv 2 ") != std::string::npos;
        saw_multipv_three = saw_multipv_three || info.find(" multipv 3 ") != std::string::npos;
    }
    require(saw_multipv_one && saw_multipv_two && saw_multipv_three,
            "MultiPV must emit distinct ranked lines for all three requested variations");
    require(bestmoves.size() == 1 && is_legal_move(Position{}, first_bestmove_move(bestmoves[0])),
            "Lucas analysis options must retain exactly one legal bestmove");
}

void test_lucas_analysis_option_changes_suppress_the_active_generation() {
    const ControllerResult result = run_controller(
        "position startpos\n"
        "go infinite\n"
        "setoption name UCI_AnalyseMode value true\n"
        "go infinite\n"
        "setoption name MultiPV value 3\n"
        "go infinite\n"
        "setoption name Ponder value true\n"
        "go infinite\n"
        "stop\n"
        "quit\n");
    const std::vector<std::string> bestmoves =
        lines_starting_with(output_lines(result.output), "bestmove ");

    require(bestmoves.size() == 1 && is_legal_move(Position{}, first_bestmove_move(bestmoves[0])),
            "changing Lucas analysis options must suppress replaced search generations");
}

void test_ponderhit_continues_the_ponder_search_in_place() {
    koi::test::TempDirectory files;
    const std::filesystem::path log_path = files.path() / "ponderhit-continuation.log";
    GatedInputBuffer input(
        "setoption name Debug value true\n"
        "setoption name DebugFile value " + koi::detail::path_to_utf8(log_path) + "\n"
        "position startpos\n"
        "go ponder searchmoves e2e4 depth 2\n",
        "ponderhit\n"
        "stop\n"
        "quit\n");
    std::istream input_stream(&input);
    ReleaseOnDepthBuffer output_buffer(input, 2);
    std::ostream output(&output_buffer);
    std::ostringstream diagnostics;
    int exit_code = -1;
    std::thread controller_thread([&] {
        UciController controller(input_stream, output, diagnostics,
                                 koi::SearchService{std::make_shared<koi::test::MaterialEvaluator>(), {}, 1},
                                 files.path());
        exit_code = controller.run();
    });
    const bool marker_seen = input.wait_for_marker(std::chrono::seconds(5));
    if (!marker_seen) {
        input.release();
    }
    controller_thread.join();
    const std::vector<std::string> lines = output_lines(output_buffer.str());
    const std::vector<std::string> bestmoves = lines_starting_with(lines, "bestmove ");

    require(marker_seen, "ponderhit continuation must observe a completed two-move ponder PV");
    require(exit_code == 0 && diagnostics.str().empty(),
            "a ponderhit continuation transcript must shut down normally");
    require(bestmoves.size() == 1 && bestmoves[0] == "bestmove e2e4",
            "a ponderhit must continue the filtered search root instead of restarting it");

    std::ifstream log_stream(log_path);
    const std::string log((std::istreambuf_iterator<char>(log_stream)),
                          std::istreambuf_iterator<char>());
    require(log.find("\"event\":\"ponderhit\"") != std::string::npos &&
                log.find("\"continued\":true") != std::string::npos,
            "a ponderhit must be recorded as an in-place continuation");
    std::size_t search_starts = 0;
    for (std::size_t position = log.find("search start generation");
         position != std::string::npos;
         position = log.find("search start generation", position + 1)) {
        ++search_starts;
    }
    require(search_starts == 1, "a ponderhit continuation must not launch a second search");
}

void test_large_hash_option_is_capped_without_crashing_the_controller() {
    koi::HashMemoryPolicy policy;
    policy.memory_provider = [] {
        return koi::HashMemorySnapshot{
            128ULL * 1024ULL * 1024ULL,
            96ULL * 1024ULL * 1024ULL,
            16ULL * 1024ULL * 1024ULL};
    };

    std::istringstream input(
        "setoption name Hash value 4096\n"
        "isready\n"
        "position startpos\n"
        "go depth 1\n"
        "quit\n");
    std::ostringstream output;
    std::ostringstream diagnostics;
    UciController controller(input, output, diagnostics,
                              koi::SearchService{std::make_shared<koi::test::MaterialEvaluator>(),
                                                 std::move(policy), 1});
    require(controller.run() == 0, "a capped large hash request must not crash the controller");
    require(output.str().find("info string hash requested 4096 MB effective ") != std::string::npos,
            "a reduced large hash request must be reported as valid UCI info");
    require(output.str().find("readyok\n") != std::string::npos,
            "a capped large hash request must leave isready usable");
}

void test_hash_allocation_failure_preserves_table_and_controller() {
    // Allow the initial table allocation, then fail every resize: the Hash
    // option must report allocation_failed, keep the previous table, and leave
    // the controller able to search normally.
    auto allocations = std::make_shared<int>(0);
    koi::HashMemoryPolicy policy;
    policy.allocation_failure = [allocations](std::size_t) {
        return (*allocations)++ > 0;
    };

    std::istringstream input(
        "setoption name Hash value 64\n"
        "isready\n"
        "position startpos\n"
        "go depth 1\n"
        "stop\n"
        "quit\n");
    std::ostringstream output;
    std::ostringstream diagnostics;
    UciController controller(input, output, diagnostics,
                              koi::SearchService{std::make_shared<koi::test::MaterialEvaluator>(),
                                                 std::move(policy), 1});
    require(controller.run() == 0,
            "a failed hash allocation must not crash the controller");
    require(diagnostics.str().empty(),
            "a failed hash allocation must not write diagnostics");
    require(output.str().find("reason allocation_failed") != std::string::npos,
            "a failed hash allocation must be reported as allocation_failed");
    require(output.str().find("readyok\n") != std::string::npos,
            "isready must stay usable after a failed hash allocation");
    require(lines_starting_with(output_lines(output.str()), "bestmove ").size() == 1,
            "the controller must still complete one search after a failed hash allocation");
}

void test_immediate_ponderhit_without_observed_reply_still_answers() {
    GatedInputBuffer input(
        "position startpos\n"
        "go ponder depth 2\n",
        "ponderhit\n"
        "stop\n"
        "quit\n");
    auto evaluator = std::make_shared<PonderGateEvaluator>(input);
    std::istream input_stream(&input);
    std::ostringstream output;
    std::ostringstream diagnostics;
    int exit_code = -1;
    std::thread controller_thread([&] {
        UciController controller(input_stream, output, diagnostics,
                                 koi::SearchService{evaluator, {}, 1});
        exit_code = controller.run();
    });

    require(evaluator->wait_for_started(std::chrono::seconds(5)),
            "the ponder test must reach evaluation before releasing ponderhit");
    evaluator->release();
    controller_thread.join();

    require(exit_code == 0 && diagnostics.str().empty(),
            "an immediate ponderhit must shut down cleanly");
    const std::vector<std::string> bestmoves =
        lines_starting_with(output_lines(output.str()), "bestmove ");
    require(bestmoves.size() == 1 && is_legal_move(Position{}, first_bestmove_move(bestmoves[0])),
            "a ponderhit always obliges the engine to answer: even without an observed expected "
            "reply it must emit exactly one legal bestmove instead of leaving the GUI waiting");
}

void test_quit_and_eof_suppress_a_ponderhit_replacement_search() {
    const ControllerResult quit = run_controller(
        "position startpos\n"
        "go ponder depth 2\n"
        "ponderhit\n"
        "quit\n");
    const ControllerResult eof = run_controller(
        "position startpos\n"
        "go ponder depth 2\n"
        "ponderhit\n");

    require(quit.exit_code == 0 && eof.exit_code == 0,
            "quit and EOF must both shut down a restarted ponder search cleanly");
    require(lines_starting_with(output_lines(quit.output), "bestmove ").empty(),
            "quit must suppress a ponderhit replacement search's late bestmove");
    require(lines_starting_with(output_lines(eof.output), "bestmove ").empty(),
            "EOF must suppress a ponderhit replacement search's late bestmove");
}

void test_idle_ponderhit_is_quiet() {
    const ControllerResult result = run_controller("ponderhit\nquit\n");

    require(result.exit_code == 0, "an idle ponderhit transcript must shut down normally");
    require(result.output.empty(), "ponderhit without an active ponder search must be quiet");
}

void test_stopping_ponder_search_emits_one_legal_bestmove() {
    const ControllerResult result = run_controller(
        "position startpos\n"
        "go ponder depth 2\n"
        "stop\n"
        "quit\n");
    const std::vector<std::string> bestmoves =
        lines_starting_with(output_lines(result.output), "bestmove ");

    require(result.exit_code == 0, "ponder stop transcript must shut down normally");
    require(bestmoves.size() == 1 && is_legal_move(Position{}, first_bestmove_move(bestmoves[0])),
            "stopping ponder must emit exactly one legal bestmove");
}

void test_stopping_ponder_search_preserves_the_searchmoves_root_filter() {
    const ControllerResult result = run_controller(
        "position startpos\n"
        "go ponder searchmoves e2e4\n"
        "stop\n"
        "quit\n");
    const std::vector<std::string> bestmoves =
        lines_starting_with(output_lines(result.output), "bestmove ");

    require(bestmoves.size() == 1 && bestmoves[0] == "bestmove e2e4",
            "stopping a filtered ponder search must retain its only legal root move");
}

void test_stopping_terminal_ponder_search_emits_0000() {
    const ControllerResult result = run_controller(
        "position fen 7k/6Q1/5K2/8/8/8/8/8 b - - 0 1\n"
        "go ponder\n"
        "stop\n"
        "quit\n");
    const std::vector<std::string> bestmoves =
        lines_starting_with(output_lines(result.output), "bestmove ");

    require(bestmoves.size() == 1 && bestmoves[0] == "bestmove 0000",
            "stopping a terminal ponder search must emit exactly one bestmove 0000");
}

void test_isready_writes_readyok() {
    const ControllerResult result = run_controller("isready\nquit\n");

    require(result.output == "readyok\n", "isready must write readyok");
}

void test_deterministic_search_repeats_the_best_move_with_compatibility_seed() {
    // Each search must finish on its own before the next command is sent:
    // interrupting a search with stop lets the scheduler pick between the
    // completed and aborted root fallbacks, which is not a determinism claim.
    StagedGatedInputBuffer input({
        "setoption name RandomSeed value 42\n"
        "position startpos\n"
        "go depth 2\n",
        "stop\n"
        "setoption name RandomSeed value 42\n"
        "position startpos\n"
        "go depth 2\n",
        "stop\n"
        "quit\n"});
    std::istream input_stream(&input);
    ReleaseOnBestmoveCountBuffer output_buffer(input, 2);
    std::ostream output(&output_buffer);
    std::ostringstream diagnostics;
    int exit_code = -1;
    std::thread controller_thread([&] {
        auto controller_holder = koi::test::make_uci_controller(input_stream, output, diagnostics);
        UciController& controller = *controller_holder;
        exit_code = controller.run();
    });
    const bool both_searches_completed =
        input.wait_for_release_count(3, std::chrono::seconds(15));
    if (!both_searches_completed) {
        input.release_all();
    }
    controller_thread.join();

    const std::vector<std::string> bestmoves =
        lines_starting_with(output_lines(output_buffer.str()), "bestmove ");
    const Position initial;

    require(both_searches_completed && exit_code == 0 && diagnostics.str().empty(),
            "both deterministic searches must complete before the transcript ends");
    require(bestmoves.size() == 2, "each go command must emit exactly one bestmove");
    require(bestmoves[0] == bestmoves[1], "deterministic search must repeat from the same root");
    require(is_legal_move(initial, first_bestmove_move(bestmoves[0])),
            "the deterministic start-position move must be legal");
}

void test_startpos_and_fen_move_lists_define_the_search_root() {
    const ControllerResult result = run_controller(
        "position startpos moves e2e4 e7e5 g1f3\n"
        "go depth 1\n"
        "stop\n"
        "position fen r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1 moves e1g1\n"
        "go depth 1\n"
        "stop\n"
        "quit\n");
    const std::vector<std::string> bestmoves =
        lines_starting_with(output_lines(result.output), "bestmove ");
    Position after_startpos;
    Position after_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");

    require(after_startpos.apply_uci("e2e4") && after_startpos.apply_uci("e7e5") &&
                after_startpos.apply_uci("g1f3"),
            "test fixture start-position moves must be legal");
    require(after_fen.apply_uci("e1g1"), "test fixture FEN move must be legal");
    require(bestmoves.size() == 2, "both go commands must receive one bestmove");
    require(is_legal_move(after_startpos, first_bestmove_move(bestmoves[0])),
            "startpos move list must be applied before searching");
    require(is_legal_move(after_fen, first_bestmove_move(bestmoves[1])),
            "FEN move list must be applied before searching");
}

void test_all_go_limits_and_malformed_values_are_accepted_without_crashing() {
    const ControllerResult result = run_controller(
        "position fen rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 2\n"
        "go depth 1\nstop\n"
        "go nodes 0\nstop\n"
        "go movetime 0\nstop\n"
        "go wtime 0 btime 0 winc 0 binc 0 movestogo 1\nstop\n"
        "go infinite\nstop\n"
        "go depth bad nodes -1 movetime -1 wtime bad btime -1 winc nope binc -4 movestogo 0\nstop\n"
        "go\nstop\n"
        "quit\n");
    const std::vector<std::string> bestmoves =
        lines_starting_with(output_lines(result.output), "bestmove ");
    const Position en_passant("rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 2");

    require(result.exit_code == 0, "valid and malformed go tokens must not crash the controller");
    require(bestmoves.size() == 7, "every stopped go variant must emit exactly one bestmove");
    for (const std::string& bestmove : bestmoves) {
        require(is_legal_move(en_passant, first_bestmove_move(bestmove)),
                "every supported-limit search must retain a legal root move");
        // bestmove may carry the optional ponder reply; when present it must be
        // a coordinate move, never a stray token.
        std::istringstream line(bestmove);
        std::string keyword;
        std::string move;
        std::string ponder_keyword;
        std::string ponder_move;
        require(line >> keyword >> move && keyword == "bestmove",
                "every supported-limit search must emit a well-formed bestmove line");
        if (line >> ponder_keyword) {
            require(ponder_keyword == "ponder" && line >> ponder_move,
                    "the optional bestmove reply must use the ponder keyword");
        }
    }
}

void test_go_limit_parser_maps_each_supported_limit_exactly() {
    using namespace std::chrono_literals;

    const koi::SearchLimits limits = koi::uci::parse_go_limits(
        "depth 7 nodes 18446744073709551615 movetime 0 "
        "wtime 600000 btime 123456 winc 3500 binc 17 movestogo 40");

    require(limits.depth == 7, "depth must map to SearchLimits::depth");
    require(limits.nodes == std::numeric_limits<std::uint64_t>::max(),
            "nodes must preserve the full uint64 range");
    require(limits.movetime == 0ms, "movetime must map to milliseconds exactly");
    require(limits.white_clock.has_value() && limits.white_clock->remaining == 600000ms &&
                limits.white_clock->increment == 3500ms,
            "wtime and winc must map to the white clock exactly");
    require(limits.black_clock.has_value() && limits.black_clock->remaining == 123456ms &&
                limits.black_clock->increment == 17ms,
            "btime and binc must map to the black clock exactly");
    require(limits.moves_to_go == 40U, "movestogo must map to SearchLimits::moves_to_go");
    require(!limits.infinite, "ordinary limits must not enable infinite search");
}

void test_go_mate_depth_combines_with_explicit_depth() {
    const koi::SearchLimits mate_is_tighter =
        koi::uci::parse_go_limits("mate 2 depth 5");
    require(mate_is_tighter.mate == 2 && mate_is_tighter.depth == 3,
            "mate 2 must cap a deeper explicit depth at three plies");

    const koi::SearchLimits depth_is_tighter =
        koi::uci::parse_go_limits("depth 1 mate 2");
    require(depth_is_tighter.mate == 2 && depth_is_tighter.depth == 1,
            "a shallower explicit depth must remain the effective limit");
}

void test_go_limit_parser_uses_a_scaled_bare_go_fallback_and_independent_clocks() {
    using namespace std::chrono_literals;

    const koi::SearchLimits bare = koi::uci::parse_go_limits("");
    require(bare.movetime == 250ms, "bare go must use the approved 250 ms movetime fallback");
    require(!bare.depth.has_value(), "bare go must not invent a depth limit");

    const koi::TimeManager normal(bare, koi::Color::white);
    require(normal.time_budget().has_value() && *normal.time_budget() <= 250ms,
            "the bare-go fallback must remain a bounded time budget");

    const koi::SearchLimits white_only = koi::uci::parse_go_limits("wtime 1000 winc 25");
    require(white_only.white_clock.has_value() && white_only.white_clock->remaining == 1000ms &&
                white_only.white_clock->increment == 25ms && !white_only.black_clock.has_value(),
            "white clock fields must be accepted without a black clock");
    require(koi::TimeManager(white_only, koi::Color::white).time_budget().has_value() &&
                !koi::TimeManager(white_only, koi::Color::black).time_budget().has_value(),
            "a one-sided clock must budget only for the side whose clock was supplied");

    const koi::SearchLimits black_only = koi::uci::parse_go_limits("btime 1000 binc 25");
    require(black_only.black_clock.has_value() && black_only.black_clock->remaining == 1000ms &&
                black_only.black_clock->increment == 25ms && !black_only.white_clock.has_value(),
            "black clock fields must be accepted without a white clock");
    require(koi::TimeManager(black_only, koi::Color::black).time_budget().has_value() &&
                !koi::TimeManager(black_only, koi::Color::white).time_budget().has_value(),
            "the black one-sided clock must budget only for Black");
}

void test_go_limit_parser_supports_lucas_root_options_and_value_defaults() {
    const auto limits = koi::uci::parse_go_limits(
        "ponder searchmoves e2e4 g1f3 depth 5");
    require(limits.ponder, "ponder must be parsed");
    require(limits.search_moves_specified && limits.search_moves.size() == 2,
            "searchmoves must preserve both coordinate moves");
    require(limits.search_moves[0].uci() == "e2e4" && limits.search_moves[1].uci() == "g1f3",
            "searchmoves must parse coordinate moves through Move::parse_uci");
    require(limits.depth == 5, "searchmoves must not consume a following depth field");

    const auto single_move = koi::uci::parse_go_limits("searchmoves a2a3");
    require(single_move.search_moves_specified && single_move.search_moves.size() == 1,
            "searchmoves must keep its restriction flag with one coordinate move");

    const auto no_valid_moves = koi::uci::parse_go_limits("searchmoves depth 5");
    require(no_valid_moves.search_moves_specified && no_valid_moves.search_moves.empty(),
            "searchmoves without a syntactically valid move must keep an empty restriction");
    require(no_valid_moves.depth == 5,
            "searchmoves without a move must leave the following depth field available");

    const auto absent = koi::uci::parse_go_limits("depth 5");
    require(!absent.search_moves_specified && absent.search_moves.empty(),
            "absent searchmoves must leave the restriction clear");

    const koi::SearchInfo info;
    require(info.multipv == 1, "default SearchInfo must use multipv 1");

    const koi::SearchOptions options;
    require(options.multi_pv == 1 && !options.analyse_mode,
            "default SearchOptions must use one principal variation and normal mode");
}

void test_go_limit_parser_uses_fallback_for_missing_malformed_and_overflow_values() {
    const std::vector<std::string_view> commands{
        "",
        "depth nodes movetime wtime btime winc binc movestogo",
        "depth 0 nodes nope movetime -1 wtime bad btime -1 winc nope binc -4 movestogo 0",
        "depth 2147483648 nodes 18446744073709551616 movetime 9223372036854775808 "
        "wtime 9223372036854775808 btime 9223372036854775808 "
        "winc 9223372036854775808 binc 9223372036854775808 movestogo 4294967296",
    };

    for (const std::string_view command : commands) {
        const koi::SearchLimits limits = koi::uci::parse_go_limits(command);

        require(limits.movetime == std::chrono::milliseconds{250},
                "an unusable go command must fall back to the 250 ms movetime");
        require(!limits.nodes.has_value(),
                "invalid node values must not become explicit limits");
        require(!limits.white_clock.has_value() && !limits.black_clock.has_value(),
                "invalid clock values must not create clock limits");
        require(!limits.moves_to_go.has_value() && !limits.infinite,
                "invalid movestogo and absent infinite must remain unset");
    }
}

void test_ponder_option_emits_a_legal_second_pv_move() {
    GatedInputBuffer input(
        "setoption name Ponder value true\n"
        "setoption name OwnBook value false\n"
        "position startpos\n"
        "go depth 2\n",
        "stop\n"
        "quit\n");
    std::istream input_stream(&input);
    ReleaseOnDepthBuffer output_buffer(input, 2);
    std::ostream output(&output_buffer);
    std::ostringstream diagnostics;
    int exit_code = -1;
    std::thread controller_thread([&] {
        auto controller_holder = koi::test::make_uci_controller(input_stream, output, diagnostics);
        UciController& controller = *controller_holder;
        exit_code = controller.run();
    });
    const bool marker_seen = input.wait_for_marker(std::chrono::seconds(5));
    if (!marker_seen) {
        input.release();
    }
    controller_thread.join();
    const std::vector<std::string> bestmoves =
        lines_starting_with(output_lines(output_buffer.str()), "bestmove ");

    require(marker_seen, "Ponder=true must receive a completed two-move PV");
    require(exit_code == 0 && diagnostics.str().empty(), "Ponder=true transcript must shut down normally");
    require(bestmoves.size() == 1, "a completed Ponder-enabled search must emit one result");
    std::istringstream line(bestmoves.front());
    std::string name;
    std::string best;
    std::string ponder_name;
    std::string ponder;
    require(line >> name >> best >> ponder_name >> ponder && name == "bestmove" &&
                ponder_name == "ponder",
            "Ponder=true must append the completed PV reply to bestmove");

    const Position root;
    require(is_legal_move(root, best), "the Ponder-enabled bestmove must be legal at the root");
    const auto parsed_best = koi::Move::parse_uci(best);
    const auto parsed_ponder = koi::Move::parse_uci(ponder);
    require(parsed_best.has_value(), "the Ponder-enabled bestmove must parse");
    require(parsed_ponder.has_value(), "the emitted ponder move must parse");
    koi::GameState after_best = koi::GameState::startpos();
    require(after_best.make_move(*parsed_best) && after_best.is_legal(*parsed_ponder),
            "the emitted ponder move must be legal after the emitted bestmove");
}

void test_invalid_position_commands_preserve_the_previous_position() {
    const ControllerResult result = run_controller(
        "position fen 7k/6Q1/5K2/8/8/8/8/8 b - - 0 1\n"
        "position startpos moves e2e4 not-a-move\n"
        "position fen malformed\n"
        "go infinite\n"
        "stop\n"
        "quit\n");
    const std::vector<std::string> lines = output_lines(result.output);
    const std::vector<std::string> errors = lines_starting_with(lines, "info string ");
    const std::vector<std::string> bestmoves = lines_starting_with(lines, "bestmove ");

    require(errors.size() == 2, "each rejected position command must report one UCI error");
    require(bestmoves.size() == 1 && bestmoves[0] == "bestmove 0000",
            "failed position commands must leave checkmate unchanged");
}

void test_terminal_position_returns_0000() {
    const ControllerResult result = run_controller(
        "position fen 7k/6Q1/5K2/8/8/8/8/8 b - - 0 1\n"
        "go infinite\n"
        "stop\n"
        "quit\n");
    const std::vector<std::string> bestmoves =
        lines_starting_with(output_lines(result.output), "bestmove ");

    require(bestmoves.size() == 1 && bestmoves[0] == "bestmove 0000",
            "a terminal position must return exactly one bestmove 0000");
}

void test_isready_remains_responsive_during_infinite_search() {
    const ControllerResult result = run_controller(
        "position startpos\n"
        "go infinite\n"
        "isready\n"
        "stop\n"
        "quit\n");
    const std::vector<std::string> lines = output_lines(result.output);
    const std::vector<std::string> bestmoves = lines_starting_with(lines, "bestmove ");
    const std::size_t ready = line_index(lines, "readyok");
    const std::size_t bestmove = bestmoves.empty() ? std::numeric_limits<std::size_t>::max()
                                                   : line_index(lines, bestmoves[0]);

    require(ready < bestmove, "isready must respond before stop completes an infinite search");
    require(bestmoves.size() == 1, "stop must emit exactly one final bestmove");
}

void test_position_replacement_suppresses_the_stale_generation() {
    const ControllerResult result = run_controller(
        "position startpos\n"
        "go infinite\n"
        "position fen 7k/6Q1/5K2/8/8/8/8/8 b - - 0 1\n"
        "go infinite\n"
        "stop\n"
        "stop\n"
        "quit\n");
    const std::vector<std::string> bestmoves =
        lines_starting_with(output_lines(result.output), "bestmove ");

    require(bestmoves.size() == 1 && bestmoves[0] == "bestmove 0000",
            "position replacement must suppress the prior generation and duplicate stops");
}

void test_ucinewgame_and_hash_changes_suppress_active_generations() {
    const ControllerResult result = run_controller(
        "position fen 7k/6Q1/5K2/8/8/8/8/8 b - - 0 1\n"
        "go infinite\n"
        "ucinewgame\n"
        "go infinite\n"
        "setoption name Hash value 32\n"
        "go infinite\n"
        "setoption name Clear Hash\n"
        "go infinite\n"
        "stop\n"
        "quit\n");
    const std::vector<std::string> bestmoves =
        lines_starting_with(output_lines(result.output), "bestmove ");
    const Position initial;

    require(bestmoves.size() == 1,
            "ucinewgame, Hash, and Clear Hash must suppress each replaced generation");
    require(is_legal_move(initial, first_bestmove_move(bestmoves[0])),
            "the surviving post-option search must use the reset start position");
}

void test_ucinewgame_clears_the_transposition_table_and_records_it() {
    koi::test::TempDirectory files;
    const ControllerResult result = run_controller_in_directory(
        "setoption name Debug value true\n"
        "setoption name DebugFile value ucinewgame-debug.log\n"
        "position startpos\n"
        "go depth 1\n"
        "ucinewgame\n"
        "quit\n", files.path());
    require(result.exit_code == 0 && result.diagnostics.empty(),
            "ucinewgame with hidden diagnostics must leave stdio clean");
    std::ifstream log(files.path() / "ucinewgame-debug.log", std::ios::binary);
    const std::string contents((std::istreambuf_iterator<char>(log)), {});
    require(contents.find("\"event\":\"ucinewgame\"") != std::string::npos &&
                contents.find("\"hash_cleared\":true") != std::string::npos,
            "ucinewgame must clear the transposition table and record the event");
}

void test_debug_command_toggles_hidden_diagnostics() {
    koi::test::TempDirectory files;
    const ControllerResult result = run_controller_in_directory(
        "setoption name DebugFile value debug-command.log\n"
        "debug on\n"
        "position startpos\n"
        "debug off\n"
        "isready\n"
        "quit\n", files.path());
    require(result.exit_code == 0 && result.diagnostics.empty(),
            "the standard debug command must not disturb UCI stdio");
    std::ifstream log(files.path() / "debug-command.log", std::ios::binary);
    const std::string contents((std::istreambuf_iterator<char>(log)), {});
    require(contents.find("command position startpos") != std::string::npos,
            "debug on must enable the hidden diagnostics log");
    require(contents.find("command isready") == std::string::npos,
            "debug off must disable the hidden diagnostics log");
    require(!std::filesystem::exists(files.path() / "koi-debug.log"),
            "the debug command must honor the configured DebugFile path");
}

void test_network_overhead_is_learned_from_clock_discrepancy() {
    koi::test::TempDirectory files;
    const ControllerResult result = run_controller_in_directory(
        "setoption name DebugFile value network-overhead.log\n"
        "debug on\n"
        "position startpos\n"
        "go wtime 1000 btime 1000 winc 0 binc 0\n"
        "wait\n"
        "go wtime 200 btime 200 winc 0 binc 0\n"
        "wait\n"
        "options\n"
        "ucinewgame\n"
        "options\n"
        "quit\n",
        files.path());
    require(result.exit_code == 0 && result.diagnostics.empty(),
            "a clock discrepancy must not disturb UCI stdio");
    std::ifstream log(files.path() / "network-overhead.log", std::ios::binary);
    const std::string contents((std::istreambuf_iterator<char>(log)), {});
    require(contents.find("network overhead estimate") != std::string::npos,
            "a clock that drops faster than Koi's search time must update the learned overhead");
    require(result.output.find("observed: 0 ms") != std::string::npos,
            "ucinewgame must reset the learned observed overhead");
    // Simulate a 200 ms opponent pause between bestmove and next go:
    // the second search must measure only the engine's own search duration, not
    // the opponent pause, so a 150 ms clock discrepancy still triggers overhead learning.
    koi::test::TempDirectory spaced_files;
    StagedGatedInputBuffer spaced_buffer({
        "setoption name DebugFile value network-spaced.log\n"
        "debug on\n"
        "position startpos\n"
        "go wtime 10000 btime 10000 winc 0 binc 0 depth 1\n"
        "wait\n",
        "position startpos moves e2e4 e7e5\n"
        "go wtime 9850 btime 10000 winc 0 binc 0 depth 1\n"
        "wait\n"
        "options\n"
        "quit\n",
    });
    std::mutex bestmove_mutex;
    std::condition_variable bestmove_cv;
    bool first_bestmove_seen = false;
    class FirstBestmoveNotifyBuf final : public std::stringbuf {
    public:
        FirstBestmoveNotifyBuf(std::mutex& m, std::condition_variable& cv, bool& seen)
            : mutex_(m), cv_(cv), seen_(seen) {}

        int sync() override {
            if (str().find("bestmove ") != std::string::npos) {
                {
                    std::lock_guard lock(mutex_);
                    seen_ = true;
                }
                cv_.notify_all();
            }
            return std::stringbuf::sync();
        }

    private:
        std::mutex& mutex_;
        std::condition_variable& cv_;
        bool& seen_;
    };
    FirstBestmoveNotifyBuf spaced_out_buf(bestmove_mutex, bestmove_cv, first_bestmove_seen);
    std::istream spaced_in(&spaced_buffer);
    std::ostream spaced_out(&spaced_out_buf);
    std::ostringstream spaced_diag;
    std::jthread spaced_releaser([&] {
        std::unique_lock lock(bestmove_mutex);
        bestmove_cv.wait_for(lock, scale_test_wait_timeout(std::chrono::milliseconds{2'000}),
                             [&] { return first_bestmove_seen; });
        lock.unlock();
        std::this_thread::sleep_for(std::chrono::milliseconds{200});
        spaced_buffer.release_stage();
    });
    UciController spaced_controller(
        spaced_in, spaced_out, spaced_diag,
        koi::SearchService{std::make_shared<koi::test::MaterialEvaluator>(), {}, 1},
        spaced_files.path());
    const int spaced_exit = spaced_controller.run();
    spaced_releaser.join();
    require(spaced_exit == 0 && spaced_diag.str().empty(),
            "spaced clock searches must stay protocol-clean");
    std::ifstream spaced_log(spaced_files.path() / "network-spaced.log", std::ios::binary);
    const std::string spaced_contents((std::istreambuf_iterator<char>(spaced_log)), {});
    require(spaced_contents.find("network overhead estimate") != std::string::npos,
            "opponent wait time between moves must not suppress network overhead learning");

    // An intervening `go ponder` + `stop` between two clock moves must keep the
    // clock baseline intact so the next real clock search still learns overhead.
    koi::test::TempDirectory ponder_files;
    const ControllerResult ponder_result = run_controller_in_directory(
        "setoption name DebugFile value network-ponder.log\n"
        "debug on\n"
        "position startpos\n"
        "go wtime 1000 btime 1000 winc 0 binc 0\n"
        "wait\n"
        "position startpos moves e2e4 e7e5\n"
        "go ponder wtime 1000 btime 1000 winc 0 binc 0\n"
        "stop\n"
        "wait\n"
        "position startpos moves e2e4 e7e5\n"
        "go wtime 200 btime 200 winc 0 binc 0\n"
        "wait\n"
        "quit\n",
        ponder_files.path());
    require(ponder_result.exit_code == 0 && ponder_result.diagnostics.empty(),
            "interleaved ponder between clock searches must stay protocol-clean");
    std::ifstream ponder_log(ponder_files.path() / "network-ponder.log", std::ios::binary);
    const std::string ponder_contents((std::istreambuf_iterator<char>(ponder_log)), {});
    require(ponder_contents.find("network overhead estimate") != std::string::npos,
            "interleaved go ponder must preserve clock baseline for network overhead learning");

    // Switching sides or jumping to an unrelated FEN without `ucinewgame` must
    // not compare unrelated clocks and inject a bogus network latency spike.
    koi::test::TempDirectory jump_files;
    const ControllerResult jump_result = run_controller_in_directory(
        "setoption name DebugFile value network-jump.log\n"
        "debug on\n"
        "position startpos\n"
        "go wtime 10000 btime 10000 winc 0 binc 0 depth 1\n"
        "wait\n"
        "position startpos moves e2e4\n"
        "go wtime 10000 btime 1000 winc 0 binc 0 depth 1\n"
        "wait\n"
        "position fen 4k3/8/8/8/8/8/4P3/4K3 w - - 0 10\n"
        "go wtime 500 btime 500 winc 0 binc 0 depth 1\n"
        "wait\n"
        "options\n"
        "quit\n",
        jump_files.path());
    require(jump_result.exit_code == 0 && jump_result.diagnostics.empty(),
            "side switch and non-sequential FEN jumps must stay protocol-clean");
    std::ifstream jump_log(jump_files.path() / "network-jump.log", std::ios::binary);
    const std::string jump_contents((std::istreambuf_iterator<char>(jump_log)), {});
    require(jump_contents.find("network overhead estimate") == std::string::npos &&
                jump_result.output.find("observed: 0 ms") != std::string::npos,
            "switching sides or jumping FENs without ucinewgame must not learn false overhead");

    // 1. A ponderhit conversion carries speculative pre-RTT ponder clocks and
    //    must preserve (never decay) the already learned observed GUI overhead.
    {
        koi::test::TempDirectory ph_files;
        const ControllerResult ph_result = run_controller_in_directory(
            "position startpos\n"
            "go wtime 10000 btime 10000 winc 0 binc 0 depth 1\n"
            "wait\n"
            "position startpos moves e2e4 e7e5\n"
            "go wtime 9600 btime 10000 winc 0 binc 0 depth 1\n"
            "wait\n"
            "options\n"
            "position startpos moves e2e4 e7e5 g1f3 b8c6\n"
            "go ponder wtime 9600 btime 10000 winc 0 binc 0 depth 1\n"
            "ponderhit\n"
            "wait\n"
            "options\n"
            "quit\n",
            ph_files.path());
        require(ph_result.exit_code == 0 && ph_result.diagnostics.empty(),
                "ponderhit overhead preservation transcript must stay protocol-clean");
        const auto extract_observed_values = [](const std::string& out) {
            std::vector<std::uint64_t> values;
            std::size_t pos = 0;
            const std::string needle = "observed: ";
            while ((pos = out.find(needle, pos)) != std::string::npos) {
                pos += needle.size();
                std::size_t end = pos;
                while (end < out.size() && out[end] >= '0' && out[end] <= '9') {
                    ++end;
                }
                if (end > pos) {
                    values.push_back(std::stoull(out.substr(pos, end - pos)));
                }
                pos = end;
            }
            return values;
        };
        const std::vector<std::uint64_t> observed = extract_observed_values(ph_result.output);
        require(observed.size() == 2 && observed[0] >= 250 && observed[1] == observed[0],
                "ponderhit must preserve learned observed overhead instead of decaying it");
    }

    // 2. Opening-book moves whose GUI clock drops faster than 0 ms elapsed must
    //    learn WAN RTT immediately so the first real search out of book is protected.
    {
        koi::test::TempDirectory book_files;
        const std::filesystem::path book = book_files.path() / "rtt-book.bin";
        const koi::GameState s0 = koi::GameState::startpos();
        koi::GameState s2 = s0;
        require(s2.make_move(*koi::Move::parse_uci("e2e4")) &&
                    s2.make_move(*koi::Move::parse_uci("e7e5")),
                "book RTT fixture moves must be legal");
        write_book(book, {
            {s0.polyglot_key(), polyglot_move("e2", "e4"), 100, 0},
            {s2.polyglot_key(), polyglot_move("g1", "f3"), 100, 0},
        });
        const ControllerResult book_result = run_controller_in_directory(
            "setoption name OwnBook value true\n"
            "setoption name BookFile value " + koi::detail::path_to_utf8(book) + "\n"
            "setoption name BookSafety value false\n"
            "position startpos\n"
            "go wtime 60000 btime 60000 winc 0 binc 0\n"
            "position startpos moves e2e4 e7e5\n"
            "go wtime 59650 btime 60000 winc 0 binc 0\n"
            "options\n"
            "quit\n",
            book_files.path());
        require(book_result.exit_code == 0 && book_result.diagnostics.empty(),
                "book-move RTT learning transcript must stay protocol-clean");
        require(book_result.output.find("observed: 0 ms") == std::string::npos &&
                    book_result.output.find("observed: ") != std::string::npos,
                "consecutive opening-book moves with WAN clock drop must learn observed overhead");
    }
}
void test_evalfile_autodiscovery_marker_is_informational() {
    const ControllerResult marked = run_controller_with_autodiscovery("uci\nquit\n", true);
    require(marked.exit_code == 0 && marked.diagnostics.empty(),
            "the autodiscovery handshake must stay clean");
    require(lines_starting_with(output_lines(marked.output),
                                "option name EvalFile type string default <autodiscovery>")
                    .size() == 1,
            "a boot-time auto-discovered network must advertise the <autodiscovery> default");

    const ControllerResult plain = run_controller_with_autodiscovery("uci\nquit\n", false);
    require(plain.exit_code == 0 && plain.diagnostics.empty(), "the plain handshake must stay clean");
    require(plain.output.find("<autodiscovery>") == std::string::npos,
            "a non-autodiscovered boot must keep the empty EvalFile default");

    const ControllerResult echoed = run_controller_with_autodiscovery(
        "uci\n"
        "setoption name EvalFile value <autodiscovery>\n"
        "position startpos\n"
        "go depth 1\n"
        "stop\n"
        "quit\n",
        true);
    const std::vector<std::string> lines = output_lines(echoed.output);
    require(echoed.exit_code == 0 && echoed.diagnostics.empty(),
            "echoing the informational marker must stay protocol-clean");
    require(echoed.output.find("EvalFile rejected") == std::string::npos,
            "the informational marker must never be resolved as a path");
    const std::vector<std::string> bestmoves = lines_starting_with(lines, "bestmove ");
    require(bestmoves.size() == 1 && is_legal_move(Position{}, bestmoves.front().substr(9)),
            "search must still return exactly one legal bestmove after echoing the marker");
}
void test_handshake_option_table_is_unique_and_well_formed() {
    const ControllerResult handshake = run_controller("uci\nisready\nquit\n");
    require(handshake.exit_code == 0 && handshake.diagnostics.empty(),
            "a handshake-only transcript must stay clean");
    const std::vector<std::string> options =
        lines_starting_with(output_lines(handshake.output), "option name ");
    require(options.size() == 26, "the handshake must advertise exactly 26 options");

    const std::string prefix = "option name ";
    std::vector<std::string> names;
    std::vector<std::pair<std::string, std::string>> advertised_defaults;
    std::string defaults_transcript;
    for (const std::string& line : options) {
        const std::size_t type_at = line.find(" type ", prefix.size());
        require(type_at != std::string::npos, "every advertised option must declare a type");
        const std::string name = line.substr(prefix.size(), type_at - prefix.size());
        const std::string rest = line.substr(type_at + std::string(" type ").size());
        require(!name.empty(), "advertised option names must not be empty");
        require(std::find(names.begin(), names.end(), name) == names.end(),
                "advertised option names must be unique: " + name);
        names.push_back(name);

        require(rest == "button" || rest.starts_with("spin ") || rest.starts_with("check ") ||
                    rest.starts_with("string ") || rest.starts_with("combo "),
                "advertised option types must be well formed: " + line);
        if (rest == "button") {
            continue;
        }
        const std::string default_marker = " default ";
        const std::size_t default_at = rest.find(default_marker);
        require(default_at != std::string::npos, "value options must declare a default: " + line);
        std::string default_value = rest.substr(default_at + default_marker.size());
        if (rest.starts_with("spin ")) {
            const std::size_t min_at = default_value.find(" min ");
            require(min_at != std::string::npos, "spin options must declare a minimum: " + line);
            const std::string bounds = default_value.substr(min_at);
            require(bounds.find(" max ") != std::string::npos,
                    "spin options must declare a maximum: " + line);
            default_value = default_value.substr(0, min_at);
        } else if (rest.starts_with("combo ")) {
            require(default_value.find(" var ") != std::string::npos,
                    "combo options must declare their variables: " + line);
            default_value = default_value.substr(0, default_value.find(" var "));
        }
        advertised_defaults.emplace_back(name, default_value);
        defaults_transcript += "setoption name " + name + " value " + default_value + "\n";
    }

    // Keep advertised handshake defaults aligned with SearchOptions defaults.
    const auto find_default = [&](const std::string_view option_name) -> std::string {
        for (const auto& [opt_name, opt_val] : advertised_defaults) {
            if (opt_name == option_name) {
                return opt_val;
            }
        }
        return {};
    };
    const koi::SearchOptions search_defaults{};
    const auto bool_str = [](const bool flag) -> std::string { return flag ? "true" : "false"; };
    require(find_default("Threads") == std::to_string(search_defaults.threads) &&
                find_default("MultiPV") == std::to_string(search_defaults.multi_pv) &&
                find_default("UCI_AnalyseMode") == bool_str(search_defaults.analyse_mode) &&
                find_default("UCI_ShowWDL") == bool_str(search_defaults.show_wdl) &&
                find_default("Move Overhead") == std::to_string(search_defaults.move_overhead_ms) &&
                find_default("Dynamic Overhead") == bool_str(search_defaults.dynamic_move_overhead) &&
                find_default("Slow Mover") == std::to_string(search_defaults.slow_mover_percent) &&
                find_default("Contempt") == std::to_string(search_defaults.contempt_cp) &&
                find_default("RandomSeed") == std::to_string(search_defaults.random_seed) &&
                find_default("SyzygyInteriorDepth") ==
                    std::to_string(search_defaults.syzygy_interior_depth),
            "advertised UCI option defaults must stay aligned with SearchOptions defaults");

    const ControllerResult defaults =
        run_controller(defaults_transcript + "isready\nquit\n");
    require(defaults.exit_code == 0 && defaults.diagnostics.empty(),
            "setting every advertised default must leave stdio clean");
    const std::vector<std::string> lines = output_lines(defaults.output);
    require(lines_starting_with(lines, "readyok").size() == 1,
            "setting every advertised default must still answer isready");
    require(lines_starting_with(lines, "bestmove ").empty(),
            "setting options must never start or complete a search");
}

void test_quit_and_eof_join_without_late_bestmove() {
    const ControllerResult quit = run_controller("position startpos\ngo infinite\nquit\n");
    const ControllerResult eof = run_controller("position startpos\ngo infinite\n");

    require(quit.exit_code == 0 && eof.exit_code == 0,
            "quit and EOF must both shut down an active worker cleanly");
    require(lines_starting_with(output_lines(quit.output), "bestmove ").empty(),
            "quit must suppress the active generation's late bestmove");
    require(lines_starting_with(output_lines(eof.output), "bestmove ").empty(),
            "EOF must suppress output while joining the active worker");
}

void test_oversized_protocol_line_is_rejected_and_session_survives() {
    // A command line exactly at the limit is still parsed normally.
    std::string at_limit = "uci";
    at_limit.resize(koi::uci::kMaximumProtocolLineBytes, ' ');
    const ControllerResult accepted = run_controller(at_limit + "\nquit\n");
    require(accepted.exit_code == 0, "a command line at the size limit must be accepted");
    require(lines_starting_with(output_lines(accepted.output), "uciok").size() == 1,
            "a line at the size limit must still parse its command");
    require(accepted.diagnostics.empty(), "an at-limit line must not write stderr");

    // One byte over the limit is consumed and rejected without breaking the
    // session; the diagnostic is a protocol-valid info string.
    std::string oversized(koi::uci::kMaximumProtocolLineBytes + 1, 'x');
    const ControllerResult rejected = run_controller(oversized + "\nisready\nquit\n");
    require(rejected.exit_code == 0, "an oversized line must not terminate the session");
    require(lines_starting_with(output_lines(rejected.output),
                                "info string command rejected: line exceeds").size() == 1,
            "an oversized line must produce exactly one protocol-valid diagnostic");
    require(lines_starting_with(output_lines(rejected.output), "readyok").size() == 1,
            "the session must keep serving after an oversized line");
    require(rejected.diagnostics.empty(), "an oversized line must not write stderr");
}

void test_unknown_stop_and_blank_commands_are_quiet_and_quit() {
    const ControllerResult result = run_controller("\nunknown harmless command\nstop\nquit\n");

    require(result.exit_code == 0, "unknown and idle stop commands must not prevent quit");
    require(result.output.empty(), "blank, unknown, and idle stop commands must be quiet");
}

void test_protocol_output_contains_only_valid_uci_responses() {
    const ControllerResult result = run_controller(
        "uci\n"
        "isready\n"
        "setoption name RandomSeed value 1\n"
        "position startpos\n"
        "go depth 2\n"
        "stop\n"
        "quit\n");

    for (const std::string& line : output_lines(result.output)) {
        const bool valid = line.starts_with("id ") || line.starts_with("option ") ||
            line == "uciok" || line == "readyok" || line.starts_with("bestmove ") ||
            line.starts_with("info string ") || is_valid_search_info(line);
        require(valid, "stdout must contain only valid UCI protocol responses");
    }
    require(result.diagnostics.empty(), "a valid transcript must leave stderr clean");
}

void test_selective_root_score_is_published_unmarked() {
    GatedInputBuffer input(
        "setoption name UCI_ShowWDL value true\n"
        "position fen r1bqk2r/p4ppp/2p2n2/2bpP3/8/2N5/PPP1P1PP/R1BQKB1R b KQkq - 0 8\n"
        "go depth 1\n",
        "stop\nquit\n");
    std::istream input_stream(&input);
    ReleaseOnDepthBuffer output_buffer(input, 1);
    std::ostream output(&output_buffer);
    std::ostringstream diagnostics;
    int exit_code = -1;
    std::thread controller_thread([&] {
        auto controller_holder = koi::test::make_uci_controller(input_stream, output, diagnostics);
        UciController& controller = *controller_holder;
        exit_code = controller.run();
    });
    const bool depth_seen = input.wait_for_marker(std::chrono::seconds(5));
    if (!depth_seen) {
        input.release();
    }
    controller_thread.join();

    const auto infos = lines_starting_with(output_lines(output_buffer.str()), "info depth 1 ");
    require(depth_seen && exit_code == 0 && diagnostics.str().empty() && !infos.empty(),
            "the selective root fixture must produce a completed UCI depth-one line");
    // GUIs need a score on analysis lines; UCI cannot express "estimate", so
    // the value is published unmarked and never as a bound.
    require(infos.back().find(" score cp ") != std::string::npos ||
                infos.back().find(" score mate ") != std::string::npos,
            "an unproven selective root estimate must still publish its UCI score");
    require(infos.back().find(" wdl ") == std::string::npos &&
                infos.back().find(" lowerbound") == std::string::npos &&
                infos.back().find(" upperbound") == std::string::npos,
            "an unproven selective root estimate must not publish WDL or a bound marker");
}

void test_protocol_responses_flush_promptly() {
    std::istringstream input(
        "uci\n"
        "isready\n"
        "position startpos moves not-a-move\n"
        "go infinite\n"
        "stop\n"
        "quit\n");
    FlushTrackingBuffer output_buffer;
    std::ostream output(&output_buffer);
    std::ostringstream diagnostics;
    auto controller_holder = koi::test::make_uci_controller(input, output, diagnostics);
    UciController& controller = *controller_holder;

    require(controller.run() == 0, "flush test transcript must shut down normally");
    require(output_buffer.sync_count() >= 4,
            "handshake, readyok, position error, and bestmove must each flush promptly");
}

// Reads the largest integer that follows a token such as "nodes" or "depth"
// on every info line, so a test can bound what the search actually reported.
std::uint64_t max_reported_value(std::string_view output, std::string_view key) {
    std::uint64_t maximum = 0;
    for (const std::string& line : output_lines(output)) {
        if (!line.starts_with("info depth ")) {
            continue;
        }
        std::istringstream stream(line);
        for (std::string token; stream >> token;) {
            if (token != key) {
                continue;
            }
            std::uint64_t value = 0;
            if (stream >> value) {
                maximum = std::max(maximum, value);
            }
            break;
        }
    }
    return maximum;
}

void test_go_mate_searches_the_proving_depth() {
    const ControllerResult result = run_controller(
        "position startpos\n"
        "go mate 2\n"
        "stop\n"
        "quit\n");

    const std::vector<std::string> bestmoves =
        lines_starting_with(output_lines(result.output), "bestmove ");
    require(result.exit_code == 0 && result.diagnostics.empty(),
            "go mate must shut down cleanly without diagnostics");
    require(bestmoves.size() == 1, "go mate must publish exactly one result");
    require(max_reported_value(result.output, "depth") <= 3,
            "go mate 2 must search the three-ply depth that proves the mate");

    std::istringstream line(bestmoves.front());
    std::string name;
    std::string best;
    require(line >> name >> best && name == "bestmove", "go mate must answer with a bestmove line");
    require(is_legal_move(Position{}, best), "the go mate bestmove must be legal at the root");
}

void test_legacy_strength_options_do_not_cap_clock_searches() {
    koi::test::TempDirectory files;
    const ControllerResult result = run_controller_in_directory(
        "setoption name Debug value true\n"
        "setoption name DebugFile value legacy-strength.log\n"
        "setoption name UCI_LimitStrength value true\n"
        "setoption name UCI_Elo value 1320\n"
        "position startpos\n"
        "go wtime 10000 btime 10000\n"
        "stop\nquit\n", files.path());

    require(result.exit_code == 0 && result.diagnostics.empty(),
            "unknown legacy strength options must leave the controller clean");
    require(lines_starting_with(output_lines(result.output), "bestmove ").size() == 1,
            "unknown legacy strength options must still complete a clock search");
    std::ifstream log_stream(files.path() / "legacy-strength.log");
    const std::string log((std::istreambuf_iterator<char>(log_stream)),
                          std::istreambuf_iterator<char>());
    require(log.find("\"event\":\"go\"") != std::string::npos &&
                log.find("\"limits\":\"depth=-,nodes=-,movetime_ms=-,wtime_ms=10000,btime_ms=10000,") !=
                    std::string::npos,
            "legacy UCI_Elo settings must not add a node cap to a clock search");
}

void test_reapplying_the_current_option_value_keeps_the_search_alive() {
    GatedInputBuffer input(
        "uci\n"
        "setoption name Hash value 1\n"
        "setoption name RandomSeed value 0\n"
        "isready\n"
        "setoption name Threads value 1\n"
        "position startpos\n"
        "go infinite\n",
        "setoption name Threads value 1\n"
        "setoption name Hash value 0001\n"
        "setoption name RandomSeed value 00\n"
        "setoption name BookFile value book.bin\n"
        "stop\n"
        "quit\n");
    std::istream input_stream(&input);
    ReleaseOnDepthBuffer output_buffer(input, 1);
    std::ostream output(&output_buffer);
    std::ostringstream diagnostics;
    int exit_code = -1;
    std::thread controller_thread([&] {
        auto controller_holder = koi::test::make_uci_controller(input_stream, output, diagnostics);
        UciController& controller = *controller_holder;
        exit_code = controller.run();
    });
    const bool marker_seen = input.wait_for_marker(std::chrono::seconds(5));
    if (!marker_seen) {
        input.release();
    }
    controller_thread.join();

    const std::vector<std::string> bestmoves =
        lines_starting_with(output_lines(output_buffer.str()), "bestmove ");
    require(marker_seen && exit_code == 0 && diagnostics.str().empty(),
            "re-applying the current option value must keep the controller quiet");
    require(bestmoves.size() == 1,
            "re-applying the current Threads, Hash, RandomSeed, or BookFile value must not abort the active search");

    // Switching BookFile while OwnBook is auto-detected must re-announce the newly selected book.
    koi::test::TempDirectory books;
    const koi::GameState start = koi::GameState::startpos();
    write_book(books.path() / "book.bin", {
        {start.polyglot_key(), polyglot_move("e2", "e4"), 100, 0},
    });
    write_book(books.path() / "alt-book.bin", {
        {start.polyglot_key(), polyglot_move("d2", "d4"), 100, 0},
    });
    const ControllerResult book_swap = run_controller_in_directory(
        "position startpos\n"
        "go depth 1\n"
        "setoption name BookFile value alt-book.bin\n"
        "position startpos\n"
        "go depth 1\n"
        "quit\n",
        books.path());
    require(book_swap.exit_code == 0 && book_swap.diagnostics.empty(),
            "swapping BookFile between auto-detected books must stay clean");
    require(book_swap.output.find("book detected:") != std::string::npos &&
                book_swap.output.find("alt-book.bin") != std::string::npos &&
                book_swap.output.find("bestmove e2e4") != std::string::npos &&
                book_swap.output.find("bestmove d2d4") != std::string::npos,
            "changing BookFile must reset auto-detection announcement and serve the new book; got:\n" +
                book_swap.output);
}

void test_bestmove_reports_the_ponder_move_without_the_option() {
    GatedInputBuffer input(
        "setoption name OwnBook value false\n"
        "position startpos\n"
        "go depth 2\n",
        "stop\n"
        "quit\n");
    std::istream input_stream(&input);
    ReleaseOnDepthBuffer output_buffer(input, 2);
    std::ostream output(&output_buffer);
    std::ostringstream diagnostics;
    int exit_code = -1;
    std::thread controller_thread([&] {
        auto controller_holder = koi::test::make_uci_controller(input_stream, output, diagnostics);
        UciController& controller = *controller_holder;
        exit_code = controller.run();
    });
    const bool marker_seen = input.wait_for_marker(std::chrono::seconds(5));
    if (!marker_seen) {
        input.release();
    }
    controller_thread.join();

    const std::vector<std::string> bestmoves =
        lines_starting_with(output_lines(output_buffer.str()), "bestmove ");
    require(marker_seen && exit_code == 0 && diagnostics.str().empty(),
            "the ponder transcript must shut down normally");
    require(bestmoves.size() == 1, "a completed search must emit one result");

    std::istringstream line(bestmoves.front());
    std::string name;
    std::string best;
    std::string ponder_name;
    std::string ponder;
    require(line >> name >> best >> ponder_name >> ponder && name == "bestmove" &&
                ponder_name == "ponder",
            "bestmove must carry the ponder move even without the Ponder option");

    const auto parsed_best = koi::Move::parse_uci(best);
    const auto parsed_ponder = koi::Move::parse_uci(ponder);
    require(parsed_best.has_value() && parsed_ponder.has_value(),
            "the reported bestmove and ponder move must parse");
    koi::GameState after_best = koi::GameState::startpos();
    require(after_best.make_move(*parsed_best) && after_best.is_legal(*parsed_ponder),
            "the reported ponder move must be legal after the bestmove");
}

void test_protocol_option_and_handshake_modes() {
    require(koi::UciController::is_valid_protocol("uci") &&
                koi::UciController::is_valid_protocol("XBOARD") &&
                !koi::UciController::is_valid_protocol("usi") &&
                !koi::UciController::is_valid_protocol("ucci") &&
                !koi::UciController::is_valid_protocol("ucicyclone") &&
                !koi::UciController::is_valid_protocol("shogi"),
            "protocol validator must accept uci/xboard and reject removed or unknown dialects");

    const ControllerResult combo = run_controller(
        "uci\n"
        "setoption name Protocol value nonsense\n"
        "setoption name Protocol value usi\n"
        "setoption name Protocol value ucci\n"
        "setoption name Protocol value ucicyclone\n"
        "setoption name Protocol value xboard\n"
        "uci\n"
        "isready\n"
        "position startpos\n"
        "go depth 1\n"
        "stop\n"
        "quit\n");
    require(combo.exit_code == 0 && combo.diagnostics.empty(),
            "protocol switches must remain clean");
    require(combo.output.find(
                "option name Protocol type combo default uci var uci var xboard") !=
                std::string::npos,
            "UCI handshake must advertise only uci and xboard Protocol presets");
    require(combo.output.find("usiok") == std::string::npos &&
                combo.output.find("ucciok") == std::string::npos,
            "removed USI/UCCI handshakes must not be emitted");
    require(combo.output.find("bestmove ") != std::string::npos,
            "UCI mode after protocol option roundtrip must emit a legal bestmove");
}

void test_xboard_cecp_protocol_gameplay_and_controls() {
    const ControllerResult xboard = run_controller(
        "xboard\n"
        "protover 2\n"
        "ping 7\n"
        "variant suicide\n"
        "variant normal\n"
        "new\n"
        "option OwnBook=false\n"
        "post\n"
        "sd 1\n"
        "level 0 1:30 2\n"
        "time 9000\n"
        "otim 9000\n"
        "force\n"
        "usermove e2e4\n"
        "usermove e7e5\n"
        "undo\n"
        "usermove c7c5\n"
        "go\n"
        "ping 8\n"
        "usermove e9e9\n"
        "setboard 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1\n"
        "go\n"
        "uci\n"
        "quit\n");
    require(xboard.exit_code == 0 && xboard.diagnostics.empty(),
            "XBoard session must remain clean and return exit code 0");
    require(xboard.output.find("feature myname=\"Koi ") != std::string::npos &&
                xboard.output.find("usermove=1") != std::string::npos &&
                xboard.output.find("done=1") != std::string::npos,
            "protover 2 must emit CECP v2 feature string");
    require(xboard.output.find("pong 7") != std::string::npos &&
                xboard.output.find("pong 8") != std::string::npos,
            "ping must return matching pong replies");
    require(xboard.output.find("Error (unknown variant): suicide") != std::string::npos,
            "non-normal variants must be rejected cleanly");
    require(xboard.output.find("move ") != std::string::npos,
            "XBoard go must emit a CECP move reply");
    require(xboard.output.find("Illegal move: e9e9") != std::string::npos,
            "invalid XBoard moves must report Illegal move");
    require(xboard.output.find("1-0 {White mates}") != std::string::npos,
            "mated position in XBoard go must emit mate result");
    require(xboard.output.find("uciok") != std::string::npos,
            "switching back from XBoard via uci must emit uciok");

    const ControllerResult xboard_san = run_controller(
        "xboard\n"
        "protover 2\n"
        "new\n"
        "force\n"
        "usermove e4\n"
        "usermove e5\n"
        "usermove Nf3\n"
        "usermove Nc6\n"
        "usermove Bb5\n"
        "usermove a6\n"
        "usermove Ba4\n"
        "usermove Nf6\n"
        "usermove O-O\n"
        "ping 9\n"
        "usermove e5\n"
        "quit\n");
    require(xboard_san.exit_code == 0 && xboard_san.diagnostics.empty(),
            "XBoard SAN usermove sequence must remain clean");
    require(xboard_san.output.find("pong 9") != std::string::npos &&
                xboard_san.output.find("Illegal move: e5") != std::string::npos &&
                xboard_san.output.find("Illegal move: O-O") == std::string::npos &&
                xboard_san.output.find("Illegal move: Nf3") == std::string::npos,
            "XBoard usermove must accept legal FIDE SAN and reject illegal SAN; got:\n" +
                xboard_san.output);
}

class ThrowingTestEvaluator final : public koi::Evaluator {
public:
    [[nodiscard]] bool supports_concurrent_evaluation() const noexcept override { return true; }

    [[nodiscard]] int evaluate(const koi::GameState&, koi::Color) const override {
        throw std::runtime_error("injected evaluation failure");
    }
};

void test_xboard_cecp_numeric_bounds_and_playother() {
    const ControllerResult numeric = run_controller(
        "xboard\n"
        "protover 2\n"
        "option OwnBook=false\n"
        "st nan\n"
        "st -nan\n"
        "st inf\n"
        "st -inf\n"
        "st 0\n"
        "level 40 5 nan\n"
        "level 40 5 inf\n"
        "level 4294967297 5 0\n"
        "time 9223372036854775807\n"
        "otim -9223372036854775808\n"
        "sd 1\n"
        "go\n"
        "ping 11\n"
        "quit\n");
    const std::vector<std::string> numeric_lines = output_lines(numeric.output);
    const std::vector<std::string> numeric_moves = lines_starting_with(numeric_lines, "move ");
    require(numeric.exit_code == 0 && numeric.diagnostics.empty(),
            "hostile XBoard numeric parameters must stay UB-free and protocol clean");
    require(numeric.output.find("pong 11") != std::string::npos,
            "XBoard session must keep answering ping after out-of-range numeric tokens");
    require(lines_starting_with(numeric_lines, "info string ").empty(),
            "XBoard mode must not leak UCI info string lines");
    require(numeric_moves.size() == 1 && numeric_moves[0].size() > 5 &&
                is_legal_move(Position{}, numeric_moves[0].substr(5)),
            "XBoard go must still emit one legal move after clamped/rejected clocks");

    GatedInputBuffer gated(
        "xboard\n"
        "protover 2\n"
        "option OwnBook=false\n"
        "force\n"
        "usermove e2e4\n"
        "analyze\n",
        "playother\n"
        "ping 42\n"
        "sd 1\n"
        "usermove e7e5\n"
        "ping 43\n"
        "quit\n");
    auto evaluator = std::make_shared<PonderGateEvaluator>(gated);
    std::istream input_stream(&gated);
    std::ostringstream output;
    std::ostringstream diagnostics;
    int exit_code = -1;
    std::thread controller_thread([&] {
        UciController controller(input_stream, output, diagnostics,
                                 koi::SearchService{evaluator, {}, 1});
        exit_code = controller.run();
    });
    require(evaluator->wait_for_started(std::chrono::seconds(5)),
            "XBoard analyze must start before playother arrives");
    evaluator->release();
    controller_thread.join();

    Position after_e4_e5;
    require(after_e4_e5.make_move(*koi::Move::parse_uci("e2e4")) &&
                after_e4_e5.make_move(*koi::Move::parse_uci("e7e5")),
            "e2e4 e7e5 fixture moves must be legal");
    const std::vector<std::string> playother_lines = output_lines(output.str());
    const std::vector<std::string> playother_moves =
        lines_starting_with(playother_lines, "move ");
    require(exit_code == 0 && diagnostics.str().empty(),
            "XBoard playother during active analysis must exit cleanly");
    require(output.str().find("pong 42") != std::string::npos &&
                output.str().find("pong 43") != std::string::npos,
            "playother must stop active analyze so subsequent ping/play proceed");
    require(lines_starting_with(playother_lines, "info string ").empty(),
            "XBoard playother session must not emit UCI info string lines");
    require(playother_moves.size() == 1 && playother_moves[0].size() > 5 &&
                is_legal_move(after_e4_e5, playother_moves[0].substr(5)),
            "after playother clears analyze mode, opponent move must produce one legal CECP move");
}

void test_cross_protocol_switch_stops_active_search() {
    auto verify_switch_suppresses = [](std::string_view prefix, std::string_view suffix,
                                       std::string_view expected_ack) {
        GatedInputBuffer gated{std::string(prefix), std::string(suffix)};
        auto evaluator = std::make_shared<PonderGateEvaluator>(gated);
        std::istream input_stream(&gated);
        std::ostringstream output;
        std::ostringstream diagnostics;
        int exit_code = -1;
        std::thread controller_thread([&] {
            UciController controller(input_stream, output, diagnostics,
                                     koi::SearchService{evaluator, {}, 1});
            exit_code = controller.run();
        });
        require(evaluator->wait_for_started(std::chrono::seconds(5)),
                "source protocol search must begin before switching protocol");
        evaluator->release();
        controller_thread.join();

        const std::vector<std::string> lines = output_lines(output.str());
        require(exit_code == 0 && diagnostics.str().empty(),
                "protocol switch during active search must shut down cleanly");
        require(output.str().find(expected_ack) != std::string::npos,
                "protocol switch must acknowledge the target protocol and stay responsive");
        require(lines_starting_with(lines, "bestmove ").empty() &&
                    lines_starting_with(lines, "move ").empty(),
                "switching protocols mid-search must suppress stale move replies");
    };

    verify_switch_suppresses(
        "uci\nsetoption name OwnBook value false\nposition startpos\ngo infinite\n",
        "xboard\nprotover 2\nping 7\nquit\n", "pong 7");
    verify_switch_suppresses(
        "xboard\nprotover 2\noption OwnBook=false\nanalyze\n",
        "uci\nisready\nquit\n", "uciok");
}

void test_xboard_terminal_and_failure_replies_stay_protocol_clean() {
    auto evaluator = std::make_shared<ThrowingTestEvaluator>();

    {
        std::istringstream input(
            "xboard\n"
            "protover 2\n"
            "option OwnBook=false\n"
            "sd 1\n"
            "go\n"
            "ping 9\n"
            "quit\n");
        std::ostringstream output;
        std::ostringstream diagnostics;
        UciController controller(input, output, diagnostics, koi::SearchService{evaluator, {}, 1});
        require(controller.run() == 0 && diagnostics.str().empty(),
                "XBoard failing search must return cleanly without crashing");
        const std::vector<std::string> lines = output_lines(output.str());
        const std::vector<std::string> moves = lines_starting_with(lines, "move ");
        require(lines_starting_with(lines, "info string ").empty() &&
                    lines_starting_with(lines, "bestmove ").empty(),
                "XBoard mode must suppress UCI info string and bestmove lines on search failure");
        require(moves.size() == 1 && moves[0].size() > 5 &&
                    is_legal_move(Position{}, moves[0].substr(5)),
                "XBoard mode must still emit one legal CECP fallback move when evaluation throws");
        require(output.str().find("pong 9") != std::string::npos,
                "XBoard controller must remain responsive after an evaluation failure");
    }

    const ControllerResult stalemate = run_controller(
        "xboard\n"
        "protover 2\n"
        "setboard 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1\n"
        "go\n"
        "ping 10\n"
        "quit\n");
    const std::vector<std::string> stalemate_lines = output_lines(stalemate.output);
    require(stalemate.exit_code == 0 && stalemate.diagnostics.empty() &&
                stalemate.output.find("1/2-1/2 {Stalemate}") != std::string::npos &&
                stalemate.output.find("pong 10") != std::string::npos &&
                lines_starting_with(stalemate_lines, "info string ").empty() &&
                lines_starting_with(stalemate_lines, "bestmove ").empty(),
            "XBoard stalemate must emit CECP result without UCI tokens");

    {
        std::istringstream input(
            "uci\n"
            "setoption name OwnBook value false\n"
            "position startpos\n"
            "go ponder depth 2\n"
            "ponderhit\n"
            "ponderhit\n"
            "stop\n"
            "quit\n");
        std::ostringstream output;
        std::ostringstream diagnostics;
        UciController controller(input, output, diagnostics, koi::SearchService{evaluator, {}, 1});
        require(controller.run() == 0 && diagnostics.str().empty(),
                "failing ponder search followed by duplicate ponderhit must exit cleanly");
        const std::vector<std::string> lines = output_lines(output.str());
        const std::vector<std::string> bestmoves = lines_starting_with(lines, "bestmove ");
        require(bestmoves.size() == 1 && is_legal_move(Position{}, first_bestmove_move(bestmoves[0])),
                "failing ponder search must answer exactly one legal bestmove");
    }
}

void test_debug_log_stays_nonthrowing() {
    koi::test::TempDirectory temp;
    koi::detail::DebugLog log;
    log.set_requested_path("missing_subdir/koi-debug.log");
    log.set_enabled(true);
    log.configure();
    log.write_event("probe", "\"ok\":true");
    log.set_executable_directory(temp.path());
    log.set_requested_path("clean-debug.log");
    log.configure();
    log.write_event("probe", "\"ok\":true");
    log.write_event("quote\"line\n", "\"n\":2");
    require(std::filesystem::exists(temp.path() / "clean-debug.log"),
            "DebugLog must recover and write once configured with a valid directory");
    {
        std::ifstream log_stream(temp.path() / "clean-debug.log");
        const std::string log_text((std::istreambuf_iterator<char>(log_stream)),
                                   std::istreambuf_iterator<char>());
        require(log_text.find(R"({"event":"probe","ok":true})" "\n") != std::string::npos &&
                    log_text.find(R"({"event":"quote\"line\n","n":2})" "\n") !=
                        std::string::npos,
                "DebugLog must write properly escaped JSON lines; got:\n" + log_text);
    }

    const std::filesystem::path unicode_log =
        temp.path() / std::filesystem::path(std::u8string_view(u8"koi-\u03b1\u03b2.log"));
    {
        std::ofstream seed(unicode_log, std::ios::binary | std::ios::trunc);
        const std::string chunk(1024U * 1024U, 'x');
        for (int i = 0; i < 8; ++i) {
            seed.write(chunk.data(), static_cast<std::streamsize>(chunk.size()));
        }
    }
    log.set_requested_path(unicode_log.filename());
    log.configure();
    log.write_event("unicode_rotate", "\"ok\":true");
    std::filesystem::path unicode_backup = unicode_log;
    unicode_backup += ".1";
    require(std::filesystem::exists(unicode_log) && std::filesystem::exists(unicode_backup),
            "DebugLog must rotate Unicode log filenames cleanly without codepage loss");
}

void test_xboard_suppresses_uci_info_strings_across_all_handlers() {
    koi::test::TempDirectory temp;
    const std::filesystem::path book = temp.path() / "xboard-book.bin";
    const koi::GameState start = koi::GameState::startpos();
    write_book(book, {
        {start.polyglot_key(), polyglot_move("e2", "e4"), 100, 0},
    });
    const std::filesystem::path syzygy_dir = temp.path() / "syzygy";
    std::filesystem::create_directories(syzygy_dir);
    {
        std::ofstream corrupt(syzygy_dir / "KQvK.rtbw", std::ios::binary);
        corrupt << "not-syzygy";
    }

    const std::string oversized(koi::uci::kMaximumProtocolLineBytes + 32, 'x');
    std::istringstream input(
        "xboard\n"
        "protover 2\n"
        "memory 999999999\n"
        "cores 9999\n"
        "option EvalFile=does-not-exist-xboard.nnue\n"
        "option SyzygyPath=" + koi::detail::path_to_utf8(syzygy_dir) + "\n"
        "option SyzygyPath=\n"
        "option BookFile=" + koi::detail::path_to_utf8(book) + "\n"
        "option OwnBook=true\n"
        "setboard 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1\n"
        "new\n"
        "position malformed_in_xboard\n"
        "perft 1\n" +
        oversized + "\n"
        "sd 1\n"
        "go\n"
        "option OwnBook=false\n"
        "new\n"
        "sd 1\n"
        "go\n"
        "ping 42\n"
        "quit\n");
    std::ostringstream output;
    std::ostringstream diagnostics;
    koi::UciController controller(
        input, output, diagnostics,
        koi::SearchService(std::make_shared<koi::test::MaterialEvaluator>(), {}, 16), temp.path());
    const int exit_code = controller.run();

    const std::string raw = output.str();
    const std::vector<std::string> lines = output_lines(raw);
    const std::vector<std::string> info_lines = lines_starting_with(lines, "info ");
    const std::vector<std::string> bestmove_lines = lines_starting_with(lines, "bestmove ");
    const std::vector<std::string> uciok_lines = lines_starting_with(lines, "uciok");
    const std::vector<std::string> move_lines = lines_starting_with(lines, "move ");

    require(exit_code == 0, "XBoard info-suppression session must exit cleanly with 0");
    require(info_lines.empty() && bestmove_lines.empty() && uciok_lines.empty(),
            "XBoard session must never emit UCI info/bestmove/uciok lines; got:\n" + raw);
    require(raw.find("pong 42") != std::string::npos,
            "XBoard ping must remain responsive after oversized/rejected commands");
    require(move_lines.size() == 2 && move_lines[0] == "move e2e4",
            "XBoard book and search moves must still emit clean CECP move replies");
}

void test_interactive_engine_commands_display_eval_compiler_and_bench() {
    std::istringstream input(
        "position startpos moves e2e4\n"
        "d\n"
        "eval\n"
        "flip\n"
        "d\n"
        "position fen 4k3/8/8/8/8/8/4R3/4K3 b - - 0 1\n"
        "flip\n"
        "compiler\n"
        "help\n"
        "bench 2 16 1\n"
        "quit\n");
    std::ostringstream output;
    std::ostringstream diagnostics;
    koi::UciController controller(
        input, output, diagnostics,
        koi::SearchService(std::make_shared<koi::test::MaterialEvaluator>(), {}, 16));
    const int exit_code = controller.run();

    const std::string raw = output.str();
    require(exit_code == 0, "interactive engine commands must exit cleanly with 0");
    require(raw.find("Fen   : rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1") !=
                std::string::npos,
            "d command must print the current position FEN; got:\n" + raw);
    require(raw.find("Key   : ") != std::string::npos &&
                raw.find("Side  : black") != std::string::npos &&
                raw.find("Moves : 20") != std::string::npos,
            "d command must print Zobrist key, side to move, and legal move count");
    require(raw.find("Side to move   :") != std::string::npos &&
                raw.find("White relative :") != std::string::npos &&
                raw.find("WDL (stm)      :") != std::string::npos &&
                raw.find("Game phase     :") != std::string::npos,
            "eval command must print score, WDL triplet, and game phase");
    require(raw.find("flipped side to move (white)") != std::string::npos &&
                raw.find("Fen   : rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1") !=
                    std::string::npos,
            "flip command must switch side to move and update the board; got:\n" + raw);
    require(raw.find("flip rejected: position cannot legally switch sides") != std::string::npos,
            "flip must reject positions that would leave the non-moving king in check");
    require(raw.find("Compiled by    :") != std::string::npos &&
                raw.find("SIMD / ISA     :") != std::string::npos,
            "compiler command must print toolchain and ISA metadata");
    require(raw.find("Koi interactive commands:") != std::string::npos &&
                raw.find("see <move>") != std::string::npos,
            "help command must list interactive commands");
    require(raw.find("Total time (ms) :") != std::string::npos &&
                raw.find("Nodes searched  :") != std::string::npos &&
                raw.find("Nodes/second    :") != std::string::npos,
            "bench command must print OpenBench-compatible node and NPS summary");

    const ControllerResult bad_speed = run_controller(
        "speedtest 0\n"
        "speedtest 1 16 61\n"
        "speedtest 1 16 1 extra\n"
        "quit\n");
    require(bad_speed.exit_code == 0 &&
                bad_speed.output.find("info string speedtest ignored invalid threads") !=
                    std::string::npos &&
                bad_speed.output.find("info string speedtest ignored invalid seconds") !=
                    std::string::npos &&
                bad_speed.output.find("info string speedtest ignored unexpected trailing argument") !=
                    std::string::npos,
            "invalid speedtest arguments must emit clear diagnostics and stay alive");

    const ControllerResult options_result = run_controller(
        "setoption name Hash value 64\n"
        "setoption name Contempt value 25\n"
        "setoption name UCI_ShowWDL value true\n"
        "options\n"
        "quit\n");
    require(options_result.exit_code == 0 &&
                options_result.output.find("Protocol        : uci") != std::string::npos &&
                options_result.output.find("Hash            : 64 MB") != std::string::npos &&
                options_result.output.find("Contempt        : 25 cp") != std::string::npos &&
                options_result.output.find("UCI_ShowWDL     : true") != std::string::npos,
            "options command must print live configured UCI option values");

    GatedInputBuffer perft_input("position startpos\nperft 1\n", "quit\n");
    std::istream perft_in(&perft_input);
    ReleaseOnSubstringBuffer perft_out(perft_input, "Nodes searched: 20");
    std::ostream perft_out_stream(&perft_out);
    std::ostringstream perft_diag;
    int perft_exit = -1;
    std::thread perft_thread([&] {
        auto perft_holder =
            koi::test::make_uci_controller(perft_in, perft_out_stream, perft_diag);
        perft_exit = perft_holder->run();
    });
    const bool saw_perft = perft_input.wait_for_marker(std::chrono::seconds(5));
    perft_input.release();
    perft_thread.join();
    require(saw_perft && perft_exit == 0 && perft_diag.str().empty(),
            "bare perft 1 command must compute 20 startpos nodes and shut down cleanly");

    std::istringstream wait_input(
        "uci\n"
        "isready\n"
        "position startpos\n"
        "perft 1\n"
        "wait\n"
        "go depth 2\n"
        "wait\n"
        "go infinite\n"
        "wait\n"
        "stop\n"
        "quit\n");
    std::ostringstream wait_output;
    std::ostringstream wait_diag;
    auto wait_holder = koi::test::make_uci_controller(wait_input, wait_output, wait_diag);
    const int wait_exit = wait_holder->run();
    const std::string wait_raw = wait_output.str();
    require(wait_exit == 0 && wait_diag.str().empty(),
            "wait command sequence must shut down cleanly");
    require(wait_raw.find("Nodes searched: 20") != std::string::npos,
            "wait after perft must await completion before starting the next command");
    require(wait_raw.find("info string Time (ms): ") != std::string::npos &&
                wait_raw.find(" | Nodes/second: ") != std::string::npos,
            "perft completion must emit timing and NPS summary");
    require(wait_raw.find("wait ignored: active search has no finite limit") != std::string::npos,
            "wait during an infinite search must refuse cleanly without hanging");
    std::size_t wait_bestmove_count = 0;
    for (std::size_t pos = 0;
         (pos = wait_raw.find("\nbestmove ", pos)) != std::string::npos;
         pos += 10) {
        ++wait_bestmove_count;
    }
    require(wait_bestmove_count == 2,
            "wait after finite search plus stop after infinite search must emit two bestmoves; got:\n" +
                wait_raw);

    std::istringstream perft_suite_input(
        "perft suite\n"
        "perft --suite\n"
        "perft 2 extra\n"
        "quit\n");
    std::ostringstream perft_suite_output;
    std::ostringstream perft_suite_diag;
    auto perft_suite_holder =
        koi::test::make_uci_controller(perft_suite_input, perft_suite_output, perft_suite_diag);
    const int perft_suite_exit = perft_suite_holder->run();
    const std::string perft_suite_raw = perft_suite_output.str();
    require(perft_suite_exit == 0 && perft_suite_diag.str().empty(),
            "interactive perft suite command sequence must shut down cleanly");
    require(perft_suite_raw.find("PASS startpos depth 4 nodes 197281\n") != std::string::npos &&
                perft_suite_raw.find("suite 6/6 passed | nodes 10746536 |") != std::string::npos &&
                perft_suite_raw.find("info string perft ignored unexpected trailing argument 'extra'") !=
                    std::string::npos,
            "interactive perft suite or trailing-arg diagnostic mismatch; got:\n" + perft_suite_raw);

    std::istringstream see_input(
        "position fen 4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1\n"
        "see e4d5\n"
        "see e1e2\n"
        "see e1e8\n"
        "quit\n");
    std::ostringstream see_output;
    std::ostringstream see_diag;
    auto see_holder = koi::test::make_uci_controller(see_input, see_output, see_diag);
    const int see_exit = see_holder->run();
    const std::string see_raw = see_output.str();
    require(see_exit == 0 && see_diag.str().empty(),
            "see command sequence must shut down cleanly");
    require(see_raw.find("SEE e4d5 : +100 cp") != std::string::npos,
            "see must report capturing a pawn as +100 cp; got:\n" + see_raw);
    require(see_raw.find("SEE e1e2 : +0 cp") != std::string::npos,
            "see must report a quiet move as +0 cp; got:\n" + see_raw);
    require(see_raw.find("see rejected illegal move 'e1e8'") != std::string::npos,
            "see must reject illegal moves cleanly; got:\n" + see_raw);

    std::istringstream nnue_eval_in(
        "position startpos\nfen\nkey\nmoves\nbook\ntb\neval\nnnue\noptions\n"
        "setoption name EvalMode value hce\nnnue\n"
        "position fen 8/8/8/8/8/6K1/5Q2/7k b - - 0 1\nmoves\nquit\n");
    std::ostringstream nnue_eval_out;
    std::ostringstream nnue_eval_diag;
    koi::UciController nnue_eval_ctrl(
        nnue_eval_in, nnue_eval_out, nnue_eval_diag,
        koi::SearchService(
            std::make_shared<koi::NnueEvaluator>(
                std::make_shared<koi::NnueNetwork>(koi::test::synthetic_network_v4())),
            {}, 16),
        {}, false, std::filesystem::path("/tmp/demo-boot.nnue"));
    const int nnue_eval_exit = nnue_eval_ctrl.run();
    const std::string nnue_eval_raw = nnue_eval_out.str();
    require(nnue_eval_exit == 0 &&
                nnue_eval_raw.find("Evaluator      : NNUE (v4 halfka-king-bucket-v1, ") !=
                    std::string::npos &&
                nnue_eval_raw.find("Network SHA256 : ") != std::string::npos &&
                nnue_eval_raw.find("Output bucket  : 0 (of 8)") != std::string::npos &&
                nnue_eval_raw.find("Quantization   : int16/int8") != std::string::npos &&
                nnue_eval_raw.find("NNUE file      : demo-boot.nnue") != std::string::npos &&
                nnue_eval_raw.find("Format version : v4") != std::string::npos &&
                nnue_eval_raw.find("Payload SHA256 : ") != std::string::npos &&
                nnue_eval_raw.find("Status         : valid (checksum verified)") !=
                    std::string::npos &&
                nnue_eval_raw.find("EvalFile        : demo-boot.nnue (boot)") != std::string::npos &&
                nnue_eval_raw.find("NNUE : inactive (EvalMode=hce)") != std::string::npos,
            "eval, nnue, and options commands must report NNUE metadata, boot path, SHA256, and HCE inactive state; got:\n" +
                nnue_eval_raw);
    require(nnue_eval_raw.find("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\n") !=
                std::string::npos,
            "fen must print exact six-field FEN; got:\n" + nnue_eval_raw);
    require(nnue_eval_raw.find("Position key : ") != std::string::npos &&
                nnue_eval_raw.find("Pawn key     : ") != std::string::npos &&
                nnue_eval_raw.find("Polyglot key : ") != std::string::npos,
            "key must print hex Zobrist position, pawn, and Polyglot keys; got:\n" + nnue_eval_raw);
    require(nnue_eval_raw.find("Legal moves (20): a2a3 ") != std::string::npos &&
                nnue_eval_raw.find("Legal moves (0): (none)\n") != std::string::npos,
            "moves must print sorted legal moves count and (none) at checkmate; got:\n" +
                nnue_eval_raw);
    require(nnue_eval_raw.find("Opening book : unavailable\n") != std::string::npos &&
                nnue_eval_raw.find("Syzygy : unavailable\n") != std::string::npos,
            "book and tb must report unavailable when unconfigured; got:\n" + nnue_eval_raw);

    const koi::test::TempDirectory book_dir;
    const std::filesystem::path interactive_book = book_dir.path() / "interactive.bin";
    const koi::GameState startpos = koi::GameState::startpos();
    write_book(interactive_book, {
        {startpos.polyglot_key(), polyglot_move("e2", "e4"), 75, 0},
        {startpos.polyglot_key(), polyglot_move("d2", "d4"), 25, 0},
    });
    std::istringstream book_cmd_in(
        "setoption name BookFile value " + koi::detail::path_to_utf8(interactive_book) +
        "\nposition startpos\nbook\nquit\n");
    std::ostringstream book_cmd_out;
    std::ostringstream book_cmd_diag;
    auto book_cmd_ctrl = koi::test::make_uci_controller(book_cmd_in, book_cmd_out, book_cmd_diag);
    const int book_cmd_exit = book_cmd_ctrl->run();
    const std::string book_cmd_raw = book_cmd_out.str();
    require(book_cmd_exit == 0 && book_cmd_diag.str().empty(),
            "book inspection sequence must shut down cleanly");
    require(book_cmd_raw.find("Opening book : interactive.bin (2 moves, total weight 100)") !=
                std::string::npos &&
                book_cmd_raw.find("  e2e4  weight=75 (75.0%)") != std::string::npos &&
                book_cmd_raw.find("  d2d4  weight=25 (25.0%)") != std::string::npos,
            "book command must print sorted weighted entries; got:\n" + book_cmd_raw);

    std::istringstream cli_eval_in;
    std::ostringstream cli_eval_out;
    std::ostringstream cli_eval_diag;
    auto cli_eval_ctrl = koi::test::make_uci_controller(cli_eval_in, cli_eval_out, cli_eval_diag);
    require(cli_eval_ctrl->run_eval("4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1") == 0 &&
                cli_eval_out.str().find("Evaluator      : ") != std::string::npos,
            "run_eval with custom FEN must evaluate cleanly; got:\n" + cli_eval_out.str());
    require(cli_eval_ctrl->run_eval("not-a-valid-fen") == 2 &&
                cli_eval_diag.str().find("invalid FEN") != std::string::npos,
            "run_eval with malformed FEN must return exit code 2 and diagnostic");

    std::istringstream mv_undo_in(
        "position startpos\n"
        "undo\n"
        "makemove\n"
        "makemove e2e4 e7e5\n"
        "fen\n"
        "makemove e2e5\n"
        "fen\n"
        "undo 2\n"
        "undo\n"
        "fen\n"
        "undo 5\n"
        "undo\n"
        "undo\n"
        "quit\n");
    std::ostringstream mv_undo_out;
    std::ostringstream mv_undo_diag;
    auto mv_undo_ctrl = koi::test::make_uci_controller(mv_undo_in, mv_undo_out, mv_undo_diag);
    const int mv_undo_exit = mv_undo_ctrl->run();
    const std::string mv_undo_raw = mv_undo_out.str();
    require(mv_undo_exit == 0 && mv_undo_diag.str().empty(),
            "interactive makemove/undo sequence must shut down cleanly");
    require(mv_undo_raw.find("undo rejected: no moves to undo") != std::string::npos &&
                mv_undo_raw.find("makemove requires at least one legal UCI or SAN move") !=
                    std::string::npos &&
                mv_undo_raw.find("info string played 2 moves") != std::string::npos &&
                mv_undo_raw.find("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2\n") !=
                    std::string::npos &&
                mv_undo_raw.find("makemove rejected illegal move 'e2e5'") != std::string::npos &&
                mv_undo_raw.find("info string undid 2 plies") != std::string::npos &&
                mv_undo_raw.find("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\n") !=
                    std::string::npos &&
                mv_undo_raw.find("undo rejected: only 0 ply available") == std::string::npos,
            "makemove/undo output mismatch; got:\n" + mv_undo_raw);

    std::istringstream undo_bounds_in(
        "position startpos moves e2e4\nundo 2\nundo 18446744073709551615\nfen\nquit\n");
    std::ostringstream undo_bounds_out;
    std::ostringstream undo_bounds_diag;
    auto undo_bounds_ctrl =
        koi::test::make_uci_controller(undo_bounds_in, undo_bounds_out, undo_bounds_diag);
    const int undo_bounds_exit = undo_bounds_ctrl->run();
    const std::string undo_bounds_raw = undo_bounds_out.str();
    const std::size_t first_reject = undo_bounds_raw.find("undo rejected: only 1 ply available");
    require(undo_bounds_exit == 0 &&
                first_reject != std::string::npos &&
                undo_bounds_raw.find("undo rejected: only 1 ply available", first_reject + 1) !=
                    std::string::npos &&
                undo_bounds_raw.find("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1\n") !=
                    std::string::npos,
            "undo > available plies must reject and preserve position; got:\n" + undo_bounds_raw);

    std::istringstream san_in(
        "makemove e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O\n"
        "history\n"
        "position fen rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2\n"
        "see exd5\n"
        "quit\n");
    std::ostringstream san_out;
    std::ostringstream san_diag;
    auto san_ctrl = koi::test::make_uci_controller(san_in, san_out, san_diag);
    const int san_exit = san_ctrl->run();
    const std::string san_raw = san_out.str();
    require(san_exit == 0 && san_diag.str().empty(),
            "interactive SAN makemove/see sequence must shut down cleanly");
    require(san_raw.find("info string played 9 moves") != std::string::npos &&
                san_raw.find("SAN     : 1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O\n") !=
                    std::string::npos &&
                san_raw.find("SEE e4d5 : +0 cp\n") != std::string::npos,
            "interactive SAN makemove/see output mismatch; got:\n" + san_raw);

    std::istringstream pgn_in(
        "makemove f3 e5 g4 Qh4#\n"
        "pgn\n"
        "position startpos moves e2e4 e7e5 g1f3\n"
        "epd\n"
        "position startpos\n"
        "moves san\n"
        "position startpos moves e2e4\n"
        "moves --san\n"
        "quit\n");
    std::ostringstream pgn_out;
    std::ostringstream pgn_diag;
    auto pgn_ctrl = koi::test::make_uci_controller(pgn_in, pgn_out, pgn_diag);
    const int pgn_exit = pgn_ctrl->run();
    const std::string pgn_raw = pgn_out.str();
    require(pgn_exit == 0 && pgn_diag.str().empty(),
            "interactive pgn/epd/moves san sequence must shut down cleanly");
    require(pgn_raw.find("[Event \"Koi Session\"]\n") != std::string::npos &&
                pgn_raw.find("[Result \"0-1\"]\n") != std::string::npos &&
                pgn_raw.find("1. f3 e5 2. g4 Qh4# 0-1\n") != std::string::npos &&
                pgn_raw.find(
                    "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - hmvc 1; fmvn 2;\n") !=
                    std::string::npos &&
                pgn_raw.find("Legal moves (20): Na3 Nc3 Nf3 Nh3 ") != std::string::npos &&
                pgn_raw.find("Legal moves (20): Na6 Nc6 Nf6 Nh6 ") != std::string::npos,
            "interactive pgn/epd/moves san output mismatch; got:\n" + pgn_raw);
}

void test_uci_support_helpers_direct() {
    using namespace koi::detail;

    std::string_view token_cursor = " \talpha\r\n beta   gamma\t ";
    const auto tok1 = next_ascii_token(token_cursor);
    const auto tok2 = next_ascii_token(token_cursor);
    const auto tok3 = next_ascii_token(token_cursor);
    const auto tok4 = next_ascii_token(token_cursor);
    require(tok1 == "alpha" && tok2 == "beta" && tok3 == "gamma" && !tok4.has_value() &&
                token_cursor.empty(),
            "next_ascii_token must scan ASCII whitespace-delimited tokens without copying");
    const std::vector<std::string_view> split_views =
        split_ascii_tokens("  name  Move Overhead  value  45  ");
    require(split_views.size() == 5 &&
                join_tokens(split_views, 1, 3) == "Move Overhead" &&
                join_tokens(split_views, 4, 5) == "45",
            "split_ascii_tokens / join_tokens mismatch");
    const auto parsed_uci_opt = parse_setoption(split_views);
    require(parsed_uci_opt.has_value() && parsed_uci_opt->name == "Move Overhead" &&
                parsed_uci_opt->value == "45",
            "parse_setoption standard UCI mismatch");
    const std::vector<std::string_view> bare_views = split_ascii_tokens("Hash 256");
    require(!parse_setoption(bare_views).has_value(),
            "parse_setoption must reject bare non-UCI shorthand");

    // XBoard time parsers: level minutes/MM:SS, fractional seconds, and centiseconds.
    {
        std::chrono::milliseconds parsed_ms{};
        require(parse_xboard_level_time("0", parsed_ms) && parsed_ms == std::chrono::milliseconds{0} &&
                    parse_xboard_level_time("5", parsed_ms) && parsed_ms == std::chrono::minutes{5} &&
                    parse_xboard_level_time("1440", parsed_ms) && parsed_ms == std::chrono::minutes{1440} &&
                    parse_xboard_level_time("5:30", parsed_ms) &&
                    parsed_ms == std::chrono::minutes{5} + std::chrono::seconds{30} &&
                    parse_xboard_level_time("0:59", parsed_ms) && parsed_ms == std::chrono::seconds{59},
                "parse_xboard_level_time must accept valid minutes and MM:SS boundaries");
        for (const std::string_view bad : {"", "1441", "5:60", "5:", ":30", "-1", "1:2:3", "abc"}) {
            require(!parse_xboard_level_time(bad, parsed_ms),
                    "parse_xboard_level_time must reject malformed or out-of-range values");
        }

        require(parse_xboard_seconds("0", parsed_ms) && parsed_ms == std::chrono::milliseconds{0} &&
                    parse_xboard_seconds("1.25", parsed_ms) && parsed_ms == std::chrono::milliseconds{1250} &&
                    parse_xboard_seconds("0.0055", parsed_ms) && parsed_ms == std::chrono::milliseconds{6} &&
                    parse_xboard_seconds("86400000", parsed_ms) &&
                    parsed_ms == std::chrono::milliseconds{86'400'000'000LL},
                "parse_xboard_seconds must parse fractional milliseconds with rounding and bounds");
        for (const std::string_view bad : {"", ".", "1.2.3", "-1", "86400000.001", "86400001", "abc"}) {
            require(!parse_xboard_seconds(bad, parsed_ms),
                    "parse_xboard_seconds must reject malformed or overflowing values");
        }

        const auto cs_neg = parse_xboard_centiseconds_ms("-5");
        const auto cs_zero = parse_xboard_centiseconds_ms("0");
        const auto cs_pos = parse_xboard_centiseconds_ms("123");
        const auto cs_huge = parse_xboard_centiseconds_ms("9223372036854775807");
        require(cs_neg == std::chrono::milliseconds{1} &&
                    cs_zero == std::chrono::milliseconds{1} &&
                    cs_pos == std::chrono::milliseconds{1230} &&
                    cs_huge.has_value() && cs_huge->count() > 0 &&
                    !parse_xboard_centiseconds_ms("abc").has_value(),
                "parse_xboard_centiseconds_ms must floor to 1 ms, clamp overflow, and reject non-integers");

        require(is_bare_coordinate_move_token("e2e4") &&
                    is_bare_coordinate_move_token("a7a8Q") &&
                    is_bare_coordinate_move_token("a7a8n") &&
                    !is_bare_coordinate_move_token("a7a8k") &&
                    !is_bare_coordinate_move_token("e2e9") &&
                    !is_bare_coordinate_move_token("e2e"),
                "is_bare_coordinate_move_token must validate coordinates and promotion letters");
    }

    const std::optional<std::string> flipped =
        flip_position_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e3 0 1");
    require(flipped.has_value() &&
                *flipped == "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
            "flip_position_fen must toggle side and clear en passant square");
    require(!flip_position_fen("8/8/8/8 w - -").has_value() &&
                !flip_position_fen("8/8/8/8/8/8/8/8 x - - 0 1").has_value(),
            "flip_position_fen must reject malformed FENs");

    std::string spec_error;
    const auto empty_spec = parse_cli_position_spec("", spec_error);
    const auto start_spec = parse_cli_position_spec("startpos", spec_error);
    const auto implicit_moves = parse_cli_position_spec("moves e2e4 e7e5", spec_error);
    const auto start_moves = parse_cli_position_spec("startpos moves e2e4", spec_error);
    const auto explicit_fen_moves = parse_cli_position_spec(
        "fen 8/8/8/8/8/4k3/4P3/4K3 w - - 0 1 moves e1d1", spec_error);
    koi::test::require(empty_spec.has_value() && start_spec.has_value() &&
                           empty_spec->fen() == koi::GameState::startpos().fen() &&
                           start_spec->fen() == koi::GameState::startpos().fen(),
                       "empty and startpos CLI position specs must resolve to startpos");
    koi::test::require(implicit_moves.has_value() &&
                           implicit_moves->fen() ==
                               "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
                       "moves-only CLI position spec must start from startpos");
    koi::test::require(start_moves.has_value() &&
                           start_moves->fen() ==
                               "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
                       "startpos moves CLI position spec must apply moves");
    koi::test::require(explicit_fen_moves.has_value() &&
                           explicit_fen_moves->fen() == "8/8/8/8/8/4k3/4P3/3K4 b - - 1 1",
                       "fen ... moves ... CLI position spec must apply moves to FEN");
    std::string fen_err;
    require(!parse_cli_position_spec("bad fen", fen_err).has_value() &&
                fen_err.find("invalid FEN") != std::string::npos,
            "malformed CLI position spec must report invalid FEN");
    std::string move_err;
    require(!parse_cli_position_spec("moves e2e5", move_err).has_value() &&
                move_err.find("illegal move") != std::string::npos,
            "illegal move in CLI position spec must report illegal move");

    const auto san_moves = parse_cli_position_spec("moves e4 e5 Nf3", spec_error);
    const auto uci_moves = parse_cli_position_spec("moves e2e4 e7e5 g1f3", spec_error);
    const auto mixed_moves = parse_cli_position_spec("startpos moves e2e4 e5 Nf3", spec_error);
    require(san_moves.has_value() && uci_moves.has_value() && mixed_moves.has_value() &&
                san_moves->fen() == uci_moves->fen() &&
                mixed_moves->fen() == uci_moves->fen(),
            "parse_cli_position_spec must accept FIDE SAN and mixed UCI/SAN move lists");
    std::string ambig_err;
    require(!parse_cli_position_spec("fen 4k3/8/8/8/8/8/8/1N2KN2 w - - 0 1 moves Nd2", ambig_err)
                 .has_value() &&
                ambig_err.find("illegal move") != std::string::npos,
            "parse_cli_position_spec must reject ambiguous SAN moves");
    const auto with_history = parse_cli_position_with_history("moves e4 e5 Nf3", spec_error);
    require(with_history.has_value() &&
                with_history->origin.fen() == koi::GameState::startpos().fen() &&
                with_history->moves.size() == 3 &&
                with_history->moves[2].uci() == "g1f3" &&
                with_history->state.fen() ==
                    "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
            "parse_cli_position_with_history must return origin, applied moves, and state");

    const auto fen4_history = parse_cli_position_with_history(
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - moves O-O", spec_error);
    require(fen4_history.has_value() &&
                fen4_history->origin.fen() == "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1" &&
                fen4_history->moves.size() == 1 &&
                fen4_history->moves[0].uci() == "e1g1" &&
                fen4_history->state.fen() == "r3k2r/8/8/8/8/8/8/R4RK1 b kq - 1 1",
            "parse_cli_position_with_history must normalize 4-field CLI FENs and apply SAN moves");
    std::string fen3_err;
    require(!parse_cli_position_spec("r3k2r/8/8/8/8/8/8/R3K2R w KQkq", fen3_err).has_value() &&
                fen3_err.find("invalid FEN") != std::string::npos,
            "parse_cli_position_spec must reject 3-field FENs");
    std::string fen5_err;
    require(!parse_cli_position_spec("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0", fen5_err).has_value() &&
                fen5_err.find("invalid FEN") != std::string::npos,
            "parse_cli_position_spec must reject 5-field FENs");

    const auto epd4_only = parse_epd_prefix("6k1/5ppp/8/8/8/8/8/3R2K1 w - -");
    require(epd4_only.has_value() &&
                epd4_only->four_field_fen == "6k1/5ppp/8/8/8/8/8/3R2K1 w - -" &&
                epd4_only->operations.empty() &&
                epd4_only->state.fen() == "6k1/5ppp/8/8/8/8/8/3R2K1 w - - 0 1",
            "parse_epd_prefix must accept bare 4-field FENs");
    const auto epd_ops = parse_epd_prefix(
        "6k1/5ppp/8/8/8/8/8/3R2K1 w - - bm Rd8#; id \"BackRank\";");
    require(epd_ops.has_value() && epd_ops->operations == "bm Rd8#; id \"BackRank\";",
            "parse_epd_prefix must preserve trailing EPD operations");
    const auto epd_bom = parse_epd_prefix(
        "\xEF\xBB\xBF" "6k1/5ppp/8/8/8/8/8/3R2K1 w - - bm Rd8#;");
    require(epd_bom.has_value() && epd_bom->operations == "bm Rd8#;",
            "parse_epd_prefix must strip leading UTF-8 BOM");
    require(!parse_epd_prefix("6k1/5ppp/8/8/8/8/8/3R2K1 w -").has_value() &&
                !parse_epd_prefix("6k1/5ppp/8/8/8/8/8/3R2K1 w - - 0").has_value() &&
                !parse_epd_prefix("invalid w - - bm e4;").has_value(),
            "parse_epd_prefix must reject malformed 3/5-field FENs and invalid boards");

    const std::optional<koi::Move> e2e4 = koi::Move::parse_uci("e2e4");
    const std::optional<koi::Move> d2d4 = koi::Move::parse_uci("d2d4");
    require(e2e4.has_value() && d2d4.has_value(), "expected valid UCI moves");

    const std::string empty_book = format_book_entries("book.bin", {});
    const std::array<koi::BookChoice, 2> sample_book{{{*e2e4, 75, 0}, {*d2d4, 25, 0}}};
    const std::string filled_book = format_book_entries("book.bin", sample_book);
    require(empty_book.find("no moves for position") != std::string::npos &&
                filled_book.find("book.bin (2 moves, total weight 100)") != std::string::npos &&
                filled_book.find("e2e4  weight=75 (75.0%)") != std::string::npos,
            "format_book_entries mismatch");

    const koi::GameState startpos = koi::GameState::startpos();
    require(format_syzygy_probe(nullptr, startpos) == "Syzygy : unavailable\n",
            "format_syzygy_probe(nullptr) must report unavailable");

    const std::string key_info = format_key_info(startpos);
    require(key_info.find("Position key : ") != std::string::npos &&
                key_info.find("Pawn key     : ") != std::string::npos &&
                key_info.find("Polyglot key : ") != std::string::npos,
            "format_key_info missing hash keys");

    const auto mate_pos =
        koi::GameState::from_fen("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1");
    require(mate_pos.has_value() &&
                format_legal_moves(startpos).find("Legal moves (20):") == 0 &&
                format_legal_moves(*mate_pos) == "Legal moves (0): (none)\n" &&
                format_legal_moves_san(startpos) ==
                    "Legal moves (20): Na3 Nc3 Nf3 Nh3 a3 a4 b3 b4 c3 c4 d3 d4 e3 e4 f3 f4 g3 g4 h3 h4\n" &&
                format_legal_moves_san(*mate_pos) == "Legal moves (0): (none)\n",
            "format_legal_moves / format_legal_moves_san mismatch");

    const auto stale_pos =
        koi::GameState::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    const auto dead_pos =
        koi::GameState::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    const auto double_check_pos =
        koi::GameState::from_fen("4k3/8/5N2/1B6/8/8/8/4K3 b - - 0 1");
    require(stale_pos.has_value() && dead_pos.has_value() && double_check_pos.has_value() &&
                double_check_pos->checkers() != 0,
            "expected valid stalemate, dead-material, and double-check FENs");
    require(format_ascii_board(startpos).find("Check : no\n") != std::string::npos &&
                format_ascii_board(startpos).find("State : ongoing\n") != std::string::npos &&
                format_ascii_board(*mate_pos).find("Check : yes (g7)\n") != std::string::npos &&
                format_ascii_board(*mate_pos).find("State : checkmate (white wins)\n") !=
                    std::string::npos &&
                format_ascii_board(*double_check_pos).find("Check : yes (b5 f6)\n") !=
                    std::string::npos &&
                format_ascii_board(*stale_pos).find("State : stalemate\n") != std::string::npos &&
                format_ascii_board(*dead_pos).find("State : draw (insufficient material)\n") !=
                    std::string::npos,
            "format_ascii_board Check/State readout mismatch");

    const auto xb_hash = parse_xboard_option_assignment("Hash=128");
    const auto xb_threads = parse_xboard_option_assignment("  Threads = 4");
    require(xb_hash.has_value() && xb_hash->first == "Hash" && xb_hash->second == "128" &&
                xb_threads.has_value() && xb_threads->first == "Threads" &&
                xb_threads->second == " 4" &&
                !parse_xboard_option_assignment("NoEquals").has_value() &&
                !parse_xboard_option_assignment("=val").has_value(),
            "parse_xboard_option_assignment mismatch");
    const auto xb_cs_150 = parse_xboard_centiseconds_ms("150");
    const auto xb_cs_zero = parse_xboard_centiseconds_ms("0");
    const auto xb_cs_neg = parse_xboard_centiseconds_ms("-5");
    require(xb_cs_150 == std::chrono::milliseconds{1500} &&
                xb_cs_zero == std::chrono::milliseconds{1} &&
                xb_cs_neg == std::chrono::milliseconds{1} &&
                !parse_xboard_centiseconds_ms("abc").has_value(),
            "parse_xboard_centiseconds_ms mismatch");
    require(is_bare_coordinate_move_token("e2e4") &&
                is_bare_coordinate_move_token("e7e8q") &&
                !is_bare_coordinate_move_token("e2e9") &&
                !is_bare_coordinate_move_token("uci"),
            "is_bare_coordinate_move_token mismatch");

    const koi::ClassicalEvaluator hce_eval;
    const std::string hce_summary = format_eval_summary(startpos, &hce_eval, true);
    require(hce_summary.find("HCE (classical tapered)") != std::string::npos &&
                hce_summary.find("Term           |") != std::string::npos &&
                hce_summary.find("Material") != std::string::npos &&
                hce_summary.find("Tempo") != std::string::npos &&
                hce_summary.find("Total (White)") != std::string::npos,
            "format_eval_summary with ClassicalEvaluator must emit HCE breakdown table; got:\n" +
                hce_summary);

    LiveOptionsSnapshot opts_snapshot;
    opts_snapshot.evaluator_name = "NNUE";
    opts_snapshot.hash_mb = 256;
    opts_snapshot.contempt_cp = 40;
    const std::string opts_summary = format_options_summary(opts_snapshot);
    require(opts_summary.find("Evaluator       : NNUE") != std::string::npos &&
                opts_summary.find("EvalFile        : <autodiscovery>") != std::string::npos &&
                opts_summary.find("Hash            : 256 MB") != std::string::npos &&
                opts_summary.find("Contempt        : 40 cp") != std::string::npos &&
                opts_summary.find("SyzygyPath      : <none>") != std::string::npos,
            "format_options_summary must format live configuration clearly");

    koi::NnueNetwork net_info_sample;
    net_info_sample.manifest.version = 9;
    net_info_sample.manifest.feature_set = "halfka-hm-v2";
    net_info_sample.manifest.quantization = "int16/int8";
    net_info_sample.manifest.layer_sizes = {7680, 256, 8, 1};
    net_info_sample.manifest.payload_size = 1234;
    net_info_sample.qa = 255;
    net_info_sample.qb = 64;
    net_info_sample.eval_scale = 400;
    const std::string nnue_summary = format_nnue_info("demo.nnue", net_info_sample);
    require(nnue_summary.find("NNUE file      : demo.nnue") != std::string::npos &&
                nnue_summary.find("Format version : v9") != std::string::npos &&
                nnue_summary.find("7680 -> 256 x 2 -> 8") != std::string::npos &&
                nnue_summary.find("QA=255, QB=64, scale=400") != std::string::npos &&
                nnue_summary.find("Status         : valid (checksum verified)") != std::string::npos,
            "format_nnue_info must format container metadata clearly; got:\n" + nnue_summary);

    koi::NnueNetwork v4_single = net_info_sample;
    v4_single.manifest.version = 4;
    v4_single.manifest.feature_set = "halfka-king-bucket-v1";
    v4_single.manifest.layer_sizes = {9216, 128, 8, 0};
    require(format_nnue_info("v4s.nnue", v4_single).find("Architecture   : 9216 -> 128 -> 8\n") !=
                std::string::npos,
            "format_nnue_info must format single-perspective v4 without x 2");

    koi::NnueNetwork v4_dual = v4_single;
    v4_dual.manifest.layer_sizes[3] = 2;
    require(format_nnue_info("v4d.nnue", v4_dual).find("Architecture   : 9216 -> 128 x 2 -> 8\n") !=
                std::string::npos,
            "format_nnue_info must format dual-perspective v4 with x 2");

    koi::NnueNetwork v6_sample = net_info_sample;
    v6_sample.manifest.version = 6;
    v6_sample.manifest.feature_set = "halfka-king-bucket-v1+threat-pairs-v1";
    v6_sample.manifest.layer_sizes = {36864, 256, 8, 16};
    require(format_nnue_info("v6.nnue", v6_sample).find("Architecture   : 36864 -> 256 x 2 -> 16 -> 8\n") !=
                std::string::npos,
            "format_nnue_info must format threat networks as hidden x 2 -> L1 -> buckets");

    koi::NnueNetwork v10_sample = net_info_sample;
    v10_sample.manifest.version = 10;
    v10_sample.manifest.layer_sizes = {7680, 256, 8, 16};
    require(format_nnue_info("v10.nnue", v10_sample)
                    .find("Architecture   : 7680 -> 256 x 2 -> 8 (+ residual L1=16)\n") !=
                std::string::npos,
            "format_nnue_info must format v10 residual L1 width");

    koi::NnueNetwork v11_sample = net_info_sample;
    v11_sample.manifest.version = 11;
    v11_sample.manifest.layer_sizes = {7680, 256, 8, (16U << 16U) | 16U};
    require(format_nnue_info("v11.nnue", v11_sample)
                    .find("Architecture   : 7680 -> 256 x 2 -> 8 (+ residual L1=16, L2=16)\n") !=
                std::string::npos,
            "format_nnue_info must format v11 residual L1 and L2 widths");
    const koi::NnueEvaluator v11_eval(
        std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network_v11(64U, 16U, 16U)));
    const std::string v11_eval_summary = format_eval_summary(startpos, &v11_eval, false);
    require(v11_eval_summary.find("NNUE (v11 halfka-hm-v2, 7680->64x2->8 + res L1=16 L2=16)") !=
                    std::string::npos &&
                v11_eval_summary.find("(QA=255, QB=64, scale=400)") != std::string::npos,
            "format_eval_summary must format v11 residual L1/L2 and QA/QB/scale; got:\n" +
                v11_eval_summary);

    koi::NnueNetwork v12_sample = net_info_sample;
    v12_sample.manifest.version = 12;
    v12_sample.manifest.layer_sizes = {7680, 512, 8, (16U << 16U) | 16U};
    require(format_nnue_info("v12.nnue", v12_sample)
                    .find("Architecture   : 7680 -> 512 -> 256 x 2 (pairwise) -> 8 (+ residual L1=16, L2=16)\n") !=
                std::string::npos,
            "format_nnue_info must format v12 pairwise and residual L1/L2 widths");
    const koi::NnueEvaluator v12_eval(
        std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network_v12(64U, 16U, 16U)));
    const std::string v12_eval_summary = format_eval_summary(startpos, &v12_eval, false);
    require(v12_eval_summary.find("NNUE (v12 halfka-hm-v2, 7680->64->32x2(pair)->8 + res L1=16 L2=16)") !=
                    std::string::npos &&
                v12_eval_summary.find("(QA=255, QB=64, scale=400)") != std::string::npos,
            "format_eval_summary must format v12 pairwise, residual L1/L2, and QA/QB/scale; got:\n" +
                v12_eval_summary);

    koi::NnueNetwork v13_sample = net_info_sample;
    v13_sample.manifest.version = 13;
    v13_sample.manifest.layer_sizes = {7680, 256, 8, (16U << 16U) | 16U};
    require(format_nnue_info("v13.nnue", v13_sample)
                    .find("Architecture   : 7680 -> 256 x 2 -> 8 (+ PSQT, residual L1=16, L2=16)\n") !=
                std::string::npos,
            "format_nnue_info must format v13 PSQT and residual L1/L2 widths");
    const koi::NnueEvaluator v13_eval(
        std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network_v13(64U, 16U, 16U)));
    const std::string v13_eval_summary = format_eval_summary(startpos, &v13_eval, false);
    require(v13_eval_summary.find("NNUE (v13 halfka-hm-v2, 7680->64x2->8 + PSQT + res L1=16 L2=16)") !=
                    std::string::npos &&
                v13_eval_summary.find("(QA=255, QB=64, scale=400)") != std::string::npos,
            "format_eval_summary must format v13 PSQT, residual L1/L2, and QA/QB/scale; got:\n" +
                v13_eval_summary);

    koi::NnueNetwork v14_sample = net_info_sample;
    v14_sample.manifest.version = 14;
    v14_sample.manifest.feature_set = "halfka-hm32-v1";
    v14_sample.manifest.layer_sizes = {24576, 256, 8, (16U << 16U) | 16U};
    require(format_nnue_info("v14.nnue", v14_sample)
                    .find("Architecture   : 24576 -> 256 x 2 -> 8 (+ residual L1=16, L2=16)\n") !=
                std::string::npos,
            "format_nnue_info must format v14 HM32 residual L1/L2 widths");
    const koi::NnueEvaluator v14_eval(
        std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network_v14(64U, 16U, 16U)));
    const std::string v14_eval_summary = format_eval_summary(startpos, &v14_eval, false);
    require(v14_eval_summary.find("NNUE (v14 halfka-hm32-v1, 24576->64x2->8 + res L1=16 L2=16)") !=
                    std::string::npos &&
                v14_eval_summary.find("(QA=255, QB=64, scale=400)") != std::string::npos,
            "format_eval_summary must format v14 HM32 residual L1/L2 and QA/QB/scale; got:\n" +
                v14_eval_summary);

    const koi::NnueEvaluator v5_eval(
        std::make_shared<const koi::NnueNetwork>(koi::test::synthetic_network_v5()));
    const std::string v5_eval_summary = format_eval_summary(startpos, &v5_eval, false);
    const auto& v5_layers = v5_eval.network()->manifest.layer_sizes;
    const std::string expected_v5_arch =
        std::to_string(v5_layers[0]) + "->" + std::to_string(v5_layers[1]) + "x2->" +
        std::to_string(v5_layers[3]) + "->" + std::to_string(v5_layers[2]);
    require(v5_eval_summary.find(expected_v5_arch) != std::string::npos,
            "format_eval_summary must format v5 threat architecture with x2 and L1; got:\n" +
                v5_eval_summary);

    const std::string help_text = format_interactive_help();
    for (const char* cmd : {"bench", "speedtest", "options", "d", "fen", "epd", "key", "moves",
                            "book", "tb", "eval", "nnue", "flip", "makemove", "undo", "history",
                            "pgn", "see", "perft", "wait", "compiler", "help"}) {
        require(help_text.find(cmd) != std::string::npos,
                std::string("format_interactive_help missing command: ") + cmd);
    }

    const auto check_san = [](const std::string_view fen, const std::string_view uci,
                            const std::optional<std::string_view> expected_san) {
        const auto pos = fen.empty()
            ? decltype(koi::GameState::from_fen(fen))(koi::GameState::startpos())
            : koi::GameState::from_fen(fen);
        const auto parsed_move = koi::Move::parse_uci(uci);
        require(pos.has_value() && parsed_move.has_value(),
                "expected valid FEN and UCI move for move_to_san test");
        const auto actual = move_to_san(*pos, *parsed_move);
        if (!expected_san.has_value()) {
            require(!actual.has_value(),
                    "expected nullopt SAN for illegal move " + std::string(uci));
        } else {
            require(actual.has_value() && *actual == *expected_san,
                    "move_to_san mismatch for " + std::string(uci) + ": expected '" +
                        std::string(*expected_san) + "', got '" + actual.value_or("<null>") + "'");
        }
    };
    check_san("", "e2e4", "e4");
    check_san("", "g1f3", "Nf3");
    check_san("", "e2e5", std::nullopt);
    check_san("rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 2", "d5e6", "dxe6");
    check_san("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1", "O-O");
    check_san("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1", "O-O-O");
    check_san("4k3/8/8/8/8/8/8/1N2KN2 w - - 0 1", "b1d2", "Nbd2");
    check_san("4k3/8/8/8/8/8/8/1N2KN2 w - - 0 1", "f1d2", "Nfd2");
    check_san("4k3/8/8/8/8/R7/8/R3K3 w - - 0 1", "a1a2", "R1a2");
    check_san("4k3/8/8/8/8/R7/8/R3K3 w - - 0 1", "a3a2", "R3a2");
    check_san("7k/8/8/8/Q3Q3/8/Q7/4K3 w - - 0 1", "a4c2", "Qa4c2");
    check_san("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q", "a8=Q+");
    check_san("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8n", "a8=N");
    check_san("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", "f7g7", "Qg7#");

    const auto check_parse_san = [](const std::string_view fen, const std::string_view token,
                                  const std::optional<std::string_view> expected_uci) {
        const auto pos = fen.empty()
            ? decltype(koi::GameState::from_fen(fen))(koi::GameState::startpos())
            : koi::GameState::from_fen(fen);
        require(pos.has_value(), "expected valid FEN for parse_san_move test");
        const auto parsed = parse_san_move(*pos, token);
        if (!expected_uci.has_value()) {
            require(!parsed.has_value(),
                    "expected nullopt for invalid/ambiguous SAN token '" + std::string(token) + "'");
        } else {
            require(parsed.has_value() && parsed->uci() == *expected_uci,
                    "parse_san_move mismatch for '" + std::string(token) + "': expected '" +
                        std::string(*expected_uci) + "', got '" +
                        (parsed.has_value() ? parsed->uci() : std::string("<null>")) + "'");
        }
    };
    check_parse_san("", "e4", "e2e4");
    check_parse_san("", "Nf3", "g1f3");
    check_parse_san("", "e5", std::nullopt);
    check_parse_san("", "e2e4", std::nullopt);
    check_parse_san("", "", std::nullopt);
    check_parse_san("", "+", std::nullopt);
    check_parse_san("", "??", std::nullopt);
    check_parse_san("rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 2", "dxe6", "d5e6");
    check_parse_san("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "O-O", "e1g1");
    check_parse_san("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "0-0", "e1g1");
    check_parse_san("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "o-o", "e1g1");
    check_parse_san("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "O-O-O", "e1c1");
    check_parse_san("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "0-0-0", "e1c1");
    check_parse_san("4k3/8/8/8/8/8/8/1N2KN2 w - - 0 1", "Nbd2", "b1d2");
    check_parse_san("4k3/8/8/8/8/8/8/1N2KN2 w - - 0 1", "Nfd2", "f1d2");
    check_parse_san("4k3/8/8/8/8/8/8/1N2KN2 w - - 0 1", "Nd2", std::nullopt);
    check_parse_san("4k3/8/8/8/8/R7/8/R3K3 w - - 0 1", "R1a2", "a1a2");
    check_parse_san("4k3/8/8/8/8/R7/8/R3K3 w - - 0 1", "R3a2", "a3a2");
    check_parse_san("7k/8/8/8/Q3Q3/8/Q7/4K3 w - - 0 1", "Qa4c2", "a4c2");
    check_parse_san("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a8=Q+", "a7a8q");
    check_parse_san("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a8=Q", "a7a8q");
    check_parse_san("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a8Q", "a7a8q");
    check_parse_san("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a8=q", "a7a8q");
    check_parse_san("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a8q", "a7a8q");
    check_parse_san("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a8=N", "a7a8n");
    check_parse_san("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a8=n", "a7a8n");
    check_parse_san("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "axb8=q+", "a7b8q");
    check_parse_san("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", "Qg7#", "f7g7");
    check_parse_san("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", "Qg7!", "f7g7");
    check_parse_san("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", "Qg7#!!", "f7g7");
    // Valid over-disambiguated SAN (common in external EPD/PGN collections)
    // and strict capture/castling/promotion rejection.
    check_parse_san("", "Ngf3", "g1f3");
    check_parse_san("", "N1f3", "g1f3");
    check_parse_san("", "Ng1f3", "g1f3");
    check_parse_san("", "Nxf3", std::nullopt);
    check_parse_san("", "Nxg1f3", std::nullopt);
    check_parse_san("4k3/4r3/8/8/8/8/4N3/1N2K3 w - - 0 1", "Nbc3", "b1c3");
    check_parse_san("4k3/4r3/8/8/8/8/4N3/1N2K3 w - - 0 1", "Nb1c3", "b1c3");
    check_parse_san("4k3/4r3/8/8/8/8/4N3/1N2K3 w - - 0 1", "Nc3", "b1c3");
    check_parse_san("4k3/8/8/8/8/5p2/8/4K1N1 w - - 0 1", "Ng1xf3", "g1f3");
    check_parse_san("4k3/8/8/8/8/5p2/8/4K1N1 w - - 0 1", "Nf3", std::nullopt);
    check_parse_san("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "Kg1", std::nullopt);
    check_parse_san("4k3/8/8/8/8/8/1B6/4K3 w - - 0 1", "Ba1=Q", std::nullopt);

    const auto hybrid_uci = parse_move_uci_or_san(startpos, "e2e4");
    const auto hybrid_san = parse_move_uci_or_san(startpos, "e4");
    require(hybrid_uci.has_value() && hybrid_uci->uci() == "e2e4" &&
                hybrid_san.has_value() && hybrid_san->uci() == "e2e4" &&
                !parse_move_uci_or_san(startpos, "e2e5").has_value(),
            "parse_move_uci_or_san must accept both UCI and SAN moves");
    const auto ambig_pos = koi::GameState::from_fen("4k3/8/8/8/8/8/8/1N2KN2 w - - 0 1");
    require(ambig_pos.has_value() && !parse_move_uci_or_san(*ambig_pos, "Nd2").has_value(),
            "parse_move_uci_or_san must reject ambiguous SAN");

    // JSON escaping, hash status/reason names, CECP mate scores, XBoard terminal
    // results, and WDL conversion invariants.
    {
        using std::string_view;
        const std::string ctrl_sample(
            "a\"b\\c\b\f\n\r\t" "\x00\x01\x1f" "z", 14);
        require(debug_quoted(ctrl_sample) ==
                    "\"a\\\"b\\\\c\\b\\f\\n\\r\\t\\u0000\\u0001\\u001fz\"",
                "debug_quoted must escape JSON quotes, backslashes, and all control bytes < 0x20");

        require(string_view(hash_status_name(koi::HashResizeStatus::applied)) == "applied" &&
                    string_view(hash_status_name(koi::HashResizeStatus::reduced)) == "reduced" &&
                    string_view(hash_status_name(koi::HashResizeStatus::unchanged)) == "unchanged" &&
                    string_view(hash_status_name(koi::HashResizeStatus::disabled)) == "disabled",
                "hash_status_name must map every HashResizeStatus enum value");
        require(string_view(hash_reason_name(koi::HashResizeReason::none)) == "none" &&
                    string_view(hash_reason_name(koi::HashResizeReason::request_clamped)) ==
                        "request_clamped" &&
                    string_view(hash_reason_name(koi::HashResizeReason::physical_memory_cap)) ==
                        "physical_memory_cap" &&
                    string_view(hash_reason_name(koi::HashResizeReason::commit_cap)) ==
                        "commit_cap" &&
                    string_view(hash_reason_name(koi::HashResizeReason::allocation_failed)) ==
                        "allocation_failed" &&
                    string_view(hash_reason_name(koi::HashResizeReason::startup_unavailable)) ==
                        "startup_unavailable",
                "hash_reason_name must map every HashResizeReason enum value");

        require(cecp_mate_score(1) == 99'999 && cecp_mate_score(2) == 99'997 &&
                    cecp_mate_score(-1) == -99'998 && cecp_mate_score(-2) == -99'996 &&
                    cecp_mate_score(100'000) == cecp_mate_score(49'999) &&
                    cecp_mate_score(-100'000) == cecp_mate_score(-49'999),
                "cecp_mate_score must encode white/black mates and clamp extreme distances");

        const auto black_mates_white =
            koi::GameState::from_fen("8/8/8/8/8/6k1/6q1/7K w - - 0 1");
        const auto fifty_move_draw =
            koi::GameState::from_fen("4k3/8/8/8/8/8/4R3/4K3 w - - 100 60");
        require(black_mates_white.has_value() && fifty_move_draw.has_value(),
                "expected valid mate and 50-move draw FENs");
        require(xboard_terminal_result_line(*mate_pos) == "1-0 {White mates}" &&
                    xboard_terminal_result_line(*black_mates_white) == "0-1 {Black mates}" &&
                    xboard_terminal_result_line(*stale_pos) == "1/2-1/2 {Stalemate}" &&
                    xboard_terminal_result_line(*fifty_move_draw) == "1/2-1/2 {50-move rule}" &&
                    xboard_terminal_result_line(*dead_pos) == "1/2-1/2 {Insufficient material}",
                "xboard_terminal_result_line must classify mate, stalemate, 50-move, and dead draws");

        koi::SearchInfo exact_info;
        exact_info.exact_wdl = std::array<int, 3>{620, 280, 100};
        const Wdl exact_out = score_to_wdl(exact_info);
        require(exact_out.win == 620 && exact_out.draw == 280 && exact_out.loss == 100,
                "score_to_wdl must pass through exact_wdl verbatim");

        koi::SearchInfo mate_win;
        mate_win.mate = 3;
        const Wdl wdl_win = score_to_wdl(mate_win);
        koi::SearchInfo mate_loss;
        mate_loss.mate = -2;
        const Wdl wdl_loss = score_to_wdl(mate_loss);
        require(wdl_win.win == 1'000 && wdl_win.draw == 0 && wdl_win.loss == 0 &&
                    wdl_loss.win == 0 && wdl_loss.draw == 0 && wdl_loss.loss == 1'000,
                "score_to_wdl must map decisive mates to 1000/0/0 or 0/0/1000");

        for (const int cp : {-5000, -1000, -300, 0, 300, 1000, 5000}) {
            koi::SearchInfo cp_info;
            cp_info.score_cp = cp;
            const Wdl wdl = score_to_wdl(cp_info);
            require(wdl.win >= 0 && wdl.draw >= 0 && wdl.loss >= 0 &&
                        wdl.win + wdl.draw + wdl.loss == 1'000,
                    "score_to_wdl triplets must stay non-negative and sum to 1000");
        }
    }

    const std::string history_empty = format_move_history(startpos, {});
    require(history_empty.find("Origin  : startpos\n") != std::string::npos &&
                history_empty.find("Plies   : 0\n") != std::string::npos &&
                history_empty.find("Moves   : (none)\n") != std::string::npos &&
                history_empty.find("SAN     : (none)\n") != std::string::npos &&
                history_empty.find("Command : position startpos\n") != std::string::npos &&
                history_empty.find("info string") == std::string::npos,
            "format_move_history empty mismatch; got:\n" + history_empty);

    const std::optional<koi::Move> e7e5 = koi::Move::parse_uci("e7e5");
    require(e7e5.has_value(), "expected valid e7e5 UCI move");
    const std::array<koi::Move, 2> opening_pair{*e2e4, *e7e5};
    const std::string history_moves = format_move_history(startpos, opening_pair);
    require(history_moves.find("Origin  : startpos\n") != std::string::npos &&
                history_moves.find("Plies   : 2\n") != std::string::npos &&
                history_moves.find("Moves   : e2e4 e7e5\n") != std::string::npos &&
                history_moves.find("SAN     : 1. e4 e5\n") != std::string::npos &&
                history_moves.find("Command : position startpos moves e2e4 e7e5\n") !=
                    std::string::npos,
            "format_move_history moves mismatch; got:\n" + history_moves);

    const std::string custom_fen = "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1";
    const auto custom_pos = koi::GameState::from_fen(custom_fen);
    require(custom_pos.has_value(), "custom history FEN must parse");
    const std::array<koi::Move, 1> single_e4{*e2e4};
    const std::string history_fen = format_move_history(*custom_pos, single_e4);
    require(history_fen.find("Origin  : " + custom_fen + "\n") != std::string::npos &&
                history_fen.find("Plies   : 1\n") != std::string::npos &&
                history_fen.find("SAN     : 1. e4\n") != std::string::npos &&
                history_fen.find("Command : position fen " + custom_fen + " moves e2e4\n") !=
                    std::string::npos,
            "format_move_history custom FEN mismatch; got:\n" + history_fen);

    const std::string black_fen = "4k3/4p3/8/8/8/8/4P3/4K3 b - - 0 5";
    const auto black_pos = koi::GameState::from_fen(black_fen);
    require(black_pos.has_value(), "black-to-move history FEN must parse");
    const std::array<koi::Move, 2> black_pair{*e7e5, *e2e4};
    const std::string history_black = format_move_history(*black_pos, black_pair);
    require(history_black.find("SAN     : 5... e5 6. e4\n") != std::string::npos,
            "format_move_history black-to-move SAN mismatch; got:\n" + history_black);

    const std::string pgn_empty = format_pgn(startpos, {});
    require(pgn_empty.find("[Event \"Koi Session\"]\n") != std::string::npos &&
                pgn_empty.find("[Result \"*\"]\n") != std::string::npos &&
                pgn_empty.find("[SetUp") == std::string::npos &&
                pgn_empty.ends_with("\n\n*\n") &&
                pgn_empty.find("info string") == std::string::npos,
            "format_pgn empty mismatch; got:\n" + pgn_empty);

    const auto f2f3 = koi::Move::parse_uci("f2f3");
    const auto g2g4 = koi::Move::parse_uci("g2g4");
    const auto d8h4 = koi::Move::parse_uci("d8h4");
    require(f2f3.has_value() && g2g4.has_value() && d8h4.has_value(),
            "expected valid Fool's Mate UCI fixtures");
    const std::array<koi::Move, 4> fools_moves{*f2f3, *e7e5, *g2g4, *d8h4};
    const std::string pgn_fools = format_pgn(startpos, fools_moves);
    require(pgn_fools.find("[Result \"0-1\"]\n") != std::string::npos &&
                pgn_fools.find("\n\n1. f3 e5 2. g4 Qh4# 0-1\n") != std::string::npos,
            "format_pgn Fool's Mate mismatch; got:\n" + pgn_fools);

    const std::string pgn_black = format_pgn(*black_pos, black_pair);
    require(pgn_black.find("[SetUp \"1\"]\n") != std::string::npos &&
                pgn_black.find("[FEN \"" + black_fen + "\"]\n") != std::string::npos &&
                pgn_black.find("\n\n5... e5 6. e4 *\n") != std::string::npos,
            "format_pgn custom FEN mismatch; got:\n" + pgn_black);

    const auto stalemate_pos = koi::GameState::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    require(stalemate_pos.has_value(), "stalemate FEN fixture must parse");
    const std::string pgn_stale = format_pgn(*stalemate_pos, {});
    require(pgn_stale.find("[Result \"1/2-1/2\"]\n") != std::string::npos &&
                pgn_stale.ends_with("\n\n1/2-1/2\n"),
            "format_pgn stalemate mismatch; got:\n" + pgn_stale);

    const std::string epd_start = format_epd(startpos);
    require(epd_start == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - hmvc 0; fmvn 1;\n" &&
                epd_start.find("info string") == std::string::npos,
            "format_epd startpos mismatch; got:\n" + epd_start);
    auto epd_pos = startpos;
    require(epd_pos.make_move(*e2e4) && epd_pos.make_move(*e7e5) &&
                epd_pos.make_move(*koi::Move::parse_uci("g1f3")),
            "format_epd moves must be legal");
    require(format_epd(epd_pos) ==
                "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - hmvc 1; fmvn 2;\n",
            "format_epd after e4 e5 Nf3 mismatch");

    const koi::PositionConsistencySnapshot snap = startpos.consistency_snapshot();
    const std::string pos_json = format_position_debug_json(
        7, "position startpos", snap, startpos.en_passant_square(),
        legal_move_digest(startpos.legal_moves()));
    require(pos_json.find("\"generation\":7") != std::string::npos &&
                pos_json.find("\"legal_move_count\":20") != std::string::npos &&
                pos_json.find("info string") == std::string::npos,
            "format_position_debug_json mismatch; got: " + pos_json);

    koi::HashResizeResult hash_res;
    hash_res.requested_mb = 64;
    hash_res.effective_mb = 64;
    hash_res.status = koi::HashResizeStatus::applied;
    const std::string hash_json = format_hash_resize_debug_json(hash_res);
    require(hash_json.find("\"requested_mb\":64") != std::string::npos &&
                hash_json.find("\"status\":\"applied\"") != std::string::npos,
            "format_hash_resize_debug_json mismatch; got: " + hash_json);

    koi::SearchLimits go_lim;
    go_lim.depth = 4;
    const std::string go_json = format_go_debug_json(7, startpos, go_lim, 2, false);
    require(go_json.find("\"threads\":2") != std::string::npos &&
                go_json.find("\"source\":\"search\"") != std::string::npos,
            "format_go_debug_json mismatch; got: " + go_json);

    koi::CompletionCandidate comp_cand;
    comp_cand.best_move = *e2e4;
    comp_cand.identity = koi::SearchRequestIdentity::from(startpos, 7);
    koi::CompletionValidation comp_val;
    comp_val.identity_match = true;
    comp_val.native_legal = true;
    comp_val.best_move = *e2e4;
    comp_val.disposition = koi::CompletionDisposition::emit;
    koi::SearchResult sr;
    sr.completed = true;
    sr.identity = comp_cand.identity;
    const std::string sc_json = format_search_completion_debug_json(
        7, startpos, comp_cand, comp_val, sr, "search", "go depth 4");
    const std::string bc_json = format_book_completion_debug_json(
        7, startpos, comp_cand, comp_val, *e2e4, "go depth 4");
    require(sc_json.find("\"disposition\":\"emit\"") != std::string::npos &&
                sc_json.find("\"source\":\"search\"") != std::string::npos &&
                sc_json.find("info string") == std::string::npos &&
                bc_json.find("\"source\":\"book\"") != std::string::npos &&
                bc_json.find("\"candidate\":\"e2e4\"") != std::string::npos,
            "completion debug JSON helpers mismatch");

    const std::string sm_json = format_search_move_debug_json(7, startpos, *e2e4, "search");
    const std::string sm_none =
        format_search_move_debug_json(7, startpos, std::nullopt, "tablebase");
    const std::string bm_json = format_book_move_debug_json(7, startpos, *e2e4, 3);
    require(sm_json.find("\"move\":\"e2e4\"") != std::string::npos &&
                sm_json.find("\"source\":\"search\"") != std::string::npos &&
                sm_json.find("\"after_fen\":\"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq") !=
                    std::string::npos &&
                sm_none.find("\"move\":\"0000\"") != std::string::npos &&
                sm_none.find("\"source\":\"tablebase\"") != std::string::npos &&
                bm_json.find("\"source\":\"book\"") != std::string::npos &&
                bm_json.find("\"book_depth\":3") != std::string::npos &&
                bm_json.find("\"move\":\"e2e4\"") != std::string::npos,
            "move debug JSON helpers mismatch");

    const std::vector<std::pair<koi::Move, std::uint64_t>> divide_counts{
        {*e2e4, 20},
        {*d2d4, 20},
    };
    const std::vector<std::string> divide_lines =
        format_perft_divide_lines(divide_counts, 400, 250);
    const std::vector<std::string> clamped_lines =
        format_perft_divide_lines(divide_counts, 40, 0);
    require(divide_lines.size() == 4 && divide_lines[0] == "e2e4: 20" &&
                divide_lines[1] == "d2d4: 20" && divide_lines[2] == "Nodes searched: 400" &&
                divide_lines[3] == "Time (ms): 250 | Nodes/second: 1600" &&
                clamped_lines.size() == 4 &&
                clamped_lines[3] == "Time (ms): 1 | Nodes/second: 40000",
            "format_perft_divide_lines formatting or clamp mismatch");
    for (const std::string& line : divide_lines) {
        require(line.find("info string") == std::string::npos,
                "format_perft_divide_lines must remain protocol-literal free");
    }

    const PerftSuiteReport suite_report = run_perft_suite();
    require(suite_report.passed == 6 && suite_report.total == 6 &&
                suite_report.total_nodes == 10'746'536ULL &&
                suite_report.elapsed_ms >= 1 &&
                suite_report.lines.size() == 7 &&
                suite_report.lines.front() == "PASS startpos depth 4 nodes 197281" &&
                suite_report.lines.back().starts_with("suite 6/6 passed | nodes 10746536 |"),
            "run_perft_suite summary mismatch");
    for (const std::string& line : suite_report.lines) {
        require(line.find("info string") == std::string::npos,
                "run_perft_suite must remain protocol-literal free");
    }

    const std::string bench_text = format_bench_summary(400, 250);
    const std::string bench_clamped = format_bench_summary(40, 0);
    const std::string speed_text = format_speedtest_summary(4, 256, 800, 250);
    const std::string speed_clamped = format_speedtest_summary(1, 16, 40, 0);
    require(bench_text.find("Total time (ms) : 250\nNodes searched  : 400\nNodes/second    : 1600\n") !=
                    std::string::npos &&
                bench_clamped.find("Total time (ms) : 1\nNodes searched  : 40\nNodes/second    : 40000\n") !=
                    std::string::npos &&
                speed_text.find("Threads         : 4\nHash (MB)       : 256\nTotal time (ms) : 250\nNodes searched  : 800\nNodes/second    : 3200\n") !=
                    std::string::npos &&
                speed_clamped.find("Total time (ms) : 1\nNodes searched  : 40\nNodes/second    : 40000\n") !=
                    std::string::npos,
            "format_bench_summary or format_speedtest_summary mismatch");
    const std::string bench_large = format_bench_summary(20'000'000'000'000'000ULL, 2000);
    require(bench_large.find("Nodes/second    : 10000000000000000\n") != std::string::npos,
            "format_bench_summary must compute NPS without uint64_t overflow; got:\n" +
                bench_large);

    require(format_see_result("e4d5", 100) == "SEE e4d5 : +100 cp\n" &&
                format_see_result("e2e4", 0) == "SEE e2e4 : +0 cp\n" &&
                format_see_result("d1d5", -320) == "SEE d1d5 : -320 cp\n",
            "format_see_result formatting mismatch");

    {
        koi::test::TempDirectory scratch;
        const std::filesystem::path book_file = scratch.file("cli-book.bin");
        write_book(book_file, {{koi::GameState::startpos().polyglot_key(),
                                polyglot_move("e2", "e4"), 100, 0}});
        const std::filesystem::path tb_dir = scratch.file("empty-tb");
        std::filesystem::create_directories(tb_dir);

        std::istringstream in;
        std::ostringstream out;
        std::ostringstream diag;
        auto ctrl = koi::test::make_uci_controller(in, out, diag);
        ctrl->set_initial_book_path(koi::detail::path_to_utf8(book_file));
        ctrl->set_initial_syzygy_path(koi::detail::path_to_utf8(tb_dir));
        require(out.str().empty() && diag.str().empty(),
                "set_initial_book_path and set_initial_syzygy_path must not emit unsolicited diagnostics");
        require(ctrl->run_options() == 0, "run_options must exit 0");
        const std::string printed = out.str();
        require(printed.find("OwnBook         : true (explicit: true, available: true") !=
                        std::string::npos &&
                    printed.find("cli-book.bin") != std::string::npos &&
                    printed.find("SyzygyPath      : " + koi::detail::path_to_utf8(tb_dir)) !=
                        std::string::npos &&
                    printed.find("info string") == std::string::npos,
                "options output did not reflect set_initial_book_path / set_initial_syzygy_path; got:\n" +
                    printed);
    }

    // Direct coverage for detail/uci_format_helpers.hpp.
    {
        std::string s;
        append_int(s, 0);
        s.push_back(',');
        append_int(s, -42);
        s.push_back(',');
        append_signed_int(s, 0);
        s.push_back(',');
        append_signed_int(s, 17);
        s.push_back(',');
        append_signed_int(s, -9);
        require(s == "0,-42,+0,+17,-9", "append_int / append_signed_int mismatch: " + s);

        s.clear();
        append_fixed_1(s, 12.34);
        s.push_back(',');
        append_tenths(s, 0);
        s.push_back(',');
        append_tenths(s, 125);
        s.push_back(',');
        append_tenths(s, -5);
        s.push_back(',');
        append_tenths(s, std::numeric_limits<int>::min());
        require(s == "12.3,0.0,12.5,-0.5,-214748364.8",
                "append_fixed_1 / append_tenths mismatch: " + s);

        s.clear();
        append_signed_pawns(s, 0);
        s.push_back(',');
        append_signed_pawns(s, -5);
        s.push_back(',');
        append_signed_pawns(s, 125, 8);
        s.push_back(',');
        append_signed_pawns(s, std::numeric_limits<int>::min());
        require(s == "+0.00,-0.05,   +1.25,-21474836.48",
                "append_signed_pawns mismatch: " + s);

        s.clear();
        append_left_padded(s, "abc", 6);
        s.push_back('|');
        append_left_padded(s, "abcdef", 4);
        s.push_back('|');
        append_optional(s, std::optional<int>{});
        s.push_back(',');
        append_optional(s, std::optional<int>{7});
        require(s == "abc   |abcdef|-,7", "append_left_padded / append_optional mismatch: " + s);

        const std::array<std::uint8_t, 3> raw_bytes{0x00U, 0xABU, 0xF9U};
        require(debug_hex(0x0123456789abcdefULL) == "0123456789abcdef" &&
                    debug_hex(0ULL) == "0000000000000000" &&
                    hex_bytes(raw_bytes.data(), raw_bytes.size()) == "00abf9" &&
                    hex_bytes(nullptr, 4) == "" &&
                    hex_bytes(raw_bytes.data(), 0) == "",
                "debug_hex / hex_bytes mismatch");
    }

    // Direct coverage for read_bounded_protocol_line, trim/case/parse helpers, root_ply, legal_pv_prefix.
    {
        std::istringstream stream("short\r\n1234567890overflow\nafter");
        std::string line;
        bool truncated = true;
        require(read_bounded_protocol_line(stream, line, 8, truncated) == BoundedLineRead::line &&
                    !truncated && line == "short\r",
                "bounded line reader must preserve normal lines below limit");
        require(read_bounded_protocol_line(stream, line, 8, truncated) == BoundedLineRead::line &&
                    truncated && line.size() == 8 && line == "12345678",
                "bounded line reader must truncate oversized lines and drain to newline");
        require(read_bounded_protocol_line(stream, line, 8, truncated) == BoundedLineRead::line &&
                    !truncated && line == "after",
                "bounded line reader must recover cleanly at the next line without trailing newline");
        require(read_bounded_protocol_line(stream, line, 8, truncated) == BoundedLineRead::eof,
                "bounded line reader must report eof once stream is exhausted");

        require(equals_ignore_case("Move Overhead", "mOvE oVeRhEaD") &&
                    !equals_ignore_case("Hash", "Hash2") &&
                    trim_ascii(" \t\r\nhello world\t \n") == "hello world" &&
                    trim_ascii("   \t ") == "",
                "equals_ignore_case / trim_ascii boundary mismatch");

        std::uint64_t u64 = 0;
        require(parse_uint64("0", u64) && u64 == 0ULL &&
                    parse_uint64("18446744073709551615", u64) &&
                    u64 == std::numeric_limits<std::uint64_t>::max(),
                "parse_uint64 must accept 0 and UINT64_MAX");
        for (const std::string_view bad : {"", " ", "+1", "-1", "18446744073709551616", "12a"}) {
            require(!parse_uint64(bad, u64), "parse_uint64 must reject invalid or overflowing text");
        }

        bool flag = false;
        require(parse_boolean("TrUe", flag) && flag &&
                    parse_boolean("fAlSe", flag) && !flag &&
                    !parse_boolean("1", flag) && !parse_boolean("", flag),
                "parse_boolean must accept case-insensitive true/false only");

        std::uint32_t seed = 0;
        require(parse_random_seed("0", seed) && seed == 0U &&
                    parse_random_seed("2147483647", seed) && seed == 2147483647U &&
                    !parse_random_seed("2147483648", seed) && !parse_random_seed("-1", seed),
                "parse_random_seed must enforce [0, 2147483647]");

        const koi::GameState start = koi::GameState::startpos();
        const auto black_move_10 =
            koi::GameState::from_fen("4k3/8/8/8/8/8/8/4K3 b - - 0 10");
        require(root_ply(start) == 0U && black_move_10.has_value() &&
                    root_ply(*black_move_10) == 19U,
                "root_ply must map (fullmove, side_to_move) cleanly");

        const std::vector<koi::Move> mixed_pv{
            *koi::Move::parse_uci("e2e4"),
            *koi::Move::parse_uci("e7e5"),
            *koi::Move::parse_uci("e1e8"), // illegal jump stops prefix
            *koi::Move::parse_uci("g1f3"),
        };
        const std::vector<koi::Move> prefix = legal_pv_prefix(start, mixed_pv);
        require(prefix.size() == 2 && prefix[0].uci() == "e2e4" && prefix[1].uci() == "e7e5",
                "legal_pv_prefix must truncate cleanly at the first illegal move");
        const std::vector<koi::Move> sub_prefix =
            legal_pv_prefix(start, std::span<const koi::Move>{mixed_pv}.first(1));
        require(sub_prefix.size() == 1 && sub_prefix[0].uci() == "e2e4",
                "legal_pv_prefix must honor sub-span slices");

        // Direct coverage for overflow-safe compute_nps, XBoard parsers, parse_setoption, and CLI positions.
        constexpr std::uint64_t kMaxU64 = std::numeric_limits<std::uint64_t>::max();
        require(koi::detail::compute_nps(42ULL, 0) == 42000ULL &&
                    koi::detail::compute_nps(42ULL, -5) == 42000ULL &&
                    koi::detail::compute_nps(0ULL, 100) == 0ULL &&
                    koi::detail::compute_nps(123456ULL, 500) == 246912ULL &&
                    koi::detail::compute_nps(kMaxU64, 1) == kMaxU64 &&
                    koi::detail::compute_nps(kMaxU64, 1000) == kMaxU64 &&
                    koi::detail::compute_nps(kMaxU64, 2000) == (kMaxU64 / 2ULL),
                "compute_nps must clamp non-positive elapsed ms and avoid uint64 overflow");

        std::chrono::milliseconds xb_ms{};
        require(parse_xboard_seconds("1.2344", xb_ms) && xb_ms.count() == 1234 &&
                    parse_xboard_seconds("1.2345", xb_ms) && xb_ms.count() == 1235 &&
                    parse_xboard_seconds("0.9995", xb_ms) && xb_ms.count() == 1000 &&
                    parse_xboard_seconds(".5", xb_ms) && xb_ms.count() == 500 &&
                    parse_xboard_seconds("86400000", xb_ms) && xb_ms.count() == 86400000000LL,
                "parse_xboard_seconds must parse fractional rounding and upper boundary");
        for (const std::string_view bad :
             {"", ".", "1.2.3", "-1", "1a", "86400001", "86400000.001"}) {
            require(!parse_xboard_seconds(bad, xb_ms),
                    "parse_xboard_seconds must reject malformed or out-of-range inputs");
        }

        require(parse_xboard_level_time("5", xb_ms) && xb_ms.count() == 300000 &&
                    parse_xboard_level_time("0:30", xb_ms) && xb_ms.count() == 30000 &&
                    parse_xboard_level_time("1440:59", xb_ms) && xb_ms.count() == 86459000,
                "parse_xboard_level_time must accept mm and mm:ss within bounds");
        for (const std::string_view bad : {"", "1441", "5:60", "5:", ":30", "1:2:3", "-1"}) {
            require(!parse_xboard_level_time(bad, xb_ms),
                    "parse_xboard_level_time must reject malformed or out-of-range inputs");
        }

        const auto opt_missing = parse_setoption(split_ascii_tokens("name"));
        const auto opt_wrong = parse_setoption(split_ascii_tokens("option Hash value 64"));
        const auto opt_button = parse_setoption(split_ascii_tokens("name Clear Hash"));
        const auto opt_multi =
            parse_setoption(split_ascii_tokens("name Eval File value C:/my nets/koi.nnue"));
        const auto opt_empty_val = parse_setoption(split_ascii_tokens("name SyzygyPath value"));
        require(!opt_missing.has_value() && !opt_wrong.has_value() &&
                    opt_button.has_value() && opt_button->name == "Clear Hash" &&
                    opt_button->value.empty() &&
                    opt_multi.has_value() && opt_multi->name == "Eval File" &&
                    opt_multi->value == "C:/my nets/koi.nnue" &&
                    opt_empty_val.has_value() && opt_empty_val->name == "SyzygyPath" &&
                    opt_empty_val->value.empty(),
                "parse_setoption must handle buttons, multi-word names/values, and empty values");

        std::string parse_err;
        const auto empty_cli = parse_cli_position_with_history("", parse_err);
        require(empty_cli.has_value() && empty_cli->moves.empty() && parse_err.empty(),
                "empty CLI position spec must default to startpos");
        const auto four_field_san = parse_cli_position_with_history(
            "4k3/8/8/8/8/8/4P3/4K3 w - - moves e4 Ke7", parse_err);
        require(four_field_san.has_value() && four_field_san->moves.size() == 2 &&
                    four_field_san->moves[0].uci() == "e2e4" &&
                    four_field_san->moves[1].uci() == "e8e7",
                "parse_cli_position_with_history must accept 4-field FEN + SAN moves");
        const auto illegal_cli = parse_cli_position_with_history("startpos moves e2e5", parse_err);
        require(!illegal_cli.has_value() && parse_err.find("e2e5") != std::string::npos,
                "illegal CLI move must report the offending move token");
        const auto bad_fen_cli = parse_cli_position_with_history("fen invalid", parse_err);
        require(!bad_fen_cli.has_value() && parse_err.find("invalid") != std::string::npos,
                "invalid CLI FEN must report the offending FEN");
    }
}

void test_utf8_uci_asset_paths_and_book_completion_idle_state() {
    koi::test::TempDirectory temp;
    const auto to_utf8 = [](const std::filesystem::path& path) {
        const std::u8string u8 = path.u8string();
        return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
    };
    const std::filesystem::path unicode_dir =
        temp.path() / std::filesystem::path(std::u8string_view(u8"caf\u00e9-\u03b1\u03b2"));
    std::filesystem::create_directories(unicode_dir);

    const std::filesystem::path unicode_net = unicode_dir / "koi-v10.nnue";
    const auto encoded_net = koi::NnueLoader::serialize(koi::test::synthetic_network_v10());
    require(encoded_net.has_value(), "synthetic v10 network must serialize");
    {
        std::ofstream out(unicode_net, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(encoded_net->data()),
                  static_cast<std::streamsize>(encoded_net->size()));
    }

    const std::filesystem::path unicode_book = unicode_dir / "book.bin";
    const koi::GameState start = koi::GameState::startpos();
    write_book(unicode_book, {
        {start.polyglot_key(), polyglot_move("e2", "e4"), 100, 0},
    });

    const std::filesystem::path unicode_log = unicode_dir / "debug.log";
    const std::filesystem::path auto_syzygy_dir = temp.path() / "syzygy";
    std::filesystem::create_directories(auto_syzygy_dir);
    {
        std::ofstream tb(auto_syzygy_dir / "KQvK.rtbw", std::ios::binary | std::ios::trunc);
        const std::array<unsigned char, 272> payload{0x71, 0xE8, 0x23, 0x5D, 0x01};
        tb.write(reinterpret_cast<const char*>(payload.data()),
                 static_cast<std::streamsize>(payload.size()));
    }

    const std::string transcript =
        "setoption name EvalFile value " + to_utf8(unicode_net) + "\n"
        "setoption name BookFile value " + to_utf8(unicode_book) + "\n"
        "setoption name OwnBook value true\n"
        "setoption name DebugFile value " + to_utf8(unicode_log) + "\n"
        "setoption name DebugFile value " + to_utf8(unicode_log) + "\n"
        "setoption name Debug value true\n"
        "position startpos\n"
        "go depth 2\n"
        "isready\n"
        "quit\n";

    std::istringstream input(transcript);
    std::ostringstream output;
    std::ostringstream diagnostics;
    koi::UciController controller(
        input, output, diagnostics,
        koi::SearchService(std::make_shared<koi::test::MaterialEvaluator>(), {}, 1), temp.path());
    const int exit_code = controller.run();
    const std::string text = output.str();
    require(exit_code == 0 && diagnostics.str().empty(),
            "UTF-8 UCI asset transcript must exit cleanly without diagnostics");
    require(text.find("info string NNUE enabled from ") != std::string::npos &&
                text.find("EvalFile rejected") == std::string::npos,
            "UTF-8 EvalFile path must load NNUE cleanly; got:\n" + text);
    require(text.find("info string book move e2e4") != std::string::npos &&
                text.find("bestmove e2e4\n") != std::string::npos,
            "UTF-8 BookFile path must serve book moves cleanly; got:\n" + text);
    require(text.find("info string syzygy detected:") != std::string::npos,
            "auto-Syzygy must load on isready after book completion returns controller to Idle; got:\n" +
                text);
    require(std::filesystem::exists(unicode_log),
            "UTF-8 DebugFile path must create debug log at exact Unicode path");
}

void test_xboard_time_and_otim_assign_engine_and_opponent_clocks() {
    koi::test::TempDirectory temp;
    const std::filesystem::path log_path = temp.file("xboard-clocks.log");
    const auto to_utf8 = [](const std::filesystem::path& path) {
        const std::u8string u8 = path.u8string();
        return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
    };
    const std::string transcript =
        "xboard\n"
        "protover 2\n"
        "option OwnBook=false\n"
        "option DebugFile=" + to_utf8(log_path) + "\n"
        "option Debug=true\n"
        "new\n"
        "sd 1\n"
        "time 12000\n"
        "otim 4500\n"
        "usermove e2e4\n"
        "ping 1\n"
        "force\n"
        "setboard rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2\n"
        "time 7000\n"
        "otim 3000\n"
        "go\n"
        "ping 2\n"
        "quit\n";
    const ControllerResult result = run_controller(transcript);
    require(result.exit_code == 0 && result.diagnostics.empty(),
            "XBoard clock assignment session must exit cleanly");
    require(result.output.find("pong 1") != std::string::npos &&
                result.output.find("pong 2") != std::string::npos,
            "XBoard clock assignment session must finish both searches");

    std::ifstream log_stream(log_path);
    const std::string log_text((std::istreambuf_iterator<char>(log_stream)),
                               std::istreambuf_iterator<char>());
    require(log_text.find("wtime_ms=45000,btime_ms=120000") != std::string::npos,
            "XBoard time/otim before usermove must assign time to engine (Black) and otim to opponent (White); log:\n" +
                log_text);
    require(log_text.find("wtime_ms=70000,btime_ms=30000") != std::string::npos,
            "XBoard time/otim before go must assign time to engine (White) and otim to opponent (Black); log:\n" +
                log_text);
}

void test_bootstrap_hash_materialization_utf8_initial_paths_and_relative_syzygy_noop() {
    const auto make_capped_policy = [] {
        koi::HashMemoryPolicy policy;
        policy.memory_provider = [] {
            return koi::HashMemorySnapshot{
                128ULL * 1024ULL * 1024ULL,
                96ULL * 1024ULL * 1024ULL,
                16ULL * 1024ULL * 1024ULL};
        };
        return policy;
    };

    // 1. Explicit `setoption name Hash value 512` before `isready` must not be
    // treated as a no-op while the table is still at its 1 MB bootstrap size.
    {
        std::istringstream input(
            "setoption name Hash value 512\n"
            "options\n"
            "quit\n");
        std::ostringstream output;
        std::ostringstream diagnostics;
        UciController controller(
            input, output, diagnostics,
            koi::SearchService{std::make_shared<koi::test::MaterialEvaluator>(),
                               make_capped_policy(), 1});
        require(controller.run() == 0 && diagnostics.str().empty(),
                "explicit default Hash before isready must exit cleanly");
        const std::string text = output.str();
        require(text.find("info string hash requested 512 MB effective ") != std::string::npos,
                "explicit Hash=512 on 1 MB bootstrap table must perform resize; got:\n" + text);
        require(text.find("Hash            : 512 MB") == std::string::npos,
                "capped Hash=512 must report effective size rather than 512 MB; got:\n" + text);
    }

    // 2. Deferred `isready` materialization must update hash_mb_ to effective_mb.
    {
        std::istringstream input(
            "isready\n"
            "options\n"
            "quit\n");
        std::ostringstream output;
        std::ostringstream diagnostics;
        UciController controller(
            input, output, diagnostics,
            koi::SearchService{std::make_shared<koi::test::MaterialEvaluator>(),
                               make_capped_policy(), 1});
        require(controller.run() == 0 && diagnostics.str().empty(),
                "capped deferred isready hash materialization must exit cleanly");
        const std::string text = output.str();
        require(text.find("readyok\n") != std::string::npos &&
                    text.find("Hash            : 512 MB") == std::string::npos,
                "deferred isready materialization must record capped effective Hash; got:\n" + text);
    }

    // 3. UTF-8 set_initial_book_path & set_initial_syzygy_path.
    {
        koi::test::TempDirectory temp;
        const auto to_utf8 = [](const std::filesystem::path& path) {
            const std::u8string u8 = path.u8string();
            return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
        };
        const std::filesystem::path unicode_dir =
            temp.path() / std::filesystem::path(std::u8string_view(u8"caf\u00e9-\u03b1\u03b2"));
        std::filesystem::create_directories(unicode_dir);
        const std::filesystem::path unicode_book = unicode_dir / "book.bin";
        write_book(unicode_book, {
            {koi::GameState::startpos().polyglot_key(), polyglot_move("e2", "e4"), 100, 0},
        });
        const std::filesystem::path unicode_tb = unicode_dir / "tb";
        std::filesystem::create_directories(unicode_tb);

        std::istringstream input;
        std::ostringstream output;
        std::ostringstream diagnostics;
        auto controller = koi::test::make_uci_controller(input, output, diagnostics);
        controller->set_initial_book_path(to_utf8(unicode_book));
        controller->set_initial_syzygy_path(to_utf8(unicode_tb));
        require(controller->run_options() == 0 && diagnostics.str().empty(),
                "UTF-8 initial book/syzygy paths must run options cleanly");
        const std::string printed = output.str();
        require(printed.find("OwnBook         : true (explicit: true, available: true") !=
                        std::string::npos &&
                    printed.find(to_utf8(unicode_book)) != std::string::npos &&
                    printed.find("SyzygyPath      : " + to_utf8(unicode_tb)) != std::string::npos,
                "UTF-8 initial book/syzygy paths must remain available and intact; got:\n" + printed);
    }

    // 4. Re-applying an unchanged relative SyzygyPath must not abort an active search.
    {
        koi::test::TempDirectory temp;
        std::filesystem::create_directories(temp.path() / "rel-tb");
        GatedInputBuffer input(
            "setoption name Hash value 1\n"
            "setoption name SyzygyPath value rel-tb\n"
            "position startpos\n"
            "go infinite\n",
            "setoption name SyzygyPath value rel-tb\n"
            "stop\n"
            "quit\n");
        std::istream input_stream(&input);
        ReleaseOnDepthBuffer output_buffer(input, 1);
        std::ostream output(&output_buffer);
        std::ostringstream diagnostics;
        int exit_code = -1;
        std::thread controller_thread([&] {
            UciController controller(
                input_stream, output, diagnostics,
                koi::SearchService{std::make_shared<koi::test::MaterialEvaluator>(), {}, 1},
                temp.path());
            exit_code = controller.run();
        });
        const bool marker_seen = input.wait_for_marker(std::chrono::seconds(5));
        if (!marker_seen) {
            input.release();
        }
        controller_thread.join();

        const std::vector<std::string> lines = output_lines(output_buffer.str());
        const std::vector<std::string> bestmoves = lines_starting_with(lines, "bestmove ");
        const std::vector<std::string> syzygy_infos =
            lines_starting_with(lines, "info string Syzygy:");
        require(marker_seen && exit_code == 0 && diagnostics.str().empty(),
                "re-applying relative SyzygyPath during search must stay clean");
        require(bestmoves.size() == 1 && syzygy_infos.size() == 1,
                "re-applying unchanged relative SyzygyPath must keep active search alive and avoid duplicate diagnostics; got:\n" +
                    output_buffer.str());
    }
}

void test_xboard_multimove_without_ping_evalfile_reapply_after_hce_and_readyok_reap() {
    // 1. Multi-move XBoard game without intervening `ping`, including an option
    //    change between moves, `remove` (two plies), and `force` + `undo`.
    {
        class ReleaseOnXboardMoveCountBuffer final : public std::stringbuf {
        public:
            ReleaseOnXboardMoveCountBuffer(StagedGatedInputBuffer& input, std::size_t expected)
                : input_(input), expected_(expected) {}

            int sync() override {
                const std::size_t seen =
                    lines_starting_with(output_lines(str()), "move ").size();
                while (released_ < seen && released_ < expected_) {
                    ++released_;
                    input_.release_stage();
                }
                return std::stringbuf::sync();
            }

        private:
            StagedGatedInputBuffer& input_;
            std::size_t expected_;
            std::size_t released_ = 0;
        };

        StagedGatedInputBuffer input({
            "xboard\n"
            "protover 2\n"
            "new\n"
            "option OwnBook=false\n"
            "sd 1\n"
            "usermove e2e4\n",
            "option Hash=16\n"
            "usermove g1f3\n",
            "remove\n"
            "usermove d2d4\n",
            "force\n"
            "undo\n"
            "uci\n"
            "fen\n"
            "quit\n",
        });
        std::istream input_stream(&input);
        ReleaseOnXboardMoveCountBuffer output_buffer(input, 3);
        std::ostream output(&output_buffer);
        std::ostringstream diagnostics;
        int exit_code = -1;
        std::thread controller_thread([&] {
            UciController controller(
                input_stream, output, diagnostics,
                koi::SearchService{std::make_shared<koi::test::MaterialEvaluator>(), {}, 1});
            exit_code = controller.run();
        });
        const bool all_moves_seen =
            input.wait_for_release_count(4, std::chrono::seconds(10));
        if (!all_moves_seen) {
            input.release_all();
        }
        controller_thread.join();

        const std::string text = output_buffer.str();
        const std::vector<std::string> lines = output_lines(text);
        const std::vector<std::string> moves = lines_starting_with(lines, "move ");
        require(all_moves_seen && exit_code == 0 && diagnostics.str().empty(),
                "multi-move XBoard game without ping must finish cleanly; got:\n" + text);
        require(text.find("Illegal move:") == std::string::npos,
                "multi-move XBoard game must apply pending engine moves before usermove/remove/force; got:\n" +
                    text);
        require(moves.size() == 3,
                "expected 3 engine moves across usermove/remove/usermove; got:\n" + text);
        koi::GameState expected = koi::GameState::startpos();
        require(expected.make_move(*koi::Move::parse_uci("e2e4")), "e2e4 must be legal");
        const auto b1 = koi::Move::parse_uci(moves[0].substr(5));
        require(b1.has_value() && expected.make_move(*b1),
                "first XBoard reply must be legal; got " + moves[0]);
        koi::GameState after_nf3 = expected;
        require(after_nf3.make_move(*koi::Move::parse_uci("g1f3")), "g1f3 must be legal");
        const auto b2 = koi::Move::parse_uci(moves[1].substr(5));
        require(b2.has_value() && after_nf3.is_legal(*b2),
                "second XBoard reply after option Hash + usermove g1f3 must be legal; got " + moves[1]);
        // `remove` rewinds both b2 and g1f3; then `d2d4` + `b3`, followed by
        // `force` + `undo` which rewinds only `b3`, leaving Black to move after `d2d4`.
        require(expected.make_move(*koi::Move::parse_uci("d2d4")), "d2d4 must be legal after remove");
        const auto b3 = koi::Move::parse_uci(moves[2].substr(5));
        require(b3.has_value() && expected.is_legal(*b3),
                "third XBoard reply after remove + d2d4 must be legal; got " + moves[2]);
        require(text.find(expected.fen()) != std::string::npos,
                "force + undo after third reply must leave exact post-d2d4 FEN '" + expected.fen() +
                    "'; got:\n" + text);
    }

    // 2. Re-sending the same EvalFile path after switching to EvalMode=hce
    //    must reload NNUE instead of being treated as an unchanged no-op.
    {
        koi::test::TempDirectory temp;
        const std::filesystem::path net_path = temp.file("reapply-v10.nnue");
        const auto serialized =
            koi::NnueLoader::serialize(koi::test::synthetic_network_v10(64, 16));
        require(serialized.has_value(), "synthetic v10 fixture serialize must succeed");
        {
            std::ofstream out(net_path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(serialized->data()),
                      static_cast<std::streamsize>(serialized->size()));
            require(static_cast<bool>(out), "synthetic v10 fixture file write must succeed");
        }
        const std::u8string u8 = net_path.u8string();
        const std::string net_utf8(reinterpret_cast<const char*>(u8.data()), u8.size());

        const std::string transcript =
            "uci\n"
            "setoption name EvalFile value " + net_utf8 + "\n"
            "setoption name EvalMode value hce\n"
            "setoption name EvalFile value " + net_utf8 + "\n"
            "options\n"
            "quit\n";
        const ControllerResult result = run_controller(transcript);
        require(result.exit_code == 0 && result.diagnostics.empty(),
                "EvalFile -> EvalMode hce -> same EvalFile must stay clean");
        const std::size_t hce_pos = result.output.find("info string evaluator hce");
        require(hce_pos != std::string::npos,
                "EvalMode hce transition must be announced; got:\n" + result.output);
        require(result.output.find("info string evaluator nnue", hce_pos) != std::string::npos &&
                    result.output.find("Evaluator       : NNUE") != std::string::npos,
                "re-sending the same EvalFile after EvalMode=hce must restore NNUE; got:\n" +
                    result.output);
    }

    // 3. Deferred `isready` hash materialization must still run after a natural
    //    `go depth 1` completion that was not followed by `stop` or `wait`.
    {
        koi::HashMemoryPolicy capped_policy;
        capped_policy.memory_provider = [] {
            return koi::HashMemorySnapshot{
                128ULL * 1024ULL * 1024ULL,
                96ULL * 1024ULL * 1024ULL,
                16ULL * 1024ULL * 1024ULL};
        };

        GatedInputBuffer input(
            "position startpos\n"
            "go depth 1\n",
            "isready\n"
            "options\n"
            "quit\n");
        std::istream input_stream(&input);
        ReleaseOnSubstringBuffer output_buffer(input, "bestmove ");
        std::ostream output(&output_buffer);
        std::ostringstream diagnostics;
        int exit_code = -1;
        std::thread controller_thread([&] {
            UciController controller(
                input_stream, output, diagnostics,
                koi::SearchService{std::make_shared<koi::test::MaterialEvaluator>(),
                                   capped_policy, 1});
            exit_code = controller.run();
        });
        const bool bestmove_seen = input.wait_for_marker(std::chrono::seconds(5));
        if (!bestmove_seen) {
            input.release();
        }
        controller_thread.join();

        const std::string text = output_buffer.str();
        require(bestmove_seen && exit_code == 0 && diagnostics.str().empty(),
                "post-search isready hash materialization must exit cleanly; got:\n" + text);
        require(text.find("readyok\n") != std::string::npos &&
                    text.find("Hash            : 512 MB") == std::string::npos,
                "isready after natural search completion must reap the completed search and materialize/cap bootstrap hash; got:\n" +
                    text);
    }
}

void test_auto_syzygy_load_after_interrupted_perft_and_ponderhit_infinite_wait() {
    // 1. `go perft` must not trigger auto-Syzygy loading, while a subsequent
    //    `go` that interrupts an active `perft` (with no intervening `stop` or
    //    `isready`) must load auto-detected Syzygy after stopping `perft`.
    {
        koi::test::TempDirectory temp;
        const std::filesystem::path syzygy_dir = temp.path() / "syzygy";
        std::filesystem::create_directories(syzygy_dir);
        {
            std::ofstream tb(syzygy_dir / "KQvK.rtbw", std::ios::binary);
            const std::array<unsigned char, 272> payload{0x71, 0xE8, 0x23, 0x5D, 0x01};
            tb.write(reinterpret_cast<const char*>(payload.data()),
                     static_cast<std::streamsize>(payload.size()));
        }

        // First verify `go perft 1` alone does not load auto-detected Syzygy.
        {
            std::istringstream input("position startpos\ngo perft 1\nwait\nquit\n");
            std::ostringstream output;
            std::ostringstream diagnostics;
            koi::UciController controller(
                input, output, diagnostics,
                koi::SearchService(std::make_shared<koi::test::MaterialEvaluator>(), {}, 1), temp.path());
            require(controller.run() == 0 && diagnostics.str().empty(),
                    "go perft 1 session must exit cleanly");
            const std::string text = output.str();
            require(text.find("info string syzygy detected:") == std::string::npos,
                    "go perft must not trigger lazy auto-Syzygy loading; got:\n" + text);
        }

        // Next interrupt a long `perft` directly with `go depth 1` (no `stop`/`isready`).
        {
            std::istringstream input("position startpos\ngo perft 6\ngo depth 1\nwait\nquit\n");
            std::ostringstream output;
            std::ostringstream diagnostics;
            koi::UciController controller(
                input, output, diagnostics,
                koi::SearchService(std::make_shared<koi::test::MaterialEvaluator>(), {}, 1), temp.path());
            require(controller.run() == 0 && diagnostics.str().empty(),
                    "go depth 1 interrupting perft must exit cleanly");
            const std::string text = output.str();
            require(text.find("info string syzygy detected:") != std::string::npos,
                    "go interrupting active perft must load auto-detected Syzygy after stopping perft; got:\n" +
                        text);
            require(text.find("bestmove ") != std::string::npos,
                    "go interrupting active perft must still produce a bestmove; got:\n" + text);
        }
    }

    // 2. `go ponder infinite` -> `ponderhit` must keep `active_search_unbounded_`
    //    true so `wait` refuses cleanly instead of deadlocking.
    {
        const ControllerResult result = run_controller(
            "position startpos\n"
            "go ponder infinite\n"
            "ponderhit\n"
            "wait\n"
            "stop\n"
            "quit\n");
        require(result.exit_code == 0 && result.diagnostics.empty(),
                "ponder infinite -> ponderhit -> wait -> stop must exit cleanly");
        require(result.output.find("info string wait ignored: active search has no finite limit") !=
                    std::string::npos,
                "ponderhit on `go ponder infinite` must remain marked unbounded; got:\n" +
                    result.output);
        std::size_t bestmove_count = 0;
        std::istringstream lines(result.output);
        std::string line;
        while (std::getline(lines, line)) {
            if (line.starts_with("bestmove ")) {
                ++bestmove_count;
            }
        }
        require(bestmove_count == 1,
                "ponder infinite -> ponderhit -> stop must emit exactly one bestmove; got:\n" +
                    result.output);
    }
}

void test_syzygy_probe_limit_preserves_lazy_auto_discovery() {
    koi::test::TempDirectory temp;
    const std::filesystem::path syzygy_dir = temp.path() / "syzygy";
    std::filesystem::create_directories(syzygy_dir);
    {
        std::ofstream tb(syzygy_dir / "KQvK.rtbw", std::ios::binary);
        const std::array<unsigned char, 272> payload{0x71, 0xE8, 0x23, 0x5D, 0x01};
        tb.write(reinterpret_cast<const char*>(payload.data()),
                 static_cast<std::streamsize>(payload.size()));
    }

    // 1. Setting SyzygyProbeLimit before an explicit empty SyzygyPath must not
    //    prematurely load the auto-detected directory.
    {
        std::istringstream input(
            "setoption name SyzygyProbeLimit value 6\n"
            "setoption name SyzygyPath value\n"
            "isready\n"
            "quit\n");
        std::ostringstream output;
        std::ostringstream diagnostics;
        koi::UciController controller(
            input, output, diagnostics,
            koi::SearchService(std::make_shared<koi::test::MaterialEvaluator>(), {}, 1), temp.path());
        require(controller.run() == 0 && diagnostics.str().empty(),
                "SyzygyProbeLimit followed by empty SyzygyPath must exit cleanly");
        const std::string text = output.str();
        require(text.find("info string syzygy detected:") == std::string::npos &&
                    text.find("info string Syzygy:") == std::string::npos,
                "SyzygyProbeLimit before empty SyzygyPath must not load auto-detected tables; got:\n" +
                    text);
    }

    // 2. Setting SyzygyProbeLimit before isready must defer auto-Syzygy loading
    //    until isready and emit the Syzygy load diagnostic only once.
    {
        std::istringstream input(
            "setoption name SyzygyProbeLimit value 6\n"
            "isready\n"
            "quit\n");
        std::ostringstream output;
        std::ostringstream diagnostics;
        koi::UciController controller(
            input, output, diagnostics,
            koi::SearchService(std::make_shared<koi::test::MaterialEvaluator>(), {}, 1), temp.path());
        require(controller.run() == 0 && diagnostics.str().empty(),
                "SyzygyProbeLimit before isready must exit cleanly");
        const std::string text = output.str();
        const std::size_t first_detected = text.find("info string syzygy detected:");
        const std::size_t first_status = text.find("info string Syzygy:");
        const std::size_t second_status = first_status == std::string::npos
            ? std::string::npos
            : text.find("info string Syzygy:", first_status + 1);
        require(first_detected != std::string::npos && first_status != std::string::npos &&
                    first_detected < first_status && second_status == std::string::npos,
                "SyzygyProbeLimit before isready must load auto-detected Syzygy exactly once after detection; got:\n" +
                    text);
    }
}

void test_explicit_syzygy_path_clears_auto_detected_flag() {
    koi::test::TempDirectory temp;
    const std::filesystem::path syzygy_dir = temp.path() / "syzygy";
    std::filesystem::create_directories(syzygy_dir);
    {
        std::ofstream tb(syzygy_dir / "KQvK.rtbw", std::ios::binary);
        const std::array<unsigned char, 272> payload{0x71, 0xE8, 0x23, 0x5D, 0x01};
        tb.write(reinterpret_cast<const char*>(payload.data()),
                 static_cast<std::streamsize>(payload.size()));
    }

    // 1. Explicitly clearing SyzygyPath must report <none> with auto: false.
    {
        std::istringstream input(
            "options\n"
            "setoption name SyzygyPath value\n"
            "options\n"
            "quit\n");
        std::ostringstream output;
        std::ostringstream diagnostics;
        koi::UciController controller(
            input, output, diagnostics,
            koi::SearchService(std::make_shared<koi::test::MaterialEvaluator>(), {}, 1), temp.path());
        require(controller.run() == 0 && diagnostics.str().empty(),
                "clearing auto-detected SyzygyPath must exit cleanly");
        const std::string text = output.str();
        require(text.find("(auto: true,") != std::string::npos &&
                    text.find("SyzygyPath      : <none> (auto: false,") != std::string::npos,
                "clearing an auto-detected SyzygyPath must report auto: false in options; got:\n" +
                    text);
    }

    // 2. Explicitly setting SyzygyPath to the same relative path must take
    //    explicit ownership (auto: false) and load it without an auto banner.
    {
        std::istringstream input(
            "setoption name SyzygyPath value syzygy\n"
            "options\n"
            "isready\n"
            "quit\n");
        std::ostringstream output;
        std::ostringstream diagnostics;
        koi::UciController controller(
            input, output, diagnostics,
            koi::SearchService(std::make_shared<koi::test::MaterialEvaluator>(), {}, 1), temp.path());
        require(controller.run() == 0 && diagnostics.str().empty(),
                "explicitly setting the auto-detected SyzygyPath must exit cleanly");
        const std::string text = output.str();
        require(text.find("info string syzygy detected:") == std::string::npos &&
                    text.find("(auto: false,") != std::string::npos &&
                    text.find("info string Syzygy:") != std::string::npos,
                "explicit SyzygyPath matching the auto-detected path must report auto: false and load once; got:\n" +
                    text);
    }
}

void test_xboard_result_stops_active_search_and_infinite_nodes_wait_completes() {
    // 1. XBoard `result` ends the game and must immediately stop and suppress
    //    any active search or analysis without emitting a late `move`.
    {
        const ControllerResult search_res = run_controller(
            "xboard\n"
            "sd 64\n"
            "go\n"
            "result 1/2-1/2 {Agreement}\n"
            "ping 7\n"
            "quit\n");
        require(search_res.exit_code == 0 && search_res.diagnostics.empty(),
                "XBoard result during active search must shut down cleanly");
        const std::vector<std::string> lines = output_lines(search_res.output);
        require(lines_starting_with(lines, "pong 7").size() == 1,
                "XBoard ping after result must reply pong 7; got:\n" + search_res.output);
        require(lines_starting_with(lines, "move ").empty(),
                "XBoard result must suppress any late move from the stopped search; got:\n" +
                    search_res.output);
    }
    {
        const ControllerResult analyze_res = run_controller(
            "xboard\n"
            "analyze\n"
            "result 1-0 {White mates}\n"
            "ping 8\n"
            "quit\n");
        require(analyze_res.exit_code == 0 && analyze_res.diagnostics.empty(),
                "XBoard result during analyze mode must shut down cleanly");
        const std::vector<std::string> lines = output_lines(analyze_res.output);
        require(lines_starting_with(lines, "pong 8").size() == 1,
                "XBoard ping after result in analyze mode must reply pong 8; got:\n" +
                    analyze_res.output);
        require(lines_starting_with(lines, "move ").empty(),
                "XBoard result during analyze mode must never emit a move; got:\n" +
                    analyze_res.output);
    }

    // 2. `go infinite nodes N` has a finite node limit, so `wait` must wait for
    //    its natural completion rather than rejecting it as unbounded.
    {
        const ControllerResult result = run_controller(
            "position startpos\n"
            "go infinite nodes 100\n"
            "wait\n"
            "quit\n");
        require(result.exit_code == 0 && result.diagnostics.empty(),
                "go infinite nodes 100 -> wait must shut down cleanly");
        require(result.output.find("wait ignored") == std::string::npos,
                "wait must accept finite node-capped go infinite searches; got:\n" + result.output);
        const std::vector<std::string> bestmoves =
            lines_starting_with(output_lines(result.output), "bestmove ");
        require(bestmoves.size() == 1 && is_legal_move(Position{}, first_bestmove_move(bestmoves[0])),
                "go infinite nodes 100 -> wait must produce exactly one legal bestmove; got:\n" +
                    result.output);
    }

    // 3. `go ponder infinite nodes N` -> `ponderhit` -> `wait` converts to a
    //    finite node-capped search and must likewise complete via `wait`.
    {
        const ControllerResult result = run_controller(
            "position startpos\n"
            "go ponder infinite nodes 100\n"
            "ponderhit\n"
            "wait\n"
            "quit\n");
        require(result.exit_code == 0 && result.diagnostics.empty(),
                "go ponder infinite nodes 100 -> ponderhit -> wait must shut down cleanly");
        require(result.output.find("wait ignored") == std::string::npos,
                "wait after ponderhit on node-capped infinite ponder must not be ignored; got:\n" +
                    result.output);
        const std::vector<std::string> bestmoves =
            lines_starting_with(output_lines(result.output), "bestmove ");
        require(bestmoves.size() == 1 && is_legal_move(Position{}, first_bestmove_move(bestmoves[0])),
                "go ponder infinite nodes 100 -> ponderhit -> wait must emit one legal bestmove; got:\n" +
                    result.output);
    }
}

void test_ponderhit_terminal_infinite_and_fast_completion_preserve_controller_state() {
    // 1. A terminal `go ponder infinite` converted via `ponderhit` must remain
    //    parked in infinite mode until `stop` so `wait` sees the unbounded
    //    active search BEFORE `bestmove 0000` is emitted on `stop`.
    {
        const ControllerResult result = run_controller(
            "position fen 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1\n"
            "go ponder infinite\n"
            "isready\n"
            "ponderhit\n"
            "wait\n"
            "stop\n"
            "quit\n");
        require(result.exit_code == 0 && result.diagnostics.empty(),
                "terminal ponder infinite -> ponderhit -> wait -> stop must shut down cleanly");
        const std::vector<std::string> lines = output_lines(result.output);
        const std::size_t wait_idx =
            line_index(lines, "info string wait ignored: active search has no finite limit");
        const std::size_t bestmove_idx = line_index(lines, "bestmove 0000");
        const std::vector<std::string> bestmoves = lines_starting_with(lines, "bestmove ");
        require(bestmoves.size() == 1 && wait_idx != std::numeric_limits<std::size_t>::max() &&
                    bestmove_idx != std::numeric_limits<std::size_t>::max() &&
                    wait_idx < bestmove_idx,
                "terminal ponder infinite -> ponderhit must keep waiting until stop so wait "
                "reports unbounded before bestmove 0000; got:\n" +
                    result.output);
    }

    // 2. Depth-satisfied `go ponder depth 1` -> `ponderhit` triggers an
    //    immediate completion race; committing the controller state before
    //    waking the worker keeps subsequent `wait` and `isready` clean.
    for (int round = 0; round < 6; ++round) {
        GatedInputBuffer input(
            "position startpos\n"
            "go ponder depth 1\n",
            "ponderhit\n"
            "wait\n"
            "isready\n"
            "quit\n");
        std::istream input_stream(&input);
        ReleaseOnDepthBuffer output_buffer(input, 1);
        std::ostream output(&output_buffer);
        std::ostringstream diagnostics;
        int exit_code = -1;
        std::thread controller_thread([&] {
            auto controller_holder = koi::test::make_uci_controller(input_stream, output, diagnostics);
            exit_code = controller_holder->run();
        });
        const bool marker_seen = input.wait_for_marker(std::chrono::seconds(5));
        if (!marker_seen) {
            input.release();
        }
        controller_thread.join();

        const std::string text = output_buffer.str();
        const std::vector<std::string> lines = output_lines(text);
        const std::vector<std::string> bestmoves = lines_starting_with(lines, "bestmove ");
        require(marker_seen && exit_code == 0 && diagnostics.str().empty(),
                "depth-satisfied ponderhit -> wait -> isready must complete cleanly");
        require(text.find("wait ignored") == std::string::npos,
                "wait after depth-satisfied ponderhit must not report unbounded; got:\n" + text);
        require(bestmoves.size() == 1 && is_legal_move(Position{}, first_bestmove_move(bestmoves[0])),
                "depth-satisfied ponderhit must emit exactly one legal bestmove; got:\n" + text);
        require(line_index(lines, "readyok") != std::numeric_limits<std::size_t>::max(),
                "isready after depth-satisfied ponderhit must reply readyok; got:\n" + text);
    }

    // 3. Asymmetric-clock mid-iteration `go ponder` -> `ponderhit` must always
    //    budget from the root side's clock (never the opponent's clock when
    //    conversion lands on an odd interior ply).
    struct AsymmetricPonderCase {
        const char* fen;
        const char* go_cmd;
    };
    const std::array<AsymmetricPonderCase, 2> asymmetric_cases{{
        {"4k3/8/4bPP1/2B3K1/8/7P/8/8 w - - 7 77",
         "go ponder wtime 1500 btime 3000000 winc 0 binc 0"},
        {"R7/8/6k1/4B1p1/6bp/4K3/6r1/8 b - - 11 127",
         "go ponder wtime 3000000 btime 1500 winc 0 binc 0"},
    }};
    for (const AsymmetricPonderCase& entry : asymmetric_cases) {
        const auto expected_root = koi::GameState::from_fen(entry.fen);
        require(expected_root.has_value(), "asymmetric UCI ponderhit FEN must parse");
        for (int round = 0; round < 3; ++round) {
            GatedInputBuffer input(
                std::string("setoption name Move Overhead value 200\n") +
                    "setoption name Ponder value true\n"
                    "position fen " + entry.fen + "\n" +
                    entry.go_cmd + "\n",
                "ponderhit\n"
                "wait\n"
                "quit\n");
            std::istream input_stream(&input);
            ReleaseOnDepthBuffer output_buffer(input, 4);
            std::ostream output(&output_buffer);
            std::ostringstream diagnostics;
            int exit_code = -1;
            const auto started = std::chrono::steady_clock::now();
            std::thread controller_thread([&] {
                auto controller_holder =
                    koi::test::make_uci_controller(input_stream, output, diagnostics);
                exit_code = controller_holder->run();
            });
            const bool marker_seen = input.wait_for_marker(std::chrono::seconds(5));
            if (!marker_seen) {
                input.release();
            }
            controller_thread.join();
            const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - started);

            const std::string text = output_buffer.str();
            const std::vector<std::string> lines = output_lines(text);
            const std::vector<std::string> bestmoves = lines_starting_with(lines, "bestmove ");
            require(marker_seen && exit_code == 0 && diagnostics.str().empty(),
                    "asymmetric-clock ponderhit must shut down cleanly");
            require(elapsed < std::chrono::milliseconds{2'500},
                    "asymmetric-clock ponderhit must respect the root side's 1.5 s clock; took " +
                        std::to_string(elapsed.count()) + " ms");
            require(bestmoves.size() == 1,
                    "asymmetric-clock ponderhit must emit exactly one bestmove; got:\n" + text);
            const auto parsed_best = koi::Move::parse_uci(first_bestmove_move(bestmoves[0]));
            require(parsed_best.has_value() && expected_root->is_legal(*parsed_best),
                    "asymmetric-clock ponderhit bestmove must be legal");
        }
    }
}

void test_combo_option_validation_and_dynamic_overhead_toggle() {
    // EvalMode & Protocol combo validation: case-insensitive valid values must
    // apply, invalid values must be ignored without corrupting state or stderr.
    {
        const ControllerResult result = run_controller(
            "uci\n"
            "setoption name EvalMode value HCE\n"
            "options\n"
            "setoption name EvalMode value bogus-mode\n"
            "options\n"
            "setoption name EvalMode value NNUE\n"
            "setoption name Protocol value bogus-proto\n"
            "setoption name Protocol value UCI\n"
            "isready\n"
            "position startpos\n"
            "go depth 1\n"
            "wait\n"
            "quit\n");
        require(result.exit_code == 0 && result.diagnostics.empty(),
                "combo option validation must stay clean with empty stderr");
        const std::vector<std::string> lines = output_lines(result.output);
        require(lines_starting_with(lines, "readyok").size() == 1,
                "invalid Protocol value must not break UCI protocol mode");
        const std::vector<std::string> bestmoves = lines_starting_with(lines, "bestmove ");
        require(bestmoves.size() == 1 && is_legal_move(Position{}, first_bestmove_move(bestmoves[0])),
                "search must still emit one legal bestmove after invalid combo values");
        // Both `options` readouts while in HCE (before and after bogus-mode)
        // must report HCE mode rather than resetting or corrupting evaluator state.
        const std::size_t first_hce = result.output.find("hce");
        require(first_hce != std::string::npos,
                "case-insensitive EvalMode value HCE must activate HCE mode");
    }

    // Dynamic Overhead disabled vs enabled alongside explicit Move Overhead.
    {
        const ControllerResult result = run_controller(
            "setoption name Move Overhead value 150\n"
            "setoption name Dynamic Overhead value false\n"
            "options\n"
            "setoption name Dynamic Overhead value maybe\n"
            "options\n"
            "setoption name Dynamic Overhead value true\n"
            "options\n"
            "isready\n"
            "quit\n");
        require(result.exit_code == 0 && result.diagnostics.empty(),
                "Dynamic Overhead toggles and invalid check value must stay clean");
        require(result.output.find("Move Overhead   : 150 ms (dynamic: false,") != std::string::npos,
                "options readout must report 150 ms Move Overhead with dynamic: false");
        const std::size_t first_false =
            result.output.find("Move Overhead   : 150 ms (dynamic: false,");
        const std::size_t second_false =
            result.output.find("Move Overhead   : 150 ms (dynamic: false,", first_false + 1);
        require(second_false != std::string::npos,
                "invalid Dynamic Overhead check value must keep dynamic: false unchanged");
        require(result.output.find("Move Overhead   : 150 ms (dynamic: true,") != std::string::npos,
                "enabling Dynamic Overhead must update reported state to dynamic: true");
    }
}

void test_direct_cli_controller_methods() {
    // 1. set_protocol, set_initial_hash_mb, set_initial_threads clamping & options reflection.
    {
        std::istringstream input;
        std::ostringstream output;
        std::ostringstream diagnostics;
        auto controller = koi::test::make_uci_controller(input, output, diagnostics);
        require(controller->set_protocol("xboard"), "set_protocol('xboard') must succeed");
        require(!controller->set_protocol("not-a-protocol"),
                "set_protocol must reject unknown protocol names");
        controller->set_initial_hash_mb(0);
        controller->set_initial_threads(0);
        require(controller->run_options() == 0 && diagnostics.str().empty(),
                "run_options after clamped initial settings must exit cleanly");
        const std::string clamped_text = output.str();
        require(clamped_text.find("Protocol        : xboard") != std::string::npos &&
                    clamped_text.find("Hash            : 1 MB") != std::string::npos &&
                    clamped_text.find("Threads         : 1") != std::string::npos,
                "clamped initial hash/threads and xboard protocol must reflect in options; got:\n" +
                    clamped_text);

        output.str("");
        require(controller->set_protocol("UCI"), "set_protocol('UCI') must be case-insensitive");
        controller->set_initial_hash_mb(32);
        controller->set_initial_threads(1);
        require(controller->run_options() == 0 && diagnostics.str().empty(),
                "run_options after explicit UCI/Hash/Threads must exit cleanly");
        const std::string explicit_text = output.str();
        require(explicit_text.find("Protocol        : uci") != std::string::npos &&
                    explicit_text.find("Hash            : 32 MB") != std::string::npos &&
                    explicit_text.find("Threads         : 1") != std::string::npos,
                "explicit protocol and hash settings must reflect in options; got:\n" +
                    explicit_text);
    }

    // 2. Direct run_bench with zero arguments clamps cleanly and emits summary.
    {
        std::istringstream input;
        std::ostringstream output;
        std::ostringstream diagnostics;
        auto controller = koi::test::make_uci_controller(input, output, diagnostics);
        require(controller->run_bench(0, 0, 0) == 0 && diagnostics.str().empty(),
                "direct run_bench with zero args must clamp cleanly and return 0");
        const std::string printed = output.str();
        require(printed.find("Total time (ms) :") != std::string::npos &&
                    printed.find("Nodes searched  :") != std::string::npos &&
                    printed.find("Nodes/second    :") != std::string::npos,
                "direct run_bench must emit standard bench summary; got:\n" + printed);
    }

    // 3. Direct run_speedtest with zero arguments clamps cleanly (1s across 4 positions).
    {
        std::istringstream input;
        std::ostringstream output;
        std::ostringstream diagnostics;
        auto controller = koi::test::make_uci_controller(input, output, diagnostics);
        require(controller->run_speedtest(0, 0, 0) == 0 && diagnostics.str().empty(),
                "direct run_speedtest with zero args must clamp cleanly and return 0");
        const std::string printed = output.str();
        require(printed.find("Threads         : 1\n") != std::string::npos &&
                    printed.find("Hash (MB)       : 1\n") != std::string::npos &&
                    printed.find("Total time (ms) :") != std::string::npos &&
                    printed.find("Nodes searched  :") != std::string::npos &&
                    printed.find("Nodes/second    :") != std::string::npos,
                "direct run_speedtest must emit clamped speedtest summary; got:\n" + printed);
    }
}

void test_leading_utf8_bom_on_protocol_stream() {
    // 1. A UTF-8 BOM before the first UCI command (as emitted by .NET Framework
    //    hosts on Windows under codepage 65001) must be stripped so `uci` runs.
    {
        const ControllerResult result = run_controller(
            "\xEF\xBB\xBF" "uci\n"
            "isready\n"
            "quit\n");
        require(result.exit_code == 0 && result.diagnostics.empty(),
                "UTF-8 BOM before uci must exit cleanly");
        const std::vector<std::string> lines = output_lines(result.output);
        require(std::ranges::find(lines, "uciok") != lines.end() &&
                    std::ranges::find(lines, "readyok") != lines.end(),
                "UTF-8 BOM before uci must complete the UCI handshake; got:\n" + result.output);
    }
    // 2. A UTF-8 BOM before `xboard` must also enter XBoard mode cleanly.
    {
        const ControllerResult result = run_controller(
            "\xEF\xBB\xBF" "xboard\n"
            "protover 2\n"
            "quit\n");
        require(result.exit_code == 0 && result.diagnostics.empty(),
                "UTF-8 BOM before xboard must exit cleanly");
        require(result.output.find("feature ") != std::string::npos &&
                    result.output.find("done=1") != std::string::npos,
                "UTF-8 BOM before xboard must emit CECP v2 features; got:\n" + result.output);
    }
    // 3. Mid-stream BOM bytes on later lines are NOT silently stripped.
    {
        const ControllerResult result = run_controller(
            "isready\n"
            "\xEF\xBB\xBF" "uci\n"
            "quit\n");
        require(result.exit_code == 0 && result.diagnostics.empty(),
                "mid-stream BOM must remain quiet and exit cleanly");
        const std::vector<std::string> lines = output_lines(result.output);
        require(std::ranges::find(lines, "readyok") != lines.end() &&
                    std::ranges::find(lines, "uciok") == lines.end(),
                "mid-stream BOM must only be stripped on the first stream line; got:\n" +
                    result.output);
    }
}

void test_emergency_one_ms_clock_searches_depth_one_and_never_hangs_rook() {
    // Regression for tournament game G0N3h6oH move 107: with 1 ms emergency
    // clock or movetime budgets, fallback and depth-1 search must never play
    // the hanging rook check `d6d3` (`107...Rd3+ 108. Kxd3`), and healthy
    // remaining clocks (2139 ms) must complete at least depth 1.
    const std::string fen = "2R5/5p2/3r1k1p/5p1P/5P2/4K1P1/8/8 b - - 43 107";
    const Position root_pos(fen);
    struct Case {
        int move_overhead_ms;
        std::string_view go_cmd;
        bool require_depth_line;
    };
    const Case cases[] = {
        {250, "go movetime 1", false},
        {250, "go wtime 730 btime 1", false},
        {250, "go wtime 730 btime 500", false},
        {250, "go wtime 730 btime 2139", false},
        {30, "go wtime 730 btime 5000", true},
    };
    for (const Case& test_case : cases) {
        const ControllerResult result = run_controller(
            "uci\n"
            "setoption name Move Overhead value " + std::to_string(test_case.move_overhead_ms) + "\n"
            "setoption name Dynamic Overhead value true\n"
            "position fen " + fen + "\n" +
            std::string(test_case.go_cmd) + "\n"
            "wait\n"
            "quit\n");
        require(result.exit_code == 0 && result.diagnostics.empty(),
                "emergency clock search must exit cleanly without stderr");
        const std::vector<std::string> bestmoves =
            lines_starting_with(output_lines(result.output), "bestmove ");
        require(bestmoves.size() == 1,
                "emergency clock search must emit exactly one bestmove");
        const std::string played = first_bestmove_move(bestmoves[0]);
        require(is_legal_move(root_pos, played),
                "emergency clock search must emit a legal move");
        require(played != "d6d3",
                "emergency clock search must never hang the rook with 107...Rd3+ (" +
                    std::string(test_case.go_cmd) + " played " + played + ")");
        if (test_case.require_depth_line) {
            require(result.output.find("info depth ") != std::string::npos,
                    "5000 ms clock search must complete at least depth 1 instead of depth 0");
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<koi::test::TestCase> tests{
        {"emergency 1 ms clock avoids hanging rook",
         test_emergency_one_ms_clock_searches_depth_one_and_never_hangs_rook},
        {"uci handshake and options", test_uci_handshake_has_identity_and_supported_options_in_order},
        {"EvalMode during search and rejected EvalFile", test_eval_mode_switch_during_search_and_rejected_evalfile},
        {"EvalFile restores NNUE after HCE", test_evalfile_load_after_hce_reports_nnue_mode},
        {"EvalMode evaluator selection", test_eval_mode_switches_between_hce_and_the_boot_evaluator},
        {"Syzygy option values", test_syzygy_options_accept_valid_values_and_ignore_invalid_values},
        {"legacy strength handshake", test_legacy_strength_options_are_not_advertised},
        {"legacy strength unknown options", test_legacy_strength_options_are_quiet_unknown_options},
        {"surviving UCI strength options",
         test_surviving_uci_strength_options_accept_valid_and_ignore_invalid_values},
        {"En Croissant option casing", test_en_croissant_option_names_are_case_insensitive},
        {"Task 1 WDL", test_task1_wdl_output_is_optional_and_mate_scores_are_converted},
        {"Task 1 hidden diagnostics", test_task1_hidden_debug_file_is_relative_rotated_and_off_stdio},
        {"public option replacement", test_public_option_change_emits_exactly_one_bestmove},
        {"opening-book normal play", test_book_options_emit_one_seeded_marker_and_bestmove_for_normal_play},
        {"opening-book auto detection", test_opening_book_is_auto_detected},
        {"invalid book is not announced", test_invalid_book_is_not_announced_as_detected},
        {"opening-book random option", test_book_random_option_accepts_valid_values_and_ignores_invalid_values},
        {"opening-book safety option", test_book_safety_options_reject_poisoned_moves_and_fallback_to_search},
        {"opening-book fallback and bypass", test_book_fallback_and_analysis_style_commands_search_without_markers},
        {"opening-book MultiPV bypass", test_multipv_search_bypasses_a_matching_book_without_analysis_mode},
        {"ponderhit book bypass", test_ponderhit_keeps_the_entire_ponder_workflow_out_of_the_book},
        {"opening-book depth boundaries", test_book_depth_boundaries_and_invalid_values_preserve_the_previous_limit},
        {"opening-book option generation replacement", test_book_option_changes_suppress_active_search_generations},
        {"Hash and Clear Hash contract", test_hash_options_preserve_the_contract_and_never_advertise_threads},
        {"large Hash safety", test_large_hash_option_is_capped_without_crashing_the_controller},
        {"hash allocation failure", test_hash_allocation_failure_preserves_table_and_controller},
        {"Threads validation", test_threads_option_accepts_valid_values_and_ignores_invalid_values},
        {"Threads and Move Overhead generation replacement",
         test_threads_and_move_overhead_changes_suppress_the_active_generation},
        {"Lucas analysis options and multipv output",
         test_lucas_analysis_options_accept_valid_values_ignore_invalid_values_and_emit_multipv},
        {"Lucas analysis option generation replacement",
         test_lucas_analysis_option_changes_suppress_the_active_generation},
        {"ponderhit continuation lifecycle", test_ponderhit_continues_the_ponder_search_in_place},
        {"immediate ponderhit completion", test_immediate_ponderhit_without_observed_reply_still_answers},
        {"ponderhit shutdown suppression", test_quit_and_eof_suppress_a_ponderhit_replacement_search},
        {"idle ponderhit", test_idle_ponderhit_is_quiet},
        {"ponder stop lifecycle", test_stopping_ponder_search_emits_one_legal_bestmove},
        {"ponder root filtering", test_stopping_ponder_search_preserves_the_searchmoves_root_filter},
        {"ponder terminal result", test_stopping_terminal_ponder_search_emits_0000},
        {"ready response", test_isready_writes_readyok},
        {"deterministic search", test_deterministic_search_repeats_the_best_move_with_compatibility_seed},
        {"position startpos and FEN", test_startpos_and_fen_move_lists_define_the_search_root},
        {"go limits and malformed values", test_all_go_limits_and_malformed_values_are_accepted_without_crashing},
        {"go limit parser exact mapping", test_go_limit_parser_maps_each_supported_limit_exactly},
        {"go mate and depth limits", test_go_mate_depth_combines_with_explicit_depth},
        {"go limit fallback and clocks", test_go_limit_parser_uses_a_scaled_bare_go_fallback_and_independent_clocks},
        {"go limit parser Lucas root options", test_go_limit_parser_supports_lucas_root_options_and_value_defaults},
        {"go limit parser fallback", test_go_limit_parser_uses_fallback_for_missing_malformed_and_overflow_values},
        {"Ponder PV emission", test_ponder_option_emits_a_legal_second_pv_move},
        {"transactional invalid positions", test_invalid_position_commands_preserve_the_previous_position},
        {"terminal 0000", test_terminal_position_returns_0000},
        {"ready during search", test_isready_remains_responsive_during_infinite_search},
        {"position generation replacement", test_position_replacement_suppresses_the_stale_generation},
        {"new game and hash generation replacement", test_ucinewgame_and_hash_changes_suppress_active_generations},
        {"ucinewgame clears the hash", test_ucinewgame_clears_the_transposition_table_and_records_it},
        {"debug command toggle", test_debug_command_toggles_hidden_diagnostics},
        {"network overhead learning", test_network_overhead_is_learned_from_clock_discrepancy},
        {"handshake option table", test_handshake_option_table_is_unique_and_well_formed},
        {"EvalFile autodiscovery marker", test_evalfile_autodiscovery_marker_is_informational},
        {"quit and EOF cleanup", test_quit_and_eof_join_without_late_bestmove},
        {"bounded protocol line", test_oversized_protocol_line_is_rejected_and_session_survives},
        {"unknown stop quit", test_unknown_stop_and_blank_commands_are_quiet_and_quit},
        {"protocol-clean output", test_protocol_output_contains_only_valid_uci_responses},
        {"selective root score provenance", test_selective_root_score_is_published_unmarked},
        {"promptly flushed responses", test_protocol_responses_flush_promptly},
        {"go mate mapping", test_go_mate_searches_the_proving_depth},
        {"legacy strength node cap", test_legacy_strength_options_do_not_cap_clock_searches},
        {"same-value option reapplication", test_reapplying_the_current_option_value_keeps_the_search_alive},
        {"ponder move without the option", test_bestmove_reports_the_ponder_move_without_the_option},
        {"network overhead estimator", test_network_overhead_estimator_tracks_gui_latency},
        {"Protocol presets and handshakes", test_protocol_option_and_handshake_modes},
        {"XBoard CECP v2 protocol commands", test_xboard_cecp_protocol_gameplay_and_controls},
        {"XBoard numeric bounds and playother", test_xboard_cecp_numeric_bounds_and_playother},
        {"cross-protocol switch lifecycle",
         test_cross_protocol_switch_stops_active_search},
        {"XBoard terminal and failure replies",
         test_xboard_terminal_and_failure_replies_stay_protocol_clean},
        {"debug log safety", test_debug_log_stays_nonthrowing},
        {"XBoard UCI info string suppression",
         test_xboard_suppresses_uci_info_strings_across_all_handlers},
        {"interactive d eval compiler and bench commands",
         test_interactive_engine_commands_display_eval_compiler_and_bench},
        {"detail/uci_support direct helpers", test_uci_support_helpers_direct},
        {"UTF-8 UCI asset paths and book completion idle state",
         test_utf8_uci_asset_paths_and_book_completion_idle_state},
        {"XBoard time and otim clock assignment",
         test_xboard_time_and_otim_assign_engine_and_opponent_clocks},
        {"Bootstrap Hash, UTF-8 initial paths, and relative SyzygyPath no-op",
         test_bootstrap_hash_materialization_utf8_initial_paths_and_relative_syzygy_noop},
        {"XBoard multi-move without ping, EvalFile reload after HCE, and readyok reap",
         test_xboard_multimove_without_ping_evalfile_reapply_after_hce_and_readyok_reap},
        {"Auto-Syzygy load after interrupted perft and ponderhit infinite wait",
         test_auto_syzygy_load_after_interrupted_perft_and_ponderhit_infinite_wait},
        {"SyzygyProbeLimit preserves lazy auto-discovery",
         test_syzygy_probe_limit_preserves_lazy_auto_discovery},
        {"Explicit SyzygyPath clears auto-detected flag",
         test_explicit_syzygy_path_clears_auto_detected_flag},
        {"XBoard result stops search and infinite nodes wait completes",
         test_xboard_result_stops_active_search_and_infinite_nodes_wait_completes},
        {"Ponderhit terminal infinite and fast completion controller state",
         test_ponderhit_terminal_infinite_and_fast_completion_preserve_controller_state},
        {"Combo option validation and Dynamic Overhead toggle",
         test_combo_option_validation_and_dynamic_overhead_toggle},
        {"Direct UciController CLI entrypoint methods",
         test_direct_cli_controller_methods},
        {"Leading UTF-8 BOM on protocol stream",
         test_leading_utf8_bom_on_protocol_stream},
    };

    return koi::test::run_tests(tests, argc, argv);
}
