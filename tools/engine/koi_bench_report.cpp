#include "koi_bench_report.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "koi/detail/path_utf8.hpp"
#include "koi/detail/uci_support.hpp"

#ifndef KOI_ENGINE_BUILD_VERSION
#define KOI_ENGINE_BUILD_VERSION "1.2.0"
#endif

namespace koi::bench_tool {

namespace {

void write_json_string(std::ostream& output, const std::string_view value) {
    output << koi::detail::debug_quoted(value);
}

void write_run_metrics(std::ostream& output, const BenchmarkRun& run, const bool timed) {
    const koi::SearchResult& result = run.result;
    const std::uint64_t visited = result.stats.nodes + result.stats.qnodes;
    const std::uint64_t elapsed = static_cast<std::uint64_t>(run.wall_time.count());
    const std::uint64_t nps = timed ? compute_nps(visited, elapsed) : 0;
    output << "\"score_cp\": " << result.score_cp << ", \"pv\": [";
    if (!run.pv.empty()) {
        for (std::size_t pv_index = 0; pv_index < run.pv.size(); ++pv_index) {
            if (pv_index != 0) {
                output << ", ";
            }
            write_json_string(output, run.pv[pv_index].uci());
        }
    } else if (result.best_move.has_value()) {
        write_json_string(output, result.best_move->uci());
    }
    output << "], \"nodes\": " << result.stats.nodes
           << ", \"qnodes\": " << result.stats.qnodes
           << ", \"tt_hits\": " << result.stats.tt_hits
           << ", \"pruning\": {\"pvs_searches\": " << result.stats.pvs_searches
           << ", \"pvs_researches\": " << result.stats.pvs_researches
           << ", \"aspiration_researches\": " << result.stats.aspiration_researches
           << ", \"check_extensions\": " << result.stats.check_extensions
           << ", \"qchecks\": " << result.stats.qchecks
           << ", \"see_prunes\": " << result.stats.see_prunes
           << ", \"delta_prunes\": " << result.stats.delta_prunes
           << ", \"null_cutoffs\": " << result.stats.null_cutoffs
           << ", \"lmr_reductions\": " << result.stats.lmr_reductions
           << "}, \"feature_work\": {\"qsearch_cache_hits\": "
           << result.stats.qsearch_cache_hits
           << ", \"qsearch_tt_cutoffs\": "
           << result.stats.qsearch_tt_cutoffs
           << ", \"qsearch_move_generations\": "
           << result.stats.qsearch_move_generations
           << ", \"qsearch_stand_pat_cutoffs\": "
           << result.stats.qsearch_stand_pat_cutoffs
           << ", \"has_legal_move_calls\": "
           << result.stats.has_legal_move_calls
           << ", \"position_feature_extractions\": "
           << result.stats.position_feature_extractions
           << ", \"lmr_parent_feature_reuses\": "
           << result.stats.lmr_parent_feature_reuses
           << ", \"evaluation_cache_hits\": "
           << result.stats.evaluation_cache_hits
           << ", \"evaluation_cache_misses\": "
           << result.stats.evaluation_cache_misses
           << ", \"evaluation_feature_cache_misses\": "
           << result.stats.evaluation_feature_cache_misses
           << "}, \"nps\": " << nps;
    if (timed) {
        output << ", \"elapsed_ms\": " << run.wall_time.count();
    }
}

void write_json_string_array(std::ostream& output, std::span<const std::string> items) {
    output << '[';
    bool first = true;
    for (const std::string& item : items) {
        if (item.empty()) {
            continue;
        }
        if (!first) {
            output << ", ";
        }
        write_json_string(output, item);
        first = false;
    }
    output << ']';
}

void write_profile_position_json(std::ostream& output, const BenchmarkConfig& config,
                                 const PositionProfile& profile) {
    const BenchPosition& position = profile.benchmark;
    const BenchmarkRun& run = median_run(profile.runs);
    output << "    {\"id\": ";
    write_json_string(output, position.name);
    output << ", \"fen\": ";
    write_json_string(output, position.fen);
    if (config.node_limit != 0) {
        output << ", \"limits\": {\"nodes\": " << config.node_limit << "}";
    } else {
        output << ", \"limits\": {\"depth\": " << static_cast<unsigned>(profile.measured_depth) << "}";
    }
    output << ", \"expected_move\": ";
    write_json_string(output, position.expected_move);
    output << ", \"accepted_moves\": ";
    write_json_string_array(output, position.accepted_moves);
    if (!position.avoid_moves.empty()) {
        output << ", \"avoid_moves\": ";
        write_json_string_array(output, position.avoid_moves);
    }
    output << ", \"category\": ";
    write_json_string(output, position.category);
    output << ", \"hash_mb\": " << config.hash_mb << ", \"hash_state\": \""
           << (config.warm_hash ? "warm" : "cold") << "\", \"threads\": " << config.threads
           << ", \"speed\": " << static_cast<unsigned>(config.speed_percent) << ", ";
    write_run_metrics(output, run, config.timed);
    if (profile.runs.size() > 1) {
        output << ", \"runs\": [";
        for (std::size_t run_index = 0; run_index < profile.runs.size(); ++run_index) {
            output << (run_index == 0 ? "{" : ", {");
            write_run_metrics(output, profile.runs[run_index], config.timed);
            output << '}';
        }
        output << ']';
    }
    output << '}';
}

void write_iteration_entry_json(std::ostream& output,
                                const koi::SearchIterationProfile& iteration) {
    const koi::SearchStats& stats = iteration.stats;
    output << "      {\"depth\": " << iteration.depth
           << ", \"state\": \""
           << (iteration.completed ? "complete" : "in_flight") << "\""
           << ", \"elapsed_ms\": " << iteration.elapsed.count()
           << ", \"iteration_nodes\": " << iteration.iteration_nodes
           << ", \"iteration_qnodes\": " << iteration.iteration_qnodes
           << ", \"nodes\": " << stats.nodes
           << ", \"qnodes\": " << stats.qnodes
           << ", \"visited\": " << stats.nodes + stats.qnodes
           << ", \"tt_hits\": " << stats.tt_hits
           << ", \"pvs_researches\": " << stats.pvs_researches
           << ", \"root_pvs_researches\": " << stats.root_pvs_researches
           << ", \"aspiration_researches\": " << stats.aspiration_researches
           << ", \"root_selective_candidates\": " << stats.root_selective_candidates
           << ", \"root_selective_researches\": " << stats.root_selective_researches
           << ", \"check_extensions\": " << stats.check_extensions
           << ", \"quiet_forcing_extensions\": " << stats.quiet_forcing_extensions
           << ", \"king_safety_extensions\": " << stats.king_safety_extensions
           << ", \"singular_searches\": " << stats.singular_searches
           << ", \"singular_extensions\": " << stats.singular_extensions
           << ", \"internal_iterative_deepening\": " << stats.internal_iterative_deepening
           << ", \"qchecks\": " << stats.qchecks
           << ", \"delta_prunes\": " << stats.delta_prunes
           << ", \"see_prunes\": " << stats.see_prunes
           << ", \"qsearch_move_generations\": " << stats.qsearch_move_generations
           << ", \"qsearch_tt_cutoffs\": " << stats.qsearch_tt_cutoffs
           << ", \"qnodes_by_depth\": [";
    for (std::size_t qdepth = 0; qdepth < iteration.qnodes_by_depth.size(); ++qdepth) {
        if (qdepth != 0) {
            output << ',';
        }
        output << iteration.qnodes_by_depth[qdepth];
    }
    output << "]"
           << ", \"current_root_move\": ";
    if (iteration.current_root_move.is_no_move()) {
        output << "null";
    } else {
        write_json_string(output, iteration.current_root_move.uci());
    }
    output << ", \"current_root_move_number\": " << iteration.current_root_move_number
           << ", \"current_root_move_nodes\": " << iteration.current_root_move_nodes
           << ", \"current_root_move_qnodes\": " << iteration.current_root_move_qnodes
           << ", \"current_root_move_tt_hits\": " << iteration.current_root_move_tt_hits
           << ", \"current_root_move_elapsed_ms\": " << iteration.current_root_move_elapsed.count()
           << ", \"root_moves\": [";
    for (std::size_t move_index = 0; move_index < iteration.root_moves.size(); ++move_index) {
        const koi::SearchRootMoveProfile& move = iteration.root_moves[move_index];
        if (move_index != 0) {
            output << ',';
        }
        output << "{\"pass\": " << move.pass
               << ", \"move_number\": " << move.move_number
               << ", \"move\": ";
        write_json_string(output, move.move.uci());
        output << ", \"nodes\": " << move.nodes
               << ", \"qnodes\": " << move.qnodes
               << ", \"tt_hits\": " << move.tt_hits
               << ", \"elapsed_ms\": " << move.elapsed.count()
               << ", \"completed\": " << (move.completed ? "true" : "false") << '}';
    }
    output << "]}";
}

template <typename Item, typename Projection>
[[nodiscard]] const Item& median_by(const std::span<const Item> items, Projection projection) {
    if (items.empty()) {
        throw std::invalid_argument("cannot compute median of empty benchmark sample set");
    }
    std::vector<std::size_t> order(items.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::ranges::sort(order, [&](const std::size_t left, const std::size_t right) {
        return projection(items[left]) < projection(items[right]);
    });
    return items[order[order.size() / 2]];
}

} // namespace

std::string suite_name(const BenchmarkConfig& config) {
    if (config.fen_file_path.has_value()) {
        return "fen_file";
    }
    return config.optional ? "optional_strength" : "strength";
}

std::uint64_t compute_nps(const std::uint64_t visited, const std::uint64_t elapsed_ms) noexcept {
    if (elapsed_ms == 0) {
        return visited;
    }
    const std::uint64_t q = visited / elapsed_ms;
    const std::uint64_t r = visited % elapsed_ms;
    if (q > std::numeric_limits<std::uint64_t>::max() / 1000ULL) {
        return std::numeric_limits<std::uint64_t>::max();
    }
    const std::uint64_t hi = q * 1000ULL;
    const std::uint64_t lo =
        r <= std::numeric_limits<std::uint64_t>::max() / 1000ULL
            ? (r * 1000ULL) / elapsed_ms
            : static_cast<std::uint64_t>((static_cast<double>(r) * 1000.0) /
                                         static_cast<double>(elapsed_ms));
    return hi > std::numeric_limits<std::uint64_t>::max() - lo
        ? std::numeric_limits<std::uint64_t>::max()
        : hi + lo;
}

const BenchmarkRun& median_run(const std::span<const BenchmarkRun> runs) {
    return median_by(runs, [](const BenchmarkRun& run) { return run.wall_time; });
}

DepthSample median_sample(const std::span<const DepthSample> samples) {
    return median_by(samples, [](const DepthSample& sample) { return sample.elapsed_ms; });
}

template <typename Writer>
void write_report_atomically(const std::string& path, const char* open_error,
                             const char* write_error, Writer&& writer) {
    const std::filesystem::path destination = koi::detail::path_from_utf8(path);
    std::error_code ec;
    const std::filesystem::path parent = destination.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
        if (ec) {
            throw std::runtime_error(open_error);
        }
    }
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    std::filesystem::path temp_path = destination;
    temp_path += ".tmp.";
    temp_path += std::to_string(stamp);

    try {
        {
            std::ofstream output(temp_path, std::ios::binary | std::ios::trunc);
            if (!output) {
                throw std::runtime_error(open_error);
            }
            writer(output);
            output.flush();
            if (!output) {
                throw std::runtime_error(write_error);
            }
        }
        std::filesystem::rename(temp_path, destination, ec);
        if (ec) {
            throw std::runtime_error(write_error);
        }
    } catch (...) {
        std::error_code cleanup_ec;
        std::filesystem::remove(temp_path, cleanup_ec);
        throw;
    }
}

void write_profile_json(const std::string& path, const BenchmarkConfig& config,
                        const std::span<const PositionProfile> profiles) {
    write_report_atomically(
        path, "unable to write benchmark profile JSON",
        "failed while writing benchmark profile JSON", [&](std::ostream& output) {
            output << "{\n  \"schema\": \"koi-bench-profile-v1\",\n"
                   << "  \"engine\": \"Koi\",\n"
                   << "  \"build\": \"Koi " KOI_ENGINE_BUILD_VERSION "\",\n"
                   << "  \"suite\": \"" << suite_name(config) << "\",\n"
                   << "  \"warm_hash\": " << (config.warm_hash ? "true" : "false") << ",\n"
                   << "  \"hash_state\": \"" << (config.warm_hash ? "warm" : "cold") << "\",\n"
                   << "  \"timed\": " << (config.timed ? "true" : "false") << ",\n"
                   << "  \"warmup\": " << config.warmup << ",\n"
                   << "  \"repeat\": " << config.repeat << ",\n"
                   << "  \"node_limit\": " << config.node_limit << ",\n"
                   << "  \"hash_mb\": " << config.hash_mb << ",\n"
                   << "  \"threads\": " << config.threads << ",\n"
                   << "  \"speed\": " << static_cast<unsigned>(config.speed_percent) << ",\n"
                   << "  \"evaluator\": ";
            write_json_string(output, config.evaluator);
            output << ",\n";
            if (config.hce) {
                output << "  \"hce\": {\"active\": true},\n";
            }
            if (config.nnue_path) {
                std::error_code file_error;
                const auto network_bytes = std::filesystem::file_size(
                    koi::detail::path_from_utf8(*config.nnue_path), file_error);
                output << "  \"nnue\": {\"path\": ";
                write_json_string(output, *config.nnue_path);
                output << ", \"bytes\": " << (file_error ? 0 : network_bytes)
                       << ", \"active\": " << (config.nnue_active ? "true" : "false");
                if (!config.nnue_error_message.empty()) {
                    output << ", \"error\": ";
                    write_json_string(output, config.nnue_error_message);
                }
                output << "},\n";
            }
            output << "  \"positions\": [\n";
            for (std::size_t index = 0; index < profiles.size(); ++index) {
                write_profile_position_json(output, config, profiles[index]);
                output << (index + 1 == profiles.size() ? '\n' : ',') << '\n';
            }
            output << "  ]\n}\n";
        });
}

void write_iteration_profile_json(const std::string& path,
                                  const BenchmarkConfig& config,
                                  const std::span<const PositionProfile> profiles) {
    write_report_atomically(
        path, "unable to write iteration profile JSON",
        "failed while writing iteration profile JSON", [&](std::ostream& output) {
            output << "{\n  \"schema\": \"koi-bench-iteration-profile-v1\",\n"
                   << "  \"engine\": \"Koi\",\n"
                   << "  \"build\": \"Koi " KOI_ENGINE_BUILD_VERSION "\",\n"
                   << "  \"threads\": " << config.threads << ",\n"
                   << "  \"speed\": " << static_cast<unsigned>(config.speed_percent) << ",\n"
                   << "  \"hash_mb\": " << config.hash_mb << ",\n"
                   << "  \"node_limit\": " << config.node_limit << ",\n"
                   << "  \"evaluator\": ";
            write_json_string(output, config.evaluator);
            if (config.nnue_path.has_value()) {
                output << ",\n  \"nnue_path\": ";
                write_json_string(output, *config.nnue_path);
            }
            output << ",\n  \"positions\": [\n";
            for (std::size_t position_index = 0; position_index < profiles.size(); ++position_index) {
                const PositionProfile& position = profiles[position_index];
                if (position.runs.empty()) {
                    throw std::invalid_argument("iteration profile position has no recorded runs");
                }
                const BenchmarkRun& run = position.runs.front();
                output << "    {\"id\": ";
                write_json_string(output, position.benchmark.name);
                output << ", \"fen\": ";
                write_json_string(output, position.benchmark.fen);
                output << ", \"completed_depth\": " << run.result.completed_depth
                       << ", \"iterations\": [\n";
                for (std::size_t iteration_index = 0;
                     iteration_index < run.iteration_profiles.size(); ++iteration_index) {
                    write_iteration_entry_json(output, run.iteration_profiles[iteration_index]);
                    output << (iteration_index + 1 == run.iteration_profiles.size() ? '\n' : ',')
                           << '\n';
                }
                output << "    ]}"
                       << (position_index + 1 == profiles.size() ? '\n' : ',') << '\n';
            }
            output << "  ]\n}\n";
        });
}

// koi-bench-speed-v1: the artifact consumed by tools/build/speed_gate.ps1.
// Every retained row is the median of the repeated runs for one
// (position, depth) pair, so alternating-run gates can compare NPS and
// time-to-depth without parsing the text report.
void write_speed_json(const std::string& path, const BenchmarkConfig& config,
                      const std::span<const PositionProfile> profiles) {
    struct ReportRow {
        const BenchPosition* benchmark;
        DepthSample sample;
    };
    std::vector<ReportRow> rows;
    for (const PositionProfile& profile : profiles) {
        std::map<std::uint8_t, std::vector<DepthSample>> grouped;
        for (const BenchmarkRun& run : profile.runs) {
            for (const DepthSample& sample : run.samples) {
                grouped[sample.depth].push_back(sample);
            }
        }
        for (const auto& [depth, depth_samples] : grouped) {
            (void)depth;
            rows.push_back(ReportRow{&profile.benchmark, median_sample(depth_samples)});
        }
    }

    std::uint64_t total_nodes = 0;
    std::uint64_t total_qnodes = 0;
    std::uint64_t total_elapsed = 0;
    for (const ReportRow& row : rows) {
        total_nodes += row.sample.nodes;
        total_qnodes += row.sample.qnodes;
        total_elapsed += row.sample.elapsed_ms;
    }

    write_report_atomically(
        path, "unable to write speed report JSON",
        "failed while writing speed report JSON", [&](std::ostream& output) {
            output << "{\n  \"schema\": \"koi-bench-speed-v1\",\n"
                   << "  \"engine\": \"Koi\",\n"
                   << "  \"build\": \"Koi " KOI_ENGINE_BUILD_VERSION "\",\n"
                   << "  \"suite\": \"" << suite_name(config) << "\",\n"
                   << "  \"source\": ";
            write_json_string(output,
                              config.fen_file_path ? *config.fen_file_path : std::string("built-in"));
            output << ",\n  \"evaluator\": ";
            write_json_string(output, config.evaluator);
            output << ",\n"
                   << "  \"threads\": " << config.threads << ",\n"
                   << "  \"speed\": " << static_cast<unsigned>(config.speed_percent) << ",\n"
                   << "  \"hash_mb\": " << config.hash_mb << ",\n"
                   << "  \"hash_state\": \"" << (config.warm_hash ? "warm" : "cold") << "\",\n"
                   << "  \"timed\": " << (config.timed ? "true" : "false") << ",\n"
                   << "  \"warmup\": " << config.warmup << ",\n"
                   << "  \"repeat\": " << config.repeat << ",\n"
                   << "  \"node_limit\": " << config.node_limit << ",\n"
                   << "  \"depth\": ";
            if (config.fixed_depth.has_value()) {
                output << static_cast<unsigned>(*config.fixed_depth);
            } else {
                output << "null";
            }
            output << ",\n  \"depth_sweep\": ";
            if (config.depth_sweep.has_value()) {
                output << "{\"from\": " << static_cast<unsigned>(config.depth_sweep->first)
                       << ", \"to\": " << static_cast<unsigned>(config.depth_sweep->second) << "}";
            } else {
                output << "null";
            }
            output << ",\n  \"positions\": [\n";
            for (std::size_t index = 0; index < rows.size(); ++index) {
                const BenchPosition& benchmark = *rows[index].benchmark;
                const DepthSample& sample = rows[index].sample;
                output << "    {\"id\": ";
                write_json_string(output, benchmark.name);
                output << ", \"fen\": ";
                write_json_string(output, benchmark.fen);
                output << ", \"depth\": " << static_cast<unsigned>(sample.depth)
                       << ", \"nodes\": " << sample.nodes
                       << ", \"qnodes\": " << sample.qnodes
                       << ", \"tt_hits\": " << sample.tt_hits
                       << ", \"score_cp\": " << sample.score_cp
                       << ", \"best_move\": ";
                write_json_string(output, sample.best_move);
                output << ", \"elapsed_ms\": " << sample.elapsed_ms
                       << ", \"nps\": " << sample.nps << '}';
                output << (index + 1 == rows.size() ? '\n' : ',') << '\n';
            }
            output << "  ],\n  \"totals\": {\"samples\": " << rows.size()
                   << ", \"nodes\": " << total_nodes
                   << ", \"qnodes\": " << total_qnodes
                   << ", \"visited\": " << (total_nodes + total_qnodes)
                   << ", \"elapsed_ms\": " << total_elapsed
                   << ", \"nps\": " << compute_nps(total_nodes + total_qnodes, total_elapsed)
                   << "}\n}\n";
        });
}

void write_requested_reports(const BenchmarkConfig& config,
                             const std::span<const PositionProfile> profile_runs) {
    if (config.profile_json_path.has_value()) {
        write_profile_json(*config.profile_json_path, config, profile_runs);
    }
    if (config.iteration_profile_json_path.has_value()) {
        write_iteration_profile_json(*config.iteration_profile_json_path, config, profile_runs);
    }
    if (config.report_json_path.has_value()) {
        write_speed_json(*config.report_json_path, config, profile_runs);
    }
}

} // namespace koi::bench_tool
