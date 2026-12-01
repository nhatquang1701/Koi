#include "koi/elo_estimator.hpp"

#include <algorithm>
#include <array>
#include <cmath>

#include "koi/game_state.hpp"

namespace koi {
namespace {

constexpr int kMaxCappedCpl = 500;

[[nodiscard]] double sanitize_clamped(const double value, const double low, const double high,
                                      const double fallback) noexcept {
    return std::isfinite(value) ? std::clamp(value, low, high) : fallback;
}

[[nodiscard]] GamePhaseBand classify_phase_band(const EloPlySample& sample) noexcept {
    if (sample.game_phase.has_value()) {
        if (*sample.game_phase >= 18 && sample.annotation.ply < 16U) {
            return GamePhaseBand::opening;
        }
        if (*sample.game_phase <= 8 ||
            (sample.piece_count.has_value() && *sample.piece_count <= 12U)) {
            return GamePhaseBand::endgame;
        }
        return GamePhaseBand::middlegame;
    }
    if (sample.annotation.ply < 16U) {
        return GamePhaseBand::opening;
    }
    if (sample.annotation.ply >= 60U) {
        return GamePhaseBand::endgame;
    }
    return GamePhaseBand::middlegame;
}

[[nodiscard]] double phase_band_weight(const GamePhaseBand band) noexcept {
    switch (band) {
    case GamePhaseBand::opening:
        return 0.85;
    case GamePhaseBand::middlegame:
        return 1.05;
    case GamePhaseBand::endgame:
        return 1.10;
    }
    return 1.0;
}

struct PhaseAccumulator {
    std::size_t move_count = 0;
    std::size_t analyzed_moves = 0;
    double weight_sum = 0.0;
    double weighted_acc_sum = 0.0;
    double weighted_cpl_sum = 0.0;

    [[nodiscard]] EloPhaseMetrics finalize() const noexcept {
        EloPhaseMetrics out;
        out.move_count = move_count;
        out.analyzed_moves = analyzed_moves;
        if (analyzed_moves > 0 && weight_sum > 1e-12) {
            out.weighted_accuracy = weighted_acc_sum / weight_sum;
            out.trimmed_acpl = weighted_cpl_sum / weight_sum;
        }
        return out;
    }
};

[[nodiscard]] PlayerEloEstimate estimate_side_elo(
    const Color side, const std::span<const EloPlySample> samples) {
    PlayerEloEstimate est;
    std::array<PhaseAccumulator, 3> phases{};

    double total_weight = 0.0;
    double weighted_acc_sum = 0.0;
    double running_acc_mean = 0.0;
    double weighted_acc_m2 = 0.0;
    double raw_acc_sum = 0.0;
    double weighted_cpl_sum = 0.0;
    double sharp_weight_sum = 0.0;
    double sharp_acc_sum = 0.0;
    double depth_sum = 0.0;
    std::size_t best_count = 0;

    std::vector<int> capped_cpls;
    capped_cpls.reserve(samples.size() / 2 + 1);

    for (const EloPlySample& sample : samples) {
        const MoveAnnotationResult& m = sample.annotation;
        if (m.side_to_move != side) {
            continue;
        }
        ++est.total_moves;
        const GamePhaseBand band = classify_phase_band(sample);
        PhaseAccumulator& phase_acc = phases[static_cast<std::size_t>(band)];
        ++phase_acc.move_count;

        if (m.annotation == MoveAnnotation::book || m.annotation == MoveAnnotation::forced) {
            continue;
        }

        ++est.analyzed_moves;
        ++phase_acc.analyzed_moves;
        depth_sum += static_cast<double>(std::max(0, m.depth));

        const double best_wp = sanitize_clamped(m.win_prob_before, 0.0, 1.0, 0.5);
        const double played_wp = sanitize_clamped(m.win_prob_after, 0.0, 1.0, best_wp);
        const double delta_wp = std::max(0.0, best_wp - played_wp);
        const double accuracy = sanitize_clamped(m.accuracy_percent, 0.0, 100.0, 50.0);
        const int capped_cpl = std::clamp(m.centipawn_loss, 0, kMaxCappedCpl);

        // Downweight already-decided positions unless the player throws away the advantage.
        const double balance = 4.0 * best_wp * (1.0 - best_wp);
        double w_decided = 0.25 + 0.75 * balance;
        if (delta_wp >= 0.12) {
            w_decided = std::max(w_decided, std::min(1.0, 0.50 + 2.5 * delta_wp));
        }

        // Upweight sharp tactical positions where top choice clearly separates from alternatives.
        double w_sharp = 1.0;
        double second_gap_wp = 0.0;
        if (m.second_best_eval.has_value()) {
            const double second_wp = win_probability_from_eval(*m.second_best_eval);
            second_gap_wp = std::max(0.0, best_wp - second_wp);
            w_sharp += std::min(0.60, 2.0 * second_gap_wp);
        }
        if (m.in_check || m.is_sacrifice || m.gives_check) {
            w_sharp += 0.10;
        }
        w_sharp = std::min(w_sharp, 1.70);

        const double w_phase = phase_band_weight(band);
        const double w = w_decided * w_sharp * w_phase;

        total_weight += w;
        if (w > 0.0) {
            // West (1979) single-pass weighted variance: algebraically identical
            // to sum(w * (accuracy - mean)^2) without a second pass or buffer.
            const double delta = accuracy - running_acc_mean;
            running_acc_mean += (w / total_weight) * delta;
            weighted_acc_m2 += w * delta * (accuracy - running_acc_mean);
        }
        weighted_acc_sum += w * accuracy;
        raw_acc_sum += accuracy;
        weighted_cpl_sum += w * static_cast<double>(capped_cpl);

        phase_acc.weight_sum += w;
        phase_acc.weighted_acc_sum += w * accuracy;
        phase_acc.weighted_cpl_sum += w * static_cast<double>(capped_cpl);

        if (m.second_best_eval.has_value() && second_gap_wp >= 0.08) {
            sharp_weight_sum += w;
            sharp_acc_sum += w * accuracy;
        }

        const bool is_best = m.annotation == MoveAnnotation::brilliant ||
            m.annotation == MoveAnnotation::great ||
            m.annotation == MoveAnnotation::best ||
            m.centipawn_loss == 0;
        if (is_best) {
            ++best_count;
        }
        if (m.annotation == MoveAnnotation::blunder) {
            ++est.blunders;
        } else if (m.annotation == MoveAnnotation::mistake ||
                   m.annotation == MoveAnnotation::miss) {
            ++est.mistakes;
        } else if (m.annotation == MoveAnnotation::inaccuracy) {
            ++est.inaccuracies;
        }

        capped_cpls.push_back(capped_cpl);
    }

    est.opening = phases[static_cast<std::size_t>(GamePhaseBand::opening)].finalize();
    est.middlegame = phases[static_cast<std::size_t>(GamePhaseBand::middlegame)].finalize();
    est.endgame = phases[static_cast<std::size_t>(GamePhaseBand::endgame)].finalize();

    if (est.analyzed_moves == 0 || total_weight <= 1e-12) {
        return est;
    }

    const double n = static_cast<double>(est.analyzed_moves);
    est.effective_weight = total_weight;
    est.weighted_accuracy = std::clamp(weighted_acc_sum / total_weight, 0.0, 100.0);
    est.raw_accuracy = std::clamp(raw_acc_sum / n, 0.0, 100.0);

    const double cpl_weighted = weighted_cpl_sum / total_weight;
    if (est.analyzed_moves >= 5U) {
        const std::size_t drop = static_cast<std::size_t>(
            std::floor(0.10 * static_cast<double>(capped_cpls.size())));
        const std::size_t keep = std::max<std::size_t>(1U, capped_cpls.size() - drop);
        if (keep < capped_cpls.size()) {
            std::nth_element(capped_cpls.begin(),
                             capped_cpls.begin() + static_cast<std::ptrdiff_t>(keep),
                             capped_cpls.end());
        }
        double trim_sum = 0.0;
        for (std::size_t i = 0; i < keep; ++i) {
            trim_sum += static_cast<double>(capped_cpls[i]);
        }
        const double cpl_trimmed = trim_sum / static_cast<double>(keep);
        est.trimmed_acpl = 0.80 * cpl_weighted + 0.20 * cpl_trimmed;
    } else {
        est.trimmed_acpl = cpl_weighted;
    }

    const double r_best = static_cast<double>(best_count) / n;
    const double r_blunder = static_cast<double>(est.blunders) / n;
    const double r_mistake = static_cast<double>(est.mistakes) / n;
    const double r_inacc = static_cast<double>(est.inaccuracies) / n;

    est.best_move_rate = 100.0 * r_best;
    est.blunder_rate = 100.0 * r_blunder;
    est.mistake_rate = 100.0 * r_mistake;
    est.inaccuracy_rate = 100.0 * r_inacc;

    double critical_bonus = 0.0;
    if (sharp_weight_sum >= 1.5) {
        const double sharp_acc = sharp_acc_sum / sharp_weight_sum;
        critical_bonus = std::clamp(4.0 * (sharp_acc - est.weighted_accuracy), -40.0, 70.0);
    }

    const double a = std::clamp(est.weighted_accuracy / 100.0, 0.05, 0.9995);
    const double elo_acc = 300.0 + 2250.0 * std::pow(a, 1.65) +
        360.0 * std::log1p(std::max(0.0, (est.weighted_accuracy - 90.0) / 3.0));
    const double elo_acpl = 3150.0 - 600.0 * std::log1p(est.trimmed_acpl / 6.0);
    const double elo_adj = 320.0 * (r_best - 0.45) - 1400.0 * r_blunder -
        600.0 * r_mistake - 200.0 * r_inacc + critical_bonus;
    const double raw_elo = 0.55 * elo_acc + 0.45 * elo_acpl + elo_adj;

    const double prior_w = 3.0 / (1.0 + 0.15 * total_weight);
    const double shrunk = (total_weight * raw_elo + prior_w * 1500.0) / (total_weight + prior_w);
    est.elo = static_cast<int>(std::clamp<long>(std::lround(shrunk), 400L, 3400L));

    const double acc_std = std::sqrt(std::max(0.0, weighted_acc_m2 / total_weight));
    const double avg_depth = depth_sum / n;
    const double depth_pen = (avg_depth < 6.0) ? 45.0 : (avg_depth < 10.0 ? 20.0 : 0.0);
    const double raw_unc = 620.0 / std::sqrt(total_weight + 1.0) +
        4.5 * acc_std / std::sqrt(total_weight + 1.0) + depth_pen;

    est.uncertainty = static_cast<int>(std::clamp<long>(std::lround(raw_unc), 65L, 650L));
    est.elo_low = std::clamp(est.elo - est.uncertainty, 300, est.elo);
    est.elo_high = std::clamp(est.elo + est.uncertainty, est.elo, 3500);
    return est;
}

} // namespace

std::vector<EloPlySample> build_elo_samples(
    const GameState& initial_position, const std::span<const Move> moves,
    const std::span<const MoveAnnotationResult> annotations) {
    std::vector<EloPlySample> samples;
    samples.reserve(annotations.size());

    GameState cursor = initial_position;
    cursor.detach_mirror();
    bool cursor_valid = true;

    for (std::size_t index = 0; index < annotations.size(); ++index) {
        EloPlySample sample;
        sample.annotation = annotations[index];
        if (cursor_valid) {
            sample.game_phase = cursor.game_phase();
            sample.piece_count = cursor.piece_count();
            if (index < moves.size()) {
                if (!cursor.make_move(moves[index])) {
                    cursor_valid = false;
                }
            } else {
                cursor_valid = false;
            }
        }
        samples.push_back(std::move(sample));
    }
    return samples;
}

GameEloEstimate estimate_game_elo(const std::span<const EloPlySample> samples) {
    GameEloEstimate out;
    out.total_plies = samples.size();
    if (!samples.empty()) {
        double depth_sum = 0.0;
        std::size_t depth_count = 0;
        for (const EloPlySample& sample : samples) {
            if (sample.annotation.depth > 0) {
                depth_sum += static_cast<double>(sample.annotation.depth);
                ++depth_count;
            }
        }
        if (depth_count > 0) {
            out.average_depth = depth_sum / static_cast<double>(depth_count);
        }
    }
    out.white = estimate_side_elo(Color::white, samples);
    out.black = estimate_side_elo(Color::black, samples);
    return out;
}

GameEloEstimate estimate_game_elo(const std::span<const MoveAnnotationResult> moves) {
    std::vector<EloPlySample> samples;
    samples.reserve(moves.size());
    for (const MoveAnnotationResult& m : moves) {
        samples.push_back(EloPlySample{m, std::nullopt, std::nullopt});
    }
    return estimate_game_elo(samples);
}

GameEloEstimate estimate_game_elo(const GameAnnotationResult& game) {
    return estimate_game_elo(std::span<const MoveAnnotationResult>(game.moves));
}

} // namespace koi
