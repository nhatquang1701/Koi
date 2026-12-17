#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>

namespace koi::detail {

// -----------------------------------------------------------------------------
// Core bounds & search horizon
// -----------------------------------------------------------------------------
inline constexpr int kInfinity = 1'000'000;
inline constexpr int kMateScore = 100'000;
inline constexpr int kMateThreshold = 99'000;
inline constexpr int kMaximumSearchDepth = 64;
inline constexpr int kMaximumQuiescenceDepth = 16;
// Checked qsearch uses native recursion, and every frame owns a fixed move
// metadata buffer.  Keep the safety horizon materially below the regular
// search-stack capacity so a perpetual checking sequence cannot exhaust the
// process stack before the boundary is observed.
inline constexpr int kMaximumQuiescenceSafetyDepth = 16;
inline constexpr int kMaximumCheckExtensionsPerPath = 2;
inline constexpr int kMaximumSingularExtensionsPerPath = 4;
inline constexpr int kMaximumQuiescenceCheckDepth = 2;

// -----------------------------------------------------------------------------
// Shared UCI option bounds (shared by uci_option_table and search_service)
// -----------------------------------------------------------------------------
inline constexpr std::size_t kMinimumMultiPv = 1;
inline constexpr std::size_t kMaximumMultiPv = 16;
inline constexpr std::uint32_t kMaximumMoveOverheadMs = 5'000;
inline constexpr std::uint32_t kMinimumSlowMoverPercent = 10;
inline constexpr std::uint32_t kMaximumSlowMoverPercent = 1'000;

// -----------------------------------------------------------------------------
// Aspiration windows
// -----------------------------------------------------------------------------
// Initial aspiration half-window in centipawns (retained for MultiPV per-move
// windows), and dynamic single-PV aspiration parameters.
inline constexpr int kAspirationWindow = 50;
inline constexpr int kAspirationMinimumDepth = 4;
inline constexpr int kAspirationBaseDelta = 15;
inline constexpr int kAspirationMaximumDynamicExtra = 64;
inline constexpr int kAspirationVarianceDivisor = 2'500;
inline constexpr int kAspirationMaxRetries = 5;
inline constexpr int kAspirationMaxDeltaBeforeFullWindow = 500;
inline constexpr int kAspirationBackoffAdditive = 4;

// -----------------------------------------------------------------------------
// Null-move pruning
// -----------------------------------------------------------------------------
inline constexpr int kNullMoveMinDepth = 4;
inline constexpr int kNullMoveBetaFloor = -2'000;
inline constexpr int kNullMoveBaseReduction = 3;
inline constexpr int kNullMoveDepthReductionDivisor = 3;
inline constexpr int kNullMoveExcessDivisor = 200;
inline constexpr int kNullMoveMaxExcessReduction = 3;
inline constexpr std::size_t kNullMoveSparsePieceLimit = 8;
inline constexpr std::uint16_t kNullMoveRuleSafetyHalfmoves = 90;
// Null-move verification is a deep-node safety net.  Below this depth an
// eligible null fail-high is accepted when the reduced probe itself reached
// beta without a selective cutoff; at and above it, a no-null, no-TT
// confirmation search must reproduce the fail-high before the cutoff stands.
inline constexpr int kNullMoveVerificationMinimumDepth = 16;

// -----------------------------------------------------------------------------
// Reverse futility pruning (static null-move cutoff)
// -----------------------------------------------------------------------------
inline constexpr int kReverseFutilityMinimumDepth = 1;
inline constexpr int kReverseFutilityMaximumDepth = 18;
inline constexpr int kReverseFutilityBaseMargin = 70;
inline constexpr int kReverseFutilityDepthMargin = 55;
inline constexpr int kReverseFutilityImprovingDiscount = 32;
inline constexpr int kReverseFutilityWorseningSurcharge = 24;
inline constexpr int kReverseFutilityBetaBlendWeight = 661;
inline constexpr int kReverseFutilityEvalBlendWeight = 363;
inline constexpr int kReverseFutilityBlendDenominator = 1'024;

// -----------------------------------------------------------------------------
// Razoring & quiet / child futility pruning
// -----------------------------------------------------------------------------
// Razoring falls back to a quiescence upper-bound probe when the static score
// is far below alpha.
inline constexpr int kRazorMarginPerDepthSquared = 120;
// Child futility removes late quiet moves whose static score is far below
// alpha, keyed to reduced depth so heavily reduced moves prune deeper.
inline constexpr int kChildFutilityMaximumLmrDepth = 12;
inline constexpr int kChildFutilityBaseMargin = 96;
inline constexpr int kChildFutilityDepthMargin = 71;
inline constexpr int kQuietFutilityBaseMargin = 80;
inline constexpr int kQuietFutilityDepthMargin = 60;

// -----------------------------------------------------------------------------
// Late move reductions, late move pruning & hindsight depth adjustment
// -----------------------------------------------------------------------------
// Compile-time logarithmic LMR base table: floor(offset/100 + ln(d)*ln(m)/(divisor/100)).
inline constexpr int kLmrBaseOffsetHundredths = 50;
inline constexpr int kLmrBaseDivisorHundredths = 235;
inline constexpr int kLmrHistoryStepThreshold = 512;
// History scores are read raw (not zero-centred) on the fixed 16,384 scale.
inline constexpr int kHighHistoryLmrExclusionThreshold = 4'096;
inline constexpr int kQuietSkipBaseMoves = 3;
inline constexpr int kHindsightExtendMinReduction = 3;
inline constexpr int kHindsightReduceMinReduction = 2;
inline constexpr int kHindsightReduceEvalSumThreshold = 166;

// -----------------------------------------------------------------------------
// Capture futility & SEE pruning
// -----------------------------------------------------------------------------
inline constexpr int kCaptureFutilityMaxLmrDepth = 8;
inline constexpr int kCaptureFutilityBaseMargin = 234;
inline constexpr int kCaptureFutilityDepthMargin = 247;
inline constexpr int kCaptureFutilityHistoryDivisor = 32;
inline constexpr int kCaptureSeeDepthMargin = 177;
inline constexpr int kCaptureSeeHistoryDivisor = 128;
inline constexpr int kQuietSeeMaxLmrDepth = 6;
inline constexpr int kQuietSeeDepthSquaredMargin = 20;

// -----------------------------------------------------------------------------
// Internal iterative reduction / deepening, ProbCut & singular extensions
// -----------------------------------------------------------------------------
inline constexpr int kInternalIterativeReductionMinimumDepth = 6;
inline constexpr int kInternalIterativeReductionDenseMinimumDepth = 4;
// True internal iterative deepening re-searches the current node at a reduced
// depth with a null window when no transposition move is available, so the
// full-depth move loop starts from a table-seeded ordering.
inline constexpr int kTrueInternalIterativeDeepeningMinimumDepth = 6;
inline constexpr int kProbCutMinDepth = 3;
inline constexpr int kProbCutStaticEvalBaseOffset = 160;
inline constexpr int kProbCutStaticEvalDepthOffset = 16;
inline constexpr int kProbCutBaseMargin = 241;
inline constexpr int kProbCutImprovingDiscount = 64;
inline constexpr int kProbCutImprovingDepthReduction = 5;
inline constexpr int kProbCutBaseDepthReduction = 3;
inline constexpr int kTranspositionProbCutMargin = 428;
inline constexpr int kSingularMinimumDepth = 8;
inline constexpr int kSingularTtDepthSlack = 3;
inline constexpr int kSingularMarginBase = 192;
inline constexpr int kSingularMarginTtPvBonus = 64;
inline constexpr int kSingularMarginDivisor = 64;
inline constexpr int kSingularDoubleExtensionMargin = 20;

// -----------------------------------------------------------------------------
// Correction history bounds
// -----------------------------------------------------------------------------
inline constexpr int kCorrectionUpdateMaxDepth = 8;
inline constexpr int kCorrectionUpdateMaxBonus = 48;

// -----------------------------------------------------------------------------
// Quiescence search
// -----------------------------------------------------------------------------
inline constexpr int kQuiescenceFutilityMargin = 200;
inline constexpr int kQuiescenceFutilityMoveLimit = 2;
// Captures whose static exchange value falls below this floor are pruned from
// the tactical frontier.
inline constexpr int kQuiescenceSeeThreshold = -74;
inline constexpr int kQuiescenceDeltaMargin = 100;

// -----------------------------------------------------------------------------
// Short timed root search & tablebases
// -----------------------------------------------------------------------------
inline constexpr int kIncompleteRootForcingMargin = 50;
inline constexpr auto kShortTimedFallbackMinimum = std::chrono::milliseconds{150};
inline constexpr auto kShortTimedFallbackThreshold = std::chrono::milliseconds{300};
// Root workers have enough startup/coordination cost that a forcing root with
// roughly half a second of requested time needs a bounded first qsearch pass
// to finish its serial root iteration.  This is a timing-policy boundary, not
// a change to fixed-depth or ordinary long-search qsearch.
inline constexpr auto kShortTimedSerialThreshold = std::chrono::milliseconds{500};

// Interior Syzygy WDL cutoffs are decisive but deliberately below the mate
// threshold: a tablebase win proves the result, not a mate distance, so it
// must never be advertised as a mate score.  The magnitude still dominates
// any static evaluation.
inline constexpr int kTablebaseInteriorWinScore = 90'000;
inline constexpr int kTablebaseInteriorLossScore = -90'000;
// Interior probing starts at or below this remaining depth when enabled.
inline constexpr int kMinimumSyzygyInteriorDepth = 1;

[[nodiscard]] constexpr bool high_history_move_excluded_from_lmr(
    const int history_score) noexcept {
    return history_score >= kHighHistoryLmrExclusionThreshold;
}

static_assert(kInfinity > kMateScore && kMateScore > kMateThreshold &&
                  kMateThreshold > kTablebaseInteriorWinScore &&
                  kTablebaseInteriorWinScore == -kTablebaseInteriorLossScore,
              "Search score bands must stay strictly ordered");
static_assert(kMinimumMultiPv >= 1 && kMinimumMultiPv <= kMaximumMultiPv &&
                  kMinimumSlowMoverPercent <= 100 && 100 <= kMaximumSlowMoverPercent,
              "Shared UCI option bounds must keep defaults in range");
static_assert(kReverseFutilityMinimumDepth >= 1 &&
                  kReverseFutilityMinimumDepth <= kReverseFutilityMaximumDepth &&
                  kReverseFutilityBetaBlendWeight + kReverseFutilityEvalBlendWeight ==
                      kReverseFutilityBlendDenominator,
              "Reverse futility blend weights must sum to denominator");
static_assert(kShortTimedFallbackMinimum < kShortTimedFallbackThreshold &&
                  kShortTimedFallbackThreshold < kShortTimedSerialThreshold,
              "Short-search timing thresholds must stay strictly ordered");
static_assert(high_history_move_excluded_from_lmr(kHighHistoryLmrExclusionThreshold) &&
                  !high_history_move_excluded_from_lmr(kHighHistoryLmrExclusionThreshold - 1),
              "High-history LMR exclusion threshold must be inclusive");

} // namespace koi::detail
