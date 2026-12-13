#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "koi/game_state.hpp"

namespace koi {

enum class SyzygyWdl : std::int8_t {
    loss = -2,
    blessed_loss = -1,
    draw = 0,
    cursed_win = 1,
    win = 2,
};

struct SyzygyScore {
    int score_cp = 0;
    std::optional<int> mate;
};

[[nodiscard]] SyzygyScore syzygy_score(SyzygyWdl wdl) noexcept;
// Score for a decisive *root* tablebase result. It uses the same 90 000 cp band
// as the interior tablebase cutoffs and never reports a mate distance, so a
// long tablebase win is not advertised as `mate 1`.
[[nodiscard]] SyzygyScore syzygy_root_score(SyzygyWdl wdl) noexcept;
// Win/draw/loss triplet in permill for UCI `wdl` output. Cursed wins and
// blessed losses are reported as draws, matching Fathom's 50-move-rule-aware
// classification.
[[nodiscard]] std::array<int, 3> syzygy_wdl_permill(SyzygyWdl wdl) noexcept;
[[nodiscard]] SyzygyWdl syzygy_wdl_from_rank(int rank) noexcept;

struct SyzygyRootResult {
    SyzygyWdl wdl = SyzygyWdl::draw;
    SyzygyScore score{};
    std::vector<Move> moves;
};

// Locates a Syzygy table directory beside the engine executable.  The search
// checks conventional directory names in order (`syzygy`, `syzygy345`,
// `tablebases`, `3-4-5`) and requires at least one `.rtbw`/`.rtbz` file.  The
// returned path is absolute/canonical on success.  This is only a discovery
// helper: the caller decides whether to load the tables (the UCI layer does so
// lazily, and an explicit SyzygyPath disables the automatic path).
[[nodiscard]] std::optional<std::filesystem::path> discover_syzygy_directory(
    const std::filesystem::path& executable_directory);

// Classification of one Syzygy directory for the UCI fail-closed checks.
// `empty` means the directory exists but has no `.rtbw`/`.rtbz` files;
// `corrupt` means it has at least one table file whose magic bytes are wrong.
enum class SyzygyDirectoryStatus : std::uint8_t {
    missing,
    empty,
    usable,
    corrupt,
    unreadable,
};

// Why a SyzygyTablebase instance did or did not become usable.  Fathom is
// process-global and accepts only one path at a time, so a second instance with
// a different path is a path conflict, not "no tables": report that distinctly
// instead of misdiagnosing a working installation.
enum class SyzygyLoadStatus : std::uint8_t {
    disabled,
    loaded,
    empty_path,
    path_not_directory,
    path_conflict,
    no_tables,
    init_failed,
};

#if defined(_WIN32)
inline constexpr char kSyzygyPathSeparator = ';';
#else
inline constexpr char kSyzygyPathSeparator = ':';
#endif

// Expected canonical size for a standard 3-4-5 man Syzygy table file name
// (for example "KQvK.rtbw"); std::nullopt for unknown names such as 6-man
// tables.  Used to reject truncated/oversized files before Fathom maps them.
[[nodiscard]] std::optional<std::uint64_t> expected_standard_syzygy_size(
    std::string_view filename);

[[nodiscard]] SyzygyDirectoryStatus syzygy_directory_status(
    const std::filesystem::path& directory);

struct SyzygyPathCheck {
    SyzygyDirectoryStatus status = SyzygyDirectoryStatus::missing;
    std::filesystem::path problematic_component;
};

// Validates either a single Syzygy directory or a platform-separated path list
// (`;` on Windows, `:` on POSIX). Fails closed on the first corrupt or
// unreadable component and reports that component in `problematic_component`.
[[nodiscard]] SyzygyPathCheck inspect_syzygy_path(const std::filesystem::path& path);

// True when `directory` contains at least one `.rtbw`/`.rtbz` file and every
// such file starts with the standard Syzygy magic bytes for its format.  Fathom
// registers tables by filename alone, so a corrupt zero-filled file would be
// "enabled" and only fail later (printing `Corrupted table.` to stderr); the
// UCI layer validates first and fails closed instead.
[[nodiscard]] bool is_usable_syzygy_directory(const std::filesystem::path& directory);

// True when a single Syzygy directory or platform-separated path list has at
// least one usable component and no corrupt or unreadable component.
[[nodiscard]] bool is_usable_syzygy_path(const std::filesystem::path& path);

class SyzygyTablebase {
public:
    // Fathom is process-global; instances share one acquired path and release it
    // only after the final enabled instance is destroyed.
    SyzygyTablebase(std::filesystem::path path = {}, std::uint8_t probe_limit = 7,
                    std::uint8_t probe_depth = 1, bool fifty_move_rule = true);
    ~SyzygyTablebase();

    SyzygyTablebase(const SyzygyTablebase&) = delete;
    SyzygyTablebase& operator=(const SyzygyTablebase&) = delete;

    [[nodiscard]] bool enabled() const noexcept;
    // Why the instance is (not) probing; stable for the instance lifetime.
    [[nodiscard]] SyzygyLoadStatus load_status() const noexcept;
    // Largest table registered in the loaded directory (0 when disabled).
    // While this instance is enabled Fathom cannot be re-initialised, so the
    // underlying TB_LARGEST global is stable and safe to read.
    [[nodiscard]] int large_table_limit() const noexcept;
    // Cheap pre-gate for tree probes.  It only consults the native piece count
    // and castling rights, so callers can skip building a TablebaseSnapshot and
    // running the full bitboard validation for positions that cannot be probed.
    // A true result is permissive: probe/root probing still validates fully.
    [[nodiscard]] bool probe_eligible(const GameState& state) const noexcept;
    [[nodiscard]] bool supports(const TablebaseSnapshot& snapshot) const noexcept;
    // Stockfish-compatible minimum-depth semantics: the root probe is used when
    // the search depth reaches SyzygyProbeDepth (default 1, i.e. always).
    [[nodiscard]] bool allows_depth(int depth) const noexcept;
    // Policy-only updates: these do not change what Fathom has loaded, so they
    // must not tear down and re-initialise the process-global registry (which
    // would cancel a running search).  Atomic so an in-flight search may read
    // them safely.
    void set_probe_depth(std::uint8_t depth) noexcept;
    void set_fifty_move_rule(bool enabled) noexcept;
    [[nodiscard]] std::uint8_t probe_limit() const noexcept;
    [[nodiscard]] std::uint8_t probe_depth() const noexcept;
    [[nodiscard]] bool fifty_move_rule() const noexcept;
    [[nodiscard]] bool uses_clock_aware_root_probe() const noexcept;
    // Fathom documents tb_probe_wdl as thread safe, so no adapter lock is taken
    // here.  Root probing uses tb_probe_root, which is documented NOT thread
    // safe and therefore stays serialised inside this adapter.
    [[nodiscard]] std::optional<SyzygyWdl> probe_wdl(const TablebaseSnapshot& snapshot) const noexcept;
    [[nodiscard]] std::optional<SyzygyRootResult> probe_root(
        const GameState& state, std::span<const Move> allowed_moves = {}) const noexcept;
    [[nodiscard]] std::uint64_t hits() const noexcept;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace koi
