#pragma once

// UCI option catalog: the single source of truth for the advertised option
// order, defaults and bounds, shared by the handshake writer and the
// setoption handler.  Kept private (detail/) because it is protocol data, not
// an embedding API.

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>

#include "koi/detail/search_constants.hpp"

namespace koi::detail {

inline constexpr std::uint64_t kMaximumRandomSeed = 2'147'483'647;
inline constexpr std::uint64_t kMinimumHashMegabytes = 1;
inline constexpr std::uint64_t kMaximumHashMegabytes = 4'096;
inline constexpr std::uint64_t kMaximumContemptCp = 1'000;
inline constexpr std::uint64_t kMaximumBookDepth = 40;
inline constexpr std::uint64_t kMaximumBookSafetyDepth = 3;
inline constexpr std::uint64_t kMinimumSyzygyProbeDepth = 1;
inline constexpr std::uint64_t kMaximumSyzygyProbeDepth = 100;
inline constexpr std::uint64_t kMaximumSyzygyProbeLimit = 7;
inline constexpr std::uint64_t kMinimumSyzygyInteriorOptionDepth = 0;
inline constexpr std::uint64_t kMaximumSyzygyInteriorDepth = 100;

enum class UciOptionKind : std::uint8_t { check, spin, string, button, combo };

enum class UciOptionId : std::uint8_t {
    random_seed,
    hash,
    threads,
    analyse_mode,
    multi_pv,
    ponder,
    own_book,
    book_file,
    book_depth,
    book_random,
    book_safety,
    book_safety_depth,
    clear_hash,
    show_wdl,
    move_overhead,
    dynamic_overhead,
    slow_mover,
    contempt,
    syzygy_path,
    syzygy_probe_depth,
    syzygy_probe_limit,
    syzygy_interior_depth,
    syzygy_50_move_rule,
    eval_file,
    eval_mode,
    protocol,
    debug,
    debug_file,
};

struct UciOptionDescriptor {
    std::string_view name;
    UciOptionKind kind;
    UciOptionId id;
    std::string_view default_value;
    std::uint64_t minimum;
    std::uint64_t maximum;
    bool dynamic_maximum;
    bool advertised;
    std::string_view combo_values;
};

inline constexpr std::array<UciOptionDescriptor, 28> kUciOptions{{
    {"RandomSeed", UciOptionKind::spin, UciOptionId::random_seed, "0", 0,
     kMaximumRandomSeed, false, true, ""},
    {"Hash", UciOptionKind::spin, UciOptionId::hash, "512", kMinimumHashMegabytes,
     kMaximumHashMegabytes, false, true, ""},
    {"Threads", UciOptionKind::spin, UciOptionId::threads, "1", 1, 0, true, true, ""},
    {"UCI_AnalyseMode", UciOptionKind::check, UciOptionId::analyse_mode, "false", 0, 0, false,
     true, ""},
    {"MultiPV", UciOptionKind::spin, UciOptionId::multi_pv, "1", kMinimumMultiPv,
     kMaximumMultiPv, false, true, ""},
    {"Ponder", UciOptionKind::check, UciOptionId::ponder, "false", 0, 0, false, true, ""},
    {"OwnBook", UciOptionKind::check, UciOptionId::own_book, "false", 0, 0, false, true, ""},
    {"BookFile", UciOptionKind::string, UciOptionId::book_file, "book.bin", 0, 0, false, true, ""},
    {"BookDepth", UciOptionKind::spin, UciOptionId::book_depth, "16", 0, kMaximumBookDepth,
     false, true, ""},
    {"BookRandom", UciOptionKind::check, UciOptionId::book_random, "false", 0, 0, false, true, ""},
    {"BookSafety", UciOptionKind::check, UciOptionId::book_safety, "true", 0, 0, false, true, ""},
    {"BookSafetyDepth", UciOptionKind::spin, UciOptionId::book_safety_depth, "2", 0,
     kMaximumBookSafetyDepth, false, true, ""},
    {"Clear Hash", UciOptionKind::button, UciOptionId::clear_hash, "", 0, 0, false, true, ""},
    {"UCI_ShowWDL", UciOptionKind::check, UciOptionId::show_wdl, "false", 0, 0, false, true, ""},
    {"Move Overhead", UciOptionKind::spin, UciOptionId::move_overhead, "30", 0,
     kMaximumMoveOverheadMs, false, true, ""},
    {"Dynamic Overhead", UciOptionKind::check, UciOptionId::dynamic_overhead, "false", 0, 0,
     false, true, ""},
    {"Slow Mover", UciOptionKind::spin, UciOptionId::slow_mover, "100", kMinimumSlowMoverPercent,
     kMaximumSlowMoverPercent, false, true, ""},
    {"Contempt", UciOptionKind::spin, UciOptionId::contempt, "0", 0, kMaximumContemptCp, false,
     true, ""},
    {"SyzygyPath", UciOptionKind::string, UciOptionId::syzygy_path, "", 0, 0, false, true, ""},
    {"SyzygyProbeDepth", UciOptionKind::spin, UciOptionId::syzygy_probe_depth, "1",
     kMinimumSyzygyProbeDepth, kMaximumSyzygyProbeDepth, false, true, ""},
    {"SyzygyProbeLimit", UciOptionKind::spin, UciOptionId::syzygy_probe_limit, "7", 0,
     kMaximumSyzygyProbeLimit, false, true, ""},
    {"SyzygyInteriorDepth", UciOptionKind::spin, UciOptionId::syzygy_interior_depth, "0",
     kMinimumSyzygyInteriorOptionDepth, kMaximumSyzygyInteriorDepth, false, true, ""},
    {"Syzygy50MoveRule", UciOptionKind::check, UciOptionId::syzygy_50_move_rule, "true", 0, 0,
     false, true, ""},
    {"EvalFile", UciOptionKind::string, UciOptionId::eval_file, "", 0, 0, false, true, ""},
    {"EvalMode", UciOptionKind::combo, UciOptionId::eval_mode, "nnue", 0, 0, false, true,
     "var nnue var hce"},
    {"Protocol", UciOptionKind::combo, UciOptionId::protocol, "uci", 0, 0, false, true,
     "var uci var xboard"},
    {"Debug", UciOptionKind::check, UciOptionId::debug, "false", 0, 0, false, false, ""},
    {"DebugFile", UciOptionKind::string, UciOptionId::debug_file, "koi-debug.log", 0, 0, false,
     false, ""},
}};

[[nodiscard]] constexpr bool uci_option_name_equals(
    std::string_view left, std::string_view right) noexcept {
    if (left.size() != right.size()) {
        return false;
    }
    for (std::size_t index = 0; index < left.size(); ++index) {
        const auto lower = [](char c) noexcept -> unsigned char {
            const unsigned char u = static_cast<unsigned char>(c);
            return (u >= 'A' && u <= 'Z')
                ? static_cast<unsigned char>(u + ('a' - 'A'))
                : u;
        };
        if (lower(left[index]) != lower(right[index])) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] constexpr std::size_t find_uci_option_index(
    std::string_view name) noexcept {
    for (std::size_t index = 0; index < kUciOptions.size(); ++index) {
        if (uci_option_name_equals(kUciOptions[index].name, name)) {
            return index;
        }
    }
    return kUciOptions.size();
}

[[nodiscard]] constexpr const UciOptionDescriptor* find_uci_option(
    std::string_view name) noexcept {
    const std::size_t index = find_uci_option_index(name);
    return index < kUciOptions.size() ? &kUciOptions[index] : nullptr;
}

[[nodiscard]] constexpr bool parse_constexpr_uint64(
    std::string_view text, std::uint64_t& value) noexcept {
    if (text.empty()) {
        return false;
    }
    std::uint64_t parsed = 0;
    for (const char ch : text) {
        if (ch < '0' || ch > '9') {
            return false;
        }
        const std::uint64_t digit = static_cast<std::uint64_t>(ch - '0');
        if (parsed > (std::numeric_limits<std::uint64_t>::max() - digit) / 10ULL) {
            return false;
        }
        parsed = parsed * 10ULL + digit;
    }
    value = parsed;
    return true;
}

[[nodiscard]] constexpr bool combo_values_contain_default(
    std::string_view combo_values, std::string_view default_value) noexcept {
    if (default_value.empty()) {
        return false;
    }
    std::size_t pos = 0;
    while (pos < combo_values.size()) {
        while (pos < combo_values.size() && combo_values[pos] == ' ') {
            ++pos;
        }
        if (pos + 4 > combo_values.size() || combo_values.substr(pos, 4) != "var ") {
            return false;
        }
        pos += 4;
        const std::size_t next = combo_values.find(" var ", pos);
        const std::string_view entry = (next == std::string_view::npos)
            ? combo_values.substr(pos)
            : combo_values.substr(pos, next - pos);
        if (entry == default_value) {
            return true;
        }
        if (next == std::string_view::npos) {
            break;
        }
        pos = next + 1;
    }
    return false;
}

[[nodiscard]] constexpr bool uci_option_catalog_valid() noexcept {
    for (std::size_t i = 0; i < kUciOptions.size(); ++i) {
        const UciOptionDescriptor& opt = kUciOptions[i];
        if (opt.name.empty()) {
            return false;
        }
        if (opt.kind == UciOptionKind::button && !opt.default_value.empty()) {
            return false;
        }
        if (opt.kind == UciOptionKind::check &&
            opt.default_value != "true" && opt.default_value != "false") {
            return false;
        }
        if (opt.kind == UciOptionKind::spin) {
            std::uint64_t parsed_default = 0;
            if (!parse_constexpr_uint64(opt.default_value, parsed_default)) {
                return false;
            }
            if (!opt.dynamic_maximum && opt.minimum > opt.maximum) {
                return false;
            }
            if (parsed_default < opt.minimum ||
                (!opt.dynamic_maximum && parsed_default > opt.maximum)) {
                return false;
            }
        }
        if (opt.kind == UciOptionKind::combo &&
            (opt.combo_values.empty() ||
             !combo_values_contain_default(opt.combo_values, opt.default_value))) {
            return false;
        }
        for (std::size_t j = i + 1; j < kUciOptions.size(); ++j) {
            if (opt.id == kUciOptions[j].id ||
                uci_option_name_equals(opt.name, kUciOptions[j].name)) {
                return false;
            }
        }
    }
    return true;
}

static_assert(uci_option_catalog_valid(),
              "kUciOptions must contain unique, well-formed option definitions");
static_assert(find_uci_option_index("hash") < kUciOptions.size() &&
              kUciOptions[find_uci_option_index("hash")].id == UciOptionId::hash &&
              find_uci_option("HASH") != nullptr &&
              find_uci_option("HASH")->id == UciOptionId::hash &&
              find_uci_option("nonexistent") == nullptr &&
              find_uci_option_index("nonexistent") == kUciOptions.size());

} // namespace koi::detail
