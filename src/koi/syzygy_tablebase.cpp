#include "koi/syzygy_tablebase.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <tbprobe.h>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace koi {

namespace {

using NativeString = std::filesystem::path::string_type;
using NativeChar = std::filesystem::path::value_type;
using NativeStringView = std::basic_string_view<NativeChar>;

constexpr NativeChar kNativeSyzygySeparator = static_cast<NativeChar>(kSyzygyPathSeparator);

std::mutex& fathom_mutex() {
    static std::mutex mutex;
    return mutex;
}

struct FathomOwnership {
    std::filesystem::path path;
    std::size_t users = 0;
    int largest_table = 0;
};

FathomOwnership& fathom_ownership() {
    static FathomOwnership ownership;
    return ownership;
}

std::filesystem::path normalized_path(const std::filesystem::path& path) {
    std::error_code error;
    const auto normalized = std::filesystem::weakly_canonical(path, error);
    return error ? path.lexically_normal() : normalized;
}

#if defined(_WIN32)
std::optional<std::string> try_wide_to_acp_lossless(const std::wstring& wide) {
    if (wide.empty()) {
        return std::string{};
    }
    if (wide.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        return std::nullopt;
    }
    if (::GetACP() == CP_UTF8) {
        // When the process active code page is UTF-8 (via application manifest),
        // WideCharToMultiByte rejects WC_NO_BEST_FIT_CHARS and non-null
        // lpUsedDefaultChar with ERROR_INVALID_FLAGS.
        const int needed = ::WideCharToMultiByte(
            CP_UTF8, WC_ERR_INVALID_CHARS, wide.data(), static_cast<int>(wide.size()),
            nullptr, 0, nullptr, nullptr);
        if (needed <= 0) {
            return std::nullopt;
        }
        std::string out(static_cast<std::size_t>(needed), '\0');
        const int written = ::WideCharToMultiByte(
            CP_UTF8, WC_ERR_INVALID_CHARS, wide.data(), static_cast<int>(wide.size()),
            out.data(), needed, nullptr, nullptr);
        if (written != needed) {
            return std::nullopt;
        }
        return out;
    }
    BOOL used_default = FALSE;
    const int needed = ::WideCharToMultiByte(
        CP_ACP, WC_NO_BEST_FIT_CHARS, wide.data(), static_cast<int>(wide.size()),
        nullptr, 0, nullptr, &used_default);
    if (needed <= 0 || used_default != FALSE) {
        return std::nullopt;
    }
    std::string out(static_cast<std::size_t>(needed), '\0');
    used_default = FALSE;
    const int written = ::WideCharToMultiByte(
        CP_ACP, WC_NO_BEST_FIT_CHARS, wide.data(), static_cast<int>(wide.size()),
        out.data(), needed, nullptr, &used_default);
    if (written != needed || used_default != FALSE) {
        return std::nullopt;
    }
    return out;
}
#endif

// Fathom's tb_init takes a narrow C string and passes it to ANSI/POSIX open
// APIs. On Windows, std::filesystem::path::string() throws std::system_error
// for characters outside the active code page. Convert losslessly to the
// narrow encoding (falling back to the NTFS 8.3 short path on Windows when
// available), or return nullopt so the caller fails closed without throwing.
std::optional<std::string> try_narrow_fathom_component(const std::filesystem::path& path) {
#if defined(_WIN32)
    const std::wstring& wide = path.native();
    if (auto direct = try_wide_to_acp_lossless(wide); direct.has_value()) {
        return direct;
    }
    const DWORD short_len = ::GetShortPathNameW(wide.c_str(), nullptr, 0);
    if (short_len == 0) {
        return std::nullopt;
    }
    std::wstring short_path(static_cast<std::size_t>(short_len), L'\0');
    const DWORD written = ::GetShortPathNameW(wide.c_str(), short_path.data(), short_len);
    if (written == 0 || written >= short_len) {
        return std::nullopt;
    }
    short_path.resize(static_cast<std::size_t>(written));
    return try_wide_to_acp_lossless(short_path);
#else
    return path.string();
#endif
}

// Fathom's tb_init has an out-of-bounds read in its path-list splitter when the
// list ends with a separator (or contains only separators): it allocates
// strlen+1 bytes, overwrites every separator with NUL, then scans for a
// non-empty component past the terminator.  A user can send `SyzygyPath ;;;`
// or a plain trailing separator, so the list is normalised here first: empty
// components are dropped and a list with no components becomes empty (which
// Fathom treats as "no tables").  This is fail-closed and does not change the
// meaning of any valid component.
template <typename Callback>
bool for_each_native_path_component(const NativeStringView text, Callback&& callback) {
    std::size_t begin = 0;
    while (begin <= text.size()) {
        const std::size_t end = text.find(kNativeSyzygySeparator, begin);
        const std::size_t length =
            (end == NativeStringView::npos ? text.size() : end) - begin;
        if (length != 0 && !callback(text.substr(begin, length))) {
            return false;
        }
        if (end == NativeStringView::npos) {
            break;
        }
        begin = end + 1;
    }
    return true;
}

NativeString sanitized_native_path_list(NativeStringView text) {
    NativeString result;
    result.reserve(text.size());
    (void)for_each_native_path_component(text, [&](const NativeStringView component) {
        if (!result.empty()) {
            result.push_back(kNativeSyzygySeparator);
        }
        result.append(component);
        return true;
    });
    return result;
}

constexpr bool is_native_path_list(NativeStringView text) noexcept {
    return text.contains(kNativeSyzygySeparator);
}

std::optional<std::string> build_fathom_narrow_list(NativeStringView sanitized_list) {
    std::string narrow;
    const bool ok = for_each_native_path_component(
        sanitized_list, [&](const NativeStringView component) {
            const std::filesystem::path entry(component);
            const auto encoded = try_narrow_fathom_component(entry);
            if (!encoded.has_value()) {
                return false;
            }
            if (!narrow.empty()) {
                narrow.push_back(kSyzygyPathSeparator);
            }
            narrow.append(*encoded);
            return true;
        });
    return ok ? std::optional<std::string>{std::move(narrow)} : std::nullopt;
}

struct FathomAcquireResult {
    SyzygyLoadStatus status = SyzygyLoadStatus::disabled;
    int largest_table = 0;
};

FathomAcquireResult acquire_fathom(const std::filesystem::path& raw_path) {
    const NativeString sanitized = sanitized_native_path_list(raw_path.native());
    if (sanitized.empty()) {
        return {SyzygyLoadStatus::empty_path, 0};
    }
    std::lock_guard lock(fathom_mutex());
    FathomOwnership& ownership = fathom_ownership();
    // A path list is not a directory: canonicalising the whole string would
    // mangle it before Fathom's own splitter sees it.
    const bool path_list = is_native_path_list(sanitized);
    const std::filesystem::path normalized =
        path_list ? std::filesystem::path(sanitized)
                  : normalized_path(std::filesystem::path(sanitized));
    if (ownership.users != 0) {
        if (ownership.path != normalized) {
            return {SyzygyLoadStatus::path_conflict, 0};
        }
        ++ownership.users;
        return {SyzygyLoadStatus::loaded, ownership.largest_table};
    }

    const std::optional<std::string> narrow_path = path_list
        ? build_fathom_narrow_list(sanitized)
        : try_narrow_fathom_component(normalized);
    if (!narrow_path.has_value() || narrow_path->empty()) {
        return {SyzygyLoadStatus::init_failed, 0};
    }
    const bool initialized = tb_init(narrow_path->c_str());
    if (!initialized) {
        return {SyzygyLoadStatus::init_failed, 0};
    }
    const int largest = static_cast<int>(TB_LARGEST);
    if (largest == 0) {
        tb_free();
        return {SyzygyLoadStatus::no_tables, 0};
    }
    ownership.path = normalized;
    ownership.users = 1;
    ownership.largest_table = largest;
    return {SyzygyLoadStatus::loaded, largest};
}

void release_fathom() noexcept {
    std::lock_guard lock(fathom_mutex());
    FathomOwnership& ownership = fathom_ownership();
    if (ownership.users == 0) {
        return;
    }
    --ownership.users;
    if (ownership.users == 0) {
        tb_free();
        ownership.path.clear();
        ownership.largest_table = 0;
    }
}

std::optional<Move> move_from_fathom(const TbMove move) noexcept {
    const Square from = Square::from_index(static_cast<std::uint8_t>(TB_MOVE_FROM(move)));
    const Square to = Square::from_index(static_cast<std::uint8_t>(TB_MOVE_TO(move)));
    Promotion promotion = Promotion::none;
    switch (TB_MOVE_PROMOTES(move)) {
    case TB_PROMOTES_KNIGHT: promotion = Promotion::knight; break;
    case TB_PROMOTES_BISHOP: promotion = Promotion::bishop; break;
    case TB_PROMOTES_ROOK: promotion = Promotion::rook; break;
    case TB_PROMOTES_QUEEN: promotion = Promotion::queen; break;
    case TB_PROMOTES_NONE: break;
    default: return std::nullopt;
    }
    return Move{from, to, promotion};
}

constexpr void native_bitboards(const TablebaseSnapshot& snapshot, std::uint64_t& white,
                                std::uint64_t& black, std::uint64_t& kings, std::uint64_t& queens,
                                std::uint64_t& rooks, std::uint64_t& bishops, std::uint64_t& knights,
                                std::uint64_t& pawns) noexcept {
    white = black = kings = queens = rooks = bishops = knights = pawns = 0;
    for (std::size_t color = 0; color < 2; ++color) {
        const std::uint64_t color_bits = snapshot.piece_bitboards[color][0] |
            snapshot.piece_bitboards[color][1] | snapshot.piece_bitboards[color][2] |
            snapshot.piece_bitboards[color][3] | snapshot.piece_bitboards[color][4] |
            snapshot.piece_bitboards[color][5];
        if (color == 0) white = color_bits; else black = color_bits;
        kings |= snapshot.piece_bitboards[color][5];
        queens |= snapshot.piece_bitboards[color][4];
        rooks |= snapshot.piece_bitboards[color][3];
        bishops |= snapshot.piece_bitboards[color][2];
        knights |= snapshot.piece_bitboards[color][1];
        pawns |= snapshot.piece_bitboards[color][0];
    }
}

constexpr unsigned native_ep(const TablebaseSnapshot& snapshot) noexcept {
    return snapshot.en_passant_square.index() < Square::kInvalid ?
        static_cast<unsigned>(snapshot.en_passant_square.index()) : 0;
}

constexpr bool valid_snapshot(const TablebaseSnapshot& snapshot) noexcept {
    if (snapshot.side_to_move != Color::white && snapshot.side_to_move != Color::black) {
        return false;
    }

    std::uint64_t occupied = 0;
    for (const auto& colors : snapshot.piece_bitboards) {
        for (const std::uint64_t pieces : colors) {
            if ((occupied & pieces) != 0) {
                return false;
            }
            occupied |= pieces;
        }
    }

    const std::uint64_t white_kings =
        snapshot.piece_bitboards[0][static_cast<std::size_t>(PieceType::king) - 1];
    const std::uint64_t black_kings =
        snapshot.piece_bitboards[1][static_cast<std::size_t>(PieceType::king) - 1];
    if (std::popcount(white_kings) != 1 || std::popcount(black_kings) != 1) {
        return false;
    }
    const int white_king = std::countr_zero(white_kings);
    const int black_king = std::countr_zero(black_kings);
    const int file_delta = (white_king & 7) - (black_king & 7);
    const int rank_delta = (white_king >> 3) - (black_king >> 3);
    if (file_delta >= -1 && file_delta <= 1 && rank_delta >= -1 && rank_delta <= 1) {
        return false;
    }

    constexpr std::uint64_t kBackRanks = 0xFF000000000000FFULL;
    const std::uint64_t pawns = snapshot.piece_bitboards[0][0] | snapshot.piece_bitboards[1][0];
    if ((pawns & kBackRanks) != 0) {
        return false;
    }

    if (snapshot.en_passant_square.index() >= Square::kInvalid) {
        return true;
    }
    if (snapshot.halfmove_clock != 0) {
        return false;
    }

    const int target = snapshot.en_passant_square.index();
    const bool white_to_move = snapshot.side_to_move == Color::white;
    if ((white_to_move && (target >> 3) != 5) || (!white_to_move && (target >> 3) != 2)) {
        return false;
    }
    const std::uint64_t target_bit = std::uint64_t{1} << target;
    if ((occupied & target_bit) != 0) {
        return false;
    }

    const int pawn_square = target + (white_to_move ? -8 : 8);
    const int origin_square = target + (white_to_move ? 8 : -8);
    if (pawn_square < 0 || pawn_square >= 64 || origin_square < 0 || origin_square >= 64) {
        return false;
    }
    const std::size_t pawn_color = white_to_move ? 1 : 0;
    const std::uint64_t pawn_bit = std::uint64_t{1} << pawn_square;
    const std::uint64_t origin_bit = std::uint64_t{1} << origin_square;
    return (snapshot.piece_bitboards[pawn_color][0] & pawn_bit) != 0 &&
        (occupied & origin_bit) == 0;
}

static_assert([]() constexpr {
    // Path-list separator detection.
    const NativeChar sep_only[2] = {kNativeSyzygySeparator, NativeChar{0}};
    const NativeChar plain_dir[3] = {NativeChar{'t'}, NativeChar{'b'}, NativeChar{0}};
    if (!is_native_path_list(NativeStringView(sep_only, 1)) ||
        is_native_path_list(NativeStringView(plain_dir, 2))) {
        return false;
    }

    // Minimal valid K vs K snapshot: white Ke1 (4), black Ke8 (60).
    TablebaseSnapshot base{};
    base.piece_bitboards[0][5] = std::uint64_t{1} << 4;
    base.piece_bitboards[1][5] = std::uint64_t{1} << 60;
    base.side_to_move = Color::white;
    if (!valid_snapshot(base) || native_ep(base) != 0U) {
        return false;
    }

    // native_bitboards must aggregate color and piece planes without loss.
    std::uint64_t white = 0, black = 0, kings = 0, queens = 0, rooks = 0,
                  bishops = 0, knights = 0, pawns = 0;
    native_bitboards(base, white, black, kings, queens, rooks, bishops, knights, pawns);
    if (white != (std::uint64_t{1} << 4) || black != (std::uint64_t{1} << 60) ||
        kings != ((std::uint64_t{1} << 4) | (std::uint64_t{1} << 60)) ||
        (queens | rooks | bishops | knights | pawns) != 0ULL) {
        return false;
    }

    // Adjacent kings must be rejected.
    TablebaseSnapshot adjacent = base;
    adjacent.piece_bitboards[1][5] = std::uint64_t{1} << 12; // e2 adjacent to e1
    if (valid_snapshot(adjacent)) {
        return false;
    }

    // Missing king must be rejected.
    TablebaseSnapshot no_black_king = base;
    no_black_king.piece_bitboards[1][5] = 0ULL;
    if (valid_snapshot(no_black_king)) {
        return false;
    }

    // Overlapping piece planes must be rejected.
    TablebaseSnapshot overlap = base;
    overlap.piece_bitboards[0][3] = std::uint64_t{1} << 4; // rook on Ke1
    if (valid_snapshot(overlap)) {
        return false;
    }

    // Back-rank pawn must be rejected.
    TablebaseSnapshot rank1_pawn = base;
    rank1_pawn.piece_bitboards[0][0] = std::uint64_t{1} << 0; // a1
    if (valid_snapshot(rank1_pawn)) {
        return false;
    }

    // Valid en-passant snapshot: white to move, EP target e6 (44), black pawn on e5 (36),
    // empty e7 (52), halfmove_clock == 0.
    TablebaseSnapshot valid_ep = base;
    valid_ep.piece_bitboards[1][0] = std::uint64_t{1} << 36;
    valid_ep.en_passant_square = Square::from_index(44);
    if (!valid_snapshot(valid_ep) || native_ep(valid_ep) != 44U) {
        return false;
    }

    // En-passant with non-zero halfmove clock, wrong rank, blocked origin, or missing pawn fails.
    TablebaseSnapshot bad_ep_clock = valid_ep;
    bad_ep_clock.halfmove_clock = 1;
    TablebaseSnapshot bad_ep_rank = valid_ep;
    bad_ep_rank.en_passant_square = Square::from_index(20); // rank 3 for White to move
    TablebaseSnapshot bad_ep_origin = valid_ep;
    bad_ep_origin.piece_bitboards[0][1] = std::uint64_t{1} << 52; // knight on e7 origin
    TablebaseSnapshot bad_ep_missing = valid_ep;
    bad_ep_missing.piece_bitboards[1][0] = 0ULL;
    return !valid_snapshot(bad_ep_clock) && !valid_snapshot(bad_ep_rank) &&
           !valid_snapshot(bad_ep_origin) && !valid_snapshot(bad_ep_missing);
}(), "Syzygy TablebaseSnapshot validation and bitboard projection invariants must hold");

} // namespace

class SyzygyTablebase::Impl {
public:
    std::filesystem::path path;
    std::uint8_t probe_limit = 7;
    std::atomic<std::uint8_t> probe_depth{1};
    std::atomic_bool fifty_move_rule{true};
    bool enabled = false;
    int largest_table = 0;
    SyzygyLoadStatus status = SyzygyLoadStatus::disabled;
    std::atomic<std::uint64_t> hits = 0;
};

SyzygyScore syzygy_score(const SyzygyWdl wdl) noexcept {
    switch (wdl) {
    case SyzygyWdl::win:
        // Stay inside the 90 000 tablebase band: kMateThreshold is 99 000 and
        // consumers classify >= that as a mate score.
        return {90'000, 1};
    case SyzygyWdl::loss:
        return {-90'000, -1};
    case SyzygyWdl::cursed_win:
        return {1, std::nullopt};
    case SyzygyWdl::blessed_loss:
        return {-1, std::nullopt};
    case SyzygyWdl::draw:
        return {0, std::nullopt};
    }
    return {};
}

SyzygyScore syzygy_root_score(const SyzygyWdl wdl) noexcept {
    switch (wdl) {
    case SyzygyWdl::win:
        return {90'000, std::nullopt};
    case SyzygyWdl::loss:
        return {-90'000, std::nullopt};
    default:
        // Draws, cursed wins, and blessed losses keep their near-zero scores
        // and never advertise a mate distance.
        return syzygy_score(wdl);
    }
}

std::array<int, 3> syzygy_wdl_permill(const SyzygyWdl wdl) noexcept {
    switch (wdl) {
    case SyzygyWdl::win:
        return {1'000, 0, 0};
    case SyzygyWdl::loss:
        return {0, 0, 1'000};
    case SyzygyWdl::cursed_win:
    case SyzygyWdl::blessed_loss:
    case SyzygyWdl::draw:
        return {0, 1'000, 0};
    }
    return {0, 1'000, 0};
}

SyzygyWdl syzygy_wdl_from_rank(const int rank) noexcept {
    // Fathom's root ranks use |rank| >= 1000 for a win that converts inside the
    // 50-move rule and 900..999 for a DTZ-optimal win that only converts if the
    // opponent cooperates (v + cnt50 > 99 or a repetition). Its own root probe
    // treats |rank| >= 900 as decisive, so classify on the same boundary instead
    // of demoting 900..999 to cursed wins.
    if (rank >= 900) return SyzygyWdl::win;
    if (rank > 0) return SyzygyWdl::cursed_win;
    if (rank <= -900) return SyzygyWdl::loss;
    if (rank < 0) return SyzygyWdl::blessed_loss;
    return SyzygyWdl::draw;
}

SyzygyTablebase::SyzygyTablebase(std::filesystem::path path, const std::uint8_t probe_limit,
                                 const std::uint8_t probe_depth, const bool fifty_move_rule)
    : impl_(std::make_unique<Impl>()) {
    impl_->path = std::move(path);
    // The vendored Fathom snapshot supports seven-man tables, so the default
    // probes every table the user may have installed (Stockfish defaults to 7
    // as well); an explicit lower limit is still honoured.
    impl_->probe_limit = std::clamp<std::uint8_t>(probe_limit, 0, 7);
    impl_->probe_depth.store(std::clamp<std::uint8_t>(probe_depth, 1, 100),
                             std::memory_order_relaxed);
    impl_->fifty_move_rule.store(fifty_move_rule, std::memory_order_relaxed);
    if (impl_->path.empty()) {
        impl_->status = SyzygyLoadStatus::empty_path;
        return;
    }
    if (impl_->probe_limit == 0) {
        impl_->status = SyzygyLoadStatus::disabled;
        return;
    }
    std::error_code path_error;
    // Fathom accepts a platform path list and splits it itself (SEP_CHAR:
    // ';' on Windows, ':' elsewhere).  A list is not a directory, so the
    // single-directory readability gate must not reject it up front.
    const bool path_list = is_native_path_list(impl_->path.native());
    const bool readable_directory =
        path_list || std::filesystem::is_directory(impl_->path, path_error);
    if (path_error || !readable_directory) {
        impl_->status = SyzygyLoadStatus::path_not_directory;
        return;
    }
    const FathomAcquireResult acquired = acquire_fathom(impl_->path);
    impl_->status = acquired.status;
    impl_->largest_table = acquired.largest_table;
    impl_->enabled = impl_->status == SyzygyLoadStatus::loaded;
}

SyzygyTablebase::~SyzygyTablebase() {
    if (impl_->enabled) {
        release_fathom();
    }
}

bool SyzygyTablebase::enabled() const noexcept { return impl_->enabled; }

SyzygyLoadStatus SyzygyTablebase::load_status() const noexcept { return impl_->status; }

int SyzygyTablebase::large_table_limit() const noexcept {
    return impl_->enabled ? impl_->largest_table : 0;
}

bool SyzygyTablebase::probe_eligible(const GameState& state) const noexcept {
    if (!impl_->enabled || state.castling_rights() != 0) {
        return false;
    }
    const std::size_t pieces = state.piece_count();
    if (pieces == 0 || pieces > impl_->probe_limit || pieces > 7) {
        return false;
    }
    const int largest = large_table_limit();
    return largest > 0 && pieces <= static_cast<std::size_t>(largest);
}

bool SyzygyTablebase::supports(const TablebaseSnapshot& snapshot) const noexcept {
    return valid_snapshot(snapshot) && snapshot.castling_rights == 0 &&
        snapshot.piece_count() <= impl_->probe_limit &&
        snapshot.piece_count() <= 7;
}

bool SyzygyTablebase::allows_depth(const int depth) const noexcept {
    // Minimum-depth gate: probe once the search reaches the requested depth.
    return depth >= static_cast<int>(impl_->probe_depth.load(std::memory_order_relaxed));
}

void SyzygyTablebase::set_probe_depth(const std::uint8_t depth) noexcept {
    impl_->probe_depth.store(std::clamp<std::uint8_t>(depth, 1, 100),
                             std::memory_order_relaxed);
}

void SyzygyTablebase::set_fifty_move_rule(const bool enabled) noexcept {
    impl_->fifty_move_rule.store(enabled, std::memory_order_relaxed);
}

std::uint8_t SyzygyTablebase::probe_limit() const noexcept { return impl_->probe_limit; }
std::uint8_t SyzygyTablebase::probe_depth() const noexcept {
    return impl_->probe_depth.load(std::memory_order_relaxed);
}
bool SyzygyTablebase::fifty_move_rule() const noexcept {
    return impl_->fifty_move_rule.load(std::memory_order_relaxed);
}
bool SyzygyTablebase::uses_clock_aware_root_probe() const noexcept {
    return impl_->fifty_move_rule.load(std::memory_order_relaxed);
}

std::optional<SyzygyWdl> SyzygyTablebase::probe_wdl(
    const TablebaseSnapshot& snapshot) const noexcept {
    if (!enabled() || !supports(snapshot) ||
        (impl_->fifty_move_rule.load(std::memory_order_relaxed) && snapshot.halfmove_clock != 0)) {
        return std::nullopt;
    }
    std::uint64_t white, black, kings, queens, rooks, bishops, knights, pawns;
    native_bitboards(snapshot, white, black, kings, queens, rooks, bishops, knights, pawns);
    // tb_probe_wdl is documented as thread safe (third_party/fathom/tbprobe.h),
    // so interior probes may run concurrently without the process lock.
    const unsigned result = tb_probe_wdl(white, black, kings, queens, rooks, bishops,
                                         knights, pawns, 0, snapshot.castling_rights,
                                         native_ep(snapshot), snapshot.side_to_move == Color::white);
    if (result == TB_RESULT_FAILED) {
        return std::nullopt;
    }
    impl_->hits.fetch_add(1, std::memory_order_relaxed);
    switch (TB_GET_WDL(result)) {
    case TB_LOSS: return SyzygyWdl::loss;
    case TB_BLESSED_LOSS: return SyzygyWdl::blessed_loss;
    case TB_DRAW: return SyzygyWdl::draw;
    case TB_CURSED_WIN: return SyzygyWdl::cursed_win;
    case TB_WIN: return SyzygyWdl::win;
    default: return std::nullopt;
    }
}

std::optional<SyzygyRootResult> SyzygyTablebase::probe_root(
    const GameState& state, const std::span<const Move> allowed_moves) const noexcept {
    const TablebaseSnapshot snapshot = state.tablebase_snapshot();
    if (!enabled() || !supports(snapshot)) {
        return std::nullopt;
    }
    std::uint64_t white, black, kings, queens, rooks, bishops, knights, pawns;
    native_bitboards(snapshot, white, black, kings, queens, rooks, bishops, knights, pawns);
    TbRootMoves root_moves{};
    int probe_succeeded = 0;
    {
        // tb_probe_root is documented as NOT thread safe, so root probes stay
        // serialised against each other and against Fathom lifetime changes.
        std::lock_guard lock(fathom_mutex());
        if (impl_->fifty_move_rule.load(std::memory_order_relaxed)) {
            probe_succeeded = tb_probe_root_dtz(
                white, black, kings, queens, rooks, bishops, knights, pawns,
                snapshot.halfmove_clock, snapshot.castling_rights,
                native_ep(snapshot), snapshot.side_to_move == Color::white,
                state.is_repetition_sensitive(), true, &root_moves);
            if (probe_succeeded == 0) {
                root_moves = {};
                probe_succeeded = tb_probe_root_wdl(
                    white, black, kings, queens, rooks, bishops, knights, pawns,
                    snapshot.halfmove_clock, snapshot.castling_rights,
                    native_ep(snapshot), snapshot.side_to_move == Color::white,
                    true, &root_moves);
            }
        } else {
            probe_succeeded = tb_probe_root_wdl(
                white, black, kings, queens, rooks, bishops, knights, pawns,
                snapshot.halfmove_clock, snapshot.castling_rights,
                native_ep(snapshot), snapshot.side_to_move == Color::white,
                false, &root_moves);
        }
    }
    if (probe_succeeded == 0 || root_moves.size == 0 || root_moves.size > TB_MAX_MOVES) {
        return std::nullopt;
    }
    const auto permitted = [&allowed_moves](const Move& move) {
        return allowed_moves.empty() || std::ranges::contains(allowed_moves, move);
    };
    int best_rank = std::numeric_limits<int>::min();
    std::vector<Move> best_moves;
    for (unsigned index = 0; index < root_moves.size; ++index) {
        const auto move = move_from_fathom(root_moves.moves[index].move);
        if (!move.has_value() || !permitted(*move) || !state.is_legal(*move)) {
            continue;
        }
        const int rank = root_moves.moves[index].tbRank;
        if (rank > best_rank) {
            best_rank = rank;
            best_moves.clear();
        }
        if (rank == best_rank) {
            best_moves.push_back(*move);
        }
    }
    if (best_moves.empty()) {
        return std::nullopt;
    }
    const SyzygyWdl wdl = syzygy_wdl_from_rank(best_rank);
    SyzygyRootResult result{wdl, syzygy_root_score(wdl), std::move(best_moves)};
    impl_->hits.fetch_add(1, std::memory_order_relaxed);
    return result;
}

std::uint64_t SyzygyTablebase::hits() const noexcept {
    return impl_->hits.load(std::memory_order_relaxed);
}

} // namespace koi
