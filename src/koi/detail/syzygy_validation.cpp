#include "koi/syzygy_tablebase.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>

namespace koi {

namespace {

using NativeChar = std::filesystem::path::value_type;
using NativeStringView = std::basic_string_view<NativeChar>;

constexpr NativeChar kNativeSyzygySeparator = static_cast<NativeChar>(kSyzygyPathSeparator);

constexpr bool is_native_path_list(const NativeStringView text) noexcept {
    return text.contains(kNativeSyzygySeparator);
}

struct StandardSyzygyFile {
    std::string_view name;
    std::uint64_t size;
};

// Canonical file sizes of the standard 3-4-5 man Syzygy set (290 files: 145 WDL
// + 145 DTZ).  Fathom trusts the compressed-table header; a truncated file that
// still satisfies Fathom's 16-mod-64 size congruence can hang a probe.  Koi
// rejects size mismatches before handing a directory to Fathom.  Unknown names
// (e.g. 6-man tables) are not size-validated.
constexpr std::array<StandardSyzygyFile, 290> kStandardSyzygyFiles{{
    {"KBBBvK.rtbw", 739600},
    {"KBBBvK.rtbz", 1938576},
    {"KBBNvK.rtbw", 106832},
    {"KBBNvK.rtbz", 9450128},
    {"KBBPvK.rtbw", 1167824},
    {"KBBPvK.rtbz", 1075152},
    {"KBBvK.rtbw", 58000},
    {"KBBvK.rtbz", 136272},
    {"KBBvKB.rtbw", 351824},
    {"KBBvKB.rtbz", 53072},
    {"KBBvKN.rtbw", 5064400},
    {"KBBvKN.rtbz", 8136912},
    {"KBBvKP.rtbw", 7783952},
    {"KBBvKP.rtbz", 6765008},
    {"KBBvKQ.rtbw", 2217040},
    {"KBBvKQ.rtbz", 7933776},
    {"KBBvKR.rtbw", 574864},
    {"KBBvKR.rtbz", 89360},
    {"KBNNvK.rtbw", 92496},
    {"KBNNvK.rtbz", 9450128},
    {"KBNPvK.rtbw", 478800},
    {"KBNPvK.rtbz", 556880},
    {"KBNvK.rtbw", 7632},
    {"KBNvK.rtbz", 461840},
    {"KBNvKB.rtbw", 716816},
    {"KBNvKB.rtbz", 114576},
    {"KBNvKN.rtbw", 3575952},
    {"KBNvKN.rtbz", 1826640},
    {"KBNvKP.rtbw", 10146256},
    {"KBNvKP.rtbz", 32367120},
    {"KBNvKQ.rtbw", 1054544},
    {"KBNvKQ.rtbz", 12536144},
    {"KBNvKR.rtbw", 1328144},
    {"KBNvKR.rtbz", 118480},
    {"KBPPvK.rtbw", 274128},
    {"KBPPvK.rtbz", 116624},
    {"KBPvK.rtbw", 81424},
    {"KBPvK.rtbz", 75792},
    {"KBPvKB.rtbw", 15290512},
    {"KBPvKB.rtbz", 3497488},
    {"KBPvKN.rtbw", 20381328},
    {"KBPvKN.rtbz", 7242128},
    {"KBPvKP.rtbw", 13821584},
    {"KBPvKP.rtbz", 7172304},
    {"KBPvKQ.rtbw", 7497872},
    {"KBPvKQ.rtbz", 23906768},
    {"KBPvKR.rtbw", 14246864},
    {"KBPvKR.rtbz", 1573776},
    {"KBvK.rtbw", 80},
    {"KBvK.rtbz", 80},
    {"KBvKB.rtbw", 1232},
    {"KBvKB.rtbz", 80},
    {"KBvKN.rtbw", 2256},
    {"KBvKN.rtbz", 80},
    {"KBvKP.rtbw", 107472},
    {"KBvKP.rtbz", 5968},
    {"KNNNvK.rtbw", 85712},
    {"KNNNvK.rtbz", 3821712},
    {"KNNPvK.rtbw", 882576},
    {"KNNPvK.rtbz", 1262288},
    {"KNNvK.rtbw", 1360},
    {"KNNvK.rtbz", 80},
    {"KNNvKB.rtbw", 67024},
    {"KNNvKB.rtbz", 30544},
    {"KNNvKN.rtbw", 81360},
    {"KNNvKN.rtbz", 32912},
    {"KNNvKP.rtbw", 13729360},
    {"KNNvKP.rtbz", 10331216},
    {"KNNvKQ.rtbw", 3241744},
    {"KNNvKQ.rtbz", 4940624},
    {"KNNvKR.rtbw", 313680},
    {"KNNvKR.rtbz", 62928},
    {"KNPPvK.rtbw", 186512},
    {"KNPPvK.rtbz", 111312},
    {"KNPvK.rtbw", 93200},
    {"KNPvK.rtbz", 111056},
    {"KNPvKB.rtbw", 13148688},
    {"KNPvKB.rtbz", 4021776},
    {"KNPvKN.rtbw", 14200272},
    {"KNPvKN.rtbz", 4930192},
    {"KNPvKP.rtbw", 18616208},
    {"KNPvKP.rtbz", 8974160},
    {"KNPvKQ.rtbw", 10056720},
    {"KNPvKQ.rtbz", 15554128},
    {"KNPvKR.rtbw", 19810256},
    {"KNPvKR.rtbz", 4874960},
    {"KNvK.rtbw", 80},
    {"KNvK.rtbz", 80},
    {"KNvKN.rtbw", 1168},
    {"KNvKN.rtbz", 80},
    {"KNvKP.rtbw", 148048},
    {"KNvKP.rtbz", 10640},
    {"KPPPvK.rtbw", 56080},
    {"KPPPvK.rtbz", 22672},
    {"KPPvK.rtbw", 25104},
    {"KPPvK.rtbz", 8656},
    {"KPPvKB.rtbw", 7269520},
    {"KPPvKB.rtbz", 517520},
    {"KPPvKN.rtbw", 7707472},
    {"KPPvKN.rtbz", 699472},
    {"KPPvKP.rtbw", 7499088},
    {"KPPvKP.rtbz", 669776},
    {"KPPvKQ.rtbw", 3090576},
    {"KPPvKQ.rtbz", 3358672},
    {"KPPvKR.rtbw", 9068688},
    {"KPPvKR.rtbz", 5114512},
    {"KPvK.rtbw", 7824},
    {"KPvK.rtbz", 4176},
    {"KPvKP.rtbw", 245328},
    {"KPvKP.rtbz", 54480},
    {"KQBBvK.rtbw", 160464},
    {"KQBBvK.rtbz", 3094096},
    {"KQBNvK.rtbw", 255888},
    {"KQBNvK.rtbz", 2967312},
    {"KQBPvK.rtbw", 824272},
    {"KQBPvK.rtbz", 1347600},
    {"KQBvK.rtbw", 4944},
    {"KQBvK.rtbz", 139088},
    {"KQBvKB.rtbw", 232656},
    {"KQBvKB.rtbz", 6845584},
    {"KQBvKN.rtbw", 387664},
    {"KQBvKN.rtbz", 4369104},
    {"KQBvKP.rtbw", 2925136},
    {"KQBvKP.rtbz", 7444880},
    {"KQBvKQ.rtbw", 4092496},
    {"KQBvKQ.rtbz", 1260112},
    {"KQBvKR.rtbw", 684048},
    {"KQBvKR.rtbz", 8740752},
    {"KQNNvK.rtbw", 113680},
    {"KQNNvK.rtbz", 3680656},
    {"KQNPvK.rtbw", 648784},
    {"KQNPvK.rtbz", 1295184},
    {"KQNvK.rtbw", 3600},
    {"KQNvK.rtbz", 156432},
    {"KQNvKB.rtbw", 218320},
    {"KQNvKB.rtbz", 8035600},
    {"KQNvKN.rtbw", 333456},
    {"KQNvKN.rtbz", 5411152},
    {"KQNvKP.rtbw", 2662096},
    {"KQNvKP.rtbz", 7902992},
    {"KQNvKQ.rtbw", 3139152},
    {"KQNvKQ.rtbz", 785296},
    {"KQNvKR.rtbw", 759824},
    {"KQNvKR.rtbz", 10843024},
    {"KQPPvK.rtbw", 255568},
    {"KQPPvK.rtbz", 132240},
    {"KQPvK.rtbw", 12496},
    {"KQPvK.rtbz", 32208},
    {"KQPvKB.rtbw", 785744},
    {"KQPvKB.rtbz", 2151824},
    {"KQPvKN.rtbw", 1694352},
    {"KQPvKN.rtbz", 2055632},
    {"KQPvKP.rtbw", 2464016},
    {"KQPvKP.rtbz", 997904},
    {"KQPvKQ.rtbw", 20403600},
    {"KQPvKQ.rtbz", 16695824},
    {"KQPvKR.rtbw", 2030736},
    {"KQPvKR.rtbz", 6202512},
    {"KQQBvK.rtbw", 227600},
    {"KQQBvK.rtbz", 806160},
    {"KQQNvK.rtbw", 186064},
    {"KQQNvK.rtbz", 920848},
    {"KQQPvK.rtbw", 725200},
    {"KQQPvK.rtbz", 583760},
    {"KQQQvK.rtbw", 165648},
    {"KQQQvK.rtbz", 207248},
    {"KQQRvK.rtbw", 247696},
    {"KQQRvK.rtbz", 610512},
    {"KQQvK.rtbw", 7056},
    {"KQQvK.rtbz", 25936},
    {"KQQvKB.rtbw", 32976},
    {"KQQvKB.rtbz", 1086480},
    {"KQQvKN.rtbw", 63952},
    {"KQQvKN.rtbz", 1028688},
    {"KQQvKP.rtbw", 372240},
    {"KQQvKP.rtbz", 1878992},
    {"KQQvKQ.rtbw", 666832},
    {"KQQvKQ.rtbz", 2793424},
    {"KQQvKR.rtbw", 82256},
    {"KQQvKR.rtbz", 1261584},
    {"KQRBvK.rtbw", 280720},
    {"KQRBvK.rtbz", 2226576},
    {"KQRNvK.rtbw", 211920},
    {"KQRNvK.rtbz", 2435344},
    {"KQRPvK.rtbw", 907600},
    {"KQRPvK.rtbz", 1170832},
    {"KQRRvK.rtbw", 200528},
    {"KQRRvK.rtbz", 880848},
    {"KQRvK.rtbw", 4560},
    {"KQRvK.rtbz", 44112},
    {"KQRvKB.rtbw", 159568},
    {"KQRvKB.rtbz", 2664848},
    {"KQRvKN.rtbw", 250832},
    {"KQRvKN.rtbz", 1878608},
    {"KQRvKP.rtbw", 984976},
    {"KQRvKP.rtbz", 4687056},
    {"KQRvKQ.rtbw", 3095888},
    {"KQRvKQ.rtbz", 9245968},
    {"KQRvKR.rtbw", 279824},
    {"KQRvKR.rtbz", 3421968},
    {"KQvK.rtbw", 272},
    {"KQvK.rtbz", 5392},
    {"KQvKB.rtbw", 6672},
    {"KQvKB.rtbz", 195216},
    {"KQvKN.rtbw", 10064},
    {"KQvKN.rtbz", 162640},
    {"KQvKP.rtbw", 58064},
    {"KQvKP.rtbz", 205776},
    {"KQvKQ.rtbw", 16528},
    {"KQvKQ.rtbz", 6736},
    {"KQvKR.rtbw", 20496},
    {"KQvKR.rtbz", 309008},
    {"KRBBvK.rtbw", 134416},
    {"KRBBvK.rtbz", 6354384},
    {"KRBNvK.rtbw", 207696},
    {"KRBNvK.rtbz", 9500944},
    {"KRBPvK.rtbw", 531600},
    {"KRBPvK.rtbz", 951632},
    {"KRBvK.rtbw", 2832},
    {"KRBvK.rtbz", 261776},
    {"KRBvKB.rtbw", 916624},
    {"KRBvKB.rtbz", 20128272},
    {"KRBvKN.rtbw", 998224},
    {"KRBvKN.rtbz", 17507152},
    {"KRBvKP.rtbw", 5300624},
    {"KRBvKP.rtbz", 9324304},
    {"KRBvKQ.rtbw", 9588688},
    {"KRBvKQ.rtbz", 5323152},
    {"KRBvKR.rtbw", 2035280},
    {"KRBvKR.rtbz", 575440},
    {"KRNNvK.rtbw", 98832},
    {"KRNNvK.rtbz", 6841744},
    {"KRNPvK.rtbw", 506960},
    {"KRNPvK.rtbz", 810960},
    {"KRNvK.rtbw", 2320},
    {"KRNvK.rtbz", 295632},
    {"KRNvKB.rtbw", 1607824},
    {"KRNvKB.rtbz", 21521616},
    {"KRNvKN.rtbw", 691728},
    {"KRNvKN.rtbz", 21964816},
    {"KRNvKP.rtbw", 6367376},
    {"KRNvKP.rtbz", 9350416},
    {"KRNvKQ.rtbw", 8863888},
    {"KRNvKQ.rtbz", 6803856},
    {"KRNvKR.rtbw", 1491856},
    {"KRNvKR.rtbz", 287632},
    {"KRPPvK.rtbw", 165072},
    {"KRPPvK.rtbz", 171408},
    {"KRPvK.rtbw", 5136},
    {"KRPvK.rtbz", 12944},
    {"KRPvKB.rtbw", 9939984},
    {"KRPvKB.rtbz", 15630032},
    {"KRPvKN.rtbw", 9449680},
    {"KRPvKN.rtbz", 12376144},
    {"KRPvKP.rtbw", 4446224},
    {"KRPvKP.rtbz", 1408272},
    {"KRPvKQ.rtbw", 17606928},
    {"KRPvKQ.rtbz", 31920016},
    {"KRPvKR.rtbw", 16378576},
    {"KRPvKR.rtbz", 13725456},
    {"KRRBvK.rtbw", 159504},
    {"KRRBvK.rtbz", 2703248},
    {"KRRNvK.rtbw", 100624},
    {"KRRNvK.rtbz", 2725776},
    {"KRRPvK.rtbw", 241872},
    {"KRRPvK.rtbz", 630032},
    {"KRRRvK.rtbw", 54800},
    {"KRRRvK.rtbz", 561488},
    {"KRRvK.rtbw", 1936},
    {"KRRvK.rtbz", 53520},
    {"KRRvKB.rtbw", 351376},
    {"KRRvKB.rtbz", 4341328},
    {"KRRvKN.rtbw", 286288},
    {"KRRvKN.rtbz", 3313680},
    {"KRRvKP.rtbw", 1680272},
    {"KRRvKP.rtbz", 1885520},
    {"KRRvKQ.rtbw", 4068432},
    {"KRRvKQ.rtbz", 1127952},
    {"KRRvKR.rtbw", 334224},
    {"KRRvKR.rtbz", 7700816},
    {"KRvK.rtbw", 208},
    {"KRvK.rtbz", 7632},
    {"KRvKB.rtbw", 32912},
    {"KRvKB.rtbz", 9936},
    {"KRvKN.rtbw", 100048},
    {"KRvKN.rtbz", 93200},
    {"KRvKP.rtbw", 179408},
    {"KRvKP.rtbz", 193424},
    {"KRvKR.rtbw", 12944},
    {"KRvKR.rtbz", 3408},
}};

constexpr unsigned char ascii_lower(char c) noexcept {
    const unsigned char u = static_cast<unsigned char>(c);
    return (u >= 'A' && u <= 'Z') ? static_cast<unsigned char>(u + ('a' - 'A')) : u;
}

constexpr int ascii_compare_ignore_case(std::string_view a, std::string_view b) noexcept {
    const std::size_t limit = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < limit; ++i) {
        const unsigned char ca = ascii_lower(a[i]);
        const unsigned char cb = ascii_lower(b[i]);
        if (ca != cb) {
            return ca < cb ? -1 : 1;
        }
    }
    if (a.size() != b.size()) {
        return a.size() < b.size() ? -1 : 1;
    }
    return 0;
}

constexpr bool ascii_equals_ignore_case(std::string_view a, std::string_view b) noexcept {
    return a.size() == b.size() && ascii_compare_ignore_case(a, b) == 0;
}

constexpr bool standard_syzygy_files_valid() noexcept {
    for (std::size_t i = 0; i < kStandardSyzygyFiles.size(); ++i) {
        const auto& entry = kStandardSyzygyFiles[i];
        const bool valid_ext = entry.name.ends_with(".rtbw") || entry.name.ends_with(".rtbz");
        if (!valid_ext || entry.size < 80U || (entry.size % 64U) != 16U) {
            return false;
        }
        if (i > 0 && ascii_compare_ignore_case(kStandardSyzygyFiles[i - 1].name, entry.name) >= 0) {
            return false;
        }
    }
    return true;
}

static_assert(standard_syzygy_files_valid(),
              "kStandardSyzygyFiles must stay strictly sorted with canonical 16-mod-64 sizes");

std::optional<std::string> ascii_path_text(const std::filesystem::path& path) {
    const auto& native = path.native();
    std::string out;
    out.reserve(native.size());
    for (const auto ch : native) {
        const std::uint32_t code = static_cast<std::uint32_t>(ch);
        if ((code & ~std::uint32_t{0x7FU}) != 0U) {
            return std::nullopt;
        }
        out.push_back(static_cast<char>(code));
    }
    return out;
}

std::optional<std::string_view> syzygy_table_extension(const std::filesystem::path& file) {
    const std::optional<std::string> extension = ascii_path_text(file.extension());
    if (!extension.has_value()) {
        return std::nullopt;
    }
    if (ascii_equals_ignore_case(*extension, ".rtbw")) {
        return std::string_view{".rtbw"};
    }
    if (ascii_equals_ignore_case(*extension, ".rtbz")) {
        return std::string_view{".rtbz"};
    }
    return std::nullopt;
}

SyzygyDirectoryStatus validate_table_file_header(const std::filesystem::path& file,
                                                 const std::string_view extension) {
    static constexpr std::array<unsigned char, 4> kWdlMagic{0x71, 0xE8, 0x23, 0x5D};
    static constexpr std::array<unsigned char, 4> kDtzMagic{0xD7, 0x66, 0x0C, 0xA5};
    const auto* expected = [&]() -> const std::array<unsigned char, 4>* {
        if (extension == ".rtbw") {
            return &kWdlMagic;
        }
        if (extension == ".rtbz") {
            return &kDtzMagic;
        }
        return nullptr;
    }();
    if (expected == nullptr) {
        return SyzygyDirectoryStatus::corrupt;
    }
    std::ifstream stream(file, std::ios::binary);
    if (!stream) {
        return SyzygyDirectoryStatus::unreadable;
    }
    // Fathom can hang on truncated/corrupt headers or all-zero payloads after
    // matching magic; validate the 4-byte magic plus non-zero header bytes in
    // one read pass before handing a directory to tb_init.
    std::array<unsigned char, 64> header{};
    stream.read(reinterpret_cast<char*>(header.data()),
                static_cast<std::streamsize>(header.size()));
    const std::streamsize count = stream.gcount();
    if (count <= 4 ||
        !std::ranges::equal(*expected, std::span{header}.first<4>())) {
        return SyzygyDirectoryStatus::corrupt;
    }
    const auto payload = std::span{header}.subspan(4, static_cast<std::size_t>(count - 4));
    return std::ranges::any_of(payload, [](const unsigned char byte) noexcept { return byte != 0; })
        ? SyzygyDirectoryStatus::usable
        : SyzygyDirectoryStatus::corrupt;
}

} // namespace

std::optional<std::uint64_t> expected_standard_syzygy_size(std::string_view filename) {
    const auto it = std::ranges::lower_bound(
        kStandardSyzygyFiles, filename,
        [](const std::string_view entry, const std::string_view target) noexcept {
            return ascii_compare_ignore_case(entry, target) < 0;
        },
        &StandardSyzygyFile::name);
    if (it != kStandardSyzygyFiles.end() && ascii_equals_ignore_case(it->name, filename)) {
        return it->size;
    }
    return std::nullopt;
}

SyzygyDirectoryStatus syzygy_directory_status(const std::filesystem::path& directory) {
    std::error_code error;
    if (!std::filesystem::is_directory(directory, error) || error) {
        return SyzygyDirectoryStatus::missing;
    }
    std::filesystem::directory_iterator iterator(directory, error);
    if (error) {
        return SyzygyDirectoryStatus::unreadable;
    }
    bool has_table = false;
    const std::filesystem::directory_iterator end;
    for (; iterator != end; iterator.increment(error)) {
        const std::filesystem::directory_entry& entry = *iterator;
        std::error_code entry_error;
        if (!entry.is_regular_file(entry_error) || entry_error) {
            continue;
        }
        const std::optional<std::string_view> extension = syzygy_table_extension(entry.path());
        if (!extension.has_value()) {
            continue;
        }
        has_table = true;
        const SyzygyDirectoryStatus file_status =
            validate_table_file_header(entry.path(), *extension);
        if (file_status != SyzygyDirectoryStatus::usable) {
            return file_status;
        }
        std::error_code size_error;
        const std::uintmax_t file_size = entry.file_size(size_error);
        if (size_error) {
            return SyzygyDirectoryStatus::unreadable;
        }
        if (const std::optional<std::string> filename = ascii_path_text(entry.path().filename());
            filename.has_value()) {
            const auto expected = expected_standard_syzygy_size(*filename);
            if (expected.has_value() &&
                static_cast<std::uint64_t>(file_size) != *expected) {
                return SyzygyDirectoryStatus::corrupt;
            }
        }
    }
    if (error) {
        return SyzygyDirectoryStatus::unreadable;
    }
    return has_table ? SyzygyDirectoryStatus::usable : SyzygyDirectoryStatus::empty;
}

SyzygyPathCheck inspect_syzygy_path(const std::filesystem::path& path) {
    if (path.empty()) {
        return {SyzygyDirectoryStatus::missing, {}};
    }
    const NativeStringView raw_path = path.native();
    if (!is_native_path_list(raw_path)) {
        const SyzygyDirectoryStatus status = syzygy_directory_status(path);
        if (status == SyzygyDirectoryStatus::corrupt ||
            status == SyzygyDirectoryStatus::unreadable) {
            return {status, path};
        }
        return {status, {}};
    }
    bool any_usable = false;
    bool any_empty = false;
    std::size_t begin = 0;
    while (begin <= raw_path.size()) {
        const std::size_t end = raw_path.find(kNativeSyzygySeparator, begin);
        const std::size_t length =
            (end == NativeStringView::npos ? raw_path.size() : end) - begin;
        if (length != 0) {
            const std::filesystem::path component(raw_path.substr(begin, length));
            const SyzygyDirectoryStatus status = syzygy_directory_status(component);
            if (status == SyzygyDirectoryStatus::corrupt ||
                status == SyzygyDirectoryStatus::unreadable) {
                return {status, component};
            }
            if (status == SyzygyDirectoryStatus::usable) {
                any_usable = true;
            } else if (status == SyzygyDirectoryStatus::empty) {
                any_empty = true;
            }
        }
        if (end == NativeStringView::npos) {
            break;
        }
        begin = end + 1;
    }
    if (any_usable) {
        return {SyzygyDirectoryStatus::usable, {}};
    }
    if (any_empty) {
        return {SyzygyDirectoryStatus::empty, {}};
    }
    return {SyzygyDirectoryStatus::missing, {}};
}

bool is_usable_syzygy_directory(const std::filesystem::path& directory) {
    return syzygy_directory_status(directory) == SyzygyDirectoryStatus::usable;
}

bool is_usable_syzygy_path(const std::filesystem::path& path) {
    return inspect_syzygy_path(path).status == SyzygyDirectoryStatus::usable;
}

std::optional<std::filesystem::path> discover_syzygy_directory(
    const std::filesystem::path& executable_directory) {
    if (executable_directory.empty()) {
        return std::nullopt;
    }
    static constexpr std::array<std::string_view, 4> kCandidateNames{
        "syzygy", "syzygy345", "tablebases", "3-4-5"};
    for (const std::string_view candidate : kCandidateNames) {
        const std::filesystem::path directory = executable_directory / candidate;
        if (!is_usable_syzygy_directory(directory)) {
            continue;
        }
        std::error_code error;
        const std::filesystem::path absolute = std::filesystem::absolute(directory, error);
        if (error) {
            return directory;
        }
        const std::filesystem::path canonical = std::filesystem::weakly_canonical(absolute, error);
        return error ? absolute : canonical;
    }
    return std::nullopt;
}

} // namespace koi
