#pragma once

#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>

namespace koi::detail {

[[nodiscard]] inline std::string path_to_utf8(const std::filesystem::path& path) {
    const std::u8string utf8 = path.u8string();
    return std::string(reinterpret_cast<const char*>(utf8.data()), utf8.size());
}

[[nodiscard]] constexpr bool is_valid_utf8(const std::string_view text) noexcept {
    std::size_t index = 0;
    while (index < text.size()) {
        const unsigned char b0 = static_cast<unsigned char>(text[index]);
        if (b0 <= 0x7FU) {
            ++index;
        } else if (b0 >= 0xC2U && b0 <= 0xDFU) {
            if (index + 1 >= text.size()) {
                return false;
            }
            const unsigned char b1 = static_cast<unsigned char>(text[index + 1]);
            if ((b1 & 0xC0U) != 0x80U) {
                return false;
            }
            index += 2;
        } else if (b0 >= 0xE0U && b0 <= 0xEFU) {
            if (index + 2 >= text.size()) {
                return false;
            }
            const unsigned char b1 = static_cast<unsigned char>(text[index + 1]);
            const unsigned char b2 = static_cast<unsigned char>(text[index + 2]);
            if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U) {
                return false;
            }
            if (b0 == 0xE0U && b1 < 0xA0U) {
                return false;
            }
            if (b0 == 0xEDU && b1 >= 0xA0U) {
                return false;
            }
            index += 3;
        } else if (b0 >= 0xF0U && b0 <= 0xF4U) {
            if (index + 3 >= text.size()) {
                return false;
            }
            const unsigned char b1 = static_cast<unsigned char>(text[index + 1]);
            const unsigned char b2 = static_cast<unsigned char>(text[index + 2]);
            const unsigned char b3 = static_cast<unsigned char>(text[index + 3]);
            if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U || (b3 & 0xC0U) != 0x80U) {
                return false;
            }
            if (b0 == 0xF0U && b1 < 0x90U) {
                return false;
            }
            if (b0 == 0xF4U && b1 >= 0x90U) {
                return false;
            }
            index += 4;
        } else {
            return false;
        }
    }
    return true;
}

static_assert(is_valid_utf8("") && is_valid_utf8("engines/koi.nnue") &&
              is_valid_utf8("caf\xC3\xA9/\xE2\x99\x94/\xF0\x9F\xA6\x80.bin") &&
              !is_valid_utf8("\xC0\xAF") && !is_valid_utf8("\xE0\x80\xAF") &&
              !is_valid_utf8("\xED\xA0\x80") && !is_valid_utf8("\xF4\x90\x80\x80") &&
              !is_valid_utf8("\xE2\x99"),
              "is_valid_utf8 must enforce RFC 3629 UTF-8 boundaries");

[[nodiscard]] inline std::filesystem::path path_from_utf8(const std::string_view text) {
    if (is_valid_utf8(text)) {
        return std::filesystem::path(
            std::u8string_view(reinterpret_cast<const char8_t*>(text.data()), text.size()));
    }
    return std::filesystem::path(text);
}

[[nodiscard]] inline std::string display_filename(const std::filesystem::path& path) {
    return path.filename().empty() ? path_to_utf8(path) : path_to_utf8(path.filename());
}

} // namespace koi::detail
