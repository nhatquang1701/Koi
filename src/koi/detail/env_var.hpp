#pragma once

// Safe cross-platform UTF-8 environment variable lookup and mutation. Uses
// _wdupenv_s / _wputenv_s with UTF-8 <-> UTF-16 conversion on Windows (preserving
// full Unicode paths even without a UTF-8 process code page, while avoiding MSVC
// C4996 and shared-buffer races) and std::getenv / setenv / unsetenv on POSIX.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace koi::detail {

[[nodiscard]] constexpr std::u16string utf8_to_utf16(const std::string_view input) {
    std::u16string output;
    output.reserve(input.size());
    std::size_t index = 0;
    while (index < input.size()) {
        const std::uint32_t b0 = static_cast<unsigned char>(input[index]);
        if (b0 <= 0x7FU) {
            output.push_back(static_cast<char16_t>(b0));
            ++index;
        } else if (b0 >= 0xC2U && b0 <= 0xDFU && index + 1 < input.size()) {
            const std::uint32_t b1 = static_cast<unsigned char>(input[index + 1]);
            if ((b1 & 0xC0U) == 0x80U) {
                const std::uint32_t cp = ((b0 & 0x1FU) << 6U) | (b1 & 0x3FU);
                output.push_back(static_cast<char16_t>(cp));
                index += 2;
                continue;
            }
            output.push_back(u'\uFFFD');
            ++index;
        } else if (b0 >= 0xE0U && b0 <= 0xEFU && index + 2 < input.size()) {
            const std::uint32_t b1 = static_cast<unsigned char>(input[index + 1]);
            const std::uint32_t b2 = static_cast<unsigned char>(input[index + 2]);
            if ((b1 & 0xC0U) == 0x80U && (b2 & 0xC0U) == 0x80U &&
                !(b0 == 0xE0U && b1 < 0xA0U) && !(b0 == 0xEDU && b1 >= 0xA0U)) {
                const std::uint32_t cp =
                    ((b0 & 0x0FU) << 12U) | ((b1 & 0x3FU) << 6U) | (b2 & 0x3FU);
                output.push_back(static_cast<char16_t>(cp));
                index += 3;
                continue;
            }
            output.push_back(u'\uFFFD');
            ++index;
        } else if (b0 >= 0xF0U && b0 <= 0xF4U && index + 3 < input.size()) {
            const std::uint32_t b1 = static_cast<unsigned char>(input[index + 1]);
            const std::uint32_t b2 = static_cast<unsigned char>(input[index + 2]);
            const std::uint32_t b3 = static_cast<unsigned char>(input[index + 3]);
            if ((b1 & 0xC0U) == 0x80U && (b2 & 0xC0U) == 0x80U && (b3 & 0xC0U) == 0x80U &&
                !(b0 == 0xF0U && b1 < 0x90U) && !(b0 == 0xF4U && b1 >= 0x90U)) {
                const std::uint32_t cp = (((b0 & 0x07U) << 18U) | ((b1 & 0x3FU) << 12U) |
                                          ((b2 & 0x3FU) << 6U) | (b3 & 0x3FU)) -
                    0x10000U;
                output.push_back(static_cast<char16_t>(0xD800U + (cp >> 10U)));
                output.push_back(static_cast<char16_t>(0xDC00U + (cp & 0x3FFU)));
                index += 4;
                continue;
            }
            output.push_back(u'\uFFFD');
            ++index;
        } else {
            output.push_back(u'\uFFFD');
            ++index;
        }
    }
    return output;
}

[[nodiscard]] constexpr std::string utf16_to_utf8(const std::u16string_view input) {
    std::string output;
    output.reserve(input.size());
    std::size_t index = 0;
    while (index < input.size()) {
        std::uint32_t cp = static_cast<std::uint16_t>(input[index]);
        if (cp >= 0xD800U && cp <= 0xDBFFU) {
            if (index + 1 < input.size()) {
                const std::uint32_t low = static_cast<std::uint16_t>(input[index + 1]);
                if (low >= 0xDC00U && low <= 0xDFFFU) {
                    cp = 0x10000U + (((cp - 0xD800U) << 10U) | (low - 0xDC00U));
                    index += 2;
                } else {
                    cp = 0xFFFDU;
                    ++index;
                }
            } else {
                cp = 0xFFFDU;
                ++index;
            }
        } else if (cp >= 0xDC00U && cp <= 0xDFFFU) {
            cp = 0xFFFDU;
            ++index;
        } else {
            ++index;
        }

        if (cp <= 0x7FU) {
            output.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFU) {
            output.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
            output.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else if (cp <= 0xFFFFU) {
            output.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
            output.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
            output.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else {
            output.push_back(static_cast<char>(0xF0U | (cp >> 18U)));
            output.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
            output.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
            output.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        }
    }
    return output;
}

[[nodiscard]] constexpr bool utf8_utf16_codec_self_test() {
    constexpr std::string_view kSample =
        "caf\xC3\xA9/Nguy\xE1\xBB\x85n/koi-\xE2\x99\x94-\xF0\x9F\xA6\x80.nnue";
    const std::u16string encoded = utf8_to_utf16(kSample);
    const std::string decoded = utf16_to_utf8(encoded);
    if (decoded != kSample) {
        return false;
    }
    // Verify U+1F980 encoded as UTF-16 surrogate pair D83E DD80.
    const std::u16string crab = utf8_to_utf16("\xF0\x9F\xA6\x80");
    if (crab.size() != 2 || crab[0] != static_cast<char16_t>(0xD83EU) ||
        crab[1] != static_cast<char16_t>(0xDD80U)) {
        return false;
    }
    // Verify malformed sequences map to U+FFFD rather than crashing or looping.
    const std::u16string invalid_utf8 = utf8_to_utf16("\xFF");
    if (invalid_utf8.size() != 1 || invalid_utf8[0] != u'\uFFFD') {
        return false;
    }
    const char16_t lone_surrogate[1]{static_cast<char16_t>(0xD800U)};
    return utf16_to_utf8(std::u16string_view(lone_surrogate, 1)) == "\xEF\xBF\xBD";
}

static_assert(utf8_utf16_codec_self_test(),
              "UTF-8 <-> UTF-16 environment codec must round-trip BMP and astral Unicode");

#if defined(_WIN32)
[[nodiscard]] inline std::wstring utf8_to_wide_env(const std::string_view input) {
    static_assert(sizeof(wchar_t) == sizeof(char16_t),
                  "Windows wchar_t must be 16-bit UTF-16");
    const std::u16string encoded = utf8_to_utf16(input);
    std::wstring wide;
    wide.reserve(encoded.size());
    for (const char16_t unit : encoded) {
        wide.push_back(static_cast<wchar_t>(unit));
    }
    return wide;
}

[[nodiscard]] inline std::string wide_env_to_utf8(const std::wstring_view input) {
    static_assert(sizeof(wchar_t) == sizeof(char16_t),
                  "Windows wchar_t must be 16-bit UTF-16");
    std::u16string units;
    units.reserve(input.size());
    for (const wchar_t unit : input) {
        units.push_back(static_cast<char16_t>(unit));
    }
    return utf16_to_utf8(units);
}
#endif

[[nodiscard]] inline std::optional<std::string> read_env_var(const char* const name) noexcept {
    if (name == nullptr || *name == '\0') {
        return std::nullopt;
    }
    try {
#if defined(_WIN32)
        struct FreeDeleter {
            void operator()(wchar_t* const ptr) const noexcept {
                std::free(ptr);
            }
        };
        const std::wstring wide_name = utf8_to_wide_env(name);
        wchar_t* raw = nullptr;
        std::size_t length = 0;
        if (::_wdupenv_s(&raw, &length, wide_name.c_str()) != 0 || raw == nullptr) {
            return std::nullopt;
        }
        const std::unique_ptr<wchar_t, FreeDeleter> owned(raw);
        if (owned.get()[0] == L'\0') {
            return std::nullopt;
        }
        return wide_env_to_utf8(std::wstring_view(owned.get()));
#else
        const char* const raw = std::getenv(name);
        if (raw == nullptr || *raw == '\0') {
            return std::nullopt;
        }
        return std::string(raw);
#endif
    } catch (...) {
        return std::nullopt;
    }
}

inline void set_env_var(const char* const name, const std::string_view value) noexcept {
    if (name == nullptr || *name == '\0') {
        return;
    }
    try {
#if defined(_WIN32)
        const std::wstring wide_name = utf8_to_wide_env(name);
        const std::wstring wide_value = utf8_to_wide_env(value);
        (void)::_wputenv_s(wide_name.c_str(), wide_value.c_str());
#else
        const std::string value_copy(value);
        (void)::setenv(name, value_copy.c_str(), 1);
#endif
    } catch (...) {
    }
}

inline void unset_env_var(const char* const name) noexcept {
    if (name == nullptr || *name == '\0') {
        return;
    }
    try {
#if defined(_WIN32)
        const std::wstring wide_name = utf8_to_wide_env(name);
        (void)::_wputenv_s(wide_name.c_str(), L"");
#else
        (void)::unsetenv(name);
#endif
    } catch (...) {
    }
}

} // namespace koi::detail
