#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>

namespace koi::detail {

inline constexpr std::array<char, 16> kHexDigits{
    {'0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'}};

[[nodiscard]] constexpr bool is_ascii_space(const char ch) noexcept {
    return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '\v' || ch == '\f';
}

[[nodiscard]] constexpr char ascii_lower(const char ch) noexcept {
    return (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : ch;
}

template <typename T>
inline void append_int(std::string& out, const T value) {
    std::array<char, 32> buf{};
    const auto [ptr, ec] = std::to_chars(buf.data(), buf.data() + buf.size(), value);
    if (ec == std::errc{}) {
        out.append(buf.data(), static_cast<std::size_t>(ptr - buf.data()));
    }
}

inline void append_signed_int(std::string& out, const int value) {
    if (value >= 0) {
        out.push_back('+');
    }
    append_int(out, value);
}

inline void append_fixed_1(std::string& out, const double value) {
    std::array<char, 32> buf{};
    const auto [ptr, ec] =
        std::to_chars(buf.data(), buf.data() + buf.size(), value, std::chars_format::fixed, 1);
    if (ec == std::errc{}) {
        out.append(buf.data(), static_cast<std::size_t>(ptr - buf.data()));
    }
}

inline void append_tenths(std::string& out, const int permille) {
    const std::uint64_t abs_val = permille < 0
        ? static_cast<std::uint64_t>(-static_cast<std::int64_t>(permille))
        : static_cast<std::uint64_t>(permille);
    if (permille < 0) {
        out.push_back('-');
    }
    append_int(out, abs_val / 10U);
    out.push_back('.');
    out.push_back(static_cast<char>('0' + (abs_val % 10U)));
}

inline void append_signed_pawns(std::string& out, const int cp, const std::size_t min_width = 0) {
    std::array<char, 24> buf{};
    std::size_t len = 0;
    const std::uint64_t abs_cp = cp < 0
        ? static_cast<std::uint64_t>(-static_cast<std::int64_t>(cp))
        : static_cast<std::uint64_t>(cp);
    buf[len++] = cp < 0 ? '-' : '+';
    const auto [ptr, ec] =
        std::to_chars(buf.data() + len, buf.data() + buf.size() - 3U, abs_cp / 100U);
    if (ec == std::errc{}) {
        len = static_cast<std::size_t>(ptr - buf.data());
    }
    buf[len++] = '.';
    const std::uint64_t rem = abs_cp % 100U;
    buf[len++] = static_cast<char>('0' + (rem / 10U));
    buf[len++] = static_cast<char>('0' + (rem % 10U));
    if (len < min_width) {
        out.append(min_width - len, ' ');
    }
    out.append(buf.data(), len);
}

inline void append_left_padded(std::string& out, const std::string_view text,
                               const std::size_t width) {
    out += text;
    if (text.size() < width) {
        out.append(width - text.size(), ' ');
    }
}

template <typename T>
inline void append_optional(std::string& out, const std::optional<T>& value) {
    if (value.has_value()) {
        append_int(out, *value);
    } else {
        out.push_back('-');
    }
}

[[nodiscard]] inline std::string debug_hex(const std::uint64_t value) {
    std::string hex(16, '0');
    for (int shift = 60, idx = 0; shift >= 0; shift -= 4, ++idx) {
        hex[static_cast<std::size_t>(idx)] = kHexDigits[(value >> shift) & 0xfU];
    }
    return hex;
}

[[nodiscard]] inline std::string hex_bytes(const std::span<const std::uint8_t> bytes) {
    if (bytes.empty()) {
        return {};
    }
    std::string hex;
    hex.reserve(bytes.size() * 2U);
    for (const std::uint8_t byte : bytes) {
        hex.push_back(kHexDigits[(byte >> 4U) & 0x0fU]);
        hex.push_back(kHexDigits[byte & 0x0fU]);
    }
    return hex;
}

[[nodiscard]] inline std::string hex_bytes(const std::uint8_t* const data,
                                           const std::size_t count) {
    if (data == nullptr || count == 0U) {
        return {};
    }
    return hex_bytes(std::span<const std::uint8_t>(data, count));
}

[[nodiscard]] constexpr std::uint64_t compute_nps(const std::uint64_t total_nodes,
                                                  const std::int64_t elapsed_ms) noexcept {
    const auto denom = static_cast<std::uint64_t>(std::max<std::int64_t>(1, elapsed_ms));
    const std::uint64_t q = total_nodes / denom;
    const std::uint64_t r = total_nodes % denom;
    if (q > std::numeric_limits<std::uint64_t>::max() / 1000ULL) {
        return std::numeric_limits<std::uint64_t>::max();
    }
    const std::uint64_t hi = q * 1000ULL;
    const std::uint64_t lo =
        r <= std::numeric_limits<std::uint64_t>::max() / 1000ULL
            ? (r * 1000ULL) / denom
            : static_cast<std::uint64_t>((static_cast<double>(r) * 1000.0) /
                                         static_cast<double>(denom));
    return hi > std::numeric_limits<std::uint64_t>::max() - lo
        ? std::numeric_limits<std::uint64_t>::max()
        : hi + lo;
}

static_assert(is_ascii_space(' ') && is_ascii_space('\t') && is_ascii_space('\r') &&
              is_ascii_space('\n') && !is_ascii_space('a') && !is_ascii_space('\0'));
static_assert(ascii_lower('A') == 'a' && ascii_lower('Z') == 'z' &&
              ascii_lower('a') == 'a' && ascii_lower('9') == '9');
static_assert(compute_nps(0ULL, 0) == 0ULL &&
              compute_nps(500ULL, 0) == 500'000ULL &&
              compute_nps(500ULL, -5) == 500'000ULL &&
              compute_nps(1'500ULL, 1'000) == 1'500ULL &&
              compute_nps(std::numeric_limits<std::uint64_t>::max(), 1) ==
                  std::numeric_limits<std::uint64_t>::max());

} // namespace koi::detail
