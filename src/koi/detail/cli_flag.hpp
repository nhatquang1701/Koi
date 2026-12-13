#pragma once

#include <cstdint>
#include <string_view>

namespace koi::detail {

enum class ValueFlagStatus : std::uint8_t {
    not_matched,
    parsed,
    missing_value,
};

[[nodiscard]] constexpr ValueFlagStatus consume_value_flag(
    const std::string_view arg, int& index, const int argc, char* const* const argv,
    const std::string_view long_flag, const std::string_view short_flag,
    std::string_view& value_out) noexcept {
    if (arg == long_flag || (!short_flag.empty() && arg == short_flag)) {
        if (index + 1 >= argc || argv[index + 1] == nullptr || argv[index + 1][0] == '\0') {
            return ValueFlagStatus::missing_value;
        }
        value_out = std::string_view(argv[++index]);
        return ValueFlagStatus::parsed;
    }
    if (arg.size() > long_flag.size() && arg.starts_with(long_flag) &&
        arg[long_flag.size()] == '=') {
        value_out = arg.substr(long_flag.size() + 1);
        if (value_out.empty()) {
            return ValueFlagStatus::missing_value;
        }
        return ValueFlagStatus::parsed;
    }
    return ValueFlagStatus::not_matched;
}

[[nodiscard]] constexpr ValueFlagStatus consume_value_flag(
    const std::string_view arg, int& index, const int argc, char* const* const argv,
    const std::string_view long_flag, std::string_view& value_out) noexcept {
    return consume_value_flag(arg, index, argc, argv, long_flag, {}, value_out);
}

static_assert([]() constexpr -> bool {
    int idx = 1;
    std::string_view eq_val;
    std::string_view other_val;
    const auto eq_ok = consume_value_flag("--hash=256", idx, 2, nullptr, "--hash", eq_val);
    const auto eq_empty = consume_value_flag("--hash=", idx, 2, nullptr, "--hash", other_val);
    const auto unmatched = consume_value_flag("--threads=4", idx, 2, nullptr, "--hash", other_val);
    const auto missing = consume_value_flag("--hash", idx, 2, nullptr, "--hash", other_val);
    return eq_ok == ValueFlagStatus::parsed && eq_val == "256" &&
        eq_empty == ValueFlagStatus::missing_value &&
        unmatched == ValueFlagStatus::not_matched &&
        missing == ValueFlagStatus::missing_value;
}());

} // namespace koi::detail
