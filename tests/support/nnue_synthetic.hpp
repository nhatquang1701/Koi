#pragma once

// Test-only synthetic NNUE fixtures (declared outside the shipped engine API).

#include "koi/nnue.hpp"

namespace koi::test {

[[nodiscard]] NnueNetwork synthetic_network();
[[nodiscard]] NnueNetwork synthetic_network_v2();
[[nodiscard]] NnueNetwork synthetic_network_v4();
[[nodiscard]] NnueNetwork synthetic_network_v5();
[[nodiscard]] NnueNetwork synthetic_network_v6();
[[nodiscard]] NnueNetwork synthetic_network_v9(std::uint32_t hidden_units = 64);
[[nodiscard]] NnueNetwork synthetic_network_v10(std::uint32_t hidden_units = 64,
                                                std::uint32_t l1_units = 16);
[[nodiscard]] NnueNetwork synthetic_network_v11(std::uint32_t hidden_units = 64,
                                                std::uint32_t l1_units = 16,
                                                std::uint32_t l2_units = 16);
[[nodiscard]] NnueNetwork synthetic_network_v12(std::uint32_t hidden_units = 64,
                                                std::uint32_t l1_units = 16,
                                                std::uint32_t l2_units = 16);
[[nodiscard]] NnueNetwork synthetic_network_v13(std::uint32_t hidden_units = 64,
                                                std::uint32_t l1_units = 16,
                                                std::uint32_t l2_units = 16);
[[nodiscard]] NnueNetwork synthetic_network_v14(std::uint32_t hidden_units = 64,
                                                std::uint32_t l1_units = 16,
                                                std::uint32_t l2_units = 16);

} // namespace koi::test
