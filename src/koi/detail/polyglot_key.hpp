#pragma once

#include <cstdint>

namespace koi {

class Position;

namespace detail {

// Computes the standard 64-bit Polyglot opening-book Zobrist hash directly from
// the native Position authority (piece placement, castling rights, legal
// en-passant file, and side to move).
[[nodiscard]] std::uint64_t compute_polyglot_key(const Position& position) noexcept;

} // namespace detail
} // namespace koi
