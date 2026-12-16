#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "koi/detail/no_init_array.hpp"
#include "koi/move.hpp"

namespace koi::detail {

// The recursive alpha-beta path can reach the configured search depth and the
// bounded checked-position safety horizon. Keep this storage fixed and
// contiguous so a worker never allocates while descending the tree.
inline constexpr std::size_t kSearchStackCapacity = 128;
inline constexpr std::size_t kPrincipalVariationCapacity = 64;

struct SearchFrame {
    Move current_move = Move::no_move();
    Move previous_move = Move::no_move();
    PieceType previous_piece = PieceType::none;
    int static_eval = 0;
    int move_count = 0;
    int reduction = 0;
    int cutoff_count = 0;
    bool static_eval_valid = false;
    bool tt_pv = false;
    bool in_check = false;
    // Records whether the node had a transposition move available. The child
    // uses this to identify the parent's first non-TT quiet move when applying
    // refutation feedback.
    bool had_tt_move = false;
    std::uint64_t material_signature = 0;
    bool material_signature_valid = false;
};

// A principal variation is a plain length-prefixed move sequence.  Only the
// first `length` entries are ever read (to_vector, prepend, the root coverage
// check, and every direct moves[0] read test the length first), so the tail
// stays unconstructed through NoInitArray; copies and moves carry just the
// live prefix, mirroring MoveMetadataList.  A wholesale implicit copy would
// carry the untouched tail instead.
struct PrincipalVariation {
    PrincipalVariation() noexcept = default;
    PrincipalVariation(const PrincipalVariation& other) noexcept { copy_from(other); }
    PrincipalVariation& operator=(const PrincipalVariation& other) noexcept {
        if (this != &other) {
            copy_from(other);
        }
        return *this;
    }
    PrincipalVariation(PrincipalVariation&& other) noexcept { copy_from(other); }
    PrincipalVariation& operator=(PrincipalVariation&& other) noexcept {
        if (this != &other) {
            copy_from(other);
        }
        return *this;
    }
    ~PrincipalVariation() = default;

    void clear() noexcept {
        length = 0;
    }

    void prepend(const Move move, const PrincipalVariation& child) noexcept {
        const std::size_t child_length = std::min<std::size_t>(
            child.length, kPrincipalVariationCapacity - 1);
        moves[0] = move;
        std::copy_n(child.moves.data(), child_length, moves.data() + 1);
        length = static_cast<std::uint8_t>(child_length + 1);
    }

    [[nodiscard]] std::vector<Move> to_vector() const {
        return {moves.data(), moves.data() + length};
    }

    NoInitArray<Move, kPrincipalVariationCapacity> moves;
    std::uint8_t length = 0;

private:
    void copy_from(const PrincipalVariation& other) noexcept {
        length = other.length;
        std::copy_n(other.moves.data(), length, moves.data());
    }
};

class SearchStack {
public:
    static constexpr std::size_t kCapacity = kSearchStackCapacity;

    [[nodiscard]] constexpr std::size_t capacity() const noexcept {
        return kCapacity;
    }

    [[nodiscard]] constexpr SearchFrame& frame(const std::size_t ply) noexcept {
        // Search bounds make this defensive clamp unreachable in a normal
        // search. It keeps diagnostic callers from producing undefined
        // behavior if they inspect a pathological ply value.
        return frames_[std::min(ply, kCapacity - 1)];
    }

    [[nodiscard]] constexpr const SearchFrame& frame(const std::size_t ply) const noexcept {
        return frames_[std::min(ply, kCapacity - 1)];
    }

    constexpr void reset() noexcept {
        frames_ = {};
    }

private:
    std::array<SearchFrame, kCapacity> frames_{};
};

static_assert(kSearchStackCapacity >= kPrincipalVariationCapacity,
              "SearchStack capacity must cover PrincipalVariation capacity");
static_assert([]() constexpr {
    SearchStack stack;
    stack.frame(0).static_eval = 42;
    stack.frame(SearchStack::kCapacity + 99).move_count = 7;
    const bool clamped =
        stack.frame(SearchStack::kCapacity - 1).move_count == 7 &&
        stack.frame(SearchStack::kCapacity).move_count == 7;
    stack.reset();
    return clamped && stack.frame(0).static_eval == 0 &&
           stack.frame(SearchStack::kCapacity - 1).move_count == 0;
}(), "SearchStack must clamp out-of-range plies and clear all frames on reset");

} // namespace koi::detail
