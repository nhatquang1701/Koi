#include "koi/search_types.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <thread>

#include "koi/game_state.hpp"

namespace koi {

SearchRequestIdentity SearchRequestIdentity::from(const GameState& root,
                                                  const std::uint64_t generation) {
    return SearchRequestIdentity{generation, root.position_key(), root.fen()};
}

std::size_t maximum_search_threads() noexcept {
    const unsigned hardware = std::thread::hardware_concurrency();
    return std::clamp<std::size_t>(hardware, 1, 64);
}

} // namespace koi
