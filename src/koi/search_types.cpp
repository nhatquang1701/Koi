#include "koi/search_types.hpp"

#include <algorithm>
#include <thread>

#include "koi/game_state.hpp"

namespace koi {

SearchRequestIdentity SearchRequestIdentity::from(const GameState& root,
                                                  const std::uint64_t generation) {
    return SearchRequestIdentity{generation, root.position_key(), root.fen()};
}

std::size_t maximum_search_threads() noexcept {
    const unsigned hardware = std::thread::hardware_concurrency();
    return std::max<std::size_t>(1, std::min<std::size_t>(64, hardware == 0 ? 1 : hardware));
}

} // namespace koi
