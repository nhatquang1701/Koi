#include "koi/detail/root_coordinator.hpp"

#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

namespace koi::detail {

std::vector<std::size_t> RootCoordinator::rank(const std::span<const RootLine> lines) {
    std::vector<std::size_t> ranked;
    ranked.reserve(lines.size());
    for (std::size_t index = 0; index < lines.size(); ++index) {
        if (lines[index].completed) {
            ranked.push_back(index);
        }
    }
    std::ranges::sort(ranked, [&lines](const std::size_t left,
                                       const std::size_t right) {
        if (lines[left].score != lines[right].score) {
            return lines[left].score > lines[right].score;
        }
        // Keep exact nominal-depth lines ahead of equally scored selective
        // lines (matching serial root tie-breaking), without letting a
        // lower-scoring exact line overturn a higher-scoring candidate.
        if (lines[left].exact != lines[right].exact) {
            return lines[left].exact;
        }
        return lines[left].stable_index < lines[right].stable_index;
    });
    return ranked;
}

} // namespace koi::detail
