#include "koi/opening_book.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <limits>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

#include "koi/game_state.hpp"
#include "koi/piece_values.hpp"

namespace koi {

namespace {

struct Record {
    std::uint16_t move = 0;
    std::uint16_t weight = 0;
    std::uint32_t learn = 0;
};

struct FileSignature {
    std::filesystem::path path;
    std::filesystem::file_time_type timestamp{};
    std::uintmax_t size = 0;
    bool exists = false;

    friend bool operator==(const FileSignature&, const FileSignature&) = default;
};

template <class UInt>
constexpr UInt read_big_endian(std::span<const unsigned char> bytes, std::size_t offset) noexcept {
    UInt value = 0;
    for (std::size_t index = 0; index < sizeof(UInt); ++index) {
        value = static_cast<UInt>((value << 8) | bytes[offset + index]);
    }
    return value;
}

std::optional<FileSignature> signature_for(const std::filesystem::path& path) {
    std::error_code error;
    const std::filesystem::path absolute = std::filesystem::absolute(path, error);
    if (error) {
        return std::nullopt;
    }
    const std::filesystem::path canonical = std::filesystem::weakly_canonical(absolute, error);
    if (error) {
        return std::nullopt;
    }
    const bool exists = std::filesystem::is_regular_file(canonical, error);
    if (error) {
        return std::nullopt;
    }
    if (!exists) {
        return FileSignature{canonical, {}, 0, false};
    }
    const std::filesystem::file_time_type timestamp = std::filesystem::last_write_time(canonical, error);
    if (error) {
        return std::nullopt;
    }
    const std::uintmax_t size = std::filesystem::file_size(canonical, error);
    if (error) {
        return std::nullopt;
    }
    return FileSignature{canonical, timestamp, size, true};
}

std::optional<Move> decode_move(std::uint16_t encoded, const GameState& state) noexcept {
    // Polyglot encodes destination in bits 0..5 and origin in bits 6..11.
    // This ordering is easy to invert accidentally because Koi's coordinate
    // move representation is written from -> to.
    const std::uint8_t source = static_cast<std::uint8_t>((encoded >> 6) & 0x3f);
    std::uint8_t target = static_cast<std::uint8_t>(encoded & 0x3f);
    const std::uint8_t promotion_code = static_cast<std::uint8_t>((encoded >> 12) & 0x7);
    Promotion promotion = Promotion::none;
    switch (promotion_code) {
    case 0:
        break;
    case 1:
        promotion = Promotion::knight;
        break;
    case 2:
        promotion = Promotion::bishop;
        break;
    case 3:
        promotion = Promotion::rook;
        break;
    case 4:
        promotion = Promotion::queen;
        break;
    default:
        return std::nullopt;
    }

    const Square from = Square::from_index(source);
    const Square encoded_to = Square::from_index(target);
    const Piece moving_piece = state.piece_at(from);
    const Piece destination_piece = state.piece_at(encoded_to);
    if (moving_piece.type == PieceType::king && destination_piece.type == PieceType::rook &&
        moving_piece.color == destination_piece.color && from.rank() == encoded_to.rank()) {
        target = static_cast<std::uint8_t>(from.index() / 8 * 8 + (encoded_to.index() > from.index() ? 6 : 2));
    }

    const Move move(from, Square::from_index(target), promotion);
    return state.is_legal(move) ? std::optional<Move>(move) : std::nullopt;
}

constexpr std::uint32_t book_move_tie_break_key(Move move) noexcept {
    const auto square_key = [](Square square) noexcept -> std::uint32_t {
        if (square.index() == Square::kInvalid) {
            return 64;
        }
        return static_cast<std::uint32_t>(square.index() % 8) * 8U + square.index() / 8U;
    };

    std::uint32_t promotion_key = 0;
    switch (move.promotion()) {
    case Promotion::bishop:
        promotion_key = 1;
        break;
    case Promotion::knight:
        promotion_key = 2;
        break;
    case Promotion::queen:
        promotion_key = 3;
        break;
    case Promotion::rook:
        promotion_key = 4;
        break;
    case Promotion::none:
        break;
    }

    return (square_key(move.from()) * 64U + square_key(move.to())) * 5U + promotion_key;
}

static_assert([]() constexpr -> bool {
    const std::array<unsigned char, 8> bytes{0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF};
    const Move a2a3(Square::from_index(8), Square::from_index(16));
    const Move b2b3(Square::from_index(9), Square::from_index(17));
    const Move promo_b(Square::from_index(48), Square::from_index(56), Promotion::bishop);
    const Move promo_q(Square::from_index(48), Square::from_index(56), Promotion::queen);
    return read_big_endian<std::uint16_t>(bytes, 0) == 0x0123U &&
        read_big_endian<std::uint32_t>(bytes, 2) == 0x456789ABU &&
        read_big_endian<std::uint64_t>(bytes, 0) == 0x0123456789ABCDEFULL &&
        book_move_tie_break_key(a2a3) < book_move_tie_break_key(b2b3) &&
        book_move_tie_break_key(promo_b) < book_move_tie_break_key(promo_q);
}());

constexpr int kBookSafetyLossThreshold = 250;
constexpr std::size_t kBookSafetyNodeBudget = 512;
// Each 16-byte record can expand into an unordered_map node and vector capacity.
// Keep the external input cap conservative so a valid-looking book cannot amplify
// into an unbounded memory allocation while loading.
constexpr std::uintmax_t kMaximumBookFileSize = 16U * 1024U * 1024U;

int material_score(const GameState& state, const Color perspective) noexcept {
    const Color opponent = opposite(perspective);
    int score = 0;
    for (std::uint8_t index = std::to_underlying(PieceType::pawn);
         index <= std::to_underlying(PieceType::king); ++index) {
        const PieceType type = static_cast<PieceType>(index);
        const int diff = std::popcount(state.piece_bitboard(type, perspective)) -
            std::popcount(state.piece_bitboard(type, opponent));
        score += diff * piece_material_value(type);
    }
    return score;
}

int forcing_material_probe(GameState& state, Color perspective, int depth,
                           bool maximizing, int alpha, int beta,
                           std::size_t& budget, bool& complete) noexcept {
    const int stand_pat = material_score(state, perspective);
    constexpr int kBookSafetyMateScore = 100'000;
    const bool in_check = state.in_check();
    if (depth <= 0) {
        if (in_check && !state.has_legal_move()) {
            return maximizing ? -kBookSafetyMateScore : kBookSafetyMateScore;
        }
        return stand_pat;
    }
    if (budget == 0) {
        complete = false;
        return stand_pat;
    }
    --budget;

    int best = maximizing ? std::numeric_limits<int>::min() : std::numeric_limits<int>::max();
    if (!in_check) {
        // Quiescence stand-pat: a side not in check can play a quiet move
        // rather than being forced into a losing capture or check.
        best = stand_pat;
        if (maximizing) {
            if (best >= beta) {
                return best;
            }
            alpha = std::max(alpha, best);
        } else {
            if (best <= alpha) {
                return best;
            }
            beta = std::min(beta, best);
        }
    }

    MoveMetadataList moves;
    const bool has_legal_move = state.legal_tactical_moves_with_metadata(moves, true);
    if (!has_legal_move) {
        if (in_check) {
            return maximizing ? -kBookSafetyMateScore : kBookSafetyMateScore;
        }
        return stand_pat;
    }
    if (moves.empty()) {
        return stand_pat;
    }

    for (const MoveMetadata& metadata : moves) {
        GameState child = state;
        if (!child.make_legal_move(metadata)) {
            continue;
        }
        const int score = forcing_material_probe(child, perspective, depth - 1, !maximizing,
                                                 alpha, beta, budget, complete);
        if (maximizing) {
            best = std::max(best, score);
            alpha = std::max(alpha, best);
        } else {
            best = std::min(best, score);
            beta = std::min(beta, best);
        }
        if (alpha >= beta) {
            break;
        }
        if (budget == 0) {
            complete = false;
            break;
        }
    }
    return best == std::numeric_limits<int>::min() || best == std::numeric_limits<int>::max() ?
        stand_pat : best;
}

bool safe_book_move(const GameState& state, const Move& move, std::uint8_t safety_depth) noexcept {
    if (safety_depth == 0) {
        return true;
    }
    const auto metadata = state.describe_move(move);
    if (!metadata.has_value()) {
        return false;
    }
    GameState after = state;
    after.detach_mirror();
    if (!after.make_legal_move(*metadata)) {
        return false;
    }
    if (after.is_terminal()) {
        return true;
    }

    const Color perspective = state.side_to_move();
    const int before = material_score(state, perspective);
    const int threshold = before - kBookSafetyLossThreshold;
    const int probe_depth = std::min<int>(safety_depth, 3);
    std::size_t budget = kBookSafetyNodeBudget;
    bool complete = true;
    const int worst_forcing_line = forcing_material_probe(
        after, perspective, probe_depth, false, threshold - 1, threshold, budget, complete);
    return complete && worst_forcing_line >= threshold;
}

std::vector<BookChoice> collect_book_choices(const GameState& state,
                                             const std::span<const Record> records,
                                             std::uint64_t* total_weight_out = nullptr) {
    std::vector<BookChoice> choices;
    choices.reserve(records.size());
    std::uint64_t total_weight = 0;
    for (const Record& entry : records) {
        if (entry.weight == 0) {
            continue;
        }
        const std::optional<Move> move = decode_move(entry.move, state);
        if (!move.has_value()) {
            continue;
        }
        if (total_weight_out != nullptr &&
            total_weight > std::numeric_limits<std::uint64_t>::max() - entry.weight) {
            continue;
        }
        choices.push_back(BookChoice{*move, entry.weight, entry.learn});
        total_weight += entry.weight;
    }
    if (total_weight_out != nullptr) {
        *total_weight_out = total_weight;
    }
    return choices;
}

} // namespace

class OpeningBook::Impl {
public:
    struct Cache {
        FileSignature signature;
        std::unordered_map<std::uint64_t, std::vector<Record>> records;
        bool usable = false;
    };

    explicit Impl(std::filesystem::path directory)
        : executable_directory(std::move(directory)), file("book.bin") {}

    [[nodiscard]] std::shared_ptr<const Cache> load() const {
        std::scoped_lock lock(mutex);
        std::shared_ptr<Cache> replacement;
        try {
            std::filesystem::path resolved = file;
            if (resolved.is_relative() && !executable_directory.empty()) {
                resolved = executable_directory / resolved;
            }
            const std::optional<FileSignature> signature = signature_for(resolved);
            if (!signature) {
                return {};
            }
            if (cache && cache->signature == *signature) {
                return cache;
            }

            if (!signature->exists) {
                replacement = std::make_shared<Cache>();
                replacement->signature = *signature;
                cache = replacement;
                return cache;
            }

            const std::uintmax_t size = signature->size;
            if (size == 0 || size % 16 != 0 || size > kMaximumBookFileSize) {
                return {};
            }

            std::ifstream stream(signature->path, std::ios::binary);
            if (!stream) {
                // Transient open failure (lock, AV scan, share violation): do
                // not publish a negative cache entry, so the next probe retries.
                return {};
            }
            std::vector<unsigned char> buffer(static_cast<std::size_t>(size));
            if (!stream.read(reinterpret_cast<char*>(buffer.data()),
                             static_cast<std::streamsize>(buffer.size()))) {
                return {};
            }
            replacement = std::make_shared<Cache>();
            replacement->signature = *signature;
            replacement->records.reserve(buffer.size() / 32U + 1U);
            const std::span<const unsigned char> bytes(buffer);
            for (std::size_t offset = 0; offset < bytes.size(); offset += 16U) {
                const auto record = bytes.subspan(offset, 16U);
                const std::uint64_t key = read_big_endian<std::uint64_t>(record, 0U);
                replacement->records[key].push_back(Record{
                    read_big_endian<std::uint16_t>(record, 8U),
                    read_big_endian<std::uint16_t>(record, 10U),
                    read_big_endian<std::uint32_t>(record, 12U),
                });
            }
            replacement->usable = !replacement->records.empty();
            cache = replacement;
            return cache;
        } catch (...) {
            // A partially read book is a failure, not evidence about the file:
            // leave the cache untouched so the next choose() retries the load.
            return {};
        }
    }

    void set_file(std::filesystem::path path) {
        std::scoped_lock lock(mutex);
        file = std::move(path);
        cache.reset();
    }

    void clear_cache() noexcept {
        try {
            std::scoped_lock lock(mutex);
            cache.reset();
        } catch (...) {
        }
    }

    std::filesystem::path executable_directory;
    std::filesystem::path file;
    mutable std::mutex mutex;
    mutable std::shared_ptr<const Cache> cache;
};

OpeningBook::OpeningBook(std::filesystem::path executable_directory)
    : impl_(std::make_shared<Impl>(std::move(executable_directory))) {}

bool OpeningBook::is_usable_file(const std::filesystem::path& path) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error) || error) {
        return false;
    }
    const std::uintmax_t size = std::filesystem::file_size(path, error);
    return !error && size >= 16U && size % 16U == 0 && size <= kMaximumBookFileSize;
}

std::optional<std::filesystem::path> discover_opening_book(
    const std::filesystem::path& directory) {
    if (directory.empty()) {
        return std::nullopt;
    }
    const std::array<std::filesystem::path, 3> candidates{
        directory / "book.bin",
        directory / "book" / "book.bin",
        directory / "book" / "koi.bin",
    };
    for (const std::filesystem::path& candidate : candidates) {
        if (OpeningBook::is_usable_file(candidate) &&
            static_cast<bool>(std::ifstream(candidate, std::ios::binary))) {
            return candidate;
        }
    }
    return std::nullopt;
}

void OpeningBook::set_file(std::filesystem::path path) {
    impl_->set_file(std::move(path));
}

void OpeningBook::clear_cache() noexcept {
    impl_->clear_cache();
}

std::optional<BookChoice> OpeningBook::choose(
    const GameState& state, std::uint32_t root_ply, bool enabled,
    std::uint8_t maximum_depth, std::uint64_t random_seed, bool random_selection,
    bool safety_enabled, std::uint8_t safety_depth) const {
    if (!enabled || (maximum_depth != 0 && root_ply >= maximum_depth)) {
        return std::nullopt;
    }

    const std::uint64_t key = state.polyglot_key();
    const std::shared_ptr<const Impl::Cache> cache = impl_->load();
    if (!cache || !cache->usable) {
        return std::nullopt;
    }
    const auto entries = cache->records.find(key);
    if (entries == cache->records.end()) {
        return std::nullopt;
    }

    std::uint64_t total_weight = 0;
    std::vector<BookChoice> choices = collect_book_choices(state, entries->second, &total_weight);
    if (choices.empty() || total_weight == 0) {
        return std::nullopt;
    }

    std::optional<BookChoice> selected;
    if (!random_selection) {
        const auto best = std::ranges::max_element(
            choices, [](const BookChoice& left, const BookChoice& right) {
                if (left.weight != right.weight) {
                    return left.weight < right.weight;
                }
                return book_move_tie_break_key(left.move) > book_move_tie_break_key(right.move);
            });
        if (best != choices.end()) {
            selected = *best;
        }
    } else {
        // RandomSeed 0 is deterministic per position: the generator is seeded
        // with the Polyglot key alone, so BookRandom play is reproducible until
        // the user opts into a nonzero seed.  A nonzero seed still mixes with
        // the position, so different roots draw independent moves.
        const std::uint64_t seed = random_seed ^ key;
        std::mt19937_64 generator(seed);
        std::uniform_int_distribution<std::uint64_t> distribution(0, total_weight - 1);
        std::uint64_t random_choice = distribution(generator);
        for (const BookChoice& choice : choices) {
            if (random_choice < choice.weight) {
                selected = choice;
                break;
            }
            random_choice -= choice.weight;
        }
    }

    if (!selected.has_value()) {
        return std::nullopt;
    }
    if (safety_enabled && !safe_book_move(state, selected->move, safety_depth)) {
        return std::nullopt;
    }
    return selected;
}

std::vector<BookChoice> OpeningBook::probe_all(const GameState& state) const {
    const std::shared_ptr<const Impl::Cache> cache = impl_->load();
    if (!cache || !cache->usable) {
        return {};
    }
    const auto entries = cache->records.find(state.polyglot_key());
    if (entries == cache->records.end()) {
        return {};
    }
    std::vector<BookChoice> choices = collect_book_choices(state, entries->second);
    std::ranges::sort(choices, [](const BookChoice& left, const BookChoice& right) {
        if (left.weight != right.weight) {
            return left.weight > right.weight;
        }
        return book_move_tie_break_key(left.move) < book_move_tie_break_key(right.move);
    });
    return choices;
}

bool OpeningBook::contains_move(
    const GameState& state, const Move move, const std::uint32_t root_ply, const bool enabled,
    const std::uint8_t maximum_depth, const bool safety_enabled,
    const std::uint8_t safety_depth) const {
    if (!enabled || move.is_no_move() || (maximum_depth != 0 && root_ply >= maximum_depth)) {
        return false;
    }

    const std::shared_ptr<const Impl::Cache> cache = impl_->load();
    if (!cache || !cache->usable) {
        return false;
    }
    const auto entries = cache->records.find(state.polyglot_key());
    if (entries == cache->records.end()) {
        return false;
    }

    for (const Record& entry : entries->second) {
        if (entry.weight == 0) {
            continue;
        }
        const std::optional<Move> decoded = decode_move(entry.move, state);
        if (decoded.has_value() && *decoded == move) {
            return !safety_enabled || safe_book_move(state, move, safety_depth);
        }
    }
    return false;
}

} // namespace koi
