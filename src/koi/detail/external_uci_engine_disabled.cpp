#include "koi/detail/external_uci_engine.hpp"

#include "koi/game_state.hpp"

namespace koi::detail {

struct ExternalUciEngine::PlatformHandle {};

ExternalUciEngine::~ExternalUciEngine() {
    close();
}

ExternalUciEngine::ExternalUciEngine(ExternalUciEngine&& other) noexcept {
    steal_from(other);
}

ExternalUciEngine& ExternalUciEngine::operator=(ExternalUciEngine&& other) noexcept {
    if (this != &other) {
        close();
        steal_from(other);
    }
    return *this;
}

void ExternalUciEngine::steal_from(ExternalUciEngine& other) noexcept {
    handle_ = other.handle_;
    other.handle_ = nullptr;
    read_buffer_ = std::move(other.read_buffer_);
    engine_name_ = std::move(other.engine_name_);
    has_threads_ = other.has_threads_;
    has_hash_ = other.has_hash_;
    has_multipv_ = other.has_multipv_;
    has_analyse_mode_ = other.has_analyse_mode_;
    current_multipv_ = other.current_multipv_;
}

void ExternalUciEngine::close() noexcept {
    handle_ = nullptr;
}

std::expected<ExternalUciEngine, std::string> ExternalUciEngine::launch(
    const std::filesystem::path&, std::size_t, std::size_t) {
    return std::unexpected(
        "external AnalysisEngine delegation is disabled in SIMD-variant binaries; "
        "run baseline koi, pass koi elo --engine <path>, or set KOI_CPU_VARIANT=generic");
}

std::expected<void, std::string> ExternalUciEngine::new_game() {
    return std::unexpected("external AnalysisEngine delegation is unavailable in this binary");
}

std::expected<ExternalAnalysisLine, std::string> ExternalUciEngine::analyze_position(
    const GameState&, const SearchLimits&, std::size_t, std::optional<Move>) {
    return std::unexpected("external AnalysisEngine delegation is unavailable in this binary");
}

std::expected<GameAnnotationResult, std::string> annotate_game_with_external_engine(
    ExternalUciEngine&, const GameState&, std::span<const Move>, const MoveAnnotationOptions&) {
    return std::unexpected(
        "external AnalysisEngine delegation is disabled in SIMD-variant binaries; "
        "run baseline koi, pass koi elo --engine <path>, or set KOI_CPU_VARIANT=generic");
}

} // namespace koi::detail
