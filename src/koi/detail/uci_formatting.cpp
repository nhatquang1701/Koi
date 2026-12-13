#include "koi/detail/uci_support.hpp"

#include "koi/classical_evaluator.hpp"
#include "koi/detail/nnue_manifest.hpp"
#include "koi/detail/uci_format_helpers.hpp"
#include "koi/evaluator.hpp"
#include "koi/nnue.hpp"
#include "koi/opening_book.hpp"
#include "koi/syzygy_tablebase.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace koi::detail {

namespace {

std::string format_legal_moves_impl(const GameState& position, const bool san) {
    std::array<Move, kMaximumLegalMoves> raw_moves{};
    const std::size_t move_count =
        std::min(position.legal_moves_into(raw_moves), raw_moves.size());
    std::vector<std::string> moves;
    moves.reserve(move_count);
    for (const Move move : std::span{raw_moves}.first(move_count)) {
        if (san) {
            const std::optional<std::string> text = move_to_san(position, move);
            moves.push_back(text.has_value() ? *text : move.uci());
        } else {
            moves.push_back(move.uci());
        }
    }
    std::ranges::sort(moves);
    std::string buffer;
    buffer.reserve(32U + moves.size() * 6U);
    buffer += "Legal moves (";
    append_int(buffer, moves.size());
    buffer += "):";
    if (moves.empty()) {
        buffer += " (none)";
    } else {
        for (const std::string& move : moves) {
            buffer.push_back(' ');
            buffer += move;
        }
    }
    buffer.push_back('\n');
    return buffer;
}

enum class NnueArchitectureStyle : std::uint8_t {
    compact,
    verbose,
};

void append_nnue_architecture(std::string& buffer, const NnueManifest& manifest,
                              const NnueArchitectureStyle style) {
    const bool verbose = style == NnueArchitectureStyle::verbose;
    const std::string_view arrow = verbose ? " -> " : "->";
    const std::string_view times_two = verbose ? " x 2" : "x2";

    const auto append_residual_l1_l2 = [&](const std::string_view verbose_prefix,
                                           const std::string_view compact_prefix) {
        buffer += verbose ? verbose_prefix : compact_prefix;
        append_int(buffer, halfka_v11_l1_units(manifest));
        buffer += verbose ? ", L2=" : " L2=";
        append_int(buffer, halfka_v11_l2_units(manifest));
        if (verbose) {
            buffer.push_back(')');
        }
    };

    append_int(buffer, manifest.layer_sizes[0]);
    buffer += arrow;
    append_int(buffer, manifest.layer_sizes[1]);
    if (is_halfka_hm_v12(manifest)) {
        buffer += arrow;
        append_int(buffer, manifest.layer_sizes[1] / 2U);
        buffer += verbose ? " x 2 (pairwise) -> " : "x2(pair)->";
        append_int(buffer, manifest.layer_sizes[2]);
        append_residual_l1_l2(" (+ residual L1=", " + res L1=");
    } else if (uses_halfka_hm_psqt(manifest)) {
        buffer += times_two;
        buffer += arrow;
        append_int(buffer, manifest.layer_sizes[2]);
        append_residual_l1_l2(" (+ PSQT, residual L1=", " + PSQT + res L1=");
    } else if (uses_halfka_hm_v11_l2(manifest)) {
        buffer += times_two;
        buffer += arrow;
        append_int(buffer, manifest.layer_sizes[2]);
        append_residual_l1_l2(" (+ residual L1=", " + res L1=");
    } else if (is_halfka_hm_v10(manifest)) {
        buffer += times_two;
        buffer += arrow;
        append_int(buffer, manifest.layer_sizes[2]);
        buffer += verbose ? " (+ residual L1=" : " + res L1=";
        append_int(buffer, manifest.layer_sizes[3]);
        if (verbose) {
            buffer.push_back(')');
        }
    } else if (is_halfka_hm_v9(manifest) || is_halfka_dual_v4(manifest)) {
        buffer += times_two;
        buffer += arrow;
        append_int(buffer, manifest.layer_sizes[2]);
    } else if (is_halfka_king_bucket_v1(manifest)) {
        buffer += arrow;
        append_int(buffer, manifest.layer_sizes[2]);
    } else if (uses_halfka_threat_features(manifest)) {
        buffer += times_two;
        buffer += arrow;
        append_int(buffer, manifest.layer_sizes[3]);
        buffer += arrow;
        append_int(buffer, manifest.layer_sizes[2]);
    } else {
        buffer += arrow;
        append_int(buffer, manifest.layer_sizes[2]);
        buffer += arrow;
        append_int(buffer, manifest.layer_sizes[3]);
    }
}

void append_nnue_quantization(std::string& buffer, const NnueNetwork& network,
                              const bool include_shifts) {
    const NnueManifest& manifest = network.manifest;
    buffer += manifest.quantization;
    if (uses_halfka_hm_v2(manifest)) {
        buffer += " (QA=";
        append_int(buffer, static_cast<unsigned>(network.qa));
        buffer += ", QB=";
        append_int(buffer, static_cast<unsigned>(network.qb));
        buffer += ", scale=";
        append_int(buffer, network.eval_scale);
        buffer.push_back(')');
    } else if (include_shifts &&
               (network.hidden_shift != 0 || network.bottleneck_shift != 0 ||
                network.output_shift != 0 || network.l1_shift != 0 ||
                network.l1_diff_shift != 0)) {
        buffer += " (shifts: h=";
        append_int(buffer, static_cast<unsigned>(network.hidden_shift));
        buffer += " b=";
        append_int(buffer, static_cast<unsigned>(network.bottleneck_shift));
        buffer += " o=";
        append_int(buffer, static_cast<unsigned>(network.output_shift));
        if (network.l1_shift != 0 || network.l1_diff_shift != 0) {
            buffer += " l1=";
            append_int(buffer, static_cast<unsigned>(network.l1_shift));
            buffer += " diff=";
            append_int(buffer, static_cast<unsigned>(network.l1_diff_shift));
        }
        buffer.push_back(')');
    }
}

void append_classical_eval_trace(std::string& buffer,
                                 const ClassicalEvalTrace& tr) {
    const int phase = std::clamp(tr.phase, 0, 24);
    auto write_row = [&buffer, phase](const std::string_view label, const ClassicalScore s) {
        const int total_cp = (s.mg * phase + s.eg * (24 - phase)) / 24;
        append_left_padded(buffer, label, 15);
        buffer += "| ";
        append_signed_pawns(buffer, s.mg, 7);
        buffer += " | ";
        append_signed_pawns(buffer, s.eg, 7);
        buffer += " | ";
        append_signed_pawns(buffer, total_cp, 6);
        buffer.push_back('\n');
    };
    buffer += "\nTerm           |      MG |      EG |   Total\n"
              "---------------+---------+---------+--------\n";
    write_row("Material", tr.material);
    write_row("PST", tr.pst);
    write_row("Mobility", tr.mobility);
    write_row("Pawns", tr.pawns);
    write_row("King safety", tr.king_safety);
    write_row("Threats", tr.threats);
    write_row("Pieces", tr.piece_terms);
    write_row("Space & dev", tr.space_dev);
    write_row("Tempo", tr.tempo);
    buffer += "---------------+---------+---------+--------\n";
    append_left_padded(buffer, "Total (White)", 15);
    buffer += "| ";
    append_signed_pawns(buffer, tr.total.mg, 7);
    buffer += " | ";
    append_signed_pawns(buffer, tr.total.eg, 7);
    buffer += " | ";
    append_signed_pawns(buffer, tr.total_white_cp, 6);
    buffer.push_back('\n');
    if (tr.insufficient_material) {
        buffer += "Note           : insufficient material draw (score 0 cp)\n";
    } else if (tr.opposite_bishop_draw) {
        buffer += "Note           : opposite-colored bishops damping applied (1/4)\n";
    }
}

[[nodiscard]] std::uint64_t compute_nps(const std::uint64_t total_nodes,
                                        const std::int64_t safe_elapsed_ms) noexcept {
    const auto denom = static_cast<std::uint64_t>(safe_elapsed_ms);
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

} // namespace

std::string format_ascii_board(const GameState& position) {
    std::array<Piece, 64> board{};
    position.copy_board_to(board);
    const std::string fen = position.fen();
    const std::uint64_t key = position.position_key();
    const bool white_to_move = (position.side_to_move() == Color::white);
    const bool checked = position.in_check();

    auto piece_symbol = [](const Piece piece) noexcept -> char {
        char symbol = ' ';
        switch (piece.type) {
        case PieceType::pawn:   symbol = 'P'; break;
        case PieceType::knight: symbol = 'N'; break;
        case PieceType::bishop: symbol = 'B'; break;
        case PieceType::rook:   symbol = 'R'; break;
        case PieceType::queen:  symbol = 'Q'; break;
        case PieceType::king:   symbol = 'K'; break;
        case PieceType::none:   return ' ';
        }
        return piece.color == Color::white ? symbol : static_cast<char>(symbol - 'A' + 'a');
    };

    std::string buffer;
    buffer.reserve(768);
    buffer += "\n +---+---+---+---+---+---+---+---+\n";
    for (int rank = 7; rank >= 0; --rank) {
        buffer += " |";
        for (int file = 0; file < 8; ++file) {
            const Piece piece = board[static_cast<std::size_t>(rank * 8 + file)];
            buffer.push_back(' ');
            buffer.push_back(piece_symbol(piece));
            buffer += " |";
        }
        buffer.push_back(' ');
        buffer.push_back(static_cast<char>('1' + rank));
        buffer += "\n +---+---+---+---+---+---+---+---+\n";
    }
    const std::size_t legal_count = position.legal_moves_into({});
    std::string_view state_label = "ongoing";
    if (legal_count == 0) {
        state_label = checked
            ? (white_to_move ? "checkmate (black wins)" : "checkmate (white wins)")
            : "stalemate";
    } else {
        switch (position.draw_status()) {
        case DrawStatus::automatic_fivefold:
            state_label = "draw (fivefold repetition)";
            break;
        case DrawStatus::claimable_threefold:
            state_label = "draw (threefold repetition)";
            break;
        case DrawStatus::automatic_seventy_five_move:
            state_label = "draw (75-move rule)";
            break;
        case DrawStatus::claimable_fifty_move:
            state_label = "draw (50-move rule)";
            break;
        case DrawStatus::dead_position:
            state_label = "draw (insufficient material)";
            break;
        case DrawStatus::none:
            state_label = "ongoing";
            break;
        }
    }
    const std::uint64_t checkers_mask = position.checkers();
    buffer += "   a   b   c   d   e   f   g   h\n\nFen   : ";
    buffer += fen;
    buffer += "\nKey   : ";
    buffer += debug_hex(key);
    buffer += "\nSide  : ";
    buffer += white_to_move ? "white" : "black";
    buffer += "\nCheck : ";
    buffer += checked ? "yes" : "no";
    if (checkers_mask != 0) {
        buffer += " (";
        bool first_checker = true;
        std::uint64_t remaining = checkers_mask;
        while (remaining != 0) {
            const auto square = static_cast<std::uint8_t>(std::countr_zero(remaining));
            remaining &= remaining - 1;
            if (!first_checker) {
                buffer.push_back(' ');
            }
            first_checker = false;
            buffer += Square::from_index(square).uci();
        }
        buffer.push_back(')');
    }
    buffer += "\nMoves : ";
    append_int(buffer, legal_count);
    buffer += "\nState : ";
    buffer += state_label;
    buffer.push_back('\n');
    return buffer;
}

std::string format_key_info(const GameState& position) {
    std::string buffer;
    buffer.reserve(108);
    buffer += "Position key : ";
    buffer += debug_hex(position.position_key());
    buffer += "\nPawn key     : ";
    buffer += debug_hex(position.pawn_key());
    buffer += "\nPolyglot key : ";
    buffer += debug_hex(position.polyglot_key());
    buffer.push_back('\n');
    return buffer;
}

std::string format_legal_moves(const GameState& position) {
    return format_legal_moves_impl(position, false);
}

std::string format_legal_moves_san(const GameState& position) {
    return format_legal_moves_impl(position, true);
}

std::string format_book_entries(const std::string_view book_name,
                                const std::vector<BookChoice>& entries) {
    std::string buffer;
    buffer.reserve(64U + entries.size() * 40U);
    if (entries.empty()) {
        buffer += "Opening book : ";
        buffer += book_name;
        buffer += " (no moves for position)\n";
        return buffer;
    }
    std::uint64_t total_weight = 0;
    for (const BookChoice& entry : entries) {
        total_weight += entry.weight;
    }
    buffer += "Opening book : ";
    buffer += book_name;
    buffer += " (";
    append_int(buffer, entries.size());
    buffer += " moves, total weight ";
    append_int(buffer, total_weight);
    buffer += ")\n";
    std::array<char, 5> move_buf{};
    for (const BookChoice& entry : entries) {
        const double pct = total_weight > 0
            ? (100.0 * static_cast<double>(entry.weight) / static_cast<double>(total_weight))
            : 0.0;
        buffer += "  ";
        buffer += entry.move.format_uci(move_buf);
        buffer += "  weight=";
        append_int(buffer, entry.weight);
        buffer += " (";
        append_fixed_1(buffer, pct);
        buffer += "%)\n";
    }
    return buffer;
}

std::string format_syzygy_probe(const SyzygyTablebase* const syzygy, const GameState& position) {
    std::string buffer;
    buffer.reserve(96);
    if (syzygy == nullptr || !syzygy->enabled()) {
        buffer = "Syzygy : unavailable\n";
    } else if (!syzygy->probe_eligible(position)) {
        buffer += "Syzygy : loaded (max ";
        append_int(buffer, syzygy->large_table_limit());
        buffer += " pieces; position has ";
        append_int(buffer, position.piece_count());
        buffer += ", not eligible)\n";
    } else if (const std::optional<SyzygyRootResult> root = syzygy->probe_root(position);
               !root.has_value()) {
        buffer += "Syzygy : loaded (max ";
        append_int(buffer, syzygy->large_table_limit());
        buffer += " pieces; no hit)\n";
    } else {
        const char* wdl_name = "draw";
        switch (root->wdl) {
        case SyzygyWdl::win:
            wdl_name = "win";
            break;
        case SyzygyWdl::cursed_win:
            wdl_name = "cursed win";
            break;
        case SyzygyWdl::draw:
            wdl_name = "draw";
            break;
        case SyzygyWdl::blessed_loss:
            wdl_name = "blessed loss";
            break;
        case SyzygyWdl::loss:
            wdl_name = "loss";
            break;
        }
        buffer += "Syzygy : ";
        buffer += wdl_name;
        buffer += " (";
        append_signed_int(buffer, root->score.score_cp);
        buffer += " cp) | moves:";
        if (root->moves.empty()) {
            buffer += " (none)";
        } else {
            std::array<char, 5> move_buf{};
            for (const Move& move : root->moves) {
                buffer.push_back(' ');
                buffer += move.format_uci(move_buf);
            }
        }
        buffer.push_back('\n');
    }
    return buffer;
}

std::string format_eval_summary(const GameState& position,
                                const Evaluator* const evaluator,
                                const bool hce_active) {
    std::string buffer;
    buffer.reserve(512);
    if (evaluator == nullptr) {
        buffer += "Evaluator      : unavailable\n";
        return buffer;
    }
    const int score_stm = evaluator->evaluate(position, position.side_to_move());
    const int score_white =
        (position.side_to_move() == Color::white) ? score_stm : -score_stm;
    auto append_score = [&buffer](const int cp) {
        append_signed_pawns(buffer, cp);
        buffer += " (";
        append_signed_int(buffer, cp);
        buffer += " cp)";
    };
    SearchInfo eval_info;
    eval_info.score_cp = score_stm;
    const Wdl wdl = score_to_wdl(eval_info);
    const NnueEvaluator* const nnue =
        hce_active ? nullptr : dynamic_cast<const NnueEvaluator*>(evaluator);
    buffer += "Evaluator      : ";
    if (hce_active) {
        buffer += "HCE (classical tapered)";
    } else if (nnue != nullptr && nnue->network() != nullptr) {
        const NnueManifest& m = nnue->network()->manifest;
        buffer += "NNUE (v";
        append_int(buffer, m.version);
        buffer.push_back(' ');
        buffer += m.feature_set;
        buffer += ", ";
        append_nnue_architecture(buffer, m, NnueArchitectureStyle::compact);
        buffer.push_back(')');
    } else {
        buffer += "NNUE";
    }
    buffer += "\nSide to move   : ";
    append_score(score_stm);
    buffer += "\nWhite relative : ";
    append_score(score_white);
    buffer += "\nWDL (stm)      : ";
    append_tenths(buffer, wdl.win);
    buffer += "% W / ";
    append_tenths(buffer, wdl.draw);
    buffer += "% D / ";
    append_tenths(buffer, wdl.loss);
    buffer += "% L\nGame phase     : ";
    append_int(buffer, position.game_phase());
    buffer += "/24 (pieces: ";
    append_int(buffer, position.piece_count());
    buffer += ")\n";
    if (nnue != nullptr && nnue->network() != nullptr) {
        const NnueNetwork& net = *nnue->network();
        const NnueManifest& m = net.manifest;
        buffer += "Network SHA256 : ";
        buffer += hex_bytes(m.network_sha256.data(), 6);
        buffer.push_back('\n');
        if (m.layer_sizes[2] == kKoiNnueOutputBucketCount) {
            const std::size_t missing =
                32U - std::min<std::size_t>(32U, position.piece_count());
            const std::size_t bucket = std::min<std::size_t>(7U, missing / 4U);
            buffer += "Output bucket  : ";
            append_int(buffer, bucket);
            buffer += " (of 8)\n";
        }
        buffer += "Quantization   : ";
        append_nnue_quantization(buffer, net, false);
        buffer.push_back('\n');
    }
    if (const auto* hce = dynamic_cast<const ClassicalEvaluator*>(evaluator); hce != nullptr) {
        append_classical_eval_trace(buffer, hce->trace(position));
    }
    return buffer;
}

std::string format_interactive_help() {
    return
        "Koi interactive commands:\n"
        "  uci                                 Enter UCI mode and print options\n"
        "  isready                             Synchronize with the engine\n"
        "  position [startpos|fen ...] [moves] Set the board position\n"
        "  go [depth|movetime|nodes|infinite]  Start searching\n"
        "  stop                                Stop the active search\n"
        "  wait                                Wait for a finite search or perft to finish\n"
        "  d                                   Display ASCII board, FEN, key, and move count\n"
        "  fen                                 Print the current position FEN\n"
        "  epd                                 Print standard EPD (with hmvc and fmvn) of the current position\n"
        "  key                                 Print Zobrist position, pawn, and Polyglot hash keys\n"
        "  moves [san]                         List sorted legal UCI (or FIDE SAN) moves from current position\n"
        "  book                                Probe active Polyglot opening book entries\n"
        "  tb                                  Probe active Syzygy tablebases for root WDL/moves\n"
        "  eval                                Show active evaluator, score, WDL, and phase\n"
        "  nnue                                Show active loaded NNUE metadata and SHA-256\n"
        "  flip                                Flip side to move when legal\n"
        "  makemove <move...>                  Play one or more legal UCI/SAN moves on the current board\n"
        "  undo [plies]                        Step back N plies (default 1) in position history\n"
        "  history                             Show position origin, move history, and UCI command\n"
        "  pgn                                 Export current position and move history as FIDE PGN\n"
        "  see <move>                          Show static exchange evaluation for a legal UCI/SAN move\n"
        "  perft <depth|suite>                 Run interruptible perft divide (1..10) or 6-position CPW suite\n"
        "  bench [depth [hash [threads]]]      Run OpenBench-compatible benchmark\n"
        "  speedtest [threads [hash [secs]]]   Run timed NPS throughput benchmark\n"
        "  options                             Show live active UCI option values\n"
        "  compiler                            Show compiler, C++ standard, and ISA\n"
        "  help                                Show this command summary\n"
        "  quit                                Exit the engine\n";
}

std::string format_options_summary(const LiveOptionsSnapshot& snapshot) {
    const auto bool_str = [](const bool value) noexcept -> std::string_view {
        return value ? "true" : "false";
    };
    std::string buffer;
    buffer.reserve(640);
    buffer += "Protocol        : ";
    buffer += snapshot.protocol_name;
    buffer += "\nEvaluator       : ";
    buffer += snapshot.evaluator_name;
    buffer += "\nEvalFile        : ";
    buffer += snapshot.eval_file.empty() ? std::string_view{"<autodiscovery>"} : std::string_view{snapshot.eval_file};
    buffer += "\nHash            : ";
    append_int(buffer, snapshot.hash_mb);
    buffer += " MB\nThreads         : ";
    append_int(buffer, snapshot.threads);
    buffer += "\nMultiPV         : ";
    append_int(buffer, snapshot.multi_pv);
    buffer += "\nPonder          : ";
    buffer += bool_str(snapshot.ponder);
    buffer += "\nUCI_AnalyseMode : ";
    buffer += bool_str(snapshot.analyse_mode);
    buffer += "\nUCI_ShowWDL     : ";
    buffer += bool_str(snapshot.show_wdl);
    buffer += "\nContempt        : ";
    append_int(buffer, snapshot.contempt_cp);
    buffer += " cp\nMove Overhead   : ";
    append_int(buffer, snapshot.move_overhead_ms);
    buffer += " ms (dynamic: ";
    buffer += bool_str(snapshot.dynamic_overhead);
    buffer += ", observed: ";
    append_int(buffer, snapshot.observed_gui_overhead_ms);
    buffer += " ms)\nSlow Mover      : ";
    append_int(buffer, snapshot.slow_mover_percent);
    buffer += " %\nRandomSeed      : ";
    append_int(buffer, snapshot.random_seed);
    buffer += "\nOwnBook         : ";
    buffer += bool_str(snapshot.own_book);
    buffer += " (explicit: ";
    buffer += bool_str(snapshot.own_book_explicit);
    buffer += ", available: ";
    buffer += bool_str(snapshot.book_available);
    buffer += ", file: ";
    buffer += snapshot.book_file;
    buffer += ", depth: ";
    append_int(buffer, static_cast<unsigned>(snapshot.book_depth));
    buffer += ", random: ";
    buffer += bool_str(snapshot.book_random);
    buffer += ", safety: ";
    buffer += bool_str(snapshot.book_safety);
    buffer.push_back('/');
    append_int(buffer, static_cast<unsigned>(snapshot.book_safety_depth));
    buffer += ")\nSyzygyPath      : ";
    buffer += snapshot.syzygy_path.empty() ? std::string_view{"<none>"} : std::string_view{snapshot.syzygy_path};
    buffer += " (auto: ";
    buffer += bool_str(snapshot.syzygy_auto_detected);
    buffer += ", depth: ";
    append_int(buffer, static_cast<unsigned>(snapshot.syzygy_probe_depth));
    buffer += ", limit: ";
    append_int(buffer, static_cast<unsigned>(snapshot.syzygy_probe_limit));
    buffer += ", interior: ";
    append_int(buffer, static_cast<unsigned>(snapshot.syzygy_interior_depth));
    buffer += ", 50-move: ";
    buffer += bool_str(snapshot.syzygy_50_move_rule);
    buffer += ")\n";
    return buffer;
}

std::string format_nnue_info(const std::string_view display_path, const NnueNetwork& network) {
    const NnueManifest& manifest = network.manifest;
    std::string buffer;
    buffer.reserve(320);
    buffer += "NNUE file      : ";
    buffer += display_path;
    buffer += "\nFormat version : v";
    append_int(buffer, manifest.version);
    buffer += "\nFeature set    : ";
    buffer += manifest.feature_set;
    buffer += "\nArchitecture   : ";
    append_nnue_architecture(buffer, manifest, NnueArchitectureStyle::verbose);
    buffer += "\nQuantization   : ";
    append_nnue_quantization(buffer, network, true);
    buffer += "\nPayload bytes  : ";
    append_int(buffer, manifest.payload_size);
    buffer += "\nPayload SHA256 : ";
    buffer += hex_bytes(manifest.network_sha256.data(), manifest.network_sha256.size());
    buffer += "\nStatus         : valid (checksum verified)\n";
    return buffer;
}

std::string format_compiler_info(const std::string_view version, const std::string_view commit) {
    std::string buffer;
    buffer.reserve(192);
    buffer += "Koi ";
    buffer += version;
    buffer += " (";
    buffer += commit;
    buffer += ")\nCompiled by    : ";
#if defined(_MSC_VER)
    buffer += "MSVC ";
    append_int(buffer, _MSC_VER);
#elif defined(__apple_build_version__)
    buffer += "AppleClang ";
    append_int(buffer, __clang_major__);
    buffer.push_back('.');
    append_int(buffer, __clang_minor__);
    buffer.push_back('.');
    append_int(buffer, __clang_patchlevel__);
#elif defined(__clang__)
    buffer += "Clang ";
    append_int(buffer, __clang_major__);
    buffer.push_back('.');
    append_int(buffer, __clang_minor__);
    buffer.push_back('.');
    append_int(buffer, __clang_patchlevel__);
#elif defined(__GNUC__)
    buffer += "GCC ";
    append_int(buffer, __GNUC__);
    buffer.push_back('.');
    append_int(buffer, __GNUC_MINOR__);
    buffer.push_back('.');
    append_int(buffer, __GNUC_PATCHLEVEL__);
#else
    buffer += "Unknown";
#endif
    buffer += "\nC++ standard   : C++26\nArchitecture   : ";
#if defined(__x86_64__) || defined(_M_X64)
    buffer += "x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
    buffer += "arm64";
#else
    buffer += "64-bit";
#endif
    buffer += "\nSIMD / ISA     : ";
#if defined(KOI_CPU_REQUIRES_AVX512) || defined(__AVX512F__)
    buffer += "AVX-512";
#elif defined(KOI_CPU_REQUIRES_AVX2) || defined(__AVX2__)
    buffer += "AVX2";
#elif defined(__ARM_NEON)
    buffer += "NEON";
#if defined(__ARM_FEATURE_DOTPROD)
    buffer += " + SDOT";
#endif
#else
    buffer += "baseline";
#endif
#if defined(KOI_PEXT_ATTACKS) || defined(__BMI2__)
    buffer += " + BMI2 PEXT";
#endif
    buffer.push_back('\n');
    return buffer;
}

std::vector<std::string> format_perft_divide_lines(
    const std::vector<std::pair<Move, std::uint64_t>>& counts,
    const std::uint64_t total_nodes, const std::int64_t elapsed_ms) {
    const auto safe_elapsed_ms = std::max<std::int64_t>(1, elapsed_ms);
    const std::uint64_t nps = compute_nps(total_nodes, safe_elapsed_ms);
    std::vector<std::string> lines;
    lines.reserve(counts.size() + 2);
    for (const auto& [move, nodes] : counts) {
        lines.push_back(move.uci() + ": " + std::to_string(nodes));
    }
    lines.push_back("Nodes searched: " + std::to_string(total_nodes));
    lines.push_back("Time (ms): " + std::to_string(safe_elapsed_ms) +
                    " | Nodes/second: " + std::to_string(nps));
    return lines;
}

std::string format_bench_summary(const std::uint64_t total_nodes,
                                 const std::int64_t elapsed_ms) {
    const auto safe_elapsed_ms = std::max<std::int64_t>(1, elapsed_ms);
    const std::uint64_t nps = compute_nps(total_nodes, safe_elapsed_ms);
    return "\n===========================\nTotal time (ms) : " +
           std::to_string(safe_elapsed_ms) + "\nNodes searched  : " +
           std::to_string(total_nodes) + "\nNodes/second    : " +
           std::to_string(nps) + "\n";
}

std::string format_speedtest_summary(const std::size_t threads, const std::size_t hash_mb,
                                     const std::uint64_t total_nodes,
                                     const std::int64_t elapsed_ms) {
    const auto safe_elapsed_ms = std::max<std::int64_t>(1, elapsed_ms);
    const std::uint64_t nps = compute_nps(total_nodes, safe_elapsed_ms);
    return "\n===========================\nThreads         : " + std::to_string(threads) +
           "\nHash (MB)       : " + std::to_string(hash_mb) +
           "\nTotal time (ms) : " + std::to_string(safe_elapsed_ms) +
           "\nNodes searched  : " + std::to_string(total_nodes) +
           "\nNodes/second    : " + std::to_string(nps) + "\n";
}

std::string format_see_result(const std::string_view move_uci, const int gain_cp) {
    std::string out;
    out.reserve(move_uci.size() + 24U);
    out += "SEE ";
    out.append(move_uci);
    out += " : ";
    append_signed_int(out, gain_cp);
    out += " cp\n";
    return out;
}

std::string format_epd(const GameState& position) {
    const std::string fen = position.fen();
    std::array<std::string_view, 6> fields{};
    std::size_t count = 0;
    std::string_view cursor = fen;
    while (count < fields.size()) {
        const std::optional<std::string_view> token = next_ascii_token(cursor);
        if (!token.has_value()) {
            break;
        }
        fields[count++] = *token;
    }
    if (count < fields.size()) {
        return fen + '\n';
    }
    std::string epd;
    epd.reserve(fen.size() + 16);
    epd.append(fields[0]).push_back(' ');
    epd.append(fields[1]).push_back(' ');
    epd.append(fields[2]).push_back(' ');
    epd.append(fields[3]);
    epd += " hmvc ";
    epd.append(fields[4]);
    epd += "; fmvn ";
    epd.append(fields[5]);
    epd += ";\n";
    return epd;
}

[[nodiscard]] std::uint64_t compute_nps(const std::uint64_t total_nodes,
                                        const std::int64_t safe_elapsed_ms) noexcept {
    const auto denom = static_cast<std::uint64_t>(safe_elapsed_ms);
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

} // namespace koi::detail
