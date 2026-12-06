# Koi Chess Engine

**Koi** is an open-source **C++26 UCI chess engine** for standard chess on **Windows x64**, **Linux x86-64**, and **macOS arm64 (Apple Silicon)**.

It combines Fancy Magic / BMI2 PEXT bitboards, iterative-deepening Principal Variation Search (PVS), Lazy SMP parallelism, and a lockless 24-byte XOR transposition table with a **HalfKA-HM SCReLU NNUE** evaluator, a built-in tapered classical evaluator (`EvalMode=hce`), and zero-configuration support for Polyglot opening books and Syzygy endgame tablebases.

<div class="grid cards" markdown>

-   **Download & Play**

    ---

    Grab the latest self-contained Windows, Linux, or macOS archive with bundled `koi.nnue` and verified CC0 `book.bin`.

    [GitHub Releases](https://github.com/nhatquang1701/Koi/releases) · [Changelog](CHANGELOG.md)

-   **User Guide & GUIs**

    ---

    Configure Koi in En Croissant, Pawn Appétit, Cute Chess, Lucas Chess, or Arena, and tune UCI options, books, and Syzygy tablebases.

    [Open User Guide](docs/USER_GUIDE.md)

-   **Architecture & Engine Spec**

    ---

    Explore the module map, step-by-step codebase walkthrough, concurrency ownership, search pruning formulas, time management math, and NNUE container specs.

    [Architecture](docs/ARCHITECTURE.md) · [Walkthrough](docs/CODEBASE_WALKTHROUGH.md) · [Engine Spec](docs/ENGINE_SPEC.md)

-   **NNUE Pipeline & Development**

    ---

    Train HalfKA-HM networks with Bullet or PyTorch, run SPRT strength gates, and contribute with CMake Presets.

    [NNUE Pipeline](docs/NNUE_PIPELINE.md) · [Contributing](CONTRIBUTING.md)

</div>

---

## 60-Second Quick Start

1. **Extract a release archive** (or build via `cmake --preset <platform>-release`).
2. **Register `koi`** (`koi.exe` on Windows) as a UCI engine in your chess GUI.
3. **Play or analyze** with `Hash = 512` and `Threads = 1` (deterministic) or `Threads = 4` (Lazy SMP).

Koi discovers its assets automatically with zero config files:

- **NNUE Network:** Loads `koi.nnue` beside the executable automatically at boot (`--hce`, `EvalMode=hce`, or `KOI_EVALUATOR=hce` switches to the built-in classical evaluator; `--nnue <path>` loads an explicit network).
- **Opening Book:** Ships a compact Stockfish-verified CC0 Polyglot `book.bin` beside the executable (auto-detected unless `OwnBook=false` is explicitly set).
- **Syzygy Tablebases:** Drop 3–7 man `.rtbw`/`.rtbz` files into `syzygy/` beside the executable (or set `SyzygyPath`) for automatic root and interior probing.

---

## Interactive CLI Highlights

```bash
koi bench                  # OpenBench-compatible deterministic benchmark
koi speedtest 1 128 3      # Timed multi-position NPS throughput check
koi compiler               # Print toolchain, C++ standard, and ISA capabilities
koi nnue [path]            # Inspect NNUE container version, shape, and SHA-256 checksum
koi d [fen]                # Print ASCII board, FEN, Zobrist key, move count, and FIDE state
koi fen [fen]              # Print resulting 6-field FEN (e.g. fen moves e4 e5 Nf3)
koi epd [fen]              # Print standard EPD (hmvc/fmvn) for startpos/FEN/moves
koi key [fen]              # Print position, pawn, and Polyglot hash keys
koi moves [--san] [fen]    # List sorted legal moves (UCI or FIDE SAN)
koi pgn [fen]              # Export startpos/FEN/moves as FIDE PGN
koi flip [fen]             # Toggle side to move when legal (updated FEN)
koi book [fen]             # Probe active or --book <path> Polyglot weights
koi tb [fen]               # Probe active or --syzygy <dir> Syzygy tablebases
koi see <move> [fen]       # Compute static exchange evaluation (SEE) in cp
koi eval [fen]             # Inspect NNUE metadata or HCE term breakdown table
koi options                # Print live active protocol, evaluator, book, and Syzygy options
koi --hce eval [fen]       # Evaluate directly with classical HCE (no network)
koi --nnue <path> bench    # Benchmark an explicit NNUE weight file
koi perft 5 [fen]          # Run timed perft divide (depth 1..10) or `--suite` (6 CPW positions)
koi --hash 64 --threads 4 -c "uci" -c "go depth 6"  # Initial Hash/Threads + batch commands
koi --version              # Print version and git build commit
koi --engine-json          # Print En Croissant / Pawn Appétit JSON profile
```

Inside a UCI session, Koi also accepts `d`, `fen`, `epd`, `key`, `moves [san]`, `book`, `tb`, `eval`, `nnue`, `flip`, `makemove <move...>`, `undo [plies]`, `history`, `pgn`, `annotate <move|game>`, `see <move>`, `options`, `compiler`, `bench [depth [hash [threads]]]`, `speedtest [threads [hash [seconds]]]`, `perft <depth|suite>`, `wait`, and `help` (and one-shot CLI position arguments accept `startpos`, a FEN, or `moves <uci|san>...`). For full flag details, see the [CLI & Interactive Reference](docs/CLI.md).

---

## Explore the Documentation

| Section | Contents |
| :--- | :--- |
| **[User Guide](docs/USER_GUIDE.md)** | Installation, build presets, UCI options, time controls, GUI registration, opening books, and Syzygy tablebases. |
| **[CLI & Interactive Reference](docs/CLI.md)** | Zero-network subcommands (`compiler`, `nnue`, `d`, `fen`, `epd`, `key`, `moves`, `history`, `pgn`, `flip`, `book`, `tb`, `see`, `perft`), `--hce`/`--nnue`/`--book`/`--syzygy` flags, `eval`, interactive commands, protocols, and dev tools. |
| **[Lichess Bot](docs/lichess-bot.md)** | Running Koi on Lichess via `tools/bot/koi-bot.sh` with automated matchmaking and release updates. |
| **[System Architecture](docs/ARCHITECTURE.md)** | Interactive module diagram, translation-unit responsibilities, threading model, and 1.0.0 architecture boundaries. |
| **[Codebase Walkthrough](docs/CODEBASE_WALKTHROUGH.md)** | Step-by-step developer trace of the entire engine from CMake and boot through UCI, board rules, search, TT, time management, NNUE/HCE, assets, tooling, and modification checklists. |
| **[Engine Specification](docs/ENGINE_SPEC.md)** | Complete technical specification of rules, search heuristics, NNUE v2–v12 containers, time formulas, and UCI contracts. |
| **[NNUE Pipeline](docs/NNUE_PIPELINE.md)** | Self-play corpus generation, Bullet/PyTorch training, quantization, and equal-time SPRT promotion gates. |
| **[Contributing](CONTRIBUTING.md) & [CLA](CLA.md)** | Prerequisites, CMake Presets, CTest matrix, engineering rules, pull-request standards, and the Contributor License Agreement. |
| **[Developer Tools](tools/README.md) & [Test Suite](tests/README.md)** | `koi-bench`, `koi-perft`, `koi-replay`, PGO, Elo/SPRT harnesses, reliability fuzzers, and CTest labels. |
| **[Releases](docs/releases/v1.2.0.md) & [Security](SECURITY.md)** | Release highlights, strength measurements, changelog, and vulnerability disclosure policy. |
