# CLI & Interactive Reference

In addition to headless GUI communication, `koi` and its companion developer binaries provide terminal commands for inspecting boards, hash keys, opening books, Syzygy tablebases, NNUE evaluations, perft counts, and deterministic benchmarks.

---

## `koi` One-Shot CLI Commands

Run one-shot commands directly from a shell (`koi.exe` on Windows, `koi` on Linux and macOS):

```bash
# OpenBench-compatible deterministic benchmark (defaults: depth 10, 16 MB hash, 1 thread)
koi bench [depth [hash [threads]]]
koi --bench [depth [hash [threads]]]

# Timed multi-position NPS throughput benchmark (defaults: 1 thread, 128 MB hash, 3 seconds)
koi speedtest [threads [hash [seconds]]]
koi --speedtest [threads [hash [seconds]]]

# Build metadata, C++26 standard, and active SIMD ISA (no NNUE network required)
koi compiler
koi --compiler

# Native NNUE container metadata & SHA-256 payload checksum verifier
koi nnue [path]

# Timed perft divide from startpos/custom FEN (1..10) or 6-position CPW verification suite (no NNUE required)
koi perft <depth> [fen]
koi perft --suite

# Zero-network board diagram, six-field FEN, EPD, Zobrist/Polyglot hash keys, legal moves, PGN export, flip, book/TB probe, and SEE
koi d [fen]
koi --display [fen]
koi fen [fen]
koi epd [fen]
koi key [fen]
koi moves [--san] [fen]
koi history [fen]
koi pgn [fen]
koi flip [fen]
koi book [fen]                  # or --book <path> book [fen]
koi tb [fen]                    # or --syzygy <dir> tb [fen]
koi see <move> [fen]

# Static NNUE/HCE evaluation and live option summary
koi eval [fen]
koi --eval [fen]
koi options                     # or --options

# Pure-analysis White & Black Elo estimation (Koi or external UCI engine like Stockfish 19)
# One-shot `--engine` and `-c` `AnalysisEngine` commands stay in the baseline `koi` launcher;
# interactive stdin `AnalysisEngine` sessions on x86-64 require `KOI_CPU_VARIANT=generic`.
koi elo --pgn game.pgn [--depth 10 | --movetime 100 | --nodes 50000]
koi elo --engine /path/to/stockfish-19 --pgn game.pgn --depth 12
koi elo --depth 8 moves e2e4 e7e5 g1f3 b8c6

# Pre-boot session defaults & asset overrides (also apply to live UCI, `-c`, `eval`, `bench`, and `options`)
koi --hce eval [fen]
koi --nnue <path> eval [fen]
koi --book <path> --syzygy <dir> options
koi --book <path> -c "position startpos" -c "go depth 6"

# Identity, GUI JSON profile, initial hash/threads, protocol dialect, batch execution, and help
koi version                                    # or -v, --version
koi [--threads <n> --hash <mb>] --engine-json
koi --hash <mb> --threads <n> -c "go depth 6"
koi --protocol <uci|usi|ucci|ucicyclone|xboard>
koi -c "position startpos moves e2e4" -c "go depth 6"   # repeatable --cmd
koi help          # or -h, --help
```

!!! note "Zero-network subcommands, unquoted FENs & batch mode"
    `version`, `help`, `compiler`, `nnue`, `perft`, `d`, `fen`, `epd`, `key`, `moves`, `history`, `pgn`, `flip`, `book`, `tb`, `see`, `--version`, `--help`, and `--engine-json` execute before normal engine boot (`nnue` inspects and verifies either a supplied `.nnue` file or the auto-discovered network; `--book <path>` and `--syzygy <path>` apply to both one-shot `book`/`tb` probes and live UCI, `-c`, or `options` sessions; `--hash` and `--threads` also provide defaults for `bench` and `speedtest` when positional hash/threads arguments are omitted). Both quoted (`koi perft 2 "..."`), unquoted 4- or 6-field FEN arguments, and `[startpos|fen] [moves <uci|san>...]` sequences (for example `koi fen moves e2e4 e7e5 g1f3`, `koi d moves e4 e5 Nf3`, or `koi eval startpos moves e2e4 e7e5`) are supported. Repeatable `-c <cmd>` / `--cmd <cmd>` runs protocol commands in batch mode (auto-appending `wait` + `quit` unless the last command is already `quit`/`bye`) and cannot be combined with one-shot subcommands. Invalid perft depths, `speedtest`/`bench` bounds, corrupt `.nnue` files, illegal `see`, `flip`, or `moves` inputs, missing `--book`/`--syzygy`/`--nnue`/`--cmd`/`--hash`/`--threads` values, malformed FENs, or unknown flags exit cleanly with status `2` and a diagnostic on `stderr`. On Linux and macOS, the root `Makefile` wraps these directly as `make tools`, `make profile-build` (PGO), `make asan` (ASan+UBSan), `make smoke`, `make speedtest`, `make bench`, `make nnue`, `make options`, `make eval`, `make d`, `make epd`, `make history`, `make pgn`, `make engine-json`, `make version`, `make compiler`, `make perft PERFT_DEPTH=5 [FEN=...]`, and `make perft-suite`.

### Example Outputs

=== "`koi bench`"

    ```text
    ===========================
    Total time (ms) : 443
    Nodes searched  : 1891018
    Nodes/second    : 4268663
    ```

=== "`koi eval`"

    ```text
    Evaluator      : NNUE (v9 halfka-hm-v2, 7680->256x2->8)
    Side to move   : +0.20 (+20 cp)
    White relative : +0.20 (+20 cp)
    WDL (stm)      : 35.9% W / 29.5% D / 34.6% L
    Game phase     : 24/24 (pieces: 32)
    Network SHA256 : 6290b13822c3
    Output bucket  : 0 (of 8)
    Quantization   : int16/int8 (QA=255, QB=64, scale=400)
    ```

=== "`KOI_EVALUATOR=hce koi eval` (Kiwipete)"

    ```text
    Evaluator      : HCE (classical tapered)
    Side to move   : +1.49 (+149 cp)
    White relative : +1.49 (+149 cp)
    WDL (stm)      : 42.3% W / 26.3% D / 31.4% L
    Game phase     : 24/24 (pieces: 32)

    Term           |      MG |      EG |   Total
    ---------------+---------+---------+--------
    Material       |   +0.00 |   +0.00 |  +0.00
    PST            |   +1.15 |   +0.30 |  +1.15
    Mobility       |   +0.10 |   +0.14 |  +0.10
    Pawns          |   +0.18 |   +0.24 |  +0.18
    King safety    |   -0.11 |   -0.06 |  -0.11
    Threats        |   +0.32 |   +0.29 |  +0.32
    Pieces         |   -0.25 |   -0.15 |  -0.25
    Space & dev    |   +0.00 |   +0.00 |  +0.00
    Tempo          |   +0.10 |   +0.10 |  +0.10
    ---------------+---------+---------+--------
    Total (White)  |   +1.49 |   +0.86 |  +1.49
    ```

=== "`koi compiler`"

    ```text
    Koi 1.2.0 (<commit>)
    Compiled by    : AppleClang 21.0.0
    C++ standard   : C++26
    Architecture   : arm64
    SIMD / ISA     : NEON
    ```

=== "`koi nnue`"

    ```text
    NNUE file      : koi-v9-hm10-h256-official.nnue
    Format version : v9
    Feature set    : halfka-hm-v2
    Architecture   : 7680 -> 256 x 2 -> 8
    Quantization   : int16/int8 (QA=255, QB=64, scale=400)
    Payload bytes  : 3937312
    Payload SHA256 : 6290b13822c3...
    Status         : valid (checksum verified)
    ```

=== "`koi options`"

    ```text
    Protocol        : uci
    Evaluator       : NNUE
    EvalFile        : koi-v9-hm10-h256-official.nnue (boot)
    Hash            : 512 MB
    Threads         : 1
    MultiPV         : 1
    Ponder          : false
    UCI_AnalyseMode : false
    UCI_ShowWDL     : false
    Contempt        : 0 cp
    Move Overhead   : 30 ms (dynamic: false, observed: 0 ms)
    Slow Mover      : 100 %
    RandomSeed      : 0
    OwnBook         : false (explicit: false, available: false, file: book.bin, depth: 16, random: false, safety: true/2)
    SyzygyPath      : <none> (auto: false, depth: 1, limit: 7, interior: 0, 50-move: true)
    ```

---

## Interactive Session Commands

Inside a live `koi` stdin session, standard UCI commands (`uci`, `isready`, `ucinewgame`, `position`, `setoption`, `go`, `stop`, `ponderhit`, `debug`, `quit`) are paired with interactive inspection commands:

| Command | Arguments | Purpose |
| :--- | :--- | :--- |
| `d` | — | Display ASCII chessboard, FEN, 64-bit Zobrist key, side, check state with checking squares (for example `Check : yes (g7)`), legal move count, and FIDE game state |
| `fen` | — | Print the six-field FEN of the current board |
| `epd` | — | Print standard EPD (`hmvc`/`fmvn`) of the current board |
| `key` | — | Print hexadecimal 64-bit Zobrist position, pawn hash, and Polyglot book keys |
| `moves [san]` | — | List all legal moves sorted lexicographically in UCI coordinate notation (or FIDE SAN with `san` / `--san`) |
| `book` | — | Probe the active Polyglot book for all legal weighted entries and selection percentages |
| `tb` | — | Probe loaded Syzygy tablebases for root WDL classification and optimal moves |
| `eval` | — | Print active evaluator architecture (`NNUE` or `HCE`), score (stm & White), WDL, and phase |
| `nnue` | — | Print active loaded NNUE container metadata and payload SHA-256 checksum (or inactive HCE status) |
| `flip` | — | Toggle side to move when legal (clears en passant; rejects positions in check) |
| `makemove` | `<move...>` | Play one or more legal UCI or FIDE SAN moves transactionally on the current board |
| `undo` | `[plies]` | Step back `N` plies (default `1`) in the current position's move history |
| `history` | — | Print the position origin (`startpos` or FEN), ply count, UCI moves, FIDE SAN movetext (`SAN :`), and full `position ...` command |
| `pgn` | — | Export the current position and move history as FIDE PGN (Seven Tag Roster, `[SetUp]`/`[FEN]` when custom, SAN movetext, and result) |
| `elo` | `[limits] [engine <path>]` | Estimate pure-analysis White and Black Elo (without ratings/game result) using Koi or an external UCI engine via `AnalysisEngine` or inline `engine <path>` (`KOI_CPU_VARIANT=generic` on x86-64 for interactive external delegation because `koi-avx2` and `koi-avx512` exclude subprocess creation imports) |
| `annotate` | `<move\|game> [limits]` | Classify a UCI/SAN move or current game history with win-probability accuracy, centipawn loss, and NAG glyphs |
| `see` | `<move>` | Compute bitboard Static Exchange Evaluation (SEE) gain for a legal UCI or SAN move in centipawns |
| `perft` | `<depth\|suite>` | Run an interruptible perft divide (`1..10`) with elapsed time and NPS from the current position, or run the 6-position CPW verification suite (`suite` / `--suite`) |
| `bench` | `[depth [hash [threads]]]` | Run the 16-position deterministic benchmark inside the active session |
| `speedtest` | `[threads [hash [seconds]]]` | Run a timed multi-position NPS throughput benchmark (`seconds` in `1..60`) |
| `options` | — | Print live active protocol, evaluator, search, book, and Syzygy option values |
| `wait` | — | Block until any finite active search or `perft` finishes (useful in piped transcripts) |
| `compiler` | — | Print engine version, git commit, compiler, C++26 standard, architecture, and ISA |
| `help` | — | Print the interactive command summary |

### Example Interactive Session

```text
position fen 8/8/8/8/8/4k3/4P3/4K3 w - - 0 1
key
Position key : <64-bit hex>
Pawn key     : <64-bit hex>
Polyglot key : <64-bit hex>
tb
Syzygy : draw (+0 cp) | moves: e1d1 e1f1
see e1d1
SEE e1d1 : +0 cp
```

See the [User Guide](USER_GUIDE.md#uci-options-quick-reference) for the complete table of 28 advertised UCI options and the [Engine Specification](ENGINE_SPEC.md#7-uci-surface) for `CompletionGate` and bounded line guarantees.

---

## Multi-Protocol Modes

Koi targets standard 8×8 chess across five wire dialects, selectable via `--protocol <name>`, `KOI_PROTOCOL=<name>`, or `setoption name Protocol value <name>`:

- `uci` (default) — Universal Chess Interface (`uciok`, `bestmove <uci>`).
- `xboard` — XBoard / CECP v2 (`feature ... done=1`, `setboard`, `usermove` supporting coordinate and FIDE SAN moves, `ping`/`pong`, `level`/`st`/`sd`, `analyze`/`exit`, `undo`/`remove`).
- `usi` — USI compatibility dialect on 8×8 boards (`usiok`, `usinewgame`, `byoyomi`, `bestmove resign`).
- `ucci` / `ucicyclone` — UCCI compatibility dialects on 8×8 boards (`ucciok`, `uccinewgame`, `time`/`opptime`/`increment`, `nobestmove`).

---

## Companion Developer Tools

Built from source via CMake presets (not shipped in user-facing release archives; every binary supports `-h` / `--help` and `-v` / `--version`):

| Binary / Script | Role | Usage |
| :--- | :--- | :--- |
| `koi-bench` | 64-position tactical & 128-position positional strength suite | `koi-bench (--nnue NET \| --hce) [--hash MB] [--optional] [--timed] [--limit N] [--depth-sweep a..b] [--fen-file\|--epd PATH] [--report PATH]` (`bm`/`am`/`id`/`hmvc`/`fmvn`, `--flag=value` supported) |
| `koi-perft` | Bulk-counting legal move-generator perft, `--divide`, and CPW `--suite` | `koi-perft [--divide] <depth> [startpos\|fen [moves <move>...]]` · `koi-perft --suite\|suite` |
| `koi-replay` | UCI/SAN game replayer (`legal`, `result`, `termination`, `fen`) & PGN exporter | `koi-replay [--pgn] <startpos\|fen 4-or-6-field-fen> [moves <uci\|san>...]` |
| `koi-eval-features` | Bulk CSV evaluator dumper for FEN and EPD corpora | `koi-eval-features (--nnue NET \| --hce) [--input FILE] [--output FILE] [--limit N]` (`--flag=value` supported) |
| `koi-nnue-fixture` | Synthetic v4/v5/v9 `.nnue` generator for C++ & Python boundary tests | `koi-nnue-fixture --arch v4\|v5\|v9 --output <path>` (`--flag=value` supported) |
| `tools/measurement/nnue_info.py` | Offline NNUE container inspector & SHA-256 payload verifier | `python tools/measurement/nnue_info.py <network.nnue> [--json] [--verify]` |

For full measurement, SPRT matching, and packaging documentation, see [Developer Tools](../tools/README.md).

---

## Environment Variables

| Variable | Effect |
| :--- | :--- |
| `KOI_NNUE_PATH` | Explicit `.nnue` path loaded at boot (overrides auto-discovery) |
| `KOI_NNUE_AUTODETECT` | Set to `0` to disable automatic `koi.nnue` discovery beside the executable |
| `KOI_EVALUATOR` | Set to `hce` (or `classical`) to boot directly with the classical tapered evaluator |
| `KOI_CPU_VARIANT` | Override x86-64 ISA dispatch selector (`generic`, `avx2`, `avx512`) |
| `KOI_PROTOCOL` | Initial wire protocol (`uci`, `usi`, `ucci`, `ucicyclone`, `xboard`) |
