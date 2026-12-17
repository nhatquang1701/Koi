# Koi engine specification

!!! info "Specification Scope"
    This page documents observed behaviour on branch `main` from the v1.2.0 baseline forward, naming the implementation files and constants that define each contract. Koi targets standard 8×8 chess in C++26 (`Threads=1` deterministic, `Threads>1` Lazy SMP), boots with the gated Koi-native NNUE (`koi.nnue` beside the executable, advertised via `EvalFile` default `<autodiscovery>`, exiting `4` with a diagnostic when absent), and provides a clean classical evaluator (`src/koi/classical_evaluator.{hpp,cpp}`) via `--hce`, `EvalMode=hce`, or `KOI_EVALUATOR=hce`.

## 1. Identity and platforms

### 1.1 Identity and version provenance

| Property | Value | Source |
| --- | --- | --- |
| Product name | `Koi` | `src/koi/uci_controller.cpp` (`write_handshake`) |
| Author string | `Koi team` | `src/koi/uci_controller.cpp` |
| Protocol | UCI (default) and XBoard/CECP v2 | `src/koi/uci_controller.cpp` |
| Rules variant | Standard chess only; no Chess960 or other variants | `src/koi/position.cpp` |
| Language | C++26 (`CMAKE_CXX_STANDARD 26`) | `CMakeLists.txt` |
| License | GPL-3.0-or-later | `LICENSE` |
| Current build version pin | `1.2.0` | `project(koi VERSION 1.2.0 ...)`, `CMakeLists.txt:3` |
| Compiled build identity | `KOI_ENGINE_BUILD_VERSION="${PROJECT_VERSION}"` | `CMakeLists.txt` |
| UCI identity/version | `id name Koi <version>` (CMake project pin), `id author`, and `info string build <commit>`; there is no separate `uci` version field | `src/koi/uci_controller.cpp` |

The version rides in `id name`; the CMake project version is also compiled into
the core library and is consumed by `koi-bench` for its JSON
`build` field (`tools/engine/koi_bench_report.cpp`). Release provenance
instead comes from the external package manifest written by
`tools/build/package_release.ps1` (`<package>.package.json` beside the
archive): schema `koi-package-v1`, hard-coded
`version = '1.2.0'`, archive hash, per-file SHA-256 hashes, and a `provenance`
object with `source_commit`, `source_dirty`, `source_ref`, and `created_utc`. A
package archive also gets a local `.sha256` sidecar and `.package.json` manifest for CI/developer verification, while public GitHub Releases publish strictly the platform archives and standalone `koi.nnue` (relying on GitHub's built-in asset SHA-256 digests and SLSA attestations).

The v1.2.0 release is cut at this commit: the version pins, the packaging
script, and the documentation read `1.2.0`, so the compiled build identity is
1.2.0 from here on.

### 1.2 Supported operating systems and CPUs

| Platform | Supported toolchain | Bitness / CPU | Notes |
| --- | --- | --- | --- |
| Windows | MSVC x64 only; `/std:c++latest`; CMake 3.31+; Ninja | x86-64 only; 64-bit required | Non-MSVC Windows compilers fail configuration; MinGW/GCC/Clang are not supported |
| Linux | GCC 14+ or Clang 18+; CMake 3.31+; Ninja | x86-64 only; 64-bit required | Requires pthreads; `pwsh` and Python 3 enable optional process/Python tests |
| macOS | Homebrew LLVM Clang 19+ or AppleClang 18+; CMake 3.31+; Ninja | arm64 (Apple Silicon); 64-bit required | Configure with `-DKOI_BUILD_MODULES=OFF -DKOI_STATIC_RUNTIME=OFF`; CPU-only |

Build constraints are enforced in `CMakeLists.txt:1-87`. A 64-bit toolchain is
mandatory (`CMAKE_SIZEOF_VOID_P EQUAL 8`), the Windows compiler must be MSVC, the
Linux architecture must be `x86_64`, and the macOS compiler must be AppleClang
18+ or Clang 18+.

### 1.3 Build matrix

| Configuration | Default | Effect |
| --- | --- | --- |
| `KOI_BUILD_MODULES` | ON for MSVC, Clang 18+, GCC 14+; OFF for AppleClang | Builds the optional C++26 named-module interface (`src/koi/modules/*.ixx`) and `koi_module_tests`; nothing in the engine imports the modules, so the engine itself never depends on them |
| `KOI_STATIC_RUNTIME` | ON on Linux, OFF on Windows/macOS | Linux links `-static-libstdc++ -static-libgcc` by default; setting it ON on macOS is a fatal error; sanitizer builds should turn it off |
| `KOI_SANITIZE` | OFF | Cross-platform AddressSanitizer build: MSVC `/fsanitize=address` (dynamic CRT, no `/RTC`, no LTO) or Clang/AppleClang/GCC `-fsanitize=address,undefined -fno-omit-frame-pointer` (dynamic runtime, no LTO; also exposed via `windows-asan`, `linux-gcc-asan`, `linux-clang-asan`, and `macos-arm64-asan` in `CMakePresets.json`) |
| `KOI_TSAN` | OFF | Disables Release IPO for the Linux GCC ThreadSanitizer CI leg; sanitizer flags themselves come from the CI command line |
| `KOI_PEXT_ATTACKS` | ON | AVX2/AVX-512 cores use `_pext_u64` slider tables; the baseline core keeps the ray path; OFF builds every x86-64 variant with rays |
| `KOI_PGO` | `OFF` | Release profile-guided optimization (`OFF`, `generate`, `use`) for MSVC (`/GENPROFILE`/`/USEPROFILE`), Clang/AppleClang (`-fprofile-instr-generate`/`-fprofile-instr-use`), and GCC (`-fprofile-generate`/`-fprofile-use`); cannot be combined with `KOI_SANITIZE` or `KOI_TSAN` |
| `KOI_PGO_PROFILE_FILE` | `""` | Merged `.profdata` file required by `KOI_PGO=use` on Clang/AppleClang (or optional profile directory on GCC) |
| `KOI_BUILD_SHADOW_DIFF` | OFF | Builds `koi_shadow_diff_tests`, the native-vs-chess-library differential oracle |
| `KOI_WARNINGS_AS_ERRORS` | OFF | Promotes compiler warnings to errors (`/WX` on MSVC, `-Werror` on GCC/Clang; vendored Fathom keeps warnings suppressed). Enabled across CI jobs except `linux-tsan`. |
| `KOI_TEST_TIMEOUT_SECONDS` | 600 | Default CTest timeout for tests without an explicit budget |
| `KOI_TIMEOUT_SCALE` | `auto` | Multiplier for explicit process-test and default timeouts: 3 for Debug, otherwise 1 |
| `KOI_PYTHON_TEST_TIMEOUT_SECONDS` | 90 | Timeout for tests labelled `python` |

The Release build enables IPO/LTO when the toolchain supports it and the build is
not a sanitizer, MSVC PGO (`KOI_PGO_MANAGES_LTO`), or TSan build (`CMakeLists.txt`). MSVC Release uses
`/O2 /Ob3`, non-MSVC Release uses `-O2 -O3`; MSVC links a 16 MiB stack reserve so
deep tactical recursion fits, and Linux/glibc raises the worker-thread default
stack to 16 MiB in `main.cpp`.

### 1.4 Executables and CPU-variant selection

| Executable | Build | Purpose |
| --- | --- | --- |
| `koi` | Baseline `koi_core_generic` | The single GUI entry point. On x86-64 it starts the fastest sibling it can use and otherwise runs the baseline in place. On macOS arm64 it is the only engine binary. |
| `koi-avx2` | x86-64 AVX2 Release core | Directly runnable; gates itself on AVX2 at startup and exits with code 3 if unsupported |
| `koi-avx512` | x86-64 AVX-512 (F/BW/CD/DQ/VL) Release core | Directly runnable; gates itself on AVX-512 at startup and exits with code 3 if unsupported |
| `koi-bench` | AVX2 on x86-64; baseline on macOS arm64 | 64-position hard tactical suite and 128-position optional positional corpus; JSON profiles and speed reports |
| `koi-perft`, `koi-replay`, `koi-eval-features`, `koi-nnue-fixture` | Same policy as `koi-bench` | Rules/perft, replay, evaluator-feature dump, NNUE fixture generator |

CPU variant selection lives in `src/koi/cpu_variant.cpp` and `src/main.cpp`:

- The selector is compiled only into the baseline `koi` (`KOI_CPU_SELECTOR=1`).
- `KOI_CPU_VARIANT` accepts `generic`, `avx2`, `avx512` case-insensitively; `auto`
  and unknown values mean no override (`parse_cpu_variant`).
- A forced variant is honored only when its sibling executable exists; the target
  still gates itself on the CPU.
- Automatic selection requires the CPU feature **and** fast PEXT
  (`cpu_supports_fast_pext`), because both optimized siblings use `_pext_u64`.
  Pre-Zen 3 AMD CPUs therefore stay on the baseline build even when AVX2 exists.
- On Windows the selector launches the sibling as a child in a kill-on-close job
  object and forwards its exit code; on Linux/macOS it `execv`s the sibling so the
  process image is replaced.
- A direct AVX2/AVX-512 launch checks the CPU before `main` and exits 3 with a
  clear message if unsupported. GCC/Clang variants also install a pre-main guard
  (`cpu_variant_guard.cpp`) so vectorized static initializers cannot execute
  unsupported instructions first.

Other environment variables relevant to operation:

| Variable | Meaning |
| --- | --- |
| `KOI_NNUE_PATH` | Explicit NNUE network path; wins over auto-discovery |
| `KOI_NNUE_AUTODETECT=0` | Disables boot-time NNUE discovery; `EvalFile` still works |
| `KOI_EVALUATOR=hce` | Explicit development/measurement boot override: starts the clean HCE without a network; default NNUE-required boot is unchanged |

## 2. Architecture

### 2.1 Layers and ownership

| Layer | Owner / file | Contract |
| --- | --- | --- |
| Process entry point | `src/main.cpp`, `src/cli_support.{hpp,cpp}` | Resolves the executable directory, boot-time NNUE path (`resolve_boot_nnue_path`), pre-boot CLI parsing (`version`, `help`, `--engine-json`, `--hash`, `--threads`, `-c`/`--cmd`, `speedtest`, `--hce`, `--nnue`, `--book`, `--syzygy`, `--protocol`), zero-network subcommands (`compiler`, `nnue`, `d`, `fen`, `epd`, `key`, `moves [--san]`, `history`, `pgn`, `flip`, `book`, `tb`, `see`, `perft [--suite]`), and starts the UCI controller. A boot without a usable network exits 4 with a diagnostic; selection never silently substitutes. |
| UCI controller | `src/koi/uci_controller.{hpp,cpp}` | Owns the current `GameState`, the worker/search handle, option state, book and Syzygy instances. It is the only layer that writes UCI protocol output. |
| UCI support | `src/koi/detail/uci_support.{hpp,cpp}`, `uci_formatting.cpp`, `uci_san_debug.cpp`, `uci_format_helpers.hpp` | Protocol-literal-free UCI/XBoard parsers, `parse_san_move`, `parse_move_uci_or_san`, `parse_cli_position_with_history`, `parse_cli_position_spec`, `parse_epd_prefix`, `go` limit parser, network overhead estimator, WDL conversion, FEN flip helper, debug-JSON payload builders (`format_{position,hash_resize,go,search_completion,book_completion,search_move,book_move}_debug_json`), locale-independent board/key/moves (`format_legal_moves`, `format_legal_moves_san`)/epd (`format_epd`)/pgn (`format_pgn`)/book/tb/nnue/eval/options/bench/speedtest/see/perft/compiler formatters, interactive help text, `kPerftSuite`, `run_perft_suite`, and benchmark FENs. |
| Public search boundary | `SearchService`, `SearchHandle` in `src/koi/search_service.{hpp,cpp}` | `SearchService` owns the shared evaluator, transposition table, and search lifecycle. `SearchHandle` exposes `stop()`, `wait()`, `running()`, and `request_ponderhit()`. |
| Request session | `detail::SearchSession` in `src/koi/detail/search_session.hpp` | Owns one immutable request snapshot (root, limits, options), identity (generation + root key + root FEN), cancellation flag, worker thread, and the exactly-once completion claim (`CompletionOnce`). |
| Search orchestration | `detail::SearchRunner` in `src/koi/detail/search_runner.cpp` | Backend dispatch, timing setup, root tablebase probe, iterative deepening, aspiration, serial/Lazy SMP/root-parallel drivers, short-search fallbacks, and result publication. |
| Recursive search state | `detail::SearchContext` in `src/koi/detail/search_context.{hpp,cpp}` | Negamax and quiescence, move loop, pruning call sites, per-worker ordering tables, fixed-capacity `SearchStack`, evaluation context, budget, and statistics. |
| Transposition table | `TranspositionTable` in `src/koi/transposition_table.{hpp,cpp}` | Physical storage, striped locks, hazard leases, generations, clearing, resizing, replacement, and mate-score normalization. Search accesses it only through `detail::SearchTableAccess`. |
| Rules authority | `Position` in `src/koi/position.{hpp,cpp}` | Production authority for legality, move generation, position keys, rule state, reversible history, and make/unmake. |
| Compatibility facade | `GameState` in `src/koi/game_state.{hpp,cpp}` | The stable API used by evaluator, search, and UCI. It keeps a private `CompatibilityMirror` (vendored chess-library board plus reversible shadow history) transactionally synchronized for Polyglot, legacy adapters, completion validation, and explicit differential diagnostics. |
| Feature cache | `detail::FeatureState` in `src/koi/detail/feature_state.{hpp,cpp}` | Caches `PositionFeatures` derived from native `Position`; invalidated by make/unmake and keyed by native history depth. |
| Evaluator execution | `detail::EvaluationContext` in `src/koi/detail/evaluation_context.{hpp,cpp}` | Selects a per-worker `EvaluatorWorker` (used by NNUE) or the evaluator-plus-mutex fallback. |
| NNUE | `src/koi/nnue.{hpp,cpp}` | `NnueEvaluator`, `NnueWorker` state, and Finny incremental accumulator caches. |
| NNUE kernels | `src/koi/detail/nnue_kernels.hpp`, `detail/nnue_kernels_*.hpp` | Facade and stateless AVX-512, AVX2, ARM NEON, and scalar NNUE inference and delta kernels. |
| NNUE I/O & manifest | `src/koi/detail/nnue_io.cpp`, `src/koi/detail/nnue_manifest.hpp` | Versioned container loader/serializer, SHA-256 verification, manifest validation, boot discovery, and evaluator selection. |
| Time | `TimeManager` in `src/koi/time_manager.{hpp,cpp}` | Deadline, node limit, budgets, pacing, and ponderhit reconfiguration. |
| Optional assets | `OpeningBook`, `SyzygyTablebase` | Polyglot and Syzygy; both optional and inert without files. |
| Modules | `src/koi/modules/*.ixx` | Aggregate `koi` module with `types`, `position`, `eval`, `tablebase`, `search`, and `runtime` partitions exporting stable value contracts. Implementation headers are private and establish no ABI. |

### 2.2 Lifecycle contracts

1. `UciController` validates `position`/`go`, bumps its protocol generation, and
   snapshots the root into a `GameState`.
2. `SearchService::start` normalizes `SearchOptions` (threads, MultiPV,
   overhead, slow mover, contempt, Syzygy interior depth) and creates a `SearchSession`. The session publishes
   the request identity and launches `SearchRunner::run` on its worker.
3. The runner detaches the compatibility mirror from its private root copy
   (`GameState::detach_mirror`), because search never reads the shadow board.
   Native `Position` remains authoritative.
4. The runner probes the root TT entry for timing context, generates legal root
   moves with metadata, applies `searchmoves`, advances the TT generation, and
   constructs the `TimeManager`.
5. Completed iterations publish through `SearchEventSink`. The UCI controller
   filters every PV to its legal prefix, records ponder hints, and validates the
   final candidate through `CompletionGate` (identity, native legality, shadow
   legality, searchmoves, PV, ponder legality).
6. Exactly one `bestmove` is emitted per `go`. A stale completion is dropped, a
   duplicate claim is ignored, an illegal candidate falls back to a legal root
   move, and a root with no common legal move answers `bestmove 0000` instead of
   terminating the engine.
7. `stop`, `quit`, EOF, a replacing `position`, a resource `setoption`, and
   `ucinewgame` cancel and join the worker. A running search keeps the evaluator
   snapshot it started with; `EvalFile` swaps the evaluator only for later
   searches.
8. `ponderhit` is consumed at the top of the next iteration; `TimeManager` is
   reconfigured in place and the elapsed clock restarts so the converted budget
   is fully available. If pondering has already completed at least the converted
   search's `depth` cap (when not `infinite`), `request_ponderhit` aborts any
   surplus deeper ply immediately instead of waiting for that iteration to
   finish. If ponder mode is active but a node-limited ponder
   search already finished, the controller starts a fresh bounded search so
   the move is still answered; idle `ponderhit` (not pondering) is ignored.

Three unrelated "generation" concepts are deliberately distinct
(`src/koi/search_types.hpp`): the controller's protocol staleness
counter, `SearchRequestIdentity` request identity (carries that counter plus root
key and FEN), and the transposition table's replacement epoch advanced once per
search by `new_generation()`.

## 3. Rules and move generation

### 3.1 Position representation

`Position` is a pimpl wrapper around a native state (`src/koi/position.cpp`). The
state contains:

- a 64-square mailbox (`Piece` = type + color), with no piece on empty squares;
- incrementally maintained piece bitboards (2 colors × 6 piece types) and
  combined occupancy;
- a 64-bit side-to-move flag, castling rights as a 4-bit mask
  (`K/Q/k/q` = `0x1/0x2/0x4/0x8`), and an en-passant target square
  (`Square::kInvalid` = none);
- a halfmove clock (native `std::uint16_t`, clamped at 255) and a fullmove
  number (clamped at 32768);
- a Zobrist key and a reversible history of `UndoRecord` entries carrying the
  prior key, move, captured piece, castling state, en-passant square, clocks, and
  flags.

Moves are packed into 32 bits: 6 bits origin, 6 bits destination, 3 bits
promotion (`Move` in `src/koi/move.hpp`). `Move::no_move()` is `0xFFFFFFFF`.
Promotion is one of knight, bishop, rook, queen; pawn, king, and "none" are not
legal promotion targets.

`MoveMetadata` (`src/koi/game_state.hpp`) adds moving/captured piece, `MoveKind`,
a gives-check flag, optional SEE score, ordering score, the position key the
record was generated for, and an internal validation token. `MoveMetadataList` is
a fixed 256-entry, intentionally uninitialized container for the search hot path.

### 3.2 Legal move generation

- `Position::legal_moves()` returns a deterministic, coordinate-tied legal move
  vector. `legal_moves_into(span)` is the allocation-free form and returns the
  total count; `legal_tactical_moves_into` emits captures, en-passant, and
  promotions in the same relative order.
- Generation is pseudo-legal followed by a legality filter that accounts for
  checkers, absolute pins, king moves, and en-passant discovered checks. Castling
  additionally requires the king and rook rights, empty transit squares, and that
  the king does not start in, pass through, or land on an attacked square.
- En-passant captures are generated only when the target square is set and the
  capture is actually legal; the key includes the en-passant file only when such
  a legal capture exists.
- Promotions generate all four piece choices. `is_legal`, `is_capture`, and
  `move_facts` resolve board facts without generating a list. `has_legal_move()`
  early-exits.
- The fixed-capacity move buffers hold 256 entries. That is a power-of-two safety
  margin, not a chess bound: the largest known number of legal moves in a
  reachable position is 218. The search stack, move lists, and
  ordering arrays are all sized to `kMaximumLegalMoves = 256`.

### 3.3 Check detection and make/unmake

- `in_check()` and `in_check(Color)` use attack tables built from the position's
  own mailbox/bitboards (`src/koi/detail/attack_tables.*`).
- `make_move` validates and applies a move transactionally; `make_generated_move`
  and `make_search_move` are faster paths for metadata produced by this position's
  generator and still verify native legality. A failed application rolls back.
- `make_null_move` flips the side and clears en-passant; null moves are
  search-only and never legal game history. Unmake restores the exact prior state from
  the `UndoRecord`, including repetition fingerprints and cached feature state.
- The compatibility mirror is updated on every public make/unmake. Search
  detaches it and performs mirror checks at search boundaries instead of every
  node (`GameState::detach_mirror`, `native_shadow_consistent`).

### 3.4 Draw and terminal-status model

`DrawStatus` (`src/koi/game_state.hpp`) separates optional claims from
automatic results:

| Status | Condition | Search/terminal treatment |
| --- | --- | --- |
| `none` | No draw rule applies | Normal play |
| `claimable_threefold` | Same position occurred at least 3 times in the reversible history, and the position is not checkmate | The side to move may claim; the engine still returns a legal move. At root (`ply == 0`) search treats a claim as an available option; at interior nodes (`ply > 0`) reaching a claimable draw returns `draw_value` once checkmate is excluded. |
| `claimable_fifty_move` | Halfmove clock ≥ 100, not checkmate, and not under a suppressed null-move history | Claimable, same as above |
| `automatic_fivefold` | Same position occurred at least 5 times, not checkmate | Automatic terminal draw |
| `automatic_seventy_five_move` | Halfmove clock ≥ 150, not checkmate | Automatic terminal draw |
| `dead_position` | Provably mate-free insufficient material (K vs K, KN vs K, KB vs K, or same-colored bishops only) | Automatic terminal draw |

Details (`src/koi/position.cpp`):

- `repetition_count()` returns 1 immediately when the nullable history is
  suppressed, when the halfmove clock is below 4, or when no earlier key
  matches. Otherwise it scans backward at most `halfmove` plies (unbounded when
  the clock is clamped at ≥ 255), stopping at a null-move record, and counts
  matching keys. A null-move branch therefore cannot create a repetition claim.
- The fifty-move rule is implemented as **claimable** at 100 halfmoves and
  **automatic** at 150 halfmoves. The 75-move rule takes precedence in
  `draw_status` before fivefold; fivefold before fifty-move claim; fifty-move
  claim before threefold claim.
- `is_dead_position()` is deliberately narrow and matches FIDE 5.2.2
  insufficient material: no pawns/rooks/queens and at most one minor piece in
  total, or only bishops all standing on the same square color. Positions with
  legal helpmates (such as KNN vs K or locked pawn chains with mobile bishops)
  remain live so checkmate detection and search are never bypassed.
- Claimable draws are never promoted to terminal by `is_terminal()`; automatic
  draws and dead positions are. At the root (`ply == 0`), `SearchContext` seeds
  the node score with `draw_value` and may improve on it with a legal move; at
  interior nodes (`ply > 0`), reaching a claimable draw returns `draw_value`
  immediately once checkmate is ruled out (`claimable_draw` in
  `src/koi/detail/search_context.cpp`), preventing search from walking into or
  missing opponent-claimed threefold and fifty-move draws.
- Checkmate is evaluated with legal generation and takes precedence over draw
  clocks.

### 3.5 Position keys

`Position::position_key()` is a Zobrist key over exactly:

- every piece on its square;
- side to move;
- the 4-bit castling-rights mask;
- the en-passant file, and only when a legal en-passant capture currently exists.

It **does not** include the halfmove clock, fullmove number, repetition history,
or future repetition potential. `repetition_history_fingerprint()` is a separate
search-only key over reversible ancestor keys. `detail::search_transposition_key()`
mixes a halfmove-clock bucket (`halfmove_clock >= 80 ? halfmove_clock : 0`,
maximizing transposition reuse far from the 50-move boundary while isolating
exact near-draw clocks) and a separate salt for `repetition_history_suppressed`.
`pawn_key()` covers only the two pawn bitboards, and `polyglot_key()` is the
Polyglot book key computed directly from native bitboards, castling rights, and
legal en-passant state. `SearchContext::evaluate` keys
its 16K direct-mapped static-evaluation cache by `position_key()` XORed with a
side-to-move salt (`kSideToMoveCacheSalt`; `fullmove_number` is not mixed).

## 4. Evaluation

### 4.1 Evaluator selection and snapshot rules

- **NNUE is the default and production evaluator.** The original hand-crafted
  evaluator (HCE) was removed on 2026-10-28; the clean rewrite in
  `src/koi/classical_evaluator.*` is optional and selected only through
  `EvalMode` or the `KOI_EVALUATOR=hce` development/measurement boot override.
  `make_evaluator()` returns no evaluator when the network is missing or
  rejected, and a default `main.cpp` boot exits 4 with a clear diagnostic
  instead of searching without an evaluation. At boot it resolves
  `KOI_NNUE_PATH`, otherwise calls `discover_nnue_network` on the executable
  directory and then the working directory.
- `UCI EvalFile` with a non-empty value stops and joins the active search, loads
  the file relative to the executable directory, and installs it for subsequent
  searches. An empty `EvalFile` is a no-op that keeps the boot-time evaluator.
  A rejected file emits `info string EvalFile rejected: ...` and leaves the
  current evaluator usable. Non-regular paths (FIFOs/named pipes, directories,
  devices) are rejected by type before opening, so a blocking special file
  cannot stall the UCI loop.
- A running search never changes evaluator mid-search. `SearchService::start`
  captures the current evaluator; `set_evaluator` affects only later searches.

### 4.2 Hand-crafted evaluator (clean rewrite)

`src/koi/classical_evaluator.*` is a stateless, thread-safe `Evaluator`
(`supports_concurrent_evaluation() == true`) with a tapered midgame/endgame
score in centipawns. Current terms: material and piece-square tables, mobility,
pawn structure (doubled, isolated, connected, candidate, passed), king safety
(king-zone attackers, shelter, open files), threats/hanging pieces, bishop pair,
knight outposts, rook files/seventh rank, space/development, tempo, and drawish
material/opposite-bishop detection. Scores are clamped outside the mate range.

It is selected for later searches with `EvalMode=hce` (stops/suppresses an
active search first) or at boot with `KOI_EVALUATOR=hce`, which needs no network.
`EvalMode=nnue` restores the current `EvalFile` or boot network and reports a
diagnostic when neither is available. `koi-bench --hce` runs the tactical suite
with this evaluator; the unit suite lives in `classical_evaluator_tests`.

### 4.3 NNUE containers and features

The loader accepts Koi NNUE containers with magic `KOI-NNUE`, quantization
`int16/int8`, a SHA-256 payload digest, and a 256 MiB maximum file size
(`src/koi/detail/nnue_io.cpp`). Supported versions are 2, 3, 4, 5, 6, 8, 9, 10, 11, and 12; version 1 is
not accepted by `validate_manifest` (v2 uses the `"piece-square-v1"` feature
set name and is the earliest container version defined in `src/koi/nnue.hpp`).
**There is no version 7 container:** no v7 constant or parser branch
exists, and the `koi-v7-*` names under `artifacts/training/` are trainer
experiment labels whose exports are v4 containers. Version 8 accepts either
the 36864-input v6 threat layout or the 9216-input v4 HalfKA-only layout,
selected by the input width in the header. Version 9 uses the 10-bucket
horizontally-mirrored `halfka-hm-v2` feature set (`7680` inputs) with
dual-perspective SCReLU quantization (`qa`, `qb`, `eval_scale` packed in header
bytes 28..31) and 8 piece-count output buckets. Version 10 extends v9 with a
bucketed quantized residual `L1` head (`L1` units in `8..128`, divisible by 4)
on top of the linear SCReLU skip connection. Version 11 extends v10 with a
second bucketed dual-activation residual layer `L2` (`L1 -> [SCReLU, CReLU] 2*L1 -> L2 SCReLU -> 1`,
packing `(L2 << 16) | L1` into `layer_sizes[3]`, both in `8..128` divisible by 4).
Version 12 keeps v11's `halfka-hm-v2` feature set and bucketed dual-L2 residual
head, but replaces per-neuron SCReLU (`2 * hidden` head inputs) with pairwise
clipped-ReLU multiplication (`a_i * a_{i + hidden/2}` per perspective, `hidden`
head inputs). Version 13 extends v11 with direct bucketed Piece-Square Table
(PSQT) output weights (`7680 × 8` `int16` weights at scale 16 = 1/16 cp),
accumulated incrementally in `int32` per perspective and combined
antisymmetrically as `(own_psqt[bucket] - opp_psqt[bucket]) / 32`.

| Version | Feature set | Inputs | Head | Notes |
| --- | --- | --- | --- | --- |
| 2 | `piece-square-king-pawn-v2` | 960 | 256 hidden → 32 bottleneck → 1 | Original perspective network; sparse input path |
| 3 | `piece-square-king-pawn-v2` | 960 | Same tensor layout as v2 | Adds explicit fixed-point right shifts (hidden, bottleneck, output) |
| 4 | `halfka-king-bucket-v1` (or `+pair-mul-dual`) | 9216 | even hidden 32..8192 → CReLU pair products → 8 piece-count buckets | 12 king buckets × 12 piece planes × 64 squares; reserved layer word must be 0 |
| 5 | `halfka-king-bucket-v1+threat-pairs-v1` | 36864 | Two-layer integer head: 8..128 L1 units → 8 buckets | Adds threat-pairs group and cross-perspective pair products |
| 6 | Same as v5 | 36864 | Adds an antisymmetric L1 difference channel | Extra `l1_units × hidden_units` int8 matrix; split diff shift |
| 8 | `halfka-king-bucket-v1` (9216) or `+threat-pairs-v1` (36864) | 9216 or 36864 | Same as v4 (9216) or v6 (36864) | Input width selects HalfKA-only or threat-pairs layout |
| 9 | `halfka-hm-v2` | 7680 | even hidden 32..8192 → SCReLU `clamp(x,0,QA)^2` (`2 * hidden`) → 8 buckets | 10 symmetric horizontally-mirrored king buckets; `qa`/`qb`/`eval_scale` in header bytes 28..31 |
| 10 | `halfka-hm-v2` | 7680 | v9 SCReLU skip + bucketed residual `L1` (`8..128`, multiple of 4) SCReLU → 8 buckets | Same 10 mirrored king buckets and header scale fields as v9; adds per-bucket `l1_weights` (int8), `l1_bias` (int32), and `res_out_weights` (int16) |
| 11 | `halfka-hm-v2` | 7680 | v10 skip + `L1` + bucketed dual `[SCReLU, CReLU]` residual `L2` (`8..128`, multiple of 4) → 8 buckets | Packs `(L2 << 16) | L1` in `layer_sizes[3]`; adds per-bucket `l2_weights` (int8), `l2_bias` (int32), and `res2_out_weights` (int16) |
| 12 | `halfka-hm-v2` | 7680 | Pairwise FT (`hidden -> hidden/2 × 2` head inputs) skip + `L1` + dual-activation `L2` → 8 buckets | Same packed `(L2 << 16) | L1` header and dual-L2 residual layout as v11, with pairwise `clamp(x_i,0,QA) * clamp(x_{i+H/2},0,QA)` head inputs |
| 13 | `halfka-hm-v2` | 7680 | v11 dual-L2 residual + direct `7680 × 8` `int16` PSQT output buckets | Appends feature-major `7680 × 8` `int16` PSQT weights (`Q = 16`, 1/16 cp) after `res2_out_weights`; adds `(own_psqt[b] - opp_psqt[b]) / 32` cp to the v11 score |
| 14 | `halfka-hm32-v1` | 24576 | Same SCReLU skip + `L1` + dual-activation `L2` residual head as v11 | 32 horizontally-mirrored own-king buckets (one per mirrored king square, 64 Finny slots per perspective); same packed `(L2 << 16) | L1` header and dual-L2 head as v11 |

Feature geometry (`src/koi/evaluation_features.hpp`):

- `halfka-king-bucket-v1`: 12 own-king buckets × 12 piece planes × 64 squares =
  **9216** inputs. Plane order is own pawn..king followed by opponent pawn..king,
  relative to the perspective.
- `halfka-hm-v2`: 10 horizontally-mirrored own-king buckets × 12 piece planes × 64
  squares = **7680** inputs. Piece squares mirror vertically by perspective and
  horizontally whenever `(ksq_v & 7) >= 4`; Finny caches use 20 `(bucket, mirror)`
  slots per perspective.
- `halfka-hm32-v1`: 32 horizontally-mirrored own-king buckets (one bucket per
  mirrored king square `rank * 4 + file_0_3`) × 12 piece planes × 64 squares =
  **24576** inputs. Uses the same vertical/horizontal mirroring rule with 64
  `(bucket, mirror)` Finny slots per perspective.
- `threat-pairs-v1`: 2304 inputs per king bucket × 12 buckets = **27648**.
  Each attack relation yields one input; non-sliders index victim type and
  square, sliders also index attacker type and square.
- Combined v5 input: 9216 + 27648 = **36864**.
- Sparse feature capacities: 64 (v4/v9–v14), 128 (threat group), 160 (combined v5).

Inference:

- First layer is an int16 weight matrix over sparse binary inputs, accumulated
  into int32 sums (or `int16` incremental accumulator sums in v4/v9–v14 when safe
  range holds). Clipped ReLU clamps to `[0, 127]` (v2–v8); v9/v10/v11/v13/v14 apply SCReLU
  with `clamp(acc, 0, qa)^2` across both perspectives (`2 * hidden` inputs), and v12
  applies pairwise `clamp(acc[i], 0, qa) * clamp(acc[i + hidden/2], 0, qa)` (`hidden`
  head inputs total across both perspectives, quantized as `x_q[k] = prod >> 9`).
- v4 forms pair products from the two halves of the hidden activation and a
  linear head selected by piece-count bucket.
  `output_bucket_for_pieces()` is `min(7, (32 - min(32, pieces)) / 4)`.
- v9 evaluates `((bottleneck_bias[bucket] + sum_i (a_i * w_i) * a_i) * eval_scale) / (qa * qa * qb)`
  using truncating signed `int64` division toward zero and clamping to centipawns.
- v10 adds a bucketed residual branch `res_dot` to v9's linear `skip_dot` before
  the same final scaling: each perspective SCReLU value is quantized as
  `x_q[k] = (a_k * a_k) >> 9` in `[0, 127]`, projected through per-bucket `int8`
  `l1_weights` + `int32` `l1_bias`, rescaled and clamped to
  `c = min((l1_acc * 512) / (qa * qb), qa)` when positive, and accumulated as
  `sum_u c_u^2 * res_out_weights[bucket, u]`.
- v11 feeds v10's dual L1 activations `l2_in = [(c_u * c_u) >> 9, (c_u * qa) >> 9]`
  (both in `[0, 127]` at scale `qa^2 / 512`) through per-bucket `int8` `l2_weights`
  + `int32` `l2_bias`, rescales `c2 = min((l2_acc * 512) / (qa * qb), qa)` when
  positive, and adds `sum_v c2_v^2 * res2_out_weights[bucket, v]` to `res_dot`.
- v5/v6 pair the two perspectives cross-wise (`own[i] * opp[i]`); v6 adds an
  own-minus-opp diff channel. The L1 stage is followed by an 8-bucket int8 head.
- Explicit shifts are stored for v3+ (up to v8) and capped at 20
  (`kKoiNnueMaximumShift`). v5 adds `l1_shift`; v6 adds `l1_diff_shift`, where
  zero selects the legacy combined head.
- The loader validates magic, version, feature string, layer dimensions,
  hidden-unit parity and range, L1 range, quantization, payload size, and SHA-256
  before the network is usable. A failed load returns a typed `NnueError`: at
  boot that is fatal (exit 4), and a runtime `EvalFile` swap keeps the previous
  evaluator.

Incremental accumulator (`NnueWorker`):

- One worker per search context, so immutable weights are shared and mutable
  accumulators stay thread-local.
- v4+ networks keep two perspective accumulators in 132 slots (root plus deepest
  line). Every cached slot is keyed by position key; a skipped or failed
  notification causes a refresh, never a wrong score. v9–v13 use a 20-slot
  `(bucket, mirror)` Finny table and v14 (`halfka-hm32-v1`) uses a 64-slot
  `(bucket, mirror)` Finny table so horizontal mirror flips (`e1` ↔ `d1`) and
  king moves refresh incrementally from the mirrored bucket cache (and v13 maintains a
  parallel 8-lane `int32` PSQT accumulator and Finny cache per perspective).
- v5+ additionally stores each perspective's sorted threat list and applies a
  sorted-list difference on make/unmake.
- The worker reports `incremental_make_count` and `incremental_fallback_count`
  for diagnostics.

SIMD paths (`src/koi/nnue.cpp`):

| Path | Availability | Scope |
| --- | --- | --- |
| AVX2 | x86-64 builds compiled with AVX2 **and** runtime `cpu_supports_avx2()` | Sparse/dense accumulator, v4 pair products and bucket dot product, v5 cross pair products and L1 stage, v9 SCReLU clamp and bucket dot product, v10–v14 transposed 4-byte-chunk L1, dual-L2 residual, and v13 PSQT delta inference |
| NEON | arm64 builds with `__ARM_NEON` | v4 and v9–v14 fused `int16` accumulator and PSQT deltas, clamp/pack, and hidden-layer SCReLU/pairwise/CReLU + `SDOT` L1/L2 inference; scalar fallback for older formats |
| Scalar | Always compiled | Reference path and fallback; every vector path must agree exactly |

The AVX2 code is only compiled on x86-64; arm64 builds use NEON kernels for v4 and
v9–v14 incremental accumulator deltas, CReLU/SCReLU/pairwise clamp/pack, and hidden-layer
inference, falling back to the scalar path for older formats. An AVX2 result that would overflow is rejected and
recomputed scalar in the bucket-dot path so the vector path stays bit-identical.

The experimental GPU NNUE path was completely removed on 2026-11-02: no `GpuNnue`
option, `KOI_GPU_*` environment variable, PTX build step, probe executable, unit
test, or source directory remains. The engine is CPU-only; `Threads > 1` uses the
multi-threaded CPU NNUE path.

### 4.4 Automatic discovery and `EvalFile`

`discover_nnue_network(directory)` (`src/koi/detail/nnue_io.cpp`) uses this order:

1. `<dir>/koi.nnue`
2. `<dir>/nnue/koi.nnue` (packaged layout)
3. the single `*.nnue` file in `<dir>` (ambiguous matches are rejected)
4. the single `*.nnue` file in `<dir>/nnue`

`KOI_NNUE_AUTODETECT=0` disables the scan. `KOI_NNUE_PATH` bypasses it entirely.
`EvalFile` is the runtime override; an empty value keeps the boot evaluator.
When boot-time autodiscovery discovered **and loaded** a network, the UCI
handshake advertises `option name EvalFile type string default <autodiscovery>`
(informational only); no other boot path and a rejected discovery keep the empty
default. A GUI echoing `EvalFile=<autodiscovery>` back is a no-op that keeps the
boot evaluator.
Missing, malformed, oversized, or rejected **runtime `EvalFile`** files leave
the current evaluator usable and produce one explanatory stderr line or UCI
`info string`. A missing/rejected network at **boot** exits 4.

## 5. Search

### 5.1 Driver and iterative deepening

`SearchRunner::run` (`src/koi/detail/search_runner.cpp`) selects one of
three drivers after root setup:

- **Serial driver**: `Threads=1` and `MultiPV=1`, forced-draw roots, roots with
  fewer than 2 legal moves, node-limited single-PV searches, and short tactical
  searches. Exclusive TT access is enabled for the session.
- **Lazy SMP**: `Threads>1`, `MultiPV=1`, no node limit, not a short tactical
  budget, not a forced draw, and at least 2 legal root moves. The main thread is
  the only publisher; helpers search the same root against the shared TT.
- **Root-parallel pool**: `MultiPV > 1` (including node-limited MultiPV) and the
  ultra-short non-checking parallel case. Root moves are scheduled as jobs across
  up to `min(Threads, legal moves)` workers, with exact shared-node accounting via
  `SearchBudget`. Forced-draw roots, single-PV node-limited searches, roots with
  fewer than 2 legal moves, and short tactical searches stay on the serial driver.

The serial loop:

1. Starts at depth 1 and increments to `min(64, limits.depth)`; infinite and
   ponder searches are unbounded. A ponder search with a depth limit ignores
   that limit for the ponder phase and deepens until stop/ponderhit.
2. From depth `kAspirationMinimumDepth = 4` onward, seeds a dynamic aspiration
   window around the previous completed non-fallback search score:
   `delta = kAspirationBaseDelta (15) + min(64, mean_squared_score / 2500)`.
   On a fail-low (`score <= alpha`), it shrinks `beta = (alpha + beta) / 2`
   and widens `alpha` downward; on a fail-high (`score >= beta`), it widens
   `beta` upward (and reduces search depth by `min(2, failed_high_count)` on
   non-fixed-depth searches) while growing `delta += delta / 3 + 4`, falling
   back to `[-inf, +inf]` after 5 retries or `delta >= 500`.
3. Calls `SearchContext::negamax` with the root move list, full check-extension
   budget, no excluded move, and the root-authority output flag.
4. Publishes only a complete root result: every root move has a recorded score
   and the PV starts with one of those moves. Otherwise the previous completed
   iteration is retained and the attempt only paces the next one.
5. Stops when the hard deadline fires, when the depth cap is reached, or when the
   `TimeManager` says the next iteration cannot fit (the estimate is twice the
   previous iteration's elapsed time).

PVS: the first root move is searched with the full window; later moves use a
null-window scout and a full re-search on a fail-high. The recursive move loop
tracks `pvs_searches` and `pvs_researches`; root counters are separate
(`root_pvs_*`). A failing reduced child is re-searched at full depth before it
can challenge alpha.

### 5.2 Transposition table

| Property | Value / behaviour |
| --- | --- |
| Entry | Public `TranspositionEntry` value struct is 24 bytes (`static_assert`); physical lockless `AtomicSlot` packs into 16 bytes (`static_assert`): 47-bit mixed key verification tag (with a 4-bit fast-reject slice in word 1), 21-bit signed score, 16-bit move, int16 eval (`-32768` = none), int8 depth, uint8 generation, uint8 clear epoch, 2-bit bound, occupied bit, PV bit |
| Cluster | 4 entries, 64-byte cache-line aligned (64 bytes per cluster; 65,536 entries per MiB) |
| Locks | Lockless XOR-verified 16-byte `AtomicSlot` entries (`word0 = (score21 \| tag43) ^ (word1 ^ rotl(word1, 21))`, rejecting 15/16 occupied misses from word 1 before reading word 0); a hazard-pointer lease protects storage across non-blocking `try_set_size_mb` resizes with deferred reclamation; a session-scoped pin skips per-probe leases for the serial driver |
| Probe | Returns the entry normalized to the current ply for mate scores |
| Store | Prefers empty slots, then replacement priority based on generation age, depth, bound, and deterministic key tie-break; does not overwrite a deeper entry or an equal-depth exact entry with a non-exact one |
| Generations | `new_generation()` advances the 8-bit generation once per search (`1..255`); both `Clear Hash` and generation wraparound bump an 8-bit logical `clear_epoch` in O(1) without sweeping memory (sweeping slots only when `clear_epoch` wraps around from 255 to 0) |
| Mate normalization | Scores within `kMateThreshold = 99'000` of ±`kMateScore = 100'000` are adjusted by ply on store/probe |
| Hash size | 1..4096 MB, default 512; physical/commit memory caps can reduce the request and emit a diagnostic; the UCI engine starts with a 1 MB bootstrap table and materializes the configured size at `isready` |
| Hashfull | Approximate occupancy in permill (0..1000), sampled over a bounded slot set |

### 5.3 Method inventory and parameters

The table below is the live search policy. Constants live in
`src/koi/detail/search_constants.hpp` and `src/koi/detail/search_policy.hpp`
unless another file is named.

| Method | Behaviour and parameters |
| --- | --- |
| Iterative deepening | Depth 1..64; aspiration as above; serial/LazySMP and MultiPV `RootWorkerPool` both pass `milliseconds{1}` to the adaptive branching-factor fit check |
| PVS | Full-window first move, null-window scouts for the rest, full re-search on fail-high |
| Null-move pruning | Eligible at non-PV cut nodes (ply > 0, `ply >= null_verification_min_ply`) when depth ≥ 4, not checked, `beta` finite, `beta - alpha <= 1`, not repetition-sensitive, both sides have non-pawn material, `halfmove_clock < 90` (`kNullMoveRuleSafetyHalfmoves`), and static eval ≥ `beta` (active across all phases including low-phase `phase < 8` and sparse ≤ 8-piece endgames); `R = min(depth - 1, 3 + depth/3 + min((eval - beta)/200, 3))` (retaining ≥ 1 regular reply ply) |
| Null-move verification | When `depth >= 16` (and `R >= 3`) OR in low-phase (`phase < 8`) / sparse (`piece_count <= 8`) endgames (provided `null_verification_min_ply == 0`), a no-null confirmation search (TT enabled, blocking nested null moves until `ply + 3*null_depth/4`) must reproduce the fail-high; otherwise the reduced null probe's cutoff applies directly (`SearchPolicy::dynamic_null_move`, `SearchContext::negamax`) |
| Reverse futility | Evaluated ahead of null-move pruning: depth 1..18, non-PV, not checked, static eval ≥ beta (including quiet TT-move nodes); margin `70 + 55*depth - 32*improving - 24*opponent_worsening` (with `static_eval >= beta` folded into `improving` for the margin) |
| Razoring | Depth 1 only, static eval + `120 * depth^2 <= alpha`; a qsearch upper bound is used and may return a selective score |
| ProbCut | Depth ≥ 3, non-PV cut node, static eval ≥ `beta - 160 - 16*depth`; margin `241 - 64*improving`; reduced depth `max(0, depth - (improving ? 5 : 3))`; qsearch then reduced regular confirmation without `!selective_bound` discard; TT ProbCut additionally needs depth ≥ 4, a lower TT bound at `depth - 4`, and score ≥ `beta + 428` |
| Internal iterative reduction (IIR) | Non-PV, not checked, not claimable-draw/excluded/repetition-sensitive, ply > 0: depth is reduced by 1 either when no TT move is present at depth ≥ 4 (depth ≥ 6 on TT-PV nodes, pawn endgames, or sparse ≤ 8-piece positions), or on non-TT-PV, non-pawn-endgame, > 8-piece cut nodes at depth ≥ 4 when the TT entry depth is ≤ depth - 4 |
| True internal iterative deepening (IID) | PV, depth ≥ 6, no usable TT ordering move (missing, upper-bound, or `tt_depth * 2 < depth`): a `max(1, depth - 4)` null-window probe seeds the table; score is discarded |
| Singular extensions | Depth ≥ 8, not a claimable draw, not an excluded-move search, not checked, not a pawn endgame, ply > 0, not repetition-sensitive, TT move with a lower/exact bound at depth ≥ `depth - 3`, score below mate threshold. Margin `(192 + 64*(tt_pv && !pv_node)) * depth / 64`; probe depth `max(1, (depth-1)/2)`. Extends +1 ply when excluded score < singular beta with remaining extension budget, or +2 plies on non-PV nodes when excluded score < `singular_beta - 20` with ≥ 2 budget remaining and `depth < kMaximumSearchDepth - 4`. Maximum 4 singular extensions per path |
| Multicut | At the singular probe, non-PV depth ≥ 8, excluded score ≥ beta and below mate threshold (no `!excluded_selective_bound` gate): return as a selective bound |
| Negative singular extension | On non-PV nodes where the singular probe neither proves singularity nor triggers multicut and `tt_entry->score >= beta || cut_node`, reduce the TT move by `-1` ply and mark the child selective |
| Check extension | Checked node, depth < 64, not a short timed root, extension budget remaining: +1 ply, maximum 2 per path |
| Quiet-forcing extension | A quiet non-checking move with a direct forcing target gets +1 ply (`quiet_move_is_forcing`); root forcing extensions are limited to depth-1/short-fallback diagnostics |
| LMR | Candidate: move number ≥ 2, depth ≥ 3, not root pawn move, not checked, not giving check, no promotion, not TT, not killer. Base reduction from compile-time `kLmrBaseTable[clamp(d,1,63)][clamp(m,1,63)] = clamp(floor(0.50 + ln(d)*ln(m)/2.35), 0, 16)` for quiets (`max(0, base - 1)` for captures), plus cut node, minus TT-PV, plus non-improving, minus PV, plus no TT move, plus next-cutoff-count >1/>2 (or plus prior fail-high when ≤ 1), plus history/continuation < -512, minus continuation > 512, plus capture history < -512, minus capture with capture history > 512. Clamped to `[0, full child depth]`; high history ≥ 4,096 (`kHighHistoryLmrExclusionThreshold`) is excluded; root (`ply == 0`) quiets with king-zone pressure or quiet-forcing features are not reduced, while interior (`ply > 0`) quiets rely on check state, history, and node context without per-move attack-map extraction. A reduced fail-high is re-searched at full depth |
| Quiet futility | Phase-rich non-PV quiet node, `static_eval + 80 + 60*depth <= alpha` |
| Child futility | Non-PV, not checked, not tactical, move number > 0, quiet, reduced depth < 12, `static_eval + 96 + 71*lmr_depth <= alpha` |
| Capture futility | Non-PV, not checked, non-repetition, capture, not TT, `lmr_depth < 8`, `static_eval + 234 + 247*lmr_depth + captured_value + capture_history/32 <= alpha` |
| SEE pruning | Capture with `alpha >= 0` and `see_score < -max(0, 177*depth + capture_history/128)`; non-PV, non-check interior non-king quiet moves at `pre_lmr_depth <= 6` prune pre-make via pin-free thresholded `quiet_see_ge()` below `-20 * max(1, pre_lmr_depth)^2`; qsearch removes captures below SEE `-74` and applies delta pruning (`best + captured_value + 100 < alpha`) |
| Killer moves | Two killers per ply (`kMaximumKillerPly = 128`); ordered after TT and good captures |
| Counter moves | Counter-move table with confidence; a proven counter move requires confidence ≥ 49 (`7*7`) |
| Continuation history | Exact collision-free zero-prior piece-to tables `[2][2][384][384]` (`[side][0]` dedicated 1-ply opponent response, `[side][1]` own 2/4/6-ply follow-ups weighted `1, 1/2, 1/4`, contiguous 384-entry rows; legacy 6-ply 16K hashed fallback when piece metadata is absent) |
| Quiet history | Side-to-move and pawn-key indexed, 64×64 move table, clamped to ±`kMaximumHistoryScore` (16,384); initial bias -586 |
| Capture history | 7×64×7 entries (moving piece × destination square × captured piece), initial -742, clamped to ±16,384 |
| Low-ply history | Plies 0..4 (`kLowPlyHistoryPlies = 5`) for quiet ordering |
| Correction history | Bounded correction across pawn structure (16,384), material signature (8,192), side-to-move king square (8,192), minor pieces (16,384), major pieces (16,384), and 2-ply `(ply-2, ply-1)` move pairs (16,384, +1/8 layer on the 8-unit structural average); entry limit 192, total limit 192; applied only to static eval, never to TT scores |
| Cross-move history persistence | `SearchService` leases bounded per-game `SearchOrderingPool` tables and `EvaluatorWorkerPool` workers (keeping `NnueWorker` arenas and Finny king-bucket caches warm, capped at 64 slots and trimmed to the active thread count) across serial, Lazy SMP, and root-parallel workers across consecutive moves, resetting ply-local killers, low-ply history, and incremental stack slots before each search and clearing both pools via epoch guards on `ucinewgame` / `Clear Hash` (and `set_evaluator` for the worker pool) |
| Root move ordering | TT move, staged good captures/promotions, history-ranked quiets (checks, killers, proven counters), deferred losing captures, bad quiets; deterministic UCI-coordinate tie-break; previous completed best move is retained as a hint even after TT displacement |
| Root safety heuristics | Bounded confirmation/verification passes for shallow depth-1/depth-2/depth-3/depth-5 roots, emergency king-escape and short-clock fallbacks; these can replace a completed move only through the documented candidate sets and margins |
| Mate-distance pruning | `alpha = max(alpha, -100000 + ply)`, `beta = min(beta, 100000 - ply - 1)` after the extension decision |
| Node/time limits | Node limit checked through `SearchBudget` (serial local count or shared atomic reservation); time limit through `TimeManager` sampled once per 256 nodes |
| MultiPV | Up to 16 lines; root-parallel jobs per root move, per-move aspiration hints, ranked by score then deterministic move index, one `info` line per line with `multipv` |
| Lazy SMP | `Threads-1` helpers, each with its own position, ordering tables, and evaluator worker; shared TT and time; helpers publish depth/stats but never protocol output; a helper exception is recorded and stops deepening without killing the process |
| Root-parallel | `min(Threads, legal moves)` workers, per-move jobs, exact node accounting, used for `MultiPV > 1` and the ultra-short non-checking parallel case |
| Determinism | `Threads=1` is deterministic for a fixed position, options, and version. `Threads>1` is intentionally nondeterministic; validate legality, completion, and coherent lines instead of byte equality |

### 5.4 Important constants

| Constant | Value | Source |
| --- | --- | --- |
| `kInfinity` | 1,000,000 | `detail/search_constants.hpp` |
| `kMateScore` | 100,000 | same |
| `kMateThreshold` | 99,000 | same |
| `kMaximumSearchDepth` | 64 | same |
| `kMaximumQuiescenceDepth` | 16 | same |
| `kMaximumQuiescenceSafetyDepth` | 16 | same |
| `kMaximumCheckExtensionsPerPath` | 2 | same |
| `kMaximumSingularExtensionsPerPath` | 2 | same |
| `kMaximumQuiescenceCheckDepth` | 2 (1 for budgets ≤ 500 ms) | same / `SearchContext` constructor |
| `kQuiescenceFutilityMargin` | 200 | same |
| `kQuiescenceFutilityMoveLimit` | 2 | same |
| `kQuiescenceSeeThreshold` | -74 | same |
| `kRazorMarginPerDepthSquared` | 120 | same |
| `kInternalIterativeReductionMinimumDepth` | 6 | same |
| `kTrueInternalIterativeDeepeningMinimumDepth` | 6 | same |
| `kTranspositionProbCutMargin` | 428 | same |
| `kReverseFutilityMinimumDepth` / `MaximumDepth` | 1 / 18 | same |
| `kReverseFutilityBaseMargin` / `DepthMargin` / `ImprovingDiscount` / `WorseningSurcharge` | 70 / 55 / 32 / 24 | same |
| `kNullMoveVerificationMinimumDepth` | 16 | same |
| `kTablebaseInteriorWinScore` / `LossScore` | ±90,000 | same |
| `kAspirationWindow` / `kAspirationBaseDelta` | 50 (MultiPV) / 15 (+ min(64, mean_sq / 2500) from depth 4) | same / `detail/search_runner.cpp` |
| `kRootSelectiveDepth` / `Margin` / `Improvement` | 3 / 20 / 15 | `detail/search_runner.cpp` |
| `kRootShallowConfirmationDepth` / `Margin` / `ForcingMargin` | 2 / 32 / 200 | `detail/search_runner.cpp` |
| `kRootKingSafetySelectiveDepth` / `TieMargin` | 5 / 50 | `detail/search_runner.cpp` |
| `kMaximumMultiPv` | 16 | `detail/search_constants.hpp` |
| `kEvaluationCacheSize` | 16 × 1024 | `detail/search_context.hpp` |
| `kClockPollInterval` | 256 nodes | `detail/search_context.hpp` |
| `kSearchContinuationPlies` | 6 | `detail/search_ordering_tables.hpp` |
| `kLowPlyHistoryPlies` | 5 | same |
| `PawnHistorySize` | 32 × 1024 | same |
| `ContinuationHistorySize` | 16 × 1024 | same |
| `CorrectionEntryLimit` / `TotalLimit` | 192 / 192 | same |
| TT physical slot / cluster size | 16 bytes / 64 bytes (4-way aligned; public `TranspositionEntry` 24 bytes) | `transposition_table.{hpp,cpp}` |

## 6. Time management

### 6.1 Budget construction

`TimeManager::initialize` (`src/koi/time_manager.cpp`) applies these rules
in order. `Slow Mover` is a percentage (10..1000, default 100); `Move Overhead`
is milliseconds (0..5000,
default 30); `Dynamic Overhead` switches the overhead to a clock-derived value.

1. **Unbounded searches** (`infinite`, `ponder`) get no deadline. Node limits
   still apply.
2. **Node limit**: stored as the exact requested `nodes` value and checked on
   every node reservation.
3. **`movetime`**: the request is used directly with only the safety margin
   subtracted (`max(1, min(50, duration/20))`, plus up to 50 ms extra teardown
   margin `min(50, (duration - 500) / 10)` when `duration > 500` ms; no
   `Move Overhead` subtraction; full-budget rule accepted 2026-10-29). The result
   is capped at the original request. `Slow Mover` does not extend a `movetime`.
   Soft and hard budgets are both this value.
4. **Clock search**:
   - `remaining` is the side-to-move clock, clamped to ≥ 0.
   - Observed GUI/network overhead (clock searches only): `UciController`
     compares the previous reported clock plus increment minus Koi's own
     completed `go`-to-`bestmove` search duration (excluding opponent think time,
     preserving the baseline across interleaved `go ponder` traffic, and
     requiring same-side game continuity—`side_to_move` unchanged and either
     `fullmove == prev + 1` or identical `position_key`, so side switches or
     unrelated FEN jumps never inject bogus latency) against the newly reported
     clock. Positive excess ≥ 25 ms raises a learned overhead (capped at
     1500 ms); a negative or sub-threshold excess decays it by 1/8 (and
     sustained sub-half candidates decay toward zero across moves). `movetime`
     searches never learn or use it, and `ucinewgame` resets it.
   - Effective overhead: `max(Move Overhead, learned overhead)`, or when
     `Dynamic Overhead` is enabled, `max(clamp(remaining / 50, 10, 100),
     learned overhead, Move Overhead > 30 ? Move Overhead : 0)`.
    - Horizon: `movestogo` when supplied, otherwise piecewise-linear ply/phase
      interpolation from **28** with a positive increment (`36` through
      `fullmove 8`, smoothly interpolating across `8..14` to `28..33` by
      `game_phase` in middlegames, and interpolating across `30..42` toward
      `32..34` in endgames) and **50** for sudden death (`56` through
      `fullmove 8`, smoothly interpolating to `46..50` in middlegames and
      `42..48` in endgames), with up to `+12%` sudden-death stretching below
      `15 s` (`min(remaining, usable + 750 ms)`, holding the full `+12%` below
      `3 s`) and bounded opponent-clock asymmetry scaling (`+20%` horizon
      speedup against a sudden-death `<= 5 s` opponent when Koi holds `>= 15 s`
      and `>= 3×` the opponent's clock; `+10%`/`+20%`/`+35%` catch-up when
      trailing `< 2/3`, `< 1/2`, or sudden-death `< 1/3` of the opponent's
      clock; or `-8%` when holding more than double the opponent's clock with
      ample WAN RTT runway).
    - Reserve: `min(remaining, max(min(750 ms, max(50 ms, 3% of remaining)),
      2 × overhead))` so two effective overheads are always protected.
    - Usable: `remaining - reserve`.
    - Emergency pacing starts when `remaining <= 3000 ms` or
      `usable <= 2000 ms`.
    - Base allocation: `total_slice = usable / horizon`, discounted smoothly
      for net per-move overhead `net_overhead = max(0, overhead - increment)` as
      `total_slice^2 / (total_slice + net_overhead)` so high-latency
      sudden-death and net-draining controls preserve future RTT runway while
      low-latency local controls stay virtually unchanged.
    - Increment credit: `min(3/4 × credit_inc, 1/4 × usable)`, where
      `credit_inc` is `max(0, increment - overhead)` when `overhead > 100 ms`
      or without `movestogo` once `remaining <= 15 × increment` (keeping
      high-latency and low-clock incremental controls sustainable) and
      `increment` otherwise.
    - Raw soft: `base + increment_credit`.
    - Raw hard: `2 × base + 1.5 × increment_credit` across both normal and
      emergency clocks so crossing below `3 s` never expands per-move spend.
    - Budgets are scaled by `Slow Mover` and capped at
      `usable`; soft is capped at hard.
    - Emergency taper: keeps `horizon` (`max(2, horizon)` when `movestogo` is
      set, never halving the sudden-death horizon), computes the same
      `net_overhead`-discounted `emergency_base`, caps soft at
      `emergency_base + credit`, and caps the hard extension at `emergency_base`
      (dropping fixed millisecond floors when `remaining <= 10 × net_overhead`).
    - Flag-safety caps are applied last: safety margin
      `max(2 × overhead + 15 ms, min(50 ms, remaining / 20))`; hard is capped at
      `usable - safety` and at `max(5 ms, usable * ceiling)` (`3/4`, `1/2`, or
      `1/3` when `movestogo` is `1`, `2`, or `3` respectively, otherwise `1/4`);
      hard has a 1 ms floor and soft is capped at hard (with a 1 ms soft floor
      whenever `usable > 0`).
    - Every bounded timed search with `budget >= 10 ms` (both clock searches
      and `movetime`, including converted `ponderhit` searches) arms a
      wall-clock `stop_after` watchdog on its `SearchSession`. During pondering,
      the serial main thread also polls `ponderhit_requested` per node via a
      cold out-of-line handler so mid-iteration `ponderhit` conversions
      reconfigure `TimeManager` immediately and exit on the already-completed
      ponder depth when early-stop criteria are met instead of stalling until
      `hard_budget`. `SearchContext` adapts its node clock-poll cadence (`32`
      nodes for `<= 500 ms`, `128` for `<= 2000 ms`, `256` otherwise).
    - Overhead learning on `ponderhit` and book moves: opening-book moves with
      clocks record the clock baseline (`0 ms` search elapsed) so WAN RTT is
      learned before leaving book; `ponderhit` preserves `observed_gui_overhead_ms`
      without decaying it on synthetic pre-RTT ponder clocks and deducts one
      learned overhead from the speculative ponder clock.

The hard deadline is fixed when the search starts. Iteration evidence can pace
the search but cannot push it past the cap.

### 6.2 Pacing and hardness

- `initial_hardness` returns `0` immediately for forced single-legal-move
  positions and scores multi-move root TT/check/move-count contexts from 0 to
  100; a score ≥ 35 marks a hard position. Missing/non-exact/shallow TT
  entries, old generations, no TT move, check, many forcing moves, and ≥ 30
  legal moves add points; a fresh exact deep TT hit subtracts 25.
- `observe_iteration` treats a best-move change, `|Δ| ≥ 75` cp score swing, or
  aspiration re-search as hard evidence (PV growth alone is ignored so
  `stable_observations_` can advance). `hard_position_` latches only at
  `depth >= 4` (when not an overwhelming `>= +600` cp win or `<= -900` cp
  decisive loss with an unchanged best move) on `best_move_changed`,
  `score_drop_cp_ >= 50`, or `aspiration_researched && score_drop_cp_ >= 25`.
  Stable means no change and `|Δ| <= 25`.
- Continuous pacing (`effective_soft_budget`) scales the soft budget within
  `[min(soft, max(1 ms, soft / 3)), hard]` (capping the scale multiplier at
  `1.00×` during sub-second / critical-RTT scrambles (`remaining <= 1 s`,
  `usable <= 1 s`, or `remaining <= 10 × net_overhead` when `net_increment <= 0`
  and either sudden death or `movestogo >= 2`),
  `1.35×` during sudden-death scrambles without `movestogo`
  (`remaining <= 10 s`, `usable <= 9 s`, or `remaining <= 25 × net_overhead`
  when `net_increment <= 0`), and
  `1.85×` otherwise) using `best_move_effort_permille_` (sampled and applied at
  `depth >= 4` under emergency pacing or sudden-death scrambles, and at
  `depth >= 5` otherwise), `best_move_stability_`,
  decayed cumulative `instability_permille_`, inter-move (gated on the same
  side-to-move game continuity check) and intra-search
  `score_drop_cp_` (ignored when holding a stable decided eval `>= +600` cp or
  `<= -900` cp without re-research), `score_gain_cp_`,
  `last_aspiration_researched_`,
  single-legal-move cap (`min(150 ms, soft / 8)`), confirmed winning forced-mate
  fast exit (`>= 2` stable deep `+M` mate iterations, capped at `250 ms` with a
  `20 ms` floor on healthy clocks, `10 ms` in sudden-death scrambles, or `5 ms`
  under emergency pacing; getting
  mated `-M` retains defensive search time), asymmetric conversion speedup
  (`score >= +500` cp winning or `<= -700` cp decisively lost with a stable
  line at `depth >= 8`, `depth >= 6` in sudden-death scrambles, or
  `depth >= 5` under emergency pacing), dead-drawn
  low-phase endgame speedup (`0.78×` when `!hard_position_`,
  `0 <= game_phase <= 4`, `|score| <= 15` cp, `depth >= 10` / `stability >= 4`,
  `depth >= 7` / `stability >= 3` in sudden-death scrambles,
  or `depth >= 6` / `stability >= 2` under emergency pacing, `score_drop <= 10`
  cp, and no aspiration re-research), and a 20% ponder-time-saved discount when a
  `ponderhit` arrives with a calm deep line (`depth >= 6`, `stability >= 3`, or
  `depth >= 5`, `stability >= 2` under emergency pacing or sudden-death
  scrambles, no aspiration
  re-research, `score_drop <= 15` cp, `!hard_position_`).
- A hard position may exceed the soft budget only when not in a
  sub-second scramble (`remaining <= 1 s` or `usable <= 1 s` when
  `net_increment <= 0` and either sudden death or `movestogo >= 2`), when more
  than five overheads remain (`remaining_clock > 5 × overhead`), and when the
  remaining usable clock is at least `2 × soft budget + overhead`
  (`hard_extension_affordable`). Near the end or on high-latency links the soft
  budget wins.
- `should_stop_after_iteration` and `should_start_next_iteration` share
  `clock_early_stop_reached`: stops at the hard deadline, immediately on a
  converted `ponderhit` with a verified single legal reply (`depth >= 4`,
  `depth >= 3` in sudden-death scrambles, or `depth >= 2` under emergency pacing)
  or twice-confirmed winning forced mate (`last_mate_sign_ > 0`, `depth >= 6`,
  `depth >= 5` in sudden-death scrambles, or `depth >= 4` under emergency
  pacing), immediately when a calm deep
  (`depth >= 8`, `stability >= 3`, `>= 20 ms` sample, `depth >= 7`,
  `stability >= 3`, `>= 10 ms` sample in sudden-death scrambles, or `depth >= 6`,
  `stability >= 2`, `>= 5 ms` sample under emergency pacing, no aspiration
  re-research) `ponderhit` would require more than `2× hard_budget` for its
  predicted next ply, on confirmed winning forced mates (`depth >= 4`) or
  single-legal moves (`depth >= 4`, `depth >= 3` in sudden-death scrambles, or
  `depth >= 2` under emergency pacing)
  after reaching soft/optimum time, in emergency
  pacing at soft when the extension is unaffordable or the position is not hard,
  on deep (`depth >= 10`, `stability >= 4`, `depth >= 8`, `stability >= 3` in
  sudden-death scrambles, or `depth >= 6`, `stability >= 2`
  under emergency pacing) `>= 90%` best-move-share
  converted `ponderhit` searches past `25%` of the soft/optimum target,
  in calm high-effort positions (`>= 90%` best-move node share at
  `depth >= 6`, or `depth >= 5` under emergency pacing or sudden-death
  scrambles) past `60%` of the
  soft/optimum target, in sudden-death scrambles without
  `movestogo` (`remaining <= 10 s` or `usable <= 9 s` when `net_increment <= 0`) or during
  `emergency_pacing` on calm `depth >= 5`
  (`stability >= 2`) lines past `70%` of the soft/optimum target, in calm
  `depth >= 6` stable (`stability >= 3`, no
  aspiration re-research) positions past `75%` of the soft/optimum target, in
  clock mode at soft after at least 2 stable observations when the extension
  is unaffordable, and on the non-collapsing fallback past soft/optimum time
  once `depth >= 5` (or `depth >= 4` during emergency pacing or sudden-death
  scrambles) with
  `best_move_stability >= 1`, `score_drop < 40` cp, and no aspiration
  re-research on the last iteration.
- `should_start_next_iteration`: honors the shared `clock_early_stop_reached`
  rules (including `!last_aspiration_researched`), plus adaptive EWMA
  branching-factor lookahead (`depth >= 5`, or `depth >= 4` under emergency
  pacing or sudden-death scrambles for both branching-factor updates and
  lookahead gating, `1.3×..3.2×`,
  starting at `1.5×`, `4 ms` sample floor in emergency pacing vs `6 ms` in
  sudden-death scrambles vs `10 ms`
  otherwise, used uniformly across both serial and parallel iterative-deepening
  drivers to avoid doomed partial iterations past `1.2×` soft target), and a
  doomed hard-ply guard once past
  `optimum_budget` (`depth >= 6`, or `depth >= 5` in emergency pacing or
  sudden-death scrambles, `score_drop < 60` cp, `5 ms` sample floor in
  emergency pacing vs `10 ms` in sudden-death scrambles vs `20 ms` otherwise,
  predicted next ply exceeding
  hard_budget`), and a hard-position pre-overrun guard once past `65%` of
  `hard_budget` (`depth >= 7`, `depth >= 6` in sudden-death scrambles, or
  `depth >= 5` under emergency pacing,
  `best_move_stability >= 1`, `score_drop < 40` cp,
  `!last_aspiration_researched`, predicted next ply exceeding `1.4×`
  `hard_budget`), in addition to the hard deadline.
- `ponderhit` captures the arrival timestamp (`PonderhitConversion::received_at`)
  and calls `reconfigure`: limits/root context are replaced while preserving
  iteration observations gathered during pondering (recomputing `optimum_budget`
  immediately for fast conversion — including instant exit at `elapsed = 0` for
  pre-verified depth-4 single-move or depth-6 mate lines — and applying
  the updated learned GUI overhead), the clock starts from `received_at`,
  `SearchContext::refresh_budget_tuning()` updates clock-poll and qcheck limits,
  and the session watchdog is re-armed.

### 6.3 Limit interactions

- Explicit `go depth N` and `go nodes N` without a clock or `movetime` are not
  given an artificial deadline.
- When a depth or node limit is combined with a clock or `movetime`, the explicit
  limit remains an upper bound and the time limit a deadline; whichever is
  reached first stops the search.
- A bare `go`, or one with only the non-moving side's clock, uses the 250 ms
  `kBareGoFallback` fallback.
- A depth limit is clamped to 64 in the runner; `go mate N` is capped at 64 and
  converted to `2N - 1` plies; `go perft N` is capped at 10.

## 7. UCI surface

### 7.1 Handshake and options

`uci` writes `id name Koi <version>` (the CMake `project()` version pin),
`id author Koi team`, an `info string build <commit>` line carrying the
checkout commit recorded at configure time, then every advertised option in the
fixed `kUciOptions` order (`src/koi/detail/uci_option_table.hpp`), then `uciok`
(`src/koi/uci_controller.cpp`). `Debug` and `DebugFile` are settable but
intentionally not advertised, so 27 of the 29 entries are visible. There is no
`Speed` option: time allocation always uses the neutral 100 % factor.

| Option | Type | Default | Range | Semantics |
| --- | --- | --- | --- | --- |
| `RandomSeed` | spin | 0 | 0..2147483647 | Seeds book selection only; 0 is deterministic per position. Search itself never uses it |
| `Hash` | spin | 512 | 1..4096 MB | Shared transposition table size; resizing stops and joins the active search; physical/commit caps may reduce it with a diagnostic |
| `Threads` | spin | 1 | 1..min(64, hardware concurrency) | Worker count; 1 is deterministic; >1 uses Lazy SMP and is nondeterministic |
| `UCI_AnalyseMode` | check | false | true/false | Analysis mode; bypasses book selection and affects root tablebase eligibility |
| `MultiPV` | spin | 1 | 1..16 | Number of published PV lines; >1 uses the root-parallel path |
| `Ponder` | check | false | true/false | Informational for the GUI; the engine always appends a known ponder move to `bestmove` |
| `OwnBook` | check | false | true/false | Enables the Polyglot book; once set explicitly it also disables auto-detection |
| `BookFile` | string | `book.bin` | path | Relative paths resolve beside the executable; empty values are ignored |
| `BookDepth` | spin | 16 | 0..40 | Maximum root ply for book use; 0 means unlimited |
| `BookRandom` | check | false | true/false | Weighted random selection instead of the highest-weight legal move |
| `BookSafety` | check | true | true/false | Shallow forcing-material probe before accepting a book move |
| `BookSafetyDepth` | spin | 2 | 0..3 | Safety probe horizon; 0 disables the probe while retaining legal-move filtering |
| `Clear Hash` | button | — | — | Stops and joins the active search, then logically invalidates the table |
| `UCI_ShowWDL` | check | false | true/false | Appends heuristic `wdl W D L` to scored lines; Syzygy root results use exact WDL |
| `Move Overhead` | spin | 30 | 0..5000 ms | Base safety margin subtracted from clock budgets (not from an explicit `movetime`); learned GUI/network overhead is added on top for clock searches |
| `Dynamic Overhead` | check | false | true/false | Derives overhead from the clock: 2% of remaining, clamped to 10..100 ms |
| `Slow Mover` | spin | 100 | 10..1000 | Scales clock-derived budgets; not applied to `movetime` |
| `Contempt` | spin | 0 | 0..1000 cp | Draw avoidance: a draw is worth `-Contempt` to the root side and `+Contempt` to the opponent; 0 keeps neutral draws |
| `SyzygyPath` | string | empty | path/list | Directory or path list of `.rtbw`/`.rtbz` files; relative single paths resolve beside the executable; empty disables. When never set, a conventional table directory beside the executable is discovered automatically (see §8.2) |
| `SyzygyProbeDepth` | spin | 1 | 1..100 | Minimum search depth for the root probe |
| `SyzygyProbeLimit` | spin | 7 | 0..7 | Maximum pieces probed |
| `SyzygyInteriorDepth` | spin | 0 | 0..100 | Experimental interior WDL cutoff depth; 0 disables |
| `Syzygy50MoveRule` | check | true | true/false | Honors the 50-move rule in tablebase WDL results and requires a zero halfmove clock for cutoffs |
| `EvalFile` | string | empty or `<autodiscovery>` | path | Loads a Koi NNUE network for subsequent searches; empty (or the informational `<autodiscovery>` marker) keeps the boot evaluator; rejected files fall back |
| `EvalMode` | combo | `nnue` | `nnue`, `hce` | Selects the evaluator for later searches; HCE is the clean hand-crafted evaluator. `nnue` restores the current `EvalFile` or boot evaluator and reports if neither is available. |
| `Protocol` | combo | `uci` | `uci`, `xboard` | Selects the wire protocol (`uci` default, or XBoard/CECP v2 via `xboard` / `protover 2`). Also selectable at launch with `--protocol <name>` or `KOI_PROTOCOL=<name>`. |
| `Debug` (hidden) | check | false | true/false | Enables the debug log; changing it stops and joins the active search |
| `DebugFile` (hidden) | string | `koi-debug.log` | path | Log path; relative paths resolve beside the executable; rotates at 8 MiB with 3 backups |

Rules for `setoption`:

- Unknown names are ignored. Unknown values for known options are ignored without
  disturbing a live search. Re-sending the current value is a no-op, including
  for resource options that would otherwise stop the search.
- A changed option that alters search resources or policy stops and suppresses the
  active search before the new value is committed, so the next `go` uses a coherent
  snapshot. This includes `Hash`, `Threads`, `MultiPV`, `Slow Mover`,
  `Move Overhead`, `Contempt`, `OwnBook`, book options, `Syzygy*`, `EvalFile`,
  `EvalMode`, and `Debug`.
- `Threads` is clamped by `maximum_search_threads()` = `max(1, min(64,
  hardware_concurrency))`; an unavailable hardware count is treated as 1.
- `Hash` requests outside 1..4096 MB are ignored. A successful resize may be
  `applied`, `reduced`, `unchanged`, or `disabled`; failures keep the previous
  table and report `info string hash resize failed; previous table preserved`.
- `SyzygyPath` rebuild emits `info string Syzygy: <n>-man tables at <path>` or
  `info string Syzygy: no usable tables at <path>`. Automatic discovery (no
  `SyzygyPath` was ever set) first emits
  `info string syzygy detected: <path> (SyzygyPath not set, using it)` when the
  tables are loaded.
- `EvalFile` with a non-empty value reports `info string evaluator nnue` and
  `info string NNUE enabled from <path>`, or `info string EvalFile rejected: <reason>`.
- `Debug` can also be toggled with the standard `debug on` / `debug off` command.
  Debug output never goes to UCI stdout or normal stderr. An existing
  non-regular `DebugFile` (FIFO/named pipe, directory, device) is ignored by
  type instead of being opened, so a blocking special file cannot stall the UCI
  loop.

### 7.2 Command handling

| Command | Contract |
| --- | --- |
| `uci` | Emits the identity, option declarations, and `uciok`. |
| `isready` | Emits `readyok` immediately, including during a search. While idle it also materializes the configured hash size (the engine starts with a 1 MB bootstrap table so a large default does not consume a fast game's clock). |
| `ucinewgame` | Stops and joins the active search, clears the hash, resets the position to startpos, logs the reset. |
| `position [startpos | fen <6 fields>] [moves ...]` | Replaces the root. The old search is cancelled with generation suppression before parsing. Malformed FEN/position/move emits `info string invalid ...` and writes `UCI position error: ...` to stderr; the prior position is retained on a failed parse. Moves are applied only if legal. |
| `go` | Parses `depth`, `nodes`, `mate`, `perft`, `movetime`, `wtime`, `btime`, `winc`, `binc`, `movestogo`, `infinite`, `ponder`, and `searchmoves`. Malformed values are ignored. Bare or asymmetric clock commands fall back to 250 ms. |
| `stop` | Cancels and joins the active search and emits exactly one final legal `bestmove` with a `ponder` suffix when the completed PV has a reply. |
| `ponderhit` | Converts a running ponder search in place and re-arms timing (or starts a fresh bounded search if a node-limited ponder already finished); if not pondering, the command is ignored. |
| `quit` | Sets shutting-down, cancels/joins, and returns 0 without late protocol output. EOF follows the same cancellation path. |
| `debug on/off` | Toggles the debug log (stops/joins if changed). |
| `d` | Displays the ASCII board, FEN, Zobrist key, side, check state, legal move count, and FIDE game state (`ongoing`, `checkmate`, `stalemate`, or draw reason; also zero-network CLI `d`/`--display [fen]`). |
| `fen` | Prints the six-field FEN of the current position (also zero-network CLI `fen [fen]` / `fen moves ...`). |
| `epd` | Prints standard EPD (`hmvc` and `fmvn` opcodes) of the current position (also zero-network CLI `epd [fen]`). |
| `key` | Prints the hexadecimal 64-bit Zobrist position key, pawn hash key, and Polyglot book key (also zero-network CLI `key [fen]`). |
| `moves [san]` | Lists all legal moves sorted lexicographically in UCI coordinate notation or FIDE SAN (`san` / CLI `moves --san [fen]`). |
| `book` | Lists all legal Polyglot book entries with weights and selection percentages for the current position (also zero-network CLI `book [fen]` with optional `--book <path>`). |
| `tb` | Probes active Syzygy tablebases for root WDL classification and optimal root moves (also zero-network CLI `tb [fen]` with optional `--syzygy <path>`). |
| `eval` | Prints active evaluator details (`NNUE` version/feature set/shape, payload SHA-256 prefix, output bucket, quantization parameters, or `HCE` term breakdown), static score, heuristic WDL triplet, and game phase (also CLI `eval`/`--eval [fen]`). |
| `nnue` | Prints active loaded NNUE container metadata and payload SHA-256 checksum, or `NNUE : inactive (EvalMode=hce)` when running classical evaluation (also CLI `nnue [path]`). |
| `flip` | Toggles side to move when legal (rejects positions with the moving king in check; also zero-network CLI `flip [fen]`). |
| `makemove <move...>` | Applies one or more legal UCI or FIDE SAN moves transactionally to the current board and move history (rejects invalid sequences without mutating state). |
| `undo [plies]` | Reverts `N` plies (default `1`) from `position_moves_` when sufficient move history is available. |
| `history` | Prints the position origin (`startpos` or FEN), ply count, UCI moves, FIDE SAN movetext (`SAN :`), and full `position ...` command (also zero-network CLI `history [pos]`). |
| `pgn` | Exports the current position and move history as FIDE PGN (Seven Tag Roster, `[SetUp]`/`[FEN]` when non-startpos, SAN movetext, and game result; also zero-network CLI `pgn [pos]`). |
| `see <move>` | Evaluates bitboard static exchange gain for a legal UCI or FIDE SAN move in centipawns (also zero-network CLI `see <move> [fen]`). |
| `perft <depth\|suite>` | Runs an interruptible perft divide (`1..10`) with elapsed time and NPS from the current position, or runs the 6-position CPW verification suite (`suite` / `--suite`; also CLI `perft <depth\|--suite> [fen]`). |
| `bench [depth [hash [threads]]]` | Runs the 16-position deterministic benchmark (defaults `10 16 1`; also invocable from CLI as `bench` or `--bench`; see [CLI Reference](CLI.md) for full flags and batch `-c`/`--cmd` mode). |
| `speedtest [threads [hash [seconds]]]` | Runs a timed multi-position NPS throughput benchmark across the leading benchmark positions (defaults `1 128 3`; also invocable as CLI `speedtest` / `--speedtest`). |
| `options` | Prints the active protocol, evaluator, search, opening-book, and Syzygy option state without mutating search state (also CLI `options` / `--options`). |
| `wait` | Blocks until any finite active search or `perft` finishes (ignores unbounded `infinite`/`ponder`). |
| `compiler` | Prints engine version, commit, compiler, C++26 standard, architecture, and ISA (also CLI `compiler`/`--compiler`). |
| `help` | Prints the interactive command summary (also CLI `help`, `--help`, `-h`). |
| Unknown command | Ignored. An exception during command handling is converted to `info string command failed: ...` and the loop continues. A protocol line longer than 1 MiB is consumed and rejected with `info string command rejected: line exceeds 1048576 bytes`; the session continues. |

Behaviour details:

- **Exactly-once `bestmove`**: `CompletionGate` validates generation, root key,
  root FEN, native legality, shadow legality, `searchmoves`, PV legality, and
  ponder legality. Stale results are suppressed; an illegal result is replaced by
  a legal root move; a duplicate `CompletionOnce` claim is ignored. A nonterminal
  root with no common legal move emits an explanatory `info string` and
  `bestmove 0000`.
- **Bounded input**: the command loop reads at most
  `koi::uci::kMaximumProtocolLineBytes` (1 MiB) per line. The remainder of a
  longer line is consumed to the next newline and the line is rejected with a
  protocol-valid `info string` diagnostic, so a hostile or broken GUI cannot
  force an unbounded allocation; the session keeps serving afterwards.
- **Terminal root**: no legal moves returns `bestmove 0000`.
- **`searchmoves`**: filters the root move list to the intersection of legal
  moves and the supplied coordinates. It bypasses the book and disables the
  ponder-move suffix.
- **`go mate N`**: searches to at most `2N - 1` plies; N is accepted in 1..64.
- **`go perft N`**: runs a cancellable perft outside the protocol loop, emits
  `info string <move>: <nodes>` for each root move plus
  `info string Nodes searched: <total>`, and emits **no** `bestmove`. N is
  accepted in 1..10.
- **`go infinite`**: no deadline; only `stop`/`quit`/EOF ends it.
- **Ponder**: `go ponder` never publishes `bestmove` on its own. A depth limit
  during pondering is treated as a target, not a cap. After `ponderhit` the
  search keeps its accumulated TT work, and immediately aborts any surplus
  deeper ply if pondering has already completed at least the converted depth
  cap.
- **WDL**: with `UCI_ShowWDL=true`, scored lines append a deterministic triplet.
  `mate` scores map to 1000/0/0 or 0/0/1000; ordinary scores use the heuristic
  `draw = max(0, 300 - |cp|/4)`, with the remaining mass split by score direction.
  A selective iteration with no proven score publishes its estimate score
  unmarked (UCI has no "estimate" marker) and omits WDL.
- **Depth/score reporting**: completed iterations emit
  `info depth seldepth multipv [currmove] score ... nodes nps hashfull time pv ...`.
  Interim lines may report the in-flight root move as
  `currmove <uci> currmovenumber <one-based index>`. Every completed iteration
  publishes its own depth's score and PV; when root verification remained
  selective, the score is published unmarked (UCI has no "estimate" marker, and
  omitting the score makes GUIs display 0 cp) and WDL is omitted.
- **Ponder suffix**: `bestmove` includes `ponder <reply>` whenever the completed
  principal variation contains a reply, independent of the `Ponder` option.
- **No `UCI_LimitStrength` / `UCI_Elo`**: Koi does not advertise or implement
  them. A GUI that sends them gets normal full-strength play.
- **`Contempt`**: affects draw valuation inside search, not the decision to return
  a legal move. It does not change the UCI draw claim model.

## 8. Optional assets

### 8.1 Opening book

- Format: Polyglot `.bin` (`opening_book.cpp`). Records are 16-byte big-endian
  entries; moves are decoded into legal Koi moves; castling is translated from
  king-to-rook encodings.
- Auto-detection: a file beside the executable is used automatically when
  `OwnBook` has never been set explicitly. On first use the engine emits
  `info string book detected: <path> (OwnBook not set, using it)`. Setting
  `OwnBook` explicitly (true or false) disables auto-detection.
- Bundled book provenance: release archives carry a compact Stockfish-verified
  CC0 1.0 Polyglot book (`book.bin` beside the executables, sourced from
  `assets/book/koi.bin`) built by `tools/book/build_verified_book.py` from
  3,865 Lichess `chess-openings` ECO seeds and 13 monthly CC0 Lichess
  standard-game dumps (2013-01..2014-01; 4,084,023 games scanned, 116,802
  qualifying strong games, minimax-filtered with Stockfish 19 through ply 16):
  22,510 unique positions (`29,280` reachable nodes), 32,645 entries, 522,320
  bytes (~312 KB compressed), SHA-256
  `811c6f64daa98afaa0609e73efb402bbc3240ff27644e0b1499919367e887854`. Because it
  sits beside the binary as `book.bin`, automatic detection is active out of
  the box unless `OwnBook=false` is explicitly set.
- `BookFile` resolves relative paths beside the executable. Missing, unreadable,
  malformed, allocation-failed, or larger than 16 MiB books are treated as
  unusable; search proceeds normally. A book must be at least 16 bytes to be
  considered present.
- `BookDepth` limits book use to root plies 0..N-1; 0 means unlimited.
- `BookRandom=false` selects the highest-weight legal move, with a deterministic
  coordinate tie-break. `BookRandom=true` performs weighted random selection;
  `RandomSeed` (0 default) makes the stream repeatable.
- `BookSafety=true` runs a shallow forcing-material probe with a 250 cp loss
  threshold and a 512-node budget before accepting a book move; a move that hangs
  material is rejected and search chooses instead. `BookSafetyDepth` 0..3 sets
  the probe horizon and 0 disables the probe while keeping legal filtering.
- Book selection is bypassed for analysis mode, `MultiPV > 1`, `go infinite`,
  `go ponder`, and any `searchmoves` command. On a hit the engine writes
  `info string book move <uci> depth <ply>` and one legal `bestmove`.
- Release packages bundle the verified CC0 Polyglot book flat beside the
  executables as `book.bin`. Custom books can replace `book.bin` or override
  `BookFile`; unlicensed books must not be redistributed.

### 8.2 Syzygy tablebases

- `SyzygyPath` accepts a directory or platform path list. A relative single path
  resolves beside the executable. An absent or unusable path disables probing and
  leaves ordinary search intact.
- **Automatic discovery.** When `SyzygyPath` has never been set, the engine looks
  beside its executable for a table directory named `syzygy`, `syzygy345`,
  `tablebases`, or `3-4-5` (in that order) containing at least one `.rtbw`/`.rtbz`
  file. Every such file must start with the standard Syzygy magic header
  (`.rtbw` `71 E8 23 5D`, `.rtbz` `D7 66 0C A5`); a directory with any corrupt
  table file is rejected instead of being handed to Fathom. The tables are loaded lazily at the first `isready`/`go` (never while a
  search is running, because Fathom is process-global), reported with
  `info string syzygy detected: ... (SyzygyPath not set, using it)`, and then used
  exactly like an explicit path. Setting `SyzygyPath` explicitly (including to an
  empty value) disables automatic discovery for that session. A single explicit
  directory is validated the same way: corrupt table files disable probing and
  emit `info string Syzygy: corrupt tables at <path> (probing disabled)` rather
  than letting Fathom warn on stderr at probe time. An unreadable table file is
  reported as `info string Syzygy: unreadable tables at <path> (probing
  disabled)`; an empty directory is reported as `info string Syzygy: no usable
  tables at <path>`, not as corrupt.
  Syzygy path lists are sanitized first (empty components are dropped) and every
  component that contains table files is magic-validated: a corrupt component
  disables probing with the same diagnostic, while ordinary search keeps
  running. Files belonging to the standard 3-4-5 man set are additionally checked
  against a canonical size manifest; truncated or oversized tables are rejected
  as corrupt before Fathom maps them (an 80-byte stand-in for the 272-byte
  `KQvK.rtbw` previously hung the probe). Unknown table names (for example 6-man
  tables) are not size-validated. A canonically sized but zero-filled body is also
  rejected (real tables always have non-zero header/data bytes immediately
  after the magic). Installed tables are never distributed with
  Koi and never packaged into release archives.
- `SyzygyProbeLimit` 0..7 (default 7) and `SyzygyProbeDepth` 1..100 (default 1)
  gate table availability and the minimum search depth for the root probe.
- `Syzygy50MoveRule` honors the halfmove clock: WDL probes require a zero
  halfmove clock when enabled, and the root DTZ/WDL selection follows Fathom's
  rule-aware classification.
- Root probing is used only for eligible single-PV play searches; analysis mode,
  `MultiPV > 1`, ponder, `go infinite`, and `searchmoves` keep their normal
  search paths. Root probing can be disabled by `SyzygyProbeDepth` and by
  claimable/forced draw roots.
- `SyzygyInteriorDepth` 0..100 (default 0) enables experimental interior WDL
  cutoffs at or below the given remaining depth. Only decisive results (win or
  loss) apply; draw, cursed-win, and blessed-loss results never override search,
  and a cutoff still requires a zero halfmove clock when the 50-move rule is on.
  Interior probing is strength-unvalidated and inert unless a table or a test
  probe hook is installed.
- Score conversion (`syzygy_tablebase.cpp`):

| Result | Interior score | Root score | WDL permill |
| --- | --- | --- | --- |
| Win | +90,000, mate sign +1 | +90,000, no mate | 1000/0/0 |
| Loss | -90,000, mate sign -1 | -90,000, no mate | 0/0/1000 |
| Cursed win | +1, no mate | +1, no mate | 0/1000/0 |
| Blessed loss | -1, no mate | -1, no mate | 0/1000/0 |
| Draw | 0 | 0 | 0/1000/0 |

Interior mate values carry only the sign used to pick the 90,000 band; they are never advertised as mate distances (which keeps the score below `kMateThreshold`). Successful probes may add `tbhits` to `info` lines. Root wins are reported with a
decisive centipawn score and exact WDL, never as `mate 1`. No tablebase data is
bundled or required.

### 8.3 NNUE assets

See §4.4. `KOI_NNUE_PATH` is an explicit boot path; `KOI_NNUE_AUTODETECT=0`
disables discovery; `EvalFile` is the runtime override. Networks are local
assets and are not committed to the repository.

## 9. Testing and verification

### 9.1 CTest suites and labels

The test layout is `tests/unit`, `tests/integration`, `tests/python`, `tests/data`,
and `tests/support`. Every C++ harness uses `tests/support/koi_test_support.hpp`
and reports `PASS/FAIL/XFAIL/XPASS/SKIP/XFAIL-UNSEEN` plus a summary line. Selection
is available through `--filter=<substring>`, `--shard=<i>/<n>`, `KOI_TEST_FILTER`,
and `KOI_TEST_SHARD`.

| Suite group | Examples |
| --- | --- |
| Rules and state | `koi_core_tests`, `koi_rules_tests`, `native_rule_state_tests`, `perft_tests`, `koi_shadow_diff_tests` |
| Evaluation | `evaluation_architecture_tests`, `nnue_boundary_tests`, `evaluation_features_tests`, `classical_evaluator_tests` |
| Search | `koi_search_tests_1of4`..`4of4`, `search_ordering_tests`, `search_architecture_tests`, `search_policy_tests`, `search_runtime_tests`, `search_service_tests`, `static_exchange_tests`, `time_manager_tests`, `transposition_table_tests`, `completion_gate_tests`, `cli_support_tests`, `uci_controller_tests`, `koi_strength_tests`, `koi_soak_tests` |
| Process (PowerShell) | `koi_engine_process`, `koi_protocol_fuzz_process` (deterministic adversarial UCI corpus), `koi_protocol_soak_process` (Threads/Hash churn soak with an RSS bound), `koi_protocol_option_churn_process` (option changes during an active search), `koi_protocol_broken_pipe_process` (GUI-disconnect/SIGPIPE shutdown), `koi_engine_perft_responsiveness`, `koi_engine_variant_process`, `koi_engine_en_croissant_process`, `koi_engine_time_safety_process`, `koi_benchmark_process`, `koi_uci_match_process`, `koi_uci_match_clock`, `koi_stockfish_strength_option`, `cutechess_stability_diagnostics`, `cutechess_stability_smoke`, `hash_memory_stability`, `windows_ci_configuration`, `install_book_script`, `package_release_layout` |
| Python | `cli_subcommands_python`, `workflow_hygiene_python`, `test_support_python`, `koi_bot_script_python`, `fuzz_common_python`, `polyglot_python`, `build_verified_book_python`, `prepare_pages_python`, `book_audit_python`, `gigabase_extract_python`, `validate_corpus_perspective_python`, `elo_*_python`, `release_*_python`, `strength_*_python`, `nnue_*_python`, `koi_*_python`, `measurement_*_python`, `bullet_*_python`, `tune_*_python` |

Labels: `unit`, `evaluation`, `search`, `runtime`, `rules`, `integration`,
`tools`, `process`, `reliability`, `uci`, `matches`, `packaging`, `python`,
`heavy`. `ctest -L
unit -LE heavy` is the fast unit set. Search shards, `koi_strength_tests`,
`koi_engine_time_safety_process`, `koi_benchmark_process`, and
`cutechess_stability_smoke` are heavy; some declare `PROCESSORS 2` and
`koi_engine_process`/`koi_engine_perft_responsiveness` declare `RUN_SERIAL`.

The exact registered count depends on optional dependencies (`pwsh`, Python 3,
Cute Chess, `KOI_BUILD_SHADOW_DIFF`, modules). The reference Windows Release +
Python + Cute Chess configuration registers **98 tests** (`97` without
`cutechess_stability_smoke`); always treat `ctest -N` on the actual
build as authoritative.

### 9.2 Sanitizer and differential legs

| Leg | Configuration | Scope / gap |
| --- | --- | --- |
| Windows ASan | Debug, `KOI_SANITIZE=ON`, MSVC `/fsanitize=address`, dynamic CRT, no `/RTC`, no LTO | Fast subset (`-LE heavy`). |
| Linux ASan+UBSan | GCC 14, Debug (`-O1`), `KOI_SANITIZE=ON` (`-fsanitize=address,undefined -fno-omit-frame-pointer`), static runtime off, modules off | Fast unit subset (`-L unit -LE heavy`) in CI (`linux-asan-ubsan`); Clang/AppleClang presets (`linux-clang-asan`, `macos-arm64-asan`) also available locally |
| Linux TSan | GCC 14, `-fsanitize=thread -fno-omit-frame-pointer -g`, `KOI_TSAN=ON`, static runtime off, modules off | Concurrency suites: TT, search service, controller, time manager, search shards; deadlock detection is disabled due to TSan's fixed detector table |
| Shadow diff | `KOI_BUILD_SHADOW_DIFF=ON` builds `koi_shadow_diff_tests` | Compares native `Position` legality, keys, rule state, and FEN against the vendored chess-library mirror; also enabled at explicit diagnostics boundaries and completion validation |
| Windows CI | Release full suite, Debug smoke (`-LE heavy`), ASan, shadow diff, package, flake repetitions | Six independent jobs |
| Linux CI | GCC 14, Clang 18, modules-off, flake repetitions, Ubuntu 22.04 tarball, ASan+UBSan, TSan | Seven independent jobs; full CTest suite per compiler, and the tarball leg runs bounded UCI smokes with automatic and `KOI_CPU_VARIANT=generic` |

Determinism rules: `Threads=1` is the deterministic configuration; threaded tests
assert legality, coverage, completed depth, ranked MultiPV lines, and coherent
bestmove/PV rather than byte equality. Timing-sensitive cases use the retry
mechanism (`KOI_TEST_RETRIES`); known-failure and intermittent registries are
empty for the 1.2.0 gate.

### 9.3 Benchmark and verification tools

| Tool | Purpose |
| --- | --- |
| `koi-bench` | 64-position fixed-depth tactical hard gate by default; `--optional` selects the 128-position positional corpus; `--hash`, `--threads`, `--speed`, `--timed`, `--warm-hash`, `--nodes`, `--warmup`, `--repeat`, `--limit`, `--depth`, `--depth-sweep`, `--fen-file`, `--epd`, `--nnue`, `--hce`, `--profile-json`, `--report` |
| `koi-perft` | Legal-node count from `startpos` or an optional `[startpos\|fen [moves <uci\|san>...]]` at a non-negative depth (`--divide` for per-move totals and NPS; `--suite\|suite` for the 6-position CPW verification suite; `--help` for usage) |
| `koi-replay` | Replays UCI or FIDE SAN moves from `startpos`/`fen` (4- or 6-field FENs) without exposing the vendored library; reports `legal`, `result`, `termination`, final FEN (or FIDE PGN with `--pgn`) |
| `koi-eval-features` | Dump NNUE (`--nnue NET`) or clean-HCE (`--hce`) evaluations as CSV for a FEN or EPD corpus (`[--input FILE] [--output FILE] [--limit N]`) |
| `koi-nnue-fixture` | Generates NNUE fixtures (`--arch v4\|v5\|v9\|v10\|v11\|v12\|v13\|v14`) for boundary/parity tests |
| `tools/build/speed_gate.ps1` | Repeated `koi-bench --report` baseline/candidate comparison; defaults 5 runs, 2% total NPS regression, 2% row regression, rows under 20 ms excluded as timer-quantized |
| `tools/build/release_verify.ps1` | Fresh Debug and Release configure/build, full CTest/process checks, Threads 1/2/4 tactical gates, benchmark/UCI/replay/En Croissant-style artifacts under `artifacts/verification` |
| `tools/stability/uci_match.ps1` | Color-aware match harness; writes `koi-uci-match-v2` JSON + PGN with per-ply provenance |
| `tools/stability/sprt_compare.ps1` | Candidate-vs-baseline SPRT wrapper; exit 0 accept, 1 reject, 2 more games |
| `tools/measurement/elo_estimate.py` | Local anchor-ladder estimate with provenance checks |
| `tools/measurement/nnue_info.py` | Offline container inspector and payload SHA-256 verifier for `v4`/`v5`/`v6`/`v8`/`v9`/`v10`/`v11`/`v12`/`v13`/`v14` `.nnue` files |
| `tools/build/package_release.ps1` | Builds the package, manifest, archive, and checksums |

`koi-bench` default output is deterministic and CI-shaped; `--timed` adds
`elapsed_ms` and NPS, and untimed profiles report NPS as zero. Speed gates are
measurement commands, never CTest thresholds.

### 9.4 Release process

`tools/build/package_release.ps1`:

1. Requires a Release build directory containing the platform-required engine
   executables (`koi`; plus AVX2/AVX-512 siblings on Windows/Linux).
   Developer tools (`koi-bench`, `koi-replay`, `koi-perft`, `koi-eval-features`)
   and the test suite are intentionally **not** copied into release archives;
   developers build them from source.
2. Copies `LICENSE` only (no `README.md`, `INSTALL.txt`, `package.json`,
   `book/`, `nnue/`, or nested docs/licenses dirs inside the user-facing archive).
3. Bundles `book.bin` flat beside the executables (defaulting to
   `assets/book/koi.bin`) and optionally includes `koi.nnue` flat beside the
   executables (`-NnuePath`). Release packages bundle both the verified CC0 book
   and the promoted network inside the platform archive (`book.bin` and
   `koi.nnue`, auto-discovered by the engine) and must pass `-NnueGateReport`
   with an accepted strength-gate JSON whose `candidate_sha256` matches the
   network; the external manifest records `nnue_gate.report_sha256`/`decision`,
   `nnue_metadata_sha256`, and `book_sha256`. A rejected gate report makes
   packaging fail, and a network without a report is allowed only for
   tests/local inspection, never for a release. `release.yml` also uploads
   standalone `koi.nnue` alongside the archives on official releases.
4. Creates `.zip` on Windows or `.tar.gz` elsewhere plus a local `.sha256`
   sidecar for build/CI verification and `<package>.package.json` manifest
   (`koi-package-v1` with archive hash, per-file size/SHA-256,
   NNUE inclusion flags, and provenance: `GITHUB_SHA` or `git rev-parse HEAD`,
   dirty flag computed with `core.autocrlf=false`). Public GitHub Releases
   published by `release.yml` attach only the platform archives and standalone
   `koi.nnue` (omitting `.sha256`, `SHA256SUMS.txt`, and `.package.json` from
   the Releases UI, relying on GitHub's built-in asset SHA-256 digests and SLSA
   attestations); standalone networks on the `koi-nnues` pre-release likewise
   attach `.nnue` files only.

No tablebase data is packaged. Version strings in the packaging script and
manifest are `1.2.0` on this tree. Release titles use a readable product
name and version while the tag is the version alone.

## 10. Known limitations, experimental items, and deferred work

- **NNUE is the default and required boot evaluator.** The original classical
  evaluator was removed on 2026-10-28 and replaced with the clean rewrite in
  `src/koi/classical_evaluator.*` (`EvalMode=hce` / `KOI_EVALUATOR=hce`).
- **Threat-pair (`threat-pairs-v1`) networks were rejected.** The 36864-input v5
  form lost its matches (33.75% against the official net) and its export
  saturates the L1 head; the v8 halfka-only layout was later superseded by the v9 `halfka-hm-v2` architecture (`--arch v9` in `koi-nnue-fixture`).
- **Wide networks were rejected at equal time.** A 1024-wide v8 candidate scored
  48.75-49.00% against the historical 512-wide v3 official net at equal nodes but
  only 50.78% against classical at equal time, where that baseline net scored 62.50%
  (v1.1.5–v1.2.0 shipped the faster `h128` v4 net; post-1.2.0 development promoted
  the `halfka-hm-v2` 256×2 SCReLU lineage from v9 through v10 to the v11
  dual-activation residual `L1=16 → L2=32` network
  `koi-v11-hm10-h256-l16-l232-selfplay-13m-sf19.nnue`).
- **Node-limited matches cannot promote a network on their own.** Equal-node
  results can hide an evaluation-cost regression; the equal-time gate is required.
- **No strength limiting.** `UCI_LimitStrength`, `UCI_Elo`, and the former
  `StrengthMode` placeholder are not advertised or implemented.
- **No variants.** Standard chess only; Chess960 and other variants are out of
  scope.
- **`Threads>1` is nondeterministic.** Lazy SMP shares the TT and time budget; only
  `Threads=1` guarantees byte-identical search results for a fixed version.
- **Node-limited searches do not use Lazy SMP.** Single-PV node-limited searches
  use the serial driver; node-limited MultiPV searches use the root-parallel
  driver, both with exact node accounting.
- **Interior Syzygy probing is experimental and unvalidated.** It is off by
  default, only decisive WDL results apply, and no tablebase assets are bundled.
- **LMR uses a compile-time logarithmic base table plus rule adjustments.** Base
  reductions come from `kLmrBaseTable` (`floor(0.50 + ln(d)*ln(m)/2.35)` for
  quiets, `max(0, base - 1)` for captures) refined by the contextual and history
  adjustments in `SearchPolicy::dynamic_late_move`.
- **Platform feature gaps:** macOS arm64 ships no AVX2/AVX-512 siblings, uses
  vectorized NEON fused inference for v4, v9, v10, v11, v12, v13, and v14 and scalar NNUE for legacy
  formats, disables named modules in the documented build, cannot use the
  static-runtime option, and has no CUDA path. Windows requires MSVC; Linux
  requires x86-64.
- **Sanitizer coverage is partial:** CI runs ASan on Windows (`sanitizer`),
  ASan+UBSan (`linux-asan-ubsan`) and TSan (`linux-tsan`) on Linux (`KOI_SANITIZE=ON`
  also supports Clang/AppleClang locally via presets); macOS has no CI sanitizer leg.
- **Version readability.** `uci` reports `id name Koi <version>` (CMake pin) and
  `info string build <commit>`; commit-level build identity also lives in
  `--version`, benchmark JSON, and package provenance.
- **NNUE v1 containers are not accepted** by the current loader (versions 2, 3,
  4, 5, 6, 8, 9, 10, 11, 12, 13, and 14 are).
- **Test count depends on optional features:** `tests/README.md`,
  `docs/USER_GUIDE.md`, and §9.1 document 98 registered tests in the reference
  Windows Release + Python + Cute Chess configuration (`97` without
  `cutechess_stability_smoke`), while `ctest -N` is authoritative for any
  specific build tree.
