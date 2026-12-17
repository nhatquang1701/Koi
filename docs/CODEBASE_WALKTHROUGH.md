# Koi Codebase Walkthrough

This guide walks through the Koi C++26 chess engine in execution order, from CMake configuration and process boot through protocol handling, board representation, search, transposition tables, time management, evaluation, optional assets, tooling, and tests. It is written for a C++ developer opening the repository for the first time who wants to trace how the engine actually runs and modify it without violating its invariants.

For concise architectural contracts and the module map, see [System Architecture](ARCHITECTURE.md). For exact UCI wire semantics and container byte layouts, see [Engine Specification](ENGINE_SPEC.md).

---

## 1. Repository Map & Build System

### Directory Layout

| Path | Role |
| --- | --- |
| `src/` | Engine entry point (`src/main.cpp`), pre-boot CLI parser and zero-network command handlers (`src/cli_support.{hpp,cpp}`), public engine headers/sources (`src/koi/*.{hpp,cpp}`), private implementation units (`src/koi/detail/`), optional C++26 named modules (`src/koi/modules/*.ixx`), and Windows PE manifest/version templates (`src/koi/resources/`). |
| `tools/` | Standalone C++ developer binaries (`tools/engine/`), Python measurement/training/oracle tooling (`tools/measurement/`), Bullet Rust trainer and wrappers (`tools/nnue/`), verified CC0 Polyglot book builder (`tools/book/`), process/SPRT stability harnesses (`tools/stability/`), release packaging and speed gates (`tools/build/`), MkDocs staging (`tools/docs/prepare_pages.py`), CTest wrapper (`tools/test/run_tests.ps1`), and Lichess bot script (`tools/bot/koi-bot.sh`). |
| `tests/` | C++ unit tests (`tests/unit/{core,rules,evaluation,search,runtime}`), PowerShell process/integration/packaging tests (`tests/integration/{uci,tools,matches,packaging,rules,runtime}`), Python unit tests (`tests/python/`), dependency-free adversarial protocol fuzzers (`tests/python/reliability/`), test-only helpers (`tests/support/`), and checked-in fixtures (`tests/data/`). |
| `assets/` | Checked-in Stockfish-verified CC0 opening book (`assets/book/koi.bin`), bundled as `book.bin` in release archives. |
| `third_party/` | Vendored MIT libraries compiled privately into the core (`third_party/chess-library` for Polyglot/mirror compatibility and differential checks; `third_party/fathom/tbprobe.c` compiled as C++ for Syzygy probing). Local measurement oracles such as Stockfish are never packaged. |
| `.github/` | CI workflows (`windows.yml`, `linux.yml`, `macos.yml`, `docs.yml`, `release.yml`, `release-candidate-games.yml`), PR template, and issue templates. |
| `build/`, `artifacts/` | Ignored local directories for CMake build trees and measurement/packaging evidence. Neither is committed; `CMakeLists.txt` is forbidden from referencing `artifacts/`. |

### CMake Configuration, Presets, and Targets

[CMakeLists.txt](../CMakeLists.txt) requires CMake 3.31+, a 64-bit toolchain, and C++26 (`CMAKE_CXX_STANDARD 26`, `CMAKE_CXX_EXTENSIONS OFF`; MSVC uses `/std:c++latest` plus `/EHsc /permissive- /utf-8 /Zc:__cplusplus /Zc:inline /Zc:throwingNew /W4 /wd4324 /O2 /Ob3` and `/STACK:16777216`; GCC and Clang use `-Wall -Wextra`, with `third_party/` marked `SYSTEM PRIVATE` and vendored Fathom warnings suppressed). Supported compilers are MSVC x64 on Windows, GCC 14+ or Clang 18+ on Linux x86-64, and AppleClang 18+ or Homebrew LLVM Clang 18+ on macOS arm64.

Standard configurations and one-command `workflowPresets` (`cmake --workflow --preset <name>`) live in [CMakePresets.json](../CMakePresets.json):

- **Windows x64:** `windows-release`, `windows-debug`, `windows-asan`, `windows-shadow-diff`
- **Linux x86-64:** `linux-gcc-release`, `linux-clang-release`, `linux-gcc-asan`, `linux-gcc-tsan`, `linux-clang-asan`
- **macOS arm64:** `macos-arm64-release`, `macos-arm64-debug`, `macos-arm64-asan`

Core libraries and executables are structured to keep tooling and test-only code out of the shipping engine:

- `koi_cpu_features` (`OBJECT` library, `src/koi/cpu_features.cpp`): always compiled for the baseline ISA so any binary can safely probe host CPUID/XGETBV before running vector instructions.
- `koi_core_generic`: baseline static library (`KOI_CORE_SOURCES` + `third_party/fathom/tbprobe.c` + `koi_cpu_features`) with `TB_NO_HW_POP_COUNT` so Fathom avoids unconditional hardware `POPCNT` on older CPUs. Links into `koi` (`koi.exe`).
- `koi_core`: Release AVX2 + BMI2 (`KOI_PEXT_ATTACKS=1`) on x86-64, or baseline on arm64. Links into `koi-avx2`, all developer tools (`koi-bench`, `koi-perft`, `koi-replay`, `koi-eval-features`, `koi-nnue-fixture`), and all C++ unit tests.
- `koi_core_avx512`: Release x86-64-v4 (`F/BW/CD/DQ/VL` + BMI2 `PEXT`). Links into `koi-avx512`.
- `koi_strength_suite` (`src/koi/strength_suite.cpp`): 64-position tactical/positional benchmark fixtures, kept outside `koi_core` and linked only by `koi-bench` and `koi_strength_tests`.
- `koi_material_evaluator_test_support` (`tests/support/uci_controller_test_constructor.cpp`, `tests/support/nnue_synthetic.cpp`): synthetic NNUE generators and lightweight test controller constructors, never linked into shipping engine binaries.

On GCC and Clang x86-64, static initializers in `koi-avx2` and `koi-avx512` can be auto-vectorized by the compiler before `main()` starts. `CMakeLists.txt` therefore compiles `src/koi/cpu_variant_guard.cpp` as baseline `OBJECT` libraries (`koi_cpu_guard_avx2`, `koi_cpu_guard_avx512`) with `__attribute__((constructor(101)))` so an unsupported host exits cleanly with code `3` instead of raising `SIGILL`.

### Key Build Options

| Option | Default | Behavior |
| --- | --- | --- |
| `KOI_PEXT_ATTACKS` | `ON` | Enables `_pext_u64` slider attack tables (`-mbmi2` on GCC/Clang) in x86-64 AVX2/AVX-512 Release cores. Baseline `koi` and arm64 always use Fancy Magic Bitboards / ray tables. |
| `KOI_PGO` | `OFF` | `OFF`, `generate`, or `use` (cannot combine with sanitizers). Manages `/GL` + `/LTCG:PGI` / `/USEPROFILE` on MSVC, `-fprofile-instr-generate/use` + `KOI_PGO_PROFILE_FILE` (`.profdata`) on Clang, and `-fprofile-generate/use` + `-fprofile-correction` on GCC. |
| `KOI_SANITIZE` | `OFF` | Enables ASan (dynamic CRT, no `/RTC1`, no LTO on MSVC; `-fsanitize=address,undefined` on GCC/Clang). |
| `KOI_WARNINGS_AS_ERRORS` | `OFF` | Promotes compiler warnings to errors (`/WX` on MSVC, `-Werror` on GCC/Clang; vendored Fathom stays warning-suppressed). Enabled across Windows, Linux (except `linux-tsan`), and macOS CI jobs. |
| `KOI_TSAN` | `OFF` | Disables Release IPO/LTO for Linux GCC ThreadSanitizer builds (`CMAKE_CXX_FLAGS=-fsanitize=thread ...`). |
| `KOI_STATIC_RUNTIME` | `ON` on Linux Release; `OFF` elsewhere | Links `-static-libstdc++ -static-libgcc` for portable Linux tarballs. Disallowed on macOS and non-MSVC sanitizer builds. |
| `KOI_BUILD_MODULES` | Auto (`ON` on MSVC, GCC 14+, Clang 18+; `OFF` on AppleClang) | Compiles the optional C++26 named-module interface in `src/koi/modules/` (`types.ixx`, `position.ixx`, `eval.ixx`, `tablebase.ixx`, `search.ixx`, `runtime.ixx`, aggregate `koi.ixx`) and registers `koi_module_tests`. Engine `.cpp` files never import these modules, so `-DKOI_BUILD_MODULES=OFF` is always supported. |
| `KOI_BUILD_SHADOW_DIFF` | `OFF` | Builds `koi_shadow_diff_tests` (`tests/integration/rules/native_shadow_diff_tests.cpp`) comparing native rules against `third_party/chess-library`. |

Windows release binaries additionally enable Control Flow Guard (`/guard:cf`, `/GUARD:CF`), `/CETCOMPAT`, `/DYNAMICBASE`, `/HIGHENTROPYVA`, `/NXCOMPAT`, `/PDBALTPATH:%_PDB%`, and embed an `asInvoker` + `longPathAware` + UTF-8 `activeCodePage` application manifest (`src/koi/resources/koi_engine.manifest` via `koi_configure_windows_manifest` on all engine and CLI binaries, plus PE `VERSIONINFO` via `koi_configure_shipping_metadata` on the shipping engine flavors). Environment lookups use UTF-16 `_wdupenv_s` / `_wputenv_s` on Windows (`src/koi/detail/env_var.hpp`) so Unicode paths round-trip cleanly across CLI arguments, environment variables, CPU-selector re-exec, opening books, and Syzygy tablebases.

---

## 2. Process Boot & CLI Layer

Execution starts in `src/main.cpp` and follows a strict sequence so CPU variant re-execution, zero-network diagnostics, and boot-time NNUE discovery never interfere with each other:

```mermaid
flowchart TD
    Main["main() in src/main.cpp"] --> Signal["POSIX SIGPIPE ignore + Linux 16 MiB thread stack"]
    Signal --> Guard["Compile-time ISA gate (AVX2/AVX-512 exit 3)"]
    Guard --> Parse["koi::cli::parse_cli_options()"]
    Parse -->|version / help / --engine-json / error| EarlyExit["Print and return 0 or 2"]
    Parse --> Selector["koi::run_cpu_selector() (baseline x86-64 only)"]
    Selector -->|re-exec sibling| Sibling["Launch koi-avx512 or koi-avx2 via env forwarding"]
    Selector -->|continue in place| ClearEnv["clear_cli_forwarding_environment()"]
    ClearEnv --> ZeroNet["run_zero_network_cli_command()"]
    ZeroNet -->|compiler, nnue, d, fen, epd, key, moves, history, pgn, flip, book, tb, see, perft| Done["Print and exit"]
    ZeroNet -->|needs evaluator| EvalBoot["resolve_boot_nnue_path() or KOI_EVALUATOR=hce"]
    EvalBoot -->|missing or invalid NNUE| Exit4["Diagnostic on stderr, return 4"]
    EvalBoot --> Service["SearchService(evaluator, {}, 1 MB) + UciController"]
    Service --> Dispatch["run_bench / run_speedtest / run_eval / run_options / run()"]
```

### Step-by-Step Boot Trace

1. **OS hardening (`src/main.cpp:54-62`):** On POSIX, `std::signal(SIGPIPE, SIG_IGN)` prevents a crashed GUI closing `stdout` from killing the engine with `SIGPIPE`. On Linux glibc, `configure_worker_stack()` calls `pthread_setattr_default_np` to raise worker thread stacks to 16 MiB (Windows sets `/STACK:16777216` at link time; macOS uses `koi::detail::WorkerThread` in `src/koi/detail/thread_stack.hpp` with an explicit 64 MiB stack).
2. **Variant self-check (`src/main.cpp:63-74`):** Release `koi-avx512` and `koi-avx2` binaries verify `koi::cpu_supports_avx512()` / `koi::cpu_supports_avx2()` and return exit code `3` if launched directly on an incompatible CPU.
3. **Pre-selector CLI parsing (`src/cli_support.cpp`):** `parse_cli_options()` runs *before* `run_cpu_selector()` because selector re-execution strips `argv`. Immediate metadata queries (`version`, `help`, `--engine-json`) answer directly for the entry executable. Every deferred flag (`--hash`, `--threads`, `--protocol`, `--hce`, `--nnue`, `--book`, `--syzygy`, `-c`/`--cmd`) and subcommand (`bench`, `speedtest`, `eval`, `options`, `perft`, `d`, `fen`, `epd`, `key`, `moves`, `history`, `pgn`, `flip`, `book`, `tb`, `see`, `compiler`, `nnue`) is mirrored into `KOI_*` environment variables so the re-execed sibling receives identical options.
4. **Silent x86-64 CPU dispatch (`src/koi/cpu_variant_selector.cpp`, `src/koi/cpu_variant.cpp`, `src/koi/cpu_features.cpp`):**
   - `cpu_features.cpp` caches CPUID/XGETBV once per process (`static const bool`), avoiding per-node serializing CPUID instructions.
   - `vendor_has_fast_pext()` returns `true` for Intel CPUs with BMI2 and AMD CPUs with family `>= 0x19` (Zen 3 and newer). Pre-Zen3 AMD chips have microcoded `PEXT` and stay on the baseline Fancy Magic binary unless explicitly overridden with `KOI_CPU_VARIANT=generic|avx2|avx512`.
   - `choose_cpu_variant()` prefers `koi-avx512` then `koi-avx2` when the sibling file exists beside the current executable, the host supports the ISA, and `fast_pext` holds.
   - On Windows, `launch_variant()` starts the sibling via `CreateProcessW` with `CREATE_SUSPENDED` (plus `CREATE_NO_WINDOW` when headless), duplicates standard handles, attaches a `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` job object so killing `koi.exe` never orphans the sibling, resumes it, waits, and forwards its exit code. On POSIX, `execv()` replaces the process image in place.
5. **Zero-network subcommands (`src/cli_support.cpp:980-1018`):** After `clear_cli_forwarding_environment()` wipes the 35 forwarding variables, `run_zero_network_cli_command()` serves inspection and verification commands (`compiler`, `nnue`, `d`, `fen`, `epd`, `key`, `moves [--san]`, `history`, `pgn`, `flip`, `book`, `tb`, `see`, `perft`) without loading an NNUE network.
6. **Boot evaluator resolution (`src/cli_support.cpp:212-234`, `src/main.cpp:115-144`):**
   - If `KOI_EVALUATOR=hce` or `classical` (set directly or via `--hce`), Koi boots `koi::ClassicalEvaluator` with no network file.
   - Otherwise `resolve_boot_nnue_path()` checks, in order: explicit override, `KOI_NNUE_PATH`, `discover_nnue_network(engine_directory)`, and `discover_nnue_network(current_path)` (`koi.nnue`, then `nnue/koi.nnue`, then a unique `*.nnue` file; disabled when `KOI_NNUE_AUTODETECT=0`).
   - Missing or corrupt networks fail closed with a stderr diagnostic and exit code `4`.
7. **Service & controller bootstrap (`src/main.cpp:145-188`):** Koi constructs `SearchService(selection.evaluator, {}, 1)` with a 1 MB bootstrap table so a GUI can deliver `setoption name Hash` before a 512 MB allocation occurs (`UciController` materializes the configured default at `isready` or first search). Repeatable `-c`/`--cmd` scripts are assembled by `build_command_batch_script()`, which appends `wait\nquit\n` unless the script already ends with `quit`/`bye`. Finally `main()` hands control to `UciController::run_bench`, `run_speedtest`, `run_eval`, `run_options`, or the main `run()` loop.

---

## 3. Protocol & Request Lifecycle

### Controller, Parser, and Option Catalog

`UciController` (`src/koi/uci_controller.{hpp,cpp}`) owns the live board state (`position_`, `position_origin_`, `position_moves_`), option values, asset adapters (`OpeningBook`, forward-declared `SyzygyTablebase`), the active `SearchHandle`, and `detail::DebugLog`. It tracks a five-state machine: `Idle`, `Searching`, `Pondering`, `Stopping`, and `ShuttingDown`.

Key design rules enforced at this layer:

- **Protocol purity:** `UciController` is the *sole* component allowed to emit protocol literals (`"bestmove "`, `"uciok"`, `"readyok"`, `"info string"`). Search, board, evaluation, and `detail/uci_support.*` never write to `stdout`.
- **Bounded input & zero-copy parsing:** Incoming lines are read with a 1 MiB cap (`koi::uci::kMaximumProtocolLineBytes`). Command parsing and formatting are split across `src/koi/detail/uci_support.{hpp,cpp}` (tokenizers, UCI/XBoard/`go`/position/EPD parsers, perft suite), `src/koi/detail/uci_formatting.cpp` (board/key/moves/book/TB/eval/nnue/options/bench/compiler/EPD formatters), `src/koi/detail/uci_san_debug.cpp` (FIDE SAN/PGN codec and JSON debug builders), and `src/koi/detail/uci_format_helpers.hpp` (shared `<charconv>` helpers). `src/koi/` forbids `<sstream>` and `<iomanip>`, `src/` and `tools/engine/` forbid locale-sensitive `<cctype>` and raw `std::getenv` (environment reads go through `src/koi/detail/env_var.hpp`), and CLI tools share `src/koi/detail/cli_flag.hpp`.
- **Single option catalog:** `src/koi/detail/uci_option_table.hpp` defines `kUciOptions` (28 `UciOptionDescriptor` entries: 26 advertised options plus internal `Debug` and `DebugFile`), validated at compile time via `static_assert(uci_option_catalog_valid())`. Shared bounds (`kMaximumMultiPv`, `kMaximumMoveOverheadMs`, `kMinimumSlowMoverPercent`, `kMaximumSlowMoverPercent`) are imported from `detail/search_constants.hpp` so handshake output, `setoption` clamping, and `SearchService` normalization cannot drift.
- **Multi-protocol support:** `ProtocolMode` supports `uci` and `xboard` (CECP v2). XBoard command dispatch and parsing helpers in `detail/uci_support.*` map incoming CECP commands onto the same `SearchLimits` and `SearchService` pipeline.

### Search Lifecycle, Cancellation, and Exactly-Once Completion

```mermaid
sequenceDiagram
    participant GUI as GUI / stdin
    participant UCI as UciController
    participant SVC as SearchService
    participant SES as detail::SearchSession
    participant RUN as detail::SearchRunner
    participant GATE as CompletionGate

    GUI->>UCI: position ... / go ...
    UCI->>UCI: stop_active_search() + begin_generation()
    UCI->>UCI: probe OpeningBook (unless skip_book/analyze)
    UCI->>SVC: start(root, limits, sink, options)
    SVC->>SES: construct immutable SearchSession + launch WorkerThread
    SVC-->>UCI: return RAII SearchHandle
    SES->>RUN: SearchRunner::run()
    RUN-->>UCI: sink.on_info(SearchInfo) [guarded by generation]
    RUN->>SES: publish_completion(sink, SearchResult)
    SES->>SES: CompletionOnce::try_claim()
    SES-->>UCI: sink.on_complete(SearchResult)
    UCI->>GATE: CompletionGate::validate(root, limits, expected, candidate)
    GATE-->>UCI: emit / fallback / suppress_stale / quarantine
    UCI-->>GUI: bestmove <uci> [ponder <uci>]
```

- **`SearchService` (`src/koi/search_service.{hpp,cpp}`):** Move-only public embedding facade holding `config_mutex`, `evaluator`, `TranspositionTable`, and `evaluator_mutex` (used only for non-concurrent custom evaluators; both `NnueEvaluator` and `ClassicalEvaluator` advertise concurrent evaluation). `start()` clamps `SearchOptions`, snapshots the current `evaluator`, optionally calls `table->try_set_size_mb()`, creates a `detail::SearchSession`, and launches `SearchRunner::run()` on a `WorkerThread`.
- **`SearchHandle` & `detail::SearchSession` (`src/koi/detail/search_session.{hpp,cpp}`):** `SearchSession` freezes `root_`, `limits_`, `options_`, and `SearchRequestIdentity` (carrying the controller's monotonic `generation`). `SearchHandle` is RAII: destroying or move-assigning it calls `stop()` and `wait()`. For timed searches and `ponderhit` conversions, `request_stop_after()` arms a session-owned `std::jthread` watchdog timer. `request_ponderhit()` records a `PonderhitConversion` that the runner consumes at the top of the next iteration to re-arm `TimeManager` in place without restarting the search.
- **`CompletionOnce` & `CompletionGate` (`src/koi/completion_gate.{hpp,cpp}`):** Both `SearchSession` and `UciController` guard completion with `CompletionOnce::try_claim()` (atomic compare-exchange) so a search can never emit two `bestmove` lines. Before writing `bestmove`, `CompletionGate::validate()` checks generation match, native legality, `searchmoves` containment, PV legality, and ponder-move legality. If a stale generation finishes after an option change or `stop_and_suppress_active_search()`, the disposition is `suppress_stale`; if a legal fallback is needed, `CompletionGate` selects a validated legal move rather than emitting an illegal move.
- **Debug logging:** `src/koi/detail/debug_log.{hpp,cpp}` sits behind a forward-declared `std::unique_ptr<detail::DebugLog>` so `<fstream>` never leaks into `uci_controller.hpp`, writing best-effort rotating JSON-lines events when `Debug=true`.

---

## 4. Board State, Rules & Move Generation

### Native Authority: `Position` and Attack Tables

`Position` (`src/koi/position.{hpp,cpp}`) is the production authority for board state, legality, incremental keys, and FIDE draw rules. It maintains both a 64-square mailbox (`board_squares()`) and 12 piece bitboards (`piece_bitboards()`, `occupied_squares()`), keeping them synchronized across `make_move` / `make_generated_move` / `unmake_move` and `make_null_move` / `unmake_null_move`.

- **Attack tables (`src/koi/detail/attack_tables.{hpp,cpp}`):** `kFixedAttackTables` precomputes knight, king, pawn, directional ray, `line_mask(sq1, sq2)`, and `between_mask(sq1, sq2)` bitboards. Sliding attacks (`bishop_attacks`, `rook_attacks`, `queen_attacks`) answer in O(1) using Fancy Magic Bitboards on baseline/arm64 builds and BMI2 `_pext_u64` lookup tables when `KOI_PEXT_ATTACKS=1` is compiled into x86-64 AVX2/AVX-512 variants.
- **Pin-legal and staged generation:** Move generation computes checkers and pinned pieces directly from bitboards, offering specialized entry points for search hot paths:
  - `legal_moves_into(span<Move>)` and `has_legal_move()` / `count_legal_moves_up_to(limit)`
  - `legal_tactical_only_search_metadata_into(MoveMetadataList&)` followed lazily by `append_quiet_search_metadata_into(MoveMetadataList&)` so cutoffs on TT moves or good captures avoid generating quiet moves altogether
  - `legal_tactical_search_metadata_into(MoveMetadataList&, include_quiet_checks, known_has_legal_move)` for quiescence
- **Compact snapshots:** To avoid repeated cross-TU PIMPL calls at every node, `Position` returns packed snapshots: `NodeEntrySnapshot` (24 bytes, `static_assert(sizeof == 24)`) and `QuiescenceSnapshot` (16 bytes, returned in two registers), bundling `position_key`, `piece_bitboards*`, `halfmove_clock`, `side_to_move`, `draw_status`, `piece_count`, `in_check`, `has_quick_legal_move`, `repetition_history_suppressed`, and `repetition_sensitive`.
- **Incremental keys & FIDE draws:** `position_key()` tracks Zobrist board/side/castling/EP state; `pawn_key()` hashes only the two pawn bitboards; `repetition_history_fingerprint()` tracks reversible ancestors since the last irreversible move; `repetition_history_suppressed()` flags speculative null-move subtrees so artificial null branches cannot claim legal draws or share TT entries with real lines. `DrawStatus` distinguishes claimable draws (`claimable_threefold`, `claimable_fifty_move` — where search keeps a zero-valued option while still searching legal moves) from forced terminal draws (`automatic_fivefold`, `automatic_seventy_five_move`, `dead_position`).

### Facade, Mirror Detachment, FEN Validation, Perft, and SEE

- **`GameState` (`src/koi/game_state.{hpp,cpp}`, `src/koi/detail/game_state_impl.hpp`, `src/koi/detail/polyglot_key.{hpp,cpp}`):** Public value wrapper around `std::unique_ptr<GameState::Impl>`, which holds `Position native_position`, `detail::CompatibilityMirror compatibility_mirror` (wrapping `third_party/chess-library` for consistency diagnostics via `src/koi/detail/consistency.cpp`), lazy `detail::FeatureState`, and cached `detail::NativeCheckProbe` (`src/koi/detail/native_check_probe.hpp`), while delegating standard 64-bit Polyglot opening-book hashing directly to `detail::compute_polyglot_key()`.
- **Mirror detachment during search:** `SearchRunner::run_impl()` calls `root.detach_mirror()` once before starting search. Setting `mirror_tracking = false` is inherited on every `GameState` copy, eliminating all `chess-library` board updates and copies inside the search tree while public UCI/book consumers keep mirror tracking active.
- **Allocation-free move lists:** `MoveMetadataList` (`src/koi/game_state.hpp`) wraps `detail::NoInitArray<MoveMetadata, 256>` (`src/koi/detail/no_init_array.hpp`) so allocating a per-node move list avoids zero-initializing ~10 KiB of unused slots. Each `MoveMetadata` carries a `position_key` and internal `validation_token` so `make_search_move` can execute trusted generator output without re-running full legality scans.
- **FEN validation (`src/koi/detail/fen_validation.{hpp,cpp}`):** Stateless syntax and legality validation (8 ranks, one king per side, kings not adjacent, pawns not on rank 1/8, valid castling/EP consistency, bounded clocks) runs before constructing `Position` or the compatibility mirror.
- **Perft & Static Exchange Evaluation:** `src/koi/perft.{hpp,cpp}` implements bulk-counting, stack-buffered, mirror-detached perft (plus `std::stop_token` cancellation for interactive `perft`). `src/koi/static_exchange.cpp` delegates to `GameState::direct_static_exchange_gain()`, which runs a zero-copy bitboard SEE swap loop on `ExchangeSnapshot` using the centralized material table in `src/koi/piece_values.hpp` (`P=100, N=320, B=330, R=500, Q=900, K=20000`).

---

## 5. End-to-End Search Trace

Follow a single `position ...` + `go ...` from `SearchRunner::run_impl()` (`src/koi/detail/search_runner.cpp`) down into `SearchContext::negamax()` (`src/koi/detail/search_context.cpp`) and `quiescence()`.

### Root Setup & Driver Dispatch (`detail/search_runner.cpp`)

1. **Root preparation:** `run_impl()` detaches the compatibility mirror (`root.detach_mirror()`), builds `SearchTableAccess`, runs `prepare_root_timing_context()`, applies any `searchmoves` filter (`filter_root_search_moves()`), advances the TT replacement epoch (`table_access.new_generation()`), initializes `TimeManager`, arms the session watchdog (`arm_session_watchdog()`), probes root Syzygy tablebases (`probe_tablebase_root()`), and classifies short-search budget rules (`classify_short_search_budget()`).
2. **Backend selection:**
   - **Terminal or root tablebase hit:** Immediate result publication.
   - **Serial / Lazy SMP (`run_serial_driver`):** Used whenever `Threads == 1` or when Lazy SMP is eligible (`Threads > 1`, `MultiPV == 1`, no node limit, not ultra-short `< 25 ms`, not a root draw, `>= 2` legal moves). With `Threads == 1`, `table_access.set_exclusive(true)` pins the TT storage once with zero per-node atomics. With Lazy SMP, `LazySmpPool` (`src/koi/detail/search_worker_pools.hpp`) spawns `Threads - 1` helpers, each with its own `SearchContext`, `SearchOrderingTables`, and `NnueWorker`, sharing only the TT (via `ScopedSessionPin` + periodic `refresh_pin_if_resized()`) and `TimeManager`. Helpers follow staggered depth offsets (`kSkipSize`/`kSkipPhase`) relative to `main_depth_`, use asymmetric aspiration windows, and publish monotonic live node/qnode/tbhit/seldepth deltas into the main thread's `info` stream.
   - **Root-parallel (`run_parallel_driver`):** Used for `MultiPV > 1`, node-limited multi-thread searches, or root-draw/short multi-thread cases. `RootWorkerPool` distributes individual root moves across workers and ranks completed `RootLine` records via `RootCoordinator::rank()` (`src/koi/detail/root_coordinator.{hpp,cpp}`).
3. **Iterative deepening & aspiration windows:** Both drivers deepen from `depth = 1` up to `maximum_depth` (max `64`), consuming any pending `ponderhit` conversion at the top of each iteration. Starting at `depth >= 4` (`kAspirationMinimumDepth`), single-PV searches use dynamic aspiration windows via `SearchPolicy::begin_aspiration()` and `step_aspiration()` (`src/koi/detail/search_policy.hpp`): initial half-window `delta = 15 + min(64, mean_squared_score / 2500)`, widening by `delta + delta / 3 + 4` on fail-low (pulling `beta` to midpoint) or fail-high (with depth backoff in helper/serial retries), falling back to `[-kInfinity, +kInfinity]` after `5` retries or `delta >= 500`.

### Negamax Node Pipeline (`detail/search_context.cpp`)

```mermaid
flowchart TD
    Entry["negamax(depth, alpha, beta, ply)"] --> Base{"depth <= 0 or ply >= 126?"}
    Base -->|yes| QSearch["quiescence()"]
    Base -->|no| NodeInfo["count_node + search_node_info + TT prefetch"]
    NodeInfo --> Term["Terminal / forced draw / mate distance pruning"]
    Term --> TTProbe["TT probe -> tt_move, non-PV cutoffs, tt_pv"]
    TTProbe --> Eval["Static eval (TT eval reuse or NNUE + 6-table corrhist)"]
    Eval --> Hindsight["improving / opponent_worsening + LMR hindsight depth"]
    Hindsight --> Razor["Depth-1 razoring (qsearch probe)"]
    Razor --> TB["Optional interior Syzygy WDL probe"]
    TB --> NMP["Dynamic Null-Move Pruning (+ verification if d >= 16 or sparse)"]
    NMP --> RFP["Reverse Futility Pruning (d 1..18, blended beta/eval)"]
    RFP --> IIR["Internal Iterative Reduction (missing or stale TT)"]
    IIR --> ProbCut["Two-stage ProbCut + soft TT-ProbCut"]
    ProbCut --> IID["PV True IID (d >= 6, missing/weak TT)"]
    IID --> Loop["Staged SearchMovePicker move loop"]
    Loop --> HistStore["Deferred quiet/capture/parent history + corrhist + TT store"]
```

Inside the move loop (`search_context.cpp:1972-2614`), candidates pass through:

1. **Lazy TT move fast-path:** On interior non-excluded nodes with a `tt_move`, `try_legal_search_move_metadata()` validates and searches the TT move *before* generating any other moves. If it cuts off, neither tactical nor quiet move generation runs.
2. **Staged `SearchMovePicker` (`src/koi/detail/search_ordering.hpp`, `src/koi/search_ordering.cpp`):**
   - Modes: `main` (`tt -> good_captures -> good_quiets -> bad_captures -> bad_quiets`), `evasion` (`tt -> evasions`), and `quiescence` (`tt -> good_captures -> quiet_checks`).
   - Tactical moves are generated first (`legal_tactical_only_search_moves_with_metadata`); quiet moves are appended lazily only if captures fail to cut off (`prepare_main_quiets_deferred`).
   - Candidates pack into 64-bit ascending keys (`[63..32]` inverted signed priority, `[31..9]` deterministic `move_tie_break_key`, `[8..0]` source index). The first 6 picks per stage use partial selection (`kIncrementalPickPrefix = 6`); only if a node exhausts those 6 does `sort_stage_tail()` sort the rest.
3. **Per-move pruning and extensions (governed by `detail/search_constants.hpp` & `detail/search_policy.hpp`):**
   - **Late Move Pruning (LMP):** On non-PV, non-check interior nodes with non-pawn material, once `move_number >= (3 + depth^2) / (improving ? 1 : 2)`, `picker->skip_quiet_moves()` drops remaining quiets.
   - **Singular extension & Multi-Cut (`depth >= 8`):** For a valid `lower`/`exact` TT move (`tt_depth >= depth - 3`), runs an excluded search at `singular_depth = (depth - 1) / 2` around `singular_beta = tt_score - (192 + 64 * (tt_pv && !pv)) * depth / 64`. If all alternatives fail low, the TT move extends by `+1` (or `+2` on non-PV nodes when `excluded_score < singular_beta - 20` with at least 2 budget remaining, capped at `kMaximumSingularExtensionsPerPath = 4`); if an alternative beats `beta` at a non-PV node, Multi-Cut returns immediately; otherwise non-PV nodes with `tt_score >= beta || cut_node` apply a `-1` negative singular extension marked selective.
   - **Capture futility & SEE pruning:** Non-PV, non-check captures whose `pre_lmr_depth < 8` can prune on `static_eval + 234 + 247 * pre_lmr_depth + piece_value(victim) + cap_hist / 32 <= alpha` or when `alpha >= 0` and `see_score < -(177 * depth + cap_hist / 128)`.
   - **Pre-make quiet child futility & quiet SEE pruning:** Interior non-checking quiets compute `pre_lmr_depth` before `make_observed()` and prune without touching the board when `pre_lmr_depth < 12` and `static_eval + 96 + 71 * pre_lmr_depth <= alpha` (plus depth-1 phase-rich quiet futility `80 + 60 * depth`), or when `pre_lmr_depth <= 6` and pin-free thresholded `quiet_see_ge()` falls below `-20 * max(1, pre_lmr_depth)^2` (`best_score > -kMateThreshold`, non-king, non-repetition, non-excluded).
   - **LMR (`SearchPolicy::dynamic_late_move`):** Applies a compile-time logarithmic base reduction table (`kLmrBaseTable[d][m] = floor(0.50 + ln(d)*ln(m)/2.35)` for quiets, `max(0, base - 1)` for captures) adjusted by `cut_node`, `tt_pv`, `improving`, `pv_node`, `has_tt_move`, child `cutoff_count` / `prior_fail_high`, quiet history (moves `>= 4096` are excluded), continuation history, and capture history. Root quiets also check king-zone pressure and forcing-quiet targets before reducing.
   - **PVS scout & verification:** Move 0 searches full window `[-beta, -alpha]`. Later moves search a zero window `[-alpha - 1, -alpha]` at `child_depth`; reduced moves that beat `alpha` verify at `authoritative_child_depth`, and unreduced scouts in `(alpha, beta)` re-search full window.
4. **Provenance, deferred history, and TT store:**
   - Koi explicitly tracks `path_selective_bound`, `path_lower_bound`, and `path_repetition_sensitive` across every recursive call so selective estimates (RFP, NMP, Multi-Cut, unverified LMR, repetition-tainted paths) cannot masquerade as authoritative nominal-depth proofs or poison the TT.
   - History updates are deferred until node completion so an overtaken move receives a malus instead of retaining an earlier bonus. `SearchOrderingTables` (`src/koi/detail/search_ordering_tables.{hpp,cpp}`) maintains per-worker killers (128 plies x 2), countermoves (proven at confidence `>= 49`), main quiet history (`64 x 64`), piece-to history (`7 x 64`), low-ply history (`5` plies), pawn history (`32K`), zero-prior collision-free piece-to continuation history (`[2][2][384][384]` with dedicated 1-ply opponent response and 2/4/6-ply own follow-up rows weighted `1, 1/2, 1/4`, plus a legacy 16K hashed fallback when piece metadata is unavailable), capture history (`7 x 64 x 7`), all on a `[-16384, +16384]` gravity scale, plus parent-move fail-low / refutation feedback. `SearchService` retains bounded thread-safe `SearchOrderingPool` and `EvaluatorWorkerPool` caches across consecutive moves in a game (capped at 64 slots and trimmed to active `Threads`) so serial, Lazy SMP, and root-parallel workers reuse learned move-ordering/correction histories and warm `NnueWorker` Finny caches (clearing ply-local killers, low-ply history, and incremental stack slots between moves, and discarding pooled state via epoch guards on `ucinewgame` / `Clear Hash`, plus `set_evaluator()` for the worker pool).
   - Static evaluation correction history tracks 6 tables (pawn `16K`, material `8K`, king `8K`, minor `16K`, major `16K`, continuation `16K`) combined as `(2*pawn + 2*minor + 2*major + material + king + continuation) / 8`, clamped to `[-192, +192]` and updated only on quiet best moves consistent with the returned bound.

### Quiescence Search & Emergency Short-Search Fallbacks

- **`SearchContext::quiescence()` (`src/koi/detail/search_context.cpp`):** Handles terminal/draw checks, stand-pat evaluation (when not in check), qsearch TT probe/store, tactical captures/promotions plus quiet checks up to `kMaximumQuiescenceCheckDepth = 2`, and `SearchPolicy::quiescence_capture()` (`kQuiescenceSeeThreshold = -74`, `kQuiescenceDeltaMargin = 100`). Safety horizon is capped at `kMaximumQuiescenceSafetyDepth = 16`.
- **Shallow root confirmations & emergency short-search fallbacks (`src/koi/detail/root_confirmation.{hpp,cpp}`, `src/koi/detail/root_fallback.{hpp,cpp}`):** Kept cleanly outside `search_runner.cpp`, `run_shallow_root_confirmations()` runs bounded selective depth 1–2 confirmation passes after shallow serial iterations, while `OverdueFallbackCache` and its bounded one/two-ply forcing-reply and king-escape scanners protect very short timed searches (`150–300 ms`) that get interrupted before completing depth 1, ensuring Koi still avoids obvious hanging captures or exposed king escapes.

---

## 6. Transposition Table & Time Management

### Transposition Table (`transposition_table.*`, `hash_types.hpp`, `detail/search_table_access.hpp`)

- **Cache-friendly lockless layout:** The public `TranspositionEntry` value struct is 24 bytes (`static_assert(sizeof == 24)`), while each physical `AtomicSlot` packs into exactly 16 bytes (`static_assert(sizeof == 16)`) inside `alignas(64)` 4-entry clusters (64 bytes — one cache line, 65,536 entries per MiB). `AtomicSlot` holds two relaxed `std::atomic<uint64_t>` words:
  - `word1`: 16-bit unadjusted static `eval` (`kNoEvaluation = -32768`), 8-bit `depth`, 8-bit `generation`, 8-bit `clear_epoch`, 16-bit packed `Move`, 2-bit `bound`, occupied bit, `pv` bit, and a 4-bit key-tag fast-reject slice (`15/16` occupied misses reject without touching `word0`)
  - `word0 = (score21 | (tag43 << 21)) ^ (word1 ^ std::rotl(word1, 21))`: 21-bit signed score + 43-bit upper key-tag slice XORed with rotated `word1` so any torn bit across all 64 bits of `word1` invalidates the 47-bit mixed key verification tag (combining with the cluster index for 61–72 effective key bits).
- **Segmented allocation & OS caps:** Storage allocates in 32 MiB segments (`1–4096 MB`), respecting OS physical/commit memory snapshots (`GlobalMemoryStatusEx` on Windows, `sysinfo` on Linux, Mach `vm_statistics64` on macOS) and injectable `HashMemoryPolicy` test seams defined in `src/koi/hash_types.hpp`.
- **Generations, logical clear, and mate normalization:** `clear()` increments `clear_epoch` to invalidate the table in O(1) without sweeping gigabytes of RAM; `new_generation()` advances the replacement epoch once per search; `hashfull_permill()` samples 1000 slots in O(1). Mate scores (`|score| >= 99000`) are stored ply-relative (`score_for_storage` / `score_for_probe`) so mates remain accurate across transpositions at different plies.
- **Search key domain (`detail/search_table_access.hpp`):** `search_transposition_key()` mixes `position_key` with `halfmove_clock >= 80 ? halfmove_clock : 0` (maximizing TT reuse before move 40 while preserving 50/75-move accuracy near the draw boundary) and XORs a domain separator when `repetition_history_suppressed` is set.
- **Hazard pointers & deferred reclamation:** Readers acquire a slot from a 1024-slot thread-lifetime hazard pool (`Lease`), with a mutex-protected `shared_ptr` fallback if exhausted. `SearchTableAccess` eliminates per-node barriers via two pinning modes:
  - `set_exclusive(true)` (1-thread search): pins `Storage*` once for the session (`probe_exclusive`/`store_exclusive` execute zero atomics in steady state).
  - `set_session_pin(true)` (Lazy SMP / root-parallel): pins a hazard slot per worker and refreshes cleanly via `refresh_pin_if_resized()` if a resize occurs.
  - `set_size_mb()` (UCI path after joining search) blocks until retired storage leaves all hazard slots; `try_set_size_mb()` (embedder/start-time path) publishes the new storage immediately and defers retirement to `reap_deferred_storage()`.

### Time Management (`time_manager.{hpp,cpp}`)

`TimeManager` translates `SearchLimits` into soft (optimum) and hard deadlines while guaranteeing flag safety:

- **Explicit `movetime`:** Uses the full requested budget minus only a small teardown safety margin (`with_safety_margin`: `min(50 ms, max(1 ms, d/20))` plus up to 50 ms extra above 500 ms), deliberately *not* subtracting `Move Overhead`.
- **Clock games (`wtime`/`btime`/`winc`/`binc`/`movestogo`):** Applies `Slow Mover` (`10..1000%`), subtracts effective overhead (`max(Move Overhead, observed_overhead_ms)`, or 2% of remaining clock clamped `10..100 ms` when `Dynamic Overhead=true`; `uci::derive_network_overhead_ms()` tracks real GUI/network latency between consecutive moves), and classifies the clock into `normal`, `scramble`, or `emergency` pacing regimes.
- **Dynamic iteration scaling:** After every completed iteration, `observe_iteration()` updates optimum time based on:
  - best-move stability across iterations and best-move node-effort share (`best_move_effort_permille_`)
  - score drops/gains and aspiration re-search turbulence
  - early caps for single legal moves (`kSingleMoveOptimumCap = 150 ms`) and confirmed forced mates (`kConfirmedMateOptimumCap = 250 ms`)
  - predicted next-iteration cost (`branching_permille_`) for `should_start_next_iteration()`.
- **Concurrency & `ponderhit`:** Hot-path stop predicates (`should_stop(nodes)`) read only relaxed/plain atomics (`budget_ms_`, `started_ns_`, `node_limit_`, `unbounded_`) so Lazy SMP helpers can poll them lock-free while the main thread calls `reconfigure()` in place on a `ponderhit`.

---

## 7. Evaluation (NNUE & Clean HCE)

Both evaluators implement `koi::Evaluator` (`src/koi/evaluator.hpp`), which exposes `evaluate(state, perspective)`, `supports_concurrent_evaluation()`, and `create_worker()` for per-thread stateful workers (`EvaluatorWorker`).

### NNUE Subsystem (`nnue.*`, `detail/nnue_io.cpp`, `detail/nnue_manifest.*`, `detail/sha256.hpp`, `detail/nnue_kernels.hpp`, `evaluation_features.*`)

- **Supported container formats (`v2`–`v14`):** `detail/nnue_manifest.{hpp,cpp}` owns container version/dimension validation and single-source-of-truth tensor layout sizing (`NnueTensorLayout`, `compute_tensor_layout`, `validate_nnue_manifest`); `NnueLoader` (`src/koi/detail/nnue_io.cpp`) validates the `KOI-NNUE` magic, 72-byte header, 256 MiB size cap, shifts/scales, and FIPS 180-4 SHA-256 payload digest (`src/koi/detail/sha256.hpp`) before constructing an immutable `NnueNetwork`. At load time, `v10`–`v14` also build transposed 4-byte-chunk caches (`l1_weights_transposed`, `l2_weights_transposed`) for SIMD dot products.
- **Production architecture (`v11`, `halfka-hm-v2`):**
  - Input features (`src/koi/evaluation_features.{hpp,cpp}`): `10` horizontally-mirrored king buckets x `12` piece planes x `64` squares = `7680` sparse binary inputs per perspective (at most 32 active features per side).
  - Feature transformer: `7680 -> H` (`H = 256` on the official network) dual-perspective accumulators (`own` concatenated with `opp`, `2*H`), SCReLU activation with `QA = 255`, `QB = 64`, `eval_scale = 400`.
  - Output head: `8` piece-count output buckets (`min(7, (32 - pieces) / 4)`) combining the direct `2*H` SCReLU linear skip with a bucketed dual-layer quantized residual MLP (`L1 = 16 -> [SCReLU, CReLU] -> L2 = 16 -> 1`). `v12` keeps the same residual head with pairwise clipped-ReLU multiplication (`a_i * a_{i + H/2}`), `v13` extends `v11` with incremental `7680 × 8` `int16` Piece-Square Table (PSQT) output buckets (`(own_psqt[b] - opp_psqt[b]) / 32`), and `v14` (`halfka-hm32-v1`, `24576` inputs) expands `v11` from 10 to 32 horizontally-mirrored king buckets (64 Finny slots per perspective) while sharing the exact `v11` SIMD residual head.
- **Lazy 132-slot incremental accumulators & 20-slot Finny table (`src/koi/nnue.cpp`):**
  - Each `NnueWorker` owns a 132-slot ply stack (`kIncrementalSlotCount = 132`) keyed by `position_key` and driven by advisory `on_make_move_with_key` / `on_unmake_move` / `on_make_null_move_with_key` hooks from `SearchContext`.
  - Updates are *lazy*: `on_make_move_with_key` records `PendingMoveV4` metadata, and `materialize_slot_perspective_v4_impl()` applies fused `sub1_add1` / `sub2_add1` / `sub2_add2` deltas only when a node actually calls `evaluate_score_only()`.
  - If `compute_int16_accumulator_safe()` proves the network's weights and biases cannot overflow `int16_t` across 34 terms, the worker packs slots, scratch, and Finny tables into a single contiguous `int16_arena_` for half the memory bandwidth.
  - When a king crosses into a new bucket or mirror half, `refresh_finny_bucket_v4_impl()` diffs the current 12 piece bitboards against the cached bitboards in that perspective's 20-slot Finny table (`kNnueFinnyBucketCapacity = 20`, one per `(bucket, mirror_bit)`), updating only the few pieces that moved since the last visit to that king bucket instead of recomputing all 32 pieces from scratch.
- **SIMD dispatch (`src/koi/detail/nnue_kernels.hpp`):** Thin facade aggregating six focused kernel headers (`nnue_kernels_accumulate.hpp`, `nnue_kernels_v4_v9.hpp`, `nnue_kernels_v10_common.hpp`, `nnue_kernels_v10_neon.hpp`, `nnue_kernels_v10_avx2.hpp`, `nnue_kernels_v5_delta.hpp`) for AVX-512 / AVX2 (`_mm256_*`), ARM NEON (`arm_neon.h`), and exact scalar reference kernels selected via compile-time ISA macros and cached `cpu_supports_avx2()`.

### Clean Hand-Crafted Evaluator (`classical_evaluator.*`)

`ClassicalEvaluator` (`src/koi/classical_evaluator.{hpp,cpp}`, backed by `constexpr` tapered weight/PST/pawn-mask tables in `src/koi/detail/classical_eval_tables.hpp`) is a stateless, thread-safe, tapered middlegame/endgame evaluator selectable via `--hce`, `EvalMode=hce`, or `KOI_EVALUATOR=hce`. It reads zero-copy bitboards directly from `GameState::exchange_snapshot()` and `detail/attack_tables.hpp` (never allocating `PositionFeatures`) and exposes `trace(state)` returning a structured `ClassicalEvalTrace` (`Material`, `PST`, `Mobility`, `Pawns`, `King safety`, `Threats`, `Pieces`, `Space & dev`, `Tempo`, game phase, and draw damping flags) rendered by `koi --hce eval`.

---

## 8. Optional Assets

### Polyglot Opening Book (`opening_book.*`)

- **Format & decoding (`src/koi/opening_book.{hpp,cpp}`):** Reads standard 16-byte big-endian Polyglot entries (`uint64 key`, `uint16 move`, `uint16 weight`, `uint32 learn`), decoding bits `0..5` as destination, `6..11` as origin, and `12..14` as promotion (`1=N, 2=B, 3=R, 4=Q`) plus Polyglot castling king-to-rook normalization.
- **Discovery & hot-swap:** `discover_opening_book()` locates `book.bin` / `koi.bin` beside the executable using the exact same `OpeningBook::is_usable_file()` predicate used by the loader (`>= 16` bytes, multiple of 16, within size cap). `FileSignature` tracks canonical path, timestamp, and file size so replacing, truncating, or deleting the book between moves reloads cleanly without negative-cache lockouts.
- **Selection & safety:** `choose()` respects `OwnBook`, `BookDepth` (default `16`), `BookRandom` / `RandomSeed`, and optional `BookSafety` (`BookSafetyDepth` default `2`) to filter out tactical blunders in third-party books. The repository ships a compact Stockfish-verified CC0 book at `assets/book/koi.bin`.

### Syzygy Endgame Tablebases (`syzygy_tablebase.*` + `detail/syzygy_validation.cpp` + `third_party/fathom/tbprobe.c`)

- **Fail-closed validation (`detail/syzygy_validation.cpp`):** Because Fathom registers tables by filename alone and only fails with stderr prints during probing, `inspect_syzygy_path()` and `syzygy_directory_status()` live in a pure, Fathom-free validation unit and verify every path component *before* calling `tb_init()`:
  - Path lists (`;` on Windows, `:` on POSIX) are sanitized to drop empty entries (preventing out-of-bounds reads on separator-only strings).
  - Every `.rtbw` / `.rtbz` file is checked for valid Syzygy magic bytes (`71 E8 23 5D` for WDL, `D7 66 0C A5` for DTZ).
  - Standard 3–5 man tables are verified against a 290-entry canonical byte-size table (`expected_standard_syzygy_size()`) to reject truncated or oversized files.
- **Auto-discovery & process-global lifecycle:** When `SyzygyPath` is unset, `discover_syzygy_directory()` checks `syzygy/`, `syzygy345/`, `tablebases/`, and `3-4-5/` beside the executable and loads lazily on the first `isready`/`go`. Because Fathom holds process-global state, `SyzygyTablebase` reference-counts the active path and reports `SyzygyLoadStatus::path_conflict` if two live instances request conflicting paths.
- **Root vs interior probing:** `probe_root()` serializes Fathom's non-thread-safe `tb_probe_root()` and returns a `SyzygyRootResult` (`±90,000 cp`, never advertised as a mate distance). `probe_wdl()` calls Fathom's thread-safe `tb_probe_wdl()` lock-free after a cheap `probe_eligible()` pre-gate (piece count & castling rights) when `SyzygyInteriorDepth >= 1`.

---

## 9. Tooling, Training, Gating & Tests

### Developer Tools (`tools/`)

- **Standalone C++ binaries (`tools/engine/`):** `koi-bench` (`koi_bench.cpp` + `koi_bench_report.{hpp,cpp}`: 64-position suite, `--fen-file`/`--epd`, `--depth-sweep`, `--report`, `--profile-json`), `koi-perft` (fast divide & 6-position CPW suite), `koi-replay` (UCI/SAN replay & PGN export), `koi-eval-features` (CSV eval exporter), and `koi-nnue-fixture` (synthetic `.nnue` generator for tests).
- **NNUE training & data (`tools/measurement/`, `tools/nnue/`):** Self-play/corpus extraction (`gen_training_data.py`, `gigabase_extract.py`, `koi_dataset.py`, `validate_corpus_perspective.py`), PyTorch trainer (`train_nnue_koi.py`), Rust Bullet GPU trainer (`tools/nnue/bullet_train/` wrapped by `tools/nnue/run_bullet.py` and `to_bullet.py`), container inspector (`nnue_info.py`), and in-tree pure-Python chess library (`tools/measurement/koi_chess/`).
- **Measurement, gating & stability (`tools/measurement/`, `tools/stability/`, `tools/build/`):** Stockfish anchor Elo estimation (`elo_estimate.py`, `elo_oracle.py`), cross-engine throughput benchmarks (`uci_benchmark.py`), SPSA search parameter tuner (`spsa_search.py`), UCI/SPRT match harnesses (`uci_match.ps1`, `sprt_compare.ps1`, `cutechess_stability.ps1`), release-candidate game validator (`validate_release_candidate_games.py`), speed regression gate (`speed_gate.ps1`), and cross-platform release packager (`package_release.ps1`).
- **Docs staging (`tools/docs/prepare_pages.py`):** Stages tracked `*.md` files and `docs/assets/` directly from Git's index into `build/pages-src/`, rewriting repository-relative links so MkDocs strict builds match published GitHub Pages.

### Test Suite (`tests/`)

`CMakeLists.txt` generates a small build-directory fixture `${CMAKE_BINARY_DIR}/koi.nnue` via `koi-nnue-fixture` and injects `KOI_NNUE_PATH` into every CTest entry automatically. Tests are organized by CTest labels:

- `unit`: Fast C++ unit tests across `core`, `rules`, `evaluation`, `search`, and `runtime` (including `koi_module_tests` when modules are enabled and `koi_soak_tests` for live-resize/ponder concurrency).
- `unit;search;heavy`: `koi_search_tests` (sharded across 4 parallel CTest entries `1of4..4of4`) and `koi_strength_tests`.
- `process;uci` & `process;reliability`: End-to-end PowerShell process tests (`uci_process_test.ps1`, `en_croissant_uci_test.ps1`, `time_safety_test.ps1`, `protocol_fuzz_test.ps1`, `protocol_soak_test.ps1`, `protocol_option_churn_test.ps1`, `protocol_broken_pipe_test.ps1`, `engine_variant_process_test.ps1`) plus six dependency-free Python fuzzers under `tests/python/reliability/` (`fen`, `move`, `option`, `go`, `command`, `protocol_mode`).
- `packaging;architecture`: `koi_architecture_boundaries` (`tests/integration/packaging/architecture_boundaries_test.ps1`) enforces public-header hygiene, protocol writer purity, detail-unit separation, locale-independent ASCII parsing (no `<cctype>`), no `artifacts/` references in CMake, and clean docs URLs. `windows_ci_configuration` (`ci_configuration_test.ps1`) validates workflow and CMake invariants across Windows, Linux, and macOS plus PowerShell AST syntax, `$ErrorActionPreference = 'Stop'`, and `Set-StrictMode -Version Latest` across every `.ps1` script in `tools/` and `tests/`.
- `python`: Unittest suites covering `koi_chess`, NNUE training/Bullet parity, Elo/oracle tooling, book builder, workflow/Python AST hygiene (`workflow_hygiene_test.py` enforcing `from __future__ import annotations`, modern PEP 585/604 typing, no bare `except:`, and explicit UTF-8 text I/O in `tools/`), and CLI subcommands (`cli_subcommands_test.py`).

---

## 10. Developer Modification Cookbook

### Standing Invariants to Preserve

- **`Threads = 1` determinism:** Single-threaded fixed-depth and fixed-node searches must remain strictly deterministic.
- **Bit-identical `koi bench` for non-functional changes (NFCs):** Refactors, readability cleanups, and pure speedups must produce the exact same `Nodes searched` on `koi bench 10 16 1` and `koi bench 12 128 1`.
- **Protocol purity & header hygiene:** Never emit `"bestmove "`, `"uciok"`, `"readyok"`, or `"info string"` outside `src/koi/uci_controller.cpp`; never include `<cctype>` or call raw `std::getenv` in `src/` or `tools/engine/` (use `koi/detail/env_var.hpp`); never include `<sstream>` or `<iomanip>` in `src/koi/`; never leak `detail/` or vendor headers into public `src/koi/*.hpp` headers.
- **Strict warning and sanitizer hygiene:** Keep builds warning-free under MSVC `/W4 /wd4324`, GCC/Clang `-Wall -Wextra`, Release + Debug, MSVC/Clang/GCC ASan(+UBSan), and Linux GCC TSan.

### Common Modification Checklists

#### 1. Tuning a Search Heuristic or Constant

1. Edit the centralized parameter in `src/koi/detail/search_constants.hpp` and/or pure scalar gate in `src/koi/detail/search_policy.hpp`; update the call site in `src/koi/detail/search_context.cpp` only if the structure changes.
2. Run fast unit and policy tests (`search_policy_tests`, `koi_search_tests`, `search_architecture_tests`).
3. Measure fixed-depth/fixed-node behavior with `koi-bench`, then gate playing strength with matched PGO builds via equal-time paired matches and SPRT (see [Apple Silicon Worker](mac-worker.md) and [Developer Tools](../tools/README.md)).
4. Update [Engine Specification](ENGINE_SPEC.md) if a documented heuristic rule or constant table changed.

#### 2. Modifying Move Ordering or History Tables

1. Update table layout, weights, or saturation bounds in `src/koi/detail/search_ordering_tables.{hpp,cpp}` and staged picker priorities in `src/koi/search_ordering.cpp` / `src/koi/detail/search_ordering.hpp`.
2. Verify deterministic tie-breaking (`move_tie_break_key`) and update/run `search_ordering_tests` and `koi_search_tests`.
3. For NFC ordering optimizations, confirm bit-identical `koi bench` node counts; for behavioral changes, run matched paired games / SPRT.

#### 3. Adding or Updating a UCI Option

1. If the option shares bounds with `SearchService`, define those bounds in `src/koi/detail/search_constants.hpp`.
2. Add the enum value and descriptor to `kUciOptions` in `src/koi/detail/uci_option_table.hpp` (update the array size check in `tests/integration/packaging/architecture_boundaries_test.ps1` if the option count changes).
3. Wire handling into `UciController::apply_setoption()` in `src/koi/uci_controller.cpp` (stop/suppress active search on state-changing values; treat unchanged or invalid values as no-ops).
4. Update `tests/data/uci/handshake.txt`, `tests/unit/runtime/uci_controller_tests.cpp`, [User Guide](USER_GUIDE.md), and [Engine Specification](ENGINE_SPEC.md).

#### 4. Adding a CLI Subcommand or Interactive Command

1. Add option parsing and `KOI_CLI_*` environment forwarding (plus cleanup in `clear_cli_forwarding_environment()`) in `src/cli_support.{hpp,cpp}`.
2. Put pure parsing/formatting logic in `src/koi/detail/uci_support.{hpp,cpp}`, `uci_formatting.cpp`, or `uci_san_debug.cpp` (zero protocol literals, no `<cctype>`, no `<sstream>`/`<iomanip>`).
3. Wire zero-network commands in `run_zero_network_cli_command()` (`src/cli_support.cpp`), or evaluator-backed/interactive commands in `src/main.cpp` and `UciController::dispatch_command()` (`src/koi/uci_controller.cpp`).
4. Add unit and CLI process coverage in `tests/unit/runtime/cli_support_tests.cpp`, `tests/unit/runtime/uci_controller_tests.cpp`, and `tests/python/runtime/cli_subcommands_test.py`, and document the command in [CLI & Interactive Reference](CLI.md).

#### 5. Training, Exporting, and Gating an NNUE Network

1. Generate/validate data with `tools/measurement/gen_training_data.py` and `validate_corpus_perspective.py`, then train with Bullet (`tools/nnue/run_bullet.py`) or PyTorch (`tools/measurement/train_nnue_koi.py`); see [NNUE Pipeline](NNUE_PIPELINE.md).
2. Verify the exported `.nnue` container checksum and shape with `koi nnue <path.nnue>` and verify C++/trainer parity via `nnue_boundary_tests` and `koi_trainer_python`.
3. Run matched PGO paired matches and SPRT against the incumbent promoted network before promoting. Never commit `.nnue` weight files to Git.

### Essential Verification Commands

```bash
# Configure and build (replace preset for Linux / macOS)
cmake --preset windows-release
cmake --build --preset windows-release

# Fast unit tests and full CTest run
ctest --preset windows-release -L unit -LE heavy -j 8 --output-on-failure
ctest --preset windows-release -j 8 --output-on-failure

# Sanitizer check (ASan on Windows/Linux/macOS; TSan on Linux)
cmake --preset windows-asan && cmake --build --preset windows-asan && ctest --preset windows-asan -j 4

# NFC bit-identity check
./build/windows-release/koi.exe bench 10 16 1

# Architecture boundaries & CI configuration guards
pwsh -NoProfile -File tests/integration/packaging/architecture_boundaries_test.ps1
pwsh -NoProfile -File tests/integration/packaging/ci_configuration_test.ps1

# Strict MkDocs build (stage new/edited .md files in Git index first)
python tools/docs/prepare_pages.py && mkdocs build --strict
```
