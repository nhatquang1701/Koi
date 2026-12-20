# Changelog

All notable changes to **Koi** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and Koi follows [Koi Modified Semantic Versioning](docs/VERSIONING.md).

## [Unreleased]

## [2.0.0] - 2026-12-20

Major release reaching **`3352.1 ± 13.0` CCRL Blitz** (`3,240` games @ `2+1`, `Threads=1`, `Hash=128`, `no-book`, `0` anomalies across 6 native arm64 CCRL Blitz 1CPU anchors; `3408.2 ± 17.7` vs the 3 NNUE anchors). Combines the `v11` HalfKA-HM dual-activation residual NNUE default, major search, transposition-table, time-management, and SIMD overhauls, a full terminal CLI and developer tool suite, and the `koi-engine` → `koi` binary/package rename.
Full details: [docs/releases/v2.0.0.md](docs/releases/v2.0.0.md).

### Breaking Changes
- **Executable, CMake target, and package rename (`koi-engine` → `koi`):** Renamed shipping engine binaries from `koi-engine` / `koi-engine-avx2` / `koi-engine-avx512` (`.exe` on Windows) to `koi` / `koi-avx2` / `koi-avx512`, renamed CMake project and executable targets from `koi_engine` / `koi_engine_avx2` / `koi_engine_avx512` to `koi` / `koi_avx2` / `koi_avx512`, and renamed release archives/manifests from `koi-engine-v*` (`koi-engine-package-v1`) to `koi-v*` (`koi-package-v1`).
- **Default branch rename (`koi-engine` → `main`):** Renamed the default repository and documentation deployment branch from `koi-engine` to `main`.
- **Protocol & UCI option cleanup:** Removed non-chess protocol presets (`USI`, `UCCI`, `UCI_Cyclone`) so `Protocol` advertises `var uci var xboard` only, and removed the unimplemented `StrengthMode` placeholder option (`26` advertised UCI options of `28` total).
- **Removed built-in move annotation subsystem:** Removed `src/koi/move_annotation.{hpp,cpp}`, the interactive `annotate <move|game>` command, `tools/measurement/annotate_pgn.py`, and move-annotation helpers in `tools/measurement/elo_oracle.py` (chess GUIs compute annotations directly over standard UCI).
- **UCI author & release asset layout:** Updated UCI `id author` to `Koi team` (Windows PE `CompanyName` is `Koi Chess Engine Contributors`). Public GitHub Releases now attach strictly the platform archives and standalone `koi.nnue` (relying on GitHub's native asset SHA-256 digests and SLSA build-provenance attestations instead of `.sha256` / `SHA256SUMS.txt` / `.package.json` clutter in the Releases UI).

### Added
- **Official v11 NNUE default & v9–v14 architecture family:** Promoted `koi-v11-hm10-h256-l16-l232-selfplay-13m-sf19.nnue` (`halfka-hm-v2`, 10 horizontally-mirrored king buckets, `7680 → 256×2 → 8` SCReLU skip + bucketed dual-activation `[SCReLU, CReLU]` residual `L1=16 → L2=32`, 20-slot Finny tables, trained from scratch on 65.3M quiet Stockfish 19 + 13.57M Koi self-play Stockfish 19 positions; SHA-256 `c672fdaa25f4842923ac94cefcf617ce71cb7f1813b1861028d742acc966522d`). Added full container validation, AVX-512 / AVX2 / ARM64 NEON (`SDOT`) / scalar inference, `koi-nnue-fixture`, and Apple Silicon MPS / CUDA training pipeline (`tools/measurement/hm_dataset.py`, `tools/measurement/train_nnue_hm.py`) for NNUE formats `v9` through `v14`.
- **CLI & interactive engine commands:** Added repeatable `-c` / `--cmd` batch execution (with automatic `wait` + `quit`), `speedtest [threads [hash [seconds]]]`, `bench [depth [hash [threads]]]`, zero-Python `koi nnue [path]` checksum/metadata inspection, `options`, `compiler`, `version`, `help`, `d`, `fen`, `epd`, `key`, `moves [--san]`, `history`, `pgn`, `flip`, `book`, `tb`, `see <move>`, `eval` (including HCE MG/EG term table), `perft <depth|--suite>`, interactive `makemove <move...>`, `undo [plies]`, `wait`, and flags `--hash`, `--threads`, `--engine-json`, `--hce`, `--nnue`, `--book`, `--syzygy`, and `--protocol`.
- **Upgraded developer tools:** Extended `koi-bench` (`--hash`, `--limit`, `--epd` with `bm`/`am`/`id`/`hmvc`/`fmvn`, `--flag=value`, UTF-8 BOM), `koi-perft` (`--divide`, `--suite`, optional `[startpos|fen [moves ...]]`), `koi-replay` (FIDE SAN input and `--pgn` export), `koi-eval-features` (4-field FEN/EPD, `--limit`), and `koi-nnue-fixture` (`--arch v9..v14`), with consistent `-h`/`--help` and `-v`/`--version` flags and atomic file output.
- **PGO, sanitizers, presets, & OpenBench Makefile:** Added cross-platform `-DKOI_PGO=generate|use`, `KOI_SANITIZE=ON` (MSVC ASan + Clang/GCC ASan/UBSan) and Linux TSan CI coverage, `CMakePresets.json` (build/test/workflow presets across Windows, Linux, and macOS arm64), and an OpenBench-compatible `Makefile`.
- **Governance & documentation:** Added [Koi Modified Semantic Versioning](docs/VERSIONING.md) (including the ~3-day soft-ETA CCRL Blitz calibration gate and automatic pre-release workflow handling for hyphenated SemVer tags), [Contributor License Agreement](CLA.md), [Codebase Walkthrough](docs/CODEBASE_WALKTHROUGH.md), [CLI & Interactive Reference](docs/CLI.md), [Security Policy](SECURITY.md), `.editorconfig`, `.clang-format`, and GitHub issue/PR templates.

### Changed
- **Search strength & move ordering:** Added dynamic variance-scaled aspiration windows, claimable-draw interior scoring, expanded non-PV IIR (depth 4 and stale-TT cut nodes), selective ProbCut confirmations, double (`+2`) and negative (`-1`) singular extensions with multicut, a compile-time logarithmic LMR base table, zero-prior collision-free `[2][2][384][384]` piece-to continuation history (with specialized branchless batch scoring), pin-free thresholded pre-make quiet SEE pruning (`quiet_see_ge()`), static reverse futility pruning ahead of null-move pruning, persistent per-`SearchService` `SearchOrderingPool` and `EvaluatorWorkerPool` reuse across consecutive moves, explicit cut-node/all-node alternation, 6-table static-eval correction history (including 2-ply continuation), root-only quiet-forcing/king-zone LMR exemptions, pre-make interior quiet child futility, and scaled capture-history pruning/ordering.
- **Lockless 16-byte transposition table:** Compacted TT entries to 16-byte rotated-XOR slots with 4-bit tag fast-reject, O(1) `clear_epoch` invalidation, hazard-pointer reclamation, non-blocking resize, and barrier-free session-pinned probes for Lazy SMP and root-parallel workers.
- **NNUE & classical evaluator performance:** Consolidated `NnueWorker` into a single contiguous `int16` arena, fused AVX2/NEON `int16` Finny refreshes and dual-bank `SDOT` kernels (eliminating cold-lambda outlining on ARM64 NEON), and upgraded `ClassicalEvaluator` (`EvalMode=hce`) to zero-copy bitboard extraction with multi-stage Texel-tuned tapered MG/EG evaluation.
- **Time management & WAN / `ponderhit` reliability:** Overhauled `TimeManager` with continuous ply/phase horizons, adaptive EWMA branching-factor lookahead, sudden-death scramble and emergency pacing, wall-clock watchdogs on all clock searches, and five WAN/`ponderhit` fixes preventing time forfeits on high-latency links (including instant 1-node `ponderhit` stop checks and `Move Overhead` floor preservation).
- **Rules, protocol, & Windows/POSIX hardening:** Aligned insufficient-material rules with FIDE 5.2.2, eliminated production `.legal_moves()` heap allocations via stack buffers and `is_legal()`/`has_legal_move()`, added O(1) discovered-check and sniper-pin bitboards, switched UCI/XBoard parsing to zero-copy locale-independent `std::string_view`/`std::from_chars`, enabled end-to-end Windows UTF-8 manifests and lossless UTF-8 asset paths, added `CREATE_NO_WINDOW` to the Windows CPU variant launcher, and expanded architecture-boundary, reliability-fuzzer, and sanitizer CI checks.
- **Lichess bot (`tools/bot/koi-bot.sh`):** Enabled rated bot-vs-bot matchmaking by default, added `reconfigure`, GitHub release-asset SHA-256 `digest` verification, atomic staged binary/network swaps verified by `koi nnue`, `250 ms` WAN `Move Overhead` floor, and automatic `update` deferral during live games or SPRT mode.

### Removed
- Removed the built-in move annotation subsystem (`src/koi/move_annotation.{hpp,cpp}`, `annotate`, `tools/measurement/annotate_pgn.py`).
- Removed non-chess protocol presets (`USI`, `UCCI`, `UCI_Cyclone`) and the unimplemented `StrengthMode` option.
- Removed the redundant per-worker quiescence cache (`QSearchCache`), legacy NNUE v2/Lc0 trainers, superseded Polyglot book builders, and dead search/header code.

## [1.2.0] - 2026-11-21

Crossed the **2600 Elo** milestone to **2727 Elo** (`+998 Elo` over v1.1.5) against Stockfish 19 `UCI_Elo` anchors. Added Fancy Magic Bitboards, O(1) pin-legal move generation, Dual HalfKA v4 with Finny tables and fused AVX2/NEON inference, lockless transposition tables, multi-protocol support (UCI, XBoard/CECP v2, USI, UCCI, UCI_Cyclone), Stockfish-verified CC0 opening book, and switched license to GPL-3.0-or-later.
Full details: [docs/releases/v1.2.0.md](docs/releases/v1.2.0.md).

## [1.1.6] - 2026-11-05

Post-1.1.5 reliability, architecture, evaluation, and packaging release.
Full details: [docs/releases/v1.1.6.md](docs/releases/v1.1.6.md).

## [1.1.5] - 2026-10-31

First packaged multi-platform release bundling the promoted h128 HalfKA v4 NNUE network (`koi-v7-h128-official-20261025`), full-budget explicit `movetime`, CPUID-cache fix, and x86-64 AVX-512/AVX2 auto-dispatch.
Full details: [docs/releases/v1.1.5.md](docs/releases/v1.1.5.md).

## [1.1.4] - 2026-10-20

Search, evaluation, and protocol reliability updates.
Full details: [docs/releases/v1.1.4.md](docs/releases/v1.1.4.md).

## [1.1.3] - 2026-10-12

Search stability and evaluation refinements.
Full details: [docs/releases/v1.1.3.md](docs/releases/v1.1.3.md).

## [1.1.2] - 2026-10-05

Protocol hardening and time-management updates.
Full details: [docs/releases/v1.1.2.md](docs/releases/v1.1.2.md).

## [1.1.1] - 2026-09-28

Bug fixes and packaging polish.
Full details: [docs/releases/v1.1.1.md](docs/releases/v1.1.1.md).

## [1.1.0] - 2026-09-20

Major search and UCI feature update.
Full details: [docs/releases/v1.1.0.md](docs/releases/v1.1.0.md).

## [1.0.0] - 2026-09-05

Initial public release of Koi.
Full details: [docs/releases/v1.0.0.md](docs/releases/v1.0.0.md).
