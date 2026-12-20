# Documentation Map

Welcome to the **Koi** documentation index. Start with the **[Documentation Home](index.md)** for a guided overview, or jump directly to a reference below.

## Core Guides

| Document | Description |
| :--- | :--- |
| **[Repository README](../README.md)** | Project overview, quick start, download links, and platform build commands. |
| **[User Guide](USER_GUIDE.md)** | Comprehensive manual covering builds, UCI options, time controls, GUI registration (En Croissant, Lucas Chess), optional assets, and measurement workflows. |
| **[CLI & Interactive Reference](CLI.md)** | Complete reference for `koi` CLI subcommands (`bench`, `speedtest`, `nnue`, `options`, `compiler`, `version`, `help`, `d`, `fen`, `epd`, `key`, `moves`, `history`, `pgn`, `flip`, `book`, `tb`, `see`, `eval`, `perft`, `-c`/`--cmd`) and flags (`--hash`, `--threads`, `--engine-json`, `--hce`, `--nnue`, `--book`, `--syzygy`, `--protocol`), interactive terminal commands (`options`, `nnue`, etc.), multi-protocol modes, developer binaries, and environment variables. |
| **[Lichess Bot Guide](lichess-bot.md)** | Installing, running, and auto-updating Koi as an online Lichess bot. |

## Architecture & Engineering

| Document | Description |
| :--- | :--- |
| **[System Architecture](ARCHITECTURE.md)** | Module diagram, file-by-file responsibilities under `src/koi`, concurrency ownership, and the 1.0.0 architecture contract. |
| **[Codebase Walkthrough](CODEBASE_WALKTHROUGH.md)** | Step-by-step execution-order developer walkthrough of the build system, boot/CLI, UCI lifecycle, board/movegen, search, TT, time management, NNUE/HCE, assets, tooling, and modification checklists. |
| **[Engine Specification](ENGINE_SPEC.md)** | Deep technical specification of rules, move generation, NNUE containers, search heuristics, time management formulas, and UCI protocol behavior. |
| **[NNUE Pipeline](NNUE_PIPELINE.md)** | Self-play corpus generation, dataset encoding, PyTorch/Bullet training, quantization, and equal-time SPRT promotion gates. |
| **[Apple Silicon Worker](mac-worker.md)** | Setting up a macOS `arm64` worker for speed gates, depth sweeps, and self-play matches. |
| **[Contributing](../CONTRIBUTING.md)** | Build prerequisites, test commands, CI matrix, and contributor guidelines. |
| **[Contributor License Agreement](../CLA.md)** | Copyright, patent, and clean-room provenance terms for contributing to Koi. |
| **[Test Suite](../tests/README.md)** | Unit, integration, process, reliability fuzzer, and Python test inventory, labels, and determinism rules. |
| **[Developer Tools](../tools/README.md)** | CLI benchmarks (`koi-bench`, `koi-perft`, `koi-replay`), Stockfish oracle, Elo estimation, and release packaging scripts. |

## Releases & Archive

- **[Release Notes (v2.0.0)](releases/v2.0.0.md)** — Release highlights, breaking changes, 3,240-game `2+1` CCRL Blitz calibration (`3352.1 ± 13.0`), official v11 NNUE, and package provenance (earlier notes: [v1.2.0](releases/v1.2.0.md), [v1.1.6](releases/v1.1.6.md), [v1.1.5](releases/v1.1.5.md), [v1.1.4](releases/v1.1.4.md), [v1.1.3](releases/v1.1.3.md), [v1.1.2](releases/v1.1.2.md), [v1.1.1](releases/v1.1.1.md), [v1.1.0](releases/v1.1.0.md), [v1.0.0](releases/v1.0.0.md)).
- **[Versioning Policy](VERSIONING.md)** — Koi's modified semantic versioning rules for `MAJOR.MINOR.PATCH`, strength milestones, compatibility, and rolling NNUE assets.
- **[Changelog](../CHANGELOG.md)** — Version-by-version summary including unreleased changes.
- **[Security Policy](../SECURITY.md)** — Responsible vulnerability disclosure and hardened input scope.

> **Workspace Layout:** Generated build trees belong under `build/` and generated benchmark, match, or verification reports belong under `artifacts/`. Neither directory is committed to the repository.
