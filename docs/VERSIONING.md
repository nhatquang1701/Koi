# Koi Versioning Policy (Modified Semantic Versioning)

Koi uses a **modified version of [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html)** adapted for chess engines.

## Why Standard SemVer Needs Adaptation for Chess Engines

Strict SemVer reserves `MAJOR` bumps exclusively for breaking public API changes. Chess engines communicate primarily through long-lived text protocols (UCI and XBoard) whose wire format almost never breaks. Under strict SemVer, an engine could gain hundreds of Elo, replace its evaluation architecture, and overhaul its search engine while remaining on `1.x.y` indefinitely.

Koi keeps full **SemVer syntax** (`MAJOR.MINOR.PATCH[-prerelease][+build]`) so CMake `project(koi VERSION ...)`, `koi --version`, `koi --engine-json`, Git tags, chess GUIs, and rating lists (CCRL, CEGT, MCERL, Lichess) parse every release cleanly, while giving `MAJOR` and `MINOR` clear chess-engine meaning alongside compatibility guarantees.

---

## Version Format

```text
MAJOR.MINOR.PATCH
MAJOR.MINOR.PATCH-rc.N      (release candidate)
```

| Field | Chess-Engine Meaning | Compatibility Meaning | Resets |
| :---: | :--- | :--- | :---: |
| **`MAJOR`** | **Generational milestone:** a cumulative verified strength leap of roughly **`+150` to `+200+` Elo** over the prior major release, **or** a foundational evaluation/search architecture shift (for example, a new NNUE generation or search/SMP overhaul). | **Breaking changes:** renaming/removing shipped binaries, CLI flags, UCI options, package manifest contracts, or dropping support for a previously shipped NNUE container format. | Resets `MINOR` and `PATCH` to `0`. |
| **`MINOR`** | **Notable strength or feature release:** a cumulative verified playing-strength improvement (typically **`+25` to `+150` Elo** via promoted NNUE training, search heuristics, time management, or SMP scaling). | **Backwards-compatible additions:** new UCI options, CLI/interactive subcommands, protocol extensions, additive NNUE container formats, or significant non-breaking throughput/usability upgrades. | Resets `PATCH` to `0`. |
| **`PATCH`** | **Maintenance release:** zero-Elo or small incremental changes that do not cross a `MINOR` strength or feature threshold. | **Backwards-compatible fixes & hardening:** bug/crash/forfeit/UB fixes, sanitizer or asset-validation hardening, protocol compliance fixes, non-functional refactors, packaging, and documentation fixes. | — |

---

## Decision Rules & Tie-Breakers

1. **Highest trigger wins:** If a release combines bug fixes, new CLI commands, and a breaking binary rename (or a `+200 Elo` generational jump), bump `MAJOR`. If it combines bug fixes with a verified `+40 Elo` NNUE/search gain or new UCI options, bump `MINOR`.
2. **Strength thresholds are guidelines, not bureaucratic locks:** Use equal-time paired SPRT / self-play gates and external CCRL anchor calibration to judge cumulative strength. A `+140 Elo` release that also introduces a new NNUE architecture and breaking package rename is clearly a `MAJOR` release; a `+15 Elo` maintenance fix with no new features stays a `PATCH` release.
3. **Protocol & CLI compatibility still matters:** Any breaking change to `koi` executable names, UCI option names/types/ranges, CLI flag semantics, or shipped NNUE container support **always** requires a `MAJOR` bump, regardless of Elo delta.
4. **No silent version reuse:** Once a tag is published on GitHub Releases, that `MAJOR.MINOR.PATCH` number is immutable. Any follow-up fix ships as a new `PATCH` (or `MINOR`) release.

---

## Development Builds, Pre-Releases, and Rolling NNUE Assets

### Development Builds (`main`)
- CMake's `project(koi VERSION ...)` pin is updated **only** in explicit release commits, never on every development commit.
- Unreleased builds from `main` are uniquely identified at runtime by:
  - `info string build <short-git-sha>` in the UCI handshake, and
  - `koi --version` (which prints the pinned version alongside the Git commit hash).
- Release candidates prior to a formal release use `-rc.1`, `-rc.2`, etc. (for example, `2.0.0-rc.1`).

### CCRL Blitz Calibration Gate & Pre-Release Policy
- **Minimum calibration for every formal release (`X.Y.Z`):** Every full public release requires a thorough paired, color-reversed **CCRL Blitz (`2+1`, `Threads=1`, `Hash=128`, no book)** calibration across native CCRL-rated anchor engines targeting a **~1-day soft ETA** (roughly `1,000+` games on `mac-mini` arm64, zero anomalies; major generational releases may run longer multi-day calibrations for tighter confidence intervals).
- **Pre-release before full release:** Whenever a release candidate is ready to ship **without** a completed thorough CCRL Blitz anchor calibration, publish a **pre-release** first (tagged `X.Y.Z-rc.N` and marked as a GitHub Pre-release by `.github/workflows/release.yml`). Promote to the formal `X.Y.Z` release only once the thorough CCRL Blitz anchor calibration completes and its verified results are recorded in `docs/releases/vX.Y.Z.md`.

### Independent NNUE Container & Asset Versioning
- NNUE container format versions (`v4`, `v9`, `v10`, `v11`, `v14`, …) evolve independently of the engine release number. Adding read/eval support for a new container version is backwards-compatible (`MINOR` when shipped); dropping support for an older shipped container version is breaking (`MAJOR`).
- Rolling networks published under the [`koi-nnues`](https://github.com/nhatquang1701/Koi/releases/tag/koi-nnues) pre-release are identified by their descriptive architecture/corpus filename and SHA-256 checksum rather than forcing an engine version bump for every training run.
- Each formal engine release bundles one specific pinned default NNUE network (recorded in the release notes and package manifest) so rating lists and testers can reproduce exact results.

---

## Examples from Koi History

| Release | Bump Type | Primary Reason |
| :---: | :---: | :--- |
| `1.0.0` | Initial `MAJOR` | First public stable release of Koi with baseline UCI, search, and NNUE architecture. |
| `1.1.0` | `MINOR` | Verified playing-strength and feature improvements backwards-compatible with `1.0.x`. |
| `1.1.5` → `1.1.6` | `PATCH` | Reliability hardening, time-management fixes, and maintenance updates without breaking changes. |
| `1.2.0` | `MINOR` | Verified multi-hundred-game strength gains (search/TM/SMP improvements) and backwards-compatible features. |
| `2.0.0` | `MAJOR` | Generational jump: `+500+ Elo` cumulative verified strength gain (`v9`/`v10`/`v11` NNUE + search/SMP/TM overhauls), CLI/tooling expansion, and breaking binary/package rename (`koi-engine` → `koi`). |

---

## Where the Version Is Pinned

When cutting a release (only upon explicit maintainer approval), update all version pins consistently:

1. `CMakeLists.txt` (`project(koi VERSION X.Y.Z ...)`)
2. `tools/build/package_release.ps1` and packaging/CI configuration tests
3. `CHANGELOG.md` (move `[Unreleased]` entries under `[X.Y.Z] - YYYY-MM-DD`)
4. `docs/releases/vX.Y.Z.md` and `mkdocs.yml` (`Releases` navigation)
5. Annotated GPG-signed Git tag matching the repository convention
