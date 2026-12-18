# Koi Developer Tools

The tools are grouped by the job they perform. They resolve the repository root
from their own location, so commands are safe to run from any working directory.
Durable reports, match logs, and packages default under `artifacts/`; temporary
test scratch space may use the operating-system temporary directory and must be
cleaned up by the caller.

> **Evaluator Note:** NNUE is the default and production evaluator; the clean
> hand-crafted classical evaluator (`src/koi/classical_evaluator.*`) is
> selectable via `EvalMode=hce` or `KOI_EVALUATOR=hce` for development and
> measurement.

Directory map:

| Directory | Purpose |
| --- | --- |
| `tools/build/` | build, package, book-install, and verification scripts |
| `tools/book/` | `build_verified_book.py` & `polyglot.py` (compact Stockfish-verified CC0 opening book producing `assets/book/koi.bin` for releases without external deps) |
| `tools/bot/` | Lichess bot control script (install, start, stop, auto-update) |
| `tools/docs/` | `prepare_pages.py` (stages the MkDocs Material documentation tree from tracked Markdown files) |
| `tools/engine/` | standalone C++ developer CLI tools built with Koi (see [CLI & Interactive Reference](../docs/CLI.md)) |
| `tools/measurement/` | PGN, oracle, corpus, tuning, and NNUE tooling |
| `tools/nnue/` | NNUE A/B match tools and the bullet/Rust crate and wrapper |
| `tools/stability/` | UCI, Stockfish, and Cutechess process harnesses |
| `tools/test/` | CTest wrapper that captures JUnit and LastTest logs |
| `build/` | ignored canonical Debug/Release build trees |
| `artifacts/` | ignored reports, matches, manifests, packages, and evidence |

The checked-in fixtures are under `tests/data/games`, `tests/data/openings`,
and `tests/data/positions`. Stockfish and other installed dependencies may be
selected explicitly; they are never copied into generated report directories.

The tooling runs on Windows, Linux, and macOS arm64 (Apple Silicon). Python
tools use the in-tree `koi_chess` package, PowerShell tools run under `pwsh`,
and binary names pick up the platform suffix automatically (`.exe` on Windows,
no suffix on Linux and macOS).
`tools/build/package_release.ps1` writes the Windows `.zip` or, on Linux and
macOS arm64, the portable `koi-v2.0.0-linux-x86_64.tar.gz` or
`koi-v2.0.0-macos-arm64.tar.gz` tarball; CI builds and verifies each
archive on its own platform. Each build generates a `.package.json` manifest
with SHA-256 hashes and source provenance plus a `.sha256` checksum sidecar for
local and CI verification; published GitHub Release Assets attach only the clean
platform archives (`.zip` / `.tar.gz`) for end users.

## Engine CLI utilities (`tools/engine/`)

Besides `koi` itself, five standalone developer CLI executables are built
alongside the engine. Every tool supports `-h` / `--help` and `-v` / `--version`; full flag tables and
examples live in [CLI & Interactive Reference](../docs/CLI.md):

- `koi-bench` — 64-position fixed-depth tactical/positional suite (`--nnue` or `--hce`), `--hash MB`, `--limit N`, `--fen-file` / `--epd` (supporting 4/6-field FENs, EPD `bm`/`am`/`id`/`hmvc`/`fmvn` ops, and UCI/SAN move lists), timing sweeps (`--timed`, `--depth-sweep`), `--report`, and `--profile-json`.
- `koi-perft` — fast standalone perft runner supporting `--divide`, `--suite` / `suite` (6-position CPW depth-4 verification), and `[startpos|fen [moves <move>...]]`.
- `koi-replay` — deterministic UCI and FIDE SAN game replay driver with optional `--pgn` export.
- `koi-eval-features` — exports NNUE or HCE static evaluations for a FEN or EPD corpus to CSV (`--input`, `--output`, `--limit N`, `--flag=value` supported).
- `koi-nnue-fixture` — generates valid synthetic `.nnue` test fixtures for CI and local testing.

## Speed program gate

`speed_gate.ps1` compares two `koi-bench` executables that both include the
Phase 0 measurement upgrade (`--report`). It alternates timed passes between the
executables, consumes the `koi-bench-speed-v1` artifacts, and compares per-row
and total NPS medians plus the time-to-depth table. It fails when total NPS
regresses past `-MaxNpsRegressionPercent` (default 2%) or when the median row
NPS regresses past `-MaxRowNpsRegressionPercent`. Rows whose baseline median
elapsed is below `-MinRowElapsedMs` (default 20 ms) are timer-quantized -- one
millisecond tick is a >5% NPS step there -- so they are still reported with
`noise=true` but excluded from the row verdict; the total keeps every row. Pass
`-NnuePath <path.nnue>` or `-Hce` to select the evaluator (and `-Hash <mb>` to override the 512 MB default hash). The run artifacts
and a `speed-gate.json` summary land under `artifacts/verification/`; like the
fixed-depth gate this is a standalone measurement command, never a CTest
threshold:

```powershell
pwsh -NoProfile -File .\tools\build\speed_gate.ps1 `
  -BaselineExecutable .\artifacts\verification\speed-program\phase-0\koi-bench-phase0.exe `
  -CandidateExecutable .\build\release\koi-bench.exe `
  -NnuePath .\artifacts\networks\koi-v11-hm10-h256-l16-l232-selfplay-13m-sf19.nnue `
  -Runs 5 -Threads 1 -DepthSweep 2..7 `
  -FenFile .\tests\data\positions\evaluation-positions.txt `
  -OutputDirectory .\artifacts\verification\speed-program\speed-gate\phase-1
```

On macOS arm64 the same script runs under Homebrew `pwsh`; launch long gates
with `tools/build/launch_gate_macos.sh`, which wraps `nohup`/`caffeinate` and
writes `gate.out.log`, `gate.err.log`, `gate.pid`, and `gate-status.txt` into
the gate output directory (see `tests/README.md` for the local macOS arm64
worker runbook).

`koi-bench --profile-json` also records search-work counters per position:
quiescence-cache hits, quiescence TT cutoffs, quiescence move-generation calls,
full `PositionFeatures` extractions, reused LMR parent features, and
evaluator-cache hits. These counters help identify repeated work and cache
effectiveness; they are not per-function CPU timings. Repeated runs retain the
same counters with each run so a median profile can be compared with its
samples.

## Cross-engine UCI throughput benchmark

`tools/measurement/uci_benchmark.py` runs Koi and Stockfish-style UCI engines
sequentially on the same corpus at one and four threads. Choose either a fixed
depth or a fixed movetime for every position. The corpus accepts one FEN per
line or the repository's `name|FEN` format. The version 2 report records each
iteration's time, nodes, NPS, completed depth, best move, search command,
executable and corpus hashes, host details, and peak RSS when the OS exposes
it. The tool requires both engines to advertise compatible `Threads` and
`Hash` spin options before it starts. NPS is a within-engine throughput measure;
this report is not an Elo or playing-strength comparison. Use matched games at
equal time controls for strength work. In fixed-movetime mode the runner sends
`go infinite`, issues `stop` at the requested wall-clock deadline, and records
search elapsed time and stop latency so engines cannot choose different time
budgets by ending early.

```powershell
$revision = git rev-parse HEAD
python .\tools\measurement\uci_benchmark.py `
  --koi .\build\release\koi.exe `
  --stockfish .\third_party\stockfish-19\stockfish-windows-x86-64-universal\stockfish\stockfish-windows-x86-64-universal.exe `
  --fen-corpus .\tests\data\positions\evaluation-positions.txt `
  --source-revision $revision `
  --hash-mb 512 --movetime-ms 1000 --timeout-seconds 15 `
  --output .\artifacts\verification\uci-throughput\report.json
```

Use `--depth 12` instead for fixed-depth measurements; when neither limit is
supplied, depth 12 is the default. Use `--koi-eval-file <path.nnue>` or `--hce`
to pin Koi's evaluator. `--timeout-seconds` bounds each UCI
handshake and search. Invalid named FEN rows are rejected by the target engine
with a position-specific diagnostic.

Linux builds use the same command with their engine and corpus paths. The
report records the supplied revision, so pass the revision that produced the
engine binaries. Windows reports `PeakWorkingSetSize`; Linux reports
`VmHWM`; macOS reports `ps` RSS high-water. Unsupported operating systems are marked explicitly.

Install the measurement dependencies from the repository root:

```powershell
python -m pip install -r .\tools\measurement\requirements.txt
python -m unittest .\tests\python\measurement\elo_oracle_test.py -v
```

## Profile-guided optimization

`KOI_PGO` is a Release-only CMake option (`OFF` by default) that wires the
two-pass PGO flow across MSVC, Clang/AppleClang, and GCC. The collected
profile files are local build artifacts (`/build/` keeps them out of the
repository) and CI never sets `KOI_PGO`.

- **MSVC (`generate` / `use`):** `-DKOI_PGO=generate` compiles with `/GL` and
  links with `/LTCG:PGI`, emitting a `.pgd` beside each binary and `.pgc`
  counters in the working directory; `-DKOI_PGO=use` compiles with `/GL` and
  links with `/LTCG /USEPROFILE`. CMake `INTERPROCEDURAL_OPTIMIZATION_RELEASE`
  is skipped for MSVC PGO because `/GL` and `/LTCG` already manage LTO.
- **Clang / AppleClang (`generate` / `use` + `KOI_PGO_PROFILE_FILE`):**
  `-DKOI_PGO=generate` passes `-fprofile-instr-generate` alongside Release LTO,
  writing `LLVM_PROFILE_FILE` `.profraw` traces. After merging them with
  `llvm-profdata merge` (`xcrun llvm-profdata merge` on macOS),
  `-DKOI_PGO=use -DKOI_PGO_PROFILE_FILE=<path/to/koi.profdata>` compiles and
  links with `-fprofile-instr-use=...` while keeping Release LTO enabled.
- **GCC (`generate` / `use`, optional `KOI_PGO_PROFILE_FILE` dir):** compiles
  and links with `-fprofile-generate[=...]` / `-fprofile-use[=...]` +
  `-fprofile-correction` alongside Release LTO.

Recipe (macOS / AppleClang M4, from the repository root):

```bash
# 1. Instrumented build.
cmake -S . -B build/pgo-gen -DCMAKE_BUILD_TYPE=Release -DKOI_PGO=generate
cmake --build build/pgo-gen -j8 --target koi_bench koi

# 2. Collect held-out profile traces and merge.
mkdir -p build/pgo-data
export LLVM_PROFILE_FILE="$PWD/build/pgo-data/koi-%p-%m.profraw"
export KOI_NNUE_PATH="$PWD/artifacts/networks/koi-v11-hm10-h256-l16-l232-selfplay-13m-sf19.nnue"
./build/pgo-gen/koi-bench --nnue "$KOI_NNUE_PATH" \
  --fen-file tests/data/endgames/endgame-positions.txt --nodes 150000 --threads 1
unset LLVM_PROFILE_FILE
xcrun llvm-profdata merge -output="$PWD/build/pgo-data/koi.profdata" build/pgo-data/*.profraw

# 3. Optimized build (LTO + PGO).
cmake -S . -B build/pgo-use -DCMAKE_BUILD_TYPE=Release -DKOI_PGO=use \
  -DKOI_PGO_PROFILE_FILE="$PWD/build/pgo-data/koi.profdata"
cmake --build build/pgo-use -j8 --target koi_bench koi
```

Recipe (Windows, x64 Visual Studio developer shell, from the repository root):

```powershell
# 1. Instrumented build.
cmake -S . -B build/pgo-generate -G Ninja -DCMAKE_BUILD_TYPE=Release -DKOI_PGO=generate
cmake --build build/pgo-generate --target koi_bench koi

# 2. Train.  Counter files land in the process working directory, so run the
#    instrumented binaries from the build directory and copy pgort140.dll from
#    the MSVC bin directory beside them.
Set-Location build/pgo-generate
.\koi-bench.exe --nnue "<repo>\artifacts\networks\koi-v11-hm10-h256-l16-l232-selfplay-13m-sf19.nnue" --threads 1
.\koi-bench.exe --nnue "<repo>\artifacts\networks\koi-v11-hm10-h256-l16-l232-selfplay-13m-sf19.nnue" --threads 1 --optional
.\koi-bench.exe --nnue "<repo>\artifacts\networks\koi-v11-hm10-h256-l16-l232-selfplay-13m-sf19.nnue" --threads 1 --timed `
  --fen-file "<repo>\tests\data\endgames\endgame-positions.txt" --depth-sweep 2..5
# Drive koi.exe with a short UCI workload: startpos/Kiwipete/endgame
# `go movetime 2000`, startpos `go depth 7`, startpos `go nodes 500000`.

# 3. Merge the counters into the databases (pgomgr ships with MSVC).
pgomgr /merge koi-bench!1.pgc koi-bench.pgd
pgomgr /merge koi!1.pgc koi.pgd

# 4. Optimized rebuild in the same directory.
cmake -S <repo> -B . -DKOI_PGO=use
cmake --build . --target koi_bench koi
```

Measured results:
- Windows MSVC (2026-09-25): the PGO `koi-bench` binary was byte-identical in
  behavior to plain Release but slower (-2% to -9% on the endgames and
  cold-default speed gates); the option therefore stays `OFF` by default.
- macOS AppleClang on Apple Silicon M4 (2026-11-26, Release LTO + PGO trained on
  held-out openings/endgames): 100% bit-identical (`d8 = 62/64`, `0/32` diffs on
  `curated-32` and `endgame-32`), **`+5.91%` to `+6.67%`** out-of-sample mean
  NPS (`+5.70%` over fresh same-compiler LTO control), **`+5.78%`** live match
  NPS, and `+6.52 Elo` (`160` games @ `200 ms`, `+0.095 ply`, `0` anomalies).

## Hand-crafted evaluator (HCE)

The clean HCE lives in `src/koi/classical_evaluator.*`. It is optional and
selectable for development/measurement:

- `koi` with `KOI_EVALUATOR=hce` boots without a network, and the UCI
  `EvalMode` combo switches between `nnue` and `hce` for later searches.
- `koi-bench --hce` runs the built-in tactical/positional suite with the HCE
  (no network required); `koi-bench --nnue NET` remains the NNUE path.
- Term-level tests are in `tests/unit/evaluation/classical_evaluator_tests.cpp`.
- `koi-eval-features --hce` dumps HCE static evaluations for a FEN or EPD corpus in
  CSV (no network required; supports `--input`, `--output`, `--limit N`, and `--flag=value`); `--nnue NET` remains the NNUE dump mode.

## PGN extraction and oracle analysis

`elo_oracle.py` reads standard SAN PGN mainlines. Comments, NAGs, and recursive
variations are ignored by the mainline walk; castling, promotion, FEN setup
headers, side-to-move, move number, sequential ply, pre-move FEN, SAN, and UCI
move are retained in each position record. Mainline comments, NAGs, and
recognized `%eval`/`%clk` tokens are retained under `annotations` when present.

Extract positions without starting either engine:

```powershell
python .\tools\measurement\elo_oracle.py `
  --pgn .\tests\data\games\2026-09-08-koi-vs-stockfish-19.pgn --extract-only
```

The command prints the generated `report <path>` and writes a `koi-elo-oracle`
JSON report. Use `--output .\artifacts\verification\extraction.json` when a
stable path is needed. For Stockfish comparison, keep the report in the same
repository-local verification tree:

```powershell
python .\tools\measurement\elo_oracle.py `
  --pgn .\tests\data\games\2026-09-08-koi-vs-stockfish-19.pgn `
  --koi .\build\release\koi.exe `
  --stockfish .\third_party\stockfish-19\stockfish-windows-x86-64-universal\stockfish\stockfish-windows-x86-64-universal.exe `
  --output .\artifacts\verification\elo-oracle.json `
  --movetime-ms 250 --threads 4
```

The report records engine identity, handshake/options, input SHA-256, root FEN,
actual SAN/UCI move, Koi suggestion, Stockfish scores, timings, and separate CPL
for the actual and suggested move (use `--koi-eval-file <path.nnue>` or `--hce`
to pin Koi's evaluator). Scores are normalized to White's perspective;
mate is represented as +/-100000 cp. Do not turn a CPL report into an Elo claim
without a comparable baseline and color-balanced match evidence.

Forensic extraction of every PGN below the checked-in user-test directory uses
the deterministic corpus walker. It preserves the same per-position records,
adds one SHA-256 for each input file, and writes a timestamp-independent
`content_sha256` for reproducibility:

```powershell
python .\tools\measurement\pgn_forensics.py `
  --pgn-dir ".\tests\data\games"
```

The default `koi-pgn-forensics-v1` report is written below
`artifacts/verification/`. Use `--output` when a stable report name is needed.

## Read-only GigaBase sampling

`gigabase_extract.py` accepts a SQLite-backed GigaBase export, opens it with
`mode=ro`, enables and verifies `PRAGMA query_only`, and never copies or writes
the source database. It uses seed `240906` by default, caps the sample at
200,000 games and 2,000,000 positions, and emits separate train, validation,
and holdout manifests plus a summary under `artifacts/manifests/gigabase`:

```powershell
python .\tools\measurement\gigabase_extract.py `
  --database C:\Data\gigabase.sqlite `
  --output-dir .\artifacts\manifests\gigabase
```

The adapter discovers a game/position table and records only source IDs,
position counts, and content hashes in the `koi-gigabase-manifest-v1` outputs.
Use `--table`, `--id-column`, `--pgn-column`, or
`--position-count-column` when a GigaBase export uses nonstandard names.
Generated manifests belong under `artifacts/manifests/`; the source database is
opened read-only and is never copied or modified.

## Licensed-book audit

Install the pinned CC0 opening book beside a specific engine executable with
the one-time installer:

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\tools\build\install_book.ps1 `
  -EnginePath .\build\release\koi.exe
```

`-EnginePath` is mandatory and must identify an existing local engine
executable (`.exe` on Windows, or `koi` on Linux/macOS).
The installer downloads the pinned `lichess_1900_rapid_2026-05.bin` asset from
the `books-2026-05-v1` release, verifies SHA-256
`56abc70e5291b4338356009d380e565fd85eab8067f6bf34927b5807ff231370`, and
installs it as `book.bin` in the executable's directory. It refuses to replace
a different existing book unless `-Force` is supplied. Temporary downloads are
cleaned up, and Koi has no runtime network dependency.

`book_audit.py` is the named entrypoint for the existing separate book-audit mode.
It keeps book hits and book-move CPL out of ordinary search metrics and uses
`OwnBook=true`, `BookDepth=16`, and `BookRandom=false`:

```powershell
python .\tools\measurement\book_audit.py `
  --pgn .\tests\data\games\2026-09-08-koi-vs-stockfish-19.pgn `
  --koi .\build\release\koi.exe `
  --stockfish .\third_party\stockfish-19\stockfish-windows-x86-64-universal\stockfish\stockfish-windows-x86-64-universal.exe `
  --book C:\LicensedBooks\book.bin
```

Use `--output .\artifacts\verification\book-audit.json` for a stable path, and
`--koi-eval-file <path.nnue>` or `--hce` to select Koi's evaluator. The
book is an external licensed input; do not commit or redistribute it.

## Stockfish matches

`stockfish_match.py` is a safe Python entrypoint for the cross-platform
PowerShell UCI match harness. It uses `subprocess.run` with an argument list and
never invokes a shell. `--help` only parses arguments and does not start engines.
The default output directory is `artifacts/matches`.

```powershell
python .\tools\measurement\stockfish_match.py --help
python .\tools\measurement\stockfish_match.py `
  --koi .\build\release\koi.exe `
  --stockfish .\third_party\stockfish-19\stockfish-windows-x86-64-universal\stockfish\stockfish-windows-x86-64-universal.exe `
  --opening-file .\tests\data\openings\openings-basic.txt `
  --time-control 1+0 --games 20 --koi-color white `
  --own-book false --threads 4 --output-directory .\artifacts\matches\match-1p0-white
```

For a reproducible Stockfish strength anchor, use Python's `--opponent-elo`
alias `--stockfish-elo`, or invoke the PowerShell harness directly with
`-OpponentElo` alias `-StockfishElo`. An explicit value is clamped to
1320..3190, enables `UCI_LimitStrength`, and sends `UCI_Elo` only to the
opponent. Omit the strength option to leave strength limiting disabled.

`--timeout-ms` / `-TimeoutMilliseconds` is a protocol read, readiness, and
shutdown bound. In a clocked match, the `--time-control` / `-TimeControl`
chess clock remains the deadline for `bestmove`.

Use `--depth`, `--movetime-ms`, or `--nodes` for fixed limits,
`--koi-eval-file` / `--koi-evaluator-mode` to pin and attest Koi's evaluator,
`--paired-colors` to alternate Koi's color across game pairs, and use
`--fen-file name | six-field FEN` through the existing harness for named FEN
positions. For paired two-color SPRT gates (`sprt_compare.ps1`), pass `-NnuePath`
(or `-CandidateNnuePath` / `-BaselineNnuePath`) or `-Hce` alongside `-TimeControl`,
`-MovetimeMs`, or `-Nodes`. For end-to-end release candidate verification (`tools/build/release_verify.ps1`),
`-NnuePath` is validated upfront, exported as `KOI_NNUE_PATH`, and forwarded as
`-KoiEvalFile` (with macOS arm64 CMake flags applied automatically). Run balanced conditions with Koi White and Koi Black, and record the
exact engine paths, options, time control, opening/FEN input, and generated JSON
and PGN together in the repository-local `artifacts/matches` directory.

## Cutechess stability campaign

`cutechess_stability.ps1` captures a single reproducible Cutechess run without
using Cutechess's global `-debug` switch. It records executable hashes, the
exact argument array, streamed manager output, Koi JSONL diagnostics, per-ply
records, and partial failure artifacts. `-KoiColor white|black` fixes the Koi
side for a one-game run; the default `auto` preserves Cutechess's normal
round-based color assignment.

`cutechess_stability_campaign.ps1` schedules independent one-game runs so each
game starts fresh engine processes. Its default 500-game plan contains 400
Koi-Stockfish games, 50 Koi-Koi games, and 50 book-audit games. It rotates
Threads 1/2/4, balances Koi colors, samples start positions plus curated
opening and FEN inputs, writes `schedule.json` before execution, and appends
`games.jsonl` after every game. A missing book is recorded as
`book_unavailable` and those games safely run no-book.

Generate and inspect the deterministic schedule without launching engines:

```powershell
& .\tools\stability\cutechess_stability_campaign.ps1 `
  -KoiPath .\build\release\koi.exe `
  -StockfishPath '.\third_party\stockfish-19\stockfish-windows-x86-64-universal\stockfish\stockfish-windows-x86-64-universal.exe' `
  -OutputDirectory .\artifacts\stability\campaign-plan `
  -PlanOnly
```

Run the campaign only after the focused and full stability tests are green.
The campaign produces no Elo or rating report; it is a reliability gate.

All three tools fail with an actionable stderr message and nonzero exit code for
missing inputs or engine/configuration errors. The C++ engine remains independent
of Python; the measurement tooling uses the in-tree `koi_chess` package.

`tools/stability/sample_release_openings.py` deterministically samples curated
roots plus legal one-ply continuations (`--count`, `--seed`) before color-reversed
release-candidate strength matches.

## Rough local Elo estimation

`tools/measurement/elo_estimate.py` is standard-library-only and consumes the existing
`koi-uci-match-v2` JSON/PGN reports. The primary measurement is no-book at 1+0
with Koi `Hash=512` and `Threads=4`, using
`tests/data/openings/openings-curated-32.txt` once in each Koi color for every anchor. Two
anchors produce 128 initial games (32 openings x 2 colors x 2 anchors); adaptive
64-game batches can extend the schedule through 320 games. The fit is Koi's
perspective with 2,000 paired-opening bootstrap samples and a documented anchor
bracket, not a universal rating claim.

The required external anchor manifest has this shape:

```json
{
  "schema": "koi-elo-anchor-manifest-v1",
  "stockfish": {
    "path": ".\\third_party\\stockfish-19\\stockfish-windows-x86-64-universal\\stockfish\\stockfish-windows-x86-64-universal.exe",
    "elos": [1400, 1600, 1800],
    "rating_source": "Stockfish 19 UCI_LimitStrength"
  },
  "lower_anchors": []
}
```

`stockfish.path` must be an existing file matching `--stockfish`; `elos` must
contain at least two unique Stockfish `UCI_Elo` values in 1320..3190; and
`rating_source` is required. A lower anchor entry requires `id`, an existing
`path`, positive `rating`, and `rating_source`, and is required to bracket a
`--prior-elo` below the Stockfish floor. All anchors must bracket the prior.

The default schedule tests the two anchors surrounding `--prior-elo`. For a
calibration sweep, pass `--all-anchors`; this schedules one initial 64-game
paired batch for every manifest anchor and exports a `koi-elo-schedule-v2`
artifact. Set `--max-games` to at least 64 times the number of anchors; any
remaining batches adapt around the fitted estimate.

Use this exact no-book dry-run CLI from the repository root:

```powershell
python .\tools\measurement\elo_estimate.py `
  --koi .\build\release\koi.exe `
  --replay .\build\release\koi-replay.exe `
  --stockfish .\third_party\stockfish-19\stockfish-windows-x86-64-universal\stockfish\stockfish-windows-x86-64-universal.exe `
  --anchors .\artifacts\manifests\elo-anchors.json `
  --openings .\tests\data\openings\openings-curated-32.txt `
  --time-control 1+0 `
  --threads 4 --hash 512 --speed 100 `
  --min-games 128 --max-games 320 `
  --prior-elo 1600 --mode no-book `
  --output .\artifacts\matches\rough-elo-no-book.json `
  --dry-run
```

Dry-run validates all inputs and writes the full deterministic schedule without
starting Koi, replay, Stockfish, or PowerShell. Remove `--dry-run` only when the
selected executable, anchor, corpus, and repository-local artifact paths are
ready. Raw JSON and matching PGN files are preserved below the report's
`<stem>-artifacts` directory under `artifacts/matches`; do not commit generated
contents.

Book mode is a separate run, with a separate report and external licensed book:

```powershell
python .\tools\measurement\elo_estimate.py `
  --koi .\build\release\koi.exe `
  --replay .\build\release\koi-replay.exe `
  --stockfish .\third_party\stockfish-19\stockfish-windows-x86-64-universal\stockfish\stockfish-windows-x86-64-universal.exe `
  --anchors .\artifacts\manifests\elo-anchors.json `
  --openings .\tests\data\openings\openings-curated-32.txt `
  --time-control 1+0 `
  --threads 4 --hash 512 --speed 100 `
  --min-games 128 --max-games 320 `
  --prior-elo 1600 --mode book --book C:\LicensedBooks\book.bin `
  --output .\artifacts\matches\rough-elo-book.json
```

Book mode records `OwnBook=true`, `BookFile`, `BookDepth=16`, and
`BookRandom=false`; it must not be merged with the no-book result. CTest covers
the estimator CLI logic, match-option forwarding, and all 32 corpus lines, but
real matches are not a CI job or a fixed Elo gate because runtime depends on the
recorded hardware, engine options, external executables, and time control. Any
reported value must be labeled “local Stockfish-equivalent Elo at recorded
hardware/options/time control” and must not be presented as a universal Elo
claim.

NNUE runs pass the network with `--koi-eval-file`: the container header selects
the `nnue-v4`/`nnue-v5`/`nnue-v6`/`nnue-v8`/`nnue-v9`/`nnue-v10`/`nnue-v11`/`nnue-v12`/`nnue-v13`/`nnue-v14` attestation mode, the match harness proves the engine
enabled that exact file, and the report records the absolute path, SHA-256, byte
size, container version, and harness attestation under
`configuration.koi_evaluator`. A missing, malformed, or rejected network exits
nonzero. `--koi-options-json` forwards extra non-pinned Koi options (for example
`SyzygyPath`) to the harness and records the file hash; it must not
set `EvalFile` or the pinned measurement options.

## NNUE training

See [docs/NNUE_PIPELINE.md](../docs/NNUE_PIPELINE.md) for the full production
v9–v14 (`halfka-hm-v2` / `halfka-hm32-v1`) data-generation, training, and promotion workflow.
Training and inspection use the Rust/CUDA Bullet pipeline and Python utilities:

- `tools/measurement/hm_dataset.py` and `tools/measurement/train_nnue_hm.py`
  form the Apple Silicon (MPS) / CUDA / CPU HalfKA-HM pipeline for `v9`–`v14`
  (`halfka-hm-v2` 10-bucket and `halfka-hm32-v1` 32-bucket SCReLU, pairwise,
  dual-L2, and PSQT containers) with zero-copy `uint16` mmap datasets,
  pre-folded factorizer Metal embeddings, dense bucket-head GEMMs, cross-version
  warm-starts, and live 0-cp-diff engine verification.
- `tools/nnue/run_bullet.py` drives the pinned Rust/CUDA crate under
  `tools/nnue/bullet_train/` when cargo and a CUDA 12.x toolkit are installed;
  `tools/nnue/to_bullet.py` converts text labels, and
  `tools/measurement/export_bullet_v5.py` (v5) or `export_bullet_v4.py` (v4)
  export the matching container from saved checkpoints.
- `tools/measurement/train_nnue_koi.py` is the PyTorch trainer (CPU, CUDA, and
  Apple Silicon MPS) for `--arch v4`, `--arch v4-dual`, `--arch v5`, `--arch v6`,
  and `--arch v8`.
- `tools/measurement/nnue_info.py` inspects `v4`/`v5`/`v6`/`v8`/`v9`/`v10`/`v11`/`v12`/`v13`/`v14` `.nnue`
  containers offline and verifies their embedded payload SHA-256 checksums.
- `tools/measurement/validate_corpus_perspective.py` checks `FEN;cp` training
  corpora for side-to-move-relative score correlation before conversion.
- `koi-dataset-v2` encodes four index groups (`A_stm`, `B_stm`, `A_opp`,
  `B_opp`) per record. The converter carries the corpus game result through when
  the labels record one, and the bullet trainer's `--wdl` weight (default `0.5`)
  blends it with the centipawn target; `--wdl 0` reproduces the pure evaluation
  blend.

Typical commands:

```powershell
python .\tools\nnue\to_bullet.py --help
python .\tools\nnue\run_bullet.py --help
python .\tools\measurement\nnue_info.py .\artifacts\networks\koi-v11-hm10-h256-l16-l232-selfplay-13m-sf19.nnue --verify
```

Validation runs the 64-position gate (`koi-bench --nnue`) and an equal-time (`-TimeControl 1+0` or `-MovetimeMs 200`),
colour-split network-vs-network match (`tools/nnue/net_match.ps1`, schema
`koi-nnue-net-match-v1`), or `tools/stability/uci_match.ps1` with
`-OpponentOptions @{ EvalMode = 'hce' }` against the clean classical
evaluator (or `-Nodes` for fixed-node sanity checks). Those results are local reports and no reported number is an Elo
claim. `net_match.ps1` prefers the
160-opening `tests/data/openings/openings-release-strength-160.txt` corpus
(falling back to the curated book), plays exactly one game per opening per
colour, refuses a request that would repeat a game, and marks its report
invalid if two games share a move sequence; pass `-OpeningFile` to override.
Its promotion verdict is an SPRT (H0=0, H1=+10 Elo, alpha=beta=0.05) over the
combined colour legs with a 200-effective-game target:

```powershell
pwsh -NoProfile -File .\tools\nnue\net_match.ps1 `
  -NnueNet .\artifacts\networks\koi-v11-hm10-h256-l16-l232-selfplay-13m-sf19.nnue `
  -OpponentNet .\artifacts\networks\koi-v7-h128-official-20261025.nnue `
  -TimeControl '1+0' -Games 200
```

Public official NNUE weights (including `koi-v11-hm10-h256-l16-l232-selfplay-13m-sf19.nnue`) are
published directly as `.nnue` assets on the rolling **`koi-nnues`** GitHub
pre-release, while official engine semver releases (`X.Y.Z` / `vX.Y.Z`) attach
the user-facing platform archives and standalone `koi.nnue` (without cluttering
the Releases Assets tab with `.metadata.json`, `.package.json`, or `.sha256`
files). Engine release workflows can consume a network URL via `nnue_url` /
`KOI_NNUE_URL` alongside `nnue_sha256` / `KOI_NNUE_SHA256`.
