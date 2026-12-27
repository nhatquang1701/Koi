# Running Koi as a Lichess Bot

[lichess-bot](https://github.com/lichess-bot-devs/lichess-bot) is the official
Python bridge that connects any UCI engine to Lichess. Koi implements the full
UCI surface required for competitive online bot play: clock-driven `go`
commands, adaptive network-overhead learning, `stop`, in-place
`ponder`/`ponderhit` conversion, and `MultiPV`.

`tools/bot/koi-bot.sh` wraps the whole setup so a bot can be installed, started,
stopped, and updated with single commands. It is written for macOS and is
verified on Apple Silicon; the same layout works on Linux with a different
release asset.

## Prerequisites

- A Lichess account upgraded to a **bot account**, plus an OAuth token with the
  `bot:play` scope (account menu: *Play with the Lichess API*). Add `team:read`,
  `team:write`, and `tournament:write` if you want the bot to auto-join open bot
  teams and bot Arena/Swiss tournaments via the Lichess API.
- **Python 3.11 or newer** (lichess-bot refuses older interpreters). macOS ships
  3.9/3.10, so build or install a newer one first; the script records whichever
  interpreter it used in `~/koi-bot/python-bin`.
- `git`, `curl`, and a Koi release for the host platform.

!!! tip "Bot token scopes"
    `bot:play` alone covers regular challenges and tournaments joined manually in a browser. Adding `team:write` and `tournament:write` enables automatic bot-team and bot-tournament entry; keep `~/koi-bot/token` readable solely by your user (`chmod 600`).

## Install

```bash
# 1. put the control script, unavoidable-draw wrapper, and token in place (the token never leaves the host)
install -d -m 700 ~/koi-bot
cp tools/bot/koi-bot.sh tools/bot/koi_draw_policy.py ~/koi-bot/
chmod +x ~/koi-bot/koi-bot.sh ~/koi-bot/koi_draw_policy.py
printf '%s' 'lip_...' > ~/koi-bot/token
chmod 600 ~/koi-bot/token

# 2. install (clones the bridge, makes the venv, installs the newest Koi release)
~/koi-bot/koi-bot.sh install

# 3. start / stop / inspect
~/koi-bot/koi-bot.sh start
~/koi-bot/koi-bot.sh status
~/koi-bot/koi-bot.sh stop
```

`install` downloads the latest release package (verifying the `.sha256` sidecar on older releases or GitHub's release-asset SHA-256 `digest` metadata on newer releases, plus `koi nnue` payload checksum verification), installs
`koi` plus the shipped `.nnue` under `~/koi-bot/engines`, and writes
`~/koi-bot/config.yml` (mode 600) pointing `EvalFile` at that net. Incoming
challenges accept all standard real-time Lichess pools (`bullet`, `blitz`,
`rapid`, and `classical`, casual or rated, across the full `0–4000` Elo range
with no rating-difference restriction, up to Lichess's 3-hour base / 180 s
increment limits; variants and correspondence stay excluded). Incoming
challenges from humans and other bots are accepted immediately while games are
already in progress up to `challenge.concurrency` (`8`, with
`games_reserved_for_humans: 4` and `preference: "human"` so bots occupy at most
4 slots while 4 dedicated slots stay immediately open for humans at all times). Rated bot-vs-bot matchmaking is enabled by
default (`KOI_BOT_MATCHMAKING=true`, `KOI_BOT_ALLOW_DURING_GAMES=true`,
`KOI_BOT_MATCHMAKING_TIMEOUT=1` minute idle, `KOI_BOT_DURING_GAME_WAIT_S=60` s
between outgoing challenges during active games instead of upstream
lichess-bot's hardcoded 10-minute wait, currently-active opponents skipped so
concurrent slots pair distinct bots, temporary `later` busy declines cooled
down for 10 minutes via `KOI_BOT_LATER_COOLDOWN_S=600` instead of 24 hours,
full `0–4000` Elo range via
`KOI_BOT_MIN_RATING=0`, `KOI_BOT_MAX_RATING=4000`, and
`KOI_BOT_RATING_DIFF=null`, `challenge_filter: fine`) and
rotates across bullet, blitz, rapid, and classical pools via `matchmaking.overrides`.

## Commands

| Command | Effect |
| --- | --- |
| `koi-bot.sh install [--token T]` | clone/refresh the bridge, build the venv, install the newest engine, write the config |
| `koi-bot.sh start` | run the bot (launchd when installed, otherwise a pidfile) |
| `koi-bot.sh stop` | stop the bot and its engine processes |
| `koi-bot.sh restart` | stop, then start |
| `koi-bot.sh autostart` | start when idle/lightly loaded; pause under heavy work once any active game finishes |
| `koi-bot.sh sprt-mode [on\|off\|status]` | toggle SPRT match lock (disables autostart, defers non-forced updates, and stops the bot after any active game) |
| `koi-bot.sh status` | engine version, net, service state, last log lines |
| `koi-bot.sh reconfigure` | rewrite `config.yml` from current environment settings |
| `koi-bot.sh logs [N]` | tail the bot log |
| `koi-bot.sh tournaments` | inspect OAuth scope readiness, joined bot teams, and eligible upcoming/active bot tournaments |
| `koi-bot.sh join-team <team>` | join an open Lichess bot team |
| `koi-bot.sh join-tournament <id\|url>` | join a specific Lichess Arena or Swiss tournament (`--team`, `--password`, `--swiss`, `--pair`) |
| `koi-bot.sh quota` | inspect rolling 24h bot-vs-bot challenge count, active pacing tier, and next slot expiry |
| `koi-bot.sh brain` | inspect live smart governor: tournament prep/drain phase, quota concurrency/backoff, compute profiles & dynamic contempt |
| `koi-bot.sh set-token <token>` | update `~/koi-bot/token` (mode 600), rewrite `config.yml`, and verify OAuth scopes |
| `koi-bot.sh update [--force]` | stage/verify the newest release and restart only when the tag changed (defers during SPRT mode or live games unless `--force`) |
| `koi-bot.sh install-launchd` | start at login, restart on crash, check for a new release hourly, and enable idle-aware autostart |
| `koi-bot.sh uninstall-launchd` | remove those agents |

## Staying on the newest release

`update` asks GitHub for `releases/latest`, compares the tag with the installed
`~/koi-bot/engines/VERSION`, and does nothing when they match. Without `--force`,
it defers whenever SPRT mode is active (`~/koi-bot/sprt-hold`) or a game is in
progress so hourly updates never disrupt a match or live Lichess game. When a
newer release exists it downloads the macOS arm64 package, verifies its SHA-256
hash (using the `.sha256` sidecar on legacy releases or GitHub's asset `digest`
field on v1.2.0+), extracts and verifies the bundled network with `koi nnue` in
a same-filesystem staging directory, atomically swaps the files into
`~/koi-bot/engines`, rewrites the config, and restarts the bot.

`install-launchd` registers three agents:

- `org.koi.lichess-bot` — runs the bot at login and restarts it after a crash;
- `org.koi.lichess-bot-update` — runs `update` every hour;
- `org.koi.lichess-bot-autostart` — runs `autostart` every 120 seconds so the bot yields CPU during heavy local builds/benchmarks without interrupting live games.

So every minor update or patch published on the repository reaches the bot
within the hour, with no manual step. Run `koi-bot.sh uninstall-launchd` to go
back to manual control.

## Layout

```
~/koi-bot/
  koi-bot.sh          # this control script
  koi_draw_policy.py  # Koi-aware unavoidable-draw offer launcher
  token               # OAuth token, mode 600
  config.yml          # generated, mode 600 - edits are overwritten
  python-bin          # interpreter used for the venv
  engines/koi  # release binary
  engines/koi.nnue    # release network
  engines/VERSION     # installed release tag
  lichess-bot/        # upstream clone + .venv
  logs/bot.log        # bot output
  logs/update.log     # updater output
  games/              # PGN records of the bot's games
```

## Engine options used

The generated config runs up to **4 concurrent bot games** plus **4 dedicated
human-reserved slots** (`challenge.concurrency: 8`,
`games_reserved_for_humans: 4`, `preference: "human"`,
`matchmaking.allow_during_games: true`). Bot games use **dynamic resource
scaling** (`KOI_BOT_DYNAMIC_RESOURCES=true` via `koi_draw_policy.py`) across
the 4 Apple M4 Performance cores (512 MB total bot TT memory), while **human
games automatically use a dedicated lightweight profile**
(`KOI_BOT_HUMAN_LIGHT_MODE=true`) that never scales up to solo-bot budgets,
disables pondering while the human thinks, runs at lower OS priority (`nice`
`+10` on macOS/Linux so bursts favor Efficiency cores), and stays isolated from
the bot-game scaler so starting or finishing a human game never wipes a
concurrent bot game's transposition table:

| Game / active count | Per-engine `Threads` | Per-engine `Hash` | Ponder / priority | Env overrides |
| --- | --- | --- | --- | --- |
| **Tournament game** (Arena/Swiss) | `4` (or `3`/`2` while leftover bots finish) | `512 MB` (or `384`/`256 MB`) | `ponder: true`, normal | `KOI_BOT_TOURNAMENT_THREADS`, `KOI_BOT_TOURNAMENT_HASH` |
| Leftover bot game during tournament | `1` (auto-yields!) | `128 MB` | `ponder: true`, `nice +5` | `KOI_BOT_TOURNAMENT_YIELD_{THREADS,HASH,NICE}` |
| **Human game** (always) | `1` | `64 MB` | `ponder: false`, `nice +10` | `KOI_BOT_HUMAN_LIGHT_MODE`, `KOI_BOT_HUMAN_THREADS`, `KOI_BOT_HUMAN_HASH`, `KOI_BOT_HUMAN_PONDER`, `KOI_BOT_HUMAN_NICE` |
| `1` bot game (solo) | `4` | `512 MB` | `ponder: true`, normal | `KOI_BOT_SOLO_THREADS`, `KOI_BOT_SOLO_HASH` |
| `2` bot games | `2` | `256 MB` | `ponder: true`, normal | `KOI_BOT_CONCURRENT_THREADS`, `KOI_BOT_CONCURRENT_HASH` |
| `3` or `4` bot games | `1` | `128 MB` | `ponder: true`, normal | `KOI_BOT_QUAD_THREADS`, `KOI_BOT_QUAD_HASH` |
| `> 4` bot games | `max(1, solo // N)` | `max(16, solo // N)` | `ponder: true`, normal | proportional fallback |

Keeping 3 and 4 concurrent games on the same `1T / 128 MB` tier (matching Koi
2.0.0's CCRL Blitz profile) avoids unnecessary transposition-table wipes and
`ponderhit` cancellations during `3 ↔ 4` churn. Active games rebalance cleanly
at their next move boundary (zero `setoption` traffic in steady state so
`ponderhit` stays intact; `Threads` always switches immediately while mid-game
`Hash` resizing is skipped during low-clock `< 5–10 s` scrambles to protect a
hot TT).

The worst-case safe baseline written to `config.yml` sends only options Koi defines:

```yaml
uci_options:
  Threads: 1
  Hash: 128
  UCI_ShowWDL: true
  Contempt: 50
  Dynamic Overhead: true
  Move Overhead: 250
  EvalFile: "/Users/<you>/koi-bot/engines/koi.nnue"
```

!!! note "Absolute `EvalFile` path"
    Keep `EvalFile` absolute: the engine resolves relative network paths against its own working directory and falls back to `koi.nnue` beside the binary on failure. Setting `move_overhead: 300` in lichess-bot alongside `Move Overhead: 250` + `Dynamic Overhead: true` leaves a resilient buffer for Lichess HTTP latency spikes while keeping fast time controls agile.

## Opening book

You can use either the bundled CC0 `book.bin` shipped in release archives or
build/supply your own Polyglot book (for example with
`tools/book/build_verified_book.py` or `tools/build/install_book.ps1`, or a
local book such as Cerebellum Light) placed next to the engine binary as
`book.bin`:

```bash
cp path/to/your-book.bin ~/koi-bot/engines/book.bin
```

A book found beside the executable is used **automatically** — the engine
reports `info string book detected: …` and plays the book move without any
option. Setting `OwnBook=false` from a GUI disables it again, and `BookFile`
points at a different book. `BookDepth` (default 16), `BookRandom`, and
`BookSafety` tune how it is used.

Because the book is used before the search starts, it also saves clock time in
the opening, which matters most in short games.

## Notes and troubleshooting

- **`Unexpected engine output: 'info string NNUE enabled from …'`** — harmless.
  Koi reports the loaded network on `setoption`; lichess-bot logs unknown
  `info string` lines as a warning and keeps playing.
- **The bot plays without the net** — check `EvalFile` in `config.yml` is an
  absolute path that exists, then `koi-bot.sh logs` for the engine's own
  `info string EvalFile rejected: …`.
- **`unrecognized arguments: -c`** — older/newer lichess-bot versions spell the
  config flag `--config`; the script uses the current spelling.
- Koi plays standard chess only; leave the variants list at `standard`.
- Optional assets stay optional: a book beside the executable and a conventional
  Syzygy directory (`syzygy/`, `syzygy345/`, `tablebases/`, `3-4-5/`) are
  auto-detected; `OwnBook`/`BookFile` and `SyzygyPath` only override that.
  Release archives ship only the executables, `koi.nnue`, `book.bin`, and `LICENSE`.
- For analysis-style use (no clock, infinite search, MultiPV), a GUI is a better
  fit than a bot; see the [user guide](USER_GUIDE.md).
- **Desktop status window.** While the bot is online, `koi-bot.sh start` opens a
  Terminal window titled **LICHESS BOT RUNNING** showing the installed engine
  version, config and log path. The window closes automatically (and on
  `koi-bot.sh stop`) when the bot goes offline. It is opened through
  `open -a Terminal`, so no Automation permission is needed to open it; the
  close-on-exit step uses AppleScript and is silently skipped if macOS denies
  Automation access (the window then shows LICHESS BOT OFFLINE instead).
- **All time controls.** The generated config accepts bullet, blitz, rapid and
  normal challenges with `move_overhead: 300` ms, `Contempt: 50` (play for a
  win; accept a draw only when forced), `Dynamic Overhead: true`, and
  `Move Overhead: 250` ms (the engine scales bullet overhead proportionally while
  never dropping below the configured floor or auto-learned HTTP round trip). The last options
  are active from the first engine release that advertises them; older engines
  ignore unknown options.
- **Unavoidable-draw offers (`KOI_BOT_OFFER_DRAW`, default `true`).** Because
  `Contempt: 50` makes Koi score search-proven draws at `-50 cp` rather than
  `0 cp`, `koi-bot.sh` launches `lichess-bot` through `koi_draw_policy.py`
  (without modifying the upstream `lichess-bot` clone). The bot offers a draw
  (or immediately accepts an opponent's draw offer) strictly when Koi determines
  a draw is unavoidable right now — never on speculative future repetitions or
  lines containing captures/pawn pushes: (1) a Syzygy root draw or blessed loss
  (`wdl 0 1000 0`, `tbhits > 0`, `cp <= 0`), (2) an imminent forced rule draw at
  depth ≥ 10 scoring exact `-Contempt` (Koi's own move or the opponent's sole
  legal reply produces stalemate/insufficient material, or a reversible-only PV
  reaches threefold repetition within ≤ 4 plies with `halfmove_clock >= 4` or
  the 50-move rule within ≤ 4 plies with `halfmove_clock >= 96`), (3) 4
  consecutive reversible depth ≥ 12 moves locked at exact `-Contempt` with
  `halfmove_clock >= 8` and either ≤ 8 pieces or an in-game repetition already
  observed, or (4) a dead-drawn queenless endgame fortress (`<= 8` pieces, no
  queens, `halfmove_clock >= 30`, reversible move, depth ≥ 14, 8 consecutive
  moves within `±5 cp` or at `-Contempt`). Unsolicited repeat offers wait a
  5-move cooldown; incoming opponent draw offers are accepted immediately when
  any criterion holds. Set `KOI_BOT_OFFER_DRAW=false` and run
  `koi-bot.sh reconfigure` to disable draw offers.
- **Bot tournaments (`KOI_BOT_TOURNAMENTS`, default `true`).** When the Lichess
  token includes `tournament:write`, the launcher automatically scans every team
  the bot belongs to (and auto-joins open bot teams listed in
  `KOI_BOT_TOURNAMENT_TEAMS`, defaulting to
  `daily-bot-tournaments,lichess-bots,bots-fan-club,darkonbot` when `team:write`
  is granted) every `KOI_BOT_TOURNAMENT_POLL_S` seconds (default `300`). It
  filters strictly to standard chess in allowed real-time pools (`bullet`,
  `blitz`, `rapid`, `classical` — excluding `ultraBullet`, correspondence,
  variants, and password-protected events) where Lichess confirms
  `botsAllowed: true` and `verdicts.accepted: true`. Upcoming Arenas starting
  within `KOI_BOT_TOURNAMENT_JOIN_HORIZON_S` (default 48 h) and eligible Swiss
  tournaments are joined once; at most one `started` Arena is pinned at a time
  with `pairMeAsap=true` refreshed every `KOI_BOT_TOURNAMENT_PAIR_S` seconds
  (default `45`, staying within Lichess's 60 s API pairing TTL) while reserving
  one concurrency slot for tournament rounds. Without `tournament:write`, the
  monitor logs one actionable warning and still plays any bot tournament joined
  manually in a browser.
- **Quota-aware bot-vs-bot time-control pacing (`KOI_BOT_QUOTA_PACING`, default `true`).**
  Lichess caps non-tournament bot-vs-bot challenge games at 100 per rolling 24
  hours (`bot.vsBot.day`; human games and Arena/Swiss tournament games do not
  count against this limit). To avoid burning the daily budget on short bullet
  and blitz games and sitting rate-limited, `koi_draw_policy.py` syncs the
  account's rolling 24-hour non-tournament bot-vs-bot count via
  `GET /api/games/user/<bot>?since=<24h>&moves=false&ongoing=true` (every
  `KOI_BOT_QUOTA_SYNC_S`, default `300` s, plus live recording as new bot
  challenge games start) and dynamically escalates bot-vs-bot time controls,
  concurrency, opponent strength bias, and outgoing cooldowns across five tiers:
  - `normal` (`< 50/100`, `KOI_BOT_QUOTA_MODERATE_AT`): up to 4 concurrent bot games, 60 s wait, all configured real-time pools (`bullet`, `blitz`, `rapid`, `classical`).
  - `moderate` (`50–69/100`): up to 3 concurrent bot games, 120 s wait; drops `bullet` for bots (`5+2`/`5+3` blitz, `10+5`–`15+10` rapid, `30+15`/`30+20` classical).
  - `conserve` (`70–84/100`, `KOI_BOT_QUOTA_CONSERVE_AT`): up to 2 concurrent bot games (giving each game `2T / 256 MB`), 240 s wait, `rating_preference: "high"`; drops `bullet` and `blitz` for bots (2/3 classical, 1/3 long rapid).
  - `critical` (`85–95/100`, `KOI_BOT_QUOTA_CRITICAL_AT`): 2 concurrent bot games (`1` at `>= 92/100`, giving full `4T / 512 MB` per game), 360 s wait, `rating_preference: "high"`, `classical` only (`30+15`–`45+20`).
  - `reserve` (`>= 96/100`, `KOI_BOT_QUOTA_RESERVE_SLOTS=4`) or on HTTP 429 rate-limit: pauses outgoing bot matchmaking with exponential anti-429 backoff (`180s → 360s → … → 3600s`) while still allowing incoming classical bot challenges.
  Queued bot challenges are stably re-sorted slower-first under quota pressure,
  and unresponsive bots that repeatedly cancel or ignore challenges are cooled
  down for 30 minutes automatically. **Human challenges are never restricted or
  penalized at any tier**, and Arena/Swiss tournament games are excluded from
  the count.
- **Pre-tournament drain, exclusive compute reservation & dynamic contempt.**
  The tournament monitor tracks upcoming joined Arena and Swiss start times in
  `~/koi-bot/.tournament-state.json` and coordinates three phases automatically:
  - **Prep (`KOI_BOT_TOURNAMENT_PREP_S`, default `2700` s = 45 min before start):** refuses outgoing and incoming non-tournament bot challenges whose estimated duration (`2 × (base + 50 × inc)`) would run past tournament start.
  - **Drain (`KOI_BOT_TOURNAMENT_DRAIN_S`, default `900` s = 15 min before start) & Active (`KOI_BOT_TOURNAMENT_EXCLUSIVE_BOTS=true`):** pauses non-tournament bot matchmaking and declines incoming non-tournament bot challenges (`later`) so all 4 P-cores and 512 MB Hash are free for Round 1 (humans remain accepted on their isolated E-core budget).
  - **Priority compute & dynamic contempt (`KOI_BOT_DYNAMIC_CONTEMPT=true`):** live Arena/Swiss games receive full `4T / 512 MB` (any leftover casual bot game automatically yields to `1T / 128 MB`, `nice +5`), and per-game `Contempt` adapts to rating difference (`+200 Elo` stronger engine → `0`, `+50` → `15`, peer → `30`, weaker → `50`) synchronized with `KoiDrawPolicy`.
  Run `koi-bot.sh brain` (or `koi-bot.sh quota`) to inspect live governor state.
- The bridge is AGPLv3; it is cloned at setup time and never vendored here.
